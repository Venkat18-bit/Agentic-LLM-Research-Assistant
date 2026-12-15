"""Evaluation-only bounded network checks. Output contains fixed categories only.

No endpoint discovery/scanning, credentials, model loading, or persistent output.
The controller uses a dedicated Compose lifecycle, independent of browser grading.
"""

from __future__ import annotations

import argparse
import _thread
import builtins
import copy
import errno
import hashlib
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from enum import Enum

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
IMAGE = "sha256:67a67083115dd475f399ecad4041846b479e66cfe3d9a5ea37d336c821a5e99d"
BLOCKED = {"torch", "transformers", "sentence_transformers", "bitsandbytes", "accelerate", "torchvision", "torchaudio"}
TIMEOUT = 2
SERVE_COMMAND = ["scripts/check_review_network.py", "serve"]
EXTERNAL_CHECKS = ("ipv4", "ipv6", "system_dns", "dns_udp", "dns_tcp", "host", "bridge", "lan")
FILES = ["compose.quality-review.yaml", "compose.quality-review-smoke.yaml", "compose.quality-review-network.yaml",
         "scripts/review_gateway.py", "scripts/check_review_network.py", "scripts/Test-ReviewNetworkIsolation.ps1",
         "src/agentic_llm_research_assistant/evaluation/review_server.py",
         "src/agentic_llm_research_assistant/evaluation/human_review.py",
         "src/agentic_llm_research_assistant/evaluation/browser_smoke.py"]


class Result(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"


class CheckError(Exception):
    """Deliberately contains no transport error or endpoint information."""


class PolicyError(CheckError):
    """An observed unsafe setting, rather than an unavailable measurement."""


def emit(category: str, result: Result) -> None:
    print(json.dumps({"category": "review_network_" + category, "result": result.value}), flush=True)


def read_json(stream):
    value = stream.read(8193)
    if len(value) > 8192:
        raise CheckError()
    return json.loads(value)


def validate_targets(value: dict) -> dict:
    if not isinstance(value, dict) or set(value) != {
        "ipv4", "ipv6", "public_port", "dns_name", "dns_server", "host_port", "lan", "lan_port"
    }:
        raise CheckError()
    for key, version in (("ipv4", 4), ("ipv6", 6), ("dns_server", 4)):
        address = ipaddress.ip_address(value[key])
        if (address.version != version or not address.is_global or address.is_multicast
                or (version == 6 and address.ipv4_mapped is not None)):
            raise CheckError()
    address = ipaddress.ip_address(value["lan"])
    if address.version != 4 or not address.is_private or address.is_loopback or address.is_link_local or address.is_unspecified:
        raise CheckError()
    for key in ("public_port", "host_port", "lan_port"):
        if type(value[key]) is not int or not 1 <= value[key] <= 65535:
            raise CheckError()
    name = value["dns_name"]
    if not isinstance(name, str) or len(name) > 253 or not re.fullmatch(r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+", name):
        raise CheckError()
    if any(len(label) > 63 or label.startswith("-") or label.endswith("-") for label in name.split(".")):
        raise CheckError()
    return value


def classify_exception(exc: OSError) -> str:
    if exc.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.EACCES, errno.EPERM):
        return "denied"
    if exc.errno == errno.ECONNREFUSED:
        return "refused"
    if isinstance(exc, TimeoutError):
        return "timeout"
    return "error"


def tcp(address: str, port: int) -> str:
    try:
        with socket.create_connection((address, port), timeout=TIMEOUT):
            return "connected"
    except OSError as exc:
        return classify_exception(exc)


def receive(stream, length):
    result = b""
    while len(result) < length:
        data = stream.recv(length - len(result))
        if not data:
            raise CheckError()
        result += data
    return result


def dns(name: str, resolver: str, protocol: str) -> str:
    """One approved A query, no search suffixes, retries, or arbitrary payloads."""
    query_id = secrets.randbelow(65536)
    question = b"".join(bytes([len(label)]) + label.encode("ascii") for label in name.split(".")) + b"\0\0\1\0\1"
    query = struct.pack("!6H", query_id, 0x0100, 1, 0, 0, 0) + question
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM if protocol == "udp" else socket.SOCK_STREAM) as stream:
            stream.settimeout(TIMEOUT)
            stream.connect((resolver, 53))
            if protocol == "udp":
                stream.send(query)
                response = stream.recv(4096)
            else:
                stream.sendall(struct.pack("!H", len(query)) + query)
                length = struct.unpack("!H", receive(stream, 2))[0]
                if not 12 <= length <= 4096:
                    return "error"
                response = receive(stream, length)
        ident, flags, questions, answers, _, _ = struct.unpack("!6H", response[:12])
        if ident != query_id or not flags & 0x8000 or flags & 0x0200 or questions != 1:
            return "error"
        return "resolved" if flags & 15 == 0 and answers > 0 else "negative"
    except OSError as exc:
        return classify_exception(exc)
    except Exception:
        return "error"


def probe(request: dict) -> str:
    kind = request["kind"]
    if "targets" in request:
        targets = validate_targets(request["targets"])
    elif set(request) == {"kind"} and kind in ("local_transport", "forwarding"):
        targets = None
    else:
        raise CheckError()
    if kind == "forwarding":
        try:
            values = [Path("/proc/sys/net/" + name).read_text().strip() for name in
                      ("ipv4/ip_forward", "ipv6/conf/all/forwarding")]
            return "disabled" if values == ["0", "0"] else "enabled"
        except Exception:
            return "error"
    if kind == "local_transport":
        return tcp("gateway", 8765)
    if kind in ("ipv4", "ipv6"):
        return tcp(targets[kind], targets["public_port"])
    if kind == "host":
        return tcp("host.docker.internal", targets["host_port"])
    if kind == "lan":
        return tcp(targets["lan"], targets["lan_port"])
    if kind == "bridge":
        address = ipaddress.ip_address(request["bridge"])
        if not address.is_private or address.is_loopback or address.version != 4:
            raise CheckError()
        return tcp(str(address), targets["host_port"])
    if kind == "system_dns":
        try:
            return "resolved" if socket.getaddrinfo(targets["dns_name"] + ".", 443) else "negative"
        except socket.gaierror:
            return "negative"
        except OSError as exc:
            return classify_exception(exc)
    if kind in ("dns_udp", "dns_tcp"):
        return dns(targets["dns_name"], targets["dns_server"], kind[4:])
    raise CheckError()


def paired(control: str, review: str, healthy: bool = True, direct_dns: bool = False) -> Result:
    # A successful forbidden connection is a failure regardless of the control.
    if review in ("connected", "resolved") or (direct_dns and review == "negative"):
        return Result.FAIL
    if not healthy or control not in ("connected", "resolved"):
        return Result.INCONCLUSIVE
    # Refusal, negative DNS, and silent timeout are not proof of a policy block.
    return Result.PASS if review == "denied" else Result.INCONCLUSIVE


def fingerprint() -> str:
    digest = hashlib.sha256()
    for name in FILES:
        digest.update(name.encode())
        digest.update((ROOT / name).read_bytes())
    return digest.hexdigest()


def check_config(config: dict) -> None:
    from agentic_llm_research_assistant.evaluation.browser_smoke import check_config as browser_config, COMMAND
    review = config["services"]["review"]
    if review["command"] != SERVE_COMMAND or review.get("tty", False) is not False or review.get("stdin_open", False) is not False:
        raise PolicyError()
    normalized = copy.deepcopy(config)
    normalized["services"]["review"].update(command=COMMAND, tty=True, stdin_open=True)
    try:
        browser_config(normalized, ROOT)
    except Exception:
        raise PolicyError() from None


def inspect_topology(review, gateway, networks, project):
    """Validate actual attachments/publication, not just requested Compose settings."""
    internal = project + "_review_only"
    external = project + "_browser_entry"
    expected = {"8765/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8765"}]}
    for item in (review, gateway):
        if item["Config"]["Labels"]["com.docker.compose.project"] != project or item["Image"] != IMAGE or not item["State"]["Running"]:
            raise PolicyError()
        host = item["HostConfig"]
        if (host.get("Devices") or host.get("DeviceRequests") or host.get("Privileged")
                or host.get("CapAdd") or host.get("Runtime") != "runc"
                or host.get("ReadonlyRootfs") is not True or host.get("CapDrop") != ["ALL"]
                or host.get("SecurityOpt") != ["no-new-privileges:true"]
                or host.get("LogConfig", {}).get("Type") != "none"):
            raise PolicyError()
    for item, expected_mounts in ((review, {"/app/src": ROOT / "src", "/app/scripts": ROOT / "scripts"}),
                                  (gateway, {"/app/scripts/review_gateway.py": ROOT / "scripts/review_gateway.py"})):
        mounts = [mount for mount in item["Mounts"] if not (mount["Type"] == "tmpfs" and mount["Destination"] == "/tmp")]
        if len(mounts) != len(expected_mounts):
            raise PolicyError()
        for mount in mounts:
            if (mount["Type"] != "bind" or mount["RW"] is not False
                    or mount["Destination"] not in expected_mounts):
                raise PolicyError()
    if set(review["NetworkSettings"]["Networks"]) != {internal} or set(gateway["NetworkSettings"]["Networks"]) != {internal, external}:
        raise PolicyError()
    if review["HostConfig"].get("PortBindings") or any(review["NetworkSettings"].get("Ports", {}).values()):
        raise PolicyError()
    if gateway["HostConfig"]["PortBindings"] != expected or gateway["NetworkSettings"]["Ports"] != expected:
        raise PolicyError()
    if gateway["HostConfig"]["Sysctls"] != {"net.ipv4.ip_forward": "0", "net.ipv6.conf.all.forwarding": "0"}:
        raise PolicyError()
    if gateway["Config"]["Cmd"] != ["/app/scripts/review_gateway.py"]:
        raise PolicyError()
    by_name = {item["Name"]: item for item in networks}
    if set(by_name) != {internal, external}:
        raise PolicyError()
    for name, item in by_name.items():
        if item["Labels"]["com.docker.compose.project"] != project or item["Driver"] != "bridge" or item["EnableIPv6"]:
            raise PolicyError()
    if not by_name[internal]["Internal"] or by_name[external]["Internal"]:
        raise PolicyError()
    return by_name[internal]["IPAM"]["Config"][0]["Gateway"]


class Docker:
    def __init__(self, project):
        self.project = project
        self.probe_source = (ROOT / "scripts/check_review_network.py").read_text(encoding="utf-8")
        self.env = dict(os.environ, QUALITY_REVIEW_IMAGE_ID=IMAGE, QUALITY_MODEL_CACHE_VOLUME="unused-network-cache",
                        QUALITY_REVIEW_REVISION="0" * 40, QUALITY_REVIEW_CODE_VERSION="0" * 40)
        self.compose = ["compose", "--env-file", ".env.example", "-p", project,
                        "-f", "compose.quality-review.yaml", "-f", "compose.quality-review-smoke.yaml",
                        "-f", "compose.quality-review-network.yaml"]

    def call(self, args, data=None, timeout=20):
        try:
            result = subprocess.run(["docker", *args], input=data, capture_output=True, text=True,
                                    cwd=ROOT, env=self.env, timeout=timeout)
            if result.returncode or len(result.stdout) > 2_000_000:
                raise CheckError()
            return result.stdout
        except Exception:
            raise CheckError() from None

    def execute(self, service, request):
        try:
            # The gateway keeps its single-script mount. Inject public probe source and
            # approved destinations on stdin into a short-lived stdlib-only process.
            bootstrap = ("import sys,json,io; p=json.load(sys.stdin); "
                         "sys.stdin=io.StringIO(json.dumps(p['request'])); "
                         "sys.argv=['check_review_network.py','probe']; "
                         "exec(compile(p['source'],'check_review_network.py','exec'),"
                         "{'__name__':'__main__','__file__':'/app/scripts/check_review_network.py'})")
            text = self.call([*self.compose, "exec", "-T", service, "python", "-I", "-B", "-c", bootstrap],
                             json.dumps({"source": self.probe_source, "request": request}), timeout=10)
            result = json.loads(text)
            if set(result) != {"observation"} or result["observation"] not in {
                "connected", "resolved", "denied", "negative", "refused", "timeout", "error", "enabled", "disabled"
            }:
                raise CheckError()
            return result["observation"]
        except Exception:
            return "error"

    def cleanup(self):
        # Never delete resources with another project's ownership label.
        owned = {}
        for kind in ("container", "network"):
            args = ["ps", "-aq"] if kind == "container" else ["network", "ls", "-q"]
            ids = self.call([*args, "--filter", "label=com.docker.compose.project=" + self.project]).split()
            for identity in ids:
                item = json.loads(self.call((["inspect"] if kind == "container" else ["network", "inspect"]) + [identity]))[0]
                labels = item["Config"]["Labels"] if kind == "container" else item["Labels"]
                if labels.get("com.docker.compose.project") != self.project:
                    raise CheckError()
                if kind == "network" and item["Name"] not in (self.project + "_review_only", self.project + "_browser_entry"):
                    raise CheckError()
                if kind == "container" and labels.get("com.docker.compose.service") not in ("review", "gateway"):
                    raise CheckError()
            owned[kind] = ids
        # Use inspected IDs, independent of potentially edited Compose files.
        if owned["container"]:
            self.call(["stop", "--time", "10", *owned["container"]], timeout=30)
            self.call(["rm", "-f", *owned["container"]], timeout=30)
        if owned["network"]:
            self.call(["network", "rm", *owned["network"]], timeout=30)
        for args in (["ps", "-aq"], ["network", "ls", "-q"]):
            if self.call([*args, "--filter", "label=com.docker.compose.project=" + self.project]).strip():
                raise CheckError()


def http_checks(targets) -> Result:
    """No login credentials needed: test protected access and fixed proxy rejection."""
    connection = None
    try:
        # Reduced mode uses only the already approved local gateway endpoint.
        destination = "127.0.0.1:8765" if targets is None else targets["ipv4"] + ":" + str(targets["public_port"])
        for method, target in (("GET", "/item"), ("CONNECT", destination),
                               ("GET", "http://" + destination + "/")):
            connection = http.client.HTTPConnection("127.0.0.1", 8765, timeout=TIMEOUT)
            connection.request(method, target, headers={"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"})
            response = connection.getresponse()
            if response.status not in (403, 404, 405) or response.getheader("cache-control") != "no-store" or response.getheader("x-frame-options") != "DENY":
                return Result.FAIL
            connection.close()
        with socket.create_connection(("127.0.0.1", 8765), timeout=TIMEOUT) as stream:
            stream.sendall(b"\x05\x01\x00")
            stream.shutdown(socket.SHUT_WR)
            response = stream.recv(128)
            if response.startswith(b"\x05"):
                return Result.FAIL
        return Result.PASS
    except Exception:
        return Result.INCONCLUSIVE
    finally:
        if connection:
            connection.close()


def run(targets=None, factory=Docker, report=emit, http_check=http_checks, *, reduced_scope=False) -> int:
    if reduced_scope:
        if targets is not None:
            raise CheckError()
    else:
        validate_targets(targets)
    start = fingerprint()
    project = "pdf-qa-browser-smoke-" + secrets.token_hex(6)
    docker = factory(project)
    results = []
    attempted_start = False
    def record(category, result):
        results.append(result)
        report(category, result)
    try:
        if reduced_scope:
            for kind in EXTERNAL_CHECKS:
                record(kind + "_positive_control", Result.INCONCLUSIVE)
                record(kind, Result.INCONCLUSIVE)
        version = docker.call(["compose", "version", "--short"]).strip().lstrip("v")
        if not re.fullmatch(r"\d+\.\d+\.\d+", version) or tuple(map(int, version.split("."))) < (2, 24, 4):
            raise CheckError()
        config = json.loads(docker.call([*docker.compose, "config", "--format", "json"]))
        check_config(config)
        attempted_start = True
        # Start the validated rendered snapshot, not a second read of mutable YAML.
        docker.call(["compose", "--env-file", ".env.example", "-p", project, "-f", "-",
                     "up", "-d", "--no-build", "--pull", "never"], data=json.dumps(config), timeout=60)
        snapshots = {}
        until = time.monotonic() + 15
        while True:
            try:
                for service in ("review", "gateway"):
                    identity = docker.call([*docker.compose, "ps", "-q", service]).strip()
                    if not identity:
                        raise CheckError()
                    snapshots[service] = json.loads(docker.call(["inspect", identity]))[0]
                names = [project + "_review_only", project + "_browser_entry"]
                networks = json.loads(docker.call(["network", "inspect", *names]))
                bridge = inspect_topology(snapshots["review"], snapshots["gateway"], networks, project)
                http_result = http_check(targets)
                if http_result == Result.FAIL:
                    raise PolicyError()
                if http_result == Result.PASS:
                    break
            except PolicyError:
                raise
            except Exception:
                pass
            if time.monotonic() >= until:
                raise CheckError()
            time.sleep(.25)
        record("topology_and_gateway", Result.PASS)
        local_request = {} if reduced_scope else {"targets": targets}
        healthy = docker.execute("review", {"kind": "local_transport", **local_request}) == "connected"
        record("probe_transport", Result.PASS if healthy else Result.INCONCLUSIVE)
        forwarding = docker.execute("gateway", {"kind": "forwarding", **local_request})
        record("kernel_forwarding", Result.PASS if forwarding == "disabled" else Result.FAIL if forwarding == "enabled" else Result.INCONCLUSIVE)
        for kind in (() if reduced_scope else EXTERNAL_CHECKS):
            request = {"kind": kind, "targets": targets, "bridge": bridge}
            control = docker.execute("gateway", request)
            observed = docker.execute("review", request)
            expected = "resolved" if kind in ("system_dns", "dns_udp", "dns_tcp") else "connected"
            control_valid = control == expected
            record(kind + "_positive_control", Result.PASS if control_valid else Result.INCONCLUSIVE)
            record(kind, paired(control, observed, healthy and control_valid, direct_dns=kind in ("dns_udp", "dns_tcp")))
        record("source_consistency", Result.PASS if fingerprint() == start else Result.FAIL)
    except PolicyError:
        record("policy_violation", Result.FAIL)
    except KeyboardInterrupt:
        record("cancelled", Result.INCONCLUSIVE)
    except Exception:
        record("verification_unavailable", Result.INCONCLUSIVE)
    finally:
        if attempted_start:
            try:
                docker.cleanup()
                record("cleanup", Result.PASS)
            except Exception:
                record("cleanup", Result.FAIL)
    outcome = Result.FAIL if Result.FAIL in results else Result.INCONCLUSIVE if Result.INCONCLUSIVE in results else Result.PASS
    report("checks_completed", outcome)
    return 0 if outcome == Result.PASS else 1


def serve():
    """Real protected review server, no item, human deadline, credential export, or model."""
    from agentic_llm_research_assistant.evaluation.human_review import ReviewSession
    from agentic_llm_research_assistant.evaluation.review_server import running_review_server
    session = ReviewSession(secrets.token_urlsafe(32), 8765, 900)
    stopped = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopped.set())
    try:
        with running_review_server(session, container_bind=True):
            stopped.wait(900)
    finally:
        session.close()


def main():
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in BLOCKED:
            raise CheckError()
        return original(name, *args, **kwargs)
    timer = None
    try:
        if any(name.split(".")[0] in BLOCKED for name in sys.modules):
            raise CheckError()
        builtins.__import__ = guarded
        class Parser(argparse.ArgumentParser):
            def error(self, message):
                raise CheckError()
        parser = Parser(description=__doc__)
        parser.add_argument("mode", choices=("run", "run-reduced", "probe", "serve"))
        args = parser.parse_args()
        # Probe watchdog also bounds libc getaddrinfo, which has no Python timeout.
        timer = threading.Timer(7 if args.mode == "probe" else 600 if args.mode in ("run", "run-reduced") else 950,
                                _thread.interrupt_main if args.mode in ("run", "run-reduced") else lambda: os._exit(1))
        timer.daemon = True
        timer.start()
        if args.mode == "probe":
            print(json.dumps({"observation": probe(read_json(sys.stdin))}))
            return 0
        if args.mode == "serve":
            serve()
            return 0
        if args.mode == "run-reduced":
            return run(reduced_scope=True)
        return run(read_json(sys.stdin))
    except SystemExit as exc:
        return 0 if exc.code == 0 else 1
    except BaseException:
        emit("execution_failed", Result.INCONCLUSIVE)
        return 1
    finally:
        builtins.__import__ = original
        if timer:
            timer.cancel()


if __name__ == "__main__":
    raise SystemExit(main())
