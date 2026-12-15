"""Model-free connectivity checks. No result records or raw-content diagnostics."""

from __future__ import annotations

import getpass
import logging
import re
import sys
import threading
import warnings
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import httpx

IMAGE = "sha256:67a67083115dd475f399ecad4041846b479e66cfe3d9a5ea37d336c821a5e99d"
COMMAND = ["scripts/smoke_review_browser.py", "serve", "--container-bind", "--port", "8765", "--deadline", "300"]
CATEGORIES = frozenset({
    "review_smoke_config_passed", "review_smoke_config_failed", "review_smoke_invalid_input",
    "review_smoke_model_import_blocked", "review_browser_smoke_ready", "review_browser_smoke_passed",
    "review_browser_submission_verified",
    "review_browser_smoke_failed", "review_browser_cancelled", "review_browser_deadline",
    "review_smoke_cleanup_failed", "review_probe_passed", "review_probe_unavailable",
    "review_probe_authentication_failed", "review_probe_security_failed", "review_probe_item_changed",
    "review_probe_required",
    "review_port_binding_failed", "review_port_publication_failed", "review_gateway_not_running",
    "review_port_publication_active", "review_port_binding_requested", "review_windows_tcp_unreachable",
    "review_windows_tcp_reachable",
    "review_credentials_invalid", "review_session_initialization_failed", "review_container_validation_failed",
    "review_bind_failed", "review_server_start_failed", "review_readiness_timeout",
})


class SmokeFailure(Exception):
    def __init__(self, category):
        self.category = category if category in CATEGORIES else "review_browser_smoke_failed"
        super().__init__(self.category)


class Discard:
    def write(self, value):
        return len(value)
    def flush(self):
        pass


@contextmanager
def quiet():
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with redirect_stdout(Discard()), redirect_stderr(Discard()):
            yield
    finally:
        logging.disable(previous)


def credentials(confirm=False):
    from agentic_llm_research_assistant.evaluation.human_review import validate_review_credentials
    try:
        if not sys.stdin.isatty():
            raise SmokeFailure("review_credentials_invalid")
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            value = getpass.getpass('{"status":"input","category":"review_passphrase_required"} ')
            second = getpass.getpass('{"status":"input","category":"review_passphrase_confirm"} ') if confirm else value
        validate_review_credentials(value, second)
        return value
    except BaseException:
        raise SmokeFailure("review_credentials_invalid") from None


def check_config(configuration, root=None):
    """Validate rendered Compose JSON, never source YAML with unresolved merges."""
    root = Path(root or Path.cwd()).resolve()
    try:
        def require(value):
            if not value:
                raise SmokeFailure("review_smoke_config_failed")
        require(set(configuration["services"]) == {"review", "gateway"})
        name = configuration["name"]
        require(re.fullmatch(r"pdf-qa-browser-smoke-[0-9a-f]{12}", name) is not None)
        service = configuration["services"]["review"]
        require(service["image"] == IMAGE and service["pull_policy"] == "never")
        require(not service.get("build") and not service.get("container_name") and service["runtime"] == "runc")
        require(service["entrypoint"] == ["python", "-B"] and service["command"] == COMMAND)
        require(service.get("working_dir") == "/app")
        require(service.get("read_only") is True and service.get("tty") is True
                and service.get("stdin_open") is True and service.get("init") is True)
        require(not any(service.get(k) for k in ("deploy", "gpus", "devices", "device_cgroup_rules",
            "device_requests", "privileged", "cap_add", "env_file", "network_mode", "pid", "ipc",
            "secrets", "configs", "volumes_from", "links", "external_links", "extra_hosts",
            "dns", "dns_search", "dns_opt", "sysctls", "expose", "post_start", "pre_stop")))
        require(service.get("cap_drop") == ["ALL"])
        require(service.get("security_opt") == ["no-new-privileges:true"])
        require(service.get("logging", {}).get("driver") == "none")
        require(not service.get("logging", {}).get("options"))
        require(not service.get("ports"))
        gateway = configuration["services"]["gateway"]
        ports = gateway["ports"]
        require(len(ports) == 1)
        require(ports[0]["host_ip"] == "127.0.0.1" and str(ports[0]["published"]) == "8765"
                and ports[0]["target"] == 8765 and ports[0].get("protocol", "tcp") == "tcp")
        require(set(service["networks"]) == {"review_only"})
        require(set(configuration["networks"]) == {"review_only", "browser_entry"})
        network = configuration["networks"]["review_only"]
        require(network.get("name") == name + "_review_only")
        require(network.get("internal") is True and not network.get("external")
                and network.get("driver", "bridge") == "bridge" and not network.get("driver_opts")
                and not network.get("enable_ipv6"))
        entry = configuration["networks"]["browser_entry"]
        require(entry.get("name") == name + "_browser_entry" and not entry.get("internal")
                and not entry.get("external") and entry.get("driver") == "bridge"
                and not entry.get("driver_opts") and not entry.get("enable_ipv6"))
        require(not any(configuration.get(k) for k in ("volumes", "secrets", "configs")))
        expected_env = {"PYTHONPATH": "/app/src", "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HOME": "/tmp/empty-hf-cache", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1", "PDF_QA_TRACE": "0", "PDF_QA_TIMING": "0",
            "CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": "void"}
        require(service["environment"] == expected_env)
        require(service["tmpfs"] == ["/tmp:rw,nosuid,nodev,size=128m"])
        mounts = service["volumes"]
        require(len(mounts) == 2 and {v["target"] for v in mounts} == {"/app/src", "/app/scripts"})
        for mount in mounts:
            require(mount["type"] == "bind" and mount.get("read_only") is True)
            require(mount.get("bind", {}).get("create_host_path") is False)
            source = Path(mount["source"]).resolve()
            require(source == (root / mount["target"].rsplit("/", 1)[1]).resolve() and root in source.parents)
        require(gateway.get("image") == IMAGE and gateway.get("pull_policy") == "never")
        require(gateway.get("runtime") == "runc" and gateway.get("read_only") is True and gateway.get("init") is True)
        require(gateway.get("entrypoint") == ["python", "-I", "-B"]
                and gateway.get("command") == ["/app/scripts/review_gateway.py"])
        require(set(gateway["networks"]) == {"review_only", "browser_entry"})
        require(all(value is None or value == {} for value in service["networks"].values()))
        require(all(value is None or value == {} for value in gateway["networks"].values()))
        require(gateway.get("sysctls") == {"net.ipv4.ip_forward": "0", "net.ipv6.conf.all.forwarding": "0"})
        require(gateway.get("environment") == {"CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": "void"})
        require(gateway.get("tmpfs") == ["/tmp:rw,nosuid,nodev,size=16m"])
        require(gateway.get("cap_drop") == ["ALL"] and gateway.get("security_opt") == ["no-new-privileges:true"])
        require(gateway.get("logging", {}).get("driver") == "none" and not gateway.get("logging", {}).get("options"))
        require(not any(gateway.get(k) for k in ("build", "container_name", "deploy", "gpus", "devices",
            "device_requests", "device_cgroup_rules", "cap_add", "privileged", "env_file", "network_mode",
            "pid", "ipc", "secrets", "configs", "volumes_from", "links", "external_links",
            "extra_hosts", "dns", "dns_search", "dns_opt", "expose", "post_start", "pre_stop")))
        require(len(gateway["volumes"]) == 1)
        mount = gateway["volumes"][0]
        require(mount["type"] == "bind" and mount["target"] == "/app/scripts/review_gateway.py"
                and mount.get("read_only") is True and mount.get("bind", {}).get("create_host_path") is False)
        source = Path(mount["source"]).resolve()
        require(source == (root / "scripts" / "review_gateway.py").resolve() and root in source.parents)
    except SmokeFailure:
        raise
    except Exception:
        raise SmokeFailure("review_smoke_config_failed") from None


def check_publication(data):
    """Inspect only fixed port/state metadata, never environment or request data."""
    expected = [{"HostIp": "127.0.0.1", "HostPort": "8765"}]
    if not isinstance(data, dict):
        raise SmokeFailure("review_port_binding_failed")
    if data.get("requested") != {"8765/tcp": expected}:
        raise SmokeFailure("review_port_binding_failed")
    if not data.get("running"):
        raise SmokeFailure("review_gateway_not_running")
    if data.get("active") != {"8765/tcp": expected}:
        raise SmokeFailure("review_port_publication_failed")


def security_headers(response, expected_status):
    if response.status_code != expected_status:
        raise SmokeFailure("review_probe_security_failed")
    required = {"cache-control": "no-store", "x-frame-options": "DENY",
                "x-content-type-options": "nosniff", "referrer-policy": "no-referrer"}
    if any(response.headers.get(k) != value for k, value in required.items()):
        raise SmokeFailure("review_probe_security_failed")
    csp = response.headers.get("content-security-policy", "")
    if not all(value in csp for value in ("default-src 'none'", "frame-ancestors 'none'",
            "connect-src 'self'", "base-uri 'none'", "form-action 'self'", "object-src 'none'", "script-src 'nonce-")):
        raise SmokeFailure("review_probe_security_failed")
    if response.headers.get("permissions-policy") != "camera=(), microphone=(), geolocation=()":
        raise SmokeFailure("review_probe_security_failed")


def csrf_from(response):
    match = re.search(r"const csrf='([0-9a-f]{64})';", response.text)
    if match is None:
        raise SmokeFailure("review_probe_security_failed")
    return match[1]


def probe(passphrase, port=8765, client=None):
    """Host-side negative checks never send a valid grade submission."""
    owned = client is None
    client = client or httpx.Client(trust_env=False, timeout=3)
    base = f"http://127.0.0.1:{port}"
    try:
        page = client.get(base + "/")
        security_headers(page, 200)
        if "MODEL-FREE synthetic connectivity test" not in page.text:
            raise SmokeFailure("review_probe_security_failed")
        cookie = page.headers.get("set-cookie", "").lower()
        if "httponly" not in cookie or "samesite=strict" not in cookie:
            raise SmokeFailure("review_probe_security_failed")
        security_headers(client.get(base + "/item"), 403)
        response = client.post(base + "/login", json={"passphrase": passphrase},
            headers={"Origin": base, "X-CSRF-Token": csrf_from(page)})
        if response.status_code != 200:
            raise SmokeFailure("review_probe_authentication_failed")
        security_headers(response, 200)
        page = client.get(base + "/")
        security_headers(page, 200)
        csrf = csrf_from(page)
        response = client.get(base + "/item")
        security_headers(response, 200)
        item = response.json()
        if (item.get("state") != "review" or item.get("fixture_id") != "conditional"
                or item.get("precision") != "fp16" or item.get("track") != "drafting"
                or not item.get("answer", "").startswith("MODEL-FREE SYNTHETIC CONNECTIVITY TEST")
                or "verdict" in item):
            raise SmokeFailure("review_probe_item_changed")
        nonce = item["nonce"]
        for headers in ({"Host": "unexpected.invalid"}, {"Origin": "http://unexpected.invalid"}):
            security_headers(client.get(base + "/item", headers=headers), 403)
        headers = {"Origin": base, "X-CSRF-Token": csrf}
        for overrides in ({"X-CSRF-Token": ""}, {"X-CSRF-Token": "invalid"},
                          {"Origin": "http://unexpected.invalid"}, {"Host": "unexpected.invalid"}):
            security_headers(client.post(base + "/grade", json={"nonce": nonce, "action": "CORRECT"},
                                         headers={**headers, **overrides}), 403)
        stale = ("0" if nonce[0] != "0" else "1") + nonce[1:]
        security_headers(client.post(base + "/grade", json={"nonce": stale, "action": "CORRECT"}, headers=headers), 409)
        security_headers(client.post(base + "/grade", json={"nonce": nonce, "action": "INVALID"}, headers=headers), 409)
        after = client.get(base + "/item")
        security_headers(after, 200)
        if after.json().get("nonce") != nonce:
            raise SmokeFailure("review_probe_item_changed")
        security_headers(client.post(base + "/smoke/probe-confirm", json={"nonce": nonce}, headers=headers), 200)
        if client.get(base + "/item").json().get("nonce") != nonce:
            raise SmokeFailure("review_probe_item_changed")
    except SmokeFailure:
        raise
    except Exception:
        raise SmokeFailure("review_probe_unavailable") from None
    finally:
        if owned:
            client.close()


def serve(passphrase, port=8765, deadline=300, container_bind=False, report=lambda category: None,
          reviewer_factory=None, server_factory=None):
    """One fake worker, one item, real server/session/IPC, no quality score."""
    from agentic_llm_research_assistant.evaluation.human_review import ReviewSession, ReviewStopped, WorkerReviewer
    from agentic_llm_research_assistant.evaluation.quality_fixtures import fixtures
    from agentic_llm_research_assistant.evaluation.review_server import running_review_server
    until = monotonic() + deadline
    session = ReviewSession(passphrase, port, max(1, min(3600, int(deadline))))
    session.connectivity_test = True
    done = threading.Event()
    outcome = {"category": "review_browser_smoke_failed"}
    thread = reviewer = None
    failure = None
    try:
        with (server_factory or running_review_server)(session, container_bind=container_bind):
            channel = session.begin_worker("fp16", True)
            reviewer = (reviewer_factory or WorkerReviewer)(channel, "fp16")
            fixture = next(f for f in fixtures() if f.id == "conditional")
            record = SimpleNamespace(track="drafting", attempts=0, outcome="drafted", verdict="NOT_RUN",
                                     citations=[], attempt_records=[])
            def fake_worker():
                try:
                    reviewer.review(record, fixture, "MODEL-FREE SYNTHETIC CONNECTIVITY TEST: " + fixture.candidate)
                    outcome["category"] = "review_browser_smoke_passed"
                except ReviewStopped as exc:
                    outcome["category"] = {"review_cancelled": "review_browser_cancelled",
                        "review_timeout": "review_browser_deadline"}.get(exc.reason, "review_browser_smoke_failed")
                except BaseException:
                    outcome["category"] = "review_browser_smoke_failed"
                finally:
                    try:
                        reviewer.close()
                    except BaseException:
                        outcome["category"] = "review_smoke_cleanup_failed"
                    finally:
                        done.set()
            thread = threading.Thread(target=fake_worker, daemon=True)
            thread.start()
            try:
                # Wait until the single item is ready before inviting the host probe.
                while session._pending is None and not done.is_set() and monotonic() < until:
                    done.wait(.02)
                if not done.is_set() and session._pending is not None:
                    report("review_browser_smoke_ready")
                if not done.wait(max(0, until - monotonic())):
                    failure = "review_browser_deadline"
            finally:
                session.end_worker()
                thread.join(timeout=5)
                if thread.is_alive():
                    failure = "review_smoke_cleanup_failed"
    finally:
        try:
            session.close()
        except BaseException:
            failure = "review_smoke_cleanup_failed"
        if reviewer is not None and (thread is None or not thread.is_alive()):
            try:
                reviewer.close()
            except BaseException:
                failure = "review_smoke_cleanup_failed"
        if thread is not None and thread.is_alive():
            failure = "review_smoke_cleanup_failed"
        if session._pending is not None or session._password:
            failure = "review_smoke_cleanup_failed"
    if failure:
        raise SmokeFailure(failure)
    if outcome["category"] == "review_browser_smoke_passed" and not getattr(session, "connectivity_probe_verified", False):
        raise SmokeFailure("review_probe_required")
    if outcome["category"] != "review_browser_smoke_passed":
        raise SmokeFailure(outcome["category"])
