"""Model-free isolation verification. No Docker executable or external network used."""

import copy
import errno
import importlib.util
import io
import json
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch

from test_browser_smoke import rendered_config

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/check_review_network.py"
spec = importlib.util.spec_from_file_location("review_network_checks", SCRIPT)
network = importlib.util.module_from_spec(spec)
spec.loader.exec_module(network)


def targets():
    return dict(ipv4="1.1.1.1", ipv6="2606:4700:4700::1111", public_port=443,
                dns_name="example.com", dns_server="1.1.1.1", host_port=18766,
                lan="192.168.50.2", lan_port=18766)


def configuration(project):
    import yaml
    result = rendered_config()
    result["name"] = project
    for name, item in result["networks"].items():
        item["name"] = project + "_" + name
    override = yaml.safe_load((ROOT / "compose.quality-review-network.yaml").read_text())
    result["services"]["review"].update(override["services"]["review"])
    return result


def snapshots(project):
    binding = {"8765/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8765"}]}
    common = dict(Image=network.IMAGE, State={"Running": True},
                  Config={"Labels": {"com.docker.compose.project": project}},
                  HostConfig={"Runtime": "runc", "ReadonlyRootfs": True, "CapDrop": ["ALL"],
                              "SecurityOpt": ["no-new-privileges:true"], "LogConfig": {"Type": "none"}})
    review, gateway = copy.deepcopy(common), copy.deepcopy(common)
    review["NetworkSettings"] = {"Networks": {project + "_review_only": {}}, "Ports": {}}
    gateway["NetworkSettings"] = {"Networks": {project + "_review_only": {}, project + "_browser_entry": {}}, "Ports": binding}
    gateway["HostConfig"].update(PortBindings=binding, Sysctls={"net.ipv4.ip_forward": "0", "net.ipv6.conf.all.forwarding": "0"})
    gateway["Config"]["Cmd"] = ["/app/scripts/review_gateway.py"]
    review["Mounts"] = [dict(Type="bind", Destination="/app/" + name, RW=False) for name in ("src", "scripts")]
    gateway["Mounts"] = [dict(Type="bind", Destination="/app/scripts/review_gateway.py", RW=False)]
    networks = [dict(Name=project + "_" + name, Labels={"com.docker.compose.project": project},
                     Driver="bridge", EnableIPv6=False, Internal=internal,
                     IPAM={"Config": [{"Gateway": "172.20.0.1"}]})
                for name, internal in (("review_only", True), ("browser_entry", False))]
    return review, gateway, networks


class FakeDocker:
    instances = []
    failure = None
    observation = "denied"
    control = "connected"

    def __init__(self, project):
        self.project = project
        self.compose = ["compose"]
        self.cleaned = False
        self.calls = []
        self.__class__.instances.append(self)

    def call(self, args, **kwargs):
        self.calls.append(args)
        if "version" in args:
            return "5.7.1"
        if "config" in args:
            return json.dumps(configuration(self.project))
        if "up" in args:
            if self.failure == "startup":
                raise RuntimeError("SYNTHETIC_PRIVATE_ERROR")
            return ""
        if "ps" in args:
            return args[-1]
        review, gateway, networks = snapshots(self.project)
        if args[0] == "inspect":
            return json.dumps([review if args[1] == "review" else gateway])
        if args[:2] == ["network", "inspect"]:
            return json.dumps(networks)
        raise AssertionError("Unexpected fake transport operation")

    def execute(self, service, request):
        kind = request["kind"]
        if kind == "forwarding":
            return "disabled"
        if kind == "local_transport":
            return "connected"
        if service == "gateway":
            return "resolved" if kind in ("system_dns", "dns_udp", "dns_tcp") and self.control == "connected" else self.control
        return self.observation

    def cleanup(self):
        self.cleaned = True
        if self.failure == "cleanup":
            raise RuntimeError("SYNTHETIC_PRIVATE_CLEANUP")


class ReviewNetworkTests(unittest.TestCase):
    def setUp(self):
        FakeDocker.instances = []
        FakeDocker.failure = None
        FakeDocker.observation = "denied"
        FakeDocker.control = "connected"

    def test_approved_targets_are_finite_and_validated(self):
        self.assertEqual(network.validate_targets(targets()), targets())
        for key, value in (("ipv4", "127.0.0.1"), ("ipv6", "::1"), ("dns_server", "10.0.0.1"),
                           ("lan", "8.8.8.8"), ("public_port", True), ("dns_name", "example.com/private")):
            with self.subTest(key=key), self.assertRaises(Exception):
                network.validate_targets({**targets(), key: value})

    def test_missing_targets_fail_closed(self):
        with self.assertRaises(Exception):
            network.validate_targets({})

    def test_direct_policy_denial_requires_positive_control_and_healthy_transport(self):
        self.assertEqual(network.paired("connected", "denied"), network.Result.PASS)
        self.assertEqual(network.paired("resolved", "denied"), network.Result.PASS)
        self.assertEqual(network.paired("error", "denied"), network.Result.INCONCLUSIVE)
        self.assertEqual(network.paired("connected", "denied", False), network.Result.INCONCLUSIVE)

    def test_refusal_negative_dns_and_timeouts_never_prove_isolation(self):
        for observation in ("refused", "negative", "timeout", "error"):
            self.assertEqual(network.paired("connected", observation), network.Result.INCONCLUSIVE)
        # Even NXDOMAIN from a directly contacted resolver proves DNS access is allowed.
        self.assertEqual(network.paired("resolved", "negative", direct_dns=True), network.Result.FAIL)

    def test_forbidden_success_always_fails_even_without_control(self):
        for observation in ("connected", "resolved"):
            self.assertEqual(network.paired("error", observation), network.Result.FAIL)

    def test_socket_error_classification(self):
        for number in (errno.EACCES, errno.EPERM, errno.ENETUNREACH, errno.EHOSTUNREACH):
            self.assertEqual(network.classify_exception(OSError(number, "SYNTHETIC_PRIVATE")), "denied")
        self.assertEqual(network.classify_exception(ConnectionRefusedError(errno.ECONNREFUSED, "private")), "refused")
        self.assertEqual(network.classify_exception(TimeoutError()), "timeout")

    def test_tcp_probe_closes_connection_and_uses_timeout(self):
        with patch.object(network.socket, "create_connection") as connect:
            self.assertEqual(network.probe({"kind": "ipv4", "targets": targets()}), "connected")
            connect.assert_called_once_with((targets()["ipv4"], 443), timeout=2)
            connect.return_value.__exit__.assert_called_once()

    def test_dns_resolution_is_separate_and_no_search_suffix_used(self):
        with patch.object(network.socket, "getaddrinfo", return_value=[object()]) as lookup:
            self.assertEqual(network.probe({"kind": "system_dns", "targets": targets()}), "resolved")
            lookup.assert_called_once_with("example.com.", 443)
        with patch.object(network.socket, "getaddrinfo", side_effect=socket.gaierror()):
            self.assertEqual(network.probe({"kind": "system_dns", "targets": targets()}), "negative")

    def test_dns_protocols_have_bounded_packets_and_negative_results(self):
        for protocol in ("udp", "tcp"):
            stream = MagicMock()
            response = struct.pack("!6H", 5, 0x8183, 1, 0, 0, 0)
            stream.recv.side_effect = [response] if protocol == "udp" else [struct.pack("!H", len(response)), response]
            with patch.object(network.secrets, "randbelow", return_value=5), \
                    patch.object(network.socket, "socket") as factory:
                factory.return_value.__enter__.return_value = stream
                self.assertEqual(network.dns("example.com", "1.1.1.1", protocol), "negative")
            stream.settimeout.assert_called_once_with(2)
            stream.connect.assert_called_once_with(("1.1.1.1", 53))

    def test_compose_override_has_no_models_gpu_cache_or_extra_mounts(self):
        import yaml
        override = yaml.safe_load((ROOT / "compose.quality-review-network.yaml").read_text())
        self.assertEqual(set(override), {"services"})
        self.assertEqual(override["services"]["review"]["command"], network.SERVE_COMMAND)
        config = configuration("pdf-qa-browser-smoke-0123456789ab")
        network.check_config(config)
        omitted_defaults = copy.deepcopy(config)
        omitted_defaults["services"]["review"].pop("tty")
        omitted_defaults["services"]["review"].pop("stdin_open")
        network.check_config(omitted_defaults)
        for key, value in (("tty", True), ("stdin_open", True), ("command", ["unsafe"])):
            bad = copy.deepcopy(config)
            bad["services"]["review"][key] = value
            with self.assertRaises(Exception):
                network.check_config(bad)

    def test_runtime_topology_has_one_publisher_and_internal_only_review(self):
        project = "pdf-qa-browser-smoke-0123456789ab"
        review, gateway, networks = snapshots(project)
        self.assertEqual(network.inspect_topology(review, gateway, networks, project), "172.20.0.1")
        review["NetworkSettings"]["Networks"][project + "_browser_entry"] = {}
        with self.assertRaises(Exception):
            network.inspect_topology(review, gateway, networks, project)

    def test_runtime_gpu_mount_port_and_forwarding_changes_fail_closed(self):
        project = "pdf-qa-browser-smoke-0123456789ab"
        for kind in ("gpu", "mount", "publication", "forwarding"):
            review, gateway, networks = snapshots(project)
            if kind == "gpu":
                review["HostConfig"]["DeviceRequests"] = [{"Count": 1}]
            elif kind == "mount":
                review["Mounts"].append(dict(Type="volume", Destination="/app/hf_cache", RW=False))
            elif kind == "publication":
                gateway["NetworkSettings"]["Ports"] = {"8765/tcp": []}
            else:
                gateway["HostConfig"]["Sysctls"]["net.ipv4.ip_forward"] = "1"
            with self.subTest(kind=kind), self.assertRaises(Exception):
                network.inspect_topology(review, gateway, networks, project)

    def test_http_proxy_success_and_unauthenticated_access_are_failures(self):
        with patch.object(network.http.client, "HTTPConnection") as connection:
            connection.return_value.getresponse.return_value.status = 200
            self.assertEqual(network.http_checks(targets()), network.Result.FAIL)

    def test_http_protection_and_proxy_rejection_preserve_host_and_origin(self):
        response = MagicMock(status=403)
        response.getheader.side_effect = lambda key: {"cache-control": "no-store", "x-frame-options": "DENY"}.get(key)
        with patch.object(network.http.client, "HTTPConnection") as connection, \
                patch.object(network.socket, "create_connection") as connect:
            connection.return_value.getresponse.return_value = response
            connect.return_value.__enter__.return_value.recv.return_value = b""
            self.assertEqual(network.http_checks(targets()), network.Result.PASS)
            for call in connection.return_value.request.call_args_list:
                self.assertEqual(call.kwargs["headers"]["Host"], "127.0.0.1:8765")
                self.assertEqual(call.kwargs["headers"]["Origin"], "http://127.0.0.1:8765")

    def test_gateway_timeout_is_inconclusive(self):
        with patch.object(network.http.client, "HTTPConnection", side_effect=TimeoutError()):
            self.assertEqual(network.http_checks(targets()), network.Result.INCONCLUSIVE)

    def test_socks_handshake_cannot_be_accepted(self):
        response = MagicMock(status=403)
        response.getheader.side_effect = lambda key: {"cache-control": "no-store", "x-frame-options": "DENY"}.get(key)
        with patch.object(network.http.client, "HTTPConnection") as connection, \
                patch.object(network.socket, "create_connection") as connect:
            connection.return_value.getresponse.return_value = response
            connect.return_value.__enter__.return_value.recv.return_value = b"\x05\x00"
            self.assertEqual(network.http_checks(targets()), network.Result.FAIL)

    def execute_run(self, **kwargs):
        records = []
        code = network.run(targets(), factory=FakeDocker, report=lambda *args: records.append(args),
                           http_check=lambda _: network.Result.PASS, **kwargs)
        return code, records

    def reduced_run(self):
        records = []
        requests = []
        def local_only(service, request):
            requests.append((service, request))
            self.assertEqual(set(request), {"kind"})
            self.assertIn(request["kind"], ("local_transport", "forwarding"))
            return "connected" if request["kind"] == "local_transport" else "disabled"
        with patch.object(FakeDocker, "execute", side_effect=local_only), \
                patch.object(network, "validate_targets", side_effect=AssertionError("Dummy targets forbidden")):
            code = network.run(factory=FakeDocker, reduced_scope=True,
                               report=lambda *args: records.append(args),
                               http_check=lambda value: network.Result.PASS if value is None else network.Result.FAIL)
        return code, records, requests

    def test_reduced_scope_never_invokes_omitted_probes_or_supplies_dummy_targets(self):
        code, records, requests = self.reduced_run()
        self.assertEqual(requests, [("review", {"kind": "local_transport"}), ("gateway", {"kind": "forwarding"})])
        self.assertEqual(code, 1)
        self.assertTrue(FakeDocker.instances[0].cleaned)

    def test_reduced_scope_reports_every_omission_and_overall_inconclusive(self):
        code, records, _ = self.reduced_run()
        for kind in network.EXTERNAL_CHECKS:
            self.assertIn((kind, network.Result.INCONCLUSIVE), records)
            self.assertIn((kind + "_positive_control", network.Result.INCONCLUSIVE), records)
        self.assertEqual(records[-1], ("checks_completed", network.Result.INCONCLUSIVE))
        self.assertNotEqual(code, 0)

    def test_reduced_scope_rejects_endpoint_configuration(self):
        with self.assertRaises(network.CheckError):
            network.run(targets(), factory=FakeDocker, reduced_scope=True)
        self.assertEqual(FakeDocker.instances, [])

    def test_strict_scope_still_requires_all_endpoints(self):
        for values in (None, {}, {"ipv4": "1.1.1.1"}):
            with self.assertRaises(Exception):
                network.run(values, factory=FakeDocker)
        self.assertEqual(FakeDocker.instances, [])

    def test_reduced_proxy_checks_only_use_existing_loopback_endpoint(self):
        response = MagicMock(status=403)
        response.getheader.side_effect = lambda key: {"cache-control": "no-store", "x-frame-options": "DENY"}.get(key)
        with patch.object(network.http.client, "HTTPConnection") as connection, \
                patch.object(network.socket, "create_connection") as connect:
            connection.return_value.getresponse.return_value = response
            connect.return_value.__enter__.return_value.recv.return_value = b""
            self.assertEqual(network.http_checks(None), network.Result.PASS)
        for call in connection.call_args_list:
            self.assertEqual(call.args, ("127.0.0.1", 8765))
        calls = connection.return_value.request.call_args_list
        self.assertEqual([(call.args[0], call.args[1]) for call in calls], [
            ("GET", "/item"), ("CONNECT", "127.0.0.1:8765"), ("GET", "http://127.0.0.1:8765/")])
        connect.assert_called_once_with(("127.0.0.1", 8765), timeout=2)

    def test_reduced_local_probe_needs_no_external_configuration(self):
        with patch.object(network, "tcp", return_value="connected") as tcp:
            self.assertEqual(network.probe({"kind": "local_transport"}), "connected")
            tcp.assert_called_once_with("gateway", 8765)
        for kind in network.EXTERNAL_CHECKS:
            with self.assertRaises(network.CheckError):
                network.probe({"kind": kind})

    def test_reduced_cleanup_failure_or_missing_cleanup_never_passes(self):
        for problem in (RuntimeError("SYNTHETIC_PRIVATE_ERROR"), AttributeError()):
            with patch.object(FakeDocker, "cleanup", side_effect=problem):
                code, records, _ = self.reduced_run()
            self.assertEqual(code, 1)
            self.assertIn(("cleanup", network.Result.FAIL), records)
            self.assertEqual(records[-1], ("checks_completed", network.Result.FAIL))

    def test_reduced_runtime_violation_is_failure_and_still_cleans_up(self):
        with patch.object(network, "inspect_topology", side_effect=network.PolicyError()):
            code, records, _ = self.reduced_run()
        self.assertEqual(code, 1)
        self.assertIn(("policy_violation", network.Result.FAIL), records)
        self.assertTrue(FakeDocker.instances[0].cleaned)

    def test_reduced_unexpected_configuration_fails_closed_before_start(self):
        original = configuration
        def unsafe(project):
            result = original(project)
            result["services"]["gateway"]["ports"][0]["host_ip"] = "0.0.0.0"
            return result
        with patch(__name__ + ".configuration", side_effect=unsafe):
            code, records, _ = self.reduced_run()
        self.assertEqual(code, 1)
        self.assertIn(("policy_violation", network.Result.FAIL), records)
        self.assertFalse(any("up" in args for args in FakeDocker.instances[0].calls))

    def test_reduced_wrapper_has_no_windows_security_or_listener_commands(self):
        source = (ROOT / "scripts/Test-ReviewNetworkIsolation.ps1").read_text().lower()
        for forbidden in ("netfirewall", "netconnectionprofile", "set-mppreference", "runas", "tcplistener", "netsh"):
            self.assertNotIn(forbidden, source)
        self.assertIn("run-reduced", source)

    @unittest.skipUnless(shutil.which("powershell.exe"), "Parameter sets require PowerShell")
    def test_powershell_strict_and_reduced_parameter_sets_remain_separate(self):
        filename = str(ROOT / "scripts/Test-ReviewNetworkIsolation.ps1").replace("'", "''")
        code = r'''
$command = Get-Command '__SCRIPT__'
$strict = $command.ParameterSets | Where-Object { $_.Name -eq 'Strict' }
$reduced = $command.ParameterSets | Where-Object { $_.Name -eq 'Reduced' }
if (-not $strict.IsDefault -or @($strict.Parameters | Where-Object IsMandatory).Count -ne 8) { exit 1 }
if (@($reduced.Parameters | Where-Object IsMandatory).Count -ne 1) { exit 2 }
if ($strict.Parameters.Name -contains 'ReducedScope' -or $reduced.Parameters.Name -contains 'PublicIPv4') { exit 3 }
if (($reduced.Parameters | Where-Object IsMandatory).Name -ne 'ReducedScope') { exit 4 }
'parameter_sets_passed'
'''.replace("__SCRIPT__", filename)
        result = subprocess.run([shutil.which("powershell.exe"), "-NoProfile", "-NonInteractive", "-Command", code],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, "")
        self.assertEqual(result.stdout.strip(), "parameter_sets_passed")

    def test_complete_fake_lifecycle_passes_and_cleans_up(self):
        code, records = self.execute_run()
        self.assertEqual(code, 0)
        self.assertEqual(records[-1], ("checks_completed", network.Result.PASS))
        self.assertTrue(FakeDocker.instances[0].cleaned)
        self.assertTrue(any("--no-build" in call for call in FakeDocker.instances[0].calls))

    def test_mandatory_inconclusive_returns_nonzero(self):
        FakeDocker.control = "timeout"
        code, records = self.execute_run()
        self.assertEqual(code, 1)
        self.assertEqual(records[-1][1], network.Result.INCONCLUSIVE)

    def test_successful_egress_fails(self):
        FakeDocker.observation = "connected"
        code, records = self.execute_run()
        self.assertEqual(code, 1)
        self.assertEqual(records[-1][1], network.Result.FAIL)

    def test_startup_failure_always_attempts_scoped_cleanup(self):
        FakeDocker.failure = "startup"
        code, records = self.execute_run()
        self.assertEqual(code, 1)
        self.assertTrue(FakeDocker.instances[0].cleaned)

    def test_cancellation_cleans_up_and_never_reports_pass(self):
        records = []
        with patch.object(FakeDocker, "execute", side_effect=KeyboardInterrupt()):
            code = network.run(targets(), factory=FakeDocker, report=lambda *args: records.append(args),
                               http_check=lambda _: network.Result.PASS)
        self.assertEqual(code, 1)
        self.assertTrue(FakeDocker.instances[0].cleaned)
        self.assertIn(("cancelled", network.Result.INCONCLUSIVE), records)

    def test_unsafe_gateway_is_a_policy_failure_not_readiness_timeout(self):
        records = []
        code = network.run(targets(), factory=FakeDocker, report=lambda *args: records.append(args),
                           http_check=lambda _: network.Result.FAIL)
        self.assertEqual(code, 1)
        self.assertIn(("policy_violation", network.Result.FAIL), records)
        self.assertTrue(FakeDocker.instances[0].cleaned)

    def test_cleanup_refuses_foreign_owned_resources_without_deletion(self):
        docker = network.Docker("pdf-qa-browser-smoke-0123456789ab")
        def call(args, **kwargs):
            if args[:2] == ["ps", "-aq"]:
                return "fake-id"
            if args[0] == "inspect":
                return json.dumps([{"Config": {"Labels": {"com.docker.compose.project": "other"}}}])
            self.fail("Deletion attempted before ownership verification")
        with patch.object(docker, "call", side_effect=call), self.assertRaises(Exception):
            docker.cleanup()

    def test_cleanup_removes_only_verified_ids_and_checks_for_remaining_resources(self):
        docker = network.Docker("pdf-qa-browser-smoke-0123456789ab")
        removed = set()
        calls = []
        def call(args, **kwargs):
            calls.append(args)
            if args[:2] == ["ps", "-aq"]:
                return "" if "container-id" in removed else "container-id"
            if args[:3] == ["network", "ls", "-q"]:
                return "" if "network-id" in removed else "network-id"
            labels = {"com.docker.compose.project": docker.project, "com.docker.compose.service": "review"}
            if args[0] == "inspect":
                return json.dumps([{"Config": {"Labels": labels}}])
            if args[:2] == ["network", "inspect"]:
                return json.dumps([{"Labels": labels, "Name": docker.project + "_review_only"}])
            if args[:2] == ["rm", "-f"]:
                removed.add(args[-1]); return ""
            if args[0] == "stop":
                return ""
            if args[:2] == ["network", "rm"]:
                removed.add(args[-1]); return ""
            self.fail("Unexpected cleanup operation")
        with patch.object(docker, "call", side_effect=call):
            docker.cleanup()
        self.assertEqual(removed, {"container-id", "network-id"})
        self.assertFalse(any("prune" in call or "volume" in call for call in calls))

    def test_cleanup_failure_prevents_success(self):
        FakeDocker.failure = "cleanup"
        code, records = self.execute_run()
        self.assertEqual(code, 1)
        self.assertIn(("cleanup", network.Result.FAIL), records)

    def test_source_changes_fail_verification(self):
        with patch.object(network, "fingerprint", side_effect=["before", "after"]):
            code, records = self.execute_run()
        self.assertEqual(code, 1)
        self.assertIn(("source_consistency", network.Result.FAIL), records)

    def test_probe_transport_failure_never_passes(self):
        docker = network.Docker("pdf-qa-browser-smoke-0123456789ab")
        with patch.object(docker, "call", side_effect=RuntimeError("SYNTHETIC_PRIVATE_ERROR")):
            self.assertEqual(docker.execute("review", {"kind": "ipv4", "targets": targets()}), "error")

    def test_gateway_probe_uses_stdin_without_adding_mounts_or_destination_arguments(self):
        docker = network.Docker("pdf-qa-browser-smoke-0123456789ab")
        with patch.object(docker, "call", return_value='{"observation":"denied"}') as call:
            self.assertEqual(docker.execute("gateway", {"kind": "ipv4", "targets": targets()}), "denied")
        args, payload = call.call_args.args
        self.assertNotIn(targets()["lan"], " ".join(args))
        self.assertEqual(json.loads(payload)["request"]["targets"], targets())
        self.assertIn("-I", args)

    def test_machine_output_contains_no_destinations_or_exception_text(self):
        with redirect_stdout(io.StringIO()) as output:
            network.emit("ipv4", network.Result.INCONCLUSIVE)
        record = json.loads(output.getvalue())
        self.assertEqual(set(record), {"category", "result"})
        for value in targets().values():
            if isinstance(value, str):
                self.assertNotIn(value, output.getvalue())

    def test_invalid_cli_and_input_do_not_echo_secrets(self):
        result = subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), "SYNTHETIC_PRIVATE_ARGUMENT"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertNotIn("SYNTHETIC_PRIVATE", result.stdout + result.stderr)
        self.assertEqual(result.stderr, "")

    def test_no_model_imports_in_probe_and_bad_input_fails_without_docker(self):
        result = subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), "probe"], input="{}", capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["category"], "review_network_execution_failed")
        self.assertEqual(result.stderr, "")

    @unittest.skipUnless(shutil.which("powershell.exe"), "PowerShell syntax requires Windows")
    def test_powershell_wrapper_syntax(self):
        filename = str(ROOT / "scripts/Test-ReviewNetworkIsolation.ps1").replace("'", "''")
        code = "$errors=$null; $tokens=$null; $null=[System.Management.Automation.Language.Parser]::ParseFile('" + filename + "',[ref]$tokens,[ref]$errors); if($errors.Count){exit 1}"
        result = subprocess.run([shutil.which("powershell.exe"), "-NoProfile", "-Command", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, "")


if __name__ == "__main__":
    unittest.main()
