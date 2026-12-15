"""Offline smoke verification: fixed fixtures, real ASGI guards, fake workers."""

import base64
import importlib.util
import io
import json
import shutil
import socket
import subprocess
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import yaml
from fastapi.testclient import TestClient

from agentic_llm_research_assistant.evaluation import browser_smoke as smoke
from agentic_llm_research_assistant.evaluation.human_review import GradeSubmission, ReviewRequest, ReviewSession, ReviewStopped
from agentic_llm_research_assistant.evaluation.review_server import create_review_app

ROOT = Path(__file__).resolve().parents[1]


def rendered_config():
    """Model the documented reset/override operations; real rendering is checked before launch."""
    class Loader(yaml.SafeLoader):
        pass
    Loader.add_constructor("!reset", lambda loader, node: None)
    Loader.add_constructor("!override", lambda loader, node: loader.construct_sequence(node, deep=True))
    base = yaml.safe_load((ROOT / "compose.quality-review.yaml").read_text())
    override = yaml.load((ROOT / "compose.quality-review-smoke.yaml").read_text(), Loader=Loader)
    service = base["services"]["review"]
    for key, value in override["services"]["review"].items():
        if key == "environment":
            service[key].update(value)
        elif value is None:
            service.pop(key, None)
        else:
            service[key] = value
    base.pop("volumes")
    service["image"] = smoke.IMAGE
    service["networks"] = {"review_only": None}
    gateway = base["services"]["gateway"]
    gateway["image"] = smoke.IMAGE
    gateway["ports"] = [{"host_ip": "127.0.0.1", "published": "8765", "target": 8765, "protocol": "tcp"}]
    gateway["networks"] = {"review_only": None, "browser_entry": None}
    for mount in service["volumes"] + gateway["volumes"]:
        mount["source"] = str((ROOT / mount["source"]).resolve())
    base["name"] = "pdf-qa-browser-smoke-0123456789ab"
    base["networks"]["review_only"]["name"] = base["name"] + "_review_only"
    base["networks"]["browser_entry"]["name"] = base["name"] + "_browser_entry"
    return base


class BrowserSmokeTests(unittest.TestCase):
    def test_static_override_removes_gpu_cache_and_preserves_network(self):
        configuration = rendered_config()
        smoke.check_config(configuration, ROOT)
        self.assertEqual(configuration["networks"]["review_only"]["internal"], True)
        self.assertNotIn("volumes", configuration)
        self.assertNotIn("deploy", configuration["services"]["review"])

    def test_config_rejects_missing_or_unsafe_settings(self):
        bad = []
        bad.append({})
        for key in ("read_only", "runtime", "environment", "command", "volumes"):
            c = rendered_config()
            c["services"]["review"].pop(key)
            bad.append(c)
        for key, value in (("deploy", {"resources": {"reservations": {"devices": [{"capabilities": ["gpu"]}]}}}),
                           ("gpus", "all"), ("privileged", True), ("network_mode", "host"),
                           ("devices", ["/dev/nvidia0"]), ("command", ["scripts/evaluate_answer_quality.py"]),
                           ("container_name", "production"), ("env_file", [".env"])):
            c = rendered_config(); c["services"]["review"][key] = value; bad.append(c)
        c = rendered_config(); c["services"]["gateway"]["ports"][0]["host_ip"] = "0.0.0.0"; bad.append(c)
        c = rendered_config(); c["services"]["review"]["ports"] = c["services"]["gateway"]["ports"]; bad.append(c)
        c = rendered_config(); c["services"]["review"]["volumes"][0]["read_only"] = False; bad.append(c)
        c = rendered_config(); c["services"]["review"]["volumes"][0]["source"] = str(ROOT.parent); bad.append(c)
        c = rendered_config(); c["networks"]["review_only"]["internal"] = False; bad.append(c)
        c = rendered_config(); c["networks"]["review_only"]["name"] = "production"; bad.append(c)
        c = rendered_config(); c["volumes"] = {"cache": {}}; bad.append(c)
        c = rendered_config(); c["services"]["review"]["environment"]["HF_TOKEN"] = "SYNTHETIC_PRIVATE"; bad.append(c)
        for configuration in bad:
            with self.assertRaises(smoke.SmokeFailure) as caught:
                smoke.check_config(configuration, ROOT)
            self.assertEqual(str(caught.exception), "review_smoke_config_failed")

    def session_client(self):
        session = ReviewSession("synthetic-smoke-passphrase", 8765, 5)
        session.connectivity_test = True
        client = TestClient(create_review_app(session), base_url="http://127.0.0.1:8765")
        executor = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(executor.shutdown, wait=True)
        self.addCleanup(session.close)
        self.addCleanup(client.close)
        channel = session.begin_worker("fp16", True)
        item = ReviewRequest(fixture_id="conditional", precision="fp16", track="drafting", outcome="answer",
                             answer="MODEL-FREE SYNTHETIC CONNECTIVITY TEST: synthetic private draft")
        future = executor.submit(session.review, item, channel.key)
        for _ in range(100):
            if session.current()["state"] == "review":
                return session, client, future
            time.sleep(.005)
        self.fail("Fake item not ready")

    def test_host_probe_uses_real_asgi_auth_and_never_consumes_valid_item(self):
        session, client, future = self.session_client()
        nonce = session.current()["nonce"]
        smoke.probe("synthetic-smoke-passphrase", client=client)
        self.assertTrue(session.connectivity_probe_verified)
        self.assertEqual(session.current()["nonce"], nonce)
        self.assertFalse(future.done())
        session.submit(GradeSubmission(nonce=nonce, action="SKIP"))
        self.assertEqual(future.result(timeout=2)["grade"], "UNGRADED")
        with self.assertRaises(Exception):
            session.submit(GradeSubmission(nonce=nonce, action="CORRECT"))

    def test_probe_wrong_password_fails_without_private_output(self):
        session, client, future = self.session_client()
        with self.assertRaises(smoke.SmokeFailure) as caught:
            smoke.probe("incorrect-synthetic-passphrase", client=client)
        self.assertEqual(str(caught.exception), "review_probe_authentication_failed")
        self.assertFalse(future.done())

    def test_probe_confirmation_is_smoke_only_authenticated_and_nonce_bound(self):
        session, client, future = self.session_client()
        nonce = session.current()["nonce"]
        session.connectivity_test = False
        self.assertEqual(client.post("/smoke/probe-confirm", json={"nonce": nonce}).status_code, 404)
        session.connectivity_test = True
        self.assertEqual(client.post("/smoke/probe-confirm", json={"nonce": nonce}).status_code, 403)
        smoke.probe("synthetic-smoke-passphrase", client=client)
        session.submit(GradeSubmission(nonce=nonce, action="SKIP"))
        future.result(timeout=2)
        response = client.post("/smoke/probe-confirm", json={"nonce": nonce}, headers={
            "Origin": "http://127.0.0.1:8765", "X-CSRF-Token": session.csrf})
        self.assertEqual(response.status_code, 409)

    def test_probe_detects_origin_and_csrf_bypasses(self):
        for bypass in ("origin", "csrf", "nonce"):
            session, client, future = self.session_client()
            original_get, original_post = client.get, client.post
            def get(url, **kwargs):
                if bypass == "origin" and kwargs.get("headers", {}).get("Origin"):
                    response = original_get(url)
                    return response
                return original_get(url, **kwargs)
            def post(url, **kwargs):
                headers = kwargs.get("headers", {})
                if url.endswith("/grade") and ((bypass == "csrf" and headers.get("X-CSRF-Token") == "invalid")
                        or (bypass == "nonce" and kwargs["json"]["nonce"] != session.current()["nonce"])):
                    response = original_get("http://127.0.0.1:8765/item")
                    return response
                return original_post(url, **kwargs)
            with patch.object(client, "get", side_effect=get), patch.object(client, "post", side_effect=post):
                with self.assertRaises(smoke.SmokeFailure) as caught:
                    smoke.probe("synthetic-smoke-passphrase", client=client)
            self.assertEqual(caught.exception.category, "review_probe_security_failed")
            self.assertFalse(future.done())

    def test_probe_rejects_missing_headers_and_transport_errors(self):
        import httpx
        response = httpx.Response(200, headers={"cache-control": "no-store"})
        with self.assertRaises(smoke.SmokeFailure):
            smoke.security_headers(response, 200)
        class Broken:
            def get(self, *args, **kwargs):
                raise RuntimeError("SYNTHETIC_PRIVATE_EXCEPTION")
        with self.assertRaises(smoke.SmokeFailure) as caught:
            smoke.probe("synthetic-smoke-passphrase", client=Broken())
        self.assertEqual(str(caught.exception), "review_probe_unavailable")

    def fake_serve(self, action="CORRECT", deadline=2, close_fails=False, probe_verified=True):
        sessions, reports = [], []
        @contextmanager
        def server(session, **kwargs):
            sessions.append(session)
            yield
        class Reviewer:
            def __init__(self, channel, precision):
                self.channel = channel
            def review(self, record, fixture, text):
                result = sessions[0].review(ReviewRequest(fixture_id=fixture.id, precision="fp16", track=record.track,
                    outcome="answer", answer=text), self.channel.key)
                if result["reason"]:
                    raise ReviewStopped(result["reason"])
                return result["grade"]
            def close(self):
                if close_fails:
                    raise RuntimeError("SYNTHETIC_PRIVATE_EXCEPTION")
        def report(category):
            reports.append(category)
            if action is not None:
                sessions[0].connectivity_probe_verified = probe_verified
                item = sessions[0].current()
                sessions[0].submit(GradeSubmission(nonce=item["nonce"], action=action))
        try:
            smoke.serve("synthetic-smoke-passphrase", deadline=deadline, report=report,
                        server_factory=server, reviewer_factory=Reviewer)
        finally:
            if sessions:
                self.assertIsNone(sessions[0]._pending)
                self.assertEqual(sessions[0]._password, b"")
        return reports

    def test_explicit_browser_submission_and_skip_do_not_create_quality_scores(self):
        for action in ("CORRECT", "SKIP"):
            self.assertEqual(self.fake_serve(action), ["review_browser_smoke_ready"])

    def test_cancel_and_deadline_release_content_and_never_pass(self):
        for action, deadline, category in (("CANCEL", 2, "review_browser_cancelled"),
                                           (None, .1, "review_browser_deadline")):
            with self.assertRaises(smoke.SmokeFailure) as caught:
                self.fake_serve(action, deadline)
            self.assertEqual(caught.exception.category, category)

    def test_cleanup_failure_is_separate_and_cannot_pass(self):
        with self.assertRaises(smoke.SmokeFailure) as caught:
            self.fake_serve(close_fails=True)
        self.assertEqual(caught.exception.category, "review_smoke_cleanup_failed")

    def test_browser_grade_without_successful_host_probe_cannot_pass(self):
        with self.assertRaises(smoke.SmokeFailure) as caught:
            self.fake_serve(probe_verified=False)
        self.assertEqual(caught.exception.category, "review_probe_required")

    def test_cli_help_and_config_check_are_model_free(self):
        script = str(ROOT / "scripts/smoke_review_browser.py")
        result = subprocess.run([sys.executable, "-B", script, "--help"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        result = subprocess.run([sys.executable, "-B", script, "check-config"], input=json.dumps(rendered_config()),
                                capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stdout)["category"], "review_smoke_config_passed")
        self.assertEqual(result.stderr, "")

    def test_cli_model_import_guard_blocks_torch_without_importing_it(self):
        # The replacement smoke module tries to import torch; the script must stop it.
        path = ROOT / "scripts/smoke_review_browser.py"
        spec = importlib.util.spec_from_file_location("smoke_guard_cli", path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        def importing(config):
            __import__("torch")
        from contextlib import redirect_stdout
        with patch("sys.argv", [str(path), "check-config"]), patch("sys.stdin", io.StringIO("{}")), \
                patch.object(smoke, "check_config", side_effect=importing), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(module.main(), 1)
        self.assertEqual(json.loads(out.getvalue())["category"], "review_smoke_model_import_blocked")

    def test_invalid_input_is_fixed_diagnostic_without_echo(self):
        import sys
        result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/smoke_review_browser.py"),
            "SYNTHETIC_PRIVATE_ARGUMENT"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("SYNTHETIC_PRIVATE", result.stdout + result.stderr)
        self.assertEqual(json.loads(result.stdout)["category"], "review_smoke_invalid_input")

    @unittest.skipUnless(shutil.which("powershell.exe"), "Native argument boundary requires Windows")
    def test_inspection_template_survives_windows_native_argument_boundary(self):
        source = (ROOT / "scripts/Test-ReviewBrowserConnectivity.ps1").read_text()
        import re
        templates = [re.search(r"\$format = '([^']+)'", source).group(1)]
        templates += re.findall(r"'({{index [^']+}})'", source)
        self.assertEqual(len(templates), 3)
        python = sys.executable.replace("'", "''")
        for template in templates:
            self.assertNotIn('"', template)
            program = "$format = '" + template + "'\n& '" + python + "' -B -c 'import sys,base64; print(base64.b64encode(sys.argv[1].encode()).decode())' $format"
            result = subprocess.run([shutil.which("powershell.exe"), "-NoProfile", "-NonInteractive", "-Command", program],
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stderr, "")
            self.assertEqual(base64.b64decode(result.stdout.strip()).decode(), template)

    @unittest.skipUnless(shutil.which("powershell.exe"), "Diagnostic parser test requires Windows")
    def test_powershell_diagnostic_parser_fails_closed_without_sensitive_output(self):
        launcher = str(ROOT / "scripts/Test-ReviewBrowserConnectivity.ps1").replace("'", "''")
        program = r'''
$ast = [System.Management.Automation.Language.Parser]::ParseFile('__LAUNCHER__', [ref]$null, [ref]$null)
$definition = $ast.Find({param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Read-SmokeDiagnostic'}, $true)
. ([scriptblock]::Create($definition.Extent.Text))
foreach ($payload in @('', 'SYNTHETIC_PRIVATE_ERROR', 'null', '[]', '{}', '{"status":"other","category":"SYNTHETIC_PRIVATE"}')) {
    try { $null = Read-SmokeDiagnostic -Lines @($payload); exit 2 }
    catch {
        if ($_.Exception.Message -ne 'review_diagnostic_response_invalid') { exit 3 }
    }
}
$value = Read-SmokeDiagnostic -Lines @('{"status":"ok","category":"review_port_publication_active"}')
if ($value.category -ne 'review_port_publication_active') { exit 4 }
$handler = $ast.Find({param($node) $node -is [System.Management.Automation.Language.CatchClauseAst] -and $node.Body.Extent.Text -match "category = 'review_smoke_unexpected_error'"}, $true)
$failureCategories = @('review_gateway_start_failed')
try { throw 'SYNTHETIC_PRIVATE_UNEXPECTED_EXCEPTION' }
catch { . ([scriptblock]::Create($handler.Body.Extent.Text.Substring(1, $handler.Body.Extent.Text.Length - 2))) }
if ($category -ne 'review_smoke_unexpected_error' -or $success -ne $false) { exit 5 }
'diagnostic_parser_passed'
'''.replace("__LAUNCHER__", launcher)
        result = subprocess.run([shutil.which("powershell.exe"), "-NoProfile", "-NonInteractive", "-Command", program],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, "")
        self.assertEqual(result.stdout.strip(), "diagnostic_parser_passed")

    @unittest.skipUnless(shutil.which("powershell.exe"), "Native PowerShell launcher test requires Windows")
    def test_powershell_launcher_with_fake_docker_success_cleanup_failure_and_old_version(self):
        listener = socket.socket()
        try:
            listener.bind(("127.0.0.1", 8765)); listener.listen(16)
        except OSError:
            listener.close()
            self.skipTest("Reserved native TCP fixture port unavailable")
        self.addCleanup(listener.close)
        encoded = base64.b64encode(json.dumps(rendered_config()).encode()).decode()
        launcher = str(ROOT / "scripts/Test-ReviewBrowserConnectivity.ps1").replace("'", "''")
        for mode, category in (("ok", "review_browser_smoke_passed"),
                               ("shutdown_stderr", "review_browser_smoke_passed"),
                               ("shutdown_nonzero", "review_container_exit_failed"),
                               ("cleanup", "review_smoke_cleanup_failed"),
                               ("foreign", "review_smoke_cleanup_failed"),
                               ("remaining", "review_smoke_cleanup_failed"),
                               ("publication", "review_port_publication_failed"),
                               ("binding", "review_port_binding_failed"),
                               ("gateway", "review_gateway_start_failed"),
                               ("inspect", "review_docker_inspection_failed"),
                               ("empty_id", "review_docker_inspection_failed"),
                               ("malformed", "review_docker_inspection_response_invalid"),
                               ("short_metadata", "review_docker_inspection_response_invalid"),
                               ("running_type", "review_docker_inspection_response_invalid"),
                               ("old", "review_compose_version_unsupported")):
            # This is an in-memory PowerShell function, never the Docker executable.
            program = r'''
$global:mode = '__MODE__'
$global:encoded = '__CONFIG__'
$global:python = '__PYTHON__'
function global:docker {
    param([Parameter(ValueFromRemainingArguments=$true)][object[]]$CallArgs)
    $global:LASTEXITCODE = 0
    if ($CallArgs[0] -eq 'compose' -and $CallArgs[1] -eq 'version') {
        if ($global:mode -eq 'old') { '2.23.0' } else { '2.24.4' }; return
    }
    if ($CallArgs -contains '-p') {
        $i = [Array]::IndexOf($CallArgs, '-p')
        $global:project = $CallArgs[$i + 1]
    }
    if ($CallArgs -contains 'config') {
        $configuration = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($global:encoded)) | ConvertFrom-Json
        $configuration.name = $global:project
        $configuration.networks.review_only.name = $global:project + '_review_only'
        $configuration.networks.browser_entry.name = $global:project + '_browser_entry'
        $configuration | ConvertTo-Json -Depth 50 -Compress
        return
    }
    if ($CallArgs -contains 'up' -and $global:mode -eq 'gateway') { $global:LASTEXITCODE = 1; return }
    if ($CallArgs -contains '-q') {
        if ($global:mode -eq 'empty_id') { return }
        'fake-gateway-id'; return
    }
    if ($CallArgs -contains 'run') {
        if ($CallArgs -contains '--service-ports' -or $CallArgs -notcontains '--use-aliases') { $global:unsafe_cleanup = $true }
        if ($global:mode -in @('shutdown_stderr', 'shutdown_nonzero')) {
            # A real native subprocess, not Write-Error: exercise PS 5.1 NativeCommandError.
            $payload = 'import sys,json; print(json.dumps(dict(status="ok",category="review_browser_submission_verified")),flush=True); sys.stderr.write("SYNTHETIC_PRIVATE_SHUTDOWN_DIAGNOSTIC"); sys.exit('
            if ($global:mode -eq 'shutdown_nonzero') { $payload += '7)' } else { $payload += '0)' }
            $encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($payload))
            & $global:python -B -c "import base64;exec(base64.b64decode('$encoded'))"
            $global:LASTEXITCODE = $LASTEXITCODE
            return
        }
        '{"status":"ok","category":"review_browser_submission_verified"}'; return
    }
    if ($CallArgs[0] -eq 'inspect') {
        if ($CallArgs -contains 'fake-gateway-id') {
            if ($global:mode -eq 'inspect') { $global:LASTEXITCODE = 1; 'SYNTHETIC_PRIVATE_ERROR'; return }
            if ($global:mode -eq 'malformed') { 'SYNTHETIC_PRIVATE_INVALID_JSON'; return }
            if ($global:mode -eq 'short_metadata') { '{}'; return }
            $binding = @{'8765/tcp' = @(@{HostIp='127.0.0.1';HostPort='8765'})}
            $data = @{requested=$binding;active=$binding;running=$true}
            if ($global:mode -eq 'publication') { $data.active = @{'8765/tcp'=@()} }
            if ($global:mode -eq 'binding') { $data.requested = @{} }
            if ($global:mode -eq 'running_type') { $data.running = 'true' }
            $data.requested | ConvertTo-Json -Depth 8 -Compress
            $data.active | ConvertTo-Json -Depth 8 -Compress
            $data.running | ConvertTo-Json -Compress
            return
        }
        if ($global:mode -eq 'foreign') { 'SYNTHETIC_OTHER_PROJECT' } else { $global:LASTEXITCODE = 1 }; return
    }
    if ($CallArgs[0] -eq 'network' -and $CallArgs[1] -eq 'inspect') {
        if ($global:mode -eq 'foreign') { 'SYNTHETIC_OTHER_PROJECT' } else { $global:project }; return
    }
    if ($global:mode -eq 'foreign' -and ($CallArgs -contains 'down' -or $CallArgs[0] -eq 'rm')) {
        $global:unsafe_cleanup = $true
    }
    if ($global:mode -eq 'remaining' -and $CallArgs[0] -eq 'network' -and $CallArgs[1] -eq 'ls') {
        'SYNTHETIC_REMAINING_ID'; return
    }
    if ($CallArgs -contains 'down' -and $global:mode -eq 'cleanup') {
        $global:LASTEXITCODE = 1; 'SYNTHETIC_PRIVATE_DOCKER_ERROR'; return
    }
    if ($CallArgs -contains 'down') { $global:didDown = $true }
    if ($CallArgs -contains '-a') { $global:checkedContainers = $true }
    if ($CallArgs[0] -eq 'network' -and $CallArgs[1] -eq 'ls') { $global:checkedNetworks = $true }
}
if ((Get-Command docker).CommandType -ne 'Function') { throw 'Fake transport missing' }
& '__LAUNCHER__'
$code = $LASTEXITCODE
if ($global:unsafe_cleanup) { exit 99 }
if ($global:mode -in @('ok', 'shutdown_stderr', 'shutdown_nonzero') -and
    (-not $global:didDown -or -not $global:checkedContainers -or -not $global:checkedNetworks)) { exit 98 }
exit $code
'''.replace("__MODE__", mode).replace("__CONFIG__", encoded).replace("__LAUNCHER__", launcher).replace("__PYTHON__", sys.executable.replace("'", "''"))
            result = subprocess.run([shutil.which("powershell.exe"), "-NoProfile", "-NonInteractive", "-Command", program],
                                    capture_output=True, text=True, cwd=ROOT, timeout=30)
            self.assertNotIn("SYNTHETIC_PRIVATE", result.stdout + result.stderr)
            self.assertEqual(result.returncode, 0 if mode in ("ok", "shutdown_stderr") else 1, mode)
            self.assertEqual(result.stderr, "")
            self.assertEqual(json.loads(result.stdout.splitlines()[-1])["category"], category,
                             "Fake transport returned an unexpected diagnostic")
            if mode not in ("ok", "shutdown_stderr"):
                self.assertNotIn('"category":"review_browser_smoke_passed"', result.stdout)


import sys

if __name__ == "__main__":
    unittest.main()
