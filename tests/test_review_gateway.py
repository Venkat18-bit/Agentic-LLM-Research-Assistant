"""Fixed relay boundaries and publication checks, with no Docker or model calls."""

import asyncio
import copy
import importlib.util
import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import AsyncMock, patch

from agentic_llm_research_assistant.evaluation import browser_smoke as smoke
from test_browser_smoke import rendered_config

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "review_gateway.py"
spec = importlib.util.spec_from_file_location("fixed_review_gateway", SCRIPT)
gateway = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gateway)


class Reader:
    def __init__(self, *chunks):
        self.chunks = list(chunks)
    async def read(self, size):
        return self.chunks.pop(0) if self.chunks else b""


class Writer:
    def __init__(self):
        self.data = bytearray()
        self.closed = False
        self.eof = False
    def write(self, data):
        self.data.extend(data)
    async def drain(self):
        pass
    def can_write_eof(self):
        return True
    def write_eof(self):
        self.eof = True
    def close(self):
        self.closed = True
    async def wait_closed(self):
        pass


class GatewayRelayTests(unittest.IsolatedAsyncioTestCase):
    async def test_bidirectional_bytes_host_origin_and_cookies_are_unchanged(self):
        request = b"POST /grade HTTP/1.1\r\nHost: 127.0.0.1:8765\r\nOrigin: http://127.0.0.1:8765\r\n\r\n"
        body = b"SYNTHETIC_PRIVATE_PAYLOAD"
        response = b"HTTP/1.1 200 OK\r\nSet-Cookie: SYNTHETIC_COOKIE\r\n\r\nSYNTHETIC_RESPONSE"
        client, upstream = Writer(), Writer()
        relay = gateway.Gateway()
        with patch.object(gateway.asyncio, "open_connection", new=AsyncMock(return_value=(Reader(response), upstream))) as connect, \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            await relay.handle(Reader(request, body), client)
        connect.assert_awaited_once_with("review", 8765, limit=65536)
        self.assertEqual(upstream.data, request + body)
        self.assertEqual(client.data, response)
        self.assertTrue(client.closed and upstream.closed)
        self.assertFalse(relay.active)
        self.assertEqual(out.getvalue() + err.getvalue(), "")

    async def test_connect_and_socks_payloads_cannot_choose_destination(self):
        for payload in (b"CONNECT unexpected.invalid:443 HTTP/1.1\r\n\r\n", b"\x05\x01\x00"):
            with patch.object(gateway.asyncio, "open_connection", new=AsyncMock(return_value=(Reader(), Writer()))) as connect:
                await gateway.Gateway().handle(Reader(payload), Writer())
            connect.assert_awaited_once_with("review", 8765, limit=65536)

    async def test_bare_tcp_readiness_needs_no_upstream_dns(self):
        with patch.object(gateway.asyncio, "open_connection", new=AsyncMock()) as connect:
            writer = Writer()
            await gateway.Gateway().handle(Reader(), writer)
        connect.assert_not_awaited()
        self.assertTrue(writer.closed)

    async def test_upstream_failure_and_connect_timeout_are_silent_and_clean(self):
        for failure in (OSError("SYNTHETIC_PRIVATE_ERROR"), asyncio.TimeoutError()):
            relay, writer = gateway.Gateway(), Writer()
            with patch.object(gateway.asyncio, "open_connection", new=AsyncMock(side_effect=failure)), \
                    redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                await relay.handle(Reader(b"synthetic"), writer)
            self.assertTrue(writer.closed)
            self.assertFalse(relay.active)
            self.assertEqual(out.getvalue() + err.getvalue(), "")

    async def test_idle_timeout_is_bounded_and_cleans_stream(self):
        class Stalled:
            async def read(self, size):
                await asyncio.sleep(5)
        writer = Writer()
        with patch.object(gateway, "IDLE_TIMEOUT", .01):
            await gateway.Gateway().handle(Stalled(), writer)
        self.assertTrue(writer.closed)

    async def test_connection_limit_rejects_without_forwarding(self):
        relay, writer = gateway.Gateway(), Writer()
        relay.active = {object()}
        with patch.object(gateway, "MAX_CONNECTIONS", 1), \
                patch.object(gateway.asyncio, "open_connection", new=AsyncMock()) as connect:
            await relay.handle(Reader(b"synthetic"), writer)
        connect.assert_not_awaited()
        self.assertTrue(writer.closed)

    async def test_total_connection_timeout_cleans_both_streams(self):
        class Stalled:
            async def read(self, size):
                await asyncio.sleep(5)
        client, upstream = Writer(), Writer()
        relay = gateway.Gateway()
        with patch.object(gateway.asyncio, "open_connection", new=AsyncMock(return_value=(Stalled(), upstream))), \
                patch.object(gateway, "CONNECTION_TIMEOUT", .01):
            await relay.handle(Reader(b"synthetic"), client)
        self.assertTrue(client.closed and upstream.closed)
        self.assertFalse(relay.active)

    async def test_cancellation_closes_both_streams_without_logging(self):
        class Stalled:
            async def read(self, size):
                await asyncio.sleep(5)
        relay, client, upstream = gateway.Gateway(), Writer(), Writer()
        loop = asyncio.get_running_loop()
        previous = loop.get_exception_handler()
        errors = []
        loop.set_exception_handler(lambda loop, context: errors.append(context))
        self.addCleanup(loop.set_exception_handler, previous)
        with patch.object(gateway.asyncio, "open_connection", new=AsyncMock(return_value=(Stalled(), upstream))):
            task = asyncio.create_task(relay.handle(Reader(b"synthetic"), client))
            for _ in range(100):
                if upstream.data:
                    break
                await asyncio.sleep(.001)
            task.cancel()
            await asyncio.wait_for(task, 1)
        self.assertTrue(client.closed and upstream.closed)
        self.assertFalse(relay.active)
        await asyncio.sleep(0)
        self.assertEqual(len(errors), 0)


class GatewayConfigurationTests(unittest.TestCase):
    def test_only_gateway_publishes_and_review_remains_internal(self):
        config = rendered_config()
        smoke.check_config(config)
        self.assertFalse(config["services"]["review"].get("ports"))
        self.assertEqual(set(config["services"]["review"]["networks"]), {"review_only"})
        self.assertEqual(config["services"]["gateway"]["sysctls"],
            {"net.ipv4.ip_forward": "0", "net.ipv6.conf.all.forwarding": "0"})

    def test_unsafe_gateway_mounts_ports_routes_and_targets_are_rejected(self):
        for key, value in (("command", ["/app/scripts/review_gateway.py", "--target", "unexpected.invalid"]),
                           ("cap_add", ["NET_ADMIN"]), ("sysctls", {"net.ipv4.ip_forward": "1"}),
                           ("gpus", "all"), ("environment", {"HF_TOKEN": "SYNTHETIC_PRIVATE"}),
                           ("volumes", []), ("network_mode", "host"),
                           ("extra_hosts", ["review:192.0.2.1"]), ("dns", ["192.0.2.1"]),
                           ("expose", ["9999"]), ("post_start", [{"command": "unexpected"}])):
            config = rendered_config()
            config["services"]["gateway"][key] = value
            with self.assertRaises(smoke.SmokeFailure):
                smoke.check_config(config)
        config = rendered_config()
        config["services"]["review"]["networks"]["browser_entry"] = None
        with self.assertRaises(smoke.SmokeFailure):
            smoke.check_config(config)

    def test_requested_active_and_running_checks_are_distinct(self):
        mapping = {"8765/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8765"}]}
        data = {"requested": mapping, "active": mapping, "running": True}
        smoke.check_publication(data)
        for changes, expected in (({"requested": {}}, "review_port_binding_failed"),
                                   ({"active": {"8765/tcp": []}}, "review_port_publication_failed"),
                                   ({"running": False}, "review_gateway_not_running")):
            with self.assertRaises(smoke.SmokeFailure) as caught:
                smoke.check_publication({**data, **changes})
            self.assertEqual(caught.exception.category, expected)
        bad = copy.deepcopy(data)
        bad["active"]["8765/tcp"][0]["HostIp"] = "0.0.0.0"
        with self.assertRaises(smoke.SmokeFailure):
            smoke.check_publication(bad)

    def test_gateway_has_no_dynamic_cli_target_or_model_imports(self):
        result = subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), "--target", "SYNTHETIC_PRIVATE"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(json.loads(result.stdout)["category"], "review_gateway_invalid_input")
        self.assertNotIn("SYNTHETIC_PRIVATE", result.stdout + result.stderr)
        import ast
        tree = ast.parse(SCRIPT.read_text())
        imports = {n.names[0].name for n in ast.walk(tree) if isinstance(n, ast.Import)}
        self.assertEqual(imports, {"asyncio", "json", "signal", "sys"})

    def test_gateway_startup_failure_prints_only_fixed_category(self):
        async def failed():
            raise RuntimeError("SYNTHETIC_PRIVATE_ERROR")
        with patch("sys.argv", [str(SCRIPT)]), patch.object(gateway.Gateway, "run", side_effect=failed), \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            self.assertEqual(gateway.main(), 1)
        self.assertEqual(json.loads(out.getvalue())["category"], "review_gateway_failed")
        self.assertEqual(err.getvalue(), "")
        self.assertNotIn("SYNTHETIC_PRIVATE", out.getvalue())


if __name__ == "__main__":
    unittest.main()
