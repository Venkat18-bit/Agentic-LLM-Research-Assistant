"""Offline benchmark timing/protocol tests with controlled clocks and fake CUDA."""

import importlib.util
import io
import json
import threading
import types
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from agentic_llm_research_assistant.evaluation import inference_benchmark as bench
from agentic_llm_research_assistant.models.precision import QuantizationUnavailableError


class Batch(dict):
    def to(self, device):
        return self


class InferenceBenchmarkTests(unittest.TestCase):
    def settings(self, mode="fp16"):
        return bench.BenchmarkSettings(precision=mode, revision="a" * 40, warmup_runs=1, runs=2)

    def test_new_tokens_exclude_input_and_include_generated_eos(self) -> None:
        self.assertEqual(bench.new_token_count(np.array([[1, 2, 3, 4, 0]]), 3), 2)
        for output in [np.zeros((2, 5)), np.zeros((1, 3)), np.zeros((5,))]:
            with self.assertRaises(ValueError):
                bench.new_token_count(output, 3)

    def test_synchronized_timing_warmup_exclusion_memory_and_no_decoding(self) -> None:
        events = []
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.synchronize.side_effect = lambda device: events.append("sync")
        cuda.reset_peak_memory_stats.side_effect = lambda device: events.append("reset")
        for name, value in [("memory_allocated", 128), ("memory_reserved", 256),
                            ("max_memory_allocated", 512), ("max_memory_reserved", 1024)]:
            getattr(cuda, name).return_value = value
        torch = types.SimpleNamespace(cuda=cuda, manual_seed=Mock(), inference_mode=nullcontext)
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = "PRIVATE_CHAT"
        tokenizer.return_value = Batch(input_ids=np.array([[1, 2, 3]]))
        model = Mock(device="cuda:0")
        outputs = iter([np.zeros((1, 7)), np.zeros((1, 5)), np.zeros((1, 6))])

        def generate(**kwargs):
            events.append("generate")
            return next(outputs)

        model.generate.side_effect = generate
        ticks = iter([10.0, 12.0, 20.0, 22.0, 30.0, 31.0])

        def clock():
            events.append("clock")
            return next(ticks)

        progress = []
        with patch.dict("sys.modules", {"torch": torch}), \
                patch.object(bench, "load_qwen", return_value=(tokenizer, model)) as load, \
                patch.object(bench, "perf_counter", side_effect=clock):
            result = bench.run_measurements(self.settings(), "PRIVATE_PROMPT", progress=progress.append)
        self.assertEqual(result.load_seconds, 2.0)
        self.assertEqual([m.new_tokens for m in result.measurements], [2, 3])
        self.assertEqual([m.latency_seconds for m in result.measurements], [2.0, 1.0])
        self.assertEqual([m.tokens_per_second for m in result.measurements], [1.0, 3.0])
        self.assertEqual(result.median_latency_seconds, 1.5)
        self.assertEqual(result.load_memory.peak_allocated_bytes, 512)
        self.assertEqual(len(result.measurements), 2)
        self.assertEqual(model.generate.call_count, 3)
        torch.manual_seed.assert_called_once_with(0)
        for call in model.generate.call_args_list:
            self.assertFalse(call.kwargs["do_sample"])
            self.assertEqual(call.kwargs["num_beams"], 1)
            self.assertEqual(call.kwargs["max_new_tokens"], 96)
        self.assertEqual(cuda.reset_peak_memory_stats.call_count, 3)
        self.assertEqual(events.count("sync"), 7)
        for index, event in enumerate(events):
            if event == "generate":
                self.assertEqual(events[index + 1], "sync")
        load.assert_called_once_with(local_files_only=True, precision="fp16", revision="a" * 40)
        tokenizer.decode.assert_not_called()
        self.assertEqual([e.new_tokens for e in progress if e.stage == "measurement_done"], [2, 3])
        self.assertEqual([e.index for e in progress if e.stage == "warmup_done"], [1])
        self.assertEqual(progress[0].stage, "initializing")
        self.assertEqual(progress[-1].stage, "complete")
        self.assertNotIn("PRIVATE", str([e.model_dump() for e in progress]))
        encoded = result.model_dump_json()
        self.assertNotIn("PRIVATE_", encoded)
        self.assertNotIn("PRIVATE_", repr(result))

    def test_missing_backend_has_clear_failure_without_exception_content(self) -> None:
        request = bench.WorkerInput(settings=self.settings("nf4"), prompt="PRIVATE_PROMPT")
        with patch.object(bench, "run_measurements", side_effect=QuantizationUnavailableError(
            "PRIVATE_EXCEPTION"
        )):
            result = bench.worker_result(request)
        self.assertEqual(result.error_code, "quantization_backend_unavailable")
        self.assertNotIn("PRIVATE", result.model_dump_json())

    def test_runtime_errors_do_not_expose_answers_or_paths(self) -> None:
        with patch.object(bench, "run_measurements", side_effect=RuntimeError("PRIVATE_ANSWER")):
            result = bench.worker_result(bench.WorkerInput(settings=self.settings(), prompt="PRIVATE_PROMPT"))
        self.assertEqual(result.error_code, "runtime_error")
        self.assertNotIn("PRIVATE", result.model_dump_json())

    def test_missing_backend_preflight_never_loads_qwen(self) -> None:
        with patch.object(bench, "require_quantization_dependencies",
                          side_effect=QuantizationUnavailableError("PRIVATE")), \
                patch.object(bench, "load_qwen") as load:
            result = bench.worker_result(bench.WorkerInput(settings=self.settings("int8"), prompt="PRIVATE"))
        self.assertEqual(result.error_code, "quantization_backend_unavailable")
        load.assert_not_called()

    def test_cuda_unavailable_is_a_safe_failure(self) -> None:
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
        with patch.dict("sys.modules", {"torch": torch}), \
                patch.object(bench, "load_qwen") as load:
            result = bench.worker_result(bench.WorkerInput(settings=self.settings(), prompt="PRIVATE"))
        self.assertEqual(result.error_code, "cuda_unavailable")
        load.assert_not_called()

    def test_workers_are_serial_and_private_input_is_not_in_argv(self) -> None:
        order = []

        def child(command, **kwargs):
            payload = json.loads(kwargs["input"])
            settings = bench.BenchmarkSettings.model_validate(payload["settings"])
            order.append(settings.precision)
            self.assertNotIn("PRIVATE_PROMPT", repr(command))
            self.assertEqual(kwargs["env"]["HF_HUB_OFFLINE"], "1")
            self.assertEqual(kwargs["env"]["TRANSFORMERS_OFFLINE"], "1")
            return types.SimpleNamespace(returncode=0, stdout=bench.failure(
                settings, "quantization_backend_unavailable"
            ).model_dump_json(), stderr="PRIVATE_LIBRARY_OUTPUT")

        with patch.object(bench, "_run_worker", side_effect=child) as run:
            results = bench.run_serial_workers(Path("worker.py"),
                [self.settings(mode) for mode in ("fp16", "int8", "nf4")], "PRIVATE_PROMPT")
        self.assertEqual(order, ["fp16", "int8", "nf4"])
        self.assertEqual(run.call_count, 3)
        self.assertNotIn("PRIVATE", json.dumps([r.model_dump() for r in results]))

    def test_worker_protocol_rejects_private_extra_fields_or_crashes(self) -> None:
        valid = bench.failure(self.settings(), "runtime_error").model_dump()
        responses = [types.SimpleNamespace(returncode=0,
                     stdout=json.dumps({**valid, "answer": "PRIVATE_ANSWER"}), stderr=""),
                     types.SimpleNamespace(returncode=1, stdout="PRIVATE", stderr="PRIVATE_PATH")]
        for response in responses:
            with self.subTest(outcome=response.returncode), \
                    patch.object(bench, "_run_worker", return_value=response):
                result = bench.run_serial_workers(Path("worker.py"), [self.settings()], "PRIVATE")[0]
            self.assertIn(result.error_code, {"worker_protocol_error", "worker_failed"})
            self.assertNotIn("PRIVATE", result.model_dump_json())

    def test_progress_format_rejects_untrusted_fields(self) -> None:
        event = bench.ProgressEvent(precision="nf4", stage="measurement_done",
                                    elapsed_seconds=1.25, index=2, new_tokens=8)
        stream = io.StringIO()
        with redirect_stderr(stream):
            bench.emit_progress(event)
        self.assertEqual(bench.ProgressEvent.model_validate_json(
            stream.getvalue().removeprefix(bench.PROGRESS_PREFIX)), event)
        for extra in [{"answer": "PRIVATE"}, {"stage": "PRIVATE"},
                      {"elapsed_seconds": float("nan")}]:
            with self.assertRaises(ValueError):
                bench.ProgressEvent.model_validate({**event.model_dump(), **extra})

    def fake_process(self, stderr=b"", stdout=b"{}", timeout=False):
        process = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(stdout), stderr=io.BytesIO(stderr),
                       returncode=0)
        process.wait.side_effect = ([bench.subprocess.TimeoutExpired("worker", 1), 0]
                                    if timeout else [0])
        return process

    def test_streaming_forwards_only_valid_matching_progress(self) -> None:
        event = bench.ProgressEvent(precision="fp16", stage="loaded", elapsed_seconds=1.0)
        invalid = {**event.model_dump(), "answer": "PRIVATE"}
        wrong = event.model_copy(update={"precision": "nf4"})
        lines = ("PRIVATE_LIBRARY_OUTPUT\n" + bench.PROGRESS_PREFIX + json.dumps(invalid) + "\n"
                 + bench.PROGRESS_PREFIX + wrong.model_dump_json() + "\n"
                 + bench.PROGRESS_PREFIX + event.model_dump_json() + "\n").encode()
        process = self.fake_process(stderr=lines)
        stream = io.StringIO()
        with patch.object(bench.subprocess, "Popen", return_value=process), redirect_stderr(stream):
            child = bench._run_worker(["fake"], input="PRIVATE_PROMPT", env={}, timeout=1,
                                      precision="fp16", progress=True)
        self.assertEqual(child.stdout, "{}")
        self.assertEqual(stream.getvalue().count(bench.PROGRESS_PREFIX), 1)
        self.assertNotIn("PRIVATE", stream.getvalue())
        process.kill.assert_not_called()

    def test_timeout_kills_and_reaps_before_return(self) -> None:
        process = self.fake_process(timeout=True)
        with patch.object(bench.subprocess, "Popen", return_value=process):
            with self.assertRaises(bench.subprocess.TimeoutExpired):
                bench._run_worker(["fake"], input="PRIVATE", env={}, timeout=1,
                                  precision="fp16", progress=False)
        process.kill.assert_called_once()
        self.assertEqual(process.wait.call_args_list, [unittest.mock.call(timeout=1), unittest.mock.call()])
        self.assertTrue(process.stdout.closed)
        self.assertTrue(process.stderr.closed)

    def test_progress_is_forwarded_before_worker_exits(self) -> None:
        event = bench.ProgressEvent(precision="fp16", stage="loading", elapsed_seconds=0.0)
        process = self.fake_process(stderr=(bench.PROGRESS_PREFIX + event.model_dump_json() + "\n").encode())
        forwarded = threading.Event()

        def wait(timeout):
            self.assertTrue(forwarded.wait(2), "Progress was buffered until process exit")
            return 0

        process.wait.side_effect = wait
        with patch.object(bench.subprocess, "Popen", return_value=process), \
                patch.object(bench, "emit_progress", side_effect=lambda value: forwarded.set()) as emit:
            bench._run_worker(["fake"], input="PRIVATE", env={}, timeout=3,
                              precision="fp16", progress=True)
        emit.assert_called_once_with(event)

    def test_timeout_preserves_completed_metrics_and_continues_serially(self) -> None:
        settings = [self.settings(mode) for mode in ("fp16", "int8", "nf4")]
        memory = bench.Memory(allocated_bytes=1, reserved_bytes=2,
                              peak_allocated_bytes=3, peak_reserved_bytes=4)
        good = bench.BenchmarkResult(
            settings=settings[0], status="ok", load_seconds=1.0, input_tokens=2,
            load_memory=memory, resident_memory=memory,
            measurements=[bench.Measurement(latency_seconds=1.0, new_tokens=2,
                                            tokens_per_second=2.0, memory=memory)] * 2,
            median_latency_seconds=1.0, median_tokens_per_second=2.0,
            versions=bench.RuntimeVersions(**{name: "1.0" for name in
                ("python", "torch", "transformers", "accelerate", "bitsandbytes")}))
        responses = [types.SimpleNamespace(returncode=0, stdout=good.model_dump_json()),
                     bench.subprocess.TimeoutExpired("PRIVATE", 1),
                     types.SimpleNamespace(returncode=0, stdout=bench.failure(
                         settings[2], "runtime_error").model_dump_json())]
        stream = io.StringIO()
        with patch.object(bench, "_run_worker", side_effect=responses) as run, redirect_stderr(stream):
            results = bench.run_serial_workers(Path("fake"), settings, "PRIVATE", worker_timeout=1)
        self.assertEqual(results[0], good)
        self.assertEqual(results[1].error_code, "worker_timeout")
        self.assertEqual([c.kwargs["precision"] for c in run.call_args_list], ["fp16", "int8", "nf4"])
        self.assertTrue(all(c.kwargs["timeout"] == 1 for c in run.call_args_list))
        self.assertNotIn("PRIVATE", stream.getvalue())
        self.assertNotIn("PRIVATE", json.dumps([r.model_dump() for r in results]))

    def test_progress_can_be_disabled_and_timeout_is_validated(self) -> None:
        with patch.object(bench, "_run_worker", return_value=types.SimpleNamespace(
                returncode=1)) as run, redirect_stderr(io.StringIO()) as stream:
            bench.run_serial_workers(Path("fake"), [self.settings()], "PRIVATE", progress=False)
        self.assertEqual(stream.getvalue(), "")
        self.assertFalse(json.loads(run.call_args.kwargs["input"])["progress"])
        for timeout in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                bench.run_serial_workers(Path("fake"), [], "PRIVATE", worker_timeout=timeout)

    def test_settings_require_pinned_revision_and_valid_positive_run_counts(self) -> None:
        for override in [{"revision": "main"}, {"runs": 0}, {"warmup_runs": -1},
                         {"precision": "auto"}, {"max_new_tokens": 0}]:
            with self.assertRaises(ValueError):
                bench.BenchmarkSettings.model_validate({**self.settings().model_dump(), **override})

    def test_cli_help_has_no_workers_and_missing_confirmation_never_loads(self) -> None:
        script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_inference.py"
        spec = importlib.util.spec_from_file_location("inference_benchmark_cli", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch("sys.argv", [str(script), "--help"]), \
                patch.object(bench, "run_serial_workers") as workers, redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                module.main()
        self.assertEqual(caught.exception.code, 0)
        workers.assert_not_called()
        with patch("sys.argv", [str(script)]), patch.object(bench, "run_serial_workers") as workers, \
                redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                module.main()
        self.assertEqual(caught.exception.code, 2)
        workers.assert_not_called()

    def test_cli_input_failure_does_not_print_private_filename(self) -> None:
        script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_inference.py"
        spec = importlib.util.spec_from_file_location("inference_benchmark_input_cli", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        output = io.StringIO()
        with patch("sys.argv", [str(script), "--confirm-exclusive-gpu", "--revision", "a" * 40,
                                "--prompt-file", "PRIVATE_MISSING_FILENAME"]), \
                patch.object(bench, "run_serial_workers") as workers, redirect_stdout(output):
            self.assertEqual(module.main(), 2)
        self.assertEqual(json.loads(output.getvalue())["error_code"], "invalid_input")
        self.assertNotIn("PRIVATE", output.getvalue())
        workers.assert_not_called()


if __name__ == "__main__":
    unittest.main()
