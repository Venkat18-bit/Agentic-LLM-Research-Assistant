"""Isolated inference measurements and strict, content-free result records.

ML imports occur only inside an explicitly invoked benchmark worker. No answer
is decoded, logged, or persisted. Results count generated EOS tokens, not input.
"""

from __future__ import annotations

import math
import os
import platform
import re
import subprocess
import sys
import threading
from contextlib import redirect_stdout
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
from time import monotonic, perf_counter
from typing import Annotated, Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from agentic_llm_research_assistant.models.generation import MODEL_ID, load_qwen
from agentic_llm_research_assistant.models.precision import (
    QuantizationUnavailableError, require_quantization_dependencies,
)
from agentic_llm_research_assistant.models.runtime import ModelCache, use_model_cache

PrecisionName = Literal["fp16", "int8", "nf4"]
Revision = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
Version = Annotated[str, StringConstraints(pattern=r"^(?:[0-9][0-9A-Za-z.+!_-]*|unavailable)$")]
NonnegativeInt = Annotated[int, Field(ge=0)]
PositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class StrictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class BenchmarkSettings(StrictRecord):
    precision: PrecisionName
    revision: Revision
    warmup_runs: Annotated[int, Field(ge=0, le=100)] = 2
    runs: Annotated[int, Field(ge=1, le=1000)] = 10
    max_new_tokens: Annotated[int, Field(ge=1, le=4096)] = 96
    seed: Annotated[int, Field(ge=0, le=2**32 - 1)] = 0


class WorkerInput(StrictRecord):
    settings: BenchmarkSettings
    prompt: Annotated[str, Field(min_length=1, max_length=65536)]
    progress: bool = False


class ProgressEvent(StrictRecord):
    """The only worker diagnostic fields allowed through the controller."""

    precision: PrecisionName
    stage: Literal["initializing", "loading", "loaded", "tokenized", "warmup_start",
                   "warmup_done", "measurement_start", "measurement_done", "complete",
                   "worker_start", "worker_done", "worker_timeout"]
    elapsed_seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    index: Annotated[int, Field(ge=1)] | None = None
    new_tokens: NonnegativeInt | None = None


PROGRESS_PREFIX = "benchmark_progress "


def emit_progress(event: ProgressEvent) -> None:
    print(PROGRESS_PREFIX + event.model_dump_json(), file=sys.stderr, flush=True)


class Memory(StrictRecord):
    allocated_bytes: NonnegativeInt
    reserved_bytes: NonnegativeInt
    peak_allocated_bytes: NonnegativeInt
    peak_reserved_bytes: NonnegativeInt


class Measurement(StrictRecord):
    latency_seconds: PositiveFloat
    new_tokens: Annotated[int, Field(gt=0)]
    tokens_per_second: PositiveFloat
    memory: Memory


class RuntimeVersions(StrictRecord):
    python: Version
    torch: Version
    transformers: Version
    accelerate: Version
    bitsandbytes: Version


ErrorCode = Literal[
    "quantization_backend_unavailable", "cuda_unavailable", "gpu_out_of_memory",
    "worker_failed", "worker_protocol_error", "invalid_input", "runtime_error", "worker_timeout",
]


class BenchmarkResult(StrictRecord):
    schema_version: Literal[1] = 1
    model_id: Literal["Qwen/Qwen2.5-1.5B-Instruct"] = MODEL_ID
    settings: BenchmarkSettings
    status: Literal["ok", "error"]
    error_code: ErrorCode | None = None
    load_seconds: PositiveFloat | None = None
    input_tokens: NonnegativeInt | None = None
    load_memory: Memory | None = None
    resident_memory: Memory | None = None
    measurements: list[Measurement] = Field(default_factory=list)
    median_latency_seconds: PositiveFloat | None = None
    median_tokens_per_second: PositiveFloat | None = None
    versions: RuntimeVersions | None = None
    load_scope: Literal["tokenizer_model_quantization_placement"] = "tokenizer_model_quantization_placement"
    cuda_context_in_load: Literal[False] = False
    do_sample: Literal[False] = False
    num_beams: Literal[1] = 1
    eos_counted: Literal[True] = True
    batch_size: Literal[1] = 1
    target_device: Literal["cuda:0"] = "cuda:0"

    @model_validator(mode="after")
    def complete(self) -> BenchmarkResult:
        if self.status == "ok":
            if (self.error_code is not None or len(self.measurements) != self.settings.runs
                    or any(value is None for value in (
                        self.load_seconds, self.input_tokens, self.load_memory,
                        self.resident_memory, self.versions, self.median_latency_seconds,
                        self.median_tokens_per_second,
                    ))):
                raise ValueError("Incomplete benchmark result")
        elif self.error_code is None:
            raise ValueError("Failure requires an allowlisted code")
        return self


class BenchmarkError(RuntimeError):
    def __init__(self, code: ErrorCode):
        self.code = code
        super().__init__(code)


def failure(settings: BenchmarkSettings, code: ErrorCode) -> BenchmarkResult:
    return BenchmarkResult(settings=settings, status="error", error_code=code)


def new_token_count(output: Any, input_length: int) -> int:
    """Batch-size-one generated sequence length, including EOS, excluding prompt."""
    if (len(output.shape) != 2 or output.shape[0] != 1
            or output.shape[1] <= input_length):
        raise ValueError("Expected one sequence with at least one generated token")
    return int(output.shape[1] - input_length)


def memory_snapshot(cuda: Any) -> Memory:
    return Memory(
        allocated_bytes=int(cuda.memory_allocated(0)),
        reserved_bytes=int(cuda.memory_reserved(0)),
        peak_allocated_bytes=int(cuda.max_memory_allocated(0)),
        peak_reserved_bytes=int(cuda.max_memory_reserved(0)),
    )


def runtime_versions() -> RuntimeVersions:
    values = {"python": platform.python_version()}
    for name in ("torch", "transformers", "accelerate", "bitsandbytes"):
        try:
            value = version(name)
        except PackageNotFoundError:
            value = "unavailable"
        values[name] = value if re.fullmatch(r"[0-9][0-9A-Za-z.+!_-]*", value) else "unavailable"
    return RuntimeVersions(**values)


def run_measurements(
    settings: BenchmarkSettings, prompt: str,
    progress: Callable[[ProgressEvent], None] | None = None,
) -> BenchmarkResult:
    """Called only in a fresh worker, after the operator confirms exclusive GPU use."""
    origin = monotonic()

    def report(stage: str, index: int | None = None, tokens: int | None = None) -> None:
        if progress is not None:
            progress(ProgressEvent(precision=settings.precision, stage=stage,
                                  elapsed_seconds=monotonic() - origin,
                                  index=index, new_tokens=tokens))

    report("initializing")
    if settings.precision != "fp16":
        require_quantization_dependencies()
    import torch

    if not torch.cuda.is_available():
        raise BenchmarkError("cuda_unavailable")
    torch.manual_seed(settings.seed)
    # Synchronization initializes CUDA before the load clock, consistently.
    torch.cuda.synchronize(0)
    torch.cuda.reset_peak_memory_stats(0)
    with use_model_cache(ModelCache()):
        report("loading")
        started = perf_counter()
        tokenizer, model = load_qwen(
            local_files_only=True, precision=settings.precision, revision=settings.revision,
        )
        torch.cuda.synchronize(0)
        load_seconds = perf_counter() - started
        load_memory = memory_snapshot(torch.cuda)
        report("loaded")
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
        )
        inputs = tokenizer(chat, return_tensors="pt", add_special_tokens=False).to(model.device)
        input_length = int(inputs["input_ids"].shape[1])
        report("tokenized")

        def generate() -> Any:
            with torch.inference_mode():
                return model.generate(
                    **inputs, max_new_tokens=settings.max_new_tokens,
                    do_sample=False, num_beams=1, pad_token_id=tokenizer.eos_token_id,
                )

        for index in range(1, settings.warmup_runs + 1):
            report("warmup_start", index)
            output = generate()
            torch.cuda.synchronize(0)
            report("warmup_done", index, new_token_count(output, input_length))
            del output
        resident_memory = memory_snapshot(torch.cuda)
        measured = []
        for index in range(1, settings.runs + 1):
            report("measurement_start", index)
            torch.cuda.synchronize(0)
            torch.cuda.reset_peak_memory_stats(0)
            started = perf_counter()
            output = generate()
            torch.cuda.synchronize(0)
            seconds = perf_counter() - started
            if not math.isfinite(seconds) or seconds <= 0:
                raise BenchmarkError("runtime_error")
            count = new_token_count(output, input_length)
            measured.append(Measurement(
                latency_seconds=seconds, new_tokens=count,
                tokens_per_second=count / seconds, memory=memory_snapshot(torch.cuda),
            ))
            report("measurement_done", index, count)
            del output
    report("complete")
    return BenchmarkResult(
        settings=settings, status="ok", load_seconds=load_seconds,
        input_tokens=input_length, load_memory=load_memory, resident_memory=resident_memory,
        measurements=measured,
        median_latency_seconds=median(item.latency_seconds for item in measured),
        median_tokens_per_second=median(item.tokens_per_second for item in measured),
        versions=runtime_versions(),
    )


def worker_result(request: WorkerInput) -> BenchmarkResult:
    """Discard exception messages/tracebacks; they may contain private inputs."""
    try:
        if not request.prompt.strip():
            return failure(request.settings, "invalid_input")
        with redirect_stdout(sys.stderr):
            if request.progress:
                return run_measurements(request.settings, request.prompt, progress=emit_progress)
            return run_measurements(request.settings, request.prompt)
    except QuantizationUnavailableError:
        return failure(request.settings, "quantization_backend_unavailable")
    except BenchmarkError as exc:
        return failure(request.settings, exc.code)
    except Exception as exc:
        code = "gpu_out_of_memory" if type(exc).__name__ == "OutOfMemoryError" else "runtime_error"
        return failure(request.settings, code)


def _run_worker(
    command: list[str], *, input: str, env: dict[str, str], timeout: float,
    precision: PrecisionName, progress: bool,
) -> subprocess.CompletedProcess:
    """Drain both pipes concurrently; forward only validated, bounded diagnostics.

    Timeout includes stdin delivery. Kill and reap the worker before returning,
    so its CUDA context cannot overlap the next worker. No raw stderr is retained.
    """
    child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, env=env)
    output = bytearray()

    def send() -> None:
        try:
            child.stdin.write(input.encode("utf-8"))
            child.stdin.close()
        except (BrokenPipeError, OSError):
            pass

    def read_output() -> None:
        while block := child.stdout.read(8192):
            # Oversized output becomes a protocol error, without unbounded storage.
            if len(output) <= 1024 * 1024:
                output.extend(block)

    def read_progress() -> None:
        while line := child.stderr.readline(4096):
            if not progress or not line.startswith(PROGRESS_PREFIX.encode()):
                continue
            try:
                event = ProgressEvent.model_validate_json(line[len(PROGRESS_PREFIX):])
                if event.precision == precision:
                    emit_progress(event)
            except ValueError:
                pass

    threads = [threading.Thread(target=target, daemon=True)
               for target in (send, read_output, read_progress)]
    for thread in threads:
        thread.start()
    try:
        child.wait(timeout=timeout)
    except BaseException:
        child.kill()
        child.wait()
        raise
    finally:
        for thread in threads:
            thread.join()
        child.stdout.close()
        child.stderr.close()
    return subprocess.CompletedProcess(command, child.returncode,
                                       output.decode("utf-8", errors="replace"), "")


def run_serial_workers(
    script: Path, settings: list[BenchmarkSettings], prompt: str, *,
    worker_timeout: float = 600.0, progress: bool = True,
) -> list[BenchmarkResult]:
    """Blocking subprocess calls serialize lifetimes, including CUDA teardown.

    Private input travels through stdin, never argv. Only validated progress goes
    to stderr; final metrics remain on stdout. Completed workers survive a later
    timeout. Each killed worker is reaped before the next precision starts.
    """
    if not math.isfinite(worker_timeout) or worker_timeout <= 0:
        raise ValueError("Worker timeout must be positive and finite")
    results = []
    environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                   "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONDONTWRITEBYTECODE": "1",
                   "PYTHONIOENCODING": "utf-8"}
    for setting in settings:
        origin = monotonic()
        if progress:
            emit_progress(ProgressEvent(precision=setting.precision, stage="worker_start",
                                        elapsed_seconds=0.0))
        try:
            request = WorkerInput(settings=setting, prompt=prompt, progress=progress)
            child = _run_worker(
                [sys.executable, "-B", str(script), "--worker"],
                input=request.model_dump_json(), env=environment, timeout=worker_timeout,
                precision=setting.precision, progress=progress,
            )
            if child.returncode != 0:
                result = failure(setting, "worker_failed")
            else:
                try:
                    result = BenchmarkResult.model_validate_json(child.stdout)
                    if result.settings != setting:
                        raise ValueError("Worker configuration mismatch")
                except Exception:
                    result = failure(setting, "worker_protocol_error")
        except subprocess.TimeoutExpired:
            result = failure(setting, "worker_timeout")
        except OSError:
            result = failure(setting, "worker_failed")
        except ValueError:
            result = failure(setting, "invalid_input")
        results.append(result)
        if progress:
            emit_progress(ProgressEvent(precision=setting.precision,
                                        stage="worker_timeout" if result.error_code == "worker_timeout"
                                        else "worker_done", elapsed_seconds=monotonic() - origin))
    return results
