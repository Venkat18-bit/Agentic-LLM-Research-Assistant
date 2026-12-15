"""Validated, immutable Qwen process configuration without importing ML packages."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from importlib.metadata import PackageNotFoundError, version
from threading import Lock


class Precision(str, Enum):
    FP16 = "fp16"
    INT8 = "int8"
    NF4 = "nf4"


class QuantizationUnavailableError(RuntimeError):
    """Optional quantization packages are absent or below supported minimums."""


def parse_precision(value: str | Precision) -> Precision:
    try:
        return Precision(value)
    except (ValueError, TypeError):
        raise ValueError("Precision must be fp16, int8, or nf4.") from None


@dataclass(frozen=True)
class QwenConfiguration:
    precision: Precision = Precision.FP16
    revision: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "precision", parse_precision(self.precision))
        if self.revision is not None and not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("Revision must be an immutable 40-character commit hash.")


_frozen: QwenConfiguration | None = None
_lock = Lock()


def process_configuration(
    precision: str | Precision | None = None, revision: str | None = None,
) -> QwenConfiguration:
    """Freeze on first request; unspecified fields reuse the frozen settings.

    A failed load does not permit switching precision in the same process.
    Benchmarks must use a fresh process for each configuration.
    """
    global _frozen
    with _lock:
        requested = QwenConfiguration(
            precision if precision is not None else
            (_frozen.precision if _frozen else Precision.FP16),
            revision if revision is not None else (_frozen.revision if _frozen else None),
        )
        if _frozen is None:
            _frozen = requested
        elif _frozen != requested:
            raise RuntimeError("Qwen configuration is frozen; use a fresh process to change it.")
        return _frozen


def require_quantization_dependencies() -> None:
    """Check metadata only; never install, upgrade, or silently fall back."""
    from packaging.version import InvalidVersion, Version

    try:
        compatible = (Version(version("accelerate")) >= Version("1.1.0")
                      and Version(version("bitsandbytes")) >= Version("0.46.1"))
    except (PackageNotFoundError, InvalidVersion):
        compatible = False
    if not compatible:
        raise QuantizationUnavailableError(
            "Quantization requires compatible accelerate>=1.1.0 and "
            "bitsandbytes>=0.46.1 packages. No packages were installed. "
            "Use FP16 in a fresh process or provision quantization dependencies separately."
        )
