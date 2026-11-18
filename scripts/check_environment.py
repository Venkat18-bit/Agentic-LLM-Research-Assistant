"""Report interpreter details and optionally probe installed PyTorch/CUDA.

Usage: python scripts/check_environment.py [--check-torch]
This script never installs packages or downloads model artifacts.
"""

from __future__ import annotations

import argparse
import importlib
import platform
import sys


def main() -> int:
    """Print environment diagnostics; optional dependency issues are nonfatal."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-torch", action="store_true", help="Check installed PyTorch and CUDA."
    )
    args = parser.parse_args()
    print(f"Python: {platform.python_version()}")
    print(f"Interpreter: {sys.executable}")
    print(f"Platform: {platform.system()} {platform.release()}")
    supported = sys.version_info >= (3, 11)
    print(f"Python >= 3.11: {supported}")
    if not args.check_torch:
        print("PyTorch/CUDA: skipped (use --check-torch to probe)")
    else:
        try:
            torch = importlib.import_module("torch")
        except ModuleNotFoundError as exc:
            if exc.name == "torch":
                print("PyTorch: not installed (optional at scaffold stage)")
            else:
                print(f"PyTorch: dependency unavailable ({exc})")
        except Exception as exc:
            print(f"PyTorch: could not load ({type(exc).__name__}: {exc})")
        else:
            try:
                print(f"PyTorch: {torch.__version__}")
                print(f"CUDA build: {torch.version.cuda}")
                available = torch.cuda.is_available()
                print(f"CUDA available: {available}")
                if available:
                    print(f"GPU: {torch.cuda.get_device_name(0)}")
            except Exception as exc:
                print(f"CUDA probe unavailable ({type(exc).__name__}: {exc})")
    return 0 if supported else 1


if __name__ == "__main__":
    raise SystemExit(main())
