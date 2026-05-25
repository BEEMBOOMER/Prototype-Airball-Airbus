"""Verify the local Python environment.

Run:
    python scripts/verify_environment.py
"""

from __future__ import annotations

import importlib
import sys

REQUIRED_PACKAGES = [
    "numpy",
    "scipy",
    "pandas",
    "filterpy",
    "matplotlib",
    "plotly",
    "dash",
]

OPTIONAL_PACKAGES = ["torch"]


def check_import(package: str) -> bool:
    try:
        module = importlib.import_module(package)
        version = getattr(module, "__version__", "installed")
        print(f"[OK] {package}: {version}")
        return True
    except Exception as exc:  # pragma: no cover - environment check only
        print(f"[FAIL] {package}: {exc}")
        return False


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    print("Checking required packages...")

    required_ok = all(check_import(pkg) for pkg in REQUIRED_PACKAGES)

    print("\nChecking optional packages...")
    for pkg in OPTIONAL_PACKAGES:
        check_import(pkg)

    if not required_ok:
        print("\nEnvironment check failed. Re-run: pip install -r requirements.txt")
        return 1

    print("\nEnvironment ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
