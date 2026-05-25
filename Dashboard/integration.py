"""
Integration helpers for real EKF / IRS / spoofing modules.

The dashboard can call local modules by name from config.py:
    EKF_FUNCTION = "ekf_runner:update"
    EKF_FUNCTION = "modules/ekf.py:step"

Functions are intentionally called through a small adapter so external modules
do not need to know about Dash or the dashboard internals.
"""

import importlib
import importlib.util
import inspect
import os
import time
from pathlib import Path
from typing import Any, Callable

import shared_state as state


_FUNCTION_CACHE = {}
_WARNED = set()


def resolve_callable(spec: str) -> Callable | None:
    """Return the callable described by 'module:function' or 'file.py:function'."""
    spec = (spec or "").strip()
    if not spec:
        return None
    if spec in _FUNCTION_CACHE:
        return _FUNCTION_CACHE[spec]
    if ":" not in spec:
        _warn_once(spec, f"Missing ':' in function spec '{spec}'.")
        return None

    target, func_name = spec.split(":", 1)
    target = target.strip()
    func_name = func_name.strip()
    if not target or not func_name:
        _warn_once(spec, f"Invalid function spec '{spec}'.")
        return None

    try:
        module = _load_module(target)
        fn = getattr(module, func_name)
    except Exception as exc:
        _warn_once(spec, f"Could not load '{spec}': {exc}")
        return None

    if not callable(fn):
        _warn_once(spec, f"Configured object '{spec}' is not callable.")
        return None

    _FUNCTION_CACHE[spec] = fn
    print(f"[integration] Loaded {spec}")
    return fn


def call_component(
    name: str,
    spec: str,
    output_queue,
    gps_row: dict,
    raw_row: dict,
) -> None:
    """Call one configured component function and publish its returned dict."""
    fn = resolve_callable(spec)
    if fn is None:
        return

    try:
        result = _call_flexible(fn, gps_row, raw_row)
    except Exception as exc:
        _warn_once(f"{name}:{spec}:call", f"{name} function failed: {exc}")
        return

    if result is None:
        return
    if isinstance(result, (list, tuple)):
        for item in result:
            _publish_result(name, output_queue, item, gps_row)
        return

    _publish_result(name, output_queue, result, gps_row)


def _load_module(target: str):
    """Load a module by dotted name or by Python file path."""
    if target.endswith(".py") or os.sep in target or "/" in target:
        path = Path(target)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        path = path.resolve()
        module_name = f"_gnss_integration_{path.stem}_{abs(hash(path))}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import file {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return importlib.import_module(target)


def _call_flexible(fn: Callable, gps_row: dict, raw_row: dict) -> Any:
    """Call fn with the richest supported signature."""
    params = inspect.signature(fn).parameters
    argc = len([
        p for p in params.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        and p.default is p.empty
    ])

    if argc >= 3:
        return fn(gps_row, raw_row, state)
    if argc == 2:
        return fn(gps_row, raw_row)
    if argc == 1:
        return fn(gps_row)
    return fn()


def _publish_result(name: str, output_queue, result: Any, gps_row: dict) -> None:
    """Validate a component output enough to keep ingestion.py stable."""
    if not isinstance(result, dict):
        _warn_once(f"{name}:type", f"{name} returned {type(result).__name__}, expected dict.")
        return

    item = dict(result)
    if "lat" not in item or "lon" not in item:
        _warn_once(f"{name}:latlon", f"{name} result missing required 'lat'/'lon' keys.")
        return

    item.setdefault("alt", gps_row.get("alt", 0.0))
    item.setdefault("timestamp", time.time())

    if name == "EKF":
        item.setdefault("mahal", 0.0)
        item.setdefault("detected", False)

    try:
        output_queue.put(item, block=False)
    except Exception:
        pass


def _warn_once(key: str, message: str) -> None:
    if key in _WARNED:
        return
    _WARNED.add(key)
    print(f"[integration] WARNING: {message}")
