"""ONNX Runtime CPU session management and graceful fallback checks."""

from __future__ import annotations

import json
import os
import stat
import threading
from pathlib import Path
from typing import Any

MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_SCENE_MODEL_PATH = MODELS_DIR / "thermal_scene_v1.onnx"
DEFAULT_ACTION_MODEL_PATH = MODELS_DIR / "thermal_action_v1.onnx"
DEFAULT_MANIFEST_PATH = MODELS_DIR / "model_manifest.json"

_CACHE_LOCK = threading.Lock()
_SESSION_CACHE: dict[tuple[str, int, int], Any] = {}
_RESOLVED_PATH_CACHE: dict[str, str] = {}


def _import_ort() -> Any | None:
    try:
        import onnxruntime as ort  # type: ignore

        return ort
    except Exception:
        return None


def load_ort_session(model_path: Path | str | None) -> Any | None:
    """Load and cache a single-threaded CPU ONNX Runtime InferenceSession, or return None."""
    if model_path is None:
        return None
    raw_key = str(model_path)
    resolved = _RESOLVED_PATH_CACHE.get(raw_key)
    if resolved is None:
        try:
            resolved = str(Path(raw_key).resolve())
            _RESOLVED_PATH_CACHE[raw_key] = resolved
        except OSError:
            return None

    try:
        st = os.stat(resolved)
        if not stat.S_ISREG(st.st_mode):
            return None
        mtime_ns = st.st_mtime_ns
        file_size = st.st_size
    except OSError:
        return None

    cache_key = (resolved, mtime_ns, file_size)
    with _CACHE_LOCK:
        cached = _SESSION_CACHE.get(cache_key)
        if cached is not None:
            return cached
        ort = _import_ort()
        if ort is None:
            return None
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(resolved, sess_options=opts, providers=["CPUExecutionProvider"])
        except Exception:
            return None
        _SESSION_CACHE[cache_key] = sess
        return sess


def clear_ort_session_cache() -> None:
    with _CACHE_LOCK:
        _SESSION_CACHE.clear()
        _RESOLVED_PATH_CACHE.clear()


def is_ml_available(
    *,
    scene_path: Path | None = None,
    action_path: Path | None = None,
    require_action: bool = True,
) -> bool:
    """Return True iff onnxruntime is usable and required ONNX weights exist and load cleanly."""
    s_path = DEFAULT_SCENE_MODEL_PATH if scene_path is None else Path(scene_path)
    if load_ort_session(s_path) is None:
        return False
    if require_action:
        a_path = DEFAULT_ACTION_MODEL_PATH if action_path is None else Path(action_path)
        if load_ort_session(a_path) is None:
            return False
    return True


def read_model_manifest(manifest_path: Path | None = None) -> dict[str, Any] | None:
    path = DEFAULT_MANIFEST_PATH if manifest_path is None else Path(manifest_path)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except Exception:
        return None


def get_ml_runtime_status(
    *,
    scene_path: Path | None = None,
    action_path: Path | None = None,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Return diagnostic availability status for ONNX Runtime and shipped v1 weights."""
    ort = _import_ort()
    s_path = DEFAULT_SCENE_MODEL_PATH if scene_path is None else Path(scene_path)
    a_path = DEFAULT_ACTION_MODEL_PATH if action_path is None else Path(action_path)
    scene_ok = load_ort_session(s_path) is not None if ort is not None else False
    action_ok = load_ort_session(a_path) is not None if ort is not None else False
    return {
        "ort_installed": ort is not None,
        "ort_version": getattr(ort, "__version__", None) if ort is not None else None,
        "scene_model_exists": s_path.is_file(),
        "action_model_exists": a_path.is_file(),
        "scene_loaded": scene_ok,
        "action_loaded": action_ok,
        "available": bool(ort is not None and scene_ok and action_ok),
        "manifest": read_model_manifest(manifest_path),
    }
