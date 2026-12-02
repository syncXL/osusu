from __future__ import annotations

import importlib.util
import json
import os
import resource
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

MAX_SIZE_BYTES = 1_000_000_000  # 1,000 MB (decimal, NOT MiB)
MAX_MEMORY_BYTES = 2_000_000_000  # 2.0 GB (decimal, NOT GiB)
MAX_RTF = 1.0

_DEFAULT_THREADS = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "TF_NUM_INTRAOP_THREADS": "1",
    "TF_NUM_INTEROP_THREADS": "1",
    "ONNXRUNTIME_NUM_THREADS": "1",
}


def _official_script_default_path() -> Path:
    candidates = (
        Path(__file__).resolve().parents[1] / "utils" / "measure_frugality.py",
        Path(__file__).resolve().parents[3] / "data" / "measure_frugality.py",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


def _load_official_frugality_module(script_path: str | Path | None = None):
    """Load ``data/measure_frugality.py`` when present so limits and formulas stay identical."""
    resolved = Path(script_path) if script_path is not None else _official_script_default_path()
    if not resolved.is_file():
        return None
    spec = importlib.util.spec_from_file_location("fongbe_measure_frugality", resolved)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fallback_weights_size(paths: Sequence[str | Path]) -> tuple[int, dict[str, int]]:
    seen: set[Path] = set()
    total = 0
    detail: dict[str, int] = {}
    for item in paths:
        p = Path(item)
        if not p.exists():
            raise FileNotFoundError(f"Model path not found for size profiling: '{p}'")
        files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
        if not files:
            raise FileNotFoundError(f"No weight files found under '{p}'")
        subtotal = 0
        for f in files:
            resolved = f.resolve()
            if resolved not in seen:
                seen.add(resolved)
                subtotal += f.stat().st_size
        detail[str(item)] = subtotal
        total += subtotal
    return total, detail


def _read_linux_vmhwm_bytes() -> int:
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        return 0
    try:
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except Exception:
        return 0
    return 0


def _extract_waveforms(
    audio_samples: Sequence[np.ndarray | dict[str, Any]],
    sample_rate: int,
) -> tuple[list[np.ndarray], float]:
    waveforms: list[np.ndarray] = []
    total_samples = 0
    for item in audio_samples:
        if isinstance(item, dict):
            arr = item.get("array")
            if arr is None and isinstance(item.get("audio"), dict):
                arr = item["audio"].get("array")
            wav = np.asarray(arr, dtype=np.float32)
        else:
            wav = np.asarray(item, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=1).astype(np.float32, copy=False)
        waveforms.append(wav)
        total_samples += int(wav.shape[0])
    return waveforms, total_samples / max(1.0, float(sample_rate))


def run_official_frugality_check(
    weights_paths: Sequence[str | Path],
    command_template: str,
    csv_path: str | Path,
    root_dir: str | Path | None = None,
    limit: int | None = None,
    report_json: str | Path = "/tmp/frugality_report.json",
    allow_network: bool = False,
    script_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the official ``data/measure_frugality.py`` subprocess harness and parse its report.

    Never raises merely because the harness returned exit code 1 for non-compliance, allowing
    callers to inspect ``verdict`` and ``exit_code`` programmatically.
    """
    resolved_script = Path(script_path) if script_path is not None else _official_script_default_path()
    if not resolved_script.is_file():
        raise FileNotFoundError(f"Official frugality script not found: '{resolved_script}'")

    if isinstance(weights_paths, (str, Path)):
        weights_seq: Sequence[str | Path] = [weights_paths]
    else:
        weights_seq = list(weights_paths)
    if not weights_seq:
        raise ValueError("weights_paths must contain at least one file or directory path.")

    report_path = Path(report_json)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    cmd: list[str] = [sys.executable, str(resolved_script)]
    for w in weights_seq:
        cmd.extend(["--weights", str(w)])
    cmd.extend(["--command", str(command_template), "--csv", str(csv_path)])
    if root_dir is not None:
        cmd.extend(["--root", str(root_dir)])
    if limit is not None:
        cmd.extend(["--limit", str(int(limit))])
    cmd.extend(["--report", str(report_path)])
    if allow_network:
        cmd.append("--allow-network")

    proc = subprocess.run(cmd, check=False)
    if not report_path.is_file():
        raise RuntimeError(
            f"Frugality script exited with code {proc.returncode} without writing '{report_path}'."
        )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["exit_code"] = int(proc.returncode)
    return report


def profile_cpu_frugality(
    infer_fn: Callable[[Any], Any],
    audio_samples: Sequence[np.ndarray | dict[str, Any]],
    model_dir_or_path: str | Path | Sequence[str | Path],
    sample_rate: int = 16000,
) -> dict[str, Any]:
    """In-process single-thread CPU profiler aligned with ``data/measure_frugality.py``.

    Enforces exact decimal competition thresholds:
    ``MAX_SIZE_BYTES = 1_000_000_000`` (1,000 MB decimal),
    ``MAX_MEMORY_BYTES = 2_000_000_000`` (2.0 GB decimal), and ``MAX_RTF = 1.0``,
    and deduplicates resolved file paths when summing ``--weights`` size.
    """
    official = _load_official_frugality_module()
    max_size_bytes = int(getattr(official, "MAX_SIZE", MAX_SIZE_BYTES))
    max_rtf = float(getattr(official, "MAX_RTF", MAX_RTF))
    max_memory_bytes = int(getattr(official, "MAX_MEMORY", MAX_MEMORY_BYTES))
    threads_env = dict(getattr(official, "THREADS", _DEFAULT_THREADS))

    for var, val in threads_env.items():
        os.environ[var] = str(val)

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)

    prev_affinity = None
    if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
        try:
            prev_affinity = os.sched_getaffinity(0)
            if len(prev_affinity) > 1:
                os.sched_setaffinity(0, {min(prev_affinity)})
        except OSError:
            prev_affinity = None

    weight_items = (
        [model_dir_or_path]
        if isinstance(model_dir_or_path, (str, Path))
        else list(model_dir_or_path)
    )
    for item in weight_items:
        if not Path(item).exists():
            if prev_affinity is not None:
                os.sched_setaffinity(0, prev_affinity)
            torch.set_num_threads(prev_threads)
            raise FileNotFoundError(f"Model path not found for size profiling: '{item}'")

    if official is not None and hasattr(official, "weights_size"):
        size_bytes, _ = official.weights_size([str(x) for x in weight_items])
    else:
        size_bytes, _ = _fallback_weights_size(weight_items)

    waveforms, audio_duration_sec = _extract_waveforms(audio_samples, sample_rate=sample_rate)

    tracemalloc.start()
    try:
        t0 = time.perf_counter()
        try:
            infer_fn(waveforms)
        except (TypeError, AttributeError, ValueError):
            for wav in waveforms:
                infer_fn(wav)
        wall_time_sec = time.perf_counter() - t0
        _, trace_peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        torch.set_num_threads(prev_threads)
        if prev_affinity is not None:
            try:
                os.sched_setaffinity(0, prev_affinity)
            except OSError:
                pass

    tree_bytes = 0
    if official is not None and hasattr(official, "tree_memory") and os.path.isdir("/proc"):
        tree_bytes = int(official.tree_memory(os.getpid()))
    rusage_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    vmhwm_bytes = _read_linux_vmhwm_bytes()

    peak_bytes = max(tree_bytes, rusage_bytes, vmhwm_bytes, int(trace_peak_bytes))
    disk_size_mb = size_bytes / 1e6
    peak_ram_mb = peak_bytes / 1e6
    cpu_rtf = wall_time_sec / max(audio_duration_sec, 1e-9)

    pass_size = bool(size_bytes <= max_size_bytes)
    pass_ram = bool(peak_bytes <= max_memory_bytes)
    pass_rtf = bool(cpu_rtf <= max_rtf)

    return {
        "size_bytes": int(size_bytes),
        "disk_size_mb": float(disk_size_mb),
        "peak_memory_bytes": int(peak_bytes),
        "peak_ram_mb": float(peak_ram_mb),
        "audio_duration_sec": float(audio_duration_sec),
        "wall_time_sec": float(wall_time_sec),
        "cpu_rtf": float(cpu_rtf),
        "pass_size_1000mb": pass_size,
        "pass_disk_1000mb": pass_size,
        "pass_ram_2048mb": pass_ram,
        "pass_rtf_1_0": pass_rtf,
    }
