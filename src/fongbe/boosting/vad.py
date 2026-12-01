from __future__ import annotations

import importlib.resources
from pathlib import Path
import shutil
from typing import Any, Callable

import numpy as np
import torch


def _create_single_thread_ort_session(onnx_path: Path):
    import onnxruntime as ort  # type: ignore[import-not-found]

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )


def export_silero_vad_onnx(dst_path: str | Path) -> Path:
    """Copy bundled ``silero_vad.onnx`` weights to ``dst_path`` for ``--weights`` accounting."""
    try:
        import silero_vad  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "silero-vad is required to locate bundled silero_vad.onnx (install `silero-vad>=6.2.3`)."
        ) from exc

    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    candidates = [
        Path(silero_vad.__file__).resolve().parent / "data" / "silero_vad.onnx",
        Path(silero_vad.__file__).resolve().parent / "files" / "silero_vad.onnx",
    ]
    src: Path | None = next((p for p in candidates if p.is_file()), None)
    if src is None:
        try:
            res = importlib.resources.files("silero_vad").joinpath("data/silero_vad.onnx")
            with importlib.resources.as_file(res) as resolved:
                if resolved.is_file():
                    shutil.copy2(resolved, dst)
                    return dst
        except Exception:
            pass
        raise FileNotFoundError("Could not locate bundled silero_vad.onnx inside the silero_vad package.")

    shutil.copy2(src, dst)
    return dst


def _merge_speech_segments(
    segments: list[dict[str, int]],
    total_samples: int,
    sample_rate: int,
    max_chunk_sec: float,
) -> list[tuple[int, int]]:
    """Merge adjacent VAD segments into contiguous slices up to ``max_chunk_sec``."""
    max_chunk_samples = max(1, int(round(float(max_chunk_sec) * float(sample_rate))))
    expanded: list[tuple[int, int]] = []
    for seg in segments:
        s = max(0, int(seg["start"]))
        e = min(total_samples, int(seg["end"]))
        if e <= s:
            continue
        while (e - s) > max_chunk_samples:
            expanded.append((s, s + max_chunk_samples))
            s += max_chunk_samples
        if e > s:
            expanded.append((s, e))

    merged: list[tuple[int, int]] = []
    for s, e in expanded:
        if not merged:
            merged.append((s, e))
            continue
        prev_s, prev_e = merged[-1]
        if (e - prev_s) <= max_chunk_samples:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


class OfflineSileroVAD:
    """Offline single-thread Silero VAD using pre-decoded 16 kHz waveforms and ONNX Runtime.

    Never invokes ``silero_vad.read_audio()`` (so ``torchaudio``/``torchcodec`` are not required)
    and resets VAD recurrent state before every utterance.
    """

    def __init__(
        self,
        *,
        vad_onnx_path: str | Path | None = None,
        model: Any = None,
        speech_timestamps_fn: Callable[..., list[dict[str, int]]] | None = None,
    ):
        self._speech_timestamps_fn = speech_timestamps_fn

        if model is not None:
            self._model = model
            if self._speech_timestamps_fn is None:
                try:
                    from silero_vad import get_speech_timestamps  # type: ignore[import-not-found]

                    self._speech_timestamps_fn = get_speech_timestamps
                except ImportError as exc:
                    raise ImportError(
                        "Provide `speech_timestamps_fn` or install `silero-vad>=6.2.3`."
                    ) from exc
            return

        if vad_onnx_path is not None:
            onnx_file = Path(vad_onnx_path)
            if not onnx_file.is_file():
                raise FileNotFoundError(f"Silero VAD ONNX model not found: '{onnx_file}'")
            try:
                from silero_vad import get_speech_timestamps  # type: ignore[import-not-found]
                from silero_vad.utils_vad import OnnxWrapper  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "silero-vad and onnxruntime are required for OfflineSileroVAD "
                    "(install `silero-vad>=6.2.3` and `onnxruntime>=1.16.1`)."
                ) from exc

            wrapper = OnnxWrapper(str(onnx_file), force_onnx_cpu=True)
            wrapper.session = _create_single_thread_ort_session(onnx_file)
            self._model = wrapper
            if self._speech_timestamps_fn is None:
                self._speech_timestamps_fn = get_speech_timestamps
            return

        try:
            from silero_vad import get_speech_timestamps, load_silero_vad  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "silero-vad and onnxruntime are required for OfflineSileroVAD "
                "(install `silero-vad>=6.2.3` and `onnxruntime>=1.16.1`)."
            ) from exc

        self._model = load_silero_vad(onnx=True)
        sess = getattr(self._model, "session", None)
        if sess is not None and hasattr(sess, "_model_path"):
            try:
                self._model.session = _create_single_thread_ort_session(Path(sess._model_path))
            except Exception:
                pass
        if self._speech_timestamps_fn is None:
            self._speech_timestamps_fn = get_speech_timestamps

    def reset_states(self) -> None:
        if hasattr(self._model, "reset_states"):
            self._model.reset_states()

    def extract_speech_chunks(
        self,
        wav: np.ndarray,
        sample_rate: int = 16000,
        *,
        threshold: float = 0.35,
        min_speech_duration_ms: int = 200,
        min_silence_duration_ms: int = 300,
        speech_pad_ms: int = 150,
        max_chunk_sec: float = 30.0,
    ) -> list[np.ndarray]:
        """Detect speech timestamps, pad softly for Fongbe tones, and merge up to ``max_chunk_sec``."""
        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1).astype(np.float32, copy=False)

        self.reset_states()
        if arr.size == 0:
            return []

        audio_tensor = torch.from_numpy(np.ascontiguousarray(arr))
        segments = self._speech_timestamps_fn(
            audio_tensor,
            self._model,
            threshold=float(threshold),
            sampling_rate=int(sample_rate),
            min_speech_duration_ms=int(min_speech_duration_ms),
            min_silence_duration_ms=int(min_silence_duration_ms),
            speech_pad_ms=int(speech_pad_ms),
            return_seconds=False,
        )
        if not segments:
            return []

        merged_spans = _merge_speech_segments(
            segments=segments,
            total_samples=int(arr.shape[0]),
            sample_rate=int(sample_rate),
            max_chunk_sec=float(max_chunk_sec),
        )
        return [arr[start:end] for start, end in merged_spans if end > start]
