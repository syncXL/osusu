"""Centralized lazy audio decoding for HF streaming ``Audio(decode=False)`` datasets."""

from __future__ import annotations

import io
import math
from typing import Any, Callable

import numpy as np
import soundfile as sf


def _resample_waveform(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Polyphase resample ``wav`` from ``orig_sr`` to ``target_sr``."""
    from scipy.signal import resample_poly

    g = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return resample_poly(wav, up=up, down=down).astype(np.float32, copy=False)


def decode_audio_sample(
    sample: dict[str, Any],
    target_sample_rate: int = 16000,
    resample_fn: Callable[[np.ndarray, int, int], np.ndarray] | None = None,
) -> tuple[np.ndarray, int]:
    """Lazily decode a streaming HF audio item to mono float32 at ``target_sample_rate``.

    Uses ``soundfile`` on ``audio["bytes"]`` or ``audio["path"]`` to bypass TorchCodec,
    averages channels only when ``ndim > 1``, and resamples strictly when
    ``sr != target_sample_rate``.
    """
    audio = sample.get("audio", sample)
    if not isinstance(audio, dict):
        raise TypeError(f"Expected dict audio payload, got {type(audio).__name__}")

    if "array" in audio and audio["array"] is not None:
        wav = np.asarray(audio["array"], dtype=np.float32)
        sr = int(audio.get("sampling_rate", target_sample_rate))
    else:
        raw_bytes = audio.get("bytes")
        source = io.BytesIO(raw_bytes) if raw_bytes is not None else audio.get("path")
        if source is None:
            raise KeyError("Audio entry must contain 'array', 'bytes', or 'path'.")
        wav, sr = sf.read(source, dtype="float32")
        wav = np.asarray(wav, dtype=np.float32)

    if wav.ndim > 1:
        wav = wav.mean(axis=1).astype(np.float32, copy=False)

    if int(sr) != int(target_sample_rate):
        fn = resample_fn or _resample_waveform
        wav = fn(wav, int(sr), int(target_sample_rate))
        sr = int(target_sample_rate)

    return wav, int(sr)
