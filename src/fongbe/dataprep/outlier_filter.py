"""Token-to-duration outlier filtering for noisy ASR training splits."""

from __future__ import annotations

import logging
import math
from typing import Any, Callable, Iterable, Mapping

logger = logging.getLogger(__name__)

_TEXT_KEYS = ("transcription", "text", "sentence", "syllables")
_CERTAIN_VALUES = frozenset({"certain", "reliable", "train_reliable", "clean", "religious", "train_religious", "false", "0"})
_UNCERTAIN_VALUES = frozenset({"uncertain", "train_uncertain", "true", "1"})


def _extract_duration_sec(sample: Any, sample_rate: int = 16000) -> float | None:
    """Resolve utterance duration in seconds from metadata dict or NeMo sample."""
    if isinstance(sample, Mapping):
        dur = sample.get("duration")
        if dur is not None:
            try:
                val = float(dur)
                if math.isfinite(val) and val > 0.0:
                    return val
            except (TypeError, ValueError):
                pass
        sig_len = sample.get("a_sig_length")
        if sig_len is not None:
            sr = int(sample.get("sample_rate", sample_rate))
            val = float(sig_len.item() if hasattr(sig_len, "item") else sig_len) / max(1, sr)
            return val if val > 0.0 else None
        if "audio_signal" in sample:
            sig = sample["audio_signal"]
            sr = int(sample.get("sample_rate", sample_rate))
            val = float(len(sig)) / max(1, sr)
            return val if val > 0.0 else None
        audio = sample.get("audio")
        if isinstance(audio, Mapping) and audio.get("array") is not None:
            sr = int(audio.get("sampling_rate", sample_rate))
            val = float(len(audio["array"])) / max(1, sr)
            return val if val > 0.0 else None
        return None

    if isinstance(sample, (tuple, list)) and len(sample) > 1:
        sig_len = sample[1]
        val = float(sig_len.item() if hasattr(sig_len, "item") else sig_len) / max(1, int(sample_rate))
        return val if val > 0.0 else None
    return None


def _extract_text(sample: Mapping[str, Any], text_key: str | None = None) -> str | None:
    keys = (text_key,) + _TEXT_KEYS if text_key else _TEXT_KEYS
    for key in keys:
        if key in sample and sample[key] is not None:
            val = sample[key]
            if isinstance(val, float) and math.isnan(val):
                return None
            return str(val)
    return None


def _is_corrupted_text(text: str | None) -> bool:
    if text is None:
        return True
    stripped = text.strip()
    if not stripped:
        return True
    if "\ufffd" in stripped:
        return True
    # Must contain at least one alphabetic or alphanumeric character
    return not any(ch.isalnum() for ch in stripped)


def _count_tokens(
    sample: Any,
    *,
    tokenizer: Any = None,
    text_key: str | None = None,
) -> int:
    """Return token count (using pre-tokenized length, `tokenizer`, or pre-tokenization char/syllable count)."""
    if isinstance(sample, Mapping):
        if "transcript_length" in sample and sample["transcript_length"] is not None:
            tl = sample["transcript_length"]
            return int(tl.item() if hasattr(tl, "item") else tl)
        if "transcripts" in sample and sample["transcripts"] is not None:
            return int(len(sample["transcripts"]))
        if "tokens" in sample and sample["tokens"] is not None:
            return int(len(sample["tokens"]))

        text = _extract_text(sample, text_key=text_key)
        if _is_corrupted_text(text):
            return 0
        assert text is not None
        if tokenizer is not None:
            if hasattr(tokenizer, "text_to_ids"):
                return len(tokenizer.text_to_ids(text))
            if hasattr(tokenizer, "encode"):
                return len(tokenizer.encode(text))
            if callable(tokenizer):
                return len(tokenizer(text))
        # Pre-tokenization fallback: non-whitespace character count tracks speaking rate reliably
        return sum(1 for ch in text if not ch.isspace())

    if isinstance(sample, (tuple, list)) and len(sample) > 3:
        tl = sample[3]
        return int(tl.item() if hasattr(tl, "item") else tl)
    if isinstance(sample, (tuple, list)) and len(sample) > 2:
        return int(len(sample[2]))
    return 0


def is_uncertain_sample(sample: Mapping[str, Any]) -> bool | None:
    """Determine certainty from sample metadata; returns ``None`` if no certainty column exists."""
    if "is_uncertain" in sample and sample["is_uncertain"] is not None:
        return bool(sample["is_uncertain"])
    if "_is_uncertain" in sample and sample["_is_uncertain"] is not None:
        return bool(sample["_is_uncertain"])

    for key in ("certainty", "reliability", "split", "source_split", "subset"):
        if key not in sample or sample[key] is None:
            continue
        norm = str(sample[key]).strip().lower()
        if norm in _UNCERTAIN_VALUES or "uncertain" in norm:
            return True
        if norm in _CERTAIN_VALUES or "reliable" in norm or "certain" in norm:
            return False
    return None


def compute_mean_std(values: Iterable[float]) -> tuple[float, float]:
    """Compute population ``(mean, std)`` for a sequence of floats."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    mean = sum(vals) / n
    if n == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in vals) / n
    return mean, math.sqrt(max(0.0, var))


def compute_tokens_per_sec(
    sample: Any,
    *,
    tokenizer: Any = None,
    text_key: str | None = None,
    sample_rate: int = 16000,
) -> tuple[float, float, int]:
    """Return ``(tokens_per_sec, duration_sec, token_count)`` for one sample."""
    dur = _extract_duration_sec(sample, sample_rate=sample_rate)
    tok_count = _count_tokens(sample, tokenizer=tokenizer, text_key=text_key)
    if dur is None or dur <= 0.0 or tok_count <= 0:
        return 0.0, (dur or 0.0), tok_count
    return float(tok_count) / float(dur), float(dur), int(tok_count)


def filter_token_duration_outliers(
    rows: Iterable[Mapping[str, Any]],
    *,
    tokenizer: Any = None,
    text_key: str | None = None,
    min_duration: float = 0.0,
    max_duration: float = 45.0,
    sigma: float | None = None,
    uncertain_sigma: float = 2.0,
    global_sigma: float = 3.0,
    uncertain_only: bool | None = None,
    sample_rate: int = 16000,
    label: str = "dataset",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop empty/corrupted rows, honor ``max_duration``, and filter token-rate outliers.

    When certainty metadata distinguishes ``Train_uncertain`` from ``Train_reliable``
    (or ``uncertain_only=True``), ``mean ± 2 * std`` (``uncertain_sigma``) is applied
    strictly to ``Train_uncertain`` rows while ``Train_reliable`` only drops empty/corrupted
    or out-of-duration rows. When no certainty column exists (e.g., ``nolimitsxl/osusu``
    in Stage 1), a conservative ``mean ± 3 * std`` (``global_sigma``) filter is applied.
    """
    candidates: list[tuple[dict[str, Any], float, float, bool | None]] = []
    total_rows = 0
    empty_or_corrupted_dropped = 0
    duration_dropped = 0
    saw_certainty_flag = False

    for raw in rows:
        total_rows += 1
        row = dict(raw)
        dur = _extract_duration_sec(row, sample_rate=sample_rate)
        if dur is None or dur < float(min_duration) or (max_duration is not None and dur > float(max_duration)):
            duration_dropped += 1
            continue

        # Check empty/corrupted transcripts for both Certain and Uncertain rows
        raw_text = _extract_text(row, text_key=text_key)
        has_pretokenized = any(k in row and row[k] is not None for k in ("transcript_length", "transcripts", "tokens"))
        if not has_pretokenized and _is_corrupted_text(raw_text):
            empty_or_corrupted_dropped += 1
            continue

        tok_count = _count_tokens(row, tokenizer=tokenizer, text_key=text_key)
        if tok_count <= 0:
            empty_or_corrupted_dropped += 1
            continue

        cert = is_uncertain_sample(row)
        if cert is not None:
            saw_certainty_flag = True
        rate = float(tok_count) / float(dur)
        candidates.append((row, rate, dur, cert))

    use_uncertain_only = bool(uncertain_only) if uncertain_only is not None else saw_certainty_flag

    kept: list[dict[str, Any]] = []
    certain_kept = 0
    uncertain_total = 0
    uncertain_kept = 0
    uncertain_outlier_dropped = 0
    global_outlier_dropped = 0
    mean_rate = 0.0
    std_rate = 0.0

    if use_uncertain_only:
        active_sigma = float(sigma if sigma is not None else uncertain_sigma)
        uncertain_rates = [rate for _, rate, _, cert in candidates if cert is True or uncertain_only is True]
        mean_rate, std_rate = compute_mean_std(uncertain_rates)

        for row, rate, _, cert in candidates:
            is_unc = True if uncertain_only is True else (cert is True)
            if not is_unc:
                kept.append(row)
                certain_kept += 1
                continue
            uncertain_total += 1
            if std_rate > 0.0 and len(uncertain_rates) >= 2 and abs(rate - mean_rate) > active_sigma * std_rate:
                uncertain_outlier_dropped += 1
                continue
            kept.append(row)
            uncertain_kept += 1

        msg = (
            f"[outlier_filter:{label}] filtered {uncertain_outlier_dropped}/{uncertain_total} "
            f"Train_uncertain outlier rows (sigma=±{active_sigma:g}, mean={mean_rate:.2f} tok/s, "
            f"std={std_rate:.2f}, max_duration={max_duration}); kept {certain_kept} Train_reliable rows "
            f"(dropped {empty_or_corrupted_dropped} empty/corrupted, {duration_dropped} duration)."
        )
    else:
        active_sigma = float(sigma if sigma is not None else global_sigma)
        all_rates = [rate for _, rate, _, _ in candidates]
        mean_rate, std_rate = compute_mean_std(all_rates)

        for row, rate, _, _ in candidates:
            if std_rate > 0.0 and len(all_rates) >= 2 and abs(rate - mean_rate) > active_sigma * std_rate:
                global_outlier_dropped += 1
                continue
            kept.append(row)

        msg = (
            f"[outlier_filter:{label}] filtered {global_outlier_dropped}/{len(candidates)} "
            f"outlier rows across Stage stream (sigma=±{active_sigma:g}, mean={mean_rate:.2f} tok/s, "
            f"std={std_rate:.2f}, max_duration={max_duration}, empty_dropped={empty_or_corrupted_dropped}, "
            f"duration_dropped={duration_dropped})."
        )

    logger.info(msg)
    stats = {
        "total_rows": total_rows,
        "kept_rows": len(kept),
        "empty_or_corrupted_dropped": empty_or_corrupted_dropped,
        "duration_dropped": duration_dropped,
        "certain_kept": certain_kept,
        "uncertain_total": uncertain_total,
        "uncertain_kept": uncertain_kept,
        "uncertain_outlier_dropped": uncertain_outlier_dropped,
        "global_outlier_dropped": global_outlier_dropped,
        "mean_tokens_per_sec": mean_rate,
        "std_tokens_per_sec": std_rate,
        "sigma_used": active_sigma,
        "max_duration": max_duration,
    }
    return kept, stats


class StreamingTokenRateFilter:
    """Streaming token-to-duration outlier filter using initial-window or fixed ``(mean, std)``."""

    def __init__(
        self,
        sigma: float = 3.0,
        *,
        calib_size: int = 512,
        sample_rate: int = 16000,
        mean: float | None = None,
        std: float | None = None,
        label: str = "stream",
        log_every: int = 5000,
        on_drop_fn: Callable[[int, int], None] | None = None,
    ):
        self.sigma = float(sigma)
        self.calib_size = max(2, int(calib_size))
        self.sample_rate = int(sample_rate)
        self.mean = float(mean) if mean is not None else None
        self.std = float(std) if std is not None else None
        self.label = label
        self.log_every = max(1, int(log_every))
        self.on_drop_fn = on_drop_fn

        self._calib_buf: list[tuple[Any, float]] = []
        self.total_checked = 0
        self.outlier_dropped = 0
        self.empty_dropped = 0
        self.kept_count = 0

    def reset_stats(self) -> None:
        self._calib_buf.clear()
        self.total_checked = 0
        self.outlier_dropped = 0
        self.empty_dropped = 0
        self.kept_count = 0

    def _is_inlier(self, rate: float) -> bool:
        if self.mean is None or self.std is None or self.std <= 0.0:
            return True
        return abs(rate - self.mean) <= self.sigma * self.std

    def _finalize_calibration(self) -> list[Any]:
        if not self._calib_buf:
            return []
        if self.mean is None or self.std is None:
            self.mean, self.std = compute_mean_std(rate for _, rate in self._calib_buf)
        kept: list[Any] = []
        dropped_here = 0
        for item, rate in self._calib_buf:
            if len(self._calib_buf) >= 2 and not self._is_inlier(rate):
                self.outlier_dropped += 1
                dropped_here += 1
            else:
                self.kept_count += 1
                kept.append(item)
        self._calib_buf.clear()
        logger.info(
            "[outlier_filter:%s] calibrated mean=%.2f tok/s, std=%.2f (sigma=±%g), "
            "filtered=%d/%d buffered rows.",
            self.label,
            self.mean or 0.0,
            self.std or 0.0,
            self.sigma,
            self.outlier_dropped,
            self.total_checked,
        )
        if dropped_here and self.on_drop_fn is not None:
            self.on_drop_fn(self.outlier_dropped, self.total_checked)
        return kept

    def push(self, item: Any, *, tokenizer: Any = None) -> list[Any]:
        """Consume one sample and return 0+ kept samples once calibrated."""
        rate, dur, tok_count = compute_tokens_per_sec(
            item, tokenizer=tokenizer, sample_rate=self.sample_rate
        )
        self.total_checked += 1
        if dur <= 0.0 or tok_count <= 0:
            self.empty_dropped += 1
            return []

        if self.mean is None or self.std is None:
            self._calib_buf.append((item, rate))
            if len(self._calib_buf) >= self.calib_size:
                return self._finalize_calibration()
            return []

        if not self._is_inlier(rate):
            self.outlier_dropped += 1
            if self.outlier_dropped % self.log_every == 0 or (self.total_checked % self.log_every == 0):
                logger.info(
                    "[outlier_filter:%s] filtered=%d outlier rows out of %d scanned (sigma=±%g).",
                    self.label,
                    self.outlier_dropped,
                    self.total_checked,
                    self.sigma,
                )
            return []

        self.kept_count += 1
        if self.total_checked % self.log_every == 0:
            logger.info(
                "[outlier_filter:%s] scanned=%d, kept=%d, filtered_outliers=%d (sigma=±%g).",
                self.label,
                self.total_checked,
                self.kept_count,
                self.outlier_dropped,
                self.sigma,
            )
        return [item]

    def flush(self) -> list[Any]:
        """Flush any buffered calibration samples at end of stream."""
        return self._finalize_calibration()
