from __future__ import annotations

import csv
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from compressed_tensors.compressors import ModelCompressor
from torch import nn

from fongbe.dataprep.text import score_zindi
from fongbe.evaluation.metrics import compute_all_metrics
from fongbe.quantization.algorithms import LayerQuantDiagnostics
from fongbe.quantization.schemes import QuantizationSpec


def _levenshtein_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Compute edit distance between two sequences using rapidfuzz when available."""
    try:
        from rapidfuzz.distance import Levenshtein

        return int(Levenshtein.distance(a, b))
    except ImportError:
        n, m = len(a), len(b)
        dp = list(range(m + 1))
        for i in range(1, n + 1):
            prev = dp[0]
            dp[0] = i
            for j in range(1, m + 1):
                cur = dp[j]
                if a[i - 1] == b[j - 1]:
                    dp[j] = prev
                else:
                    dp[j] = 1 + min(prev, dp[j], dp[j - 1])
                prev = cur
        return dp[m]


def _normalize_for_eval(text: str) -> str:
    normed = unicodedata.normalize("NFD", text or "").lower()
    return " ".join(normed.split())


def compute_wer_and_cer(pairs: Sequence[tuple[str, str]]) -> tuple[float, float]:
    """Compute corpus-level WER and CER over `(reference, hypothesis)` pairs."""
    word_edits = 0
    ref_words = 0
    char_edits = 0
    ref_chars = 0

    for ref, hyp in pairs:
        r_norm = _normalize_for_eval(ref)
        h_norm = _normalize_for_eval(hyp)

        r_w = r_norm.split()
        h_w = h_norm.split()
        word_edits += _levenshtein_distance(r_w, h_w)
        ref_words += len(r_w)

        r_c = list(r_norm)
        h_c = list(h_norm)
        char_edits += _levenshtein_distance(r_c, h_c)
        ref_chars += len(r_c)

    wer = word_edits / max(1, ref_words)
    cer = char_edits / max(1, ref_chars)
    return float(wer), float(cer)


def compute_zindi_eval_metrics(pairs: Sequence[tuple[str, str]]) -> dict[str, float]:
    """Compute WER, CER, and official Zindi tonal metrics (`zindi_w_wer`, `TSER`, `TER_conditional`)."""
    if not pairs:
        return {
            "wer": 0.0,
            "cer": 0.0,
            "zindi_w_wer": 0.0,
            "TSER": 0.0,
            "TER_conditional": 0.0,
        }
    refs = [r for r, _ in pairs]
    preds = [p for _, p in pairs]
    metrics = compute_all_metrics(refs, preds)
    zindi = score_zindi(list(pairs))
    return {
        "wer": float(metrics["wer"]),
        "cer": float(metrics["cer"]),
        "zindi_w_wer": float(metrics["zindi_w_wer"]),
        "TSER": float(zindi["TSER"]),
        "TER_conditional": float(zindi["TER_conditional"]),
    }


@dataclass
class EvaluationReport:
    algorithm: str
    scheme: str
    bits: int
    granularity: str
    block_size: int
    static_ptq: bool
    calib_method: str
    calib_samples: int
    eval_samples: int
    wer_fp32: float
    wer_quant: float
    wer_delta: float
    cer_fp32: float
    cer_quant: float
    cer_delta: float
    size_mb_fp32: float
    size_mb_quant: float
    compression_ratio: float
    wer_threshold: float
    needs_qat: bool
    zindi_score_fp32: float = 0.0
    zindi_score_quant: float = 0.0
    zindi_score_delta: float = 0.0
    tser_fp32: float = 0.0
    tser_quant: float = 0.0
    ter_conditional_fp32: float = 0.0
    ter_conditional_quant: float = 0.0
    zindi_threshold: float | None = None
    size_mb_decimal: float = 0.0
    frugality_size_ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "scheme": self.scheme,
            "bits": self.bits,
            "granularity": self.granularity,
            "block_size": self.block_size,
            "static_ptq": self.static_ptq,
            "calib_method": self.calib_method,
            "calib_samples": self.calib_samples,
            "eval_samples": self.eval_samples,
            "wer_fp32": f"{self.wer_fp32:.6f}",
            "wer_quant": f"{self.wer_quant:.6f}",
            "wer_delta": f"{self.wer_delta:.6f}",
            "cer_fp32": f"{self.cer_fp32:.6f}",
            "cer_quant": f"{self.cer_quant:.6f}",
            "cer_delta": f"{self.cer_delta:.6f}",
            "zindi_score_fp32": f"{self.zindi_score_fp32:.6f}",
            "zindi_score_quant": f"{self.zindi_score_quant:.6f}",
            "zindi_score_delta": f"{self.zindi_score_delta:.6f}",
            "tser_fp32": f"{self.tser_fp32:.6f}",
            "tser_quant": f"{self.tser_quant:.6f}",
            "ter_conditional_fp32": f"{self.ter_conditional_fp32:.6f}",
            "ter_conditional_quant": f"{self.ter_conditional_quant:.6f}",
            "size_mb_fp32": f"{self.size_mb_fp32:.2f}",
            "size_mb_quant": f"{self.size_mb_quant:.2f}",
            "size_mb_decimal": f"{self.size_mb_decimal:.2f}",
            "frugality_size_ok": self.frugality_size_ok,
            "compression_ratio": f"{self.compression_ratio:.2f}",
            "wer_threshold": f"{self.wer_threshold:.6f}",
            "zindi_threshold": f"{self.zindi_threshold:.6f}" if self.zindi_threshold is not None else "",
            "needs_qat": self.needs_qat,
        }

    def to_numeric_dict(self) -> dict[str, Any]:
        """Return typed numeric/string metrics suitable for JSON and TensorBoard logging."""
        out: dict[str, Any] = {
            "algorithm": self.algorithm,
            "scheme": self.scheme,
            "bits": self.bits,
            "granularity": self.granularity,
            "block_size": self.block_size,
            "static_ptq": self.static_ptq,
            "calib_method": self.calib_method,
            "calib_samples": self.calib_samples,
            "eval_samples": self.eval_samples,
            "wer_fp32": self.wer_fp32,
            "wer_quant": self.wer_quant,
            "wer_delta": self.wer_delta,
            "cer_fp32": self.cer_fp32,
            "cer_quant": self.cer_quant,
            "cer_delta": self.cer_delta,
            "zindi_score_fp32": self.zindi_score_fp32,
            "zindi_score_quant": self.zindi_score_quant,
            "zindi_score_delta": self.zindi_score_delta,
            "tser_fp32": self.tser_fp32,
            "tser_quant": self.tser_quant,
            "ter_conditional_fp32": self.ter_conditional_fp32,
            "ter_conditional_quant": self.ter_conditional_quant,
            "size_mb_fp32": self.size_mb_fp32,
            "size_mb_quant": self.size_mb_quant,
            "size_mb_decimal": self.size_mb_decimal,
            "frugality_size_ok": self.frugality_size_ok,
            "compression_ratio": self.compression_ratio,
            "wer_threshold": self.wer_threshold,
            "needs_qat": self.needs_qat,
        }
        if self.zindi_threshold is not None:
            out["zindi_threshold"] = self.zindi_threshold
        return out


def build_evaluation_report(
    spec: QuantizationSpec,
    eval_samples: int,
    wer_fp32: float,
    wer_quant: float,
    cer_fp32: float,
    cer_quant: float,
    size_mb_fp32: float,
    size_mb_quant: float,
    wer_threshold: float = 0.01,
    *,
    zindi_score_fp32: float | None = None,
    zindi_score_quant: float | None = None,
    tser_fp32: float = 0.0,
    tser_quant: float = 0.0,
    ter_conditional_fp32: float = 0.0,
    ter_conditional_quant: float = 0.0,
    zindi_threshold: float | None = None,
    size_mb_decimal: float | None = None,
) -> EvaluationReport:
    """Create an EvaluationReport and compute deltas, decimal MB compliance, compression ratio, and QAT gate."""
    wer_delta = float(wer_quant - wer_fp32)
    cer_delta = float(cer_quant - cer_fp32)
    z_fp32 = float(zindi_score_fp32 or 0.0)
    z_quant = float(zindi_score_quant or 0.0)
    z_delta = float(z_quant - z_fp32) if (zindi_score_fp32 is not None and zindi_score_quant is not None) else 0.0

    effective_size_decimal = float(size_mb_decimal if size_mb_decimal is not None else size_mb_quant)
    compression_ratio = float(size_mb_fp32 / max(effective_size_decimal, 1e-9))

    if zindi_threshold is not None and zindi_score_fp32 is not None and zindi_score_quant is not None:
        needs_qat = bool(z_delta > float(zindi_threshold))
    else:
        needs_qat = bool(wer_delta > float(wer_threshold))

    return EvaluationReport(
        algorithm=spec.algorithm,
        scheme=spec.scheme,
        bits=spec.bits,
        granularity=spec.granularity,
        block_size=spec.block_size,
        static_ptq=spec.static_ptq,
        calib_method=spec.calib_method,
        calib_samples=spec.calib_samples if spec.requires_calibration else 0,
        eval_samples=eval_samples,
        wer_fp32=float(wer_fp32),
        wer_quant=float(wer_quant),
        wer_delta=wer_delta,
        cer_fp32=float(cer_fp32),
        cer_quant=float(cer_quant),
        cer_delta=cer_delta,
        size_mb_fp32=float(size_mb_fp32),
        size_mb_quant=float(size_mb_quant),
        compression_ratio=compression_ratio,
        wer_threshold=float(wer_threshold),
        needs_qat=needs_qat,
        zindi_score_fp32=z_fp32,
        zindi_score_quant=z_quant,
        zindi_score_delta=z_delta,
        tser_fp32=float(tser_fp32),
        tser_quant=float(tser_quant),
        ter_conditional_fp32=float(ter_conditional_fp32),
        ter_conditional_quant=float(ter_conditional_quant),
        zindi_threshold=float(zindi_threshold) if zindi_threshold is not None else None,
        size_mb_decimal=effective_size_decimal,
        frugality_size_ok=bool(effective_size_decimal <= 1000.0),
    )


@torch.no_grad()
def transcribe_samples(
    model: nn.Module,
    processor,
    samples: Sequence[dict[str, Any]],
    device: torch.device | str = "cpu",
    batch_size: int = 4,
    beam_size: int = 1,
) -> list[str]:
    """Run TDT greedy/beam decoding via ``TDTBeamSearchDecoder`` and return decoded transcripts."""
    if not samples:
        return []
    # Compressed-tensors checkpoints decompress encoder weights explicitly before forward.
    if hasattr(model, "ct_decompress_hook"):
        ModelCompressor.from_pretrained_model(model).decompress_model(model)
    model.eval()
    model = model.to(device=device)

    from fongbe.boosting.tdt_beam import TDTBeamSearchDecoder

    decoder = TDTBeamSearchDecoder(model, processor, beam_size=beam_size)
    enc_dtype = decoder._model_input_dtype()

    preds: list[str] = []
    step = max(1, int(batch_size))
    for start in range(0, len(samples), step):
        chunk = samples[start : start + step]
        arrays = [s["array"] for s in chunk]
        sr = int(chunk[0].get("sampling_rate", 16000))
        inputs = processor(arrays, sampling_rate=sr, return_tensors="pt", padding=True)
        input_features = inputs["input_features"].to(device=device, dtype=enc_dtype)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device=device)

        try:
            enc_out = model.get_audio_features(
                input_features=input_features,
                attention_mask=attention_mask,
                output_attention_mask=True,
            )
        except TypeError:
            enc_out = model.get_audio_features(
                input_features=input_features,
                attention_mask=attention_mask,
            )

        enc_proj = enc_out.pooler_output
        enc_mask = getattr(enc_out, "attention_mask", None)
        for idx in range(len(chunk)):
            if enc_proj.shape[1] <= 0:
                preds.append("")
                continue
            t_valid = int(enc_mask[idx].sum().item()) if enc_mask is not None else int(enc_proj.shape[1])
            t_valid = max(0, min(t_valid, int(enc_proj.shape[1])))
            if t_valid <= 0:
                preds.append("")
            elif decoder.beam_size == 1 and decoder.lm_scorer is None:
                preds.append(decoder._decode_greedy_fast(enc_proj[idx], t_valid))
            else:
                preds.append(decoder._decode_beam(enc_proj[idx], t_valid))
    return preds


def write_tsv_reports(
    report: EvaluationReport,
    layer_diagnostics: Sequence[LayerQuantDiagnostics],
    report_tsv: str | Path,
) -> tuple[Path, Path]:
    """Write model-level `.tsv` report and per-layer `.layers.tsv` diagnostic report."""
    report_path = Path(report_tsv)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    layers_path = report_path.with_suffix(".layers.tsv")

    row = report.to_dict()
    with report_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()), delimiter="\t")
        writer.writeheader()
        writer.writerow(row)

    layer_fields = ["layer_name", "weight_mse", "weight_sqnr_db", "max_abs_err"]
    with layers_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=layer_fields, delimiter="\t")
        writer.writeheader()
        for item in layer_diagnostics:
            writer.writerow(
                {
                    "layer_name": item.layer_name,
                    "weight_mse": f"{item.weight_mse:.8e}",
                    "weight_sqnr_db": f"{item.weight_sqnr_db:.3f}",
                    "max_abs_err": f"{item.max_abs_err:.6f}",
                }
            )

    return report_path, layers_path


def print_qat_decision_banner(
    report: EvaluationReport,
    report_path: Path,
    layers_path: Path,
) -> None:
    """Print a concise terminal summary and QAT recommendation banner."""
    if report.zindi_threshold is not None:
        gate_desc = f"zindi_score_delta={report.zindi_score_delta:+.4f}, threshold={report.zindi_threshold:.4f}"
    else:
        gate_desc = f"wer_delta={report.wer_delta:+.4f}, threshold={report.wer_threshold:.4f}"
    verdict = (
        f"QAT RECOMMENDED ({gate_desc})"
        if report.needs_qat
        else f"PTQ PASSED — QAT NOT NEEDED ({gate_desc})"
    )
    frugality_status = "PASS <= 1000.00 MB" if report.frugality_size_ok else "FAIL > 1000.00 MB"
    sep = "=" * 72
    print(f"\n{sep}")
    print(f"Fongbe Parakeet Quantization Summary ({report.algorithm.upper()}, {report.bits}-bit {report.scheme}, {report.granularity})")
    print(sep)
    print(f"Eval Samples      : {report.eval_samples}")
    print(f"WER (FP32 / Quant): {report.wer_fp32:.4f} / {report.wer_quant:.4f} (delta {report.wer_delta:+.4f})")
    print(f"CER (FP32 / Quant): {report.cer_fp32:.4f} / {report.cer_quant:.4f} (delta {report.cer_delta:+.4f})")
    print(
        f"Zindi W-WER       : {report.zindi_score_fp32:.4f} / {report.zindi_score_quant:.4f} "
        f"(delta {report.zindi_score_delta:+.4f}, TSER_Q={report.tser_quant:.4f})"
    )
    print(
        f"Size (FP32 / Dec) : {report.size_mb_fp32:.2f} MB / {report.size_mb_decimal:.2f} MB "
        f"({report.compression_ratio:.2f}x, {frugality_status})"
    )
    print(f"Decision          : {verdict}")
    print(f"Report TSV        : {report_path}")
    print(f"Layer Diag TSV    : {layers_path}")
    print(f"{sep}\n")
