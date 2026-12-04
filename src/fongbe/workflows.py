from __future__ import annotations

import inspect
import os
from pathlib import Path
import shlex
import sys
import tempfile
import time
from typing import Any, Iterable, Sequence


def pretrain_fongbe(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
    """Run NEST SSL pretraining and return ``(trainer, ssl_model)``."""
    from fongbe.pretrain.pretrain_fongbe import pretrain_fongbe as _impl

    return _impl(*args, **kwargs)


def train_fongbe(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
    """Build Stage 1/2/3 fine-tuning Trainer + ASRModel and return ``(trainer, asr_model)``."""
    from fongbe.finetune.train_fongbe import train_fongbe as _impl

    return _impl(*args, **kwargs)


def filter_uncertain_split(*args: Any, **kwargs: Any) -> tuple[set[str], dict[str, Any]]:
    """Filter uncertain training utterances and return ``(kept_ids, summary_stats)``."""
    from fongbe.dataprep.filter_uncertain import (
        filter_uncertain_split as _impl,
        load_filtered_ids,
    )

    stats = _impl(*args, **kwargs)
    kept_ids = load_filtered_ids(stats["output_jsonl"])
    return kept_ids, stats


def average_checkpoints(*args: Any, **kwargs: Any):
    """Interpolate two checkpoints with BatchNorm recalibration."""
    from fongbe.finetune.weight_avg import average_checkpoints as _impl

    return _impl(*args, **kwargs)


def sweep_weight_average(*args: Any, **kwargs: Any):
    """Sweep checkpoint interpolation alphas on validation metrics."""
    from fongbe.finetune.weight_avg import sweep_weight_average as _impl

    return _impl(*args, **kwargs)


def quantize_fongbe(*args: Any, **kwargs: Any):
    """Quantize a Parakeet checkpoint (`torchao_int8`, `onnx_int8`, or `compressed_tensors`)."""
    from fongbe.quantization.quantize_fongbe import quantize_fongbe as _impl

    return _impl(*args, **kwargs)


def export_and_quantize_onnx(*args: Any, **kwargs: Any):
    """Export a NeMo checkpoint on CPU FP32 with BN recalibration and quantize encoder to INT8 ONNX."""
    from fongbe.quantization.onnx_export import export_and_quantize_onnx as _impl

    return _impl(*args, **kwargs)


def recalibrate_batch_norm(*args: Any, **kwargs: Any):
    """Recalibrate Conformer BatchNorm running statistics with dropout/layerdrop in eval mode."""
    from fongbe.quantization.calibrator import recalibrate_batch_norm as _impl

    return _impl(*args, **kwargs)


def run_qat_fongbe(*args: Any, **kwargs: Any):
    """Build a Stage-3 clean TorchAO QAT Trainer + ASRModel."""
    from fongbe.quantization.qat import run_qat_fongbe as _impl

    return _impl(*args, **kwargs)


def build_clean_kenlm(
    output_binary: str | Path,
    *,
    manifest_txt: str | Path | None = None,
    output_arpa: str | Path | None = None,
    tokenizer_model: str | Path = "tokenizers/tokenizer_spe_unigram_v512/tokenizer.model",
    dataset_id: str | None = "nolimitsxl/fongbe-zindi",
    filtered_ids_jsonl: str | Path | None = None,
    extra_clean_texts: Iterable[str] | None = None,
    train_splits: Sequence[str] = ("train",),
    order: int = 5,
    prune: str | Sequence[int | str] | None = None,
    memory: str = "50%",
    quant_bits: int = 8,
    bhiksha_bits: int = 7,
    trie_a_bits: int = 256,
    lmplz_bin: str = "lmplz",
    build_binary_bin: str = "build_binary",
    max_samples_per_split: int | None = None,
    load_dataset_fn: Any = None,
) -> tuple[Path, dict[str, Any]]:
    """Build a clean-only tone-encoded SentencePiece manifest and compile a binary KenLM trie."""
    from fongbe.boosting.kenlm_builder import build_clean_kenlm_manifest, train_kenlm

    bin_path = Path(output_binary)
    resolved_manifest = Path(manifest_txt) if manifest_txt else bin_path.with_suffix(".manifest.txt")
    resolved_arpa = Path(output_arpa) if output_arpa else bin_path.with_suffix(".arpa")

    _, stats = build_clean_kenlm_manifest(
        output_txt=resolved_manifest,
        tokenizer_model=tokenizer_model,
        dataset_id=dataset_id,
        filtered_ids_jsonl=filtered_ids_jsonl,
        extra_clean_texts=extra_clean_texts,
        train_splits=train_splits,
        max_samples_per_split=max_samples_per_split,
        load_dataset_fn=load_dataset_fn,
    )
    compiled_path = train_kenlm(
        manifest_txt=resolved_manifest,
        output_arpa=resolved_arpa,
        output_binary=bin_path,
        order=order,
        lmplz_bin=lmplz_bin,
        build_binary_bin=build_binary_bin,
        prune=prune,
        memory=memory,
        quant_bits=quant_bits,
        bhiksha_bits=bhiksha_bits,
        trie_a_bits=trie_a_bits,
    )
    size_bytes = compiled_path.stat().st_size
    stats["output_arpa"] = str(resolved_arpa)
    stats["output_binary"] = str(compiled_path)
    stats["binary_size_bytes"] = int(size_bytes)
    stats["binary_size_mb_decimal"] = float(size_bytes / 1e6)
    return compiled_path, stats


def evaluate_and_log_metrics(
    model_name: str,
    model_source: str | Path,
    *,
    subfolder: str | None = None,
    dataset_id: str = "nolimitsxl/osusu",
    dataset_config: str | None = "zindi_fon",
    split: str = "validation",
    target_key: str = "syllables",
    use_vad: bool = False,
    vad_onnx_path: str | Path | None = None,
    lm_path: str | Path | None = None,
    beam_size: int = 1,
    lm_alpha: float = 0.3,
    lm_beta: float = 0.0,
    tb_log_dir: str | Path | None = None,
    repo_id: str | None = "nolimitsxl/osusu-asr",
    push_metrics_json: bool = True,
    max_samples: int | None = None,
    device: str | None = None,
    local_files_only: bool = True,
    load_dataset_fn: Any = None,
    log_every: int = 100,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Evaluate any model configuration (HF, TorchAO, or ONNX) on HF splits and log Zindi/RTF + TB + metrics.json."""
    import datasets
    from tqdm.auto import tqdm

    from fongbe.dataprep.audio import decode_audio_sample
    from fongbe.dataprep.filter_uncertain import extract_transcript
    from fongbe.dataprep.text import score_zindi
    from fongbe.evaluation.metrics import (
        compute_all_metrics,
        log_metrics_to_tensorboard,
        update_hf_metrics_json,
    )
    from fongbe.inference.runner import FongbeInferenceEngine

    ds_loader = load_dataset_fn or datasets.load_dataset
    ds_kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if dataset_config is not None:
        ds_kwargs["name"] = dataset_config
    stream = ds_loader(dataset_id, **ds_kwargs)
    if hasattr(stream, "cast_column"):
        stream = stream.cast_column("audio", datasets.Audio(decode=False))

    engine = FongbeInferenceEngine(
        model_dir=model_source,
        subfolder=subfolder,
        lm_path=lm_path,
        beam_size=beam_size,
        lm_alpha=lm_alpha,
        lm_beta=lm_beta,
        use_vad=use_vad,
        vad_onnx_path=vad_onnx_path,
        device=device,
        local_files_only=local_files_only,
    )

    refs: list[str] = []
    preds: list[str] = []
    audio_samples_count = 0

    total = engine._infer_stream_total(stream, split=split, limit=max_samples)
    total_lbl = str(total) if total is not None else "?"
    t0 = time.perf_counter()
    pbar = tqdm(total=total, desc=f"Evaluating {model_name}", unit="clip", disable=not show_progress)
    try:
        for idx, sample in enumerate(stream):
            if max_samples is not None and idx >= int(max_samples):
                break
            ref = str(sample.get(target_key) if target_key in sample and sample[target_key] is not None else extract_transcript(sample))
            wav, sr = decode_audio_sample(sample, target_sample_rate=engine.target_sr)
            audio_samples_count += int(wav.shape[0])
            pred = engine.transcribe_waveform(wav, sr=sr)
            refs.append(ref)
            preds.append(pred)

            count = idx + 1
            elapsed = time.perf_counter() - t0
            rate = count / max(elapsed, 1e-9)
            cur_audio_sec = audio_samples_count / max(1.0, float(engine.target_sr))
            avg_rtf = elapsed / max(cur_audio_sec, 1e-9)
            pbar.update(1)
            pbar.set_postfix(clips_s=f"{rate:.2f}", avg_rtf=f"{avg_rtf:.3f}", refresh=False)

            if log_every > 0 and count % int(log_every) == 0:
                print(
                    f"[{count}/{total_lbl}] elapsed={elapsed:.1f}s | avg_rtf={avg_rtf:.3f} | rate={rate:.2f} clips/s",
                    flush=True,
                )
    finally:
        pbar.close()
    elapsed_sec = time.perf_counter() - t0

    audio_sec = audio_samples_count / max(1.0, float(engine.target_sr))
    metrics = compute_all_metrics(refs, preds)
    zindi_detail = score_zindi(list(zip(refs, preds)))
    metrics.update(
        {
            "TSER": float(zindi_detail["TSER"]),
            "TER_conditional": float(zindi_detail["TER_conditional"]),
            "audio_sec": float(audio_sec),
            "elapsed_sec": float(elapsed_sec),
            "rtf": float(elapsed_sec / max(audio_sec, 1e-9)),
            "use_vad": bool(use_vad),
            "beam_size": int(beam_size),
            "lm_alpha": float(lm_alpha) if lm_path else 0.0,
            "lm_beta": float(lm_beta) if lm_path else 0.0,
        }
    )

    tb_target = Path(tb_log_dir) if tb_log_dir else Path("/tmp") / "eval_tb_logs" / model_name
    log_metrics_to_tensorboard(tb_target, metrics, step=0, prefix=f"eval/{model_name}")
    metrics["tb_log_dir"] = str(tb_target)

    update_hf_metrics_json(
        model_name=model_name,
        metrics=metrics,
        local_path=tb_target.parent / "metrics.json",
        repo_id=repo_id if push_metrics_json else None,
        push_to_hub=bool(push_metrics_json and repo_id),
    )
    return metrics


def inference_test_with_boosting(
    model_dir: str | Path,
    csv_path: str | Path | None = None,
    root_dir: str | Path | None = None,
    *,
    subfolder: str | None = None,
    dataset_id: str | None = "nolimitsxl/fongbe-zindi",
    dataset_config: str | None = None,
    split: str = "test",
    streaming: bool = True,
    output_csv: str | Path | None = None,
    use_vad: bool = False,
    vad_onnx_path: str | Path | None = None,
    lm_path: str | Path | None = None,
    beam_size: int = 1,
    lm_alpha: float = 0.3,
    lm_beta: float = 0.0,
    target_format: str = "diacritics",
    syllabify_output: bool = True,
    device: str | None = None,
    limit: int | None = None,
    run_frugality_check: bool = False,
    weights_paths: Sequence[str | Path] | None = None,
    frugality_report_json: str | Path | None = None,
    allow_network: bool = False,
    local_files_only: bool = True,
    load_dataset_fn: Any = None,
    log_every: int = 100,
    flush_every: int = 50,
    show_progress: bool = True,
) -> tuple[list[dict[str, str]], dict[str, Any] | None]:
    """Run offline boosted inference on a local CSV or HF dataset split and optionally check frugality."""
    from fongbe.inference.runner import FongbeInferenceEngine
    from fongbe.inference.submission import _sanitize_cell, write_zindi_submission
    from fongbe.utils.normalize import syllabify

    resolved_output = Path(output_csv) if output_csv is not None else Path("submission.csv")
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    engine = FongbeInferenceEngine(
        model_dir=model_dir,
        subfolder=subfolder,
        lm_path=lm_path,
        beam_size=beam_size,
        lm_alpha=lm_alpha,
        lm_beta=lm_beta,
        use_vad=use_vad,
        vad_onnx_path=vad_onnx_path,
        device=device,
        local_files_only=local_files_only,
    )

    runner_target_format = "diacritics" if (syllabify_output and target_format == "syllables") else target_format
    postprocess_invoked = False

    def _postprocess_target(value: Any) -> str:
        nonlocal postprocess_invoked
        postprocess_invoked = True
        cleaned = _sanitize_cell(value)
        return _sanitize_cell(syllabify(cleaned)) if syllabify_output else cleaned

    def _supports_postprocess_fn(fn: Any) -> bool:
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return "postprocess_fn" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

    temp_stage: tempfile.TemporaryDirectory | None = None
    frugality_csv = csv_path
    frugality_root = root_dir
    try:
        if csv_path is not None:
            csv_kwargs: dict[str, Any] = {
                "csv_path": csv_path,
                "root_dir": root_dir,
                "output_csv": resolved_output,
                "target_format": runner_target_format,
                "limit": limit,
                "log_every": log_every,
                "flush_every": flush_every,
                "show_progress": show_progress,
            }
            if _supports_postprocess_fn(engine.transcribe_csv):
                csv_kwargs["postprocess_fn"] = _postprocess_target
            rows, _ = engine.transcribe_csv(**csv_kwargs)
        else:
            staging_dir: str | None = None
            if run_frugality_check:
                temp_stage = tempfile.TemporaryDirectory(prefix="fongbe-hf-frugality-")
                staging_dir = temp_stage.name
                frugality_root = staging_dir
                frugality_csv = str(Path(staging_dir) / "hf_frugality.csv")

            hf_kwargs: dict[str, Any] = {
                "dataset_id": dataset_id,
                "dataset_config": dataset_config,
                "split": split,
                "output_csv": resolved_output,
                "streaming": streaming,
                "target_format": runner_target_format,
                "limit": limit,
                "load_dataset_fn": load_dataset_fn,
                "staging_dir": staging_dir,
                "log_every": log_every,
                "flush_every": flush_every,
                "show_progress": show_progress,
            }
            if _supports_postprocess_fn(engine.transcribe_hf_dataset):
                hf_kwargs["postprocess_fn"] = _postprocess_target
            rows, _ = engine.transcribe_hf_dataset(**hf_kwargs)

        if not postprocess_invoked or not resolved_output.is_file():
            cleaned_rows: list[dict[str, str]] = []
            changed = False
            for row in rows:
                row_id = _sanitize_cell(row.get("ID"))
                raw_target = row.get("Target")
                clean_target = _sanitize_cell(raw_target)
                if syllabify_output:
                    clean_target = _sanitize_cell(syllabify(clean_target))
                if raw_target != clean_target or row.get("ID") != row_id:
                    changed = True
                cleaned_rows.append({"ID": row_id, "Target": clean_target})
            rows = cleaned_rows
            if changed or not resolved_output.is_file():
                write_zindi_submission(
                    [(r["ID"], r["Target"]) for r in rows],
                    resolved_output,
                )

        if not run_frugality_check:
            return rows, None

        assert frugality_csv is not None
        if weights_paths is not None:
            resolved_weights = [str(w) for w in weights_paths]
        else:
            resolved_weights = [str(model_dir)]
            if lm_path is not None:
                resolved_weights.append(str(lm_path))
            if vad_onnx_path is not None:
                resolved_weights.append(str(vad_onnx_path))

        cmd_parts = [
            shlex.quote(sys.executable),
            "-m",
            "fongbe.inference.cli",
            "--model-dir",
            shlex.quote(str(model_dir)),
            "--csv",
            "{csv}",
            "--root",
            "{root}",
            "--output",
            "{output}",
            "--beam-size",
            str(int(beam_size)),
            "--lm-alpha",
            str(float(lm_alpha)),
            "--lm-beta",
            str(float(lm_beta)),
            "--target-format",
            shlex.quote(target_format),
            "--device",
            shlex.quote(device or "cpu"),
        ]
        if lm_path is not None:
            cmd_parts.extend(["--lm-path", shlex.quote(str(lm_path))])
        if subfolder is not None:
            cmd_parts.extend(["--subfolder", shlex.quote(str(subfolder))])
        if use_vad:
            cmd_parts.append("--use-vad")
        if vad_onnx_path is not None:
            cmd_parts.extend(["--vad-onnx-path", shlex.quote(str(vad_onnx_path))])

        from fongbe.evaluation.profiler import run_official_frugality_check

        report = run_official_frugality_check(
            weights_paths=resolved_weights,
            command_template=" ".join(cmd_parts),
            csv_path=frugality_csv,
            root_dir=frugality_root,
            limit=limit,
            report_json=frugality_report_json or "/tmp/frugality_report.json",
            allow_network=allow_network,
        )
        return rows, report
    finally:
        if temp_stage is not None:
            temp_stage.cleanup()
