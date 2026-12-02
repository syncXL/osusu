from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Sequence

from huggingface_hub import HfApi
import torch
from torch import nn

from fongbe.evaluation.metrics import log_metrics_to_tensorboard, update_hf_metrics_json
from fongbe.quantization.algorithms import LayerQuantDiagnostics, apply_quantization_algorithm
from fongbe.quantization.calibrator import iter_hf_audio_samples, recalibrate_batch_norm
from fongbe.quantization.converter import load_parakeet_model_and_processor
from fongbe.quantization.evaluate import (
    build_evaluation_report,
    compute_zindi_eval_metrics,
    print_qat_decision_banner,
    transcribe_samples,
    write_tsv_reports,
)
from fongbe.quantization.exporter import save_quantized_hf_model, state_dict_size_mb
from fongbe.quantization.onnx_export import export_and_quantize_onnx
from fongbe.quantization.schemes import DEFAULT_IGNORE_MODULES, QuantizationSpec, validate_quant_args
from fongbe.quantization.torchao_int8 import (
    DEFAULT_TORCHAO_MODULES_TO_NOT_CONVERT,
    quantize_parakeet_torchao,
)

logger = logging.getLogger(__name__)


def _prepare_batches(processor: Any, samples: list[dict[str, Any]], batch_size: int = 4) -> list[dict[str, torch.Tensor]]:
    batches: list[dict[str, torch.Tensor]] = []
    for i in range(0, len(samples), batch_size):
        chunk = samples[i : i + batch_size]
        arrays = [s["array"] for s in chunk]
        sr = int(chunk[0].get("sampling_rate", 16000))
        feat = processor(arrays, sampling_rate=sr, return_tensors="pt", padding=True)
        batches.append(dict(feat))
    return batches


def quantize_fongbe(
    model_path: str | Path,
    output_dir: str | Path = "/tmp/quantized_parakeet",
    backend: str = "torchao_int8",
    mode: str = "int8_dynamic",
    model_name: str | None = None,
    eval_samples: int = 200,
    zindi_threshold: float = 0.008,
    tb_log_dir: str | Path | None = None,
    repo_id: str | None = "nolimitsxl/osusu-asr",
    push_metrics_json: bool = True,
    push_model_to_hub: bool = False,
    path_in_repo: str | None = None,
    *,
    dataset_id: str = "nolimitsxl/osusu",
    dataset_config: str = "zindi_fon",
    eval_target_key: str = "syllables",
    base_nemo_model: str = "nvidia/parakeet-tdt-0.6b-v3",
    tokenizer_dir: str | Path | None = None,
    local_files_only: bool = False,
    batch_size: int = 4,
    device: str | None = None,
    modules_to_not_convert: Sequence[str] = DEFAULT_TORCHAO_MODULES_TO_NOT_CONVERT,
    wer_threshold: float = 0.01,
    scheme: str = "symmetric",
    bits: int = 8,
    granularity: str = "per_channel",
    block_size: int = 128,
    algorithm: str = "absmax",
    smooth_alpha: float = 0.5,
    static_ptq: bool = False,
    calib_samples: int = 64,
    calib_method: str = "percentile",
    calib_percentile: float = 99.9,
    calib_split: str = "validation",
    ignore_modules: str | Iterable[str] | None = DEFAULT_IGNORE_MODULES,
    report_tsv: str | Path | None = None,
    recalibrate_bn: bool | None = None,
    bn_calib_samples: int | None = None,
    bn_split: str = "train",
    **kwargs: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    """Quantize a Fongbe Parakeet model (`.nemo`, `.ckpt`, or HF) and log Zindi/frugality metrics.

    Supports `backend="torchao_int8"`, `backend="onnx_int8"`, and `backend="compressed_tensors"`.
    Returns `(quantized_model, processor, report_dict)`.
    """
    if kwargs:
        logger.debug("Ignoring extra quantize_fongbe kwargs: %s", sorted(kwargs))

    resolved_backend = backend.strip().lower()
    if resolved_backend not in ("torchao_int8", "onnx_int8", "compressed_tensors"):
        raise ValueError(
            f"Unsupported quantization backend {backend!r}; expected 'torchao_int8', 'onnx_int8', or 'compressed_tensors'."
        )

    use_bn_recalib = (resolved_backend == "onnx_int8") if recalibrate_bn is None else bool(recalibrate_bn)
    resolved_bn_samples = (
        (512 if resolved_backend == "onnx_int8" else 256)
        if bn_calib_samples is None
        else int(bn_calib_samples)
    )

    out_path = Path(output_dir)
    resolved_name = model_name or f"{out_path.name}_{resolved_backend}"

    if resolved_backend == "onnx_int8":
        out_path, export_info = export_and_quantize_onnx(
            model_path=model_path,
            output_dir=out_path,
            base_nemo_model=base_nemo_model,
            tokenizer_dir=tokenizer_dir or "tokenizers/tokenizer_spe_unigram_v512",
            recalibrate_bn=use_bn_recalib,
            bn_calib_samples=resolved_bn_samples,
            bn_split=bn_split,
            dataset_id=dataset_id,
            dataset_config=dataset_config,
            eval_target_key=eval_target_key,
            batch_size=max(batch_size, 8),
            push_model_to_hub=push_model_to_hub,
            repo_id=repo_id,
            path_in_repo=path_in_repo,
            model_name=resolved_name,
        )
        size_mb_decimal = float(export_info["size_mb_decimal"])
        spec = QuantizationSpec(
            scheme="asymmetric",
            bits=8,
            granularity="per_channel",
            block_size=128,
            algorithm="onnx_int8",
            static_ptq=False,
            calib_samples=resolved_bn_samples if use_bn_recalib else 0,
        )
        eval_data: list[dict[str, Any]] = []
        quant_metrics = {
            "wer": 0.0,
            "cer": 0.0,
            "zindi_w_wer": 0.0,
            "TSER": 0.0,
            "TER_conditional": 0.0,
        }
        onnx_backend_obj = None
        if eval_samples > 0:
            from fongbe.inference.onnx_backend import OnnxTDTBackend

            onnx_backend_obj = OnnxTDTBackend(out_path, single_thread=False, local_files_only=True)
            eval_data = iter_hf_audio_samples(
                dataset_id=dataset_id,
                dataset_config=dataset_config,
                split="validation",
                max_samples=eval_samples,
                target_sr=onnx_backend_obj.target_sr,
                target_key=eval_target_key,
            )
            quant_preds = [
                onnx_backend_obj.transcribe_waveform(s["array"], sr=int(s.get("sampling_rate", onnx_backend_obj.target_sr)))
                for s in eval_data
            ]
            quant_metrics = compute_zindi_eval_metrics([(s["text"], p) for s, p in zip(eval_data, quant_preds)])

        report = build_evaluation_report(
            spec=spec,
            eval_samples=len(eval_data),
            wer_fp32=0.0,
            wer_quant=quant_metrics["wer"],
            cer_fp32=0.0,
            cer_quant=quant_metrics["cer"],
            size_mb_fp32=size_mb_decimal,
            size_mb_quant=size_mb_decimal,
            wer_threshold=wer_threshold,
            zindi_score_fp32=0.0 if eval_samples > 0 else None,
            zindi_score_quant=quant_metrics["zindi_w_wer"] if eval_samples > 0 else None,
            tser_fp32=0.0,
            tser_quant=quant_metrics["TSER"],
            ter_conditional_fp32=0.0,
            ter_conditional_quant=quant_metrics["TER_conditional"],
            zindi_threshold=None,
            size_mb_decimal=size_mb_decimal,
        )
        tsv_target = Path(report_tsv) if report_tsv else (out_path / "quantization_report.tsv")
        report_path, layers_path = write_tsv_reports(report, [], tsv_target)
        print_qat_decision_banner(report, report_path, layers_path)

        report_dict = report.to_numeric_dict()
        report_dict["backend"] = resolved_backend
        report_dict["mode"] = "onnx_dynamic_uint8"
        report_dict["model_name"] = resolved_name
        report_dict["output_dir"] = str(out_path)
        report_dict["report_tsv"] = str(report_path)
        report_dict["layers_tsv"] = str(layers_path)
        report_dict["recalibrate_bn"] = bool(use_bn_recalib)
        report_dict["bn_calib_samples"] = int(resolved_bn_samples) if use_bn_recalib else 0
        report_dict["encoder_onnx"] = export_info["encoder_onnx"]
        report_dict["decoder_joint_onnx"] = export_info["decoder_joint_onnx"]

        tb_dir = Path(tb_log_dir) if tb_log_dir else (out_path / "tb_logs")
        logged_tb_dir = log_metrics_to_tensorboard(
            log_dir=tb_dir,
            metrics=report_dict,
            step=0,
            prefix=f"quantization/{resolved_name}",
        )
        report_dict["tb_log_dir"] = logged_tb_dir
        update_hf_metrics_json(
            model_name=resolved_name,
            metrics=report_dict,
            local_path=out_path / "metrics.json",
            repo_id=repo_id if (push_metrics_json and not local_files_only) else None,
            push_to_hub=bool(push_metrics_json and repo_id),
        )
        return onnx_backend_obj, None, report_dict

    if device is not None:
        resolved_device = torch.device(device)
    elif resolved_backend == "torchao_int8":
        resolved_device = torch.device("cpu")
    else:
        resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    target_dtype = torch.float32

    model, processor = load_parakeet_model_and_processor(
        model_path,
        dtype=target_dtype,
        base_nemo_model=base_nemo_model,
        tokenizer_dir=tokenizer_dir,
        local_files_only=local_files_only,
    )
    if not getattr(model.config, "quantization_config", None):
        model = model.to(device=resolved_device, dtype=torch.float32)
    else:
        model = model.to(device=resolved_device)
    sr = int(getattr(processor.feature_extractor, "sampling_rate", 16000))

    if use_bn_recalib and resolved_bn_samples > 0:
        bn_samples = iter_hf_audio_samples(
            dataset_id=dataset_id,
            dataset_config=dataset_config,
            split=bn_split,
            max_samples=int(resolved_bn_samples),
            target_sr=sr,
            target_key=eval_target_key,
        )
        recalibrate_batch_norm(
            model,
            processor,
            bn_samples,
            device=resolved_device,
            batch_size=max(batch_size, 8),
        )

    size_mb_fp32 = state_dict_size_mb(model)

    eval_data: list[dict[str, Any]] = []
    fp32_metrics = {
        "wer": 0.0,
        "cer": 0.0,
        "zindi_w_wer": 0.0,
        "TSER": 0.0,
        "TER_conditional": 0.0,
    }
    if eval_samples > 0:
        eval_data = iter_hf_audio_samples(
            dataset_id=dataset_id,
            dataset_config=dataset_config,
            split="validation",
            max_samples=eval_samples,
            target_sr=sr,
            target_key=eval_target_key,
        )
        fp32_preds = transcribe_samples(
            model, processor, eval_data, device=resolved_device, batch_size=batch_size
        )
        fp32_pairs = [(s["text"], p) for s, p in zip(eval_data, fp32_preds)]
        fp32_metrics = compute_zindi_eval_metrics(fp32_pairs)

    layer_diagnostics: list[LayerQuantDiagnostics] = []
    post_quant_device = resolved_device
    if resolved_backend == "torchao_int8":
        if resolved_device.type != "cpu":
            model = model.to(device="cpu", dtype=torch.float32)
        post_quant_device = torch.device("cpu")
        spec = QuantizationSpec(
            scheme="symmetric",
            bits=8,
            granularity="per_channel",
            block_size=128,
            algorithm=f"torchao_{mode}",
            static_ptq=(mode.strip().lower() == "int8_dynamic"),
            calib_samples=0,
        )
        model, out_path, size_mb_decimal = quantize_parakeet_torchao(
            model=model,
            processor=processor,
            output_dir=out_path,
            mode=mode,
            modules_to_not_convert=modules_to_not_convert,
            push_to_hub=push_model_to_hub,
            hub_repo_id=repo_id,
            path_in_repo=path_in_repo,
        )
        size_mb_quant = size_mb_decimal
    else:
        spec = validate_quant_args(
            scheme=scheme,
            bits=bits,
            granularity=granularity,
            block_size=block_size,
            algorithm=algorithm,
            smooth_alpha=smooth_alpha,
            static_ptq=static_ptq,
            calib_samples=calib_samples,
            calib_method=calib_method,
            calib_percentile=calib_percentile,
            ignore_modules=ignore_modules,
        )
        calib_batches = None
        if spec.requires_calibration:
            if eval_data and calib_split == "validation" and len(eval_data) >= spec.calib_samples:
                calib_data = eval_data[: spec.calib_samples]
            else:
                calib_data = iter_hf_audio_samples(
                    dataset_id=dataset_id,
                    dataset_config=dataset_config,
                    split=calib_split,
                    max_samples=spec.calib_samples,
                    target_sr=sr,
                    target_key=eval_target_key,
                )
            calib_batches = _prepare_batches(processor, calib_data, batch_size=batch_size)

        _, layer_diagnostics = apply_quantization_algorithm(
            model=model,
            spec=spec,
            calib_batches=calib_batches,
            device=resolved_device,
        )
        out_path, size_mb_quant = save_quantized_hf_model(
            model=model,
            processor=processor,
            output_dir=out_path,
            push_to_hub=push_model_to_hub,
            hub_repo_id=repo_id,
        )
        total_bytes = sum(f.stat().st_size for f in out_path.rglob("*") if f.is_file())
        size_mb_decimal = float(total_bytes / 1e6)

    quant_metrics = {
        "wer": 0.0,
        "cer": 0.0,
        "zindi_w_wer": 0.0,
        "TSER": 0.0,
        "TER_conditional": 0.0,
    }
    if eval_samples > 0 and eval_data:
        quant_preds = transcribe_samples(
            model, processor, eval_data, device=post_quant_device, batch_size=batch_size
        )
        quant_pairs = [(s["text"], p) for s, p in zip(eval_data, quant_preds)]
        quant_metrics = compute_zindi_eval_metrics(quant_pairs)

    report = build_evaluation_report(
        spec=spec,
        eval_samples=len(eval_data),
        wer_fp32=fp32_metrics["wer"],
        wer_quant=quant_metrics["wer"],
        cer_fp32=fp32_metrics["cer"],
        cer_quant=quant_metrics["cer"],
        size_mb_fp32=size_mb_fp32,
        size_mb_quant=size_mb_quant,
        wer_threshold=wer_threshold,
        zindi_score_fp32=fp32_metrics["zindi_w_wer"],
        zindi_score_quant=quant_metrics["zindi_w_wer"],
        tser_fp32=fp32_metrics["TSER"],
        tser_quant=quant_metrics["TSER"],
        ter_conditional_fp32=fp32_metrics["TER_conditional"],
        ter_conditional_quant=quant_metrics["TER_conditional"],
        zindi_threshold=zindi_threshold if eval_samples > 0 else None,
        size_mb_decimal=size_mb_decimal,
    )

    tsv_target = Path(report_tsv) if report_tsv else (out_path / "quantization_report.tsv")
    report_path, layers_path = write_tsv_reports(report, layer_diagnostics, tsv_target)
    print_qat_decision_banner(report, report_path, layers_path)

    report_dict = report.to_numeric_dict()
    report_dict["backend"] = resolved_backend
    report_dict["mode"] = mode if resolved_backend == "torchao_int8" else spec.algorithm
    report_dict["model_name"] = resolved_name
    report_dict["output_dir"] = str(out_path)
    report_dict["report_tsv"] = str(report_path)
    report_dict["layers_tsv"] = str(layers_path)
    report_dict["recalibrate_bn"] = bool(use_bn_recalib)
    report_dict["bn_calib_samples"] = int(resolved_bn_samples) if use_bn_recalib else 0

    tb_dir = Path(tb_log_dir) if tb_log_dir else (out_path / "tb_logs")
    logged_tb_dir = log_metrics_to_tensorboard(
        log_dir=tb_dir,
        metrics=report_dict,
        step=0,
        prefix=f"quantization/{resolved_name}",
    )
    report_dict["tb_log_dir"] = logged_tb_dir

    if (push_metrics_json or push_model_to_hub) and repo_id:
        try:
            HfApi().upload_folder(
                folder_path=logged_tb_dir,
                path_in_repo=f"quantization/{resolved_name}",
                repo_id=repo_id,
                repo_type="model",
            )
        except Exception as exc:
            logger.warning("Failed to upload quantization TensorBoard logs to '%s': %s", repo_id, exc)

    update_hf_metrics_json(
        model_name=resolved_name,
        metrics=report_dict,
        local_path=out_path / "metrics.json",
        repo_id=repo_id if (push_metrics_json and not local_files_only) else None,
        push_to_hub=bool(push_metrics_json and repo_id),
    )

    return model, processor, report_dict
