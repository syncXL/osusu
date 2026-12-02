from __future__ import annotations

import os

os.environ.setdefault("NUMBA_CUDA_USE_NVIDIA_BINDING", "0")

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn
from transformers import AutoModelForTDT, AutoProcessor, ParakeetForTDT, ParakeetTDTConfig
import yaml

from fongbe.quantization import (
    build_evaluation_report,
    build_parakeet_processor_from_spm,
    convert_ckpt_to_hf,
    load_parakeet_model_and_processor,
    prepare_nemo_encoder_for_qat,
    quantize_fongbe,
    quantize_parakeet_torchao,
    run_qat_fongbe,
    unwrap_qat_encoder_weights,
    validate_quant_args,
    verify_nemo_hf_parity,
)
from fongbe.quantization.cli import quantize

SPM_V512 = Path(__file__).resolve().parents[1] / "tokenizers" / "tokenizer_spe_unigram_v512"
SPM_V512_MODEL = SPM_V512 / "tokenizer.model"


def _make_tiny_parakeet_v512():
    proc, base_vocab = build_parakeet_processor_from_spm(SPM_V512_MODEL)
    cfg = ParakeetTDTConfig(
        vocab_size=base_vocab + 1,
        blank_token_id=base_vocab,
        pad_token_id=base_vocab,
        decoder_start_token_id=base_vocab,
        decoder_hidden_size=16,
        num_decoder_layers=1,
        durations=[0, 1, 2, 3, 4],
        encoder_config={
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "intermediate_size": 64,
            "subsampling_conv_channels": 16,
            "num_mel_bins": 80,
            "conv_kernel_size": 3,
        },
    )
    model = ParakeetForTDT(cfg)
    model.eval()
    return model, proc, base_vocab


def _hf_state_dict_to_wrapped_lightning_ckpt(hf_ref: ParakeetForTDT) -> tuple[dict[str, torch.Tensor], dict]:
    nemo_sd: dict[str, torch.Tensor] = {}
    for k, v in hf_ref.state_dict().items():
        if k.startswith("encoder.subsampling.layers."):
            nemo_sd["model.encoder.pre_encode.conv." + k[len("encoder.subsampling.layers.") :]] = v
        elif k.startswith("encoder.subsampling.linear."):
            nemo_sd["model.encoder.pre_encode.out." + k[len("encoder.subsampling.linear.") :]] = v
        elif k.startswith("encoder.layers."):
            rest = k[len("encoder.layers.") :]
            layer_idx, sub = rest.split(".", 1)
            nk = (
                f"model.encoder.layers.{layer_idx}._checkpoint_wrapped_module.{sub}"
                .replace(".self_attn.q_proj.", ".self_attn.linear_q.")
                .replace(".self_attn.k_proj.", ".self_attn.linear_k.")
                .replace(".self_attn.v_proj.", ".self_attn.linear_v.")
                .replace(".self_attn.o_proj.", ".self_attn.linear_out.")
                .replace(".self_attn.relative_k_proj.", ".self_attn.linear_pos.")
                .replace(".self_attn.bias_u", ".self_attn.pos_bias_u")
                .replace(".self_attn.bias_v", ".self_attn.pos_bias_v")
                .replace(".conv.norm.", ".conv.batch_norm.")
            )
            nemo_sd[nk] = v
        elif k == "decoder.embedding.weight":
            nemo_sd["model.decoder.prediction.embed.weight"] = v
        elif k.startswith("decoder.lstm."):
            nemo_sd["model.decoder.prediction.dec_rnn.lstm." + k[len("decoder.lstm.") :]] = v
        elif k.startswith("encoder_projector."):
            nemo_sd["model.joint.enc." + k[len("encoder_projector.") :]] = v
        elif k.startswith("decoder.decoder_projector."):
            nemo_sd["model.joint.pred." + k[len("decoder.decoder_projector.") :]] = v
        elif k.startswith("joint.head."):
            nemo_sd["model.joint.joint_net.1." + k[len("joint.head.") :]] = v

    nemo_cfg = {
        "model_defaults": {"tdt_durations": [0, 1, 2, 3, 4]},
        "preprocessor": {
            "sample_rate": 16000,
            "features": 80,
            "window_stride": 0.01,
            "window_size": 0.025,
            "n_fft": 512,
            "preemph": 0.97,
        },
        "encoder": {
            "d_model": 32,
            "n_layers": 2,
            "n_heads": 2,
            "ff_expansion_factor": 2,
            "conv_kernel_size": 3,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 16,
            "pos_emb_max_len": 5000,
            "xscaling": True,
            "use_bias": True,
        },
        "decoder": {"prednet": {"pred_hidden": 16, "pred_rnn_layers": 1}},
        "joint": {"jointnet": {"activation": "relu"}},
        "tokenizer": {"model": "nemo:tokenizer.model"},
    }
    return nemo_sd, nemo_cfg


def test_convert_lightning_ckpt_to_hf_and_parity(tmp_path):
    assert SPM_V512_MODEL.is_file()
    hf_ref, proc_ref, base_vocab = _make_tiny_parakeet_v512()
    wrapped_sd, nemo_cfg = _hf_state_dict_to_wrapped_lightning_ckpt(hf_ref)

    ckpt_dir = tmp_path / "run" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir.parent / "hparams.yaml").write_text(yaml.safe_dump({"cfg": nemo_cfg}), encoding="utf-8")
    ckpt_path = ckpt_dir / "osusu_stage2--val_wer=0.1234-step=100.ckpt"
    torch.save({"state_dict": wrapped_sd, "global_step": 100}, ckpt_path)

    conv_model, conv_proc = convert_ckpt_to_hf(ckpt_path, tokenizer_dir=SPM_V512)
    assert conv_model.config.vocab_size == 513
    assert conv_proc.blank_token_id == base_vocab

    loaded_model, loaded_proc = load_parakeet_model_and_processor(ckpt_path, tokenizer_dir=SPM_V512)
    assert loaded_proc.blank_token_id == base_vocab

    x = torch.randn(1, 32, 80)
    mask = torch.ones(1, 32, dtype=torch.bool)
    dec_in = torch.tensor([[base_vocab]])
    with torch.no_grad():
        ref_logits = hf_ref(input_features=x, attention_mask=mask, decoder_input_ids=dec_in).logits
        conv_logits = conv_model(input_features=x, attention_mask=mask, decoder_input_ids=dec_in).logits
        loaded_logits = loaded_model(input_features=x, attention_mask=mask, decoder_input_ids=dec_in).logits
    assert torch.allclose(ref_logits, conv_logits, atol=1e-5)
    assert torch.allclose(ref_logits, loaded_logits, atol=1e-5)

    # Verify offline HF reload path + NeMo/HF parity helper
    hf_dir = tmp_path / "hf_local"
    conv_model.save_pretrained(hf_dir)
    conv_proc.save_pretrained(hf_dir)
    offline_model, offline_proc = load_parakeet_model_and_processor(hf_dir, local_files_only=True)
    assert offline_proc.blank_token_id == base_vocab

    inputs = conv_proc([np.zeros(3200, dtype=np.float32)], sampling_rate=16000, return_tensors="pt", padding=True)
    with torch.no_grad():
        gen_out = offline_model.generate(**inputs, decoder_start_token_id=base_vocab, pad_token_id=base_vocab)
    seq = gen_out.sequences if hasattr(gen_out, "sequences") else gen_out
    expected_text = offline_proc.batch_decode(seq, skip_special_tokens=True)[0]

    class _MockNeMoModel:
        def eval(self):
            return self

        def transcribe(self, waveforms, batch_size=1, verbose=False):
            return [SimpleNamespace(text=expected_text) for _ in waveforms]

    parity = verify_nemo_hf_parity(
        _MockNeMoModel(),
        offline_model,
        offline_proc,
        [np.zeros(3200, dtype=np.float32)],
    )
    assert parity["exact_match"] is True
    assert parity["cer_diff"] == 0.0


@pytest.mark.parametrize("mode", ["int8_dynamic", "int8_weight_only"])
def test_torchao_int8_quantization_exclusions_and_reload(tmp_path, mode):
    model, proc, base_vocab = _make_tiny_parakeet_v512()
    out_dir = tmp_path / f"quant_{mode}"

    quant_model, saved_path, size_mb_decimal = quantize_parakeet_torchao(
        model,
        proc,
        out_dir,
        mode=mode,
    )
    assert saved_path == out_dir
    assert (out_dir / "model.safetensors").is_file()
    expected_bytes = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
    assert size_mb_decimal == pytest.approx(expected_bytes / 1e6)

    # Encoder transformer linears should use TorchAO quantized tensor subclasses
    enc_w = quant_model.encoder.layers[0].feed_forward1.linear1.weight
    assert type(enc_w) not in (torch.Tensor, nn.Parameter)

    # Protected modules (subsampling, decoder, joint, encoder_projector) stay plain Parameters
    assert type(quant_model.encoder.subsampling.linear.weight) is nn.Parameter
    assert type(quant_model.encoder_projector.weight) is nn.Parameter
    assert type(quant_model.decoder.decoder_projector.weight) is nn.Parameter
    assert type(quant_model.joint.head.weight) is nn.Parameter

    # Reload via AutoModelForTDT and confirm quantized weights stay INT8 without FP32 decompression
    reloaded = AutoModelForTDT.from_pretrained(str(out_dir), local_files_only=True)
    reloaded_proc = AutoProcessor.from_pretrained(str(out_dir), local_files_only=True)
    assert reloaded_proc.blank_token_id == base_vocab
    reloaded_enc_w = reloaded.encoder.layers[0].feed_forward1.linear1.weight
    assert type(reloaded_enc_w) not in (torch.Tensor, nn.Parameter)

    inputs = reloaded_proc([np.zeros(3200, dtype=np.float32)], sampling_rate=16000, return_tensors="pt", padding=True)
    with torch.no_grad():
        gen_out = reloaded.generate(**inputs, decoder_start_token_id=base_vocab, pad_token_id=base_vocab)
    seq = gen_out.sequences if hasattr(gen_out, "sequences") else gen_out
    decoded = reloaded_proc.batch_decode(seq, skip_special_tokens=True)
    assert len(decoded) == 1


def test_zindi_report_and_quantize_fongbe_end_to_end(tmp_path):
    spec = validate_quant_args(algorithm="absmax", bits=8, granularity="per_channel")
    rep_qat = build_evaluation_report(
        spec=spec,
        eval_samples=20,
        wer_fp32=0.10,
        wer_quant=0.105,
        cer_fp32=0.04,
        cer_quant=0.045,
        size_mb_fp32=2400.0,
        size_mb_quant=650.0,
        zindi_score_fp32=0.12,
        zindi_score_quant=0.13,
        zindi_threshold=0.008,
        size_mb_decimal=650.0,
    )
    assert rep_qat.zindi_score_delta == pytest.approx(0.01)
    assert rep_qat.needs_qat is True
    assert rep_qat.frugality_size_ok is True

    rep_over_budget = build_evaluation_report(
        spec=spec,
        eval_samples=20,
        wer_fp32=0.10,
        wer_quant=0.101,
        cer_fp32=0.04,
        cer_quant=0.041,
        size_mb_fp32=2400.0,
        size_mb_quant=1001.0,
        zindi_score_fp32=0.12,
        zindi_score_quant=0.122,
        zindi_threshold=0.008,
        size_mb_decimal=1001.0,
    )
    assert rep_over_budget.needs_qat is False
    assert rep_over_budget.frugality_size_ok is False

    # Prepare wrapped Lightning .ckpt for end-to-end quantize_fongbe + CLI backend=torchao_int8
    hf_ref, _, _ = _make_tiny_parakeet_v512()
    wrapped_sd, nemo_cfg = _hf_state_dict_to_wrapped_lightning_ckpt(hf_ref)
    ckpt_dir = tmp_path / "exp" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir.parent / "hparams.yaml").write_text(yaml.safe_dump({"cfg": nemo_cfg}), encoding="utf-8")
    ckpt_path = ckpt_dir / "tiny.ckpt"
    torch.save({"state_dict": wrapped_sd}, ckpt_path)

    fake_eval_samples = [
        {"array": np.zeros(3200, dtype=np.float32), "sampling_rate": 16000, "text": "mǐ ná yi"},
        {"array": np.ones(3200, dtype=np.float32) * 0.01, "sampling_rate": 16000, "text": "un nɔ ɖo"},
    ]
    out_dir = tmp_path / "out_fongbe"
    with patch("fongbe.quantization.quantize_fongbe.iter_hf_audio_samples", return_value=fake_eval_samples):
        q_model, q_proc, report_dict = quantize_fongbe(
            model_path=ckpt_path,
            output_dir=out_dir,
            backend="torchao_int8",
            mode="int8_dynamic",
            model_name="tiny_test_int8",
            eval_samples=2,
            zindi_threshold=0.008,
            repo_id=None,
            push_metrics_json=False,
            tokenizer_dir=SPM_V512,
            local_files_only=True,
        )

    assert q_model is not None and q_proc is not None
    assert "zindi_score_fp32" in report_dict
    assert "zindi_score_quant" in report_dict
    assert "zindi_score_delta" in report_dict
    assert report_dict["frugality_size_ok"] is True
    assert Path(report_dict["report_tsv"]).is_file()
    tb_files = list(Path(report_dict["tb_log_dir"]).glob("events.out.tfevents.*"))
    assert len(tb_files) == 1

    metrics_file = out_dir / "metrics.json"
    assert metrics_file.is_file()
    saved_metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert "tiny_test_int8" in saved_metrics
    assert saved_metrics["tiny_test_int8"]["size_mb_decimal"] == pytest.approx(report_dict["size_mb_decimal"])

    cli_out = tmp_path / "cli_torchao"
    with patch("fongbe.quantization.quantize_fongbe.iter_hf_audio_samples", return_value=fake_eval_samples):
        cli_res = quantize(
            model_path=str(ckpt_path),
            output_dir=str(cli_out),
            backend="torchao_int8",
            mode="int8_weight_only",
            model_name="tiny_cli_int8",
            eval_samples=2,
            zindi_threshold=0.008,
            push_metrics_json=False,
            repo_id=None,
        )
    assert cli_res["report"]["backend"] == "torchao_int8"


def test_qat_fake_quant_gradient_flow_unwrap_and_runner(tmp_path):
    from torchao.quantization.qat.linear import FakeQuantizedLinear

    class _DummyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = nn.Linear(16, 16)
            self.linear2 = nn.Linear(16, 16)

        def forward(self, x):
            return self.linear2(torch.relu(self.linear1(x)))

    class _DummyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.pre_encode = nn.Linear(16, 16)
            self.layers = nn.ModuleList([_DummyBlock()])

        def forward(self, x):
            x = self.pre_encode(x)
            for layer in self.layers:
                x = layer(x)
            return x

    class _DummyASRModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = _DummyEncoder()
            self.decoder = nn.Linear(16, 16)
            self.joint = nn.Linear(16, 8)

        def forward(self, x):
            return self.joint(self.decoder(self.encoder(x)))

    asr_model = _DummyASRModel()
    prepare_nemo_encoder_for_qat(asr_model, mode="int8_dynamic")

    assert isinstance(asr_model.encoder.layers[0].linear1, FakeQuantizedLinear)
    assert isinstance(asr_model.encoder.layers[0].linear2, FakeQuantizedLinear)
    assert type(asr_model.encoder.pre_encode) is nn.Linear
    assert type(asr_model.decoder) is nn.Linear
    assert type(asr_model.joint) is nn.Linear

    x = torch.randn(3, 16)
    out = asr_model(x)
    out.sum().backward()
    assert asr_model.encoder.layers[0].linear1.weight.grad is not None
    assert asr_model.encoder.layers[0].linear1.weight.grad.abs().sum().item() > 0.0

    with torch.no_grad():
        asr_model.encoder.layers[0].linear1.weight.add_(0.25)
    expected_w = asr_model.encoder.layers[0].linear1.weight.detach().clone()
    expected_b = asr_model.encoder.layers[0].linear1.bias.detach().clone()

    unwrap_qat_encoder_weights(asr_model)
    assert type(asr_model.encoder.layers[0].linear1) is nn.Linear
    assert type(asr_model.encoder.layers[0].linear2) is nn.Linear
    assert torch.allclose(asr_model.encoder.layers[0].linear1.weight, expected_w)
    assert torch.allclose(asr_model.encoder.layers[0].linear1.bias, expected_b)

    # Verify run_qat_fongbe wires Stage 3 clean args, prepares encoder QAT, and logs TB metrics
    dummy_model = _DummyASRModel()
    dummy_trainer = SimpleNamespace(fit=lambda m: None)
    with patch("fongbe.finetune.train_fongbe.train_fongbe", return_value=(dummy_trainer, dummy_model)) as mock_train:
        tr, mod = run_qat_fongbe(
            init_from_ckpt="/tmp/stage2.ckpt",
            exp_dir=str(tmp_path / "qat_exp"),
            repo_id="nolimitsxl/osusu-asr",
            run_name="osusu_qat_test",
            mode="int8_dynamic",
            encoder_lr=1.5e-5,
            head_lr=3e-5,
            max_epochs=1,
            steps_per_epoch=250,
        )

    assert tr is dummy_trainer
    assert isinstance(mod.encoder.layers[0].linear1, FakeQuantizedLinear)
    mock_kwargs = mock_train.call_args.kwargs
    assert mock_kwargs["clean"] is True
    assert mock_kwargs["init_from_ckpt"] == "/tmp/stage2.ckpt"
    assert mock_kwargs["encoder_lr"] == pytest.approx(1.5e-5)
    assert mock_kwargs["head_lr"] == pytest.approx(3e-5)
    assert mock_kwargs["steps_per_epoch"] == 250
    tb_events = list((tmp_path / "qat_exp" / "osusu_qat_test" / "qat_tb_logs").glob("events.out.tfevents.*"))
    assert len(tb_events) == 1


def test_recalibrate_batch_norm_updates_stats_and_preserves_eval(tmp_path):
    from fongbe.quantization import recalibrate_batch_norm
    import fongbe.workflows as workflows

    class _DummyBNEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(4, 4, kernel_size=1)
            self.bn = nn.BatchNorm1d(4, momentum=0.1)
            self.drop = nn.Dropout(p=0.5)
            self.observed_states: list[dict[str, bool]] = []

        def forward(self, input_features: torch.Tensor, attention_mask: torch.Tensor | None = None):
            self.observed_states.append(
                {
                    "bn_training": self.bn.training,
                    "bn_momentum_is_none": self.bn.momentum is None,
                    "drop_training": self.drop.training,
                    "all_frozen": all(not p.requires_grad for p in self.parameters()),
                }
            )
            # input_features shape: (B, T, C) -> transpose to (B, C, T) for BatchNorm1d
            x = input_features.transpose(1, 2)
            x = self.bn(x)
            return self.drop(x)

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = _DummyBNEncoder()

    model = _DummyModel()
    # Simulate drifted running stats from small noisy batches
    with torch.no_grad():
        model.encoder.bn.running_mean.fill_(50.0)
        model.encoder.bn.running_var.fill_(99.0)
        model.encoder.bn.num_batches_tracked.fill_(77)

    # Create deterministic 2-batch calibration features (3 samples total, batch_size=2)
    sample_feats = [
        torch.tensor([[1.0, 2.0, 3.0, 4.0], [3.0, 4.0, 5.0, 6.0]], dtype=torch.float32),
        torch.tensor([[5.0, 6.0, 7.0, 8.0], [7.0, 8.0, 9.0, 10.0]], dtype=torch.float32),
        torch.tensor([[9.0, 10.0, 11.0, 12.0], [11.0, 12.0, 13.0, 14.0]], dtype=torch.float32),
    ]

    class _FakeProc:
        feature_extractor = SimpleNamespace(sampling_rate=16000)

        def __call__(self, arrays, sampling_rate=16000, padding=True, return_tensors="pt"):
            feats = torch.stack([sample_feats[int(a[0])] for a in arrays], dim=0)
            mask = torch.ones((len(arrays), feats.shape[1]), dtype=torch.bool)
            return {"input_features": feats, "attention_mask": mask}

    samples = [
        {"array": np.array([float(i)], dtype=np.float32), "sampling_rate": 16000}
        for i in range(3)
    ]

    recalibrate_batch_norm(model, _FakeProc(), samples, device="cpu", batch_size=2)

    assert len(model.encoder.observed_states) == 2
    for st in model.encoder.observed_states:
        assert st["bn_training"] is True
        assert st["bn_momentum_is_none"] is True
        assert st["drop_training"] is False
        assert st["all_frozen"] is True

    assert model.training is False
    assert model.encoder.bn.training is False
    assert model.encoder.drop.training is False
    assert model.encoder.bn.momentum == pytest.approx(0.1)
    assert int(model.encoder.bn.num_batches_tracked.item()) == 2

    # Batch 1 stats (samples 0 & 1: 4 frames per channel) & Batch 2 stats (sample 2: 2 frames per channel)
    # PyTorch CMA BatchNorm averages batch means across batches equally: 0.5 * mean(b1) + 0.5 * mean(b2)
    b1 = torch.cat(sample_feats[:2], dim=0)
    b2 = sample_feats[2]
    expected_mean = 0.5 * b1.mean(dim=0) + 0.5 * b2.mean(dim=0)
    expected_var = 0.5 * b1.var(dim=0, unbiased=True) + 0.5 * b2.var(dim=0, unbiased=True)
    assert torch.allclose(model.encoder.bn.running_mean, expected_mean, atol=1e-4)
    assert torch.allclose(model.encoder.bn.running_var, expected_var, atol=1e-4)

    # Verify quantize_fongbe triggers recalibrate_batch_norm BEFORE quantization when recalibrate_bn=True
    hf_ref, _, _ = _make_tiny_parakeet_v512()
    src_dir = tmp_path / "fp_bn_src"
    proc_ref, _ = build_parakeet_processor_from_spm(SPM_V512_MODEL)
    hf_ref.save_pretrained(src_dir)
    proc_ref.save_pretrained(src_dir)
    fake_samples = [{"array": np.zeros(3200, dtype=np.float32), "sampling_rate": 16000, "text": "un"}]

    call_order: list[str] = []
    with (
        patch("fongbe.quantization.quantize_fongbe.iter_hf_audio_samples", return_value=fake_samples),
        patch("fongbe.quantization.quantize_fongbe.recalibrate_batch_norm", side_effect=lambda *a, **k: call_order.append("bn")) as mock_bn,
        patch("fongbe.quantization.quantize_fongbe.quantize_parakeet_torchao", side_effect=lambda *a, **k: (call_order.append("quant"), (k.get("model", a[0] if a else None), tmp_path / "q_bn", 0.1))[1]),
    ):
        _, _, rep = quantize_fongbe(
            model_path=src_dir,
            output_dir=tmp_path / "q_bn",
            backend="torchao_int8",
            eval_samples=0,
            repo_id=None,
            push_metrics_json=False,
            local_files_only=True,
            recalibrate_bn=True,
            bn_calib_samples=4,
        )
    mock_bn.assert_called_once()
    assert call_order == ["bn", "quant"]
    assert rep["recalibrate_bn"] is True
    assert rep["bn_calib_samples"] == 4

    # Verify workflows exposes recalibrate_batch_norm cleanly
    assert workflows.recalibrate_batch_norm is not None


def test_transcribe_samples_uses_tdt_decoder_and_handles_half_and_int8(tmp_path):
    import subprocess
    import sys

    from fongbe.quantization.evaluate import transcribe_samples

    model, proc, base_vocab = _make_tiny_parakeet_v512()
    # Force high duration bias (> vocab_size logits) which crashes ParakeetForTDT.generate()
    with torch.no_grad():
        model.joint.head.bias[:base_vocab].fill_(-1.0)
        model.joint.head.bias[base_vocab] = 2.0
        model.joint.head.bias[base_vocab + 1 :] = torch.tensor([-1.0, 10.0, -1.0, -1.0, -1.0])

    samples = [
        {"array": np.zeros(3200, dtype=np.float32), "sampling_rate": 16000, "text": "un"},
        {"array": np.ones(4800, dtype=np.float32) * 0.02, "sampling_rate": 16000, "text": "ná"},
    ]

    with patch.object(model, "generate", side_effect=AssertionError("model.generate must not be called")):
        preds_fp32 = transcribe_samples(model, proc, samples, device="cpu", batch_size=2)
        assert len(preds_fp32) == 2

        q_model, _, _ = quantize_parakeet_torchao(model, proc, tmp_path / "q_int8", mode="int8_dynamic")
        preds_int8 = transcribe_samples(q_model, proc, samples, device="cpu", batch_size=2)
        assert len(preds_int8) == 2

    # Run CUDA FP16 & CUDA->CPU float32 quantize_fongbe verification in a clean subprocess
    # so Triton/CUDA initialization does not inflate parent pytest VmHWM past 2 GB.
    fp_half, fp_proc, _ = _make_tiny_parakeet_v512()
    fp_half = fp_half.half()
    src_half_dir = tmp_path / "src_half_hf"
    fp_half.save_pretrained(src_half_dir)
    fp_proc.save_pretrained(src_half_dir)

    if torch.cuda.is_available():
        env = dict(os.environ)
        env["TRITON_CACHE_DIR"] = str(tmp_path / "triton_cache")
        env["TRITON_HOME"] = str(tmp_path / "triton_home")
        script = (
            "import numpy as np, torch; "
            "from fongbe.quantization.converter import load_parakeet_model_and_processor; "
            "from fongbe.quantization.evaluate import transcribe_samples; "
            f"m, p = load_parakeet_model_and_processor({str(src_half_dir)!r}, dtype=torch.float16, local_files_only=True); "
            "m = m.to(device='cuda', dtype=torch.float16); "
            "s = [{'array': np.zeros(3200, dtype=np.float32), 'sampling_rate': 16000, 'text': 'un'}]; "
            "preds = transcribe_samples(m, p, s, device='cuda', batch_size=1); "
            "assert len(preds) == 1"
        )
        res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
        assert res.returncode == 0, f"stderr={res.stderr}"

    seen_dtypes: list[tuple[str, torch.dtype]] = []

    def _spy_quant(model, processor, output_dir, **kwargs):
        seen_dtypes.append(("quant", next(model.parameters()).dtype))
        return model, Path(output_dir), 0.1

    with (
        patch("fongbe.quantization.quantize_fongbe.iter_hf_audio_samples", return_value=samples),
        patch(
            "fongbe.quantization.quantize_fongbe.recalibrate_batch_norm",
            side_effect=lambda m, *a, **k: seen_dtypes.append(("bn", next(m.parameters()).dtype)),
        ),
        patch("fongbe.quantization.quantize_fongbe.quantize_parakeet_torchao", side_effect=_spy_quant),
    ):
        quantize_fongbe(
            model_path=src_half_dir,
            output_dir=tmp_path / "out_f32",
            backend="torchao_int8",
            eval_samples=2,
            repo_id=None,
            push_metrics_json=False,
            local_files_only=True,
            recalibrate_bn=True,
            bn_calib_samples=2,
            device="cpu",
        )

    assert seen_dtypes == [("bn", torch.float32), ("quant", torch.float32)]
