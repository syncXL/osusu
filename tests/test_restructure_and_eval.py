import datetime
import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

os.environ.setdefault("NUMBA_CUDA_USE_NVIDIA_BINDING", "0")

import fongbe  # noqa: E402
from fongbe.dataprep.text import (  # noqa: E402
    desyllabify,
    format_for_submission,
    restore_tones,
    score_utterance,
    score_zindi,
)
from fongbe.evaluation.metrics import (  # noqa: E402
    compute_all_metrics,
    log_metrics_to_tensorboard,
    update_hf_metrics_json,
)
from fongbe.evaluation.profiler import profile_cpu_frugality  # noqa: E402
from fongbe.evaluation.significance import compare_predictions_bootstrap  # noqa: E402
from fongbe.pretrain.nest_ssl import FongbeNESTModel, build_nest_model_config  # noqa: E402


def test_tone_restoration_preserved_in_scoring_and_submission():
    # 1. Digit-marked tones MUST NOT be stripped before Zindi syllable comparison
    assert score_utterance("sinsɛnnu1", "sinsɛnnu2") > 0

    # 2. Diacritics and digit-tones representing the same utterance score identically (0.0)
    assert score_utterance("Un nɔ́ ɖu nǔ", "un nɔ1 ɖu nu3") == 0.0

    # Alias and round-trip submission formatter
    assert desyllabify is restore_tones
    assert format_for_submission("Un nɔ́ ɖu nǔ", target_format="syllables") == "un nɔ1 ɖu nu3"
    assert format_for_submission("un nɔ1 ɖu nu3", target_format="diacritics") == "un nɔ́ ɖu nǔ"

    # Significance evaluator also detects digit-tone errors rather than erasing them
    report = compare_predictions_bootstrap(
        ["sinsɛnnu1"] * 10,
        ["sinsɛnnu2"] * 10,
        ["sinsɛnnu1"] * 10,
        n_bootstrap=200,
        seed=42,
    )
    assert report["competition_score"]["model_a"] > 0.0
    assert report["competition_score"]["model_b"] == 0.0
    assert report["competition_score"]["delta"] < 0.0

    # compute_all_metrics returns all expected metric keys cleanly
    all_m = compute_all_metrics(["Un nɔ́ ɖu nǔ", "sinsɛnnu1"], ["un nɔ1 ɖu nu3", "sinsɛnnu2"])
    assert set(all_m.keys()) == {"wer", "cer", "zindi_w_wer", "tone_error_rate", "num_samples"}
    assert all_m["zindi_w_wer"] > 0.0
    assert all_m["tone_error_rate"] > 0.0
    assert all_m["num_samples"] == 2.0


def test_update_hf_metrics_json_merges_without_clobbering(tmp_path):
    remote_path = tmp_path / "remote_metrics.json"
    remote_path.write_text(
        json.dumps({"baseline_v1": {"zindi_w_wer": 0.41, "wer": 0.62}}),
        encoding="utf-8",
    )
    local_path = tmp_path / "metrics.json"
    mock_api = MagicMock()

    with (
        patch("fongbe.evaluation.metrics.hf_hub_download", return_value=str(remote_path)),
        patch("fongbe.evaluation.metrics.HfApi", return_value=mock_api),
    ):
        merged = update_hf_metrics_json(
            model_name="osusu_v3",
            metrics={"zindi_w_wer": 0.29, "wer": 0.45},
            local_path=local_path,
            repo_id="nolimitsxl/osusu-asr",
            push_to_hub=True,
        )

    assert "baseline_v1" in merged
    assert merged["baseline_v1"]["zindi_w_wer"] == 0.41
    assert merged["osusu_v3"]["zindi_w_wer"] == 0.29
    assert "updated_at" in merged["osusu_v3"]

    # Second merge updates/adds without losing baseline_v1 or osusu_v3
    with (
        patch("fongbe.evaluation.metrics.hf_hub_download", side_effect=FileNotFoundError("no remote")),
        patch("fongbe.evaluation.metrics.HfApi", return_value=mock_api),
    ):
        merged2 = update_hf_metrics_json(
            model_name="osusu_v3_int8",
            metrics={"zindi_w_wer": 0.30},
            local_path=local_path,
            repo_id="nolimitsxl/osusu-asr",
            push_to_hub=False,
        )

    assert set(merged2.keys()) == {"baseline_v1", "osusu_v3", "osusu_v3_int8"}
    saved = json.loads(local_path.read_text(encoding="utf-8"))
    assert saved["baseline_v1"]["zindi_w_wer"] == 0.41
    mock_api.upload_file.assert_called_once()


def test_log_metrics_to_tensorboard_creates_event_file(tmp_path):
    tb_dir = tmp_path / "tb_logs"
    out = log_metrics_to_tensorboard(
        tb_dir,
        {"zindi_w_wer": 0.31, "cer": 0.14, "ignored_str": "skip"},
        step=5,
        prefix="eval",
    )
    assert out == str(tb_dir)
    event_files = list(tb_dir.glob("events.out.tfevents.*"))
    assert len(event_files) >= 1
    assert event_files[0].stat().st_size > 0


def test_profile_cpu_frugality_reports_valid_budgets(tmp_path):
    model_file = tmp_path / "dummy_weights.bin"
    model_file.write_bytes(b"0" * (2 * 10**6))  # 2.0 MB

    samples = [np.zeros(16000, dtype=np.float32) for _ in range(3)]  # 3.0s audio

    def fake_infer(batch):
        return ["un nɔ1" for _ in batch]

    report = profile_cpu_frugality(fake_infer, samples, model_file, sample_rate=16000)
    assert {
        "disk_size_mb",
        "peak_ram_mb",
        "audio_duration_sec",
        "wall_time_sec",
        "cpu_rtf",
        "pass_size_1000mb",
        "pass_disk_1000mb",
        "pass_ram_2048mb",
        "pass_rtf_1_0",
    }.issubset(report.keys())
    assert abs(report["disk_size_mb"] - 2.0) < 1e-6
    assert abs(report["audio_duration_sec"] - 3.0) < 1e-6
    assert report["peak_ram_mb"] > 0.0
    assert report["cpu_rtf"] < 1.0
    assert report["pass_disk_1000mb"] is True
    assert report["pass_ram_2048mb"] is True
    assert report["pass_rtf_1_0"] is True
    assert os.environ.get("OMP_NUM_THREADS") == "1"


def test_shims_and_pretrain_fixes():
    import importlib

    import fongbe.convert_moondream as shim_conv
    import fongbe.eval_significance as shim_sig
    import fongbe.model as shim_model
    import fongbe.pretrain as shim_pretrain
    import fongbe.recipes.pretrain_fongbe as shim_pretrain_recipe
    import fongbe.ssl as shim_ssl
    import fongbe.train as shim_train
    canon_model = importlib.import_module("fongbe.finetune.model")
    canon_train = importlib.import_module("fongbe.finetune.train_fongbe")
    canon_conv = importlib.import_module("fongbe.pretrain.convert_moondream")
    canon_ssl = importlib.import_module("fongbe.pretrain.nest_ssl")
    canon_pretrain = importlib.import_module("fongbe.pretrain.pretrain_fongbe")
    canon_pretrain_recipe = importlib.import_module("fongbe.pretrain.recipe")
    canon_sig = importlib.import_module("fongbe.evaluation.significance")

    assert shim_model is canon_model
    assert shim_train is canon_train
    assert shim_ssl is canon_ssl
    assert shim_conv is canon_conv
    assert shim_sig is canon_sig
    assert shim_pretrain_recipe is canon_pretrain_recipe
    assert fongbe.pretrain_fongbe is canon_pretrain.pretrain_fongbe
    assert shim_pretrain.pretrain_fongbe is canon_pretrain.pretrain_fongbe

    # Verify Nest SSL training_step falls back to optimizers() safely when _optimizer is absent
    cfg = build_nest_model_config(
        preprocessor_cfg={
            "_target_": "nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
            "sample_rate": 16000,
            "normalize": "per_feature",
            "window_size": 0.025,
            "window_stride": 0.01,
            "window": "hann",
            "features": 32,
            "n_fft": 512,
            "log": True,
            "frame_splicing": 1,
            "dither": 0.0,
            "pad_value": 0.0,
        },
        encoder_cfg={
            "_target_": "nemo.collections.asr.modules.ConformerEncoder",
            "feat_in": 32,
            "feat_out": -1,
            "n_layers": 1,
            "d_model": 32,
            "use_bias": False,
            "subsampling": "dw_striding",
            "subsampling_factor": 8,
            "subsampling_conv_channels": 16,
            "ff_expansion_factor": 2,
            "self_attention_model": "rel_pos",
            "n_heads": 2,
            "conv_kernel_size": 5,
            "conv_norm_type": "batch_norm",
        },
        num_classes=64,
        code_dim=8,
        block_size=16,
    )
    ssl_model = FongbeNESTModel(cfg=cfg)
    ssl_model._optimizer = None
    ssl_model.optimizers = lambda: [SimpleNamespace(param_groups=[{"lr": 3e-4}])]
    assert ssl_model._current_lr() == 3e-4

    # Verify pretrain_fongbe sets DDPStrategy timeout=20m and forwards upload_on_val
    fake_trainer = MagicMock(callbacks=[], global_rank=0, world_size=1)
    fake_ssl = MagicMock()
    fake_ssl.encoder.layers = []
    with (
        patch.object(canon_pretrain.torch.cuda, "is_available", return_value=True),
        patch.object(canon_pretrain.torch.cuda, "device_count", return_value=2),
        patch.object(canon_pretrain, "DDPStrategy", return_value="mock_ddp") as mock_ddp,
        patch.object(canon_pretrain, "Trainer", return_value=fake_trainer),
        patch.object(canon_pretrain, "exp_manager"),
        patch.object(canon_pretrain, "build_pretrain_streams", return_value=(MagicMock(), MagicMock(), [1.0])),
        patch.object(canon_pretrain, "setup_ssl_model", return_value=fake_ssl),
    ):
        canon_pretrain.pretrain_fongbe(smoke_test=True, upload_on_val=False, upload_every_n_val_checks=2)

    assert mock_ddp.call_args.kwargs["timeout"] == datetime.timedelta(minutes=20)
    upload_cb = fake_trainer.callbacks[-1]
    assert upload_cb.upload_on_val is False
    assert upload_cb.upload_every_n_val_checks == 2
