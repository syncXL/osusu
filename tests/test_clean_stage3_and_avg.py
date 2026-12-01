import io
import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

os.environ.setdefault("NUMBA_CUDA_USE_NVIDIA_BINDING", "0")

from fongbe.dataprep.clean_dataset import (  # noqa: E402
    CleanZindiNeMoDataset,
    build_clean_hf_stream,
    create_clean_train_dataloader,
)
from fongbe.dataprep.filter_uncertain import (  # noqa: E402
    filter_uncertain_split,
    load_filtered_ids,
)
from fongbe.dataprep.text import (  # noqa: E402
    encode_tones,
    format_for_submission,
    restore_tones,
    score_utterance,
)
from fongbe.evaluation.profiler import (  # noqa: E402
    _load_official_frugality_module,
    profile_cpu_frugality,
)
from fongbe.finetune.model import (  # noqa: E402
    load_full_state_dict_from_source,
    setup_model_for_training,
)
from fongbe.finetune.recipe import load_fongbe_cfg  # noqa: E402
from fongbe.finetune.train_fongbe import resolve_head_lr, train_fongbe  # noqa: E402
from fongbe.finetune.weight_avg import (  # noqa: E402
    average_checkpoints,
    interpolate_state_dicts,
    recalibrate_batch_norm,
    sweep_weight_average,
)


def _wav_bytes(sec: float = 1.0, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(round(sec * sr)), dtype=np.float32), sr, format="WAV")
    return buf.getvalue()


class _FakeZindiStream:
    def __init__(self, rows, name="stream"):
        self.rows = list(rows)
        self.name = name
        self.saved_state = {"cursor": 0, "name": name}
        self.epoch = 0

    def cast_column(self, col, audio):
        return self

    def filter(self, pred):
        return _FakeZindiStream([r for r in self.rows if pred(r)], name=self.name)

    def shuffle(self, seed=42, buffer_size=256):
        return self

    def set_epoch(self, epoch):
        self.epoch = epoch

    def state_dict(self):
        return dict(self.saved_state)

    def load_state_dict(self, state):
        self.saved_state = dict(state)

    def __iter__(self):
        return iter(self.rows)


# ---------------------------------------------------------------------------
# 1. encode_tones round-trip and diacritics default submission formatting
# ---------------------------------------------------------------------------


def test_encode_tones_roundtrip_and_submission_default():
    assert format_for_submission("un nɔ1 ɖu nu3") == "un nɔ́ ɖu nǔ"
    assert format_for_submission("Un nɔ́ ɖu nǔ", target_format="syllables") == "un nɔ1 ɖu nu3"

    raw = "Un nɔ́ ɖu nǔ kpódó sinsɛ́nnú aklúnɔ́zangbe!"
    encoded = encode_tones(raw)
    assert " " in encoded
    # Word boundaries are kept intact (no split spaces inside single words)
    assert len(encoded.split()) == len(raw.split())
    assert "aklu1nɔ1zangbe" in encoded
    assert "1" in encoded and "3" in encoded

    # Round-trip & official scoring equivalence
    restored = restore_tones(encoded)
    assert "ɔ́" in restored and "ǔ" in restored
    assert score_utterance(raw, encoded) == 0.0
    assert score_utterance(raw, restored) == 0.0


# ---------------------------------------------------------------------------
# 2. filter_uncertain_split & load_filtered_ids
# ---------------------------------------------------------------------------


def test_filter_uncertain_split_thresholds_min_syllables_and_jsonl(tmp_path):
    wav = _wav_bytes(1.0)
    rows = [
        {"id": "keep_exact", "transcription": "Un nɔ́ ɖu nǔ", "audio": {"bytes": wav}},
        {"id": "drop_short", "transcription": "Un yì", "audio": {"bytes": wav}},  # < 3 syllables
        {"id": "drop_noisy", "transcription": "mǐ ná yi aximɛ", "audio": {"bytes": wav}},
    ]
    preds_map = {
        "keep_exact": "un nɔ1 ɖu nu3",   # score == 0.0 <= 0.15
        "drop_short": "un yi2",          # ref_syllables == 2 < 3 -> filtered out
        "drop_noisy": "bla foo bar baz", # high score > 0.15 -> filtered out
    }

    def fake_transcribe(waveforms):
        # Match order fed into batch_items
        return [preds_map[rows[i]["id"]] for i in range(len(waveforms))]

    # Easier deterministic ordering per chunk:
    seen_order = []

    def fake_load(dataset_id, split="train_uncertain", streaming=True):
        return _FakeZindiStream(rows, name=split)

    out_jsonl = tmp_path / "filtered_uncertain_ids.jsonl"
    mock_api = MagicMock()

    call_idx = {"n": 0}

    def ordered_transcribe(waveforms):
        out = []
        for _ in waveforms:
            r = rows[call_idx["n"]]
            seen_order.append(r["id"])
            out.append(preds_map[r["id"]])
            call_idx["n"] += 1
        return out

    with patch("fongbe.dataprep.filter_uncertain.HfApi", return_value=mock_api):
        summary = filter_uncertain_split(
            output_jsonl=out_jsonl,
            threshold=0.15,
            min_syllables=3,
            batch_size=2,
            push_to_hub_repo="nolimitsxl/osusu-asr",
            path_in_repo="dataprep/filtered.jsonl",
            transcribe_fn=ordered_transcribe,
            load_dataset_fn=fake_load,
        )

    assert summary["total_scanned"] == 3
    assert summary["kept_count"] == 1
    assert summary["id_key"] == "id"
    assert set(summary["percentiles"].keys()) == {"p10", "p25", "p50", "p75", "p90"}
    assert load_filtered_ids(out_jsonl) == {"keep_exact"}
    mock_api.upload_file.assert_called_once()


# ---------------------------------------------------------------------------
# 3. CleanZindiNeMoDataset mixing, encode_tones, and state_dict delegation
# ---------------------------------------------------------------------------


def test_clean_dataset_filtering_interleave_encode_tones_and_state(tmp_path):
    jsonl = tmp_path / "kept.jsonl"
    jsonl.write_text(json.dumps({"id": "u_keep"}) + "\n", encoding="utf-8")

    wav = _wav_bytes(2.0)
    clean_rows = [{"id": "c1", "transcription": "Un nɔ́ ɖu nǔ", "audio": {"bytes": wav}}]
    uncertain_rows = [
        {"id": "u_keep", "transcription": "Égbé zǎnzǎn", "audio": {"bytes": wav}},
        {"id": "u_drop", "transcription": "gbɛ̀ ɖé", "audio": {"bytes": wav}},
    ]
    clean_stream = _FakeZindiStream(clean_rows, name="train")
    uncertain_stream = _FakeZindiStream(uncertain_rows, name="train_uncertain")

    def fake_load(dataset_id, split="train", streaming=True):
        return clean_stream if split == "train" else uncertain_stream

    def fake_interleave(streams, probabilities, seed, stopping_strategy):
        assert abs(sum(probabilities) - 1.0) < 1e-6
        assert stopping_strategy == "all_exhausted"
        combined_rows = []
        for s in streams:
            combined_rows.extend(list(s))
        merged = _FakeZindiStream(combined_rows, name="mixed")
        return merged

    fake_tok = SimpleNamespace(
        pad_id=0,
        text_to_ids=lambda txt: [ord(c) % 500 + 1 for c in txt if not c.isspace()],
    )

    with patch("fongbe.dataprep.clean_dataset.interleave_datasets", side_effect=fake_interleave):
        dl = create_clean_train_dataloader(
            tokenizer=fake_tok,
            filtered_ids_jsonl=str(jsonl),
            max_batch_duration=48.0,
            max_batch_size=2,
            max_duration=60.0,
            cycle=False,
            load_dataset_fn=fake_load,
        )

    batches = list(dl)
    # 1 clean row + 1 filtered uncertain row ("u_drop" was excluded) -> 2s + 2s fits 1 batch of bs=2
    assert len(batches) == 1
    audio_sig, audio_len, transcripts, tok_len = batches[0]
    assert audio_sig.shape[0] == 2
    assert audio_len.tolist() == [32000, 32000]
    assert transcripts.shape[0] == 2 and tok_len.min().item() > 0

    # Verify encode_tones produced digit-marked target on CleanZindiNeMoDataset directly
    encoded_texts = []
    cap_tok = SimpleNamespace(
        pad_id=0,
        text_to_ids=lambda txt: encoded_texts.append(txt) or [1, 2],
    )
    direct_ds = CleanZindiNeMoDataset(clean_stream, tokenizer=cap_tok)
    item = next(iter(direct_ds))
    assert encoded_texts == ["un nɔ1 ɖu nu3"]
    assert item["a_sig_length"].item() == 32000

    # State dict delegates to underlying stream
    st = dl.dataset.state_dict()
    assert st["hf_state"] == {"cursor": 0, "name": "mixed"}
    dl.dataset.load_state_dict({"pass": 3, "hf_state": {"cursor": 9, "name": "mixed"}})
    assert dl.dataset.state_dict() == {"pass": 3, "hf_state": {"cursor": 9, "name": "mixed"}}


# ---------------------------------------------------------------------------
# 4. init_from_ckpt stripping & Stage 3 clean defaults in train_fongbe()
# ---------------------------------------------------------------------------


def test_init_from_ckpt_and_clean_stage3_train_fongbe(tmp_path):
    raw_ckpt = {
        "state_dict": {
            "model.encoder.layers.0._checkpoint_wrapped_module.weight": torch.ones(4, 4) * 3.0,
            "decoder.prediction.embed.weight": torch.ones(513, 4) * 2.0,
            "joint.enc.weight": torch.ones(4, 4) * 5.0,
            "loss._loss.omega": torch.zeros(1),
        }
    }
    ckpt_path = tmp_path / "stage2_last.ckpt"
    torch.save(raw_ckpt, ckpt_path)

    loaded = load_full_state_dict_from_source(str(ckpt_path))
    assert "encoder.layers.0.weight" in loaded
    assert "decoder.prediction.embed.weight" in loaded
    assert "joint.enc.weight" in loaded

    # Recipe defaults for clean=True Stage 3 cooldown
    cfg_s3 = load_fongbe_cfg(stage="stage2", clean=True, smoke_test=False)
    assert cfg_s3.model.optim.lr == 3e-5
    assert cfg_s3.model.optim.sched.warmup_steps == 200
    assert cfg_s3.trainer.max_epochs == 3
    assert resolve_head_lr("stage2", encoder_lr=3e-5, head_lr=None, clean=True) == 1e-4

    # Verify setup_model_for_training loads Stage 2 ckpt after change_vocabulary and wires clean loader
    mock_model = MagicMock()
    mock_model.cfg = MagicMock()
    mock_model.cfg.get.side_effect = lambda k, d=None: {"fused_batch_size": 1, "fuse_loss_wer": True} if k == "joint" else d
    mock_model.joint.fused_batch_size = 1
    mock_model.joint.num_classes_with_blank = 518
    mock_model.joint.num_extra_outputs = 5
    mock_model.joint.fuse_loss_wer = True
    mock_model.tokenizer.vocab_size = 512
    mock_model.state_dict.return_value = {
        "encoder.layers.0.weight": torch.zeros(4, 4),
        "decoder.prediction.embed.weight": torch.zeros(513, 4),
        "joint.enc.weight": torch.zeros(4, 4),
    }

    fake_clean_dl = MagicMock()
    with (
        patch("fongbe.finetune.model.ASRModel.from_pretrained", return_value=mock_model),
        patch("fongbe.finetune.model._restore_tdt_loss_and_decoding") as mock_restore,
        patch("fongbe.dataprep.clean_dataset.create_clean_train_dataloader", return_value=fake_clean_dl) as mock_clean_dl,
    ):
        setup_model_for_training(cfg_s3, head_lr=1e-4, init_from_ckpt=str(ckpt_path), clean=True)

    assert mock_restore.call_count == 2
    loaded_arg = mock_model.load_state_dict.call_args.args[0]
    assert set(loaded_arg.keys()) == {
        "encoder.layers.0.weight",
        "decoder.prediction.embed.weight",
        "joint.enc.weight",
    }
    mock_clean_dl.assert_called_once()
    mock_model.setup_validation_data.assert_called_once_with(cfg_s3.model.validation_ds)
    assert mock_model._train_dl is fake_clean_dl


# ---------------------------------------------------------------------------
# 5. Safe weight averaging (integer buffer skip) & BatchNorm recalibration
# ---------------------------------------------------------------------------


def test_average_checkpoints_preserves_int_buffers_and_recalibrates_bn(tmp_path):
    class _TinyPreprocessor(nn.Module):
        def forward(self, input_signal, length):
            return input_signal.unsqueeze(1).expand(-1, 4, -1), length

    class _TinyASR(nn.Module):
        def __init__(self, fill_val: float, num_batches: int):
            super().__init__()
            self.preprocessor = _TinyPreprocessor()
            self.conv = nn.Conv1d(4, 4, kernel_size=1, bias=False)
            self.bn = nn.BatchNorm1d(4)
            nn.init.constant_(self.conv.weight, fill_val)
            nn.init.constant_(self.bn.running_mean, fill_val)
            nn.init.constant_(self.bn.running_var, fill_val + 1.0)
            self.bn.num_batches_tracked.fill_(num_batches)
            self.joint = SimpleNamespace(
                _cfg=None,
                set_fused_batch_size=MagicMock(),
                fused_batch_size=4,
            )
            self.cfg = SimpleNamespace(joint=None, decoding=None)

        @property
        def encoder(self):
            return self

        def forward(self, input_signal=None, length=None, audio_signal=None):
            x = input_signal if input_signal is not None else audio_signal
            if x.ndim == 2:
                x = x.unsqueeze(1).expand(-1, 4, -1)
            y = self.bn(self.conv(x))
            return y, length

        def save_to(self, path):
            torch.save(self.state_dict(), path)

    m_a = _TinyASR(1.0, num_batches=100)
    m_b = _TinyASR(5.0, num_batches=250)
    ckpt_a = tmp_path / "a.ckpt"
    ckpt_b = tmp_path / "b.ckpt"
    torch.save({"state_dict": {"model." + k: v for k, v in m_a.state_dict().items()}}, ckpt_a)
    torch.save({"state_dict": {"model." + k: v for k, v in m_b.state_dict().items()}}, ckpt_b)

    skeleton = _TinyASR(0.0, num_batches=0)
    # First test interpolation without BN recalibration -> exact alpha math & int64 preservation
    out_model, _ = average_checkpoints(
        ckpt_a,
        ckpt_b,
        alpha=0.25,
        recalibrate_bn=False,
        asr_model=skeleton,
    )
    assert torch.allclose(out_model.conv.weight, torch.full_like(out_model.conv.weight, 2.0))
    assert out_model.bn.num_batches_tracked.dtype == torch.int64
    assert int(out_model.bn.num_batches_tracked.item()) == 250

    # Now test with BN recalibration over clean waveforms
    calib_wavs = [np.ones(1600, dtype=np.float32) * 3.0 for _ in range(4)]
    old_mean = out_model.bn.running_mean.clone()
    out_model2, saved = average_checkpoints(
        ckpt_a,
        ckpt_b,
        alpha=0.5,
        output_nemo_path=tmp_path / "avg.nemo",
        recalibrate_bn=True,
        calib_audio_samples=calib_wavs,
        asr_model=skeleton,
        device="cpu",
    )
    assert saved == str(tmp_path / "avg.nemo") and os.path.isfile(saved)
    assert out_model2.training is False
    assert not torch.allclose(out_model2.bn.running_mean, old_mean)


# ---------------------------------------------------------------------------
# 6. Official data/measure_frugality.py integration in profiler.py
# ---------------------------------------------------------------------------


def test_profiler_matches_official_frugality_script(tmp_path):
    from fongbe.evaluation.profiler import (
        MAX_MEMORY_BYTES,
        MAX_RTF,
        MAX_SIZE_BYTES,
        run_official_frugality_check,
    )

    official = _load_official_frugality_module()
    assert official is not None
    assert MAX_SIZE_BYTES == 1_000_000_000 == official.MAX_SIZE
    assert MAX_MEMORY_BYTES == 2_000_000_000 == official.MAX_MEMORY
    assert MAX_RTF == 1.0 == official.MAX_RTF

    w1 = tmp_path / "weights.bin"
    w1.write_bytes(b"a" * (3 * 10**6))  # 3.0 MB (decimal)
    w1_link = tmp_path / "weights_link.bin"
    os.symlink(w1, w1_link)

    expected_bytes, _ = official.weights_size([str(w1)])
    assert expected_bytes == 3 * 10**6

    # Symlink + original passed together must deduplicate resolved file size
    report = profile_cpu_frugality(
        lambda batch: ["" for _ in batch],
        [np.zeros(16000, dtype=np.float32)],
        [w1, w1_link],
        sample_rate=16000,
    )
    assert report["size_bytes"] == 3 * 10**6
    assert report["disk_size_mb"] == expected_bytes / 1e6 == 3.0
    for env_key in official.THREADS:
        assert os.environ.get(env_key) == "1"
    assert report["pass_size_1000mb"] is True
    assert report["pass_disk_1000mb"] is True
    assert report["pass_rtf_1_0"] is True

    # Decimal threshold check: 960 MiB == 1,006,632,960 bytes (1,006.6 MB) must FAIL <= 1,000 MB
    sparse_960_mib = tmp_path / "model_960mib.bin"
    with sparse_960_mib.open("wb") as f:
        f.truncate(960 * 1024 * 1024)
    report_over = profile_cpu_frugality(
        lambda batch: ["" for _ in batch],
        [np.zeros(16000, dtype=np.float32)],
        sparse_960_mib,
        sample_rate=16000,
    )
    assert abs(report_over["disk_size_mb"] - 1006.63296) < 1e-4
    assert report_over["pass_size_1000mb"] is False
    assert report_over["pass_disk_1000mb"] is False

    # run_official_frugality_check CLI construction & non-zero exit code JSON parsing
    fake_script = tmp_path / "measure_frugality.py"
    fake_script.write_text("# dummy", encoding="utf-8")
    out_json = tmp_path / "frugality_report.json"

    def fake_run(cmd, check=False):
        out_json.write_text(
            json.dumps(
                {
                    "size_bytes": 1_006_632_960,
                    "RTF": 0.42,
                    "peak_memory_bytes": 1_500_000_000,
                    "verdict": {"size": "NOT COMPLIANT", "RTF": "compliant", "memory": "compliant"},
                    "score": {"score": 0.25, "TSER": 0.26, "TER_conditional": 0.22},
                }
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=1)

    with patch("fongbe.evaluation.profiler.subprocess.run", side_effect=fake_run) as mock_subproc:
        parsed = run_official_frugality_check(
            weights_paths=[w1, w1_link],
            command_template="python infer.py --csv {csv} --root {root} --output {output}",
            csv_path=tmp_path / "val.csv",
            root_dir=tmp_path / "audio",
            limit=50,
            report_json=out_json,
            allow_network=True,
            script_path=fake_script,
        )

    called_cmd = mock_subproc.call_args.args[0]
    assert mock_subproc.call_args.kwargs["check"] is False
    assert called_cmd[1] == str(fake_script)
    assert "--weights" in called_cmd and called_cmd.count("--weights") == 2
    assert "--command" in called_cmd
    assert "--csv" in called_cmd and str(tmp_path / "val.csv") in called_cmd
    assert "--root" in called_cmd and str(tmp_path / "audio") in called_cmd
    assert "--limit" in called_cmd and "50" in called_cmd
    assert "--report" in called_cmd and str(out_json) in called_cmd
    assert "--allow-network" in called_cmd

    assert parsed["exit_code"] == 1
    assert parsed["verdict"]["size"] == "NOT COMPLIANT"
    assert parsed["score"]["score"] == 0.25
