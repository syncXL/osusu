from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest
import soundfile as sf


def _make_minimal_onnx_bytes(name: str) -> bytes:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
    node = helper.make_node("Identity", inputs=["x"], outputs=["y"])
    graph = helper.make_graph([node], name, [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    return model.SerializeToString()


def _create_dummy_onnx_dir(base_dir: Path, *, num_vocab: int = 16) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "encoder-model.int8.onnx").write_bytes(_make_minimal_onnx_bytes("enc"))
    (base_dir / "decoder_joint-model.onnx").write_bytes(_make_minimal_onnx_bytes("dec"))

    tokens = ["<unk>", "▁un", "▁nɔ1", "▁ɖu", "▁nu3"] + [f"p{i}" for i in range(5, num_vocab)]
    vocab_lines = [f"{tok} {i}" for i, tok in enumerate(tokens)] + [f"<blk> {num_vocab}"]
    (base_dir / "vocab.txt").write_text("\n".join(vocab_lines) + "\n", encoding="utf-8")

    cfg = {
        "model_type": "nemo-conformer-tdt",
        "features_size": 128,
        "subsampling_factor": 8,
        "sample_rate": 16000,
        "window_size": 0.025,
        "window_stride": 0.01,
        "n_fft": 512,
        "preemph": 0.97,
        "normalize": "per_feature",
        "pad_to": 16,
        "durations": [0, 1, 2, 3, 4],
        "blank_token": "<blk>",
        "blank_token_id": num_vocab,
        "vocab_size": num_vocab + 1,
    }
    (base_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return base_dir


class _FakeEncoderSession:
    def run(self, _outputs, inputs):
        feats = inputs["audio_signal"]
        assert feats.shape[1] == 128
        # Emit 2 encoded frames of dim 8
        enc_out = np.ones((1, 8, 2), dtype=np.float32)
        enc_len = np.array([2], dtype=np.int64)
        return [enc_out, enc_len]


class _FakeDecoderSession:
    def __init__(self, vocab_size: int = 17, durations: int = 5):
        self.vocab_size = vocab_size
        self.durations = durations

    def get_inputs(self):
        return [
            SimpleNamespace(name="encoder_outputs", type="tensor(float)", shape=["B", 8, 1]),
            SimpleNamespace(name="targets", type="tensor(int32)", shape=["B", 1]),
            SimpleNamespace(name="target_length", type="tensor(int32)", shape=["B"]),
            SimpleNamespace(name="input_states_1", type="tensor(float)", shape=[2, "B", 16]),
            SimpleNamespace(name="input_states_2", type="tensor(float)", shape=[2, "B", 16]),
        ]

    def run(self, _outputs, inputs):
        last_tok = int(inputs["targets"][0, 0])
        logits = np.full((1, 1, 1, self.vocab_size + self.durations), -5.0, dtype=np.float32)
        blank_id = self.vocab_size - 1
        if last_tok == blank_id:
            # First emission: token 1 ("▁un"), dur=1 (duration index 1)
            logits[0, 0, 0, 1] = 4.0
            logits[0, 0, 0, self.vocab_size + 1] = 4.0
        elif last_tok == 1:
            # Second emission: token 2 ("▁nɔ1"), dur=1
            logits[0, 0, 0, 2] = 4.0
            logits[0, 0, 0, self.vocab_size + 1] = 4.0
        else:
            logits[0, 0, 0, blank_id] = 4.0
            logits[0, 0, 0, self.vocab_size + 1] = 4.0
        h = np.zeros((2, 1, 16), dtype=np.float32)
        c = np.zeros((2, 1, 16), dtype=np.float32)
        return [logits, np.array([1], dtype=np.int64), h, c]


def test_onnx_backend_transcribes_without_torch_in_sys_modules(tmp_path):
    onnx_dir = _create_dummy_onnx_dir(tmp_path / "onnx_model", num_vocab=16)

    # Execute in an isolated Python subprocess to guarantee torch/transformers/nemo are never imported
    script = f"""
import sys
import numpy as np
from unittest.mock import patch
from fongbe.inference.onnx_backend import OnnxTDTBackend, extract_nemo_mel_features
from fongbe.inference.runner import FongbeInferenceEngine

class _FakeEnc:
    def run(self, _o, inputs):
        assert inputs['audio_signal'].shape[1] == 128
        return [np.ones((1, 8, 2), dtype=np.float32), np.array([2], dtype=np.int64)]

class _FakeDec:
    def get_inputs(self):
        from types import SimpleNamespace
        return [
            SimpleNamespace(name='targets', type='tensor(int32)', shape=['B', 1]),
            SimpleNamespace(name='target_length', type='tensor(int32)', shape=['B']),
            SimpleNamespace(name='input_states_1', type='tensor(float)', shape=[2, 'B', 16]),
        ]
    def run(self, _o, inputs):
        last_tok = int(inputs['targets'][0, 0])
        logits = np.full((1, 1, 1, 17 + 5), -5.0, dtype=np.float32)
        if last_tok == 16:
            logits[0, 0, 0, 1] = 4.0
            logits[0, 0, 0, 18] = 4.0
        elif last_tok == 1:
            logits[0, 0, 0, 2] = 4.0
            logits[0, 0, 0, 18] = 4.0
        else:
            logits[0, 0, 0, 16] = 4.0
            logits[0, 0, 0, 18] = 4.0
        h = np.zeros((2, 1, 16), dtype=np.float32)
        return [logits, np.array([1], dtype=np.int64), h, h]

def _fake_ort(path, single_thread=False):
    return _FakeEnc() if 'encoder' in path.name else _FakeDec()

with patch('fongbe.inference.onnx_backend._create_ort_session', side_effect=_fake_ort):
    engine = FongbeInferenceEngine({str(onnx_dir)!r})
    assert engine.is_onnx is True
    assert engine.model is None
    wav = np.zeros(4000, dtype=np.float32)
    text = engine.transcribe_waveform(wav, sr=16000)
    assert text == 'un nɔ1', f'Unexpected text: {{text!r}}'

forbidden = [m for m in ('torch', 'transformers', 'nemo', 'lightning', 'pytorch_lightning', 'datasets') if m in sys.modules]
assert not forbidden, f'Forbidden modules imported on ONNX path: {{forbidden}}'
"""
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"


def test_inference_engine_autodetects_onnx_and_runs_methods_and_workflows(tmp_path, capsys):
    onnx_dir = _create_dummy_onnx_dir(tmp_path / "onnx_dir", num_vocab=16)

    wav_path = tmp_path / "wavs" / "clip1.wav"
    wav_path.parent.mkdir(parents=True)
    sf.write(str(wav_path), np.zeros(4000, dtype=np.float32), 16000, subtype="PCM_16")

    csv_path = tmp_path / "Test.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "audio_path"])
        w.writerow(["utt_onnx_1", "wavs/clip1.wav"])

    from fongbe.inference.runner import FongbeInferenceEngine
    import fongbe.workflows as workflows

    def _fake_ort(path: Path, single_thread: bool = False):
        return _FakeEncoderSession() if "encoder" in path.name else _FakeDecoderSession()

    out_csv = tmp_path / "onnx_sub.csv"
    with patch("fongbe.inference.onnx_backend._create_ort_session", side_effect=_fake_ort):
        engine = FongbeInferenceEngine(onnx_dir)
        assert engine.is_onnx is True
        assert engine.transcribe_waveform(np.zeros(4000, dtype=np.float32), sr=16000) == "un nɔ1"
        assert engine.transcribe_file(wav_path) == "un nɔ1"

        rows, summary = engine.transcribe_csv(csv_path, tmp_path, out_csv, target_format="diacritics")
        assert summary["num_rows"] == 1
        assert rows == [{"ID": "utt_onnx_1", "Target": "un nɔ́"}]

        # Also test KenLM beam search path in OnnxTDTBackend
        from fongbe.boosting.kenlm_builder import TokenKenLMScorer

        class _MockLM:
            def initial_state(self):
                return ()

            def score_piece(self, state, piece):
                return (1.0 if piece == "▁un" else 0.0), state + (piece,)

            def score_eos(self, state):
                return 0.0

        beam_engine = FongbeInferenceEngine(
            onnx_dir,
            beam_size=2,
            lm_scorer=TokenKenLMScorer("unused", model=_MockLM()),
            lm_alpha=0.2,
        )
        assert "un" in beam_engine.transcribe_waveform(np.zeros(4000, dtype=np.float32), sr=16000)

        # Verify workflows.evaluate_and_log_metrics works on an ONNX directory and emits periodic logs
        fake_val_rows = [
            {"audio": {"array": np.zeros(4000, dtype=np.float32), "sampling_rate": 16000}, "syllables": "un nɔ1"},
            {"audio": {"array": np.zeros(4000, dtype=np.float32), "sampling_rate": 16000}, "syllables": "un nɔ1"},
        ]
        metrics = workflows.evaluate_and_log_metrics(
            model_name="onnx_eval_test",
            model_source=onnx_dir,
            max_samples=2,
            tb_log_dir=tmp_path / "tb_eval",
            push_metrics_json=False,
            load_dataset_fn=lambda *a, **k: fake_val_rows,
            log_every=2,
        )
        assert metrics["zindi_w_wer"] == pytest.approx(0.0)
        assert metrics["num_samples"] == 2.0
        eval_out = capsys.readouterr().out
        assert "[2/2]" in eval_out and "avg_rtf=" in eval_out and "clips/s" in eval_out

        # Verify workflows.inference_test_with_boosting creates nested parents, logs periodically, and flushes
        fake_hf = [
            {"id": "hf_1", "audio": {"array": np.zeros(4000, dtype=np.float32), "sampling_rate": 16000}},
            {"id": "hf_2", "audio": {"array": np.zeros(4000, dtype=np.float32), "sampling_rate": 16000}},
        ]
        nested_out = tmp_path / "nested" / "sub_dir" / "wf_onnx_hf.csv"
        hf_rows, _ = workflows.inference_test_with_boosting(
            model_dir=onnx_dir,
            csv_path=None,
            output_csv=nested_out,
            load_dataset_fn=lambda *a, **k: fake_hf,
            limit=2,
            log_every=2,
            flush_every=1,
        )
        assert hf_rows == [{"ID": "hf_1", "Target": "un nɔ1"}, {"ID": "hf_2", "Target": "un nɔ1"}]
        assert nested_out.is_file()
        inf_out = capsys.readouterr().out
        assert "[2/2]" in inf_out and "avg_rtf=" in inf_out and "clips/s" in inf_out

        # Also verify syllabify_output=False preserves plain diacritics
        raw_out = tmp_path / "nested" / "sub_dir" / "wf_onnx_hf_diacritics.csv"
        hf_raw_rows, _ = workflows.inference_test_with_boosting(
            model_dir=onnx_dir,
            csv_path=None,
            output_csv=raw_out,
            load_dataset_fn=lambda *a, **k: fake_hf,
            limit=2,
            syllabify_output=False,
            show_progress=False,
        )
        assert hf_raw_rows == [{"ID": "hf_1", "Target": "un nɔ́"}, {"ID": "hf_2", "Target": "un nɔ́"}]

        # Verify partial progress is already flushed to disk if interrupted mid-stream
        def _interrupting_stream(*_a, **_kw):
            yield {"id": "part_1", "audio": {"array": np.zeros(4000, dtype=np.float32), "sampling_rate": 16000}}
            raise RuntimeError("simulated interruption")

        partial_out = tmp_path / "partial" / "sub.csv"
        with pytest.raises(RuntimeError, match="simulated interruption"):
            workflows.inference_test_with_boosting(
                model_dir=onnx_dir,
                csv_path=None,
                output_csv=partial_out,
                load_dataset_fn=_interrupting_stream,
                flush_every=1,
            )
        assert partial_out.is_file()
        with partial_out.open("r", encoding="utf-8", newline="") as pf:
            saved_partial = list(csv.DictReader(pf))
        assert saved_partial == [{"ID": "part_1", "Target": "un nɔ1"}]


def test_export_and_quantize_onnx_bn_order_artifacts_and_cleanup(tmp_path, monkeypatch):
    os.environ.setdefault("NUMBA_CUDA_USE_NVIDIA_BINDING", "0")
    import torch
    from torch import nn
    from fongbe.quantization.onnx_export import export_and_quantize_onnx
    from fongbe.quantization.quantize_fongbe import quantize_fongbe

    call_log: list[str] = []
    exported_temp_dirs: list[Path] = []

    class _DummyTokenizer:
        vocab_size = 512

        def ids_to_tokens(self, ids):
            return [f"tok_{i}" for i in ids]

    class _DummyPre(nn.Module):
        def forward(self, input_signal, length):
            return torch.ones((input_signal.shape[0], 4, 8), dtype=torch.float32) * 3.0, length

    class _DummyEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = nn.BatchNorm1d(4, momentum=0.1)
            self.drop = nn.Dropout(p=0.5)
            with torch.no_grad():
                self.bn.running_mean.fill_(42.0)
                self.bn.running_var.fill_(88.0)
                self.bn.num_batches_tracked.fill_(99)

        def forward(self, audio_signal, length):
            call_log.append("bn_fwd")
            assert self.bn.training is True
            assert self.bn.momentum is None
            assert self.drop.training is False
            return self.drop(self.bn(audio_signal)), length

    class _DummyNeMoASR(nn.Module):
        def __init__(self):
            super().__init__()
            self.preprocessor = _DummyPre()
            self.encoder = _DummyEnc()
            self.tokenizer = _DummyTokenizer()
            self.cfg = {
                "preprocessor": {"features": 128, "sample_rate": 16000, "window_size": 0.025, "window_stride": 0.01, "n_fft": 512, "preemph": 0.97, "pad_to": 16},
                "encoder": {"subsampling_factor": 8},
                "model_defaults": {"tdt_durations": [0, 1, 2, 3, 4]},
            }
            self.joint = SimpleNamespace(fused_batch_size=1)

        def export(self, output: str, **_kwargs):
            call_log.append("export")
            p = Path(output).parent
            exported_temp_dirs.append(p)
            (p / "encoder-model.onnx").write_bytes(_make_minimal_onnx_bytes("enc_fp32"))
            (p / "decoder_joint-model.onnx").write_bytes(_make_minimal_onnx_bytes("dec_fp32"))

    dummy_asr = _DummyNeMoASR()

    # Fake onnxruntime.quantization module since onnxruntime is optional in offline sandbox
    quant_calls: list[dict] = []
    fake_ort_root = ModuleType("onnxruntime")
    fake_ort_quant = ModuleType("onnxruntime.quantization")

    class _FakeQuantType:
        QUInt8 = "QUInt8"

    def _fake_quantize_dynamic(**kwargs):
        quant_calls.append(kwargs)
        Path(kwargs["model_output"]).write_bytes(Path(kwargs["model_input"]).read_bytes())

    fake_ort_quant.QuantType = _FakeQuantType
    fake_ort_quant.quantize_dynamic = _fake_quantize_dynamic
    fake_ort_root.quantization = fake_ort_quant
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort_root)
    monkeypatch.setitem(sys.modules, "onnxruntime.quantization", fake_ort_quant)

    fake_bn_samples = [{"array": np.zeros(1600, dtype=np.float32), "sampling_rate": 16000, "text": "un"}]
    out_dir = tmp_path / "exported_onnx"
    with (
        patch("fongbe.quantization.onnx_export._load_nemo_model_for_onnx", return_value=dummy_asr),
        patch("fongbe.quantization.onnx_export.iter_hf_audio_samples", return_value=fake_bn_samples),
    ):
        res_dir, info = export_and_quantize_onnx(
            model_path="dummy.ckpt",
            output_dir=out_dir,
            recalibrate_bn=True,
            bn_calib_samples=1,
            push_model_to_hub=False,
        )

    assert res_dir == out_dir
    assert call_log == ["bn_fwd", "export"]
    assert dummy_asr.training is False
    assert dummy_asr.encoder.bn.training is False
    assert dummy_asr.encoder.bn.momentum == pytest.approx(0.1)
    assert int(dummy_asr.encoder.bn.num_batches_tracked.item()) == 1
    assert torch.allclose(dummy_asr.encoder.bn.running_mean, torch.full((4,), 3.0), atol=1e-4)

    # Verify temporary export folder was deleted cleanly
    assert len(exported_temp_dirs) == 1
    assert not exported_temp_dirs[0].exists()

    # Verify quantize_dynamic arguments
    assert len(quant_calls) == 1
    assert quant_calls[0]["op_types_to_quantize"] == ["MatMul"]
    assert quant_calls[0]["per_channel"] is True
    assert quant_calls[0]["weight_type"] == "QUInt8"
    assert quant_calls[0]["use_external_data_format"] is False

    # Verify outputs: encoder INT8, decoder FP32, config.json, vocab.txt
    assert (out_dir / "encoder-model.int8.onnx").is_file()
    assert (out_dir / "decoder_joint-model.onnx").is_file()
    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["model_type"] == "nemo-conformer-tdt"
    assert cfg["features_size"] == 128
    assert cfg["subsampling_factor"] == 8
    assert cfg["durations"] == [0, 1, 2, 3, 4]

    vocab_lines = (out_dir / "vocab.txt").read_text(encoding="utf-8").splitlines()
    assert len(vocab_lines) == 513
    assert vocab_lines[-1] == "<blk> 512"
    assert info["vocab_size"] == 513

    # Verify quantize_fongbe(backend="onnx_int8") integrates cleanly
    with (
        patch("fongbe.quantization.onnx_export._load_nemo_model_for_onnx", return_value=dummy_asr),
        patch("fongbe.quantization.onnx_export.iter_hf_audio_samples", return_value=fake_bn_samples),
    ):
        _, _, report_dict = quantize_fongbe(
            model_path="dummy.ckpt",
            output_dir=tmp_path / "q_onnx_cli",
            backend="onnx_int8",
            eval_samples=0,
            repo_id=None,
            push_metrics_json=False,
            local_files_only=True,
        )
    assert report_dict["backend"] == "onnx_int8"
    assert report_dict["frugality_size_ok"] is True
