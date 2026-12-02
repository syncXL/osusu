from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.signal import resample_poly


def _logaddexp(a: float, b: float) -> float:
    if a == -float("inf"):
        return b
    if b == -float("inf"):
        return a
    m = max(a, b)
    return m + math.log1p(math.exp(-abs(a - b)))


def _log_softmax_1d(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = float(np.max(x))
    exps = np.exp(x - m)
    return (x - (m + math.log(float(np.sum(exps))))).astype(np.float32)


def _hz_to_mel_slaney(freqs: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    mels = (freqs - f_min) / f_sp
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(freqs >= min_log_hz, min_log_mel + np.log(np.maximum(freqs, 1e-12) / min_log_hz) / logstep, mels)


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    freqs = f_min + f_sp * mels
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(mels >= min_log_mel, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freqs)


def build_slaney_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Build Slaney-normalized mel filterbank matrix ``(n_mels, n_fft // 2 + 1)`` in pure NumPy."""
    if fmax is None:
        fmax = float(sample_rate) / 2.0
    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0.0, float(sample_rate) / 2.0, n_freqs, dtype=np.float64)

    min_mel = float(_hz_to_mel_slaney(np.array([fmin], dtype=np.float64))[0])
    max_mel = float(_hz_to_mel_slaney(np.array([fmax], dtype=np.float64))[0])
    mels = np.linspace(min_mel, max_mel, n_mels + 2, dtype=np.float64)
    mel_f = _mel_to_hz_slaney(mels)

    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]
    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


def extract_nemo_mel_features(
    wav: np.ndarray,
    sample_rate: int = 16000,
    *,
    target_sr: int = 16000,
    n_mels: int = 128,
    n_fft: int = 512,
    window_size_sec: float = 0.025,
    window_stride_sec: float = 0.01,
    preemph: float = 0.97,
    normalize: str = "per_feature",
    pad_to: int = 16,
    log_zero_guard_value: float = 2.0**-24,
    mel_fb: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute NeMo-compatible log-mel spectrogram `(1, n_mels, T_pad)` in pure NumPy/SciPy."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1).astype(np.float32, copy=False)
    if arr.size == 0:
        return np.zeros((1, n_mels, 0), dtype=np.float32), np.zeros((1,), dtype=np.int64)

    if int(sample_rate) != int(target_sr):
        g = math.gcd(int(sample_rate), int(target_sr))
        arr = resample_poly(arr, up=int(target_sr) // g, down=int(sample_rate) // g).astype(np.float32, copy=False)

    win_length = int(round(float(window_size_sec) * float(target_sr)))
    hop_length = int(round(float(window_stride_sec) * float(target_sr)))
    seq_len = len(arr) // max(1, hop_length)
    if seq_len <= 0:
        return np.zeros((1, n_mels, 0), dtype=np.float32), np.zeros((1,), dtype=np.int64)

    if preemph is not None and preemph > 0.0:
        x = np.empty_like(arr)
        x[0] = arr[0]
        x[1:] = arr[1:] - float(preemph) * arr[:-1]
    else:
        x = arr

    pad_left = n_fft // 2
    padded = np.pad(x, (pad_left, pad_left), mode="constant", constant_values=0.0)
    num_frames = 1 + (len(padded) - n_fft) // hop_length
    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(num_frames, n_fft),
        strides=(hop_length * stride, stride),
    ).copy()

    # Center symmetric Hann window of length win_length inside n_fft
    win_small = np.hanning(win_length).astype(np.float32)
    win = np.zeros(n_fft, dtype=np.float32)
    offset = (n_fft - win_length) // 2
    win[offset : offset + win_length] = win_small

    spectrum = np.fft.rfft(frames * win[None, :], n=n_fft, axis=-1)
    power_spec = (spectrum.real**2 + spectrum.imag**2).T  # (n_fft // 2 + 1, num_frames)

    if mel_fb is None:
        mel_fb = build_slaney_mel_filterbank(sample_rate=target_sr, n_fft=n_fft, n_mels=n_mels)

    mel_spec = mel_fb @ power_spec
    log_mel = np.log(mel_spec + float(log_zero_guard_value))

    valid_len = min(seq_len, log_mel.shape[1])
    if normalize == "per_feature" and valid_len > 0:
        valid = log_mel[:, :valid_len]
        mean = valid.mean(axis=1, keepdims=True)
        if valid_len > 1:
            std = np.sqrt(((valid - mean) ** 2).sum(axis=1, keepdims=True) / float(valid_len - 1))
        else:
            std = np.zeros_like(mean)
        std = std + 1e-5
        log_mel = (log_mel - mean) / std
    elif normalize == "all_features" and valid_len > 0:
        valid = log_mel[:, :valid_len]
        mean = float(valid.mean())
        std = float(valid.std(ddof=1 if valid.size > 1 else 0)) + 1e-5
        log_mel = (log_mel - mean) / std

    if valid_len < log_mel.shape[1]:
        log_mel[:, valid_len:] = 0.0

    if pad_to and pad_to > 0:
        rem = log_mel.shape[1] % int(pad_to)
        if rem != 0:
            log_mel = np.pad(log_mel, ((0, 0), (0, int(pad_to) - rem)), mode="constant", constant_values=0.0)

    return log_mel[np.newaxis, :, :].astype(np.float32, copy=False), np.array([valid_len], dtype=np.int64)


def is_onnx_model_dir(model_path: str | Path) -> bool:
    """Return True when ``model_path`` is a local directory containing ``encoder-model*.onnx``."""
    p = Path(model_path)
    return p.is_dir() and any(p.glob("encoder-model*.onnx"))


def _resolve_onnx_model_dir(model_dir: str | Path, *, subfolder: str | None = None, local_files_only: bool = True) -> Path:
    path = Path(model_dir)
    if path.is_dir():
        target = path / subfolder if subfolder else path
        if target.is_dir():
            return target
    from huggingface_hub import snapshot_download

    allow = ["*.onnx", "*.txt", "*.json", "vocab.txt", "config.json"]
    if subfolder:
        allow = [f"{subfolder.strip('/')}/{pat}" for pat in allow]
    snap_dir = snapshot_download(
        repo_id=str(model_dir),
        repo_type="model",
        allow_patterns=allow,
        local_files_only=local_files_only,
    )
    resolved = Path(snap_dir) / subfolder if subfolder else Path(snap_dir)
    if not resolved.is_dir():
        raise FileNotFoundError(f"ONNX subfolder '{subfolder}' not found in '{model_dir}'.")
    return resolved


def _load_vocab_txt(vocab_path: Path, blank_token_id_cfg: int | None = None) -> tuple[list[str], int]:
    entries: dict[int, str] = {}
    blank_id: int | None = blank_token_id_cfg
    for line in vocab_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        token, idx_str = line.rsplit(" ", 1)
        idx = int(idx_str)
        entries[idx] = token
        if token in ("<blk>", "<blank>"):
            blank_id = idx
    if not entries:
        raise ValueError(f"Empty ONNX vocab file: '{vocab_path}'")
    max_id = max(entries)
    pieces = [entries.get(i, "") for i in range(max_id + 1)]
    if blank_id is None:
        blank_id = max_id
    return pieces, int(blank_id)


def _decode_sp_pieces(token_ids: Sequence[int], pieces: Sequence[str], blank_id: int) -> str:
    specials = {"<blk>", "<blank>", "<pad>", "<s>", "</s>", "<unk>"}
    out: list[str] = []
    for idx in token_ids:
        if idx == blank_id or idx < 0 or idx >= len(pieces):
            continue
        piece = pieces[idx]
        if piece in specials:
            continue
        out.append(piece)
    return "".join(out).replace("▁", " ").strip()


def _create_ort_session(onnx_file: Path, *, single_thread: bool = False):
    import onnxruntime as ort  # type: ignore[import-not-found]

    opts = ort.SessionOptions()
    if single_thread:
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"])


class _PureNumpyOnnxSileroVAD:
    """Single-thread NumPy + ONNXRuntime Silero VAD requiring zero PyTorch."""

    def __init__(self, vad_onnx_path: str | Path, *, single_thread: bool = True):
        path = Path(vad_onnx_path)
        if not path.is_file():
            raise FileNotFoundError(f"Silero VAD ONNX model not found: '{path}'")
        self._sess = _create_ort_session(path, single_thread=single_thread)
        input_names = {inp.name for inp in self._sess.get_inputs()}
        self._is_v5 = "state" in input_names
        self.reset_states()

    def reset_states(self) -> None:
        if self._is_v5:
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
            self._context = np.zeros((1, 64), dtype=np.float32)
        else:
            self._h = np.zeros((2, 1, 64), dtype=np.float32)
            self._c = np.zeros((2, 1, 64), dtype=np.float32)

    def _step_prob(self, chunk_512: np.ndarray, sr: int = 16000) -> float:
        x = chunk_512.reshape(1, 512).astype(np.float32, copy=False)
        if self._is_v5:
            inp = np.concatenate([self._context, x], axis=1)
            self._context = x[:, -64:]
            out, next_state = self._sess.run(
                None,
                {"input": inp, "state": self._state, "sr": np.array(sr, dtype=np.int64)},
            )
            self._state = next_state
            return float(out.reshape(-1)[0])
        out, nh, nc = self._sess.run(
            None,
            {"input": x, "h": self._h, "c": self._c, "sr": np.array(sr, dtype=np.int64)},
        )
        self._h, self._c = nh, nc
        return float(out.reshape(-1)[0])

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
        from fongbe.boosting.vad import _merge_speech_segments

        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1).astype(np.float32, copy=False)
        self.reset_states()
        if arr.size == 0:
            return []

        window = 512 if sample_rate == 16000 else 256
        min_speech_samples = int(sample_rate * min_speech_duration_ms / 1000)
        min_silence_samples = int(sample_rate * min_silence_duration_ms / 1000)
        pad_samples = int(sample_rate * speech_pad_ms / 1000)
        neg_thresh = max(0.0, float(threshold) - 0.15)

        probs: list[float] = []
        for start in range(0, len(arr), window):
            seg = arr[start : start + window]
            if len(seg) < window:
                seg = np.pad(seg, (0, window - len(seg)))
            probs.append(self._step_prob(seg, sr=sample_rate))

        triggered = False
        temp_end = 0
        speeches: list[dict[str, int]] = []
        current: dict[str, int] = {}
        for idx, prob in enumerate(probs):
            sample_idx = idx * window
            if prob >= threshold and temp_end:
                temp_end = 0
            if prob >= threshold and not triggered:
                triggered = True
                current = {"start": sample_idx}
                continue
            if triggered and prob < neg_thresh:
                if not temp_end:
                    temp_end = sample_idx
                if (sample_idx - temp_end) >= min_silence_samples:
                    current["end"] = temp_end
                    if (current["end"] - current["start"]) >= min_speech_samples:
                        speeches.append(current)
                    current = {}
                    triggered = False
                    temp_end = 0
        if triggered and current:
            current["end"] = len(arr)
            if (current["end"] - current["start"]) >= min_speech_samples:
                speeches.append(current)

        if not speeches:
            return []

        padded_segs = [
            {
                "start": max(0, s["start"] - pad_samples),
                "end": min(len(arr), s["end"] + pad_samples),
            }
            for s in speeches
        ]
        spans = _merge_speech_segments(padded_segs, len(arr), sample_rate, max_chunk_sec)
        return [arr[s:e] for s, e in spans if e > s]


class OnnxTDTBackend:
    """PyTorch-free ONNX Runtime TDT inference backend (greedy & KenLM beam search)."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        subfolder: str | None = None,
        lm_path: str | Path | None = None,
        beam_size: int = 1,
        lm_alpha: float = 0.3,
        lm_beta: float = 0.0,
        use_vad: bool = False,
        vad_onnx_path: str | Path | None = None,
        single_thread: bool = True,
        local_files_only: bool = True,
        max_symbols_per_step: int = 10,
        duration_temperature: float = 1.0,
        top_k: int | None = None,
        encoder_sess: Any = None,
        decoder_sess: Any = None,
        lm_scorer: Any = None,
        vad: Any = None,
    ):
        if beam_size < 1:
            raise ValueError(f"beam_size must be >= 1, got {beam_size}")
        resolved_dir = _resolve_onnx_model_dir(model_dir, subfolder=subfolder, local_files_only=local_files_only)
        self.model_dir = resolved_dir

        cfg_path = resolved_dir / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        self.config = cfg

        vocab_path = resolved_dir / "vocab.txt"
        self.pieces, self.blank_token_id = _load_vocab_txt(
            vocab_path,
            blank_token_id_cfg=cfg.get("blank_token_id"),
        )
        self.vocab_size = int(cfg.get("vocab_size", len(self.pieces)))
        self.durations = [int(d) for d in cfg.get("durations", [0, 1, 2, 3, 4])]

        self.target_sr = int(cfg.get("sample_rate", 16000))
        self.features_size = int(cfg.get("features_size", 128))
        self.n_fft = int(cfg.get("n_fft", 512))
        self.window_size_sec = float(cfg.get("window_size", 0.025))
        self.window_stride_sec = float(cfg.get("window_stride", 0.01))
        self.preemph = float(cfg.get("preemph", 0.97))
        self.normalize = str(cfg.get("normalize", "per_feature"))
        self.pad_to = int(cfg.get("pad_to", 16))
        self.log_zero_guard_value = float(cfg.get("log_zero_guard_value", 2.0**-24))
        self._mel_fb = build_slaney_mel_filterbank(
            sample_rate=self.target_sr,
            n_fft=self.n_fft,
            n_mels=self.features_size,
        )

        self.beam_size = int(beam_size)
        self.lm_alpha = float(lm_alpha)
        self.lm_beta = float(lm_beta)
        self.max_symbols_per_step = int(max_symbols_per_step)
        self.duration_temperature = float(duration_temperature)
        self.top_k = int(top_k) if top_k is not None else min(max(self.beam_size * 2, 8), max(1, self.vocab_size - 1))

        if encoder_sess is not None:
            self.encoder_sess = encoder_sess
        else:
            enc_file = self._pick_model_file(resolved_dir, ("encoder-model.int8.onnx", "encoder-model.onnx"), "encoder-model*.onnx")
            self.encoder_sess = _create_ort_session(enc_file, single_thread=single_thread)

        if decoder_sess is not None:
            self.decoder_sess = decoder_sess
        else:
            dec_file = self._pick_model_file(
                resolved_dir,
                ("decoder_joint-model.onnx", "decoder_joint-model.int8.onnx"),
                "decoder_joint-model*.onnx",
            )
            self.decoder_sess = _create_ort_session(dec_file, single_thread=single_thread)

        dec_inputs = {inp.name: inp for inp in self.decoder_sess.get_inputs()}
        tgt_meta = dec_inputs.get("targets")
        tlen_meta = dec_inputs.get("target_length")
        s1_meta = dec_inputs.get("input_states_1")
        self._target_dtype = np.int32 if (tgt_meta is not None and "int32" in str(tgt_meta.type)) else np.int64
        self._tlen_dtype = np.int32 if (tlen_meta is not None and "int32" in str(tlen_meta.type)) else np.int64

        if s1_meta is not None and len(getattr(s1_meta, "shape", [])) == 3:
            layers_dim = s1_meta.shape[0] if isinstance(s1_meta.shape[0], int) and s1_meta.shape[0] > 0 else 2
            hidden_dim = s1_meta.shape[2] if isinstance(s1_meta.shape[2], int) and s1_meta.shape[2] > 0 else 640
            self._state_shape = (int(layers_dim), 1, int(hidden_dim))
        else:
            self._state_shape = (2, 1, 640)

        self.lm_scorer = lm_scorer
        if lm_path is not None and self.lm_scorer is None:
            from fongbe.boosting.kenlm_builder import TokenKenLMScorer

            self.lm_scorer = TokenKenLMScorer(lm_path)

        self.vad = vad
        if use_vad and self.vad is None:
            if vad_onnx_path is None:
                raise ValueError("vad_onnx_path is required when use_vad=True with PyTorch-free ONNX inference.")
            self.vad = _PureNumpyOnnxSileroVAD(vad_onnx_path, single_thread=single_thread)

    @staticmethod
    def _pick_model_file(directory: Path, preferred: tuple[str, ...], glob_pat: str) -> Path:
        for name in preferred:
            cand = directory / name
            if cand.is_file():
                return cand
        matches = sorted(directory.glob(glob_pat))
        if matches:
            return matches[0]
        raise FileNotFoundError(f"Could not find {glob_pat} in ONNX directory '{directory}'.")

    def _run_decoder_joint(
        self,
        enc_frame: np.ndarray,
        token_id: int,
        h: np.ndarray,
        c: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        outputs = self.decoder_sess.run(
            None,
            {
                "encoder_outputs": enc_frame,
                "targets": np.array([[int(token_id)]], dtype=self._target_dtype),
                "target_length": np.array([1], dtype=self._tlen_dtype),
                "input_states_1": h,
                "input_states_2": c,
            },
        )
        raw_logits = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        next_h = np.asarray(outputs[2], dtype=np.float32)
        next_c = np.asarray(outputs[3], dtype=np.float32)
        return raw_logits, next_h, next_c

    def _decode_greedy(self, enc_out: np.ndarray, t_valid: int) -> str:
        # enc_out shape: (1, D_enc, T_enc)
        h = np.zeros(self._state_shape, dtype=np.float32)
        c = np.zeros(self._state_shape, dtype=np.float32)
        last_token = self.blank_token_id
        emitted: list[int] = []

        t = 0
        syms = 0
        max_steps = t_valid * self.max_symbols_per_step + self.max_symbols_per_step
        steps = 0

        while t < t_valid and steps < max_steps:
            steps += 1
            enc_frame = enc_out[:, :, t : t + 1]
            logits, next_h, next_c = self._run_decoder_joint(enc_frame, last_token, h, c)
            tok = int(np.argmax(logits[: self.vocab_size]))
            dur_idx = int(np.argmax(logits[self.vocab_size :]))
            dur = self.durations[dur_idx] if dur_idx < len(self.durations) else dur_idx

            if tok == self.blank_token_id:
                t += max(1, dur)
                syms = 0
            else:
                emitted.append(tok)
                last_token = tok
                h, c = next_h, next_c
                if dur == 0:
                    syms += 1
                    if syms >= self.max_symbols_per_step:
                        t += 1
                        syms = 0
                else:
                    t += dur
                    syms = 0

        return _decode_sp_pieces(emitted, self.pieces, self.blank_token_id)

    def _decode_beam(self, enc_out: np.ndarray, t_valid: int) -> str:
        init_h = np.zeros(self._state_shape, dtype=np.float32)
        init_c = np.zeros(self._state_shape, dtype=np.float32)
        init_lm = self.lm_scorer.initial_state() if self.lm_scorer is not None else None
        # Tuple hyp: (tokens, score, last_token, h, c, lm_state, syms_at_frame)
        init_hyp = ((), 0.0, self.blank_token_id, init_h, init_c, init_lm, 0)

        hyps_by_time: dict[int, list[tuple]] = {0: [init_hyp]}
        completed: dict[tuple[int, ...], tuple] = {}

        def _recombine_and_prune(cands: list[tuple], limit: int) -> list[tuple]:
            merged: dict[tuple[int, ...], tuple] = {}
            best_raw: dict[tuple[int, ...], float] = {}
            for hyp in cands:
                pfx, sc = hyp[0], hyp[1]
                if pfx not in merged:
                    merged[pfx] = hyp
                    best_raw[pfx] = sc
                else:
                    prev = merged[pfx]
                    comb = _logaddexp(prev[1], sc)
                    if sc > best_raw[pfx]:
                        best_raw[pfx] = sc
                        merged[pfx] = (pfx, comb, hyp[2], hyp[3], hyp[4], hyp[5], hyp[6])
                    else:
                        merged[pfx] = (pfx, comb, prev[2], prev[3], prev[4], prev[5], prev[6])
            return sorted(merged.values(), key=lambda x: x[1], reverse=True)[:limit]

        for t in range(t_valid):
            frontier = hyps_by_time.pop(t, [])
            if not frontier:
                continue
            enc_frame = enc_out[:, :, t : t + 1]

            for _inner in range(self.max_symbols_per_step + 1):
                if not frontier:
                    break
                same_frame: list[tuple] = []
                future: dict[int, list[tuple]] = {}

                for tokens, score, last_tok, h, c, lm_state, syms in frontier:
                    logits, next_h, next_c = self._run_decoder_joint(enc_frame, last_tok, h, c)
                    tok_lps = _log_softmax_1d(logits[: self.vocab_size])
                    dur_lps = _log_softmax_1d(logits[self.vocab_size :] / self.duration_temperature)

                    best_dur_idx = int(np.argmax(dur_lps))
                    best_dur_lp = float(dur_lps[best_dur_idx])
                    best_dur = self.durations[best_dur_idx] if best_dur_idx < len(self.durations) else best_dur_idx

                    blank_next_t = t + max(1, best_dur)
                    blank_sc = score + float(tok_lps[self.blank_token_id]) + best_dur_lp
                    future.setdefault(blank_next_t, []).append(
                        (tokens, blank_sc, last_tok, h, c, lm_state, 0)
                    )

                    masked = tok_lps.copy()
                    masked[self.blank_token_id] = -float("inf")
                    k = min(self.top_k, max(1, self.vocab_size - 1))
                    top_idx = np.argpartition(masked, -k)[-k:]

                    for tok_id_np in top_idx:
                        tok_id = int(tok_id_np)
                        val = float(masked[tok_id])
                        if tok_id == self.blank_token_id or not math.isfinite(val):
                            continue

                        if self.lm_scorer is not None and tok_id < len(self.pieces):
                            lm_delta, next_lm_state = self.lm_scorer.score_piece(lm_state, self.pieces[tok_id])
                        else:
                            lm_delta, next_lm_state = 0.0, None

                        cand_sc = score + val + best_dur_lp + self.lm_alpha * lm_delta + self.lm_beta
                        new_tokens = tokens + (tok_id,)
                        if best_dur == 0:
                            nsyms = syms + 1
                            if nsyms >= self.max_symbols_per_step:
                                future.setdefault(t + 1, []).append(
                                    (new_tokens, cand_sc, tok_id, next_h, next_c, next_lm_state, 0)
                                )
                            else:
                                same_frame.append(
                                    (new_tokens, cand_sc, tok_id, next_h, next_c, next_lm_state, nsyms)
                                )
                        else:
                            future.setdefault(t + best_dur, []).append(
                                (new_tokens, cand_sc, tok_id, next_h, next_c, next_lm_state, 0)
                            )

                for nt, cands in future.items():
                    if nt < t_valid:
                        hyps_by_time[nt] = _recombine_and_prune(hyps_by_time.get(nt, []) + cands, self.beam_size)
                    else:
                        for hyp in cands:
                            pfx, sc = hyp[0], hyp[1]
                            if pfx in completed:
                                prev = completed[pfx]
                                comb = _logaddexp(prev[1], sc)
                                if sc > prev[1]:
                                    completed[pfx] = (pfx, comb, hyp[2], hyp[3], hyp[4], hyp[5], hyp[6])
                                else:
                                    completed[pfx] = (pfx, comb, prev[2], prev[3], prev[4], prev[5], prev[6])
                            else:
                                completed[pfx] = hyp

                frontier = _recombine_and_prune(same_frame, self.beam_size) if same_frame else []

        if not completed:
            return ""

        best_hyp = None
        best_final = -float("inf")
        for hyp in completed.values():
            final_sc = hyp[1]
            if self.lm_scorer is not None:
                final_sc += self.lm_alpha * self.lm_scorer.score_eos(hyp[5])
            if final_sc > best_final:
                best_final = final_sc
                best_hyp = hyp

        assert best_hyp is not None
        return _decode_sp_pieces(best_hyp[0], self.pieces, self.blank_token_id)

    def _transcribe_single_chunk(self, wav: np.ndarray, sr: int) -> str:
        feats, length = extract_nemo_mel_features(
            wav,
            sample_rate=int(sr),
            target_sr=self.target_sr,
            n_mels=self.features_size,
            n_fft=self.n_fft,
            window_size_sec=self.window_size_sec,
            window_stride_sec=self.window_stride_sec,
            preemph=self.preemph,
            normalize=self.normalize,
            pad_to=self.pad_to,
            log_zero_guard_value=self.log_zero_guard_value,
            mel_fb=self._mel_fb,
        )
        if feats.shape[2] <= 0 or int(length[0]) <= 0:
            return ""
        enc_out, enc_len = self.encoder_sess.run(None, {"audio_signal": feats, "length": length})
        enc_out_arr = np.asarray(enc_out, dtype=np.float32)
        t_valid = max(0, min(int(np.asarray(enc_len).reshape(-1)[0]), int(enc_out_arr.shape[2])))
        if t_valid <= 0:
            return ""
        if self.beam_size == 1 and self.lm_scorer is None:
            return self._decode_greedy(enc_out_arr, t_valid)
        return self._decode_beam(enc_out_arr, t_valid)

    def transcribe_waveform(self, wav: np.ndarray, sr: int = 16000) -> str:
        """Transcribe a single mono/stereo audio array purely via NumPy + ONNX Runtime."""
        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1).astype(np.float32, copy=False)
        if arr.size == 0:
            return ""

        if self.vad is not None:
            if int(sr) != self.target_sr:
                g = math.gcd(int(sr), self.target_sr)
                arr = resample_poly(arr, up=self.target_sr // g, down=int(sr) // g).astype(np.float32, copy=False)
                sr = self.target_sr
            chunks = self.vad.extract_speech_chunks(arr, sample_rate=self.target_sr)
            if not chunks:
                return ""
            parts = [self._transcribe_single_chunk(chunk, self.target_sr) for chunk in chunks]
            return " ".join(p.strip() for p in parts if p and p.strip()).strip()

        return self._transcribe_single_chunk(arr, int(sr)).strip()
