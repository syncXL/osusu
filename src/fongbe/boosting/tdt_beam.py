from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from fongbe.boosting.kenlm_builder import TokenKenLMScorer


def _logaddexp(a: float, b: float) -> float:
    if a == -float("inf"):
        return b
    if b == -float("inf"):
        return a
    m = max(a, b)
    return m + math.log1p(math.exp(-abs(a - b)))


@dataclass
class _BeamHyp:
    tokens: tuple[int, ...]
    score: float
    dec_out: torch.Tensor
    h: torch.Tensor
    c: torch.Tensor
    lm_state: Any
    syms_at_frame: int = 0


def _build_token_piece_table(tokenizer: Any, vocab_size: int) -> list[str]:
    pieces: list[str] = []
    for idx in range(vocab_size):
        piece: str | None = None
        if hasattr(tokenizer, "convert_ids_to_tokens"):
            piece = tokenizer.convert_ids_to_tokens(idx)
        elif hasattr(tokenizer, "id_to_piece"):
            piece = tokenizer.id_to_piece(idx)
        if piece is None:
            piece = tokenizer.decode([idx], skip_special_tokens=False)
        pieces.append(str(piece))
    return pieces


class TDTBeamSearchDecoder:
    """Pure-PyTorch Token-and-Duration Transducer (TDT) decoder with optional KenLM shallow fusion.

    Runs directly on Hugging Face ``ParakeetForTDT`` / ``AutoModelForTDT`` (including TorchAO
    INT8 quantized CPU models) without NeMo or Triton dependencies.
    """

    def __init__(
        self,
        model: Any,
        processor: Any,
        *,
        beam_size: int = 4,
        lm_scorer: TokenKenLMScorer | None = None,
        lm_alpha: float = 0.3,
        lm_beta: float = 0.0,
        max_symbols_per_step: int = 10,
        duration_temperature: float = 1.0,
        top_k: int | None = None,
    ):
        if beam_size < 1:
            raise ValueError(f"beam_size must be >= 1, got {beam_size}.")
        if max_symbols_per_step < 1:
            raise ValueError(f"max_symbols_per_step must be >= 1, got {max_symbols_per_step}.")
        if duration_temperature <= 0:
            raise ValueError(f"duration_temperature must be > 0, got {duration_temperature}.")

        self.model = model
        self.processor = processor
        self.beam_size = int(beam_size)
        self.lm_scorer = lm_scorer
        self.lm_alpha = float(lm_alpha)
        self.lm_beta = float(lm_beta)
        self.max_symbols_per_step = int(max_symbols_per_step)
        self.duration_temperature = float(duration_temperature)

        self.vocab_size = int(model.config.vocab_size)
        self.blank_token_id = int(model.config.blank_token_id)
        self.sos_token_id = int(getattr(model.config, "decoder_start_token_id", self.blank_token_id))
        self.durations = [int(d) for d in getattr(model.config, "durations", [0, 1, 2, 3, 4])]
        self.top_k = int(top_k) if top_k is not None else min(max(self.beam_size * 2, 8), max(1, self.vocab_size - 1))
        self._pieces = _build_token_piece_table(processor.tokenizer, self.vocab_size)

    def _device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def _model_input_dtype(self) -> torch.dtype:
        for param in self.model.parameters():
            if param.is_floating_point():
                return param.dtype
        return torch.float32

    def _decoder_step(
        self,
        token_id: int,
        h: torch.Tensor | None,
        c: torch.Tensor | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tok_tensor = torch.tensor([[int(token_id)]], dtype=torch.long, device=device)
        emb = self.model.decoder.embedding(tok_tensor)
        if h is None or c is None:
            num_layers = int(getattr(self.model.config, "num_decoder_layers", 1))
            hidden_size = int(getattr(self.model.config, "decoder_hidden_size", emb.shape[-1]))
            h = torch.zeros(num_layers, 1, hidden_size, device=device, dtype=emb.dtype)
            c = torch.zeros(num_layers, 1, hidden_size, device=device, dtype=emb.dtype)
        lstm_out, (next_h, next_c) = self.model.decoder.lstm(emb, (h, c))
        dec_out = self.model.decoder.decoder_projector(lstm_out)
        return dec_out, next_h, next_c

    def _joint_logits(self, enc_frame: torch.Tensor, dec_out: torch.Tensor) -> torch.Tensor:
        # enc_frame: (D,) -> (1, 1, 1, D); dec_out: (1, 1, D_dec) -> (1, 1, 1, D_dec)
        logits = self.model.joint(
            encoder_hidden_states=enc_frame.view(1, 1, 1, -1),
            decoder_hidden_states=dec_out[:, None, :, :],
        )
        return logits.reshape(-1)

    @torch.no_grad()
    def _encode_features(
        self,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        if input_features.numel() == 0 or input_features.shape[1] <= 0:
            return torch.empty((0, 0), device=input_features.device), 0
        target_dtype = self._model_input_dtype()
        if input_features.is_floating_point() and input_features.dtype != target_dtype:
            input_features = input_features.to(dtype=target_dtype)
        try:
            enc_out = self.model.get_audio_features(
                input_features=input_features,
                attention_mask=attention_mask,
                output_attention_mask=True,
            )
        except TypeError:
            enc_out = self.model.get_audio_features(
                input_features=input_features,
                attention_mask=attention_mask,
            )
        enc_proj = enc_out.pooler_output
        if enc_proj.shape[1] <= 0:
            return torch.empty((0, 0), device=enc_proj.device), 0
        if getattr(enc_out, "attention_mask", None) is not None:
            t_valid = int(enc_out.attention_mask[0].sum().item())
        else:
            t_valid = int(enc_proj.shape[1])
        return enc_proj[0], max(0, min(t_valid, int(enc_proj.shape[1])))

    def _decode_greedy_fast(self, enc_proj: torch.Tensor, t_valid: int) -> str:
        device = enc_proj.device
        dec_out, h, c = self._decoder_step(self.sos_token_id, None, None, device)
        emitted: list[int] = []
        t = 0
        syms = 0
        max_steps = t_valid * self.max_symbols_per_step + self.max_symbols_per_step
        steps = 0

        while t < t_valid and steps < max_steps:
            steps += 1
            logits = self._joint_logits(enc_proj[t], dec_out)
            tok = int(logits[: self.vocab_size].argmax().item())
            dur_idx = int(logits[self.vocab_size :].argmax().item())
            dur = self.durations[dur_idx] if dur_idx < len(self.durations) else dur_idx

            if tok == self.blank_token_id:
                t += max(1, dur)
                syms = 0
            else:
                emitted.append(tok)
                dec_out, h, c = self._decoder_step(tok, h, c, device)
                if dur == 0:
                    syms += 1
                    if syms >= self.max_symbols_per_step:
                        t += 1
                        syms = 0
                else:
                    t += dur
                    syms = 0

        return str(self.processor.tokenizer.decode(emitted, skip_special_tokens=True))

    def _decode_beam(self, enc_proj: torch.Tensor, t_valid: int) -> str:
        device = enc_proj.device
        init_dec, init_h, init_c = self._decoder_step(self.sos_token_id, None, None, device)
        init_lm = self.lm_scorer.initial_state() if self.lm_scorer is not None else None
        init_hyp = _BeamHyp(
            tokens=(),
            score=0.0,
            dec_out=init_dec,
            h=init_h,
            c=init_c,
            lm_state=init_lm,
            syms_at_frame=0,
        )

        # Time-synchronous buckets: frame index -> {prefix_tuple: best/recombined candidate}
        hyps_by_time: dict[int, list[_BeamHyp]] = {0: [init_hyp]}
        completed: dict[tuple[int, ...], _BeamHyp] = {}

        # Candidate entry before running decoder LSTM for pruned survivors:
        # (score, tokens, next_t, emitted_tok_or_None, parent_hyp, new_lm_state, next_syms)
        def _recombine_and_prune(
            candidates: list[tuple[float, tuple[int, ...], int, int | None, _BeamHyp, Any, int]],
            limit: int,
        ) -> list[_BeamHyp]:
            merged: dict[tuple[int, ...], tuple[float, int | None, _BeamHyp, Any, int]] = {}
            best_raw: dict[tuple[int, ...], float] = {}
            for sc, pfx, _nt, tok, parent, lms, nsyms in candidates:
                if pfx not in merged:
                    merged[pfx] = (sc, tok, parent, lms, nsyms)
                    best_raw[pfx] = sc
                else:
                    old_sc, old_tok, old_par, old_lms, old_nsyms = merged[pfx]
                    combined = _logaddexp(old_sc, sc)
                    if sc > best_raw[pfx]:
                        best_raw[pfx] = sc
                        merged[pfx] = (combined, tok, parent, lms, nsyms)
                    else:
                        merged[pfx] = (combined, old_tok, old_par, old_lms, old_nsyms)

            ranked = sorted(
                ((info[0], pfx, info[1], info[2], info[3], info[4]) for pfx, info in merged.items()),
                key=lambda x: x[0],
                reverse=True,
            )[:limit]

            out: list[_BeamHyp] = []
            for total_sc, pfx, tok, parent, lms, nsyms in ranked:
                if tok is None:
                    dec_o, nh, nc = parent.dec_out, parent.h, parent.c
                else:
                    dec_o, nh, nc = self._decoder_step(tok, parent.h, parent.c, device)
                out.append(
                    _BeamHyp(
                        tokens=pfx,
                        score=total_sc,
                        dec_out=dec_o,
                        h=nh,
                        c=nc,
                        lm_state=lms,
                        syms_at_frame=nsyms,
                    )
                )
            return out

        def _merge_future(
            bucket_idx: int,
            cands: list[tuple[float, tuple[int, ...], int, int | None, _BeamHyp, Any, int]],
        ) -> None:
            existing_as_cands: list[tuple[float, tuple[int, ...], int, int | None, _BeamHyp, Any, int]] = []
            if bucket_idx < t_valid:
                for h_item in hyps_by_time.get(bucket_idx, []):
                    existing_as_cands.append(
                        (h_item.score, h_item.tokens, bucket_idx, None, h_item, h_item.lm_state, h_item.syms_at_frame)
                    )
                hyps_by_time[bucket_idx] = _recombine_and_prune(existing_as_cands + cands, self.beam_size)
            else:
                for sc, pfx, _nt, _tok, parent, lms, nsyms in cands:
                    if pfx in completed:
                        prev = completed[pfx]
                        comb = _logaddexp(prev.score, sc)
                        if sc > prev.score:
                            completed[pfx] = _BeamHyp(pfx, comb, parent.dec_out, parent.h, parent.c, lms, nsyms)
                        else:
                            completed[pfx].score = comb
                    else:
                        completed[pfx] = _BeamHyp(pfx, sc, parent.dec_out, parent.h, parent.c, lms, nsyms)

        for t in range(t_valid):
            frontier = hyps_by_time.pop(t, [])
            if not frontier:
                continue

            for _inner in range(self.max_symbols_per_step + 1):
                if not frontier:
                    break
                same_frame_cands: list[tuple[float, tuple[int, ...], int, int | None, _BeamHyp, Any, int]] = []
                future_by_next_t: dict[int, list[tuple[float, tuple[int, ...], int, int | None, _BeamHyp, Any, int]]] = {}

                for hyp in frontier:
                    logits = self._joint_logits(enc_proj[t], hyp.dec_out).float()
                    tok_lps = F.log_softmax(logits[: self.vocab_size], dim=-1)
                    dur_lps = F.log_softmax(logits[self.vocab_size :] / self.duration_temperature, dim=-1)

                    best_dur_idx = int(dur_lps.argmax().item())
                    best_dur_lp = float(dur_lps[best_dur_idx].item())
                    best_dur = self.durations[best_dur_idx] if best_dur_idx < len(self.durations) else best_dur_idx

                    # 1. Blank transition: always advance by at least 1 frame to prevent infinite loop on dur=0
                    blank_step = max(1, best_dur)
                    blank_next_t = t + blank_step
                    blank_sc = hyp.score + float(tok_lps[self.blank_token_id].item()) + best_dur_lp
                    future_by_next_t.setdefault(blank_next_t, []).append(
                        (blank_sc, hyp.tokens, blank_next_t, None, hyp, hyp.lm_state, 0)
                    )

                    # 2. Non-blank top-K transitions
                    # Mask blank so top-K strictly picks non-blank vocabulary pieces
                    masked_lps = tok_lps.clone()
                    masked_lps[self.blank_token_id] = -float("inf")
                    k = min(self.top_k, max(1, self.vocab_size - 1))
                    top_vals, top_ids = torch.topk(masked_lps, k=k)

                    for val_t, id_t in zip(top_vals.tolist(), top_ids.tolist()):
                        if not math.isfinite(val_t):
                            continue
                        tok_id = int(id_t)
                        if tok_id == self.blank_token_id:
                            continue

                        if self.lm_scorer is not None:
                            lm_delta, next_lm_state = self.lm_scorer.score_piece(hyp.lm_state, self._pieces[tok_id])
                        else:
                            lm_delta, next_lm_state = 0.0, None

                        cand_score = hyp.score + float(val_t) + best_dur_lp + self.lm_alpha * lm_delta + self.lm_beta
                        new_tokens = hyp.tokens + (tok_id,)

                        if best_dur == 0:
                            next_syms = hyp.syms_at_frame + 1
                            if next_syms >= self.max_symbols_per_step:
                                forced_t = t + 1
                                future_by_next_t.setdefault(forced_t, []).append(
                                    (cand_score, new_tokens, forced_t, tok_id, hyp, next_lm_state, 0)
                                )
                            else:
                                same_frame_cands.append(
                                    (cand_score, new_tokens, t, tok_id, hyp, next_lm_state, next_syms)
                                )
                        else:
                            next_t = t + best_dur
                            future_by_next_t.setdefault(next_t, []).append(
                                (cand_score, new_tokens, next_t, tok_id, hyp, next_lm_state, 0)
                            )

                for next_t_val, cands in future_by_next_t.items():
                    _merge_future(next_t_val, cands)

                frontier = _recombine_and_prune(same_frame_cands, self.beam_size) if same_frame_cands else []

        if not completed:
            return ""

        best_hyp: _BeamHyp | None = None
        best_final_score = -float("inf")
        for hyp in completed.values():
            final_sc = hyp.score
            if self.lm_scorer is not None:
                final_sc += self.lm_alpha * self.lm_scorer.score_eos(hyp.lm_state)
            if final_sc > best_final_score:
                best_final_score = final_sc
                best_hyp = hyp

        assert best_hyp is not None
        return str(self.processor.tokenizer.decode(list(best_hyp.tokens), skip_special_tokens=True))

    @torch.no_grad()
    def decode_features(
        self,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> str:
        """Decode a single preprocessed utterance tensor `(1, frames, mel_bins)`."""
        enc_proj, t_valid = self._encode_features(input_features, attention_mask)
        if t_valid <= 0:
            return ""
        if self.beam_size == 1 and self.lm_scorer is None:
            return self._decode_greedy_fast(enc_proj, t_valid)
        return self._decode_beam(enc_proj, t_valid)

    @torch.no_grad()
    def transcribe_waveform(self, waveform: np.ndarray, sample_rate: int = 16000) -> str:
        """Decode a 1D float32 numpy waveform into a string transcript."""
        arr = np.asarray(waveform, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1).astype(np.float32, copy=False)
        if arr.size == 0:
            return ""
        dev = self._device()
        inputs = self.processor([arr], sampling_rate=int(sample_rate), return_tensors="pt", padding=True)
        input_features = inputs["input_features"].to(dev)
        attention_mask = inputs["attention_mask"].to(dev) if "attention_mask" in inputs else None
        return self.decode_features(input_features, attention_mask)


def sweep_lm_hyperparams(
    model: Any,
    processor: Any,
    val_samples: Sequence[dict[str, Any]],
    lm_path: str | Path | None,
    *,
    beam_sizes: Sequence[int] = (1, 2, 4),
    alphas: Sequence[float] = (0.0, 0.2, 0.35, 0.5),
    betas: Sequence[float] = (0.0, 0.2),
    max_samples: int | None = None,
    target_key: str = "syllables",
    sample_rate: int = 16000,
    lm_scorer: TokenKenLMScorer | None = None,
) -> dict[str, Any]:
    """Grid-search ``(beam_size, lm_alpha, lm_beta)`` on validation samples using official Zindi + WER metrics."""
    from fongbe.evaluation.metrics import compute_all_metrics

    samples = list(val_samples[:max_samples] if max_samples is not None else val_samples)
    if not samples:
        raise ValueError("val_samples must contain at least one validation utterance.")

    scorer = lm_scorer
    if scorer is None and lm_path is not None:
        scorer = TokenKenLMScorer(lm_path)

    refs = [str(s.get(target_key, s.get("text", s.get("transcription", "")))) for s in samples]
    results: list[dict[str, Any]] = []

    for b_size in beam_sizes:
        alpha_seq = [0.0] if int(b_size) == 1 and scorer is None else list(alphas)
        beta_seq = [0.0] if int(b_size) == 1 and scorer is None else list(betas)
        for alpha in alpha_seq:
            for beta in beta_seq:
                active_scorer = scorer if (float(alpha) > 0.0 and scorer is not None) else None
                decoder = TDTBeamSearchDecoder(
                    model,
                    processor,
                    beam_size=int(b_size),
                    lm_scorer=active_scorer,
                    lm_alpha=float(alpha),
                    lm_beta=float(beta),
                )
                t0 = time.perf_counter()
                preds: list[str] = []
                for sample in samples:
                    wav = sample.get("array")
                    if wav is None and isinstance(sample.get("audio"), dict):
                        wav = sample["audio"].get("array")
                    sr = int(sample.get("sampling_rate", sample_rate))
                    preds.append(decoder.transcribe_waveform(np.asarray(wav, dtype=np.float32), sample_rate=sr))
                elapsed_sec = time.perf_counter() - t0
                metrics = compute_all_metrics(refs, preds)
                results.append(
                    {
                        "beam_size": int(b_size),
                        "lm_alpha": float(alpha),
                        "lm_beta": float(beta),
                        "zindi_w_wer": float(metrics["zindi_w_wer"]),
                        "wer": float(metrics["wer"]),
                        "cer": float(metrics["cer"]),
                        "tone_error_rate": float(metrics["tone_error_rate"]),
                        "elapsed_sec": float(elapsed_sec),
                        "num_samples": len(samples),
                    }
                )

    best = min(results, key=lambda r: (r["zindi_w_wer"], r["wer"], r["elapsed_sec"]))
    return {"best": best, "results": results}
