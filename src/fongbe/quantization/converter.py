from __future__ import annotations

import os
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import sentencepiece as spm
import torch
import yaml
from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import Unigram
from transformers import (
    AutoModelForTDT,
    AutoProcessor,
    ParakeetFeatureExtractor,
    ParakeetForTDT,
    ParakeetProcessor,
    ParakeetTDTConfig,
    ParakeetTokenizer,
)


def build_parakeet_processor_from_spm(
    spm_model_path: str | Path,
    *,
    feature_size: int = 80,
    sampling_rate: int = 16000,
    hop_length: int = 160,
    win_length: int = 400,
    n_fft: int = 512,
    preemphasis: float = 0.97,
    blank_token: str = "<blank>",
) -> tuple[ParakeetProcessor, int]:
    """Build a Hugging Face ParakeetProcessor directly from a SentencePiece `.model` file.

    Returns `(processor, base_vocab_size)` where `blank_token_id = pad_token_id = base_vocab_size`
    and `len(processor.tokenizer) == base_vocab_size + 1`.
    """
    sp = spm.SentencePieceProcessor(model_file=str(spm_model_path))
    base_vocab_size = sp.get_piece_size()
    vocab = [(sp.id_to_piece(i), float(sp.get_score(i))) for i in range(base_vocab_size)]
    unk_id = sp.unk_id()
    unk_token = sp.id_to_piece(unk_id) if 0 <= unk_id < base_vocab_size else "<unk>"

    fast_tok = Tokenizer(Unigram(vocab, unk_id=max(0, unk_id)))
    fast_tok.normalizer = normalizers.Sequence([normalizers.Replace(" ", "▁")])
    fast_tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    fast_tok.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always")

    hf_tokenizer = ParakeetTokenizer(tokenizer_object=fast_tok, unk_token=unk_token)
    hf_tokenizer.add_special_tokens(
        {
            "pad_token": blank_token,
            "additional_special_tokens": [blank_token],
        }
    )

    feature_extractor = ParakeetFeatureExtractor(
        feature_size=feature_size,
        sampling_rate=sampling_rate,
        hop_length=hop_length,
        win_length=win_length,
        n_fft=n_fft,
        preemphasis=preemphasis,
    )
    processor = ParakeetProcessor(
        feature_extractor=feature_extractor,
        tokenizer=hf_tokenizer,
        blank_token=blank_token,
        decoder_type="tdt",
    )
    return processor, base_vocab_size


def build_parakeet_tdt_config_from_nemo(
    nemo_cfg: dict[str, Any],
    base_vocab_size: int,
) -> ParakeetTDTConfig:
    """Build a ParakeetTDTConfig matching a NeMo FastConformer-TDT config."""
    enc_cfg = nemo_cfg.get("encoder", {})
    dec_cfg = nemo_cfg.get("decoder", {})
    prednet_cfg = dec_cfg.get("prednet", {})
    joint_cfg = nemo_cfg.get("joint", {})
    jointnet_cfg = joint_cfg.get("jointnet", {})
    pre_cfg = nemo_cfg.get("preprocessor", {})
    defaults_cfg = nemo_cfg.get("model_defaults", {})

    d_model = int(enc_cfg.get("d_model", 1024))
    ff_mult = int(enc_cfg.get("ff_expansion_factor", 4))
    durations = list(defaults_cfg.get("tdt_durations", [0, 1, 2, 3, 4]))

    encoder_config = {
        "hidden_size": d_model,
        "num_hidden_layers": int(enc_cfg.get("n_layers", 24)),
        "num_attention_heads": int(enc_cfg.get("n_heads", 8)),
        "intermediate_size": d_model * ff_mult,
        "hidden_act": "silu",
        "attention_bias": bool(enc_cfg.get("use_bias", True)),
        "convolution_bias": bool(enc_cfg.get("use_bias", True)),
        "conv_kernel_size": int(enc_cfg.get("conv_kernel_size", 9)),
        "subsampling_factor": int(enc_cfg.get("subsampling_factor", 8)),
        "subsampling_conv_channels": int(enc_cfg.get("subsampling_conv_channels", 256)),
        "num_mel_bins": int(pre_cfg.get("features", 80)),
        "max_position_embeddings": int(enc_cfg.get("pos_emb_max_len", 5000)),
        "scale_input": bool(enc_cfg.get("xscaling", True)),
    }

    # In HF ParakeetTDTConfig, vocab_size includes the appended <blank> token at index base_vocab_size,
    # and joint.head outputs vocab_size + len(durations) logits.
    return ParakeetTDTConfig(
        vocab_size=base_vocab_size + 1,
        blank_token_id=base_vocab_size,
        pad_token_id=base_vocab_size,
        decoder_start_token_id=base_vocab_size,
        decoder_hidden_size=int(prednet_cfg.get("pred_hidden", 640)),
        num_decoder_layers=int(prednet_cfg.get("pred_rnn_layers", 2)),
        hidden_act=str(jointnet_cfg.get("activation", "relu")),
        durations=durations,
        encoder_config=encoder_config,
    )


def _strip_wrapper_prefixes(key: str) -> str:
    """Strip DDP, Lightning `model.`, and activation-checkpointing prefixes from state_dict keys."""
    clean = key.replace("_checkpoint_wrapped_module.", "")
    if clean.startswith("module."):
        clean = clean[len("module.") :]
    if clean.startswith("model."):
        clean = clean[len("model.") :]
    return clean


def convert_nemo_state_dict_to_hf(nemo_state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map NeMo EncDecRNNTBPEModel / Lightning `.ckpt` state_dict keys to HF ParakeetForTDT keys."""
    hf_sd: dict[str, torch.Tensor] = {}

    normalized_sd = {_strip_wrapper_prefixes(k): v for k, v in nemo_state_dict.items()}

    joint_net_indices: list[int] = []
    for k in normalized_sd:
        if k.startswith("joint.joint_net.") and k.endswith(".weight"):
            parts = k.split(".")
            if len(parts) == 4 and parts[2].isdigit():
                joint_net_indices.append(int(parts[2]))
    joint_head_idx = max(joint_net_indices) if joint_net_indices else 1
    joint_head_prefix = f"joint.joint_net.{joint_head_idx}."

    attn_renames = (
        (".self_attn.linear_q.", ".self_attn.q_proj."),
        (".self_attn.linear_k.", ".self_attn.k_proj."),
        (".self_attn.linear_v.", ".self_attn.v_proj."),
        (".self_attn.linear_out.", ".self_attn.o_proj."),
        (".self_attn.linear_pos.", ".self_attn.relative_k_proj."),
        (".self_attn.pos_bias_u", ".self_attn.bias_u"),
        (".self_attn.pos_bias_v", ".self_attn.bias_v"),
        (".conv.batch_norm.", ".conv.norm."),
    )

    for key, tensor in normalized_sd.items():
        if key.startswith("preprocessor.") or key.startswith("spec_augmentation."):
            continue
        if key.startswith("encoder.pre_encode.conv."):
            suffix = key[len("encoder.pre_encode.conv.") :]
            hf_sd[f"encoder.subsampling.layers.{suffix}"] = tensor
        elif key.startswith("encoder.pre_encode.out."):
            suffix = key[len("encoder.pre_encode.out.") :]
            hf_sd[f"encoder.subsampling.linear.{suffix}"] = tensor
        elif key.startswith("encoder.layers."):
            mapped = key
            for src, dst in attn_renames:
                if src in mapped:
                    mapped = mapped.replace(src, dst, 1)
                    break
            hf_sd[mapped] = tensor
        elif key == "decoder.prediction.embed.weight":
            hf_sd["decoder.embedding.weight"] = tensor
        elif key.startswith("decoder.prediction.dec_rnn.lstm."):
            suffix = key[len("decoder.prediction.dec_rnn.lstm.") :]
            hf_sd[f"decoder.lstm.{suffix}"] = tensor
        elif key.startswith("joint.enc."):
            suffix = key[len("joint.enc.") :]
            hf_sd[f"encoder_projector.{suffix}"] = tensor
        elif key.startswith("joint.pred."):
            suffix = key[len("joint.pred.") :]
            hf_sd[f"decoder.decoder_projector.{suffix}"] = tensor
        elif key.startswith(joint_head_prefix):
            suffix = key[len(joint_head_prefix) :]
            hf_sd[f"joint.head.{suffix}"] = tensor

    return hf_sd


def _instantiate_and_load_hf_model(
    nemo_sd: dict[str, torch.Tensor],
    nemo_cfg: dict[str, Any],
    spm_path: str | Path,
    dtype: torch.dtype,
    source_label: str,
) -> tuple[ParakeetForTDT, ParakeetProcessor]:
    """Instantiate ParakeetProcessor + ParakeetForTDT from NeMo config/SPM/state_dict and validate keys."""
    pre_cfg = nemo_cfg.get("preprocessor", {})
    sr = int(pre_cfg.get("sample_rate", 16000))
    processor, base_vocab_size = build_parakeet_processor_from_spm(
        spm_path,
        feature_size=int(pre_cfg.get("features", 80)),
        sampling_rate=sr,
        hop_length=int(round(float(pre_cfg.get("window_stride", 0.01)) * sr)),
        win_length=int(round(float(pre_cfg.get("window_size", 0.025)) * sr)),
        n_fft=int(pre_cfg.get("n_fft", 512)),
        preemphasis=float(pre_cfg.get("preemph", 0.97)),
    )

    hf_config = build_parakeet_tdt_config_from_nemo(nemo_cfg, base_vocab_size=base_vocab_size)
    hf_model = ParakeetForTDT(hf_config)
    hf_sd = convert_nemo_state_dict_to_hf(nemo_sd)
    missing, unexpected = hf_model.load_state_dict(hf_sd, strict=False)

    # Allow only non-persistent buffers (e.g. inv_freq) to be absent; fail on missing weights.
    persistent_missing = [k for k in missing if not k.endswith("encode_positions.inv_freq")]
    if persistent_missing:
        raise RuntimeError(f"Missing keys when converting {source_label} to ParakeetForTDT: {persistent_missing}")
    if unexpected:
        raise RuntimeError(f"Unexpected keys when converting {source_label} to ParakeetForTDT: {unexpected}")

    hf_model.to(dtype=dtype)
    hf_model.eval()
    return hf_model, processor


def _resolve_nemo_config_for_ckpt(ckpt_path: Path, base_nemo_model: str) -> dict[str, Any]:
    """Resolve NeMo `model_config` dict from sibling `hparams.yaml` or `base_nemo_model`."""
    for candidate in (ckpt_path.parent / "hparams.yaml", ckpt_path.parent.parent / "hparams.yaml"):
        if candidate.is_file():
            loaded = yaml.safe_load(candidate.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg = loaded.get("cfg", loaded)
                if isinstance(cfg, dict) and "encoder" in cfg:
                    return cfg

    base_path = Path(base_nemo_model)
    if base_path.is_file() and tarfile.is_tarfile(base_path):
        with tarfile.open(base_path, "r:*") as tar:
            members = {os.path.basename(m.name): m for m in tar.getmembers() if m.isfile()}
            if "model_config.yaml" in members:
                return yaml.safe_load(tar.extractfile(members["model_config.yaml"]).read())

    from nemo.collections.asr.models import ASRModel
    from omegaconf import OmegaConf

    base_model = ASRModel.from_pretrained(base_nemo_model, map_location="cpu")
    try:
        return OmegaConf.to_container(base_model.cfg, resolve=True)  # type: ignore[return-value]
    finally:
        del base_model


def _resolve_spm_path(tokenizer_dir: str | Path) -> Path:
    """Locate a SentencePiece `.model` file inside `tokenizer_dir` (or return the file directly)."""
    tok_path = Path(tokenizer_dir)
    if tok_path.is_file():
        return tok_path
    direct = tok_path / "tokenizer.model"
    if direct.is_file():
        return direct
    candidates = sorted(tok_path.glob("*.model"))
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"No SentencePiece `.model` file found in '{tokenizer_dir}'.")


def convert_nemo_to_hf(
    nemo_path: str | Path,
    dtype: torch.dtype = torch.float32,
) -> tuple[ParakeetForTDT, ParakeetProcessor]:
    """Convert a local `.nemo` FastConformer-TDT archive into HF `(ParakeetForTDT, ParakeetProcessor)`."""
    nemo_path = Path(nemo_path)
    if not nemo_path.is_file():
        raise FileNotFoundError(f"NeMo checkpoint not found: {nemo_path}")

    with tarfile.open(nemo_path, "r:*") as tar:
        members = {os.path.basename(m.name): m for m in tar.getmembers() if m.isfile()}
        if "model_config.yaml" not in members or "model_weights.ckpt" not in members:
            raise ValueError(
                f"Invalid .nemo archive '{nemo_path}': expected model_config.yaml and model_weights.ckpt."
            )

        cfg_bytes = tar.extractfile(members["model_config.yaml"]).read()
        nemo_cfg = yaml.safe_load(cfg_bytes)

        tok_cfg = nemo_cfg.get("tokenizer", {})
        tok_model_ref = str(tok_cfg.get("model", "")).removeprefix("nemo:")
        tok_basename = os.path.basename(tok_model_ref) if tok_model_ref else ""

        spm_member = members.get(tok_basename)
        if spm_member is None:
            spm_candidates = [m for name, m in members.items() if name.endswith(".model")]
            if not spm_candidates:
                raise ValueError(f"No SentencePiece `.model` file found inside '{nemo_path}'.")
            spm_member = spm_candidates[0]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            spm_path = tmp / "tokenizer.model"
            spm_path.write_bytes(tar.extractfile(spm_member).read())

            ckpt_path = tmp / "model_weights.ckpt"
            ckpt_path.write_bytes(tar.extractfile(members["model_weights.ckpt"]).read())

            nemo_sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if "state_dict" in nemo_sd and isinstance(nemo_sd["state_dict"], dict):
                nemo_sd = nemo_sd["state_dict"]

            return _instantiate_and_load_hf_model(
                nemo_sd=nemo_sd,
                nemo_cfg=nemo_cfg,
                spm_path=spm_path,
                dtype=dtype,
                source_label=".nemo",
            )


def convert_ckpt_to_hf(
    ckpt_path: str | Path,
    *,
    base_nemo_model: str = "nvidia/parakeet-tdt-0.6b-v3",
    tokenizer_dir: str | Path = "tokenizers/tokenizer_spe_unigram_v512",
    dtype: torch.dtype = torch.float32,
) -> tuple[ParakeetForTDT, ParakeetProcessor]:
    """Convert a PyTorch Lightning `.ckpt` FastConformer-TDT checkpoint into HF `(ParakeetForTDT, ParakeetProcessor)`."""
    ckpt = Path(ckpt_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Lightning checkpoint not found: {ckpt}")

    spm_path = _resolve_spm_path(tokenizer_dir)
    nemo_cfg = _resolve_nemo_config_for_ckpt(ckpt, base_nemo_model=base_nemo_model)

    raw_ckpt = torch.load(ckpt, map_location="cpu", weights_only=False)
    nemo_sd = raw_ckpt["state_dict"] if isinstance(raw_ckpt, dict) and isinstance(raw_ckpt.get("state_dict"), dict) else raw_ckpt
    if not isinstance(nemo_sd, dict):
        raise ValueError(f"Expected dict state_dict in checkpoint '{ckpt}', got {type(nemo_sd).__name__}.")

    return _instantiate_and_load_hf_model(
        nemo_sd=nemo_sd,
        nemo_cfg=nemo_cfg,
        spm_path=spm_path,
        dtype=dtype,
        source_label=".ckpt",
    )


def load_parakeet_model_and_processor(
    model_path: str | Path,
    dtype: torch.dtype = torch.float32,
    *,
    base_nemo_model: str = "nvidia/parakeet-tdt-0.6b-v3",
    tokenizer_dir: str | Path | None = None,
    local_files_only: bool = False,
) -> tuple[ParakeetForTDT, ParakeetProcessor]:
    """Load `(ParakeetForTDT, AutoProcessor)` from `.nemo`, `.ckpt`, local HF dir, or HF Hub repo."""
    path = Path(model_path)
    if path.suffix == ".nemo" or (path.is_file() and tarfile.is_tarfile(path)):
        return convert_nemo_to_hf(path, dtype=dtype)
    if path.suffix == ".ckpt" and path.is_file():
        return convert_ckpt_to_hf(
            path,
            base_nemo_model=base_nemo_model,
            tokenizer_dir=tokenizer_dir or "tokenizers/tokenizer_spe_unigram_v512",
            dtype=dtype,
        )

    load_kwargs: dict[str, Any] = {"local_files_only": bool(local_files_only or path.is_dir())}
    cfg_file = path / "config.json" if path.is_dir() else None
    has_quant_cfg = False
    if cfg_file and cfg_file.is_file():
        has_quant_cfg = '"quantization_config"' in cfg_file.read_text(encoding="utf-8")
    if not has_quant_cfg:
        load_kwargs["dtype"] = dtype

    model = AutoModelForTDT.from_pretrained(str(model_path), **load_kwargs)
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=bool(local_files_only or path.is_dir()))
    model.eval()
    return model, processor


@torch.no_grad()
def verify_nemo_hf_parity(
    nemo_model_or_path: Any,
    hf_model: ParakeetForTDT,
    processor: ParakeetProcessor,
    sample_waveforms: Sequence[Any],
    sample_rate: int = 16000,
) -> dict[str, Any]:
    """Verify greedy decoding transcript parity between a NeMo ASR model and converted HF ParakeetForTDT."""
    if not sample_waveforms:
        raise ValueError("sample_waveforms must contain at least one audio waveform.")

    waveforms = [np.asarray(w, dtype=np.float32) for w in sample_waveforms]

    if isinstance(nemo_model_or_path, (str, Path)):
        from nemo.collections.asr.models import ASRModel

        p = Path(nemo_model_or_path)
        if p.suffix == ".nemo":
            nemo_model = ASRModel.restore_from(str(p), map_location="cpu")
        elif p.suffix == ".ckpt":
            nemo_model = ASRModel.load_from_checkpoint(str(p), map_location="cpu")
        else:
            nemo_model = ASRModel.from_pretrained(str(nemo_model_or_path), map_location="cpu")
    else:
        nemo_model = nemo_model_or_path

    nemo_model.eval()
    raw_nemo_out = nemo_model.transcribe(waveforms, batch_size=len(waveforms), verbose=False)
    nemo_transcripts = [getattr(item, "text", str(item)) for item in raw_nemo_out]

    hf_model.eval()
    hf_device = next(hf_model.parameters()).device
    gen_kwargs: dict[str, Any] = {}
    if getattr(hf_model.generation_config, "decoder_start_token_id", None) is None:
        blank_id = getattr(hf_model.config, "blank_token_id", None)
        if blank_id is not None:
            gen_kwargs["decoder_start_token_id"] = int(blank_id)
    if getattr(hf_model.generation_config, "pad_token_id", None) is None:
        pad_id = getattr(hf_model.config, "pad_token_id", getattr(hf_model.config, "blank_token_id", None))
        if pad_id is not None:
            gen_kwargs["pad_token_id"] = int(pad_id)

    inputs = processor(waveforms, sampling_rate=int(sample_rate), return_tensors="pt", padding=True)
    inputs = {k: v.to(hf_device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    gen_out = hf_model.generate(**inputs, **gen_kwargs)
    sequences = gen_out.sequences if hasattr(gen_out, "sequences") else gen_out
    hf_transcripts = processor.batch_decode(sequences, skip_special_tokens=True)

    from rapidfuzz.distance import Levenshtein

    cer_diffs: list[float] = []
    for n_txt, h_txt in zip(nemo_transcripts, hf_transcripts):
        dist = int(Levenshtein.distance(list(n_txt), list(h_txt)))
        cer_diffs.append(float(dist / max(1, len(n_txt), len(h_txt))))

    return {
        "nemo_transcripts": nemo_transcripts,
        "hf_transcripts": hf_transcripts,
        "per_sample_cer_diff": cer_diffs,
        "cer_diff": float(sum(cer_diffs) / max(1, len(cer_diffs))),
        "max_cer_diff": float(max(cer_diffs, default=0.0)),
        "exact_match": bool(all(n == h for n, h in zip(nemo_transcripts, hf_transcripts))),
    }
