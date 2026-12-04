from fongbe.dataprep.audio import decode_audio_sample
from fongbe.dataprep.text import (
    desyllabify,
    digit_sequence,
    encode_tones,
    eval_space,
    eval_space_tonal,
    format_for_submission,
    measure,
    normalize,
    rejoin_digits,
    restore_tones,
    score_utterance,
    score_zindi,
    strip_tones,
    syllables,
    syllabify,
    tonal_target,
)

__all__ = [
    "CleanZindiNeMoDataset",
    "StreamingTokenRateFilter",
    "build_clean_hf_stream",
    "compute_tokens_per_sec",
    "create_clean_train_dataloader",
    "decode_audio_sample",
    "desyllabify",
    "digit_sequence",
    "encode_tones",
    "eval_space",
    "eval_space_tonal",
    "filter_token_duration_outliers",
    "filter_uncertain_split",
    "format_for_submission",
    "load_filtered_ids",
    "measure",
    "normalize",
    "rejoin_digits",
    "restore_tones",
    "score_utterance",
    "score_zindi",
    "strip_tones",
    "syllables",
    "syllabify",
    "tonal_target",
]


def __getattr__(name: str):
    if name in {"CleanZindiNeMoDataset", "build_clean_hf_stream", "create_clean_train_dataloader"}:
        from fongbe.dataprep import clean_dataset

        return getattr(clean_dataset, name)
    if name in {"filter_uncertain_split", "load_filtered_ids"}:
        from fongbe.dataprep import filter_uncertain

        return getattr(filter_uncertain, name)
    if name in {"StreamingTokenRateFilter", "compute_tokens_per_sec", "filter_token_duration_outliers"}:
        from fongbe.dataprep import outlier_filter

        return getattr(outlier_filter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
