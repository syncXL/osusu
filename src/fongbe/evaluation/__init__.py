from fongbe.evaluation.metrics import (
    compute_all_metrics,
    log_metrics_to_tensorboard,
    update_hf_metrics_json,
)
from fongbe.evaluation.profiler import (
    MAX_MEMORY_BYTES,
    MAX_RTF,
    MAX_SIZE_BYTES,
    profile_cpu_frugality,
    run_official_frugality_check,
)

__all__ = [
    "MAX_MEMORY_BYTES",
    "MAX_RTF",
    "MAX_SIZE_BYTES",
    "compare_predictions_bootstrap",
    "compute_all_metrics",
    "log_metrics_to_tensorboard",
    "profile_cpu_frugality",
    "run_frozen_ctc_probe",
    "run_official_frugality_check",
    "update_hf_metrics_json",
]


def __getattr__(name: str):
    if name in {"compare_predictions_bootstrap", "run_frozen_ctc_probe"}:
        from fongbe.evaluation import significance

        return getattr(significance, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
