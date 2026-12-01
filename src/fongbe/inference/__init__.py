__all__ = ["FongbeInferenceEngine", "write_zindi_submission"]


def __getattr__(name: str):
    if name == "FongbeInferenceEngine":
        from fongbe.inference.runner import FongbeInferenceEngine

        return FongbeInferenceEngine
    if name == "write_zindi_submission":
        from fongbe.inference.submission import write_zindi_submission

        return write_zindi_submission
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
