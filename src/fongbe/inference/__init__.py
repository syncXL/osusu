__all__ = [
    "FongbeInferenceEngine",
    "OnnxTDTBackend",
    "is_onnx_model_dir",
    "write_zindi_submission",
]


def __getattr__(name: str):
    if name == "FongbeInferenceEngine":
        from fongbe.inference.runner import FongbeInferenceEngine

        return FongbeInferenceEngine
    if name in ("OnnxTDTBackend", "is_onnx_model_dir"):
        from fongbe.inference import onnx_backend

        return getattr(onnx_backend, name)
    if name == "write_zindi_submission":
        from fongbe.inference.submission import write_zindi_submission

        return write_zindi_submission
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
