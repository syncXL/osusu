import importlib
import importlib.util
import os

try:
    _has_cuda_binding = importlib.util.find_spec("cuda.cuda") is not None
except Exception:
    _has_cuda_binding = False

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("NUMBA_CUDA_USE_NVIDIA_BINDING", "1" if _has_cuda_binding else "0")
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")

__all__ = ["pretrain_fongbe", "workflows"]


def __getattr__(name: str):
    if name == "pretrain_fongbe":
        from fongbe.pretrain import pretrain_fongbe

        return pretrain_fongbe
    if name == "workflows":
        return importlib.import_module("fongbe.workflows")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")