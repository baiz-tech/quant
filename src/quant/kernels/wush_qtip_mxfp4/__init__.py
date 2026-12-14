"""CUDA bridge from WUSH row-major MXFP4 bytes to the QTIP rotation."""

from functools import cache
from pathlib import Path
from types import ModuleType

from torch.utils.cpp_extension import load


@cache
def extension() -> ModuleType:
    root = Path(__file__).parent
    return load(
        name="quantization_wush_qtip_mxfp4",
        sources=[str(root / name) for name in ("binding.cpp", "unpack.cu")],
        extra_cuda_cflags=["-O3"],
    )
