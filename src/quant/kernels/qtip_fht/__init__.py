"""Dao CUDA Sylvester transform, with the original Paley fallback."""

from functools import cache
from pathlib import Path
from types import ModuleType

from torch import Tensor
from torch.utils.cpp_extension import load

from quant.qtip.transforms import hadamard as reference


@cache
def extension() -> ModuleType:
    root = Path(__file__).resolve().parent
    return load(
        "fast_hadamard_transform_cuda",
        [
            str(root / "csrc" / name)
            for name in (
                "fast_hadamard_transform.cpp",
                "fast_hadamard_transform_cuda.cu",
            )
        ],
        extra_include_paths=[str(root)],
        extra_cuda_cflags=[
            "-O3",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT162_OPERATORS__",
            "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "--use_fast_math",
            "--threads",
            "2",
        ],
    )


def hadamard(value: Tensor, transpose: bool = False) -> Tensor:
    width = value.shape[-1]
    if width & (width - 1):
        return reference(value, transpose=transpose)
    return extension().fast_hadamard_transform(value, width**-0.5)
