from functools import cache
from pathlib import Path
from types import ModuleType

import torch
from torch import Tensor
from torch.utils.cpp_extension import load


@cache
def extension() -> ModuleType:
    return load(
        name="quantization_qtip_decode",
        sources=[
            str(Path(__file__).with_name(name)) for name in ("binding.cpp", "decode.cu")
        ],
        extra_cuda_cflags=["-O3"],
    )


def decode(
    codes: Tensor, lut: Tensor, rows: int, cols: int, scale: float, dtype: torch.dtype
) -> Tensor:
    return extension().decode(codes, lut, rows, cols, scale, dtype)
