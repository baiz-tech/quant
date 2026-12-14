"""CUDA kernels for packed W2 trellis projections with BF16 GEMM."""

from functools import cache
from pathlib import Path
from types import ModuleType

import torch
from torch import Tensor
from torch.nn import Module

HERE = Path(__file__).resolve().parent
BF16 = torch.bfloat16
WIDTHS = (1024, 4096)
LAYOUTS = {
    (2048, 1024, 1024): 4,
    (2048, 4096, 1024): 2,
    (2048, 1024, 4096): 4,
    (4608, 1024, 1024): 3,
    (4608, 4096, 1024): 1,
    (4608, 1024, 4096): 1,
    (257, 1024, 1024): 3,
    (257, 4096, 1024): 3,
    (257, 1024, 4096): 3,
    (201, 1024, 1024): 4,
    (201, 4096, 1024): 4,
    (201, 1024, 4096): 1,
}


@cache
def extension(kind: str) -> ModuleType:
    from torch.utils.cpp_extension import load

    sources = {
        "mixed": ("direct.cpp", "direct.cu"),
        "epilogue": ("epilogue.cpp", "epilogue.cu"),
        "decode": ("transpose_bind.cpp", "final_decode.cu"),
        "triple": ("triple_decode.cpp", "triple_decode.cu"),
    }
    return load(
        f"quantization_qtip_w2a16_{kind}",
        [str(HERE / name) for name in sources[kind]],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "--fmad=false",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        ],
    )


def supports(part: Module) -> bool:
    return (
        not part.zero
        and part.rows in WIDTHS
        and part.cols in WIDTHS
        and part.su.dtype == part.sv.dtype == torch.int8
        and part.codes.device.type == "cuda"
        and torch.cuda.get_device_capability(part.codes.device) == (12, 0)
    )


@torch.no_grad()
def prepare(part: Module) -> None:
    """Pre-scale LUT entries at the same BF16 rounding boundary as decode."""
    if not hasattr(part, "_scaled_lut"):
        lut = (part.lut.float() * part.scale).to(BF16).contiguous()
        part.register_buffer(
            "_scaled_lut", lut.view(torch.int32).flatten(), persistent=False
        )


def project(part: Module, rotated: Tensor) -> Tensor:
    rows = rotated.reshape(-1, part.cols).contiguous()
    opcode = LAYOUTS.get((rows.size(0), part.rows, part.cols), 0)
    y = extension("decode").linear(
        rows, part.codes, part._scaled_lut, part.rows, opcode
    )
    return y.reshape(*rotated.shape[:-1], part.rows)


def project_mixed(layer: Module, value: Tensor) -> Tensor:
    """Preserve the input dtype after the BF16 GEMM under CUDA autocast."""
    cuda = extension("mixed")
    x = value.reshape(-1, layer.in_features).contiguous()
    if value.dtype == BF16:
        part = layer.parts[0]
        epilogue = extension("epilogue")
        a = epilogue.transform(x, part.su, 32 if part.cols == 1024 else 128, True, None)
        y = project(part, a)
        y = epilogue.transform(
            y, part.sv, 32 if part.rows == 1024 else 128, False, layer.bias
        )
        return y.reshape(*value.shape[:-1], layer.out_features)
    out = value.new_empty((x.shape[0], layer.out_features))
    offset = 0
    for part in layer.parts:
        a = cuda.transform(x, part.su, True)
        y = project(part, a)
        bias = (
            layer.bias[offset : offset + part.rows] if layer.bias is not None else None
        )
        cuda.finish(y, part.sv, out, offset, bias)
        offset += part.rows
    return out.reshape(*value.shape[:-1], layer.out_features)
