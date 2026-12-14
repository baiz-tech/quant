"""SM120 WUSH fused activation packing and CUTLASS MXFP4 tensor-core GEMM."""

import os
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import torch
import torch.nn.functional as F
from torch import Tensor

CUTLASS_REVISION = "b2ca083d2bb96c41d9b3c5a930637c641f6669bf"


@lru_cache(maxsize=1)
def extension() -> ModuleType:
    from torch.utils.cpp_extension import load

    src = Path(__file__).resolve().parent / "csrc"
    cutlass = Path(
        os.environ.get("WUSH_CUTLASS_HOME", src.parents[1] / "cutlass")
    ).resolve()
    if not (cutlass / "include/cutlass/cutlass.h").is_file():
        raise FileNotFoundError(
            f"WUSH requires CUTLASS {CUTLASS_REVISION} at {cutlass}"
        )
    return load(
        name="quantization_wush_mxfp4_sm120",
        sources=[
            str(src / name)
            for name in ("bindings.cpp", "fused_quantize_wush_mx.cu", "gemm_mxfp4.cu")
        ],
        extra_include_paths=list(
            map(
                str,
                (
                    src / "cutlass_patch",
                    src / "include",
                    src / "include/cutlass_extensions",
                    cutlass / "include",
                    cutlass / "tools/util/include",
                ),
            )
        ),
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_120a,code=sm_120a",
            "-DTARGET_CUDA_ARCH=120",
            "-DQUTLASS_DISABLE_PYBIND",
            "--expt-relaxed-constexpr",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
        ],
        verbose=True,
    )


def block_scales(raw: Tensor) -> Tensor:
    """QUTLASS's 128x4 swizzle, applied to stored E8M0 bytes."""
    rows, cols = raw.shape
    raw = F.pad(raw, (0, -cols % 4, 0, -rows % 128), value=127)
    tiles = raw.view(raw.size(0) // 128, 128, raw.size(1) // 4, 4)
    return tiles.permute(0, 2, 1, 3).reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1)


def quantize(value: Tensor, transform: Tensor) -> tuple[Tensor, Tensor]:
    """Apply distinct BF16 32x32 transforms and emit packed MXFP4."""
    rows, width = value.shape
    packed = value.new_empty((rows, width // 2), dtype=torch.uint8)
    scales = value.new_empty(
        ((rows + 127) // 128 * 128, width // 32), dtype=torch.float8_e8m0fnu
    )
    return extension().quantize(value.contiguous(), transform, packed, scales)
