"""Standalone CUDA dispatch for the vendored GPTQModel Marlin kernel."""

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=2)
def operators(dtype: torch.dtype) -> tuple[object, Callable]:
    from torch.utils.cpp_extension import load

    tags = {torch.float16: "fp16", torch.bfloat16: "bf16"}
    if dtype not in tags:
        raise TypeError(f"Marlin requires FP16 or BF16 activations, got {dtype}")
    tag = tags[dtype]
    source = Path(__file__).parent / "csrc"
    names = [
        f"marlin_torch_{tag}.cpp",
        f"gptq_marlin_{tag}.cu",
        "gptq_marlin_repack.cu",
        "awq_marlin_repack.cu",
    ]
    names.extend(path.name for path in sorted(source.glob(f"kernel_{tag}_*.cu")))
    load(
        name=f"quantization_marlin_{tag}",
        sources=[str(source / name) for name in names],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-static-global-template-stub=false",
            "-std=c++20",
            "--expt-relaxed-constexpr",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
        ],
        is_python_module=False,
        with_cuda=True,
    )
    namespace = getattr(torch.ops, f"quantization_marlin_{tag}")
    return namespace, getattr(namespace, f"gptq_marlin_gemm_{tag}")
