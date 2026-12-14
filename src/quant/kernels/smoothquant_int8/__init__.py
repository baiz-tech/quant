"""PyTorch CUDA INT8 GEMM bridge for dynamic per-token SmoothQuant."""

import os

import torch
from torch import Tensor
from torch.nn import functional as F

from .cuda import fused_int_mm, prefer_fused


def scaled_int_mm(
    input: Tensor,
    weight: Tensor,
    wscale: Tensor,
    input_scale: Tensor,
    bias: Tensor | None = None,
) -> Tensor:
    """Smooth and quantize rows, compute integer GEMM, then apply output scales."""
    rows = input.reshape(-1, input.shape[-1])
    if not rows.is_cuda:
        raise RuntimeError("SmoothQuant packed inference requires CUDA")
    autocast = torch.is_autocast_enabled("cuda")
    legacy = os.environ.get("SMOOTHQUANT_LEGACY_OUTPUT_DTYPE") == "1"
    cast_bias = autocast and not legacy
    output_dtype = torch.get_autocast_dtype("cuda") if cast_bias else rows.dtype
    if rows.shape[0] == 0:
        return input.new_empty((*input.shape[:-1], weight.shape[0]), dtype=output_dtype)
    padded_rows = max(32, (rows.shape[0] + 7) // 8 * 8)
    backend = os.environ.get("SMOOTHQUANT_INT8_BACKEND", "auto")
    if backend not in {"auto", "aten", "cuda"}:
        raise ValueError(f"Unknown SmoothQuant INT8 backend: {backend}")
    supported = (torch.float16, torch.bfloat16, torch.float32)
    if (
        (
            backend == "cuda"
            or (
                backend == "auto"
                and prefer_fused(*torch.cuda.get_device_capability(rows.device))
            )
        )
        and rows.dtype in supported
        and output_dtype in supported
        and (bias is None or bias.dtype in supported)
        and (not legacy or bias is None or bias.dtype == rows.dtype)
    ):
        return fused_int_mm(
            rows,
            weight,
            wscale,
            input_scale,
            bias,
            padded_rows,
            output_dtype,
            cast_bias,
        ).reshape(*input.shape[:-1], weight.shape[0])
    smooth = rows.float() / input_scale
    step = smooth.abs().amax(dim=1, keepdim=True) / 127
    step = torch.where(step == 0, 1.0, step)
    codes = (smooth / step).round().clamp(-127, 127).to(torch.int8)
    if padded_rows != rows.shape[0]:
        codes = F.pad(codes, (0, 0, 0, padded_rows - rows.shape[0]))
    accum = torch._int_mm(codes, weight.T)[: rows.shape[0]]
    out = accum.float() * step * wscale
    if bias is not None:
        offset = bias.to(output_dtype) if cast_bias else bias
        out = out + offset.float()
    return out.to(output_dtype).reshape(*input.shape[:-1], weight.shape[0])
