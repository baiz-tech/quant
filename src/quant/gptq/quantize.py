"""Columnwise GPTQ compensation using a calibrated input Gram matrix."""

import math

import torch
from torch import Tensor


def _params(weight: Tensor, bits: int, symmetric: bool) -> tuple[Tensor, Tensor]:
    low = weight.amin(1, keepdim=True).clamp(max=0)
    high = weight.amax(1, keepdim=True).clamp(min=0)
    maximum = 2**bits - 1
    if symmetric:
        high = torch.maximum(-low, high)
        low = -high
    empty = (high == 0) & (low == 0)
    low = torch.where(empty, -torch.ones_like(low), low)
    high = torch.where(empty, torch.ones_like(high), high)
    scale = high / maximum - low / maximum
    zero = (
        torch.full_like(scale, (maximum + 1) / 2)
        if symmetric
        else (-low / scale).round()
    )
    return scale, zero


@torch.no_grad()
def quantize_weight(
    weight: Tensor,
    hessian: Tensor,
    *,
    bits: int = 4,
    group_size: int = 128,
    block_size: int = 128,
    symmetric: bool = False,
    damping: float = 0.01,
    act_order: bool = False,
    asymmetry: Tensor | None = None,
    alpha: float = 0.0,
    return_codes: bool = False,
) -> Tensor | tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return dequantized weights and optionally exact codebook parameters.

    The packed export path uses contiguous input groups and unsigned W4
    codes. The default call preserves the floating-point reference API.
    """
    if not weight.is_floating_point() or not hessian.is_floating_point():
        raise TypeError("GPTQ requires floating-point weights and Hessian")
    if (
        weight.ndim != 2
        or not weight.numel()
        or hessian.shape != (weight.shape[1], weight.shape[1])
    ):
        raise ValueError("Expected a Linear weight and matching input Gram matrix")
    if not 2 <= bits <= 16 or group_size not in {-1} and group_size < 1:
        raise ValueError("Invalid bit width or group size")
    if block_size < 1 or not math.isfinite(damping) or damping <= 0:
        raise ValueError("block_size and damping must be positive")
    if not torch.isfinite(weight).all() or not torch.isfinite(hessian).all():
        raise ValueError("Nonfinite weight or Hessian")
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    if alpha and asymmetry is None:
        raise ValueError("A nonzero GPTAQ alpha requires paired activation asymmetry")
    delta = None
    if asymmetry is not None:
        if not asymmetry.is_floating_point():
            raise TypeError("GPTAQ asymmetry must be floating-point")
        if asymmetry.shape != hessian.shape or asymmetry.device != weight.device:
            raise ValueError("GPTAQ asymmetry shape/device mismatch")
        if not torch.isfinite(asymmetry).all():
            raise ValueError("Nonfinite GPTAQ activation asymmetry")
        if alpha:
            delta = asymmetry.detach().float().clone()
    matrix = weight.detach().float().clone()
    gram = hessian.detach().float().clone()
    dead = gram.diag() == 0
    gram[dead, dead] = 1
    matrix[:, dead] = 0
    if delta is not None:
        delta[:, dead] = 0
    permutation = None
    if act_order:
        permutation = torch.argsort(gram.diag(), descending=True)
        matrix = matrix[:, permutation]
        gram = gram[permutation][:, permutation]
        if delta is not None:
            delta = delta[permutation][:, permutation]
    diagonal = torch.arange(matrix.shape[1], device=matrix.device)
    gram[diagonal, diagonal] += damping * gram.diag().mean()
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(gram))
    upper = torch.linalg.cholesky(inverse, upper=True)
    # GPTAQ's strictly upper triangular clean/quantized input correction.
    # Keep the legacy GPTQ path untouched when no correction is requested.
    correction = (
        alpha * ((delta @ upper.T).triu(diagonal=1)) @ upper
        if delta is not None
        else None
    )
    if return_codes and (bits != 4 or act_order or group_size != 128):
        raise ValueError("Packed GPTQ requires W4, group size 128, and no act-order")
    if return_codes:
        codes = torch.empty_like(matrix, dtype=torch.uint8)
        scales, zeros = [], []
    output = torch.zeros_like(matrix)
    scale, zero = _params(matrix, bits, symmetric)
    maximum = 2**bits - 1
    for start in range(0, matrix.shape[1], block_size):
        end = min(start + block_size, matrix.shape[1])
        block = matrix[:, start:end].clone()
        errors = torch.zeros_like(block)
        triangular = upper[start:end, start:end]
        for column in range(end - start):
            absolute = start + column
            if group_size != -1 and absolute % group_size == 0:
                scale, zero = _params(
                    matrix[:, absolute : absolute + group_size], bits, symmetric
                )
            vector = block[:, column]
            code = ((vector[:, None] / scale).round() + zero).clamp(0, maximum)
            if return_codes:
                if absolute % group_size == 0:
                    scales.append(scale)
                    zeros.append(zero)
                codes[:, absolute] = code.flatten()
            quantized = (code - zero) * scale
            quantized = quantized.flatten()
            output[:, absolute] = quantized
            error = (vector - quantized) / triangular[column, column]
            update = error[:, None] * triangular[column, column:][None, :]
            if correction is not None:
                update = (
                    update
                    - vector[:, None] * correction[absolute, absolute:end][None, :]
                )
            block[:, column:] -= update
            errors[:, column] = error
        update = errors @ upper[start:end, end:]
        if correction is not None:
            update = update - block @ correction[start:end, end:]
        matrix[:, end:] -= update
    if permutation is not None:
        output = output[:, torch.argsort(permutation)]
    output = output.to(weight.dtype)
    if return_codes:
        return output, codes, torch.cat(scales, dim=1), torch.cat(zeros, dim=1)
    return output
