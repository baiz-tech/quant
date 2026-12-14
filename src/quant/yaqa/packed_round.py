"""Packed rounding counterpart of src.qtip.quantize.

The existing fake-rounding source is pinned by running evaluations.
This variant preserves its row-major Trellis and additionally saves the
circular states before broadcasting the partition scale.
"""

from types import SimpleNamespace

import torch
from torch import Tensor
from torch.nn import Module

from quant.qtip._reference.ldlq import LDLQ, LDLQ_2hess
from quant.qtip._reference.math_utils import block_LDL
from quant.qtip.quantize import QTIPConfig, _factor, _validate_curvature
from quant.qtip.transforms import hadamard, supported_width


@torch.no_grad()
def _round_weight(
    weight: Tensor,
    hin: Tensor,
    codebook: Module,
    config: QTIPConfig,
    *,
    hout: Tensor | None = None,
    seed: int | None = None,
    packed: list[dict[str, Tensor] | None] | None = None,
) -> tuple[Tensor, float]:
    if (
        weight.ndim != 2
        or not weight.is_floating_point()
        or not torch.isfinite(weight).all()
    ):
        raise ValueError("Expected finite floating-point Linear weights")
    rows, cols = weight.shape
    if (
        rows % 16
        or cols % 128
        or not supported_width(rows)
        or not supported_width(cols)
    ):
        raise ValueError("Unsupported dimensions; split fused QKV into Q/K/V")
    if not weight.count_nonzero():
        return torch.zeros_like(weight), 0.0
    device = weight.device
    generator = torch.Generator(device=device).manual_seed(
        config.seed if seed is None else seed
    )
    su = (torch.randn(cols, device=device, generator=generator).sign() + 1e-5).sign()
    sv = (torch.randn(rows, device=device, generator=generator).sign() + 1e-5).sign()
    hin = _validate_curvature(hin, cols).to(device)
    if hout is None:
        # jepa QTIP regularizes in the original basis while retaining H's scale.
        mean = hin.diag().mean()
        hin.diagonal().add_(config.damping * mean)
        hin = hin.float()
        rotated = hadamard(hadamard(hin * su, transpose=True).T * su, transpose=True)
        result = block_LDL(rotated, config.tile_cols)
        if result is None:
            lower, rotated = _factor(
                rotated / rotated.diag().mean(), config.tile_cols, config
            )
        else:
            lower = result[0].float()
            lower.diagonal().zero_()
        right = None
    else:
        hin /= hin.diag().mean()
        rotated = hadamard(hadamard(hin * su, transpose=True).T * su, transpose=True).T
        lower, rotated = _factor(rotated, config.tile_cols, config)
        hout = _validate_curvature(hout, rows).to(device)
        hout /= hout.diag().mean()
        outer = hadamard(hadamard(hout * sv, transpose=True).T * sv, transpose=True).T
        right, outer = _factor(outer, config.tile_rows, config)
    rotated_weight = hadamard(
        hadamard(weight.float().T * sv, transpose=True).T * su, transpose=True
    )
    scale = rotated_weight.square().mean().sqrt() / (
        codebook.lut.double().square().mean().sqrt().float() * config.scale_override
    )
    values = rotated_weight / scale
    if right is None:
        args = SimpleNamespace(
            td_x=config.tile_rows, td_y=config.tile_cols, V=config.vector_size
        )
        rounded, states = LDLQ(values, lower, codebook, args, for_kernel=False)
    else:
        rounded, states = LDLQ_2hess(
            values,
            lower,
            right,
            config.tile_rows,
            config.tile_cols,
            config.vector_size,
            codebook,
            for_kernel=False,
        )
    if packed is not None:
        tiles = states.reshape(rows // 16, 16, cols // 16, 8)
        tiles = tiles.permute(0, 2, 1, 3).reshape(-1, 128)
        packed.append(
            {
                "codes": codebook.pack_trellis(tiles).view(torch.int16).cpu(),
                "su": su.to(torch.int8).cpu(),
                "sv": sv.to(torch.int8).cpu(),
                "scale": scale.cpu(),
            }
        )
    rounded = rounded * scale
    delta = rotated_weight - rounded
    if right is None:
        numerator = torch.trace(delta @ rotated @ delta.T)
        denominator = torch.trace(rotated_weight @ rotated @ rotated_weight.T)
    else:
        numerator = torch.trace(delta @ rotated @ delta.T @ outer)
        denominator = torch.trace(rotated_weight @ rotated @ rotated_weight.T @ outer)
    recovered = (hadamard((hadamard(rounded) / su).T) / sv).T
    if not torch.isfinite(recovered).all():
        raise ValueError("Nonfinite QTIP reconstruction")
    return recovered.to(weight.dtype), float(numerator / denominator.clamp_min(1e-30))
