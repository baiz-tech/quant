"""Explicit selectable SmoothQuant statistics and Transformer smoothing scopes."""

import torch
from torch import Tensor
from torch.nn import Linear, Module

from quant.calibrated.blocks import block_list, layout
from quant.smoothquant.quantize import SmoothQuantConfig

from .quantize import smoothing_scale


def build_scales(
    encoder: Module,
    linears: dict[str, Linear],
    statistics: dict[str, Tensor],
    config: SmoothQuantConfig,
) -> tuple[dict[str, Tensor], list[str]]:
    """Build scales; all non-smoothed but quantized Linears use identity scales."""
    if config.smoothing_scope == "all_linears":
        groups = [(name,) for name in sorted(statistics)]
    else:
        prefix, blocks = block_list(encoder)
        groups = []
        for index, block in enumerate(blocks):
            spec = layout(block)
            groups.extend(
                [
                    tuple(f"{prefix}.{index}.{name}" for name in spec.inputs),
                    (f"{prefix}.{index}.{spec.first}",),
                ]
            )
    scales = {
        name: torch.ones(
            module.in_features, device=module.weight.device, dtype=torch.float32
        )
        for name, module in linears.items()
        if name in statistics
    }
    smoothed = []
    for group in groups:
        observed = [name for name in group if name in statistics]
        if not observed:
            continue
        activation = statistics[observed[0]]
        if any(not torch.equal(activation, statistics[name]) for name in observed[1:]):
            raise ValueError(
                "Shared QKV smoothing group has differing calibration inputs"
            )
        weight = torch.stack(
            [linears[name].weight.detach().float().abs().amax(dim=0) for name in group]
        ).amax(dim=0)
        if config.scale_stat == "range":
            weight = weight * 2.0
        scale = smoothing_scale(
            activation,
            weight,
            config.alpha,
            min_scale=config.min_scale,
            zero_channel_policy=config.zero_channel_policy,
        )
        for name in observed:
            scales[name] = scale
            smoothed.append(name)
    return scales, sorted(smoothed)
