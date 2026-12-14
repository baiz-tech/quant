"""SmoothQuant W8A8 export and inference for an initialized standalone encoder."""

from collections.abc import Callable

import torch
from torch import Tensor
from torch.nn import Linear, Module

from quant.calibrated.blocks import device_tree
from quant.smoothquant.quantize import SmoothQuantConfig
from quant.smoothquant.recipes import build_scales


@torch.no_grad()
def _collect_scales(
    encoder: Module,
    linears: dict[str, Linear],
    calls: list[dict[str, object]],
    config: SmoothQuantConfig,
) -> tuple[dict[str, Tensor], dict[str, int]]:
    maxima = {}
    observations = {}

    def collector(name: str) -> Callable:
        def observe(
            module: Module, args: tuple[object, ...], kwargs: dict[str, object]
        ) -> None:
            value = args[0] if args else kwargs["input"]
            rows = value.detach().reshape(-1, module.in_features)
            peak = rows.float().abs().amax(dim=0)
            maxima[name] = torch.maximum(maxima[name], peak) if name in maxima else peak
            observations[name] = observations.get(name, 0) + 1

        return observe

    handles = []
    device = next(encoder.parameters()).device
    try:
        for name, module in linears.items():
            handles.append(
                module.register_forward_pre_hook(collector(name), with_kwargs=True)
            )
        for call in calls:
            encoder(
                *device_tree(call["args"], device),
                **device_tree(call["kwargs"], device),
            )
    finally:
        for handle in handles:
            handle.remove()
    if not maxima:
        raise ValueError("SmoothQuant did not observe any encoder Linear")
    scales, _ = build_scales(encoder, linears, maxima, config)
    return scales, observations
