"""Sketch-B input/output curvature from task-side gradient probes."""

from contextlib import AbstractContextManager
from typing import Self

import torch
from torch import Tensor
from torch.nn import Module

from quant.calibrated.blocks import block_list, layout
from quant.qtip.transforms import supported_width


def split_linear(name: str, module: Module) -> int:
    """Q/K/V are independent power-of-two problems, with original layout retained."""
    count = 3 if name.endswith(".qkv") else 1
    rows, cols = module.weight.shape
    if rows % count or not supported_width(rows // count) or not supported_width(cols):
        raise ValueError(f"Unsupported Trellis matrix shape {name}: {rows}x{cols}")
    return count


class CurvatureFactors(dict):
    """Curvature factors with explicit provenance for inactive inference weights."""

    inactive = ()


class FisherCollector(AbstractContextManager):
    """Accumulate exact per-example weight-gradient Gram factors without weights grads."""

    def __init__(self, encoder: Module, device: torch.device) -> None:
        prefix, blocks = block_list(encoder)
        self.layers = {}
        for index, block in enumerate(blocks):
            spec = layout(block)
            for group in spec.gptq_groups:
                for name in group:
                    self.layers[f"{prefix}.{index}.{name}"] = block.get_submodule(name)
        self.device = device
        self.factors = CurvatureFactors()
        self.enabled = set(self.layers)
        self.handles = []
        self.backward_calls = {name: 0 for name in self.layers}

    def __enter__(self) -> Self:
        try:
            for name, layer in self.layers.items():
                count = split_linear(name, layer)
                rows, cols = layer.weight.shape
                self.factors[name] = [
                    (
                        torch.zeros(cols, cols, device=self.device),
                        torch.zeros(rows // count, rows // count, device=self.device),
                    )
                    for _ in range(count)
                ]

                def capture(
                    module: Module,
                    args: tuple[object, ...],
                    output: Tensor,
                    name: str = name,
                ) -> None:
                    if name not in self.enabled or not output.requires_grad:
                        return
                    inputs = args[0].detach()

                    def backward(gradient: Tensor) -> None:
                        # Collapse all token axes but preserve independent batch/views.
                        x = inputs.reshape(
                            inputs.shape[0], -1, inputs.shape[-1]
                        ).float()
                        g = gradient.reshape(
                            gradient.shape[0], -1, gradient.shape[-1]
                        ).float()
                        with torch.autocast(device_type=x.device.type, enabled=False):
                            product = g.transpose(-1, -2) @ x
                            for part, (hin, hout) in zip(
                                product.chunk(len(self.factors[name]), dim=-2),
                                self.factors[name],
                                strict=True,
                            ):
                                hin.add_((part.transpose(-1, -2) @ part).sum(0))
                                hout.add_((part @ part.transpose(-1, -2)).sum(0))
                        self.backward_calls[name] += 1

                    output.register_hook(backward)

                self.handles.append(layer.register_forward_hook(capture))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc: object) -> bool:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False

    def validate(self, *, allow_missing: bool = False) -> list[str]:
        missing = [name for name, count in self.backward_calls.items() if not count]
        if missing and len(missing) == len(self.layers):
            raise ValueError(
                "The entire encoder is disconnected from the selected task output"
            )
        self.factors.inactive = tuple(missing)
        if missing and not allow_missing:
            raise ValueError(f"Fisher gradient path disconnected: {missing}")
        for name, parts in self.factors.items():
            if name in missing:
                continue
            for hin, hout in parts:
                if not torch.isfinite(hin).all() or not torch.isfinite(hout).all():
                    raise ValueError(f"Nonfinite Fisher factors: {name}")
                if hin.diag().mean() <= 0 or hout.diag().mean() <= 0:
                    raise ValueError(f"Zero Fisher factors: {name}")
        return missing


def probe_loss(output: Tensor, generator: torch.Generator) -> Tensor:
    if not output.requires_grad or not torch.isfinite(output).all():
        raise ValueError("Task output must be finite and differentiable")
    output = output.float()
    probe = torch.randn(output.shape, device=output.device, generator=generator)
    return (output * probe).sum() / (output.numel() ** 0.5)


def classification_loss(logits: Tensor, generator: torch.Generator) -> Tensor:
    if logits.ndim != 2:
        raise ValueError("Classification Fisher requires [batch,classes] logits")
    probabilities = logits.detach().float().softmax(-1)
    labels = torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)
    return torch.nn.functional.cross_entropy(logits.float(), labels)
