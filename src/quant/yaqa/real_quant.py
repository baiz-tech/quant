"""Packed circular trellis export and CUDA encoder runtime for QTIP+YAQA."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from quant.calibration import Inputs, Objective
    from quant.qtip.quantize import QTIPConfig
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn import Linear, Module

from quant.kernels.qtip_decode import decode, extension
from quant.qtip.transforms import hadamard


def quantize(
    encoder: Module,
    config: QTIPConfig,
    directory: Inputs,
    target: str,
    objective: Objective | None = None,
) -> tuple[dict, dict]:
    from .packed_pipeline import quantize as quantize_packed

    if (config.state_bits, config.lut_bits) != (16, 9):
        raise ValueError("Packed QTIP CUDA requires L=16 and LUT bits=9")
    payload = {"format": "yaqa-w2-v1", "layers": {}}
    metadata = quantize_packed(encoder, config, directory, target, objective, payload)
    metadata["runtime"] = "cuda-trellis-decode-cublas"
    metadata["packed_bytes"] = (
        sum(
            tensor.numel() * tensor.element_size()
            for parts in payload["layers"].values()
            for part in parts
            if part is not None
            for tensor in part.values()
        )
        + payload["lut"].numel() * payload["lut"].element_size()
    )
    return metadata, payload


class PackedPartition(nn.Module):
    def __init__(
        self,
        part: dict[str, Tensor] | None,
        lut: Tensor,
        device: torch.device,
        rows: int,
        transform: Callable = hadamard,
    ) -> None:
        super().__init__()
        self.rows = rows
        self.transform = transform
        self.zero = part is None
        if self.zero:
            return
        self.scale = float(part["scale"])
        self.cols = part["su"].numel()
        if part["sv"].numel() != rows or part["codes"].shape != (
            rows * self.cols // 256,
            32,
        ):
            raise ValueError("Packed YAQA shape mismatch")
        self.register_buffer("codes", part["codes"].to(device))
        self.register_buffer("su", part["su"].to(device))
        self.register_buffer("sv", part["sv"].to(device))
        self.register_buffer("lut", lut, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        if self.zero:
            return x.new_zeros((*x.shape[:-1], self.rows))
        rotated = self.transform(x.float() * self.su, transpose=True).to(x.dtype)
        weight = decode(self.codes, self.lut, self.rows, self.cols, self.scale, x.dtype)
        output = F.linear(rotated, weight)
        return (self.transform(output.float()) * self.sv).to(x.dtype)


class PackedLinear(nn.Module):
    def __init__(
        self,
        layer: Linear,
        parts: list[dict[str, Tensor] | None],
        lut: Tensor,
        transform: Callable = hadamard,
    ) -> None:
        super().__init__()
        self.in_features, self.out_features = layer.in_features, layer.out_features
        if not parts or self.out_features % len(parts):
            raise ValueError("Invalid YAQA partition count")
        self.parts = nn.ModuleList(
            PackedPartition(
                part,
                lut,
                layer.weight.device,
                self.out_features // len(parts),
                transform,
            )
            for part in parts
        )
        self.bias = layer.bias

    def forward(self, value: Tensor) -> Tensor:
        if (
            getattr(self, "_cuda_w2a16", False)
            and value.numel()
            and not torch.is_grad_enabled()
        ):
            compute = (
                torch.get_autocast_dtype("cuda")
                if torch.is_autocast_enabled("cuda")
                else value.dtype
            )
            if compute == torch.bfloat16 and (
                value.dtype == torch.float32
                or (value.dtype == torch.bfloat16 and len(self.parts) == 1)
            ):
                from quant.kernels.qtip_w2a16 import project_mixed

                with torch.autocast("cuda", enabled=False):
                    return project_mixed(self, value)
        output = [part(value) for part in self.parts]
        result = output[0] if len(output) == 1 else torch.cat(output, dim=-1)
        if self.bias is not None:
            result = result + self.bias.to(result.dtype)
        return result


def install(encoder: Module, packed_payload: dict[str, object]) -> None:
    if packed_payload.get("format") != "yaqa-w2-v1":
        raise ValueError("Unsupported packed YAQA artifact")
    device = next(encoder.parameters()).device
    if device.type != "cuda":
        raise ValueError("Packed YAQA requires CUDA")
    lut = packed_payload["lut"].to(device=device, dtype=torch.float32).contiguous()
    backend = os.environ.get("QTIP_W2A16_BACKEND", "cuda")
    if backend not in {"cuda", "stock"}:
        raise ValueError(f"Unknown QTIP W2A16 backend {backend!r}")
    optimized = backend == "cuda" and torch.cuda.get_device_capability(device) == (
        12,
        0,
    )
    extension()
    transform = hadamard
    if os.environ.get("YAQA_FAST_HADAMARD") == "1":
        from quant.kernels import qtip_fht

        qtip_fht.extension()
        transform = qtip_fht.hadamard
    replacements = []
    for name, parts in packed_payload["layers"].items():
        layer = encoder.get_submodule(name)
        if not isinstance(layer, nn.Linear):
            raise TypeError(f"{name} must be an encoder Linear")
        replacement = PackedLinear(layer, parts, lut, transform)
        if optimized:
            from quant.kernels import qtip_w2a16

            bias = replacement.bias
            if (bias is None or bias.dtype == torch.bfloat16) and all(
                qtip_w2a16.supports(part) for part in replacement.parts
            ):
                for part in replacement.parts:
                    qtip_w2a16.prepare(part)
                replacement._cuda_w2a16 = True
        replacements.append((name, replacement))
    for name, replacement in replacements:
        encoder.set_submodule(name, replacement)
