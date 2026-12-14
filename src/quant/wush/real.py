"""Packed WUSH W4A4 encoder export and QUTLASS inference."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn import Linear, Module

from quant.kernels import wush_mxfp4

from .runtime import (
    TRANSFORM_BUFFER,
    _validate_descriptor,
    state_key,
    validate_runtime,
)

_MAGNITUDES = (0, 0.5, 1, 1.5, 2, 3, 4, 6)


def pack_weight(weight: Tensor) -> tuple[Tensor, Tensor]:
    """Recover exact MXFP4 weights from dequantized WUSH GPTQ coefficients."""
    blocks = weight.float().unflatten(-1, (-1, 32))
    peak = blocks.abs().amax(-1)
    exponent = torch.where(peak == 0, 0, (peak / 2).log2().ceil()).clamp(-127, 127)
    scale = exponent.exp2().mul_(1 / 3)
    levels = blocks.new_tensor(_MAGNITUDES)
    boundaries = (levels[:-1] + levels[1:]) / 2
    code = torch.bucketize((blocks.abs() / scale[..., None]).contiguous(), boundaries)
    decoded = torch.copysign(levels[code] * scale[..., None], blocks)
    if not torch.equal(decoded.flatten(-2).to(weight.dtype), weight):
        raise ValueError("WUSH fake weights do not round-trip through E2M1/E8M0")
    nibbles = (
        (code | (blocks.signbit().to(torch.int64) << 3)).flatten(-2).to(torch.uint8)
    )
    return nibbles[:, 0::2] | (nibbles[:, 1::2] << 4), (exponent + 127).to(torch.uint8)


def _aligned(value: Tensor) -> int:
    return (value + 127) // 128 * 128


@torch.no_grad()
def pack_encoder(
    encoder: Module, metadata: dict[str, object], fake_state: dict[str, Tensor]
) -> dict[str, Tensor]:
    config, linears, paths = _validate_descriptor(encoder, metadata)
    if config.format != "mxfp4":
        raise ValueError("Packed WUSH requires MXFP4")
    validate_runtime(encoder, metadata, fake_state)
    packed = {}
    for path in paths:
        module = linears[path]
        key = state_key(path, TRANSFORM_BUFFER)
        weight = fake_state[state_key(path, "weight")]
        if weight.shape != module.weight.shape or weight.dtype != module.weight.dtype:
            raise ValueError(f"Unexpected WUSH fake weight shape or dtype: {path}")
        n, k = module.weight.shape
        packed[key] = fake_state[key]
        codes, scales = pack_weight(weight)
        packed[state_key(path, "qweight")] = F.pad(
            codes, (0, (_aligned(k) - k) // 2, 0, _aligned(n) - n)
        )
        packed[state_key(path, "weight_scale")] = wush_mxfp4.block_scales(scales)
    return packed


class WUSHLinear(nn.Module):
    def __init__(
        self, original: Linear, codes: Tensor, scales: Tensor, transform: Tensor
    ) -> None:
        super().__init__()
        device = original.weight.device
        self.in_features = original.in_features
        self.out_features = original.out_features
        padded_groups = _aligned(self.in_features) // 32 - transform.size(0)
        transform = F.pad(transform, (0, 0, 0, 0, 0, padded_groups))
        self.register_buffer(
            "transform",
            transform.to(device, torch.bfloat16).reshape(-1, 32).T.contiguous(),
        )
        self.register_buffer("qweight", codes.to(device))
        self.register_buffer("weight_scale", scales.to(device))
        self.register_buffer(
            "alpha", torch.tensor(1 / 9, dtype=torch.float32, device=device)
        )
        self.register_parameter("bias", original.bias)
        self.train(original.training)

    def forward(self, value: Tensor) -> Tensor:
        dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else value.dtype
        )
        value_2d = value.reshape(-1, self.in_features).to(torch.bfloat16)
        if value_2d.size(0) == 0:
            return value.new_empty((*value.shape[:-1], self.out_features), dtype=dtype)
        value_2d = F.pad(value_2d, (0, _aligned(self.in_features) - self.in_features))
        codes, scales = wush_mxfp4.quantize(value_2d, self.transform)
        output = (
            wush_mxfp4.extension()
            .matmul(
                codes,
                self.qweight,
                wush_mxfp4.block_scales(scales.view(torch.uint8)).view(
                    torch.float8_e8m0fnu
                ),
                self.weight_scale.view(torch.float8_e8m0fnu),
                self.alpha,
            )[:, : self.out_features]
            .to(dtype)
        )
        if self.bias is not None:
            output = output + self.bias.to(dtype)
        return output.reshape(*value.shape[:-1], self.out_features)


@torch.no_grad()
def install_encoder(
    encoder: Module, metadata: dict[str, object], state: dict[str, Tensor]
) -> Module:
    config, linears, paths = _validate_descriptor(encoder, metadata)
    if config.format != "mxfp4" or "" in paths:
        raise ValueError("Packed WUSH requires named MXFP4 encoder Linears")
    expected = set(validate_runtime(encoder, metadata, state))
    replacements = []
    for path in paths:
        module = linears[path]
        device = module.weight.device
        if device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 0):
            raise ValueError("The WUSH kernel build requires an SM120 GPU")
        n, k = _aligned(module.out_features), _aligned(module.in_features)
        keys = state_key(path, "qweight"), state_key(path, "weight_scale")
        expected.update(keys)
        codes, scales = (state[key] for key in keys)
        if (
            codes.dtype != torch.uint8
            or codes.shape != (n, k // 2)
            or scales.dtype != torch.uint8
            or scales.shape != (n * k // 32,)
            or (scales == 255).any()
        ):
            raise ValueError(f"Invalid packed MXFP4 tensors: {path}")
        replacements.append(
            (
                path,
                WUSHLinear(
                    module, codes, scales, state[state_key(path, TRANSFORM_BUFFER)]
                ),
            )
        )
    if set(state) != expected:
        raise ValueError("Unexpected packed WUSH tensors")
    wush_mxfp4.extension()
    for path, module in replacements:
        encoder.set_submodule(path, module)
    return encoder
