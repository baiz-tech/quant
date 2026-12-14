"""Packed INT8 SmoothQuant encoder export and inference."""

import torch
from torch import Tensor, nn
from torch.nn import Linear, Module

from quant.kernels.smoothquant_int8 import scaled_int_mm

from .runtime import SCALE_BUFFER, _validate_descriptor, state_key, validate_runtime


@torch.no_grad()
def pack_encoder(
    encoder: Module, metadata: dict[str, object], fake_state: dict[str, Tensor]
) -> dict[str, Tensor]:
    """Quantize original weights using the calibrated input scales."""
    config, linears, paths = _validate_descriptor(encoder, metadata)
    if config.smooth_only:
        raise ValueError("Packed INT8 inference requires weight quantization")
    validate_runtime(encoder, metadata, fake_state)
    packed = {}
    for path in paths:
        module = linears[path]
        key = state_key(path, SCALE_BUFFER)
        scale = fake_state[key]
        weight = module.weight.detach().float() * scale.to(module.weight.device)
        step = weight.abs().amax(dim=1) / 127
        step = torch.where(step == 0, 1.0, step)
        packed[key] = scale.cpu().contiguous()
        packed[state_key(path, "qweight")] = (
            (weight / step[:, None]).round().clamp(-127, 127).to(torch.int8).cpu()
        )
        packed[state_key(path, "weight_scale")] = step.cpu().contiguous()
    return packed


class SmoothQuantLinear(nn.Module):
    """Keep weights in INT8 and accumulate CUDA GEMMs in INT32."""

    def __init__(
        self,
        original: Linear,
        qweight: Tensor,
        weight_scale: Tensor,
        input_scale: Tensor,
    ) -> None:
        super().__init__()
        self.in_features = original.in_features
        self.out_features = original.out_features
        device = original.weight.device
        self.register_buffer("qweight", qweight.to(device=device))
        self.register_buffer("weight_scale", weight_scale.to(device=device))
        self.register_buffer("input_scale", input_scale.to(device=device))
        self.register_parameter("bias", original.bias)
        self.train(original.training)

    def forward(self, input: Tensor) -> Tensor:
        return scaled_int_mm(
            input, self.qweight, self.weight_scale, self.input_scale, self.bias
        )


def install_encoder(
    encoder: Module, metadata: dict[str, object], packed_state: dict[str, Tensor]
) -> Module:
    """Replace calibrated encoder Linears after validating the full inventory."""
    config, linears, paths = _validate_descriptor(encoder, metadata)
    if config.smooth_only:
        raise ValueError("Packed INT8 inference requires weight quantization")
    scale_keys = validate_runtime(encoder, metadata, packed_state)
    expected = set(scale_keys)
    replacements = []
    for path in paths:
        module = linears[path]
        qkey = state_key(path, "qweight")
        skey = state_key(path, "weight_scale")
        expected.update((qkey, skey))
        qweight, step = packed_state[qkey], packed_state[skey]
        if qweight.dtype != torch.int8 or qweight.shape != module.weight.shape:
            raise ValueError(f"Invalid packed weight: {path}")
        if (
            step.dtype != torch.float32
            or step.shape != (module.out_features,)
            or not torch.isfinite(step).all()
            or not (step > 0).all()
        ):
            raise ValueError(f"Invalid packed weight scale: {path}")
        replacements.append(
            (
                path,
                SmoothQuantLinear(
                    module, qweight, step, packed_state[state_key(path, SCALE_BUFFER)]
                ),
            )
        )
    if set(packed_state) != expected:
        raise ValueError("Unexpected packed SmoothQuant tensors")
    for path, module in replacements:
        if not path:
            raise ValueError("A standalone Linear cannot be replaced in place")
        encoder.set_submodule(path, module)
    return encoder
