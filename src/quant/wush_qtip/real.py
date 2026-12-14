"""Packed QTIP weights and packed WUSH activation inference."""

import torch
from torch import Tensor, nn
from torch.nn import Linear, Module

from quant.activation_quantization import linear_modules
from quant.kernels import qtip_fht, wush_mxfp4, wush_qtip_mxfp4
from quant.kernels.qtip_decode import extension as decode_extension
from quant.yaqa.real_quant import PackedLinear

from .stage1 import key, validate_stage1_runtime


class WushQtipLinear(nn.Module):
    def __init__(
        self,
        original: Linear,
        parts: list[dict[str, Tensor] | None],
        lut: Tensor,
        transform: Tensor,
    ) -> None:
        super().__init__()
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.register_buffer(
            "transform",
            transform.to(original.weight.device, torch.bfloat16)
            .reshape(-1, 32)
            .T.contiguous(),
        )
        self.linear = PackedLinear(original, parts, lut, qtip_fht.hadamard)

    def forward(self, value: Tensor) -> Tensor:
        if value.numel() == 0:
            return value.new_empty((*value.shape[:-1], self.out_features))
        rows = value.reshape(-1, self.in_features).to(torch.bfloat16)
        packed, scales = wush_mxfp4.quantize(rows, self.transform)
        unpacked = wush_qtip_mxfp4.extension().unpack(packed, scales.view(torch.uint8))
        return self.linear(unpacked.to(value.dtype).reshape_as(value))


def install(
    encoder: Module, metadata: dict[str, object], payload: dict[str, object]
) -> None:
    activation = metadata["activation_stage"]
    validate_stage1_runtime(encoder, activation, payload["transforms"])
    linears = linear_modules(encoder)
    paths = activation["linear_paths"]
    lut = payload["lut"]
    if set(payload["layers"]) != set(paths) or lut.shape != (512, 2):
        raise ValueError("Invalid WUSH+QTIP packed payload")
    device = next(encoder.parameters()).device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 0):
        raise ValueError("WUSH+QTIP packed inference requires an SM120 CUDA GPU")
    lut = lut.to(device=device, dtype=torch.float32).contiguous()
    wush_mxfp4.extension()
    wush_qtip_mxfp4.extension()
    decode_extension()
    qtip_fht.extension()
    replacements = []
    for path in paths:
        original = linears[path]
        if not path or original.in_features % 128:
            raise ValueError(f"Unsupported WUSH+QTIP Linear: {path}")
        replacements.append(
            (
                path,
                WushQtipLinear(
                    original,
                    payload["layers"][path],
                    lut,
                    payload["transforms"][key(path)],
                ),
            )
        )
    for path, replacement in replacements:
        encoder.set_submodule(path, replacement)

    from quant.kernels.wush_qtip_mxfp4.optimized import install as install_optimized
    from quant.kernels.wush_qtip_mxfp4.optimized import resolve_profile

    profile = resolve_profile(metadata.get("target", ""))
    if profile:
        install_optimized(encoder, profile)
