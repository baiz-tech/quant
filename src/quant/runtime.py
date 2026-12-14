"""Decode packed tensors independently of calibration and source checkpoints."""

import torch
from torch import nn

from .packed_encoder.artifact import decode_payload


def rotated_weight(part: dict, lut: torch.Tensor) -> torch.Tensor:
    words = part["codes"].long() & 65535
    window = (words << 16) | words.roll(-1, 1)
    state = (
        window.unsqueeze(-1) >> torch.arange(16, 0, -4, device=words.device)
    ) & 65535
    hashed = state * (state + 1)
    values = lut[(hashed >> 6) & 511].float()
    values[..., 0] *= 1 - 2 * ((hashed >> 15) & 1)
    su, sv = part["su"], part["sv"]
    n, k = sv.numel(), su.numel()
    rotated = (
        values.reshape(n // 16, k // 16, 16, 16).transpose(1, 2).reshape(n, k)
        * part["scale"]
    )
    return rotated


def trellis(part: dict, lut: torch.Tensor) -> torch.Tensor:
    from .qtip.transforms import hadamard

    rotated = rotated_weight(part, lut)
    su, sv = part["su"], part["sv"]
    return (hadamard((hadamard(rotated) / su).T) / sv).T.contiguous()


def mxfp4(codes: torch.Tensor, scales: torch.Tensor, n: int, k: int) -> torch.Tensor:
    r, c = codes.shape
    raw = (
        scales.reshape(-1, 32, 4, 4)
        .transpose(1, 2)
        .reshape(r // 128, c // 64, 128, 4)
        .transpose(1, 2)
        .reshape(r, -1)
    )
    bits = torch.stack([codes & 15, codes >> 4], -1).flatten(1).long()
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=codes.device)
    val = levels[bits & 7] * (1 - 2 * (bits >> 3))
    return (val * ((raw.float() - 127).exp2() / 3).repeat_interleave(32, 1))[:n, :k]


def int4(layer: dict) -> torch.Tensor:
    from .gptq.runtime import _unpack_last_axis

    codes = _unpack_last_axis(layer["qweight"].T)
    zeros = _unpack_last_axis(layer["zeros"]).T.repeat_interleave(128, 1)
    return ((codes - zeros) * layer["scales"].T.repeat_interleave(128, 1))[
        : layer["out_features"], : layer["in_features"]
    ]


def activation_mx(x: torch.Tensor, transform: torch.Tensor) -> torch.Tensor:
    """Mirror the SM120 BF16 transform with FP32 accumulation and E8M0 exponent extraction."""
    from .wush.quantize import apply_transform

    with torch.autocast(x.device.type, enabled=False):
        if x.is_cuda:
            # BF16 tensor cores accumulate in a different order from FP32 SIMT.
            # A single changed E2M1 tie can propagate through subsequent blocks.
            groups = x.bfloat16().reshape(-1, x.size(-1) // 32, 32)
            blocks = (
                torch.bmm(
                    groups.transpose(0, 1),
                    transform.bfloat16().transpose(1, 2),
                    out_dtype=torch.float32,
                )
                .transpose(0, 1)
                .reshape(*x.shape[:-1], -1, 32)
            )
        else:
            blocks = apply_transform(x.bfloat16(), transform.bfloat16()).unflatten(
                -1, (-1, 32)
            )
        exponent = (
            (blocks.abs().amax(-1, keepdim=True) + 1e-8).view(torch.int32) & 0x7F800000
        ).view(torch.float32)
        value = blocks / exponent * 3
        mag = value.abs()
        quant = torch.where(
            mag <= 2,
            (mag * 2).round() * 0.5,
            torch.where(mag <= 4, mag.round(), (mag * 0.5).round() * 2),
        ).clamp_max(6)
        return (torch.copysign(quant, value) * exponent).flatten(-2)


class ReferenceLinear(nn.Linear):
    def joint_projection(
        self, scaled: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        from .qtip.transforms import hadamard

        # Keep the trellis basis through the GEMM. Folding both rotations into
        # dense weights would discard two BF16 rounding boundaries.
        x = (scaled / 3).bfloat16().float()
        values = []
        with torch.autocast(x.device.type, enabled=False):
            for su, sv, w in zip(
                self.su, self.sv, self.weight.chunk(len(self.su)), strict=True
            ):
                rotated = hadamard(x * su).bfloat16()
                y = nn.functional.linear(rotated, w.bfloat16())
                values.append((hadamard(y.float()) * sv).bfloat16())
            result = torch.cat(values, dim=-1)
            if self.bias is not None:
                result = result + self.bias.bfloat16()
            return result.to(dtype)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "smooth"):
            from .smoothquant.quantize import int8_qdq

            input = int8_qdq(input.float() / self.smooth).to(input.dtype)
        if hasattr(self, "transform"):
            scaled = activation_mx(input, self.transform)
            if self.joint:
                return self.joint_projection(
                    scaled,
                    torch.get_autocast_dtype(input.device.type)
                    if torch.is_autocast_enabled(input.device.type)
                    else input.dtype,
                )
            else:
                # The hardware GEMM applies 1/9 after accumulation and adds bias in the output dtype.
                dtype = (
                    torch.get_autocast_dtype(input.device.type)
                    if torch.is_autocast_enabled(input.device.type)
                    else input.dtype
                )
                with torch.autocast(input.device.type, enabled=False):
                    output = (
                        (
                            nn.functional.linear(scaled, self.weight.float() * 3)
                            * (1 / 9)
                        )
                        .bfloat16()
                        .to(dtype)
                    )
                    return output if self.bias is None else output + self.bias.to(dtype)
        return super().forward(input)


@torch.no_grad()
def install(model: nn.Module, meta: dict, state: dict, cuda: bool) -> None:
    method = meta["method"]
    detail = meta["detail"]
    payload = decode_payload(detail["payload"], state) if "payload" in detail else {}
    if cuda:
        if method in {"qtip-yaqa", "wush-qtip"}:
            # The optimized BF16 epilogue reads BF16 bias. Preserve native patch and norm precision.
            for name in meta["layers"]:
                layer = model.get_submodule(name)
                if layer.bias is not None:
                    layer.bias = nn.Parameter(
                        layer.bias.bfloat16(), requires_grad=False
                    )
        if method == "smoothquant":
            from .smoothquant.real import install_encoder

            install_encoder(model, detail, state)
        elif method == "gptaq":
            from .gptq.runtime import install_packed

            install_packed(model, payload["layers"])
        elif method == "wush":
            from .wush.real import install_encoder

            install_encoder(model, detail, state)
        elif method == "wush-qtip":
            from .wush_qtip.real import install as joint

            joint(model, detail, payload)
        else:
            from .yaqa.real_quant import install as yaqa

            yaqa(model, payload)
        return
    for name in meta["layers"]:
        layer = model.get_submodule(name)
        device = layer.weight.device
        n, k = layer.weight.shape
        layer.__class__ = ReferenceLinear
        layer.joint = method == "wush-qtip"
        if method == "smoothquant":
            layer.register_buffer(
                "smooth", state[name + "._smoothquant_scale"].to(device)
            )
            weight = state[name + ".qweight"] * state[name + ".weight_scale"][:, None]
        elif method == "gptaq":
            weight = int4(payload["layers"][name])
        elif method == "wush":
            layer.register_buffer(
                "transform", state[name + "._wush_transform"].to(device)
            )
            weight = mxfp4(
                state[name + ".qweight"].to(device),
                state[name + ".weight_scale"].to(device),
                n,
                k,
            )
        else:
            if method == "wush-qtip":
                layer.register_buffer(
                    "transform",
                    payload["transforms"][name + "._a4w2_wush_transform"].to(device),
                )
            parts = payload["layers"][name]
            decoder = trellis
            if layer.joint:
                decoder = rotated_weight
                for key, width in (("su", k), ("sv", n // len(parts))):
                    signs = torch.stack(
                        [
                            part[key].to(device)
                            if part is not None
                            else torch.ones(width, device=device)
                            for part in parts
                        ]
                    )
                    layer.register_buffer(key, signs)
            weight = torch.cat(
                [
                    decoder(
                        {k: v.to(device) for k, v in part.items()},
                        payload["lut"].to(device),
                    )
                    if part is not None
                    else torch.zeros(n // len(parts), k, device=device)
                    for part in parts
                ]
            )
        layer.weight.copy_(weight)
