"""Packed W4A16 GPTQ export and Marlin encoder Linear replacement."""

import torch
from torch import Tensor, nn
from torch.nn import Linear, Module

from quant.gptq.quantize import quantize_weight
from quant.kernels.marlin import operators

GROUP_SIZE = 128


def _pack_last_axis(codes: Tensor) -> Tensor:
    words = codes.to(torch.int32).reshape(*codes.shape[:-1], -1, 8)
    shifts = torch.arange(0, 32, 4, device=codes.device, dtype=torch.int32)
    return (words << shifts).sum(dim=-1, dtype=torch.int32).contiguous()


@torch.no_grad()
def export_packed(
    weight: Tensor, hessian: Tensor, **kwargs: object
) -> tuple[Tensor, dict]:
    """Return the floating reference and a CPU packed artifact from one solve."""
    reference, codes, scales, zeros = quantize_weight(
        weight, hessian, return_codes=True, **kwargs
    )
    n, k = codes.shape
    group_count = (k + GROUP_SIZE - 1) // GROUP_SIZE
    # Use whole K groups and 128-column N tiles, with zero-valued padding.
    padded_k = group_count * GROUP_SIZE
    padded_n = (n + 127) // 128 * 128
    padded_codes = torch.zeros(
        (padded_n, padded_k), device=codes.device, dtype=codes.dtype
    )
    padded_codes[:n, :k] = codes
    if padded_k != k:
        padded_codes[:n, k:] = zeros[:, -1:].to(codes.dtype)
    padded_scales = torch.ones((group_count, padded_n), device=scales.device)
    padded_scales[:, :n] = scales.T
    padded_zeros = torch.zeros(
        (group_count, padded_n), device=zeros.device, dtype=torch.uint8
    )
    padded_zeros[:, :n] = zeros.T.to(torch.uint8)
    return reference, {
        "qweight": _pack_last_axis(padded_codes).T.contiguous().cpu(),
        "scales": padded_scales.cpu(),
        "zeros": _pack_last_axis(padded_zeros).cpu(),
        "group_size": GROUP_SIZE,
        "in_features": k,
        "out_features": n,
    }


def _unpack_last_axis(words: Tensor) -> Tensor:
    shifts = torch.arange(0, 32, 4, device=words.device, dtype=torch.int32)
    return ((words.unsqueeze(-1) >> shifts) & 15).flatten(-2)


def _permute_values(values: Tensor, *, single: bool = False) -> Tensor:
    if single:
        permutation = [
            2 * i + j for i in range(4) for j in (0, 1, 8, 9, 16, 17, 24, 25)
        ]
    else:
        permutation = [i + 8 * j for i in range(8) for j in range(8)]
    indices = torch.tensor(permutation, device=values.device)
    return (
        values.reshape(-1, len(permutation)).index_select(1, indices).reshape_as(values)
    )


class MarlinLinear(nn.Module):
    def __init__(self, linear: Linear, artifact: dict[str, object]) -> None:
        super().__init__()
        device, dtype = linear.weight.device, linear.weight.dtype
        if device.type != "cuda":
            raise RuntimeError("True GPTQ requires CUDA")
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        if (
            artifact["in_features"],
            artifact["out_features"],
            artifact["group_size"],
        ) != (self.in_features, self.out_features, GROUP_SIZE):
            raise ValueError("Packed GPTQ artifact shape or group size mismatch")
        if dtype == torch.float32:
            dtype = torch.bfloat16
        self._operators, self._gemm = operators(dtype)
        scales = artifact["scales"].to(device=device, dtype=dtype)
        self.padded_k = scales.shape[0] * GROUP_SIZE
        self.padded_n = scales.shape[1]
        if (self.padded_k, self.padded_n) != (
            (self.in_features + GROUP_SIZE - 1) // GROUP_SIZE * GROUP_SIZE,
            (self.out_features + 127) // 128 * 128,
        ):
            raise ValueError("Packed GPTQ artifact has invalid padded shape")
        self.register_buffer(
            "scales", _permute_values(scales, single=scales.shape[0] == 1)
        )
        zeros = _permute_values(_unpack_last_axis(artifact["zeros"].to(device)))
        interleave = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], device=device)
        zeros = zeros.reshape(-1, 8).index_select(1, interleave).reshape_as(zeros)
        self.register_buffer("qzeros", _pack_last_axis(zeros))
        empty = torch.empty(0, dtype=torch.int32, device=device)
        packed = self._operators.gptq_marlin_repack(
            artifact["qweight"].to(device), empty, self.padded_k, self.padded_n, 4
        )
        self.register_buffer("qweight", packed)
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.register_buffer(
            "workspace",
            torch.zeros(max(128, sms), dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "bias", None if linear.bias is None else linear.bias.detach()
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.in_features or not x.is_floating_point():
            raise ValueError(
                "Marlin input must be floating point with matching features"
            )
        a = x.reshape(-1, self.in_features).to(self.scales.dtype).contiguous()
        if self.padded_k != self.in_features:
            a = torch.nn.functional.pad(a, (0, self.padded_k - self.in_features))
        # vllm::kU4.id(): 0 exponent bits and 4 mantissa bits, unsigned, no bias.
        out = self._gemm(
            a,
            None,
            self.qweight,
            None,
            self.scales,
            None,
            self.qzeros,
            None,
            None,
            self.workspace,
            (1 << 50) | 1024,
            a.shape[0],
            self.padded_n,
            self.padded_k,
            True,
            False,
            True,
            False,
        )[:, : self.out_features]
        out = out.to(x.dtype)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*x.shape[:-1], self.out_features)


@torch.no_grad()
def install_packed(encoder: Module, layer_artifacts: dict[str, dict]) -> Module:
    if not layer_artifacts:
        raise ValueError("Empty packed GPTQ encoder")
    replacements = {}
    for name, artifact in layer_artifacts.items():
        original = encoder.get_submodule(name)
        if not isinstance(original, nn.Linear):
            raise TypeError(f"Packed GPTQ expected a Linear at {name}")
        replacements[name] = MarlinLinear(original, artifact)
    for name, replacement in replacements.items():
        encoder.set_submodule(name, replacement)
    return encoder
