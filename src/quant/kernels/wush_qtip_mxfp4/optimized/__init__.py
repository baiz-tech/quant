"""SM120 WUSH+QTIP fused CUDA backend and encoder-specific dispatch."""

import os
from collections.abc import Callable
from functools import cache
from pathlib import Path
from types import MethodType, ModuleType

import torch
from torch import Tensor
from torch.nn import Module

from quant.kernels import qtip_w2a16, wush_mxfp4

HERE = Path(__file__).resolve().parent
BF16 = torch.bfloat16
PROFILES = ("vjepa2", "vjepa21", "dinov2", "dinov3")
TARGET_PROFILES = {
    "vjepa2-ssv2": "vjepa2",
    "vjepa2-diving48": "vjepa2",
    "vjepa-libero": "vjepa21",
    "vjepa-gr1": "vjepa21",
    "jepa-wam-plus": "vjepa21",
    "roboactualizer-libero": "vjepa21",
    "openvla-google": "dinov2",
    "univla-spatial": "dinov2",
    "univla-calvin": "dinov2",
    "dinov3-imagenet1k": "dinov3",
    "lawam-robotwin": "dinov3",
}


def resolve_profile(target: str) -> str | None:
    """Choose the default kernel profile for the artifact's encoder family."""
    setting = os.environ.get("WUSH_QTIP_CUDA_PROFILE", "auto")
    if setting == "stock":
        return None
    if setting == "auto":
        family = target.removeprefix("base-")
        return family if family in PROFILES else TARGET_PROFILES.get(target)
    if setting not in PROFILES:
        raise ValueError(
            f"Unknown W2A4 CUDA profile {setting!r}; choose auto, stock, or {PROFILES}"
        )
    return setting


@cache
def extension(kind: str) -> ModuleType:
    from torch.utils.cpp_extension import load

    sources = {
        "fused": ("fused_bind.cpp", "fused.cu"),
        "pair": ("bind_pair.cpp", "paired.cu"),
        "pre": ("bind.cpp", "a4_fht.cu"),
        "pack": ("bind_packer.cpp", "packer.cu"),
        "triplet": ("pre3.cpp", "pre3.cu"),
        "post": ("post_tune.cpp", "post_tune.cu"),
        "joint": ("joint_glue.cpp",),
    }
    includes, links = [], []
    flags = ["-O3", "--fmad=false", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__"]
    if kind == "pack":
        source = Path(wush_mxfp4.__file__).resolve().parent / "csrc"
        cutlass = Path(
            os.environ.get(
                "WUSH_CUTLASS_HOME",
                HERE.parents[1] / "cutlass",
            )
        ).resolve()
        includes = [
            str(path)
            for path in (
                HERE / "epilogue_include",
                source / "cutlass_patch",
                source / "include",
                source / "include/cutlass_extensions",
                cutlass / "include",
                cutlass / "tools/util/include",
            )
        ]
        flags = [
            "-O3",
            "-gencode=arch=compute_120a,code=sm_120a",
            "-DTARGET_CUDA_ARCH=120",
            "-DQUTLASS_DISABLE_PYBIND",
            "--expt-relaxed-constexpr",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
        ]
    elif kind == "joint":
        dependencies = (
            wush_mxfp4.extension(),
            extension("fused"),
            qtip_w2a16.extension("decode"),
            qtip_w2a16.extension("triple"),
            extension("triplet"),
            extension("post"),
        )
        for library in dependencies:
            path = Path(library.__file__).resolve()
            links.extend((str(path), f"-Wl,-rpath,{path.parent}"))
    return load(
        f"quantization_wush_qtip_opt_{kind}",
        [str(HERE / source) for source in sources[kind]],
        extra_include_paths=includes,
        extra_ldflags=links,
        extra_cflags=["-O3"],
        extra_cuda_cflags=flags,
    )


def supported(layer: Module) -> bool:
    parts = layer.linear.parts
    return (
        all(qtip_w2a16.supports(p) for p in parts)
        and (
            len(parts) == 1
            or (
                len(parts) == 3
                and all(
                    p.cols == p.rows == 1024
                    and p.lut.data_ptr() == parts[0].lut.data_ptr()
                    for p in parts
                )
            )
        )
        and (layer.linear.bias is None or layer.linear.bias.dtype == BF16)
    )


def _pack(value: Tensor, transform: Tensor) -> tuple[Tensor, Tensor]:
    rows, width = value.shape
    a = value.new_empty((rows, width // 2), dtype=torch.uint8)
    s = value.new_empty(
        ((rows + 127) // 128 * 128, width // 32), dtype=torch.float8_e8m0fnu
    )
    extension("pack").pack_into(a, s, value.contiguous(), transform, 128)
    return a, s.view(torch.uint8)


def _video_runner(
    transform: Tensor, parts: list[Module], bias: Tensor | None, profile: str
) -> Callable:
    sv = torch.cat([p.sv for p in parts])
    joined_su = torch.cat([p.su for p in parts]) if len(parts) == 3 else None

    def run(value: Tensor) -> Tensor:
        x = value.reshape(-1, parts[0].cols)
        a, scales = _pack(x, transform)
        if joined_su is not None:
            rotated = extension("triplet").rotate_triplet(a, scales, joined_su, True)
            w = qtip_w2a16.extension("triple").decode3(
                *(p.codes for p in parts),
                parts[0].lut,
                *(p.scale for p in parts),
                BF16,
            )
            y = torch.bmm(rotated, w.transpose(1, 2))
        else:
            part = parts[0]
            if part.cols == 4096:
                rotated = extension("pre").unpack(a, scales, part.su, 128, False)
            elif profile == "vjepa2":
                rotated = extension("pair").unpack(a, scales, part.su, 64)
            else:
                rotated = extension("fused").transform(a, scales, part.su, True)
            y = qtip_w2a16.project(part, rotated).unsqueeze(0)
        n = parts[0].rows
        tile = (
            256 if n == 4096 else 64 if x.size(0) < 512 else 2 if len(parts) == 3 else 1
        )
        return (
            extension("post")
            .combine(y, sv, bias, tile)
            .reshape(*value.shape[:-1], n * len(parts))
        )

    return run


def _dino_runner(
    transform: Tensor, parts: list[Module], bias: Tensor | None, profile: str
) -> Callable:
    rows = 257 if profile == "dinov2" else 201
    variants = [qtip_w2a16.LAYOUTS.get((rows, p.rows, p.cols), 0) for p in parts]
    return extension("joint").Runner(
        transform,
        bias,
        [p.codes for p in parts],
        [p._scaled_lut for p in parts],
        [p.su for p in parts],
        torch.cat([p.sv for p in parts]),
        parts[0].lut,
        [p.scale for p in parts],
        parts[0].rows,
        rows,
        variants,
        True,
    )


def install(encoder: Module, profile: str) -> int:
    """Install the selected BF16 encoder profile on matching packed layers."""
    from quant.wush_qtip.real import WushQtipLinear

    from .direct_group_tiles import install as install_group

    if profile not in PROFILES:
        raise ValueError(
            f"Unknown W2A4 CUDA profile {profile!r}; choose one of {PROFILES}"
        )
    packed = [
        layer
        for layer in encoder.modules()
        if isinstance(layer, WushQtipLinear) and supported(layer)
    ]
    eligible = {id(layer) for layer in packed}
    for layer in packed:
        for part in layer.linear.parts:
            qtip_w2a16.prepare(part)

    make_runner = _video_runner if profile.startswith("vjepa") else _dino_runner

    def ready(value: Tensor) -> bool:
        return (
            bool(value.numel())
            and not torch.is_grad_enabled()
            and (
                value.dtype == BF16
                or (
                    value.dtype == torch.float32
                    and torch.is_autocast_enabled("cuda")
                    and torch.get_autocast_dtype("cuda") == BF16
                )
            )
            and (
                not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") == BF16
            )
        )

    def attach(layer: Module, run: Callable) -> None:
        def forward_packed(self: Module, value: Tensor) -> Tensor:
            if not ready(value):
                return WushQtipLinear.forward(self, value)
            # BF16 is already the original GEMM dtype for this branch.
            with torch.autocast("cuda", enabled=False):
                return run(value.to(BF16))

        layer.forward = MethodType(forward_packed, layer)

    for layer in packed:
        attach(
            layer,
            make_runner(
                layer.transform, list(layer.linear.parts), layer.linear.bias, profile
            ),
        )

    # Share packing only when all three linears use the identical WUSH transform.
    for parent in encoder.modules():
        for names in (("query", "key", "value"), ("q_proj", "k_proj", "v_proj")):
            group = tuple(getattr(parent, name, None) for name in names)
            if not all(
                id(layer) in eligible
                and layer.in_features == layer.out_features == 1024
                and len(layer.linear.parts) == 1
                for layer in group
            ):
                continue
            first = group[0]
            if not all(
                torch.equal(first.transform, layer.transform) for layer in group[1:]
            ):
                continue
            parts = [layer.linear.parts[0] for layer in group]
            if not all(p.lut.data_ptr() == parts[0].lut.data_ptr() for p in parts):
                continue
            biases = [layer.linear.bias for layer in group]
            bias = (
                None
                if all(b is None for b in biases)
                else torch.cat(
                    [
                        first.transform.new_zeros(1024) if b is None else b
                        for b in biases
                    ]
                )
            )
            run = make_runner(first.transform, parts, bias, profile)

            def project_group(
                value: Tensor, group: tuple[Module, ...] = group, run: Callable = run
            ) -> tuple[Tensor, ...]:
                if not ready(value):
                    return tuple(layer(value) for layer in group)
                with torch.autocast("cuda", enabled=False):
                    return run(value.to(BF16)).chunk(3, dim=-1)

            try:
                install_group(parent, names, project_group)
            except (OSError, TypeError, ValueError, SyntaxError):
                # Unknown upstream source layout still uses the optimized individual linears.
                continue
    return len(packed)
