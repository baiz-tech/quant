"""WUSH floating-weight activation stage for composable encoder quantization."""

import math
from collections.abc import Callable

import torch
from loguru import logger
from torch import Tensor
from torch.nn import Module

from quant.activation_quantization import install_input_hooks, linear_modules
from quant.calibrated.blocks import block_list, layout
from quant.calibrated.pipeline import capture_blocks, load_calibration, replay
from quant.calibration import Inputs
from quant.wush.quantize import apply_transform, dampen, fp4_qdq, wush_transform

BUFFER = "_a4w2_wush_transform"


def key(path: str, name: str = BUFFER) -> str:
    return f"{path}.{name}" if path else name


def normalize_config(config: dict[str, object]) -> dict:
    result = {"samples": 32, "seed": 7, "format": "mxfp4", "damping": 0.01}
    unknown = set(config) - set(result)
    if unknown:
        raise ValueError(f"Unknown WUSH activation options: {sorted(unknown)}")
    result.update(config)
    if result["format"] != "mxfp4":
        raise ValueError("WUSH composition currently requires MXFP4 group 32")
    if not isinstance(result["samples"], int) or result["samples"] < 1:
        raise ValueError("Positive integer calibration samples required")
    if not math.isfinite(result["damping"]) or result["damping"] <= 0:
        raise ValueError("Positive finite damping required")
    return result


@torch.no_grad()
def floating_transform(
    weight: Tensor, hessian: Tensor, damping: float = 0.01
) -> tuple[Tensor, Tensor]:
    """Full floating W only: no low-bit grid, clipping, or GPTQ error feedback."""
    if weight.ndim != 2 or weight.shape[1] % 32:
        raise ValueError("WUSH requires matrix weights with group-32 input width")
    width = weight.shape[1]
    if hessian.shape != (width, width):
        raise ValueError("WUSH Hessian shape mismatch")
    if not torch.isfinite(weight).all() or not torch.isfinite(hessian).all():
        raise ValueError("WUSH inputs must be finite")
    outputs, transforms = [], []
    for start in range(0, width, 32):
        block = weight[:, start : start + 32].double()
        gram_w = dampen(block.T @ block / block.shape[0], damping)
        gram_x = dampen(
            hessian[start : start + 32, start : start + 32].double(), damping
        )
        transform = wush_transform(gram_w, gram_x).float()
        singular = torch.linalg.svdvals(transform)
        if (
            not torch.isfinite(transform).all()
            or singular[-1] <= 0
            or singular[0] / singular[-1] > 1e8
        ):
            raise ValueError("WUSH transform singular or ill-conditioned")
        compensated = torch.linalg.solve(transform.double().T, block.T).T
        outputs.append(compensated)
        transforms.append(transform)
    return torch.cat(outputs, 1).to(weight.dtype), torch.stack(transforms)


def runtime_input(value: Tensor, module: Module, path: str) -> Tensor:
    transformed = apply_transform(value, getattr(module, BUFFER)).to(value.dtype)
    if getattr(module, "_a4w2_quantization_disabled", False):
        return transformed
    hard = fp4_qdq(transformed, "mxfp4")[0]
    return hard


def validate_stage1_runtime(
    encoder: Module, metadata: dict[str, object], state: dict[str, Tensor]
) -> set[str]:
    config = normalize_config(metadata["config"])
    if config != metadata["config"] or metadata.get("activation_method") != "wush":
        raise ValueError("Invalid WUSH activation descriptor")
    linears = linear_modules(encoder)
    paths = metadata["linear_paths"]
    if not paths or paths != sorted(set(paths)) or not set(paths) <= linears.keys():
        raise ValueError("Invalid WUSH Linear paths")
    expected = {key(p) for p in paths}
    if set(metadata["runtime_buffers"]) != expected:
        raise ValueError("Invalid WUSH runtime buffer list")
    if {k for k in state if k.rsplit(".", 1)[-1].startswith("_a4w2_wush_")} != expected:
        raise ValueError("Unexpected or missing WUSH buffers")
    for path in paths:
        module, value = linears[path], state[key(path)]
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.float32
            or value.shape != (module.in_features // 32, 32, 32)
            or module.in_features % 32
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Invalid WUSH transform: {path}")
        singular = torch.linalg.svdvals(value.float())
        if (singular[:, -1] <= 0).any() or (
            singular[:, 0] / singular[:, -1] > 1e8
        ).any():
            raise ValueError(f"Ill-conditioned WUSH transform: {path}")
    return expected


@torch.no_grad()
def prepare_stage1(
    encoder: Module, config: dict[str, object], directory: Inputs, target: str
) -> dict:
    config = normalize_config(config)
    linears = linear_modules(encoder)
    if not linears or any(m.in_features % 32 for m in linears.values()):
        raise ValueError("WUSH requires encoder Linears with group-32 input widths")
    if any(
        hasattr(m, BUFFER) or hasattr(m, "_encoder_activation_quantization")
        for m in linears.values()
    ):
        raise ValueError("Encoder already has activation runtime")
    calls, manifest_hash = load_calibration(directory, target, config["samples"])
    device = next(encoder.parameters()).device
    prefix, blocks = block_list(encoder)
    specs = [layout(block) for block in blocks]
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    handles, changed, originals, conditions, counts = [], [], {}, {}, {}
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        inputs, contexts = capture_blocks(encoder, blocks, calls, device)
        for index, (block, spec) in enumerate(zip(blocks, specs, strict=True)):
            stats, collectors = {}, []

            def collect(path: str, stats: dict[str, object] = stats) -> Callable:
                def hook(
                    target_module: Module,
                    args: tuple[object, ...],
                    kwargs: dict[str, object],
                ) -> tuple[tuple, dict] | None:
                    x = (
                        (args[0] if args else kwargs["input"])
                        .detach()
                        .reshape(-1, target_module.in_features)
                        .float()
                    )
                    if not x.numel():
                        raise ValueError(f"Empty WUSH calibration input: {path}")
                    gram = x.T @ x
                    stats[path] = stats.get(path, 0) + gram
                    counts[path] = counts.get(path, 0) + x.shape[0]

                return hook

            try:
                for local, module in block.named_modules():
                    if isinstance(module, torch.nn.Linear):
                        path = f"{prefix}.{index}.{local}"
                        collectors.append(
                            module.register_forward_pre_hook(
                                collect(path), with_kwargs=True
                            )
                        )
                replay(block, inputs, contexts[index], device)
            finally:
                for handle in collectors:
                    handle.remove()
            for group in spec.gptq_groups:
                paths = [f"{prefix}.{index}.{p}" for p in group]
                if not all(p in stats for p in paths):
                    if not any(p in stats for p in paths):
                        continue
                    raise ValueError("Conditional WUSH shared-input group")
                h = stats[paths[0]] / counts[paths[0]]
                if any(
                    counts[p] != counts[paths[0]]
                    or not torch.allclose(stats[p] / counts[p], h)
                    for p in paths[1:]
                ):
                    raise ValueError("WUSH shared-input Hessians differ")
                modules = [linears[p] for p in paths]
                weight, transform = floating_transform(
                    torch.cat([m.weight for m in modules], 0), h, config["damping"]
                )
                condition = float(torch.linalg.cond(transform).max())
                for path, module, part in zip(
                    paths,
                    modules,
                    weight.split([m.out_features for m in modules]),
                    strict=True,
                ):
                    originals[path] = module.weight.detach().cpu().clone()
                    module.weight.copy_(part)
                    module.register_buffer(BUFFER, transform.detach().clone())
                    changed.append(path)
                    conditions[path] = condition
                    stats.pop(path)
                handles.extend(
                    install_input_hooks(
                        encoder, paths, runtime_input, owner="a4w2_wush"
                    )
                )
            inputs = replay(block, inputs, contexts[index], device)
            logger.info("WUSH A-only {} block {}/{}", target, index + 1, len(blocks))
        paths = sorted(changed)
        return {
            "activation_method": "wush",
            "config": config,
            "linear_paths": paths,
            "runtime_buffers": [key(p) for p in paths],
            "changed_weights": [key(p, "weight") for p in paths],
            "inactive_linears": sorted(set(linears) - set(paths)),
            "calibration_directory": directory.digest,
            "calibration_manifest_sha256": manifest_hash,
            "calibration_token_counts": counts,
            "transform_condition_max": conditions,
            "weight_quantization": False,
            "weight_clipping": False,
            "gptq_error_feedback": False,
            "replay": "all current-block inputs on previous A-only block outputs",
            "references": {
                "vendor": "vendor/WUSH",
                "commit": "0b69f66cb88aae673d63ae8b5fd96ac751c5a957",
                "license": "Apache-2.0",
            },
            "fisher_adaptation": "hard MXFP4 forward; explicit identity STE backward only for task Fisher",
        }
    except Exception:
        for handle in handles:
            handle.remove()
        for path in changed:
            linears[path].weight.copy_(originals[path].to(linears[path].weight.device))
            delattr(linears[path], BUFFER)
        raise
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn
