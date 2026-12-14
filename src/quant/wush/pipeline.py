"""Encoder-only WUSH calibration and export; official closed-form WUSH + GPTQ."""

from collections.abc import Callable
from dataclasses import asdict

import torch
from loguru import logger
from torch import Tensor
from torch.nn import Module

from quant.activation_quantization import install_input_hooks, linear_modules
from quant.calibrated.blocks import block_list, layout
from quant.calibrated.pipeline import capture_blocks, load_calibration, replay
from quant.calibration import Inputs
from quant.wush.quantize import WUSHConfig

from .quantize import SPECTRAL_DIAGNOSTICS, apply_transform, fp4_qdq, quantize_weight
from .runtime import TRANSFORM_BUFFER, descriptor, state_key


@torch.no_grad()
def _quantize_impl(
    encoder: Module, config: WUSHConfig, directory: Inputs, target: str
) -> dict:
    SPECTRAL_DIAGNOSTICS.clear()
    calls, manifest_hash = load_calibration(directory, target, config.samples)
    linears = linear_modules(encoder)
    if not linears:
        raise ValueError("Encoder contains no Linear modules")
    if any(
        hasattr(m, TRANSFORM_BUFFER) or hasattr(m, "_encoder_activation_quantization")
        for m in linears.values()
    ):
        raise ValueError("Encoder already has activation runtime")
    if any(m.in_features % config.group_size for m in linears.values()):
        raise ValueError(
            "WUSH requires all Linear input dimensions divisible by group size"
        )
    device = next(encoder.parameters()).device
    prefix, blocks = block_list(encoder)
    specs = [layout(block) for block in blocks]
    inputs, contexts = capture_blocks(encoder, blocks, calls, device)
    counts, observations, pending, state, conditions = {}, {}, {}, {}, {}

    def transform_input(value: Tensor, module: Module, path: str) -> Tensor:
        return fp4_qdq(
            apply_transform(value, getattr(module, TRANSFORM_BUFFER)), config.format
        )[0].to(value.dtype)

    for block_index, (block, spec) in enumerate(zip(blocks, specs, strict=True)):
        stats, handles = {}, []

        def collector(path: str, stats: dict[str, object] = stats) -> Callable:
            def collect(
                target_module: Module,
                args: tuple[object, ...],
                kwargs: dict[str, object],
            ) -> None:
                value = args[0] if args else kwargs.get("input")
                if (
                    not isinstance(value, torch.Tensor)
                    or value.numel() == 0
                    or value.shape[-1] != target_module.in_features
                ):
                    raise ValueError(f"Invalid WUSH calibration input: {path}")
                x = value.detach().reshape(-1, target_module.in_features).float()
                gram = x.T @ x
                stats[path] = stats[path] + gram if path in stats else gram
                counts[path] = counts.get(path, 0) + x.shape[0]
                observations[path] = observations.get(path, 0) + 1

            return collect

        try:
            for local, module in block.named_modules():
                if isinstance(module, torch.nn.Linear):
                    path = f"{prefix}.{block_index}.{local}"
                    handles.append(
                        module.register_forward_pre_hook(
                            collector(path), with_kwargs=True
                        )
                    )
            replay(block, inputs, contexts[block_index], device)
        finally:
            for handle in handles:
                handle.remove()
        for group in spec.gptq_groups:
            paths = [f"{prefix}.{block_index}.{local}" for local in group]
            if not all(p in stats for p in paths):
                raise ValueError("Conditional Linear execution in WUSH block")
            modules = [linears[p] for p in paths]
            h = stats[paths[0]] / counts[paths[0]]
            for p in paths[1:]:
                if counts[p] != counts[paths[0]] or not torch.allclose(
                    stats[p] / counts[p], h
                ):
                    raise ValueError(
                        "Fused WUSH input group has differing activation Hessians"
                    )
            weights = torch.cat([m.weight for m in modules], 0)
            weight, t = quantize_weight(weights, h, config)
            if not torch.isfinite(weight).all() or not torch.isfinite(t).all():
                raise ValueError(f"Nonfinite WUSH output: {paths}")
            singular = torch.linalg.svdvals(t)
            condition = float((singular[:, 0] / singular[:, -1]).max())
            for path, module, part in zip(
                paths,
                modules,
                weight.split([m.out_features for m in modules]),
                strict=True,
            ):
                module.weight.copy_(part)
                module.register_buffer(TRANSFORM_BUFFER, t.detach().clone())
                pending[path] = True
                state[state_key(path, TRANSFORM_BUFFER)] = t
                conditions[path] = condition
                stats.pop(path)
            install_input_hooks(encoder, paths, transform_input, owner="wush")
        inputs = replay(block, inputs, contexts[block_index], device)
        logger.info("WUSH {} block {}/{}", target, block_index + 1, len(blocks))
    paths = sorted(pending)
    extra = {
        "config": asdict(config),
        "changed_weights": [state_key(p, "weight") for p in paths],
        "inactive_linears": sorted(set(linears) - set(paths)),
        "inactive_reason": "Not executed in original encoder calibration; original weights preserved",
        "activation_quantization": descriptor(paths, config),
        "activation_transforms": [],
        "calibration_samples": config.samples,
        "calibration_manifest_sha256": manifest_hash,
        "calibration_directory": directory.digest,
        "calibration_observations": observations,
        "calibration_token_counts": counts,
        "hessian_normalization": "sum X^T X / flattened input token rows (vendor HessianWrapper convention)",
        "transform_condition_max": conditions,
        "transform_decomposition_dtype": "float64",
        "fp32_spectral_failures": list(SPECTRAL_DIAGNOSTICS),
        "tf32_allowed": torch.backends.cuda.matmul.allow_tf32,
        "transform_storage_bytes": sum(
            t.numel() * t.element_size() for t in state.values()
        ),
        "replay": "vendor block-sequential: all current-block original Linear inputs on previously quantized block outputs; fused shared-input groups; quantized outputs propagated",
        "scope_detail": "Only encoder Linear weights transformed and fake quantized; FP32 input transform buffers + dynamic group FP4 activation QDQ; all bias/norm/patch convolution unchanged",
        "references": {
            "vendor": "vendor/WUSH",
            "commit": "0b69f66cb88aae673d63ae8b5fd96ac751c5a957",
            "license": "Apache-2.0",
            "url": "https://github.com/IST-DASLab/WUSH",
            "adaptation": "FP64 transform decomposition, FP32 stored transforms and QDQ; native Linear compute; no actual low-bit kernels; zero Gram uses identity damping; no trainable parameters",
        },
    }
    return extra


@torch.no_grad()
def quantize(
    encoder: Module, config: WUSHConfig, directory: Inputs, target: str
) -> dict:
    """Save, disable and restore TF32 for reproducible FP32 calibration math."""
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        result = _quantize_impl(encoder, config, directory, target)
        result["calibration_precision"] = {
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "previous_matmul_allow_tf32": old_matmul,
            "previous_cudnn_allow_tf32": old_cudnn,
            "restored_after_export": True,
        }
        return result
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn
