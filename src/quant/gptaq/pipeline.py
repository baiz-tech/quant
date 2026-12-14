"""Block-sequential GPTAQ with a separate full-precision teacher trajectory."""

from collections.abc import Sequence

import torch
from loguru import logger
from torch import Tensor
from torch.nn import Module

from quant.calibrated.blocks import Layout, block_list, layout
from quant.calibrated.pipeline import capture_blocks, load_calibration, replay
from quant.calibration import Inputs
from quant.gptaq import GPTAQConfig
from quant.gptq.runtime import export_packed


@torch.no_grad()
def capture_teacher(
    block: Module,
    inputs: list[Tensor],
    contexts: list[tuple],
    device: torch.device,
    names: Sequence[str],
) -> tuple[list[Tensor], dict[str, list[Tensor]]]:
    """Capture clean Linear inputs while advancing an unquantized block once."""
    features = {name: [] for name in names}
    handles = []
    for name in names:

        def capture(module: Module, args: tuple[object, ...], name: str = name) -> None:
            features[name].append(args[0].detach().cpu())

        handles.append(block.get_submodule(name).register_forward_pre_hook(capture))
    try:
        outputs = replay(block, inputs, contexts, device)
    finally:
        for handle in handles:
            handle.remove()
    if any(len(values) != len(inputs) for values in features.values()):
        raise ValueError("GPTAQ requires one matching clean Linear call per input")
    return outputs, features


@torch.no_grad()
def quantize_block(
    block: Module,
    spec: Layout,
    inputs: list[Tensor],
    teacher_features: dict[str, list[Tensor]],
    contexts: list[tuple],
    config: GPTAQConfig,
    device: torch.device,
) -> tuple[list[Tensor], dict]:
    """Calibrate each group against the same original full-precision block."""
    diagnostics = {}
    for group in spec.gptq_groups:
        stats, handles = {}, []
        for name in group:
            module = block.get_submodule(name)
            size = (module.in_features, module.in_features)
            stats[name] = {
                "hessian": torch.zeros(size, device=device),
                "delta": torch.zeros(size, device=device),
                "calls": 0,
            }

            def collect(
                module: Module,
                args: tuple[object, ...],
                name: str = name,
                stats: dict[str, object] = stats,
            ) -> None:
                record = stats[name]
                cursor = record["calls"]
                if cursor >= len(teacher_features[name]):
                    raise ValueError(
                        "GPTAQ received an unmatched quantized Linear call"
                    )
                values = args[0].detach()
                clean = teacher_features[name][cursor]
                if values.shape != clean.shape:
                    raise ValueError("GPTAQ clean/quantized input shape mismatch")
                values = values.reshape(-1, values.shape[-1]).float()
                clean = clean.to(device).reshape_as(values).float()
                record["hessian"].addmm_(values.T, values, alpha=2 / len(inputs))
                record["delta"].addmm_(
                    (clean - values).T, values, alpha=2 / len(inputs)
                )
                record["calls"] += 1

            handles.append(module.register_forward_pre_hook(collect))
        try:
            replay(block, inputs, contexts, device)
        finally:
            for handle in handles:
                handle.remove()
        for name in group:
            record = stats.pop(name)
            if record["calls"] != len(teacher_features[name]):
                raise ValueError("GPTAQ did not consume all clean Linear calls")
            module = block.get_submodule(name)
            result, artifact = export_packed(
                module.weight,
                record["hessian"],
                asymmetry=record["delta"],
                alpha=config.alpha,
                bits=4,
                group_size=128,
                block_size=config.block_size,
                symmetric=False,
                damping=config.damping,
                act_order=False,
            )
            if result.shape != module.weight.shape or not torch.isfinite(result).all():
                raise ValueError(f"Invalid GPTAQ weight for {name}")
            diagnostics[name] = artifact
            module.weight.copy_(result)
            del teacher_features[name]
    return replay(block, inputs, contexts, device), diagnostics


@torch.no_grad()
def quantize(
    encoder: Module, config: GPTAQConfig, directory: Inputs, target: str
) -> dict:
    """Export-compatible GPTAQ; preserve source activation precision and biases."""
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return _quantize(encoder, config, directory, target)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32


def _quantize(
    encoder: Module, config: GPTAQConfig, directory: Inputs, target: str
) -> dict:
    calls, _ = load_calibration(directory, target, config.samples)
    prefix, blocks = block_list(encoder)
    device = next(encoder.parameters()).device
    inputs, contexts = capture_blocks(encoder, blocks, calls, device)
    del calls
    teacher_inputs = inputs
    diagnostics = {}
    for index, block in enumerate(blocks):
        spec = layout(block)
        names = [name for group in spec.gptq_groups for name in group]
        # This still-original block sees the clean previous-block outputs.
        # Never replace this teacher stream with the quantized replay stream.
        teacher_inputs, clean_features = capture_teacher(
            block, teacher_inputs, contexts[index], device, names
        )
        inputs, info = quantize_block(
            block, spec, inputs, clean_features, contexts[index], config, device
        )
        for name, record in info.items():
            key = f"{prefix}.{index}.{name}"
            diagnostics[key] = record
        logger.info("GPTAQ block {}/{} completed", index + 1, len(blocks))
    return diagnostics
