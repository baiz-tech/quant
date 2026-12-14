from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import Module

from quant.calibrated.blocks import device_tree, first_output
from quant.calibration import Inputs


def load_calibration(
    directory: Inputs, target: str, count: int
) -> tuple[list[dict], str]:
    return directory.calls[:count], directory.digest


@torch.no_grad()
def capture_blocks(
    encoder: Module,
    blocks: Sequence[Module],
    calls: list[dict[str, object]],
    device: torch.device,
) -> tuple[list[Tensor], list[list[tuple]]]:
    """Keep first-block inputs and per-call positional/mask context, on CPU."""
    contexts = [[] for _ in blocks]
    inputs = []
    handles = []
    for index, block in enumerate(blocks):

        def capture(
            module: Module,
            args: tuple[object, ...],
            kwargs: dict[str, object],
            index: int = index,
        ) -> None:
            if not args or not isinstance(args[0], torch.Tensor):
                raise ValueError("Unsupported block input convention")
            contexts[index].append(device_tree((args[1:], kwargs), "cpu"))
            if index == 0:
                inputs.append(args[0].detach().cpu())

        handles.append(block.register_forward_pre_hook(capture, with_kwargs=True))
    try:
        for call in calls:
            encoder(
                *device_tree(call["args"], device),
                **device_tree(call["kwargs"], device),
            )
    finally:
        for handle in handles:
            handle.remove()
    if any(len(value) != len(calls) for value in contexts):
        raise ValueError("Unexpected conditional/repeated block execution")
    return inputs, contexts


def replay(
    block: Module, inputs: list[Tensor], contexts: list[tuple], device: torch.device
) -> list[Tensor]:
    outputs = []
    for value, (args, kwargs) in zip(inputs, contexts, strict=True):
        output = block(
            value.to(device), *device_tree(args, device), **device_tree(kwargs, device)
        )
        outputs.append(first_output(output).detach().cpu())
    return outputs
