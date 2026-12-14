"""Transformer block layouts shared by V-JEPA 2/2.1 and DINOv2/v3."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import Module


@dataclass
class Layout:
    attention: str
    inputs: tuple[str, ...]
    value: str
    output: str
    first: str
    second: str
    activation: str

    @property
    def gptq_groups(self) -> list[tuple[str, ...]]:
        return [self.inputs, (self.output,), (self.first,), (self.second,)]


def block_list(encoder: Module) -> tuple[str, Module]:
    for name in ("layer", "blocks"):
        value = getattr(encoder, name, None)
        if isinstance(value, (torch.nn.ModuleList, torch.nn.Sequential)):
            return name, value
    raise ValueError(f"Unsupported encoder block container {type(encoder)}")


def layout(block: Module) -> Layout:
    attn = "attention" if hasattr(block, "attention") else "attn"
    module = getattr(block, attn)
    if hasattr(module, "qkv"):
        inputs = (attn + ".qkv",)
        value, output = inputs[0], attn + ".proj"
    elif hasattr(module, "query"):
        inputs = tuple(attn + "." + n for n in ("query", "key", "value"))
        value, output = inputs[-1], attn + ".proj"
    else:
        inputs = tuple(attn + "." + n for n in ("q_proj", "k_proj", "v_proj"))
        value, output = inputs[-1], attn + ".o_proj"
    if hasattr(block.mlp, "gate_proj"):
        raise ValueError("Gated MLP requires a separate activation scaling layout")
    if hasattr(block.mlp, "fc1"):
        first, second = "mlp.fc1", "mlp.fc2"
        activation = "mlp.activation" if hasattr(block.mlp, "activation") else "mlp.act"
    else:
        first, second, activation = "mlp.up_proj", "mlp.down_proj", "mlp.act_fn"
    result = Layout(attn, inputs, value, output, first, second, activation)
    actual = {n for n, m in block.named_modules() if isinstance(m, torch.nn.Linear)}
    if actual != set(sum(result.gptq_groups, ())):
        raise ValueError(f"Unsupported Linear layout: {actual}")
    return result


def first_output(output: object) -> Tensor:
    return output[0] if isinstance(output, tuple) else output


def device_tree(value: object, device: torch.device) -> object:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: device_tree(v, device) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(device_tree(v, device) for v in value)
    if isinstance(value, list):
        return [device_tree(v, device) for v in value]
    return value
