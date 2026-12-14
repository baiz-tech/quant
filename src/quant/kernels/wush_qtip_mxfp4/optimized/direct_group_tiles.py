"""Replace three split packed QKV calls with one quantized projection call."""

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from textwrap import dedent
from types import MethodType

from torch.nn import Module


@dataclass
class Reset:
    parent: object
    saved: object

    def remove(self) -> None:
        self.parent.forward = self.saved
        del self.parent._w2a4_direct_qkv


def install(parent: Module, keys: Sequence[str], operation: Callable) -> Reset:
    if keys not in (("query", "key", "value"), ("q_proj", "k_proj", "v_proj")):
        raise ValueError("Unknown QKV projection names")
    fn = type(parent).forward
    source = dedent(inspect.getsource(fn))
    aliases = ("q_packed", "k_packed", "v_packed")
    for key, name in zip(keys, aliases, strict=True):
        call = f"self.{key}(hidden_states)"
        if source.count(call) != 1:
            raise ValueError("Unexpected split QKV calls")
        source = source.replace(call, name)
    marker = (
        "    query_layer = (" if keys[0] == "query" else "    query_states = q_packed"
    )
    if source.count(marker) != 1:
        raise ValueError("Unknown split attention forward")
    source = source.replace(
        marker,
        "    q_packed, k_packed, v_packed = self._w2a4_direct_qkv(hidden_states)\n"
        + marker,
    )
    scope = dict(fn.__globals__)
    # The source is the installed model class; the inserted calls use fixed names.
    exec(compile(source, "w2a4_direct_group_fwd", "exec"), scope)  # noqa: S102
    reset = Reset(parent, parent.forward)
    parent._w2a4_direct_qkv = operation
    parent.forward = MethodType(scope["forward"], parent)
    return reset
