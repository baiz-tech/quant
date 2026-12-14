"""Shared scoped installation mechanics for encoder activation runtimes."""

import weakref
from collections.abc import Callable, Sequence

import torch
from torch.nn import Linear, Module


class _ActivationHookHandle:
    """Remove both the PyTorch hook and this helper's installation marker."""

    def __init__(
        self, handle: torch.utils.hooks.RemovableHandle, module: Module, owner: str
    ) -> None:
        self._handle = handle
        self._module = weakref.ref(module)
        self._owner = owner
        self._removed = False

    def remove(self) -> None:
        if self._removed:
            return
        self._removed = True
        self._handle.remove()
        module = self._module()
        if (
            module is not None
            and getattr(module, "_encoder_activation_quantization", None) == self._owner
        ):
            delattr(module, "_encoder_activation_quantization")


def linear_modules(encoder: Module) -> dict[str, Linear]:
    return {
        name: module
        for name, module in encoder.named_modules()
        if isinstance(module, torch.nn.Linear)
    }


def _install_hooks(
    modules: dict[str, Linear],
    paths: Sequence[str],
    factory: Callable,
    *,
    owner: str,
    pre: bool,
) -> list[_ActivationHookHandle]:
    paths = list(paths)
    if len(set(paths)) != len(paths) or not set(paths) <= modules.keys():
        raise ValueError("Invalid or duplicate encoder runtime paths")
    if any(
        hasattr(modules[path], "_encoder_activation_quantization") for path in paths
    ):
        raise ValueError("Encoder activation quantization is already installed")
    handles = []
    try:
        for path in paths:
            module = modules[path]
            register = (
                module.register_forward_pre_hook
                if pre
                else module.register_forward_hook
            )
            handles.append(
                _ActivationHookHandle(
                    register(factory(path), with_kwargs=True), module, owner
                )
            )
            module._encoder_activation_quantization = owner
    except Exception:
        for handle in handles:
            handle.remove()
        raise
    return handles


def install_input_hooks(
    encoder: Module, paths: Sequence[str], transform: Callable, *, owner: str
) -> list[_ActivationHookHandle]:
    """Install Linear input transforms: transform(value, module, path)."""

    def factory(path: str) -> Callable:
        def hook(
            module: Module, args: tuple[object, ...], kwargs: dict[str, object]
        ) -> tuple[tuple, dict] | None:
            if args:
                value = args[0]
                if not isinstance(value, torch.Tensor):
                    raise TypeError("Linear input must be a tensor")
                return (transform(value, module, path), *args[1:]), kwargs
            if "input" not in kwargs or not isinstance(kwargs["input"], torch.Tensor):
                raise TypeError("Linear input must be a tensor")
            return args, {**kwargs, "input": transform(kwargs["input"], module, path)}

        return hook

    return _install_hooks(
        linear_modules(encoder), paths, factory, owner=owner, pre=True
    )
