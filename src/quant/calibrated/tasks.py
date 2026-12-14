"""Parameter ownership for task-calibrated encoder algorithms."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch


@contextmanager
def requested_full_precision() -> Iterator[dict]:
    """Request FP32 matmul precision while preserving caller backend settings."""
    import os

    previous_matmul = torch.backends.cuda.matmul.allow_tf32
    previous_cudnn = torch.backends.cudnn.allow_tf32
    information = {
        "requested_matmul_allow_tf32": False,
        "requested_cudnn_allow_tf32": False,
        "previous_matmul_allow_tf32": previous_matmul,
        "previous_cudnn_allow_tf32": previous_cudnn,
        "environment_override": os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"),
    }
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        yield information
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_matmul
        torch.backends.cudnn.allow_tf32 = previous_cudnn
