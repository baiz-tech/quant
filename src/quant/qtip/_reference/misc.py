# Derived from jepa/qtip_lib; upstream QTIP/YAQA, GPL-3.0.
import gc

import torch


def clean() -> None:
    gc.collect()
    torch.cuda.empty_cache()
