# Derived from jepa/qtip_lib; upstream QTIP/YAQA, GPL-3.0.
from types import SimpleNamespace

import torch
from torch import Tensor
from torch.nn import Module

from .misc import clean

_PERMUTE = torch.arange(256).reshape(2, 8, 2, 4, 2).permute(1, 3, 2, 0, 4).flatten()
_INV_PERMUTE = torch.zeros(256, dtype=torch.int64)
_INV_PERMUTE[_PERMUTE] = torch.arange(256)


def LDLQ(
    Wr: Tensor,
    L: Tensor,
    cb: Module,
    args: SimpleNamespace,
    buf_cols: int = 128,
    for_kernel: bool = True,
) -> tuple[Tensor, Tensor]:
    if for_kernel:
        assert args.td_x == 16 and args.td_y == 16
    buf_cols = max(buf_cols, args.td_y)
    trellissz = args.td_x * args.td_y
    (m, n) = Wr.shape
    assert buf_cols % args.td_y == 0
    assert n % buf_cols == 0
    assert args.td_y % args.V == 0
    buf_size = buf_cols // args.td_y

    hatWr_T = torch.zeros(n, m, dtype=L.dtype, device=L.device)
    Qidxs_T = torch.zeros(n // args.V, m, dtype=cb.idx_dtype, device=L.device)

    device = Wr.device
    Wr = Wr.cpu()
    clean()
    Wr_T = Wr.T.contiguous().to(device)

    # quip
    prod_cache = torch.zeros(n, m, dtype=Wr_T.dtype, device=Wr_T.device)
    for cur_col in range(n // args.td_y, 0, -buf_size):
        b_Wr_T = Wr_T[args.td_y * (cur_col - buf_size) : args.td_y * cur_col]
        b_hatWr_T = hatWr_T[args.td_y * (cur_col - buf_size) : args.td_y * cur_col]
        b_L = L[args.td_y * (cur_col - buf_size) : args.td_y * cur_col].contiguous()
        b_prod = prod_cache[args.td_y * (cur_col - buf_size) : args.td_y * cur_col]
        b_Qidxs_T = Qidxs_T[
            args.td_y * (cur_col - buf_size) // args.V : args.td_y * cur_col // args.V
        ]
        L_offset = args.td_y * (cur_col - buf_size)
        for i in reversed(range(buf_size)):
            WXWX = (
                b_Wr_T[args.td_y * i : args.td_y * (i + 1)]
                + b_L[
                    args.td_y * (i + 1) :,
                    L_offset + args.td_y * i : L_offset + args.td_y * (i + 1),
                ].T
                @ (b_Wr_T[args.td_y * (i + 1) :] - b_hatWr_T[args.td_y * (i + 1) :])
                + b_prod[args.td_y * i : args.td_y * (i + 1)]
            )
            if trellissz > -1:
                WXWXshape = WXWX.shape
                thing = WXWX.T.reshape(-1, trellissz)
                if for_kernel:
                    thing = thing[..., _PERMUTE]
                q_out = cb.quantize(thing)
                if for_kernel:
                    thing = q_out[0][..., _INV_PERMUTE].reshape(
                        WXWXshape[1], WXWXshape[0]
                    )
                else:
                    thing = q_out[0].reshape(WXWXshape[1], WXWXshape[0])
                idxs = q_out[1].reshape(WXWXshape[1], WXWXshape[0] // args.V)
                b_hatWr_T[args.td_y * i : args.td_y * (i + 1)] = thing.T
                b_Qidxs_T[args.td_y // args.V * i : args.td_y // args.V * (i + 1)] = (
                    idxs.T
                )
            else:
                q_out = cb.quantize(WXWX.T)
                b_hatWr_T[args.td_y * i : args.td_y * (i + 1)] = q_out[0].T
                b_Qidxs_T[args.td_y // args.V * i : args.td_y // args.V * (i + 1)] = (
                    q_out[1].T
                )

        prod_cache += b_L.T @ (b_Wr_T - b_hatWr_T)
        hatWr_T[args.td_y * (cur_col - buf_size) : args.td_y * cur_col] = b_hatWr_T

    del b_Wr_T, b_hatWr_T, b_L, b_prod, L_offset, prod_cache
    clean()
    return hatWr_T.T.contiguous(), Qidxs_T.T.contiguous()


def LDLQ_2hess(
    W: Tensor,
    Lin: Tensor,
    Lout: Tensor,
    td_x: int,
    td_y: int,
    V: int,
    cb: Module,
    for_kernel: bool = True,
) -> tuple[Tensor, Tensor]:
    # YAQA two-sided Kronecker rounding visits tiles along anti-diagonals.
    if for_kernel:
        assert td_x == td_y == 16
    m, n = W.shape
    hatW = torch.zeros_like(W)
    Qidxs = torch.zeros(m, n // V, dtype=cb.idx_dtype, device=W.device)
    assert m % td_x == 0 and n % td_y == 0 and td_y % V == 0
    starts = [
        *[(m // td_x - i - 1, n // td_y - 1) for i in range(m // td_x)],
        *[(0, n // td_y - i - 1) for i in range(n // td_y)],
    ]

    for i in range(m // td_x + n // td_y):
        target = []
        target_idx = []
        start = starts[i]
        jm, jn = start
        while 0 <= jm < m // td_x and 0 <= jn < n // td_y:
            thing = W[jm * td_x : (jm + 1) * td_x, jn * td_y : (jn + 1) * td_y] + (
                Lout[jm * td_x :, jm * td_x : (jm + 1) * td_x].T
                @ (W[jm * td_x :, jn * td_y :] - hatW[jm * td_x :, jn * td_y :])
                @ Lin[jn * td_y :, jn * td_y : (jn + 1) * td_y]
                + Lout[jm * td_x :, jm * td_x : (jm + 1) * td_x].T
                @ (
                    W[jm * td_x :, jn * td_y : (jn + 1) * td_y]
                    - hatW[jm * td_x :, jn * td_y : (jn + 1) * td_y]
                )
                + (
                    W[jm * td_x : (jm + 1) * td_x, jn * td_y :]
                    - hatW[jm * td_x : (jm + 1) * td_x, jn * td_y :]
                )
                @ Lin[jn * td_y :, jn * td_y : (jn + 1) * td_y]
            )
            target.append(thing)
            target_idx.append((jm, jn))
            jm += 1
            jn -= 1

        target = torch.stack(target, dim=0).reshape(-1, td_x * td_y)
        if for_kernel:
            qtarget, targetidx = cb.quantize(target[..., _PERMUTE])
            qtarget = qtarget[..., _INV_PERMUTE].reshape(-1, td_x, td_y)
        else:
            qtarget, targetidx = cb.quantize(target)
            qtarget = qtarget.reshape(-1, td_x, td_y)
        targetidx = targetidx.reshape(-1, td_x, td_y // V)

        for j in range(len(target_idx)):
            jm, jn = target_idx[j]
            hatW[jm * td_x : (jm + 1) * td_x, jn * td_y : (jn + 1) * td_y] = qtarget[j]
            Qidxs[
                jm * td_x : (jm + 1) * td_x, jn * td_y // V : (jn + 1) * td_y // V
            ] = targetidx[j]
    return hatW, Qidxs
