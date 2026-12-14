# Derived from jepa/qtip_lib; upstream QTIP/YAQA, GPL-3.0.
import math

import torch
from torch import Tensor, nn


def quantlut_sym(tlut: Tensor, L: int, nbits: int) -> Tensor:
    with torch.no_grad():
        lut = torch.arange(1 << L, device=tlut.device)
        lut = (lut + 1) * lut
        sflp = 1 - ((lut >> 15) & 1) * 2
        lut = (lut >> (16 - nbits - 1)) & ((1 << nbits) - 1)
    lut = tlut[lut]
    lut[:, 0] = lut[:, 0] * sflp
    return lut


class bitshift_codebook(nn.Module):
    def __init__(
        self,
        L: int = 16,
        K: int = 2,
        V: int = 2,
        tlut_bits: int = 16,
        decode_mode: str = "lut",
        tlut: Tensor = None,
    ) -> None:
        super().__init__()
        self.idx_dtype = torch.int32
        self.opt_scale = 1

        self.L = L
        self.K = K
        self.V = V
        self.tlut_bits = tlut_bits
        self.decode_mode = decode_mode

        if decode_mode != "quantlut_sym" or tlut is None:
            raise ValueError("An explicit symmetric QTIP codebook is required")
        self.register_buffer("tlut", tlut)
        self.register_buffer("lut", quantlut_sym(tlut, L, tlut_bits).T.contiguous())

        self.fakeinf = torch.tensor(torch.inf)

        self.register_buffer("sumdelta", torch.arange(2 ** (K * V)) << (L - K * V))
        self.sumdelta = self.sumdelta.view(1, 1, -1)

        self.register_buffer("state", torch.arange(2**L).unsqueeze(0))
        self.register_buffer(
            "state_cand",
            (self.state >> (K * V))[0, :: 2 ** (K * V)].unsqueeze(-1) + self.sumdelta,
        )
        self.register_buffer("recons_state", self.recons(self.state))

        self.version = 0

    def recons(self, encoded: Tensor, **kwargs: object) -> Tensor:
        return self.lut[:, encoded.int().to(self.lut.device)].to(encoded.device)

    def update(self, cost: Tensor, thing: Tensor) -> tuple[Tensor, Tensor]:
        state_err = (self.recons_state - thing.unsqueeze(-1)).square().sum(dim=0)
        cand_cost = torch.gather(
            cost.unsqueeze(-2).expand(-1, self.state_cand.shape[1], -1),
            -1,
            self.state_cand.expand(len(cost), -1, 2 ** (self.K * self.V)),
        )
        best = torch.min(cand_cost, dim=-1)
        cost = state_err + best.values.unsqueeze(-1).expand(
            -1, -1, 2 ** (self.K * self.V)
        ).reshape(state_err.shape)
        prev_state = torch.gather(
            self.state_cand.expand(thing.shape[1], -1, -1),
            -1,
            best.indices.unsqueeze(-1),
        )[..., 0]
        return prev_state, cost

    def viterbi(self, X: Tensor, overlap: Tensor | None = None) -> Tensor:
        T, B = X.shape
        assert T % self.V == 0
        # cost is (B, 2**L)
        cost = (self.recons_state - X[: self.V].unsqueeze(-1)).square().sum(dim=0)

        if overlap is not None:
            mask = torch.ones(B, 2**self.L, device=X.device) * self.fakeinf
            allow = (overlap << (self.K * self.V)).unsqueeze(-1) + torch.arange(
                2 ** (self.K * self.V)
            ).to(X.device).view(1, 1, -1)
            mask.scatter_(1, allow[0], 0)
            cost = torch.min(cost + mask, self.fakeinf)

        from_state = torch.zeros(
            T // self.V,
            B,
            2 ** (self.L - self.K * self.V),
            dtype=self.state.dtype,
            device=self.state.device,
        )

        for i in range(1, T // self.V):
            from_state[i], cost = self.update(cost, X[i * self.V : (i + 1) * self.V])

        if overlap is not None:
            mask = torch.ones(B, 2**self.L, device=X.device) * self.fakeinf
            allow = overlap.unsqueeze(-1) + self.sumdelta.unsqueeze(0)
            mask.scatter_(1, allow[0, 0], 0)
            cost = torch.min(cost + mask, self.fakeinf)

        final_state = torch.zeros(T // self.V, B, dtype=self.idx_dtype, device=X.device)
        final_state[T // self.V - 1] = torch.argmin(cost, dim=-1)
        for i in range(T // self.V - 1, 0, -1):
            final_state[i - 1] = torch.gather(
                from_state[i],
                -1,
                (final_state[i].to(torch.int64).unsqueeze(-1)) >> (self.K * self.V),
            )[..., 0]
        return final_state

    def quantize_seq(
        self, X: Tensor, overlap: Tensor | None = None, **kwargs: object
    ) -> Tensor:
        T, NO = X.shape
        bs = min(2 ** (24 - self.L), NO)
        pad_amt = math.ceil(NO / bs) * bs - NO
        X = torch.nn.functional.pad(X, (0, pad_amt))
        T, N = X.shape
        X = X.reshape(T, N // bs, bs).transpose(0, 1).contiguous()
        if overlap is not None:
            overlap = torch.nn.functional.pad(overlap, (0, pad_amt))
            overlap = overlap.reshape(N // bs, bs)

        Qidxs = torch.zeros(
            N // bs, T // self.V, bs, dtype=self.idx_dtype, device=X.device
        )
        for i in range(len(X)):
            b_overlap = None if overlap is None else overlap[i]
            Qidxs[i] = self.viterbi(X[i], overlap=b_overlap)
        Qidxs = Qidxs.transpose(0, 1).reshape(T // self.V, N)[:, :NO]
        return Qidxs

    def quantize(self, X: Tensor, **kwargs: object) -> tuple[Tensor, Tensor]:
        X = X.T.contiguous().to(torch.float16)
        T = X.shape[0]
        roll_X = torch.roll(X, T // (2 * self.V) * self.V, 0)
        state = self.quantize_seq(roll_X, overlap=None)
        overlap = state[T // (2 * self.V)] >> self.K * self.V
        state = self.quantize_seq(X, overlap=overlap)
        hatX = self.recons(state).transpose(0, 1).reshape(X.shape)
        return hatX.T.contiguous().to(X.device), state.T.contiguous().to(X.device)

    def pack_trellis(self, trellis: Tensor) -> Tensor:
        # T is really T // self.V here
        B, T = trellis.shape
        bf = torch.zeros(
            B,
            T * self.K * self.V + self.L - self.K * self.V,
            dtype=bool,
            device=trellis.device,
        )
        bf[:, : self.L] = (
            trellis[:, 0].unsqueeze(-1)
            & (
                2 ** torch.arange(self.L, device=trellis.device).flip(dims=(-1,))
            ).unsqueeze(0)
        ) > 0
        K_mask = 2 ** torch.arange(self.K * self.V, device=trellis.device).flip(
            dims=(-1,)
        ).unsqueeze(0)
        for i in range(1, T):
            assert (
                (trellis[:, i - 1] & ((1 << (self.L - self.K * self.V)) - 1))
                == (trellis[:, i] >> (self.K * self.V))
            ).all()
            bf[
                :, (self.L + (i - 1) * self.K * self.V) : (self.L + i * self.K * self.V)
            ] = (
                (trellis[:, i] & ((1 << (self.K * self.V)) - 1)).unsqueeze(-1) & K_mask
            ) > 0

        bf = bf[:, : -(self.L - self.K * self.V)]
        pad_amt = math.ceil(T * self.K * self.V / 16) * 16 - T * self.K * self.V
        bf = torch.nn.functional.pad(bf, (0, pad_amt)).reshape(
            -1, (T * self.K * self.V + pad_amt) // 16, 16
        )

        uint_mask = (
            (2 ** torch.arange(16, dtype=torch.int32, device=bf.device))
            .flip(dims=(-1,))
            .unsqueeze(0)
            .unsqueeze(0)
        )
        bf_sum = (bf.to(torch.int32) * uint_mask).sum(dim=-1)
        return bf_sum.to(torch.uint16)

    def unpack_trellis(
        self, packed: list[dict[str, Tensor] | None] | None, T: int
    ) -> Tensor:
        packed = packed.view(torch.uint16).to(torch.int32)
        uint_mask = (
            (2 ** torch.arange(16, dtype=torch.int32, device=packed.device))
            .flip(dims=(-1,))
            .unsqueeze(0)
            .unsqueeze(0)
        )
        bf = (packed.unsqueeze(-1) & uint_mask) > 0
        pad_amt = math.ceil(T * self.K / 16) * 16 - T * self.K
        bf = bf.reshape(-1, (T * self.K + pad_amt))[:, : T * self.K]
        bf = torch.concat([bf, bf[:, : self.L - self.K * self.V]], dim=-1)
        L_mask = (
            2
            ** torch.arange(self.L, dtype=torch.int32, device=packed.device).flip(
                dims=(-1,)
            )
        ).unsqueeze(0)
        K_mask = (
            2
            ** torch.arange(
                self.K * self.V, dtype=torch.int32, device=packed.device
            ).flip(dims=(-1,))
        ).unsqueeze(0)
        trellis = torch.zeros(
            bf.shape[0], T // self.V, dtype=torch.int32, device=bf.device
        )
        trellis[:, 0] = (bf[:, : self.L].int() * L_mask).sum(dim=-1)
        for i in range(1, T // self.V):
            trellis[:, i] = (
                (trellis[:, i - 1] << (self.K * self.V)) & ((1 << self.L) - 1)
            ) + (
                bf[
                    :, self.L + (i - 1) * self.K * self.V : self.L + i * self.K * self.V
                ].int()
                * K_mask
            ).sum(dim=-1)

        return trellis
