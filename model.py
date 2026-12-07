
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NB = 6          # sub-bands
D = 40          # per-band stream width
N_STATE = 16    # S4D states per channel
GRU_HID = 48    # GRU hidden size
MIX_HID = 18    # hidden width of the band-mixing MLP
WIN = NB - 1    # relative window: every other band is visible from every band


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        cdt = torch.promote_types(x.dtype, torch.float32)
        xf = x.to(cdt)
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.to(cdt)).to(x.dtype)


class S4D(nn.Module):
    """Diagonal state-space layer (S4D-Lin init, zero-order hold), applied as a causal FFT convolution."""

    def __init__(self, d, n, dt_min=0.01, dt_max=0.5):
        super().__init__()
        self.log_dt = nn.Parameter(torch.rand(d) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        self.logA_re = nn.Parameter(torch.full((d, n), math.log(0.5)))
        self.A_im = nn.Parameter(math.pi * torch.arange(n, dtype=torch.float32).repeat(d, 1))
        self.C = nn.Parameter(torch.randn(d, n, 2) / math.sqrt(n))
        self.D = nn.Parameter(torch.ones(d))

    def forward(self, u):  # (N, L, d)
        L = u.shape[1]
        cdt = torch.promote_types(u.dtype, torch.float32)
        x = u.transpose(1, 2).to(cdt)
        dt = self.log_dt.to(cdt).exp()
        A = torch.complex(-self.logA_re.to(cdt).exp(), self.A_im.to(cdt))
        C = torch.view_as_complex(self.C.to(cdt).contiguous())
        dtA = A * dt[:, None]
        coef = C * (dtA.exp() - 1) / A
        t = torch.arange(L, device=u.device, dtype=cdt)
        K = 2 * (coef[..., None] * (dtA[..., None] * t).exp()).sum(1).real  # (d, L)
        n = 1 << (2 * L - 1).bit_length()  # power of two >= 2L-1 (fast cuFFT size); zero padding keeps it causal
        y = torch.fft.irfft(torch.fft.rfft(x, n=n) * torch.fft.rfft(K, n=n), n=n)[..., :L]
        y = y + self.D.to(cdt)[:, None] * x
        return y.transpose(1, 2).to(u.dtype)


class S4DBlock(nn.Module):
    """norm -> (value, gate) -> causal depthwise conv(4) -> silu -> S4D -> * silu(gate) -> out, residual."""

    def __init__(self, d, n):
        super().__init__()
        self.norm = RMSNorm(d)
        self.inp = nn.Linear(d, 2 * d, bias=False)
        self.conv = nn.Conv1d(d, d, 4, groups=d)
        self.ssm = S4D(d, n)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x):  # (N, L, d)
        v, g = self.inp(self.norm(x)).chunk(2, dim=-1)
        v = self.conv(F.pad(v.transpose(1, 2), (3, 0))).transpose(1, 2)  # left padding only: causal
        v = self.ssm(F.silu(v))
        return x + self.out(v * F.silu(g))


class GRUBlock(nn.Module):
    """norm -> GRU -> linear projection back to the stream width, residual."""

    def __init__(self, d, hid):
        super().__init__()
        self.norm = RMSNorm(d)
        self.rnn = nn.GRU(d, hid, batch_first=True)
        self.proj = nn.Linear(hid, d, bias=False)

    def forward(self, x):  # (N, L, d)
        y, _ = self.rnn(self.norm(x))
        return x + self.proj(y)


class BandMix(nn.Module):
    """Per slot: each band reads its left and right neighbours and the mean over all bands (MLP, residual)."""

    def __init__(self, d, hid):
        super().__init__()
        self.norm = RMSNorm(d)
        self.fc1 = nn.Linear(4 * d, hid)
        self.fc2 = nn.Linear(hid, d)

    def forward(self, h):  # (B, NB, L, d)
        u = self.norm(h)
        z = torch.zeros_like(u[:, :1])
        left = torch.cat([z, u[:, :-1]], dim=1)    # band k sees band k-1 (zeros at the edge)
        right = torch.cat([u[:, 1:], z], dim=1)    # band k sees band k+1
        g = u.mean(dim=1, keepdim=True).expand_as(u)
        return h + self.fc2(F.gelu(self.fc1(torch.cat([left, u, right, g], dim=-1))))


class BandModel(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.d = d
        nrel = 2 * WIN + 1
        self.inp = nn.Linear(2 * nrel, d)                       # relative bits + valid flags -> d
        self.band_emb = nn.Parameter(torch.randn(NB, d) * 0.1)  # which band this stream is
        self.s4d1 = S4DBlock(d, N_STATE)
        self.mix1 = BandMix(d, MIX_HID)
        self.gru = GRUBlock(d, GRU_HID)
        self.s4d2 = S4DBlock(d, N_STATE)
        self.mix2 = BandMix(d, MIX_HID)
        self.s4d3 = S4DBlock(d, N_STATE)
        self.norm = RMSNorm(d)
        self.bit_head = nn.Linear(d, 1)                         # per-band busy score, shared over bands
        self.joint = nn.Linear(d, 64)                           # joint correction from the band mean

        self.register_buffer("shifts", torch.arange(NB), persistent=False)
        j = torch.arange(NB)[:, None] + torch.arange(-WIN, WIN + 1)[None, :]       # (NB, nrel)
        self.register_buffer("rel_idx", j.clamp(0, NB - 1), persistent=False)
        self.register_buffer("rel_mask", ((j >= 0) & (j < NB)).to(torch.float32), persistent=False)
        codes = ((torch.arange(64)[None, :] >> torch.arange(NB)[:, None]) & 1).to(torch.float32) * 2 - 1
        self.register_buffer("codes_t", codes, persistent=False)                   # (NB, 64)

    def _time(self, block, h):  # apply a temporal block to every band stream: (B, NB, L, d) -> (B, NB, L, d)
        B, nb, L, d = h.shape
        return block(h.reshape(B * nb, L, d)).reshape(B, nb, L, d)

    def forward(self, x):  # x: (B, L) int64 -> (B, L, 64)
        dt = self.inp.weight.dtype
        bits = ((x.unsqueeze(-1) >> self.shifts) & 1).to(dt)       # (B, L, NB)
        m = self.rel_mask.to(dt)                                    # (NB, nrel)
        rel = bits[..., self.rel_idx] * m                           # (B, L, NB, nrel)
        feat = torch.cat([rel, m.expand_as(rel)], dim=-1)           # (B, L, NB, 2 nrel)
        h = self.inp(feat) + self.band_emb.to(dt)                   # (B, L, NB, d)
        h = h.permute(0, 2, 1, 3).contiguous()                      # (B, NB, L, d)

        h = self._time(self.s4d1, h)
        h = self.mix1(h)
        h = self._time(self.gru, h)
        h = self._time(self.s4d2, h)
        h = self.mix2(h)
        h = self._time(self.s4d3, h)

        f = self.norm(h)                                            # (B, NB, L, d)
        s = self.bit_head(f).squeeze(-1).transpose(1, 2)            # (B, L, NB)
        logits = self.joint(f.mean(dim=1))                          # (B, L, 64)
        return logits + s @ self.codes_t.to(s.dtype)


def build_model():
    return BandModel()


def count_params(m):
    return sum(v.numel() for k, v in m.state_dict().items() if not k.endswith("num_batches_tracked"))
