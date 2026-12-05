"""Faster modes of stablekl.logits_kl; use them through stablekl.logits_kl(teacher, student, mode=...).

mode="fast"      one pass in float64 with a 4-term series; no error-free compensation and no guarded branches.
mode="adaptive"  the fast pass for every row, then the strict path (mode="strict", stablekl/logits.py) for the
                 rows the fast pass flags: a non-finite intermediate, heavy cancellation in the normaliser, a range
                 of logit differences above 30, or a student logit range above 690 (student probabilities that
                 underflow in float64).
Both return exactly zero value and gradient for identical logits.  compiled=True runs the fast pass through
torch.compile, which fuses its element-wise operations into a few kernels.
"""
import torch
from .logits import LogitsKL, _round_once

_SMALL = 1e-3
_C0, _C1, _C2, _C3 = 1 / 2, 1 / 3, 1 / 8, 1 / 30      # (k + 1) / (k + 2)!


def _core(a, c):
    """Rows of KL in float64, d rows / d student (unscaled), and the per-row flag for the strict path."""
    A = a.double()
    C = c.double()
    u = A - C
    u = u - torch.gather(u, -1, C.argmax(-1, keepdim=True))      # centre: a common offset between the two rows drops out
    q = torch.softmax(C, -1)
    crange = C.amax(-1) - C.amin(-1)
    del A, C
    E = torch.expm1(u)
    S = (q * E).sum(-1, keepdim=True)
    w = u - torch.log1p(S)
    Ew = torch.expm1(w)
    series = w * w * (_C0 + w * (_C1 + w * (_C2 + w * _C3)))
    direct = w + Ew * (w - 1)
    rows = (q * torch.where(w.abs() < _SMALL, series, direct)).sum(-1)
    g = -(q * Ew)
    flag = ~torch.isfinite(rows) | (S.squeeze(-1) < -0.5) | ((u.amax(-1) - u.amin(-1)) > 30.0) | (crange > 690.0) \
        | ~torch.isfinite(u.amax(-1) - u.amin(-1))
    return rows, g, flag


_compiled = {}


def _get_core(compiled):
    if not compiled:
        return _core
    if 'f' not in _compiled:
        _compiled['f'] = torch.compile(_core, dynamic=False)
    return _compiled['f']


class _FastKL(torch.autograd.Function):

    @staticmethod
    def forward(ctx, a, c, adaptive, compiled):
        ad, cd = a.detach(), c.detach()
        shp = cd.shape
        ad, cd = ad.reshape(-1, shp[-1]), cd.reshape(-1, shp[-1])
        rows, g, flag = _get_core(compiled)(ad, cd)
        n_strict = 0
        if adaptive and bool(flag.any()):
            idx = flag.nonzero().squeeze(-1)
            n_strict = int(idx.numel())
            with torch.enable_grad():
                cs = cd[idx].double().requires_grad_(True)
                # one strict call per flagged row keeps the strict path's own mean out of the way
                vals = torch.stack([LogitsKL.apply(ad[i:i + 1].double(), cs[j:j + 1]) for j, i in enumerate(idx.tolist())])
                gs, = torch.autograd.grad(vals.sum(), cs)
            rows = rows.index_copy(0, idx, vals.detach())
            g = g.index_copy(0, idx, gs)
        ctx.g, ctx.B, ctx.dt, ctx.shape = g, rows.numel(), c.dtype, shp
        _FastKL.last_strict_rows = n_strict
        return _round_once(rows.mean(), a.dtype)

    @staticmethod
    def backward(ctx, G):
        g = (ctx.g * (G.double() / ctx.B)).reshape(ctx.shape)
        return None, g.to(ctx.dt), None, None


_FastKL.last_strict_rows = 0


def last_strict_rows():
    """Number of rows the most recent mode="adaptive" call sent to the strict path."""
    return _FastKL.last_strict_rows


def rows_fast(teacher_logits, student_logits):
    """Per-row values of the fast pass in float64, before any rounding and without the strict fallback."""
    return _core(teacher_logits.reshape(-1, teacher_logits.shape[-1]), student_logits.reshape(-1, student_logits.shape[-1]))[0]
