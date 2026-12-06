"""The three modes of stablekl.logits_kl (strict, adaptive, fast) on edge cases, against 60-digit arithmetic.

    python -m pytest tests/test_logits_modes.py          # the asserted cases (CPU, seconds)
    python tests/test_logits_modes.py [cpu|cuda]         # the same cases printed one by one, plus a random stress table
"""
import math, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # so the file also runs as a script
import mpmath as mp
import pytest
import torch
from stablekl import logits_kl
from stablekl.logits import LogitsKL
from stablekl.logits_fast import last_strict_rows

mp.mp.dps = 60
DEV = sys.argv[1] if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] in ('cpu', 'cuda') else 'cpu'


def ref(T, S):
    t = [mp.mpf(x) for x in T]; s = [mp.mpf(x) for x in S]
    mt, ms = max(t), max(s)
    lt = mt + mp.log(mp.fsum(mp.exp(x - mt) for x in t)); ls = ms + mp.log(mp.fsum(mp.exp(x - ms) for x in s))
    p = [mp.exp(x - lt) for x in t]; q = [mp.exp(x - ls) for x in s]
    return mp.fsum(pi * ((a - lt) - (b - ls)) for pi, a, b in zip(p, t, s)), [qi - pi for pi, qi in zip(p, q)]


def ulp(x, dt):
    fi = torch.finfo(dt); x = abs(float(x)); tiny = fi.smallest_normal * fi.eps
    return tiny if x == 0 else max(2.0 ** (math.frexp(x)[1] - 1) * fi.eps, tiny)


def run(mode, T, S, dt):
    t = torch.tensor([T], dtype=dt, device=DEV); s = torch.tensor([S], dtype=dt, device=DEV, requires_grad=True)
    v = logits_kl(t, s, mode=mode); v.backward()
    kr, gr = ref(t[0].double().tolist(), s[0].detach().double().tolist())
    return float(v.detach()), s.grad[0].double().tolist(), kr, gr


MODES = ('strict', 'adaptive', 'fast')
DTS = [torch.float16, torch.bfloat16, torch.float32, torch.float64]
CASES = {  # name: (teacher, student)
    'big teacher gap': ([0., 1000.], [0., 0.]),
    'big student gap': ([0., 0.], [0., -1000.]),
    'identical': ([1.5, -2.25, 0.125, 7.], [1.5, -2.25, 0.125, 7.]),
    'common offset': ([1.5, -2.25, 0.125, 7.], [33.5, 29.75, 32.125, 39.]),
    'fp16 extremes': ([65504., -65504., 0.], [65504., -65504., 1.]),
    'softmax underflow': ([0., -800., -1600.], [0., -801., -1500.]),
    'student prob underflows': ([0., 0., 0.], [0., -2000., 5.]),
    'overflowing intermediate': ([800., 0., -5.], [0., 800., -5.]),
    'near equal': ([0.3, -1.2, 2.5, 0.0], [0.3001220703125, -1.2, 2.5, 0.0]),
    'tiny logits': ([1e-12, 5., -3.], [2e-12, 5., -3.]),
    # both concentrated on one class: the gradient of that class is tiny and must not round to zero (v1.1.1)
    'peaked on one class': ([60., 1.25, -0.5, 2.], [60., 1.3125, -0.5, 2.]),
    'peaked, margin 40': ([40., 1.25, -0.5, 2.], [40.0625, 1.3125, -0.5, 2.]),
}


def check_cases(verbose=False):
    """Asserted: strict and adaptive within 1 ulp of the output format for float16, bfloat16 and float32 logits
    (they compute in float64, so float64 logits are only reported); every mode: exact zeros for identical logits.
    mode="fast" has no fallback and is allowed to fail the extreme cases; it must not return a negative value."""
    bad = []
    for name, (T, S) in CASES.items():
        for dt in DTS:
            for mode in MODES:
                try:
                    v, g, kr, gr = run(mode, T, S, dt)
                except Exception as e:
                    bad.append((name, str(dt), mode, f'raised {type(e).__name__}: {e}')); continue
                ek = abs(v - float(kr)) / ulp(kr, dt) if math.isfinite(v) else math.inf
                eg = max((abs(a - float(b)) / ulp(b, dt) if math.isfinite(a) else math.inf) for a, b in zip(g, gr))
                ident = name == 'identical' and (v != 0 or any(x != 0 for x in g))
                strict_fail = mode != 'fast' and dt != torch.float64 and (ek > 1.0 or eg > 1.0)
                if v < 0 or ident or strict_fail:
                    bad.append((name, str(dt), mode, f'KL {v} (ref {float(kr):.6g}, {ek:.3g} ulp), grad err {eg:.3g} ulp'))
                if verbose:
                    print(f'{name:26s} {str(dt)[6:]:9s} {mode:9s} KL={v:<14.8g} err {ek:8.3g} ulp | grad err {eg:8.3g} ulp')
    return bad


def test_edge_cases():
    assert not check_cases()


def test_default_is_the_strict_path():
    torch.manual_seed(0)
    t = torch.randn(8, 257) * 3
    s0 = t + 1e-3 * torch.randn(8, 257)
    out = []
    for call in (lambda s: logits_kl(t, s), lambda s: logits_kl(t, s, mode='strict'), lambda s: LogitsKL.apply(t, s)):
        s = s0.clone().requires_grad_(True); v = call(s); v.backward(); out.append((v.detach(), s.grad))
    for v, g in out[1:]:
        assert torch.equal(v, out[0][0]) and torch.equal(g, out[0][1])


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("eps", [1e-1, 1e-3, 1e-5])
def test_adaptive_and_fast_agree_with_strict_on_ordinary_logits(dt, eps):
    torch.manual_seed(1)
    t = (torch.randn(16, 4096) * 3).to(dt)
    s0 = (t.double() + eps * torch.randn(16, 4096, dtype=torch.float64)).to(dt)
    res = {}
    for mode in MODES:
        s = s0.clone().requires_grad_(True); v = logits_kl(t, s, mode=mode); v.backward(); res[mode] = (float(v.detach()), s.grad.double())
        if mode == 'adaptive':
            assert last_strict_rows() == 0
    v0, g0 = res['strict']
    for mode in ('adaptive', 'fast'):
        v, g = res[mode]
        assert v >= 0 and abs(v - v0) <= ulp(v0, dt)
        assert (g - g0).norm() <= 1e-6 * g0.norm()


def test_adaptive_sends_flagged_rows_to_strict_and_keeps_the_batch_mean():
    T = [[0.3, -1.2, 2.5, 0.0], [0., 0., 0., 1000.], [1.5, -2.25, 0.125, 7.]]
    S = [[0.31, -1.2, 2.5, 0.0], [0., 0., 0., 0.], [1.5, -2.25, 0.125, 7.5]]
    t = torch.tensor(T, dtype=torch.float32)
    s = torch.tensor(S, dtype=torch.float32, requires_grad=True)
    v = logits_kl(t, s, mode='adaptive'); v.backward()
    assert last_strict_rows() == 1
    s2 = torch.tensor(S, dtype=torch.float32, requires_grad=True)
    v2 = logits_kl(t, s2); v2.backward()
    assert abs(float(v.detach()) - float(v2.detach())) <= ulp(float(v2.detach()), torch.float32)
    assert torch.allclose(s.grad, s2.grad, rtol=1e-6, atol=0)


def test_shapes_and_arguments():
    torch.manual_seed(2)
    t = torch.randn(2, 3, 50); s = t + 0.01 * torch.randn(2, 3, 50)
    for mode in ('adaptive', 'fast'):
        a = logits_kl(t, s, mode=mode); b = logits_kl(t.reshape(6, 50), s.reshape(6, 50), mode=mode); c = logits_kl(t, s)
        assert torch.equal(a, b) and abs(float(a) - float(c)) <= ulp(float(c), torch.float32)
        sg = s.clone().requires_grad_(True); logits_kl(t, sg, mode=mode).backward()
        assert sg.grad.shape == s.shape
        assert float(logits_kl(t[0, 0], s[0, 0], mode=mode)) >= 0
        with pytest.raises(ValueError):
            logits_kl(t.clone().requires_grad_(True), s, mode=mode)
    with pytest.raises(ValueError):
        logits_kl(t, s, mode='quick')
    with pytest.raises(ValueError):
        logits_kl(t, s, compiled=True)


@pytest.mark.slow
def test_compiled_pass_gives_the_same_values():
    torch.manual_seed(3)
    t = torch.randn(8, 2048) * 3
    s0 = t + 1e-3 * torch.randn(8, 2048)
    out = {}
    for compiled in (False, True):
        s = s0.clone().requires_grad_(True)
        try:
            v = logits_kl(t, s, mode='adaptive', compiled=compiled)
        except Exception as e:                      # no working torch.compile backend on this machine
            pytest.skip(f'torch.compile unavailable: {type(e).__name__}')
        v.backward(); out[compiled] = (v.detach(), s.grad)
    assert torch.equal(out[True][0], out[False][0])
    assert torch.allclose(out[True][1], out[False][1], rtol=1e-6, atol=0)


def fuzz(n=400, seed=0):
    random.seed(seed)
    worst = {}
    for i in range(n):
        K = random.choice([2, 3, 8, 50]); scale = random.choice([1, 3, 5, 10]) if i % 2 else random.choice([30, 300, 2000])
        reg = 'ordinary' if i % 2 else 'extreme'
        T = [random.gauss(0, scale) for _ in range(K)]
        r = random.random()
        if r < 0.5: S = [x + random.gauss(0, 10 ** random.uniform(-7, 0)) for x in T]; kind = reg + ' close'
        elif r < 0.75: S = [x + random.uniform(-1, 1) * scale for x in T]; kind = reg + ' far'
        else:
            c = random.uniform(-2000, 2000); S = [x + c + random.gauss(0, 10 ** random.uniform(-6, -2)) for x in T]; kind = reg + ' offset'
        for dt in (torch.float16, torch.float32):
            t = torch.tensor([T], dtype=dt)
            if not torch.isfinite(t).all() or not torch.isfinite(torch.tensor([S], dtype=dt)).all():
                continue
            for mode in MODES:
                v, g, kr, gr = run(mode, T, S, dt)
                w = worst.setdefault((mode, str(dt)[6:], kind), dict(kl_ulp=0.0, kl_rel=0.0, grad_rel=0.0, neg=0, nonfinite=0, strict_rows=0, n=0))
                w['n'] += 1
                if mode == 'adaptive': w['strict_rows'] += last_strict_rows()
                if not math.isfinite(v) or not all(map(math.isfinite, g)): w['nonfinite'] += 1; continue
                w['neg'] += v < 0
                w['kl_ulp'] = max(w['kl_ulp'], abs(v - float(kr)) / ulp(kr, dt))
                if kr > 1e-30: w['kl_rel'] = max(w['kl_rel'], abs(v - float(kr)) / float(kr))
                gn = math.sqrt(sum(float(x) ** 2 for x in gr))
                if gn > 1e-12:
                    w['grad_rel'] = max(w['grad_rel'], math.sqrt(sum((a - float(b)) ** 2 for a, b in zip(g, gr))) / gn)
    return worst


if __name__ == '__main__':
    bad = check_cases(verbose=True)
    print('\nFAILED CASES:' if bad else '\nall asserted edge cases pass', *bad, sep='\n')
    print('\nrandom stress (worst case over random rows; kl_ulp in units of the output format):')
    for k, w in sorted(fuzz().items()):
        print(f'{k[0]:9s} {k[1]:8s} {k[2]:16s} n={w["n"]:4d} max KL err {w["kl_ulp"]:9.3g} ulp (rel {w["kl_rel"]:8.2g}) | grad rel L2 {w["grad_rel"]:8.2g} | negative {w["neg"]} non-finite {w["nonfinite"]}' + (f' | strict rows {w["strict_rows"]}' if k[0] == 'adaptive' else ''))
    sys.exit(1 if bad else 0)
