"""KL(softmax(teacher) || softmax(student)) and its gradient w.r.t. the student logits on the same logits, computed by

  official   F.kl_div(log_softmax(s), log_softmax(t), log_target=True), in the precision of the logits
  barron     the soft-target cross-entropy of Barron, Gnanapragasam & Tschannen (arXiv:2610.31642) as listed in the
             paper, in the precision of the logits.  The paper returns the cross-entropy and its gradient; the KL value
             used here is CE - H(p), with H(p) from the paper's log_softmax (not a function of the paper).
  amos       the forward KL of Amos (arXiv:2611.18511) as described in the paper, in the precision of the logits.  The
             paper validates it in float32 for logit differences that span at most 1/2 and states that larger
             separations need a fallback; no guard is applied here, so the rows outside that range show what happens.
  ours       stablekl.logits_kl (strict);   ours_ad   stablekl.logits_kl(mode="adaptive")

Both re-implementations are ours (PyTorch); neither is the authors' code.  Reference: 50-digit arithmetic (mpmath) on
the stored logits.  Rows whose reference KL is zero or below the smallest normal number of the output format are
skipped, except for identical logits.  CPU, a few minutes.

    python experiments/related_methods/compare_logits_methods.py --out results/related_methods
"""
import argparse, csv, json, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import mpmath as mp
import torch, torch.nn.functional as F
import stablekl
from stablekl import logits_kl

mp.mp.dps = 50
DT = dict(fp32=torch.float32, bf16=torch.bfloat16, fp16=torch.float16)
TINY = dict(fp32=1.18e-38, bf16=1.18e-38, fp16=6.1e-5)


def ref_row(t, s):
    a = [mp.mpf(x) if math.isfinite(x) else None for x in t.double().tolist()]
    c = [mp.mpf(x) if math.isfinite(x) else None for x in s.double().tolist()]
    ma, mc = max(x for x in a if x is not None), max(x for x in c if x is not None)
    ea = [mp.exp(x - ma) if x is not None else mp.mpf(0) for x in a]
    ec = [mp.exp(x - mc) if x is not None else mp.mpf(0) for x in c]
    Za, Zc = mp.fsum(ea), mp.fsum(ec); la, lc = ma + mp.log(Za), mc + mp.log(Zc)
    kl = mp.fsum((ea[i] / Za) * ((a[i] - c[i]) - (la - lc)) for i in range(len(a)) if a[i] is not None)
    return float(kl), torch.tensor([float(ec[i] / Zc - ea[i] / Za) for i in range(len(a))], dtype=torch.float64)


def _bw(fn, t, s):
    s = s.clone().requires_grad_(True); v = fn(t, s); v.backward(); return v.detach(), s.grad


def official(t, s):
    return _bw(lambda t, s: F.kl_div(F.log_softmax(s, -1), F.log_softmax(t, -1), reduction='sum', log_target=True), t, s)


def _b_log_softmax(z):                       # exact 0 at the argmax; the others never added to 1
    i = z.argmax(-1, keepdim=True)
    is_max = torch.zeros_like(z, dtype=torch.bool).scatter(-1, i, True)
    shifted = torch.where(is_max, torch.zeros_like(z), z - z.gather(-1, i))
    e = torch.where(is_max, torch.zeros_like(z), torch.exp(shifted))
    return shifted - torch.log1p(e.sum(-1, keepdim=True))


def barron(t, s):
    log_q = _b_log_softmax(s); log_p = _b_log_softmax(t); q, p = log_q.exp(), log_p.exp()
    delta = s - t
    d = delta - (p * delta).sum(-1, keepdim=True)                               # centred under p
    sl = d - torch.log1p((p * torch.expm1(d)).sum(-1, keepdim=True))            # log(q / p)
    u = torch.where(sl.abs() < 1, p * torch.expm1(sl), q - p)                   # q - p
    return -(p * log_q).sum() + (p * log_p).sum(), u - q * u.sum(-1, keepdim=True)


def _E2(x):                                  # exp(x) - 1 - x
    acc = torch.zeros_like(x)
    for k in range(12, 1, -1):
        acc = acc * x + 1.0 / math.factorial(k)
    return torch.where(x.abs() < 0.5, x * x * acc, torch.expm1(x) - x)


def amos(t, s):
    p = torch.exp(F.log_softmax(t, -1)); q = torch.exp(F.log_softmax(s, -1))
    delta = s - t; delta = delta - delta[..., :1]
    d = delta - (p * delta).sum(-1, keepdim=True)
    sl = d - torch.log1p((p * torch.expm1(d)).sum(-1, keepdim=True))
    u = p * torch.expm1(sl)
    return (p * _E2(sl)).sum(), u - q * u.sum(-1, keepdim=True)


M = dict(official=official, barron=barron, amos=amos, ours=lambda t, s: _bw(lambda t, s: logits_kl(t, s), t, s),
         ours_ad=lambda t, s: _bw(lambda t, s: logits_kl(t, s, mode='adaptive'), t, s))
RES = []


def evaluate(dn, T, S, group, V, case, need_pos=True):
    acc = {m: dict(rel=[], neg=0, bad=0, grel=[], gabs=[], nan=0, gbad=0) for m in M}; n = 0
    for r in range(T.shape[0]):
        t, s = T[r:r + 1], S[r:r + 1]
        kl, g = ref_row(t[0], s[0])
        if need_pos and not kl > TINY[dn]:
            continue
        n += 1; gn = g.norm().item()
        for m, f in M.items():
            try:
                v, gr = f(t, s); v = float(v.double()); gr = gr.double().reshape(-1)
            except Exception:
                acc[m]['nan'] += 1; continue
            if not math.isfinite(v) or not bool(torch.isfinite(gr).all()):
                acc[m]['nan'] += 1; continue
            acc[m]['gabs'].append((gr - g).abs().max().item()); acc[m]['neg'] += int(v < 0)
            if kl > 0:
                re = abs(v - kl) / kl; acc[m]['rel'].append(re); acc[m]['bad'] += int(re >= 0.01)
            else:
                acc[m]['rel'].append(abs(v))
            if gn > 0:
                ge = ((gr - g).norm() / gn).item(); acc[m]['grel'].append(ge); acc[m]['gbad'] += int(ge >= 0.01)
    mx = lambda l: max(l) if l else None
    for m in M:
        a = acc[m]
        RES.append(dict(group=group, dtype=dn, V=V, case=case, rows=n, method=m, value_err_max=mx(a['rel']), value_err_ge_1pct=a['bad'],
                        value_negative=a['neg'], nonfinite=a['nan'], grad_relerr_max=mx(a['grel']), grad_relerr_ge_1pct=a['gbad'], grad_abserr_max=mx(a['gabs'])))
    f2 = lambda x: ' -- ' if x is None else f'{x:.0e}'
    print(f"{dn} V={V:<6} {case:<46} n={n:<3}| " + ' | '.join(
        f"{r['method']} {f2(r['value_err_max'])}/{f2(r['grad_relerr_max'] if r['grad_relerr_max'] is not None else r['grad_abserr_max'])}"
        + (f" neg{r['value_negative']}" if r['value_negative'] else '') + (f" bad{r['value_err_ge_1pct']}" if r['value_err_ge_1pct'] else '')
        + (f" gbad{r['grad_relerr_ge_1pct']}" if r['grad_relerr_ge_1pct'] else '') + (f" N{r['nonfinite']}" if r['nonfinite'] else '') for r in RES[-len(M):]), flush=True)


def special(n):
    V = 64
    for dn, dt in DT.items():
        torch.manual_seed(7)
        T = (torch.randn(n, V, dtype=torch.float64) * 3).to(dt); noise = torch.randn(n, V, dtype=torch.float64)
        S = (T.double() + 0.05 * noise).to(dt)
        evaluate(dn, T, T.clone(), 'special', V, 'identical logits', need_pos=False)
        evaluate(dn, T, (S.double() + 5.0).to(dt), 'special', V, 'student = teacher + 0.05 noise + offset 5')
        Tm, Sm = T.clone(), S.clone(); Tm[:, V // 2:] = -math.inf; Sm[:, V // 2:] = -math.inf
        evaluate(dn, Tm, Sm, 'special', V, 'half of the classes -inf in both')
        for sc in (30, 300):
            Ti = (torch.randn(n, V, dtype=torch.float64) * sc).to(dt); Si = (torch.randn(n, V, dtype=torch.float64) * sc).to(dt)
            evaluate(dn, Ti, Si, 'special', V, f'independent logits, scale {sc}')
        for gap in (10, 20, 40, 60):
            Tp = T.clone(); Tp[:, 0] = gap
            evaluate(dn, Tp, (Tp.double() + 0.05 * noise).to(dt), 'special', V, f'top logit = {gap}, student = teacher + 0.05 noise')


def grid(Vs, epss, rows_for):
    for dn, dt in DT.items():
        for V in Vs:
            for eps in epss:
                torch.manual_seed(1000 + V); n = rows_for(V)
                T = (torch.randn(n, V, dtype=torch.float64) * 3).to(dt)
                S = ((-eps * torch.randn(n, V, dtype=torch.float64)) if eps < 0 else (T.double() + eps * torch.randn(n, V, dtype=torch.float64))).to(dt)
                evaluate(dn, T, S, 'grid', V, f'independent logits, scale {-eps:g}' if eps < 0 else f'student = teacher + {eps:g} noise')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='results/related_methods'); ap.add_argument('--quick', action='store_true')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    print('torch', torch.__version__, '| stablekl', stablekl.__version__, '| mpmath', mp.__version__, flush=True)
    if a.quick:
        special(2); grid([16, 256], [1e-2, 1.0], lambda V: 2)
    else:
        special(16)
        grid([16, 1024, 32768], [1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 1.0, 3.0, -3.0, -10.0], lambda V: 48 if V <= 1024 else 6)
        grid([151936], [3e-2, 1.0], lambda V: 3)
    meta = dict(torch=torch.__version__, stablekl=stablekl.__version__, mpmath=mp.__version__, device='cpu', seconds=round(time.time() - t0))
    json.dump(dict(meta=meta, rows=RES), open(os.path.join(a.out, 'kl_logits_methods_accuracy.json'), 'w'), indent=1)
    with open(os.path.join(a.out, 'kl_logits_methods_accuracy.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(RES[0].keys())); w.writeheader(); w.writerows(RES)
    print('wrote', a.out, meta)


if __name__ == '__main__':
    main()
