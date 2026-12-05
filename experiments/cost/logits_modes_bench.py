"""Cost and accuracy of KL(teacher || student) from the same logits, by method:
  native    official F.kl_div in the precision of the logits
  cast32    logits cast to FP32 before softmax, then the official call
  cast64    logits cast to FP64 before softmax, then the official call
  strict    stablekl.logits_kl(t, s)                                  (mode="strict", the default)
  fast      stablekl.logits_kl(t, s, mode="adaptive")
  fast+c    stablekl.logits_kl(t, s, mode="adaptive", compiled=True)
Timing: forward only and forward + backward (median of repetitions), peak GPU memory above the inputs, rows/s.
Accuracy: per-row values against the cancellation-free FP64 reference (spot-checked with 60-digit arithmetic).

    python experiments/cost/logits_modes_bench.py --out runs/logits_modes [--device cuda] [--quick]

Record of the run on an A100: results/logits_modes/."""
import argparse, json, os, statistics, sys, time
from pathlib import Path
import torch, torch.nn.functional as F
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'experiments' / 'exp4b_layer_ranking')]
from stablekl import logits_kl
from stablekl.logits import _round_once
from stablekl import logits_fast
from stablekl.logits_fast import last_strict_rows
# compiled=True compiles one specialisation per input shape and dtype, and PyTorch stops compiling after 8 of them
# by default; this script uses 9 (3 dtypes x 3 sizes), so raise the limit (its name changed between versions).
for _n in ('recompile_limit', 'cache_size_limit'):
    if hasattr(torch._dynamo.config, _n):
        setattr(torch._dynamo.config, _n, 64)
DT = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}
CAST = {'native': None, 'cast32': torch.float32, 'cast64': torch.float64}


def exact_rows(t, s):                      # the reference of the paper's language-model experiments (run_eval.exact_kl)
    import run_eval as R
    return R.exact_kl(t, s)


def official(t, s, cast, lt=True):
    tt, ss = (t, s) if cast is None else (t.to(cast), s.to(cast))
    if lt:
        return F.kl_div(F.log_softmax(ss, -1), F.log_softmax(tt, -1), reduction='batchmean', log_target=True)
    return F.kl_div(F.log_softmax(ss, -1), F.softmax(tt, -1), reduction='batchmean')


def official_rows(t, s, cast, lt):
    tt, ss = (t, s) if cast is None else (t.to(cast), s.to(cast))
    if lt:
        return F.kl_div(F.log_softmax(ss, -1), F.log_softmax(tt, -1), reduction='none', log_target=True).sum(-1).double()
    return F.kl_div(F.log_softmax(ss, -1), F.softmax(tt, -1), reduction='none').sum(-1).double()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--device', default='cuda'); ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    dev = torch.device(a.device); cuda = dev.type == 'cuda'
    os.makedirs(a.out, exist_ok=True)
    sync = (lambda: torch.cuda.synchronize()) if cuda else (lambda: None)
    R = dict(env=dict(torch=torch.__version__, device=torch.cuda.get_device_name(0) if cuda else 'cpu'), timing=[], accuracy=[], failed=[], mp_check=[])
    print(R['env'], flush=True)

    def bench(fn, n, reps):
        fn(); sync()
        if cuda:
            torch.cuda.empty_cache(); base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            sync(); ts.append((time.perf_counter() - t0) / n * 1e3)
        peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 20 if cuda else float('nan')
        return statistics.median(ts), peak

    sizes = ((8, 512),) if a.quick else ((64, 32768), (32, 151936), (512, 151936))
    reps = 2 if a.quick else 7
    compile_ok = True
    for dname, dt in DT.items():
        for B, V in sizes:
            torch.manual_seed(0)
            t = (torch.randn(B, V) * 3).to(dev, dt)
            s0 = (t.float() + 0.01 * torch.randn(B, V, device=dev)).to(dt)
            fns = {}
            for cn, c in CAST.items():
                if cn == 'cast32' and dname == 'fp32':
                    continue
                fns[cn] = lambda s, c=c: official(t, s, c)
            fns['strict'] = lambda s: logits_kl(t, s)
            fns['fast'] = lambda s: logits_kl(t, s, mode='adaptive')
            fns['fast+c'] = lambda s: logits_kl(t, s, mode='adaptive', compiled=True)
            n = 3 if a.quick else (10 if B * V < 3e7 else 4)
            row = dict(dtype=dname, B=B, V=V, methods={})
            for name, f in fns.items():
                if name == 'fast+c' and not compile_ok:
                    continue
                try:
                    def fb():
                        s = s0.clone().requires_grad_(True); f(s).backward()

                    def fw():
                        with torch.no_grad():
                            f(s0)
                    ms_fb, mem_fb = bench(fb, n, reps)
                    ms_fw, mem_fw = bench(fw, n, reps)
                    s = s0.clone().requires_grad_(True); v = f(s); v.backward()
                    row['methods'][name] = dict(fwd_ms=ms_fw, fwd_bwd_ms=ms_fb, peak_mb_fwd=mem_fw, peak_mb_fwd_bwd=mem_fb, rows_per_s=B / ms_fb * 1e3,
                                                value=v.double().item(), strict_rows=last_strict_rows() if name.startswith('fast') else None)
                    G = s.grad.double()
                    if name == 'strict':
                        Gs = G
                    row['methods'][name]['grad_rel_l2_vs_strict'] = ((G - Gs).norm() / Gs.norm()).item() if 'Gs' in dir() and Gs.shape == G.shape else None
                    del G
                except Exception as e:
                    msg = f'{type(e).__name__}: {str(e)[:300]}'
                    R['failed'].append(dict(case=f'{name}:{dname}:{B}x{V}', error=msg)); print('FAILED', name, dname, B, V, msg, flush=True)
                    if name == 'fast+c':
                        compile_ok = False
                if cuda:
                    torch.cuda.empty_cache()
            m = row['methods']
            if 'native' in m:
                base = m['native']['fwd_bwd_ms']
                print(f"[{dname} {B}x{V}] native {base:.2f} ms | " + ' | '.join(f"{k} {v['fwd_bwd_ms'] / base:.1f}x ({v['peak_mb_fwd_bwd']:.0f} MB)" for k, v in m.items() if k != 'native'), flush=True)
            R['timing'].append(row)
            if 'Gs' in dir():
                del Gs
            del t, s0
            if cuda:
                torch.cuda.empty_cache()
    # accuracy ladder on identical inputs, per row
    B, V = (16, 512) if a.quick else (256, 151936)
    for dname, dt in DT.items():
        for eps in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
            torch.manual_seed(1)
            t = (torch.randn(B, V) * 3).to(dev, dt)
            s = (t.double() + eps * torch.randn(B, V, device=dev, dtype=torch.float64)).to(dt)
            ex = exact_rows(t, s)
            keep = ex > 0
            entry = dict(dtype=dname, eps=eps, rows=int(keep.sum()), ref_median=float(ex[keep].median()) if keep.any() else 0.0, methods={})
            cand = {}
            for cn, c in CAST.items():
                if cn == 'cast32' and dname == 'fp32':
                    continue
                for lt in (False, True):
                    cand[f"{cn}{'_lt' if lt else ''}"] = official_rows(t, s, c, lt)
            # ours, before the final rounding to the precision of the logits (the cast is exact, so the inputs are the same)
            td, sd = t.double(), s.double()
            cand['strict'] = torch.stack([logits_kl(td[i:i + 1], sd[i:i + 1]) for i in range(B)])
            fper, _, fl = logits_fast._core(t, s)
            for i in fl.nonzero().squeeze(-1).tolist():
                fper[i] = cand['strict'][i]
            cand['fast'] = fper
            del td, sd
            exr = _round_once(ex, dt).double()
            for name, v in cand.items():
                if not keep.any():
                    continue
                rel = ((v - ex).abs() / ex)[keep]
                rel = torch.where(torch.isfinite(rel), rel, torch.full_like(rel, float('inf')))
                entry['methods'][name] = dict(err_ge_1pct=float((rel >= 0.01).double().mean()), negative=float((v[keep] < 0).double().mean()),
                                              zero=float((v[keep] == 0).double().mean()), median_rel=float(rel.median()), max_rel=float(rel.max()),
                                              equals_rounded_ref=float((_round_once(v, dt).double() == exr)[keep].double().mean()),
                                              mean_signed_rel=float((v[keep].mean() - ex[keep].mean()) / ex[keep].mean()))
            entry['fast_strict_rows'] = int(fl.sum())
            R['accuracy'].append(entry)
            mm = entry['methods']
            print(f"[acc {dname} eps={eps:g}] ref median {entry['ref_median']:.2e} | " + ' | '.join(f"{k}: {100 * v['err_ge_1pct']:.0f}% off, {100 * v['negative']:.0f}% neg" for k, v in mm.items()), flush=True)
            if dname == 'fp32' and eps in (1e-2, 1e-5):                       # reference against 60-digit arithmetic, two rows
                import mpmath as mp
                mp.mp.dps = 60
                for i in (0, 1):
                    tv = [mp.mpf(x) for x in t[i].double().tolist()]; sv = [mp.mpf(x) for x in s[i].double().tolist()]
                    lt_, ls_ = mp.log(mp.fsum(mp.exp(x) for x in tv)), mp.log(mp.fsum(mp.exp(x) for x in sv))
                    tru = mp.fsum(mp.exp(x - lt_) * ((x - lt_) - (y - ls_)) for x, y in zip(tv, sv))
                    R['mp_check'].append(dict(eps=eps, row=i, ref=float(ex[i]), rel_err_of_ref=float(abs(mp.mpf(float(ex[i])) - tru) / tru)))
                print('  reference vs 60 digits:', R['mp_check'][-2:], flush=True)
            del t, s, cand
            if cuda:
                torch.cuda.empty_cache()
    json.dump(R, open(os.path.join(a.out, f'bench_{dev.type}.json'), 'w'), indent=1)
    write_md(R, a.out, dev.type)


def write_md(R, out, tag):
    L = ['# Logits KL: cost and accuracy by method', '', f"Device: {R['env']['device']}, torch {R['env']['torch']}.", '',
         '## Cost (forward + backward; factor relative to the official call in the precision of the logits)', '',
         '| logits | B x V | method | fwd ms | fwd+bwd ms | x native | peak MB (fwd+bwd) | rows/s | rows sent to strict | grad rel. L2 vs strict |', '|---|---|---|---|---|---|---|---|---|---|']
    for r in R['timing']:
        base = r['methods'].get('native', {}).get('fwd_bwd_ms')
        for k, v in r['methods'].items():
            g = v.get('grad_rel_l2_vs_strict')
            L.append(f"| {r['dtype']} | {r['B']}x{r['V']} | {k} | {v['fwd_ms']:.2f} | {v['fwd_bwd_ms']:.2f} | {(v['fwd_bwd_ms'] / base if base else float('nan')):.1f} | {v['peak_mb_fwd_bwd']:.0f} | {v['rows_per_s']:.0f} | {'' if v['strict_rows'] is None else v['strict_rows']} | {'' if g is None else f'{g:.1e}'} |")
    L += ['', '## Accuracy per row (student = teacher + eps * noise; reference = cancellation-free FP64 value of the same logits)', '',
          '"_lt": log_target=True. All values are compared before any final rounding to the precision of the logits. "= ref": share of rows that equal the reference once both are rounded to that precision.', '',
          '| logits | eps | median true KL | method | rows off by >= 1% | negative | zero | median rel. err | max rel. err | = ref | error of the mean |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for e in R['accuracy']:
        for k, v in e['methods'].items():
            L.append(f"| {e['dtype']} | {e['eps']:g} | {e['ref_median']:.2e} | {k} | {100 * v['err_ge_1pct']:.1f}% | {100 * v['negative']:.1f}% | {100 * v['zero']:.1f}% | {v['median_rel']:.1e} | {v['max_rel']:.1e} | {100 * v['equals_rounded_ref']:.1f}% | {100 * v['mean_signed_rel']:+.3f}% |")
    if R['failed']:
        L += ['', '## Failed cases', ''] + [f"- {f['case']}: {f['error']}" for f in R['failed']]
    open(os.path.join(out, f'BENCH_{tag}.md'), 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
