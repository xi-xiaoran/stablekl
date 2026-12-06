"""Cost of the logits path by mode, on the grid of the paper's logits cost table (one run, one code version).

Methods (forward + backward of one call, logits t and s of shape B x V):
  official   F.kl_div(log_softmax(s), log_softmax(t), reduction='batchmean', log_target=True) in the precision of the logits
  fp64       the same call on logits cast to float64
  strict     stablekl.logits_kl(t, s)
  adaptive   stablekl.logits_kl(t, s, mode='adaptive')
  compiled   stablekl.logits_kl(t, s, mode='adaptive', compiled=True)        (GPU only)
  official_c the official call wrapped in torch.compile(..., dynamic=False), the setting stablekl uses  (GPU only)
Protocol as in experiments/cost/cost_bench_gpu.py: t = 3 * randn, s = t + 0.01 * randn; one warm-up call, then the
median of 7 repetitions, each the mean of n calls (n = 20 for V = 1024, else 4).  Peak GPU memory above the inputs.

    python experiments/cost/cost_modes_table.py --out runs/cost_modes --device cuda
    python experiments/cost/cost_modes_table.py --out runs/cost_modes --device cpu --threads 4
    python experiments/cost/make_cost_modes_table.py runs/cost_modes
"""
import argparse, json, os, statistics, subprocess, sys, time
_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, _ROOT)
import torch, torch.nn.functional as F
import stablekl
from stablekl import logits_kl
from stablekl.logits_fast import last_strict_rows

# compiled=True compiles one specialisation per input shape and dtype; PyTorch stops after 8 by default and this
# script uses 12 per compiled function, so raise the limit (its name changed between PyTorch versions).
for _n in ('recompile_limit', 'cache_size_limit'):
    if hasattr(torch._dynamo.config, _n):
        setattr(torch._dynamo.config, _n, 64)

DT = (('fp32', torch.float32), ('bf16', torch.bfloat16), ('fp16', torch.float16))
SIZES = ((64, 1024), (64, 32768), (32, 151936), (512, 151936))


def _official(s, t):
    return F.kl_div(F.log_softmax(s, -1), F.log_softmax(t, -1), reduction='batchmean', log_target=True)


_official_c = torch.compile(_official, dynamic=False)


def graphs():
    try:
        return int(torch._dynamo.utils.counters['stats']['unique_graphs'])
    except Exception:
        return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--device', default='cuda')
    ap.add_argument('--threads', type=int, default=4); ap.add_argument('--quick', action='store_true')
    ap.add_argument('--repo', default=os.environ.get('STABLEKL_REPO', _ROOT)); ap.add_argument('--no-compile', action='store_true')
    a = ap.parse_args()
    dev = torch.device(a.device); cuda = dev.type == 'cuda'
    if not cuda:
        torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    sync = (lambda: torch.cuda.synchronize()) if cuda else (lambda: None)
    commit = ''
    if a.repo:
        try:
            commit = subprocess.check_output(['git', '-C', a.repo, 'rev-parse', 'HEAD'], text=True).strip()
        except Exception:
            pass
    R = dict(env=dict(torch=torch.__version__, stablekl=stablekl.__version__, stablekl_commit=commit,
                      device=torch.cuda.get_device_name(0) if cuda else 'cpu', threads=torch.get_num_threads()), rows=[], failed=[])
    print(R['env'], flush=True)

    def bench(fn, n, reps=7):
        fn(); sync()                                              # warm-up (and compilation)
        if cuda:
            torch.cuda.empty_cache(); base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            sync(); ts.append((time.perf_counter() - t0) / n * 1e3)
        peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 20 if cuda else None
        return statistics.median(ts), peak

    sizes = ((8, 512), (4, 2048)) if a.quick else SIZES
    for dname, dt in DT:
        if dname == 'fp16' and not cuda and not a.quick:
            continue                                              # as in the paper's table: no FP16 column on CPU
        for B, V in sizes:
            if not cuda and B * V > 32 * 151936:
                continue                                          # as in the paper's table
            torch.manual_seed(0)
            t = (torch.randn(B, V) * 3).to(dev, dt)
            s0 = (t.float() + 0.01 * torch.randn(B, V, device=dev)).to(dt)

            def off(d=None):
                s = s0.clone().requires_grad_(True)
                ss, tt = (s, t) if d is None else (s.to(d), t.to(d))
                F.kl_div(F.log_softmax(ss, -1), F.log_softmax(tt, -1), reduction='batchmean', log_target=True).backward()

            def ours(**kw):
                s = s0.clone().requires_grad_(True)
                logits_kl(t, s, **kw).backward()
            fns = dict(official=off, fp64=lambda: off(torch.float64), strict=ours, adaptive=lambda: ours(mode='adaptive'))
            if (cuda or a.quick) and not a.no_compile:
                fns['compiled'] = lambda: ours(mode='adaptive', compiled=True)

                def off_c():
                    s = s0.clone().requires_grad_(True)
                    _official_c(s, t).backward()
                fns['official_c'] = off_c
            n = 2 if a.quick else (20 if V == 1024 else 4)
            row = dict(dtype=dname, B=B, V=V, ms={}, peak_mb={}, strict_rows={}, compiled_graphs=None, official_c_graphs=None)
            for name, f in fns.items():
                try:
                    g0 = graphs()
                    ms, peak = bench(f, n, 2 if a.quick else 7)
                    row['ms'][name] = ms; row['peak_mb'][name] = peak
                    if name in ('adaptive', 'compiled'):
                        row['strict_rows'][name] = last_strict_rows()
                    if name == 'compiled':
                        row['compiled_graphs'] = graphs() - g0     # 0 means PyTorch did not compile this shape
                    if name == 'official_c':
                        row['official_c_graphs'] = graphs() - g0
                except Exception as e:
                    msg = f'{type(e).__name__}: {str(e)[:300]}'
                    R['failed'].append(dict(case=f'{name}:{dname}:{B}x{V}', error=msg)); print('FAILED', name, dname, B, V, msg, flush=True)
                if cuda:
                    torch.cuda.empty_cache()
            m = row['ms']
            if 'official' in m:
                print(f"[{dev.type} {dname} {B}x{V}] official {m['official']:.3f} ms | " + ' | '.join(f"{k} {v / m['official']:.1f}x" for k, v in m.items() if k != 'official')
                      + (f" | new graphs: ours {row['compiled_graphs']}, official {row['official_c_graphs']}" if 'compiled' in m else '')
                      + (f" | compiled ours / compiled official {m['compiled'] / m['official_c']:.1f}x" if 'compiled' in m and 'official_c' in m else ''), flush=True)
            R['rows'].append(row)
            del t, s0
    json.dump(R, open(os.path.join(a.out, f'cost_modes_{dev.type}.json'), 'w'), indent=1)
    print('wrote', os.path.join(a.out, f'cost_modes_{dev.type}.json'))


if __name__ == '__main__':
    main()
