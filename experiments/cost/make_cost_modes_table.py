"""Builds the logits cost table of the paper and of the README (Markdown and LaTeX) from the records of
cost_modes_table.py:  python experiments/cost/make_cost_modes_table.py results/cost_modes"""
import json, os, sys
out = sys.argv[1] if len(sys.argv) > 1 else 'results/cost_modes'
G = json.load(open(os.path.join(out, 'cost_modes_cuda.json'))); C = json.load(open(os.path.join(out, 'cost_modes_cpu.json')))
key = lambda r: (r['dtype'], r['B'], r['V'])
g = {key(r): r for r in G['rows']}; c = {key(r): r for r in C['rows']}
NAME = dict(fp32='FP32', bf16='BF16', fp16='FP16')
GRID = [(d, B, V) for d in ('fp32', 'bf16', 'fp16') for B, V in ((64, 1024), (64, 32768), (32, 151936), (512, 151936))]


def x(r, k, base='official', two=False):
    """Time of method k relative to `base`; '--' if not measured or if PyTorch did not compile that shape."""
    if r is None or k not in r['ms'] or base not in r['ms']:
        return '--'
    if 'compiled' in (k, base) and not r.get('compiled_graphs'):
        return '--'
    if 'official_c' in (k, base) and not r.get('official_c_graphs'):
        return '--'
    v = r['ms'][k] / r['ms'][base]
    return f'{v:.2f}' if two else (f'{v:.1f}' if v < 9.95 else f'{v:.0f}')


rows = []
for d, B, V in GRID:
    a, b = g.get((d, B, V)), c.get((d, B, V))
    rows.append((NAME[d], B, V, f"{a['ms']['official']:.2f}" if a else '--', x(a, 'fp64'), x(a, 'strict'), x(a, 'adaptive'), x(a, 'compiled'),
                 x(a, 'official_c', two=True), x(a, 'compiled', 'official_c'), x(b, 'fp64'), x(b, 'strict'), x(b, 'adaptive')))
env = G['env']
md = [f"# Logits path: cost by mode (stablekl {env['stablekl']} {env.get('stablekl_commit', '')[:7]}, torch {env['torch']})", '',
      f"GPU: {env['device']}; CPU: {C['env']['threads']} threads. Forward plus backward. Unless stated otherwise a factor is relative to the official call",
      '(`F.kl_div` on `log_softmax` outputs, `log_target=True`) in the precision of the logits, uncompiled.',
      '"official, compiled" is the official call under `torch.compile(dynamic=False)` relative to itself uncompiled;',
      '"compiled / compiled" is the compiled adaptive mode relative to the compiled official call.', '',
      '| logits | B x V | official (ms) | FP64 | strict | adaptive | adaptive, compiled | official, compiled | compiled / compiled | CPU FP64 | CPU strict | CPU adaptive |',
      '|---|---|---|---|---|---|---|---|---|---|---|---|']
md += [f'| {r[0]} | {r[1]}x{r[2]} | ' + ' | '.join(r[3:]) + ' |' for r in rows]
md += ['', '## Peak GPU memory above the inputs (MB)', '', '| logits | B x V | official | FP64 | strict | adaptive | adaptive, compiled | official, compiled |', '|---|---|---|---|---|---|---|---|']
for d, B, V in GRID:
    p = g[(d, B, V)]['peak_mb']
    md.append(f'| {NAME[d]} | {B}x{V} | ' + ' | '.join(f'{p[k]:.0f}' if p.get(k) is not None else '--' for k in ('official', 'fp64', 'strict', 'adaptive', 'compiled', 'official_c')) + ' |')
md += ['', 'Rows sent to the strict mode by the adaptive mode in these runs: ' + str(sum(r['strict_rows'].get('adaptive', 0) for r in G['rows'])) + '.',
       'Graphs compiled per configuration (ours / official): ' + ', '.join(f"{r['compiled_graphs']}/{r.get('official_c_graphs')}" for r in G['rows']) + '.']
for R in (G, C):
    if R['failed']:
        md += ['', '## Failed'] + [f"- {f['case']}: {f['error']}" for f in R['failed']]
open(os.path.join(out, 'COST_MODES.md'), 'w').write('\n'.join(md) + '\n')
fmt = lambda V: f'{V:,}'.replace(',', '{,}')
tex = [r'\begin{table}[h]',
       r"\caption{Logits path (version " + env['stablekl'] + r" of the released package): running time, forward plus backward, relative to \fkl{} on \texttt{log\_softmax} outputs (\texttt{log\_target=True}) in the precision of the logits. ``FP64'': the same official call on logits cast to FP64. ``strict'': the mode used in all experiments. ``adaptive'': one FP64 pass with a row-wise fallback to the strict mode; ``compiled'': that pass fused with \texttt{torch.compile}. ``official, compiled'': the official call under \texttt{torch.compile}, relative to itself uncompiled. Last GPU column: the compiled adaptive mode relative to the compiled official call. ``--'': not measured.}",
       r'\label{tab:cost_logits}', r'\centering\footnotesize', r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{llcccccccccc}', r'\toprule',
       r' & & \multicolumn{7}{c}{GPU (A100)} & \multicolumn{3}{c}{CPU (4 threads)}\\', r'\cmidrule(lr){3-9}\cmidrule(lr){10-12}',
       r' & & official & & & & adaptive, & official, & compiled / & & & \\',
       r'logits & $B\times V$ & (ms) & FP64 & strict & adaptive & compiled & compiled & compiled & FP64 & strict & adaptive\\', r'\midrule']
tex += [f'{r[0]} & ${r[1]}\\times{fmt(r[2])}$ & ' + ' & '.join(r[3:]) + r'\\' for r in rows]
tex += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open(os.path.join(out, 'cost_logits_table.tex'), 'w').write('\n'.join(tex) + '\n')
print('\n'.join(md))
