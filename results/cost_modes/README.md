# Logits path: cost by mode

Records behind the logits cost table of the paper and of the README. One Slurm job on an NVIDIA A100 (40 GB) and on
four CPU threads of the same node, torch 2.4.0+cu124, stablekl 1.1.0 (commit e2b1720), 5 December 2026.

| File | Content |
|---|---|
| `cost_modes_cuda.json`, `cost_modes_cpu.json` | time per call (ms), peak GPU memory, rows sent to the strict mode and compiled graphs, per configuration and method |
| `COST_MODES.md` | the table and the memory table |
| `cost_logits_table.tex` | the table as it appears in the paper |

Methods: `official` is `F.kl_div(log_softmax(s), log_softmax(t), reduction="batchmean", log_target=True)` in the
precision of the logits; `fp64` the same call on logits cast to float64; `strict`, `adaptive` and `compiled` are
`stablekl.logits_kl(t, s)`, `mode="adaptive"` and `mode="adaptive", compiled=True`; `official_c` is the official call
under `torch.compile(dynamic=False)`, the setting `compiled=True` uses. Logits: `t = 3 * randn`, `s = t + 0.01 * randn`;
one warm-up call, then the median of 7 repetitions, each the mean of 20 (1,024 classes) or 4 calls.

Regenerate with

```bash
python experiments/cost/cost_modes_table.py --out runs/cost_modes --device cuda
python experiments/cost/cost_modes_table.py --out runs/cost_modes --device cpu --threads 4
python experiments/cost/make_cost_modes_table.py runs/cost_modes
```

Notes.

* The node was shared with other jobs. Cells with an official time of about 0.2 ms vary between runs: for float32 at
  64 x 32,768 an earlier run (`results/logits_modes/`) gave 8.9x (strict) and 5.3x (adaptive) against 12x and 7.1x
  here; the eight other configurations the two runs share agree within 0.3x.
* The run used v1.1.0. The strict path of v1.1.1 centres every row; on CPU (64 x 1,024 to 32 x 151,936, float32 and
  bfloat16, torch 2.15.0) it takes 1.00 to 1.07 times the time of v1.1.0. It was not timed again on the GPU.
* `results/logits_modes/` is the earlier run (v1.0.4 arithmetic, nine configurations, no compiled official call). It
  is kept as measured; the README and the paper quote the numbers of this folder.
