# Modes of `logits_kl`: cost and accuracy on a GPU

An earlier run of the cost of the `logits_kl` modes and their accuracy on a GPU: one run on an NVIDIA A100 (40 GB),
torch 2.4.0+cu124. The cost table of the README and of the paper now quotes the later run in `results/cost_modes/`,
which has twelve configurations, CPU timings and the compiled official call; this folder is kept as measured and
remains the record of the accuracy tables and of the edge cases on the GPU.

| File | Content |
|---|---|
| `BENCH_cuda.md` | the tables: time (forward, forward + backward), peak memory and rows/s per method, and per-row accuracy |
| `bench_cuda.json` | the same numbers, unrounded |
| `edge_cases_cuda.txt` | the edge cases of `tests/test_logits_modes.py` and its random stress table, run on the same GPU |

Methods in the tables: `native` is `F.kl_div` on `log_softmax`/`softmax` of the logits in their own precision;
`cast32` / `cast64` cast the logits to float32 / float64 first; `strict` is `stablekl.logits_kl(t, s)`; `fast` is
`mode="adaptive"`; `fast+c` is `mode="adaptive", compiled=True`.

Regenerate with

```bash
python experiments/cost/logits_modes_bench.py --out runs/logits_modes --device cuda
python tests/test_logits_modes.py cuda
```

Two notes on reading the records.

* **The last `fast+c` row (fp16, 512x151936) is not a compiled timing.** `compiled=True` compiles one
  specialisation per input shape and dtype, and PyTorch stops after 8 by default. This run used 9, so the ninth
  configuration ran uncompiled and repeats the `fast` row. `logits_modes_bench.py` now raises that limit; the
  record is kept as measured.
* The records were written by the scripts as they were before the fast path moved into the package
  (`fastkl.logits_kl_fast(t, s, adaptive=True)` is now `stablekl.logits_kl(t, s, mode="adaptive")`); the
  arithmetic is unchanged.
