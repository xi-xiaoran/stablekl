# Experiment 1: fitting a fixed Geometric distribution (raw records)

These are the records behind the parameter-fitting section of the paper (Section "Parameter Fitting" and the
matching appendix). They were produced with the released code in `experiments/exp1_geometric_fit/` and
stablekl 1.0.4 (commit `1ed0b4d`), CPU only, Python 3.13, PyTorch 2.15.0, mpmath 1.3.0, NumPy 2.5.5.
`docs/REPRODUCE.md` gives the commands.

| File | Script | Paper item |
|---|---|---|
| `geo_fit.json`, `geo_fit.out` | `geo_fit.py` | loss and gradient at the exact optimum for the 32 settings (official: non-zero in 28 of 32; both repairs: zero in all 32) |
| `geo_fit2_A.json`, `geo_fit2_A.txt` | `geo_fit2.py A` | 12 starts per setting: the parameter-fitting table and the deviations quoted in the text |
| `geo_fit2_B_fp16.json`, `geo_fit2_B_fp32.json`, `geo_fit2_C_fp16.txt`, `geo_fit2_C_fp32.txt`, `geo_fit2_B.out` | `geo_fit2.py B` | two-parameter version: final true loss over 12 starts, last-500-step path, angle between the official and the true gradient, 15x15 gradient field |
| `geo_fit_robust.out` | `geo_fit_robust.py` | Adam at learning rate 1e-3 and SGD with momentum, 10,000 steps |

## Fields

* 32 settings = {FP16, FP32} x {`probs`, `logits`} x {`rev`, `fwd`} x p* in {0.9, 0.3, 0.01, 0.001}.
  `rev` is KL(Geo(p) || Geo(p*)) with the trainable distribution first; `fwd` puts it second.
* Methods: `official` (PyTorch), `C` (repaired formula in the precision of the loss, "Rewrite"),
  `D` (repaired formula in FP64, loss and gradient rounded once, "Ours").
* `loss_at_opt`, `grad_at_opt` in `geo_fit.json`: loss and gradient at the target itself, which is rounded once to
  the format of the loss. The gradient is taken with respect to the distribution parameter: the probability p for
  `probs`, the logit theta for `logits`. For FP16, `probs`, `rev`, p* = 0.001 the official values are loss 0.0977 and
  dKL/dp = -100; the same setting with `logits` gives dKL/dtheta = -0.0999.
* The remaining fields of `geo_fit.json` (`final_rel_err`, `true_kl`, ...) come from a single start
  p0 = min(0.5, 3 p*). The paper's fitting results use the 12 starts of `geo_fit2_A.json`
  (log-uniform in [p*/5, min(5 p*, 0.95)], seed 0, shared by all methods; Adam, learning rate 1e-2, 3,000 steps;
  the trainable logit is kept in FP32). True KL values use 60-digit arithmetic.
* `failed_at` in `geo_fit2_A.json` gives, per start, the step at which the gradient became non-finite (null if never).

Earlier exploratory runs made before the release used a different check at the optimum (they evaluated the loss
through `sigmoid` of the rounded logit rather than at the rounded target) and are not part of these records.
