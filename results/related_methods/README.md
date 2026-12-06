# KL from logits: other methods on the same logits

Produced by `experiments/related_methods/compare_logits_methods.py` (CPU; see its docstring for the methods).
Each cell: largest relative error of the KL value / largest relative L2 error of the gradient over the rows, against
50-digit arithmetic on the stored logits; for identical logits the reference is 0 and the cell gives absolute values.
"barron" and "amos" are our PyTorch re-implementations of the methods as the papers describe them, run in the precision
of the logits; the value in the "barron" column is CE - H(p), which the paper does not define. Rows whose reference KL is
below the smallest normal number of the output format are skipped (`rows` counts those used).
A correctly rounded result has a relative error of at most the unit roundoff: 6.0e-8 (float32), 4.9e-4 (float16)
and 3.9e-3 (bfloat16).

## Special inputs (64 classes)

| logits | classes | case | rows | official | barron | amos | ours (strict) | ours (adaptive) |
|---|---|---|---|---|---|---|---|---|
| fp32 | 64 | identical logits | 16 | 0e+00 / 2e-07 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| fp32 | 64 | student = teacher + 0.05 noise + offset 5 | 16 | 7e-03 / 1e-04 | 1e-03 / 2e-06 | 1e-06 / 2e-06 | 5e-08 / 3e-08 | 5e-08 / 3e-08 |
| fp32 | 64 | half of the classes -inf in both | 16 | not finite | not finite | not finite | 3e-08 / 5e-08 | 3e-08 / 5e-08 |
| fp32 | 64 | independent logits, scale 30 | 16 | 2e-07 / 1e-07 | 1e-07 / 1e-07 | not finite | 4e-08 / 2e-08 | 4e-08 / 2e-08 |
| fp32 | 64 | independent logits, scale 300 | 16 | 2e-07 / 7e-08 | 9e-08 / 1e-08 | not finite | 4e-08 / 1e-08 | 4e-08 / 1e-08 |
| fp32 | 64 | top logit = 10, student = teacher + 0.05 noise | 16 | 2e-03 / 2e-04 | 1e-03 / 2e-07 | 3e-07 / 2e-07 | 3e-08 / 4e-08 | 3e-08 / 4e-08 |
| fp32 | 64 | top logit = 20, student = teacher + 0.05 noise | 16 | 2e+01 / 1e+00 (8 negative) | 4e-03 / 1e-06 | 6e-07 / 1e-06 | 5e-08 / 5e-08 | 5e-08 / 5e-08 |
| fp32 | 64 | top logit = 40, student = teacher + 0.05 noise | 16 | 7e+01 / 9e-01 (10 negative) | 2e-02 / 2e-06 | 1e-06 / 2e-06 | 4e-08 / 4e-08 | 4e-08 / 4e-08 |
| fp32 | 64 | top logit = 60, student = teacher + 0.05 noise | 16 | 7e+01 / 9e-01 (10 negative) | 4e-02 / 2e-06 | 2e-06 / 2e-06 | 4e-08 / 3e-08 | 4e-08 / 3e-08 |
| bf16 | 64 | identical logits | 16 | 0e+00 / 4e-03 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| bf16 | 64 | student = teacher + 0.05 noise + offset 5 | 16 | 1e+01 / 1e+00 (5 negative) | 4e+01 / 1e-01 (2 negative) | 1e-01 / 1e-01 | 3e-03 / 2e-03 | 3e-03 / 2e-03 |
| bf16 | 64 | half of the classes -inf in both | 16 | not finite | not finite | not finite | 2e-03 / 3e-03 | 2e-03 / 3e-03 |
| bf16 | 64 | independent logits, scale 30 | 16 | 5e-03 / 3e-03 | 5e-03 / 2e-03 | not finite | 3e-03 / 2e-03 | 3e-03 / 2e-03 |
| bf16 | 64 | independent logits, scale 300 | 16 | 4e-03 / 2e-03 | 4e-03 / 1e-03 | not finite | 4e-03 / 1e-03 | 4e-03 / 1e-03 |
| bf16 | 64 | top logit = 10, student = teacher + 0.05 noise | 16 | 4e+01 / 3e+00 (5 negative) | 8e+01 / 2e-02 (1 negative) | 2e-02 / 2e-02 | 3e-03 / 3e-03 | 3e-03 / 3e-03 |
| bf16 | 64 | top logit = 20, student = teacher + 0.05 noise | 16 | 5e+01 / 1e+02 (8 negative) | 6e+01 / 3e-02 (2 negative) | 3e-02 / 3e-02 | 3e-03 / 2e-03 | 3e-03 / 2e-03 |
| bf16 | 64 | top logit = 40, student = teacher + 0.05 noise | 16 | 1e+02 / 3e+00 (5 negative) | 1e+00 / 1e-01 | 9e-02 / 1e-01 | 3e-03 / 3e-03 | 3e-03 / 3e-03 |
| bf16 | 64 | top logit = 60, student = teacher + 0.05 noise | 16 | 1e+02 / 3e+00 (5 negative) | 3e+02 / 1e-01 | 1e-01 / 1e-01 | 3e-03 / 3e-03 | 3e-03 / 3e-03 |
| fp16 | 64 | identical logits | 16 | 0e+00 / 3e-04 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| fp16 | 64 | student = teacher + 0.05 noise + offset 5 | 15 | 5e+00 / 7e-02 (2 negative) | 6e+00 / 9e-03 | 1e-02 / 9e-03 | 4e-04 / 3e-04 | 4e-04 / 3e-04 |
| fp16 | 64 | half of the classes -inf in both | 14 | not finite | not finite | not finite | 4e-04 / 4e-04 | 4e-04 / 4e-04 |
| fp16 | 64 | independent logits, scale 30 | 16 | 7e-04 / 5e-04 | 7e-04 / 9e-04 | not finite | 3e-04 / 2e-04 | 3e-04 / 2e-04 |
| fp16 | 64 | independent logits, scale 300 | 16 | 2e-04 / 1e-04 | 5e-04 / 1e-04 | not finite | 2e-04 / 1e-04 | 2e-04 / 1e-04 |
| fp16 | 64 | top logit = 10, student = teacher + 0.05 noise | 13 | 6e+00 / 1e-01 (6 negative) | 2e+00 / 1e-03 | 3e-03 / 2e-03 | 5e-04 / 4e-04 | 5e-04 / 4e-04 |
| fp16 | 64 | top logit = 20, student = teacher + 0.05 noise | 0 | -- | -- | -- | -- | -- |
| fp16 | 64 | top logit = 40, student = teacher + 0.05 noise | 0 | -- | -- | -- | -- | -- |
| fp16 | 64 | top logit = 60, student = teacher + 0.05 noise | 0 | -- | -- | -- | -- | -- |

## Teacher 3 x randn; student = teacher + noise, or independent

| logits | classes | case | rows | official | barron | amos | ours (strict) | ours (adaptive) |
|---|---|---|---|---|---|---|---|---|
| fp32 | 16 | student = teacher + 0.0001 noise | 48 | 9e+02 / 1e-01 (24 negative) | 6e+02 / 2e-07 (13 negative) | 2e-07 / 2e-07 | 5e-08 / 4e-08 | 5e-08 / 4e-08 |
| fp32 | 16 | student = teacher + 0.001 noise | 48 | 3e+01 / 8e-03 (4 negative) | 4e+00 / 2e-07 (2 negative) | 2e-07 / 2e-07 | 5e-08 / 4e-08 | 5e-08 / 4e-08 |
| fp32 | 16 | student = teacher + 0.01 noise | 48 | 5e-02 / 1e-03 | 3e-02 / 2e-07 | 3e-07 / 2e-07 | 6e-08 / 4e-08 | 6e-08 / 4e-08 |
| fp32 | 16 | student = teacher + 0.03 noise | 48 | 4e-02 / 7e-04 | 5e-03 / 3e-07 | 2e-07 / 3e-07 | 5e-08 / 5e-08 | 5e-08 / 5e-08 |
| fp32 | 16 | student = teacher + 0.1 noise | 48 | 4e-03 / 6e-05 | 4e-04 / 2e-07 | 3e-07 / 2e-07 | 5e-08 / 4e-08 | 5e-08 / 4e-08 |
| fp32 | 16 | student = teacher + 1 noise | 48 | 3e-05 / 4e-06 | 3e-06 / 2e-07 | 2e-07 / 1e-07 | 6e-08 / 5e-08 | 6e-08 / 5e-08 |
| fp32 | 16 | student = teacher + 3 noise | 48 | 7e-06 / 1e-06 | 1e-06 / 2e-07 | 4e-07 / 5e-07 | 5e-08 / 5e-08 | 5e-08 / 5e-08 |
| fp32 | 16 | independent logits, scale 3 | 48 | 2e-07 / 2e-07 | 4e-07 / 1e-07 | 2e-07 / 4e-07 | 5e-08 / 4e-08 | 5e-08 / 4e-08 |
| fp32 | 16 | independent logits, scale 10 | 48 | 2e-07 / 2e-07 | 2e-07 / 2e-07 | 4e-07 / 6e-07 | 5e-08 / 3e-08 | 5e-08 / 3e-08 |
| fp32 | 1024 | student = teacher + 0.0001 noise | 48 | 9e+01 / 2e-02 (24 negative) | 2e+02 / 2e-07 (16 negative) | 2e-07 / 2e-07 | 5e-08 / 5e-08 | 5e-08 / 5e-08 |
| fp32 | 1024 | student = teacher + 0.001 noise | 48 | 9e-01 / 5e-04 | 2e+00 / 2e-07 | 3e-07 / 2e-07 | 6e-08 / 4e-08 | 6e-08 / 4e-08 |
| fp32 | 1024 | student = teacher + 0.01 noise | 48 | 3e-02 / 1e-04 | 3e-02 / 2e-07 | 4e-07 / 3e-07 | 5e-08 / 4e-08 | 5e-08 / 4e-08 |
| fp32 | 1024 | student = teacher + 0.03 noise | 48 | 3e-03 / 3e-05 | 2e-03 / 2e-07 | 3e-07 / 2e-07 | 5e-08 / 5e-08 | 5e-08 / 5e-08 |
| fp32 | 1024 | student = teacher + 0.1 noise | 48 | 1e-04 / 1e-05 | 2e-04 / 2e-07 | 2e-07 / 3e-07 | 5e-08 / 4e-08 | 5e-08 / 4e-08 |
| fp32 | 1024 | student = teacher + 1 noise | 48 | 1e-06 / 1e-06 | 2e-06 / 2e-07 | 3e-07 / 2e-07 | 5e-08 / 4e-08 | 5e-08 / 4e-08 |
| fp32 | 1024 | student = teacher + 3 noise | 48 | 3e-07 / 5e-07 | 5e-07 / 3e-07 | 2e-07 / 5e-07 | 5e-08 / 4e-08 | 5e-08 / 4e-08 |
| fp32 | 1024 | independent logits, scale 3 | 48 | 3e-07 / 3e-07 | 3e-07 / 3e-07 | 3e-07 / 6e-07 | 5e-08 / 4e-08 | 5e-08 / 4e-08 |
| fp32 | 1024 | independent logits, scale 10 | 48 | 3e-07 / 4e-07 | 2e-07 / 2e-07 | 4e-07 / 2e-06 | 5e-08 / 4e-08 | 5e-08 / 4e-08 |
| fp32 | 32768 | student = teacher + 0.0001 noise | 6 | 5e+01 / 3e-03 (2 negative) | 2e+02 / 2e-07 (1 negative) | 9e-07 / 8e-07 | 5e-08 / 3e-08 | 5e-08 / 3e-08 |
| fp32 | 32768 | student = teacher + 0.001 noise | 6 | 2e+00 / 5e-04 (1 negative) | 1e+00 / 2e-07 | 9e-07 / 9e-07 | 4e-08 / 4e-08 | 4e-08 / 4e-08 |
| fp32 | 32768 | student = teacher + 0.01 noise | 6 | 1e-02 / 5e-05 | 1e-02 / 2e-07 | 8e-07 / 9e-07 | 5e-08 / 4e-08 | 5e-08 / 4e-08 |
| fp32 | 32768 | student = teacher + 0.03 noise | 6 | 1e-03 / 1e-05 | 3e-03 / 2e-07 | 9e-07 / 8e-07 | 5e-08 / 3e-08 | 5e-08 / 3e-08 |
| fp32 | 32768 | student = teacher + 0.1 noise | 6 | 1e-04 / 7e-06 | 2e-04 / 2e-07 | 9e-07 / 8e-07 | 4e-08 / 4e-08 | 4e-08 / 4e-08 |
| fp32 | 32768 | student = teacher + 1 noise | 6 | 1e-06 / 2e-06 | 2e-06 / 1e-07 | 9e-07 / 8e-07 | 3e-08 / 3e-08 | 3e-08 / 3e-08 |
| fp32 | 32768 | student = teacher + 3 noise | 6 | 8e-07 / 3e-06 | 4e-07 / 2e-07 | 7e-07 / 9e-07 | 5e-08 / 4e-08 | 5e-08 / 4e-08 |
| fp32 | 32768 | independent logits, scale 3 | 6 | 1e-06 / 8e-07 | 4e-07 / 1e-07 | 9e-07 / 1e-06 | 4e-08 / 3e-08 | 4e-08 / 3e-08 |
| fp32 | 32768 | independent logits, scale 10 | 6 | 9e-07 / 7e-07 | 1e-07 / 8e-08 | 9e-07 / 2e-06 | 5e-08 / 3e-08 | 5e-08 / 3e-08 |
| bf16 | 16 | student = teacher + 0.0001 noise | 4 | 1e+00 / 4e+03 | 1e+00 / 1e-02 | 7e-03 / 1e-02 | 2e-03 / 2e-03 | 2e-03 / 2e-03 |
| bf16 | 16 | student = teacher + 0.001 noise | 36 | 3e+05 / 5e+04 (1 negative) | 1e+00 / 2e-02 | 2e-02 / 2e-02 | 3e-03 / 3e-03 | 3e-03 / 3e-03 |
| bf16 | 16 | student = teacher + 0.01 noise | 48 | 2e+03 / 3e+01 (21 negative) | 1e+03 / 3e-02 (3 negative) | 1e-02 / 2e-02 | 4e-03 / 3e-03 | 4e-03 / 3e-03 |
| bf16 | 16 | student = teacher + 0.03 noise | 48 | 3e+02 / 6e+00 (23 negative) | 7e+02 / 1e-02 (6 negative) | 1e-02 / 1e-02 | 3e-03 / 3e-03 | 3e-03 / 3e-03 |
| bf16 | 16 | student = teacher + 0.1 noise | 48 | 3e+01 / 2e+00 (6 negative) | 2e+01 / 2e-02 (2 negative) | 1e-02 / 1e-02 | 3e-03 / 3e-03 | 3e-03 / 3e-03 |
| bf16 | 16 | student = teacher + 1 noise | 48 | 5e-01 / 8e-02 | 4e-01 / 2e-02 | 1e-02 / 3e-02 | 3e-03 / 3e-03 | 3e-03 / 3e-03 |
| bf16 | 16 | student = teacher + 3 noise | 48 | 2e-01 / 8e-02 | 2e-02 / 1e-02 | 1e-02 / 2e-02 | 4e-03 / 3e-03 | 4e-03 / 3e-03 |
| bf16 | 16 | independent logits, scale 3 | 48 | 8e-03 / 8e-03 | 1e-02 / 8e-03 | 1e-02 / 3e-02 | 4e-03 / 3e-03 | 4e-03 / 3e-03 |
| bf16 | 16 | independent logits, scale 10 | 48 | 7e-03 / 9e-03 | 9e-03 / 2e-02 | 1e-02 / 6e-02 | 4e-03 / 3e-03 | 4e-03 / 3e-03 |
| bf16 | 1024 | student = teacher + 0.0001 noise | 48 | 1e+00 / 7e+05 | 1e+00 / 4e-02 | 2e-02 / 3e-02 | 3e-03 / 3e-03 | 3e-03 / 3e-03 |
| bf16 | 1024 | student = teacher + 0.001 noise | 48 | 1e+03 / 1e+04 (21 negative) | 1e+00 / 4e-02 | 1e-02 / 3e-02 | 3e-03 / 2e-03 | 3e-03 / 2e-03 |
| bf16 | 1024 | student = teacher + 0.01 noise | 48 | 5e+02 / 9e+00 (18 negative) | 1e+03 / 2e-02 (2 negative) | 2e-02 / 2e-02 | 4e-03 / 3e-03 | 4e-03 / 3e-03 |
| bf16 | 1024 | student = teacher + 0.03 noise | 48 | 6e+01 / 1e+00 (19 negative) | 1e+02 / 1e-02 (1 negative) | 1e-02 / 1e-02 | 3e-03 / 2e-03 | 3e-03 / 2e-03 |
| bf16 | 1024 | student = teacher + 0.1 noise | 48 | 5e+00 / 3e-01 (16 negative) | 1e+01 / 1e-02 (2 negative) | 1e-02 / 1e-02 | 4e-03 / 2e-03 | 4e-03 / 2e-03 |
| bf16 | 1024 | student = teacher + 1 noise | 48 | 6e-02 / 6e-02 | 1e-01 / 2e-02 | 2e-02 / 1e-02 | 3e-03 / 3e-03 | 3e-03 / 3e-03 |
| bf16 | 1024 | student = teacher + 3 noise | 48 | 2e-02 / 1e-02 | 3e-02 / 1e-02 | 2e-02 / 5e-02 | 3e-03 / 3e-03 | 3e-03 / 3e-03 |
| bf16 | 1024 | independent logits, scale 3 | 48 | 1e-02 / 1e-02 | 2e-02 / 1e-02 | 1e-02 / 5e-02 | 4e-03 / 3e-03 | 4e-03 / 3e-03 |
| bf16 | 1024 | independent logits, scale 10 | 48 | 1e-02 / 1e-02 | 2e-02 / 1e-02 | 1e-02 / 1e-01 | 3e-03 / 3e-03 | 3e-03 / 3e-03 |
| bf16 | 32768 | student = teacher + 0.0001 noise | 6 | 3e+04 / 5e+05 (1 negative) | 1e+00 / 4e-02 | 9e-03 / 2e-02 | 2e-03 / 2e-03 | 2e-03 / 2e-03 |
| bf16 | 32768 | student = teacher + 0.001 noise | 6 | 3e+02 / 2e+04 (3 negative) | 1e+00 / 3e-02 | 7e-03 / 2e-02 | 2e-03 / 2e-03 | 2e-03 / 2e-03 |
| bf16 | 32768 | student = teacher + 0.01 noise | 6 | 6e+00 / 5e+00 (3 negative) | 1e+00 / 1e-02 | 1e-02 / 1e-02 | 2e-03 / 2e-03 | 2e-03 / 2e-03 |
| bf16 | 32768 | student = teacher + 0.03 noise | 6 | 9e+00 / 2e-01 (1 negative) | 1e+00 / 7e-03 | 8e-03 / 7e-03 | 2e-03 / 3e-03 | 2e-03 / 3e-03 |
| bf16 | 32768 | student = teacher + 0.1 noise | 6 | 2e+00 / 1e-01 (1 negative) | 6e+00 / 8e-03 (1 negative) | 7e-03 / 7e-03 | 2e-03 / 2e-03 | 2e-03 / 2e-03 |
| bf16 | 32768 | student = teacher + 1 noise | 6 | 1e-02 / 1e-02 | 6e-02 / 7e-03 | 5e-03 / 8e-03 | 4e-03 / 2e-03 | 4e-03 / 2e-03 |
| bf16 | 32768 | student = teacher + 3 noise | 6 | 9e-03 / 1e-02 | 9e-03 / 7e-03 | 7e-03 / 3e-02 | 3e-03 / 2e-03 | 3e-03 / 2e-03 |
| bf16 | 32768 | independent logits, scale 3 | 6 | 9e-03 / 1e-02 | 1e-02 / 8e-03 | 9e-03 / 5e-02 | 2e-03 / 2e-03 | 2e-03 / 2e-03 |
| bf16 | 32768 | independent logits, scale 10 | 6 | 4e-03 / 6e-03 | 9e-03 / 7e-03 | 8e-03 / 1e-01 | 3e-03 / 2e-03 | 3e-03 / 2e-03 |
| fp16 | 16 | student = teacher + 0.0001 noise | 0 | -- | -- | -- | -- | -- |
| fp16 | 16 | student = teacher + 0.001 noise | 0 | -- | -- | -- | -- | -- |
| fp16 | 16 | student = teacher + 0.01 noise | 5 | 6e+00 / 4e-02 (4 negative) | 1e+00 / 7e-04 | 1e-03 / 4e-04 | 4e-04 / 2e-04 | 4e-04 / 2e-04 |
| fp16 | 16 | student = teacher + 0.03 noise | 38 | 7e+00 / 9e-02 (12 negative) | 1e+01 / 1e-03 (3 negative) | 2e-03 / 1e-03 | 4e-04 / 4e-04 | 4e-04 / 4e-04 |
| fp16 | 16 | student = teacher + 0.1 noise | 47 | 6e+00 / 3e-01 (2 negative) | 2e+00 / 3e-03 | 2e-03 / 1e-03 | 4e-04 / 3e-04 | 4e-04 / 3e-04 |
| fp16 | 16 | student = teacher + 1 noise | 48 | 7e-02 / 3e-02 | 5e-02 / 2e-03 | 1e-03 / 2e-03 | 4e-04 / 4e-04 | 4e-04 / 4e-04 |
| fp16 | 16 | student = teacher + 3 noise | 48 | 4e-03 / 1e-02 | 1e-02 / 1e-03 | 2e-03 / 2e-03 (2 not finite) | 4e-04 / 3e-04 | 4e-04 / 3e-04 |
| fp16 | 16 | independent logits, scale 3 | 48 | 1e-03 / 1e-03 | 1e-03 / 1e-03 | 1e-03 / 2e-03 (35 not finite) | 4e-04 / 3e-04 | 4e-04 / 3e-04 |
| fp16 | 16 | independent logits, scale 10 | 48 | 1e-03 / 9e-04 | 2e-03 / 9e-04 | 2e-04 / 9e-04 (46 not finite) | 5e-04 / 3e-04 | 5e-04 / 3e-04 |
| fp16 | 1024 | student = teacher + 0.0001 noise | 0 | -- | -- | -- | -- | -- |
| fp16 | 1024 | student = teacher + 0.001 noise | 0 | -- | -- | -- | -- | -- |
| fp16 | 1024 | student = teacher + 0.01 noise | 7 | 1e+01 / 8e-02 (3 negative) | 3e+01 / 1e-03 (2 negative) | 2e-02 / 1e-03 | 3e-04 / 4e-04 | 3e-04 / 4e-04 |
| fp16 | 1024 | student = teacher + 0.03 noise | 48 | 5e+00 / 1e-01 (18 negative) | 1e+01 / 2e-03 (3 negative) | 2e-02 / 2e-03 | 3e-04 / 4e-04 | 3e-04 / 4e-04 |
| fp16 | 1024 | student = teacher + 0.1 noise | 48 | 6e-01 / 2e-02 | 1e+00 / 2e-03 | 3e-03 / 2e-03 | 4e-04 / 4e-04 | 4e-04 / 4e-04 |
| fp16 | 1024 | student = teacher + 1 noise | 48 | 7e-03 / 3e-03 | 1e-02 / 2e-03 | 2e-03 / 2e-03 | 4e-04 / 4e-04 | 4e-04 / 4e-04 |
| fp16 | 1024 | student = teacher + 3 noise | 48 | 2e-03 / 2e-03 | 3e-03 / 1e-03 | 2e-03 / 6e-03 (11 not finite) | 4e-04 / 4e-04 | 4e-04 / 4e-04 |
| fp16 | 1024 | independent logits, scale 3 | 48 | 2e-03 / 1e-03 | 2e-03 / 2e-03 | not finite | 4e-04 / 3e-04 | 4e-04 / 3e-04 |
| fp16 | 1024 | independent logits, scale 10 | 48 | 2e-03 / 2e-03 | 1e-03 / 2e-03 | not finite | 4e-04 / 3e-04 | 4e-04 / 3e-04 |
| fp16 | 32768 | student = teacher + 0.0001 noise | 0 | -- | -- | -- | -- | -- |
| fp16 | 32768 | student = teacher + 0.001 noise | 0 | -- | -- | -- | -- | -- |
| fp16 | 32768 | student = teacher + 0.01 noise | 3 | 1e+01 / 1e-01 (1 negative) | 6e+01 / 2e-03 (1 negative) | 2e-01 / 2e-03 | 3e-04 / 2e-03 | 3e-04 / 2e-03 |
| fp16 | 32768 | student = teacher + 0.03 noise | 6 | 2e+00 / 5e-02 (1 negative) | 8e+00 / 1e-03 (1 negative) | 8e-02 / 1e-03 | 4e-04 / 1e-03 | 4e-04 / 1e-03 |
| fp16 | 32768 | student = teacher + 0.1 noise | 6 | 5e-01 / 2e-02 | 8e-01 / 1e-03 | 1e-02 / 1e-03 | 3e-04 / 4e-04 | 3e-04 / 4e-04 |
| fp16 | 32768 | student = teacher + 1 noise | 6 | 6e-03 / 2e-03 | 1e-02 / 1e-03 | 2e-03 / 2e-03 | 2e-04 / 3e-04 | 2e-04 / 3e-04 |
| fp16 | 32768 | student = teacher + 3 noise | 6 | 1e-03 / 2e-03 | 2e-03 / 8e-04 | 1e-05 / 3e-03 (5 not finite) | 4e-04 / 3e-04 | 4e-04 / 3e-04 |
| fp16 | 32768 | independent logits, scale 3 | 6 | 9e-04 / 1e-03 | 9e-04 / 2e-03 | not finite | 3e-04 / 3e-04 | 3e-04 / 3e-04 |
| fp16 | 32768 | independent logits, scale 10 | 6 | 1e-03 / 2e-03 | 1e-03 / 2e-03 | not finite | 5e-04 / 3e-04 | 5e-04 / 3e-04 |
| fp32 | 151936 | student = teacher + 0.03 noise | 3 | 3e-03 / 3e-04 | 2e-03 / 3e-07 | 6e-06 / 6e-06 | 3e-08 / 2e-08 | 3e-08 / 2e-08 |
| fp32 | 151936 | student = teacher + 1 noise | 3 | 5e-06 / 1e-05 | 8e-07 / 4e-07 | 6e-06 / 6e-06 | 4e-08 / 3e-08 | 4e-08 / 3e-08 |
| bf16 | 151936 | student = teacher + 0.03 noise | 3 | 2e+01 / 8e-01 (1 negative) | 5e+01 / 2e-02 (1 negative) | 2e-02 / 2e-02 | 2e-03 / 2e-03 | 2e-03 / 2e-03 |
| bf16 | 151936 | student = teacher + 1 noise | 3 | 5e-02 / 2e-02 | 8e-02 / 2e-02 | 7e-03 / 2e-02 | 3e-03 / 2e-03 | 3e-03 / 2e-03 |
| fp16 | 151936 | student = teacher + 0.03 noise | 3 | 3e+00 / 5e-02 (2 negative) | 1e+01 / 4e-03 | 2e-01 / 3e-03 | 2e-04 / 2e-03 | 2e-04 / 2e-03 |
| fp16 | 151936 | student = teacher + 1 noise | 3 | 1e-03 / 2e-03 | 9e-03 / 1e-03 | 1e-03 / 1e-03 | 4e-04 / 2e-04 | 4e-04 / 2e-04 |
