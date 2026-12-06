# Logits path: cost by mode (stablekl 1.1.0 e2b1720, torch 2.4.0+cu124)

GPU: NVIDIA A100-PCIE-40GB; CPU: 4 threads. Forward plus backward. Unless stated otherwise a factor is relative to the official call
(`F.kl_div` on `log_softmax` outputs, `log_target=True`) in the precision of the logits, uncompiled.
"official, compiled" is the official call under `torch.compile(dynamic=False)` relative to itself uncompiled;
"compiled / compiled" is the compiled adaptive mode relative to the compiled official call.

| logits | B x V | official (ms) | FP64 | strict | adaptive | adaptive, compiled | official, compiled | compiled / compiled | CPU FP64 | CPU strict | CPU adaptive |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FP32 | 64x1024 | 0.19 | 1.2 | 4.1 | 3.6 | 1.6 | 1.45 | 1.1 | 2.1 | 12 | 3.8 |
| FP32 | 64x32768 | 0.23 | 2.5 | 12 | 7.1 | 2.1 | 1.67 | 1.2 | 2.4 | 13 | 6.6 |
| FP32 | 32x151936 | 0.49 | 2.6 | 11 | 5.8 | 1.8 | 0.82 | 2.2 | 3.5 | 17 | 8.2 |
| FP32 | 512x151936 | 6.21 | 2.3 | 12 | 5.7 | 1.1 | 0.44 | 2.5 | -- | -- | -- |
| BF16 | 64x1024 | 0.20 | 1.2 | 5.5 | 4.3 | 2.3 | 1.37 | 1.7 | 2.4 | 9.0 | 4.7 |
| BF16 | 64x32768 | 0.21 | 1.9 | 11 | 6.5 | 3.0 | 1.88 | 1.6 | 3.3 | 18 | 8.3 |
| BF16 | 32x151936 | 0.25 | 4.9 | 23 | 12 | 4.2 | 1.54 | 2.7 | 4.6 | 28 | 12 |
| BF16 | 512x151936 | 3.24 | 4.3 | 26 | 11 | 2.0 | 0.43 | 4.6 | -- | -- | -- |
| FP16 | 64x1024 | 0.20 | 1.2 | 5.5 | 4.3 | 2.3 | 1.35 | 1.7 | -- | -- | -- |
| FP16 | 64x32768 | 0.21 | 1.9 | 11 | 6.5 | 3.0 | 1.89 | 1.6 | -- | -- | -- |
| FP16 | 32x151936 | 0.25 | 5.0 | 24 | 12 | 4.3 | 1.57 | 2.7 | -- | -- | -- |
| FP16 | 512x151936 | 3.24 | 4.2 | 26 | 11 | 2.0 | 0.43 | 4.6 | -- | -- | -- |

## Peak GPU memory above the inputs (MB)

| logits | B x V | official | FP64 | strict | adaptive | adaptive, compiled | official, compiled |
|---|---|---|---|---|---|---|---|
| FP32 | 64x1024 | 2 | 4 | 7 | 5 | 2 | 1 |
| FP32 | 64x32768 | 48 | 120 | 218 | 152 | 48 | 16 |
| FP32 | 32x151936 | 111 | 285 | 517 | 361 | 133 | 37 |
| FP32 | 512x151936 | 1780 | 4455 | 8093 | 5643 | 1782 | 594 |
| BF16 | 64x1024 | 1 | 4 | 7 | 5 | 1 | 0 |
| BF16 | 64x32768 | 24 | 116 | 214 | 148 | 40 | 8 |
| BF16 | 32x151936 | 56 | 275 | 508 | 351 | 123 | 19 |
| BF16 | 512x151936 | 890 | 4306 | 7945 | 5494 | 1485 | 297 |
| FP16 | 64x1024 | 1 | 4 | 7 | 5 | 1 | 0 |
| FP16 | 64x32768 | 24 | 116 | 214 | 148 | 40 | 8 |
| FP16 | 32x151936 | 56 | 275 | 508 | 351 | 123 | 19 |
| FP16 | 512x151936 | 890 | 4306 | 7945 | 5494 | 1485 | 297 |

Rows sent to the strict mode by the adaptive mode in these runs: 0.
Graphs compiled per configuration (ours / official): 1/1, 1/1, 1/1, 1/1, 1/1, 1/1, 1/1, 1/1, 1/1, 1/1, 1/1, 1/1.
