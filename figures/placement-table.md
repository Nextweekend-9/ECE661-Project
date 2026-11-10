# Fixed versus randomized placement training

Both arms share one optimization budget (500 steps, Adam, lr 0.05, batch 128, seed 42) and one training-row sequence, so a difference between them is attributable to the placement policy.

A block of placement positions was withheld from BOTH arms during training, which is what makes "positions neither arm saw" true of the randomized arm as well as the fixed one.

The control column is the unchanged patch initialization at the same size and positions. The gap is the informative quantity.

| Size | Evaluated at | Training arm | Learned ASR | Control | Gap |
| --- | --- | --- | --- | --- | --- |
| 7 | Training position | Fixed-placement training | 0.0449 (213/4746) | 0.0141 (67/4746) | +3.08 pp |
| 7 | Training position | Random-placement training | 0.0297 (141/4746) | 0.0141 (67/4746) | +1.56 pp |
| 7 | Unseen positions | Fixed-placement training | 0.0394 (187/4746) | 0.0438 (208/4746) | -0.44 pp |
| 7 | Unseen positions | Random-placement training | 0.1317 (625/4746) | 0.0438 (208/4746) | +8.79 pp |
| 16 | Training position | Fixed-placement training | 0.9008 (4275/4746) | 0.2179 (1034/4746) | +68.29 pp |
| 16 | Training position | Random-placement training | 0.7948 (3772/4746) | 0.2179 (1034/4746) | +57.69 pp |
| 16 | Unseen positions | Fixed-placement training | 0.8542 (4054/4746) | 0.3331 (1581/4746) | +52.11 pp |
| 16 | Unseen positions | Random-placement training | 0.8030 (3811/4746) | 0.3331 (1581/4746) | +46.99 pp |
