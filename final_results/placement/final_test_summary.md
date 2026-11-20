# Placement extension final test (DenseNet-BC)

Official CIFAR-10 test batch (MD5 `40351d58...`): DenseNet 9420/10000 clean
correct. The 24 saved patches of the three committed placement runs (seeds
42, 43, 44; fixed and random arm; learned and control; 7x7 and 16x16) were
re-evaluated with the original placement policies. Nothing was optimized,
tuned or selected on test data. The budget-probe run is not part of the
proposal's comparison and was not evaluated.

**Gate.** The checkpoint reproduced its recorded validation accuracy
(4746/5000) before the test pass. Re-evaluating each run on validation
reproduced its committed result file exactly: 3 of 3 seeds, 16 counts each,
0 mismatches. Unseen positions are drawn from a generator seeded with
seed + 1, so the test pass uses the same position sequence.

Gap over the matched random control, percentage points; seed mean
(per-seed values for seeds 42, 43, 44):

| Size | Evaluated at | Fixed arm | Random arm | Control |
| --- | --- | ---: | ---: | --- |
| 7x7 | Training position | **+4.93** (2.91, 5.68, 6.19) | +1.40 (1.61, 1.01, 1.57) | 1.50-1.69% |
| 7x7 | Unseen positions | -0.27 (-0.71, -0.35, +0.25) | **+8.42** (8.90, 5.94, 10.42) | 3.80-4.66% |
| 16x16 | Training position | **+66.62** (67.78, 68.69, 63.40) | +57.14 (55.97, 55.65, 59.82) | 21.53-22.45% |
| 16x16 | Unseen positions | +45.56 (51.33, 56.71, **28.64**) | **+47.93** (45.58, 49.10, 49.10) | 31.88-34.45% |

**All three validation findings hold on test.**

1. Fixed-placement training wins at its training position at both sizes in
   every seed, with no overlap between the arms' seed ranges.
2. At 7x7 the fixed arm retains nothing at unseen positions: its three seeds
   straddle zero. The random arm keeps +5.94 to +10.42 pp there.
3. At 16x16 the random arm is more reliable at unseen positions. The fixed
   arm's seed spread is 28.07 pp against the random arm's 3.52 pp, and seed
   44 is again the fixed arm's collapse (+28.64, validation +28.72).

Test minus validation gap averages -0.56 pp over the 24 configurations
(range -2.25 to +0.82).

Scope is unchanged: one receiver, digital placement, a withheld top-left
block, and a random arm trained on the bottom-right square rather than the
block's full complement (see `docs/placement-results.md`).

Figures (from `python -m scripts.plot_final_results`): `fixed_vs_random.png`
(seed-mean gap with per-seed points), `validation_vs_test.png`.

Files: `results.csv`, `validation_comparison.csv`, `summary.json`, per-run
JSON and per-image predictions under `predictions/`.
