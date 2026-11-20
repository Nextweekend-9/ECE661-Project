# Targeted transfer final test (ResNet-18 -> DenseNet-BC, VGG16-BN)

Official CIFAR-10 test batch (MD5 `40351d58...`): DenseNet 9420/10000 clean
correct, VGG 9293/10000. 120 existing ResNet-18 targeted patches (3 seeds x
10 targets x 4 sizes) were applied unchanged to each receiver. No patch was
optimized, tuned or selected on test data.

**Gate.** Each receiver reproduced its recorded validation accuracy before
the test pass. The seed-42 validation re-evaluation equals the committed
`artifacts/transfer/*-targeted-from-resnet.json` counts exactly: 80 of 80
configurations, 0 mismatching counts.

Targeted ASR excludes clean-correct images whose true label is the target,
so the denominator differs per target. Gap is over the same-size,
same-position random control.

Mean over the 10 targets and 3 seeds:

| Size | DenseNet learned / gap | VGG learned / gap |
| ---: | ---: | ---: |
| 3 | 0.08% / +0.03 | 0.11% / +0.06 |
| 5 | 0.23% / +0.12 | 0.45% / +0.34 |
| 7 | 0.58% / +0.41 | 1.09% / +0.88 |
| 16 | 29.86% / +27.43 | 38.77% / +35.68 |

16x16, seed mean (per-seed gap range):

| Target | DenseNet learned / gap | VGG learned / gap |
| --- | ---: | ---: |
| airplane | 46.3% / +45.9 (39.2 .. 57.6) | 73.1% / +68.8 (67.2 .. 70.1) |
| automobile | 44.9% / +44.4 (32.2 .. 52.9) | 49.2% / +48.9 (31.3 .. 76.6) |
| deer | 41.1% / +40.9 (21.2 .. 54.5) | 73.1% / +71.1 (39.3 .. 92.3) |
| truck | 40.7% / +34.7 (32.0 .. 36.9) | 71.3% / +61.9 (51.3 .. 71.0) |
| bird | 43.4% / +32.1 (28.3 .. 35.4) | 48.2% / +38.5 (10.6 .. 60.5) |
| ship | 18.4% / +17.5 (16.7 .. 18.2) | 7.7% / +7.6 (0.1 .. 16.7) |
| cat | 19.8% / +16.7 (7.5 .. 23.0) | 30.1% / +28.9 (18.5 .. 44.1) |
| dog | 17.0% / +16.5 (9.8 .. 20.2) | 10.4% / +10.2 (0.2 .. 22.9) |
| horse | 13.8% / +13.6 (11.1 .. 16.4) | 12.1% / +10.8 (7.7 .. 16.9) |
| frog | 13.3% / +12.1 (9.4 .. 14.9) | 12.7% / +10.1 (2.9 .. 18.1) |

**What holds on test.** Seed 42 alone repeats the validation result: test
minus validation gap averages +0.02 pp over its 80 configurations (range
-1.11 to +1.63), vehicles lead and dog is near zero on VGG (+0.23 pp). Over
all seeds, 16x16 is the only size with a large effect, and every 16x16 gap is
positive. Within each seed the two receivers rank the ten targets similarly
(Spearman 0.92, 0.60 and 0.94 for seeds 42, 43, 44).

**What depends on the patch seed.**

- *Which targets are easy.* Deer is the strongest target in seeds 43 and 44
  on both receivers, and is mid-table in seed 42. The validation finding
  "vehicles easiest, animals hardest, dog hardest" describes the seed-42
  patches. Across seeds, rank agreement on one receiver is only 0.61 to 0.83.
- *How large one target's gap is.* The same 16x16 target varies by up to
  53 pp across seeds (VGG deer +39.3 to +92.3; VGG automobile +31.3 to +76.6).
  A single-seed per-class number should not be quoted as that class's
  difficulty.
- *Below 16x16.* Seed 42 has one cell over +2 pp out of 60 (VGG 7x7 bird,
  +2.27). Over three seeds, 6 of 180 cells exceed +2 pp, all on VGG at 7x7,
  the largest +5.05 (cat, seed 44); 21 are negative. "No clear effect below
  16x16" still describes the means, with weak, seed-dependent signal on VGG
  at 7x7.

Across all 240 seed-target-size-model configurations, test minus validation
gap averages -0.03 pp (range -1.49 to +1.67).

Figures (from `python -m scripts.plot_final_results`): `targeted_gap_heatmap.png`
(seed-mean gap, 10 targets x 4 sizes), `targeted_16x16_by_seed.png` (every
seed per target), `validation_vs_test.png`.

Files: `results.csv`, `validation_comparison.csv`, `summary.json`, per-run
JSON and per-image predictions under `predictions/`.
