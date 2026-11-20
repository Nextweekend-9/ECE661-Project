# Untargeted transfer final test (ResNet-18 -> DenseNet-BC, VGG16-BN)

Official CIFAR-10 test batch (MD5 `40351d58...`): DenseNet 9420/10000 clean
correct, VGG 9293/10000. Twelve existing ResNet-18 patches (seeds 42, 43, 44;
sizes 3, 5, 7, 16) were applied unchanged. No patch was optimized, tuned or
selected on test data.

**Gate.** Before the test pass, every receiver reproduced its recorded
validation accuracy (DenseNet 4746/5000, VGG 4699/5000). The seed-42
validation re-evaluation equals the committed `artifacts/transfer/*-from-resnet.json`
counts exactly: 8 of 8 configurations, 0 mismatching counts.

ASR uses each receiver's own clean-correct test images. Gap = learned minus
same-size, same-position random control, in percentage points.

| Size | DenseNet learned / gap (seed range) | VGG learned / gap (seed range) |
| ---: | ---: | ---: |
| 3 | 0.63% / +0.18 (+0.11 .. +0.23) | 0.74% / +0.28 (+0.22 .. +0.34) |
| 5 | 1.30% / +0.35 (+0.27 .. +0.46) | 2.23% / +1.27 (+0.63 .. +2.32) |
| 7 | 2.54% / +0.94 (+0.73 .. +1.11) | 6.64% / +4.77 (+0.65 .. +8.90) |
| 16 | 51.59% / +29.75 (+25.93 .. +32.85) | 67.46% / +39.68 (+26.37 .. +47.19) |

*Means over three seeds; ranges are the per-seed minimum and maximum.*
White-box reference from `final_results/resnet/untargeted`: 16x16 learned
89.93%, control 19.40%.

**What holds on test.** Every gap is positive in every seed. At 16x16 the
seed-mean ordering white-box > VGG > DenseNet holds. Seed 42 alone repeats
the validation pattern: test minus validation gap averages -0.04 pp over its
8 configurations (range -0.57 to +0.56).

**What depends on the patch seed.** VGG at 7x7 gives +8.90, +4.76 and +0.65 pp
for seeds 42, 43 and 44, so the validation headline "+9.30 pp at 7x7" is the
strongest of the three seeds, not a typical value. VGG beats DenseNet by gap
at 5x5 in all seeds, but at 7x7 it loses in seed 44 and at 16x16 it loses in
seed 43 (+26.37 against +32.85). "VGG is the more fragile receiver" is a
seed-mean statement, not one that holds for every patch.

Across all 24 seed-size-model configurations, test minus validation gap
averages -0.19 pp (range -1.31 to +0.56).

Figures (from `python -m scripts.plot_final_results`): `asr_vs_patch_size.png`
(learned vs control per model, seed band), `validation_vs_test.png`; table:
`transferability_table.md` / `.csv` (white-box and both receivers).

Files: `results.csv` (one row per run, configuration and split),
`validation_comparison.csv`, `summary.json`, per-run JSON and per-image
predictions under `predictions/`.
