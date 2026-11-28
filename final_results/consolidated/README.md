# Consolidated official CIFAR-10 final-test results

This directory is generated from six existing `results.csv` files. It contains
only official CIFAR-10 test observations; rows marked `val` in transfer and
placement sources are excluded. No model inference or patch optimization is
performed. Source CSV SHA-256 hashes are recorded in `summary.json`.

| Source | Test rows |
| --- | ---: |
| `final_results/resnet/untargeted/results.csv` | 12 |
| `final_results/resnet/targeted/results.csv` | 120 |
| `final_results/vgg/targeted/results.csv` | 44 |
| `final_results/transfer/untargeted/results.csv` | 24 |
| `final_results/transfer/targeted/results.csv` | 240 |
| `final_results/placement/results.csv` | 24 |
| Total | 464 |

`all_test_results.csv` contains one row per experimental configuration.
`experiment`, `attack_type`, `source_model`, and `evaluated_model` identify
its origin and receiver; `source_file` is the repository-relative input path.
`split` is `test`, `patch_size` is the side in pixels, `target_class` is the
CIFAR-10 class index or empty for untargeted attacks, and `patch_seed` is the
patch seed. Training and evaluation placement are separate fields:
`fixed_bottom_right` is the fixed corner; `random_bottom_right_training_region`
is random placement in the bottom-right training square, not the full
complement of the held-out block; `held_out_top_left` is the unseen top-left
block. Placement rows use DenseNet-BC as both source and receiver. Transfer
rows use ResNet-18 patches and the receiving model's own clean correctness.

`total_images` is the test set size, `clean_correct` the number correctly
classified without a patch, and `clean_accuracy_pct` is their percentage.
`eligible` is the clean-correct denominator for untargeted ASR, and for
targeted ASR additionally excludes images whose true class is the target.
`learned_successes` and `random_successes` use that same denominator.
ASRs are percentages computed from counts; `gap_pp` is learned minus random,
in percentage points. Targeted and untargeted ASRs have different success
conditions and denominators and must not be interpreted as a direct measure
of relative attack effectiveness.

`attack_summary.csv` has 28 size-level rows across white-box and transfer
experiments. `placement_summary.csv` has eight size, training-placement, and
evaluation-placement rows. Untargeted means give each available seed equal
weight. Targeted means first average seeds within each target, then give all
ten target classes equal weight. This prevents VGG's extra airplane seeds
from overweighting that class. Each control retains its original size and
placement matching protocol. For the placement extension, both training arms
share the same control within each size, seed, and evaluation condition; the
control is repeated in both rows, not a separate independent observation.

`summary.json` includes the same summaries, per-target per-seed counts of
coverage, individual seed values, means, sample standard deviations, minima,
maxima, and ranges. Class SD is the sample SD across ten seed-averaged class
means. Seed SD is the sample SD across seed values. Seed range is maximum
minus minimum; minima and maxima are also supplied. A single-seed sample SD
and range are null. A size-level seed SD or range is present for targeted
attacks only if every target has the same set of at least two seeds. VGG has
three seeds only for airplane at 7x7 and 16x16; all other VGG configurations
have one seed. Its size-level seed uncertainty is therefore null at every
size, while applicable per-target seed variability remains available.
Empty CSV fields represent null or inapplicable values. Values retain Python
floating-point precision; rounding belongs in presentation, not aggregation.

The script checks all source configuration identities, stored rates against
count-derived rates within the source's printed precision, receiver-specific
clean and targeted denominators, and the placement shared-control pairing.
It compares displayed values from the six `final_test_summary.md` files at
their printed precision; the check count and any discrepancies are in
`summary.json`. `docs/results-summary.md` distinguishes historical validation
material from the three-seed transfer results on the final test split.

Reproduce from the repository root with Python 3.11:

```console
python -m scripts.consolidate_final_results
python -m pytest tests/test_consolidate_final_results.py -q
```

`--output PATH` writes the four machine-generated files to another directory;
it must not be inside an original experiment directory. Re-running the
script regenerates deterministic output. This README is maintained separately
and is not overwritten. Results concern digital fixed-corner and the stated
placement experiments on these models and seeds; no physical-world claim is
supported. Test data were used for final evaluation, not tuning. Seed
variability is limited to the observed seeds, and class SD is not seed
uncertainty.

Owner review: Felix Xu confirmed review of the 464 consolidated records and
36 statistical summaries. The review was recorded on 2026-11-27 and was based
on AI-assisted code review, numerical verification, automated test evidence,
and owner confirmation. It was not an independent rerun of all experiments or
a line-by-line code review, and does not replace other owners' verification.
The review in `summary.json` is bound to a hash of the statistical content
and source CSV hashes. New outputs do not automatically inherit the review.
See [AI disclosure](../../docs/AI_DISCLOSURE.md).

Automated verification performed for this consolidation on 2026-11-27: the
13 tests in `tests/test_consolidate_final_results.py` passed, including two
identical regenerations and source-file integrity checks. A separate SHA-256
snapshot of 115 files in the six source directories, including local VGG
backup files, was unchanged after generation. These statements describe this
run; regenerating the CSV files does not itself rerun the test suite.
