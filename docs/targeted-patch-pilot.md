# Targeted universal patch pilot

> **Historical experimental notes.** This document is not the reproduction guide
> for the official CIFAR-10 experiment. Follow the
> [official CIFAR-10 experiment guide](official-cifar10-experiments.md) instead.

`attacks.targeted` optimizes one RGB pixel patch with a frozen, evaluation-mode
classifier. The public model still accepts raw `[0,1]` images; the unchanged
`attacks.patch.apply_patch` inserts the shared patch before internal normalization.
Only the patch is passed to Adam. Targeted cross-entropy is minimized, and patch
pixels are projected to `[0,1]` after each step. Neither model gradients nor
BatchNorm/dropout training behavior are enabled.

`evaluation.targeted.targeted_asr` counts successes only where clean prediction
equals the true label AND the true label differs from the target. A zero
eligible denominator produces `asr=None`. `evaluate_targeted` uses the same
clean eligibility for the optimized patch and the random-patch control, and
retains all validation predictions for audit.

Run exactly one pilot in `ece661-project` from the repository root:

```powershell
python -B -m scripts.pilot_targeted_patch --data-root "D:\ECE661\hw2\data" --checkpoint results/vgg-baseline-seed42-100ep-20261104/training/best.pt --output-dir results/targeted-vgg-class0-7x7-seed42-pilot-20261104 --device cuda --target-class 0 --patch-size 7 --top 25 --left 25 --steps 200 --learning-rate 0.05 --batch-size 128 --probe-size 1024 --seed 42
```

The checkpoint, paths, square patch size, target, location `(top,left)`, steps,
LR, batch size, probe size and seed are configurable. The entry point refuses
to overwrite a nonempty output directory and expects a best-validation VGG
checkpoint whose saved clean accuracy is reproduced before reporting results.
There is no sweep or validation-based checkpoint/step selection.

## Data and measurement choices

- Reuse `CourseCIFAR10` and retain the 45,000/5,000 course split. Only labeled
  train/validation arrays are opened; no test files are used.
- Patch optimization uses training samples whose true label differs from the
  target. For target 0, the pool is 40,471. No clean-correct filtering or image
  augmentation is applied during this first fixed-placement pilot.
- The loader shuffles with seed 42 and cycles only if needed. At 200 steps with
  batch size 128, exactly 25,600 distinct training samples are used, less than
  one pass through the pool.
- The patch is initialized Uniform[0,1] with a dedicated seed-42 generator.
  The unchanged initialization is the random control, providing a paired
  before/after optimization comparison at identical size and position.
- Initial/final targeted losses are measured on the SAME seed-43 selection of
  1,024 non-target TRAINING samples. These comparable measurements are distinct
  from the per-step minibatch losses, which use different images.
- Validation is evaluated only after the final update; it does not select
  hyperparameters, optimization steps or the patch state.
- The model's full state (parameters, BatchNorm buffers and normalization) is
  cloned before and checked exactly after optimization/evaluation. SHA256 state
  fingerprints and the source checkpoint file hash are also recorded.

## Outputs

All generated outputs are under the Git-ignored `results/` directory:

- `patch.pt`: authoritative float patch, unchanged random control, configuration
  and measurement summary; load with `torch.load(..., weights_only=True)`.
- `patch.npy`: float32 `[3,7,7]` patch export.
- `patch.png`, `random_patch.png`, `patch_comparison.png`: visualization only;
  PNG quantizes pixels, so use the float tensor for evaluation.
- `optimization.csv`: targeted minibatch CE and L2 patch gradient BEFORE each
  update; pixel min/max/mean/std and boundary fraction AFTER projection.
- `optimization.png`: loss, gradient and pixel-statistic curves.
- `validation_predictions.csv`: all 5,000 validation row IDs, labels,
  clean/optimized/random predictions, target probabilities and eligibility.
- `prediction_examples.png`: first two eligible successes and first two eligible
  failures, if available. These are outcome-selected illustrations, not an
  unbiased sample and not the basis for computing ASR.
- `training_probe_indices.json`, `summary.json`: reproducible probe rows and
  experiment configuration, timing, counts and integrity checks.

## Measured pilot

On RTX 5080, the command above completed 200 steps in 4.3569 seconds. The entry
point measured 6.5084 seconds including loading, probes, validation and plotting
(excluding the final small artifact writes). Adam LR stayed at 0.05.

| Measurement | Actual result |
|---|---:|
| Fixed training-probe initial / final targeted CE | 13.32891893 / 7.24485040 |
| First / last minibatch targeted CE | 13.39624310 / 6.78564215 |
| Clean validation correctness | 4705/5000 = 94.10% |
| Eligible non-target, clean-correct validation samples | 4188 |
| Learned patch targeted ASR | 155/4188 = 3.7011% |
| Random initialization/control targeted ASR | 11/4188 = 0.2627% |
| Patch min / max / mean / std | 0 / 1 / 0.453895 / 0.413829 |
| Pixels exactly at 0 or 1 | 55.7823% |
| Patch gradient L2 min / max | 0.736165 / 2.207916 |
| Finite, nonzero gradient steps | 200/200 |
| Classifier parameters / full state tensors checked | 58 / 99, all unchanged |

The denominator is 4705 clean-correct rows minus 517 clean-correct Airplane
rows. Originally misclassified images and all true-target images are excluded.
The learned patch exceeds the paired control by 3.4384 percentage points, but
absolute attack success remains low under this limited budget/location.

The full CPU suite was executed: **84 passed**, including 14 new focused tests
for optimization through preprocessing, projection, classifier state integrity,
ASR eligibility, control matching and error cases. No runtime or numerical
warnings were emitted by the GPU pilot.

Only one seed, location, target and small budget were measured. A single random
control does not estimate random-patch variability. Training loss reduction is
not evidence of high held-out ASR, and outcome-selected examples should not be
used to characterize typical success. Longer budgets or other locations would
be separate experiments; none were launched here.
