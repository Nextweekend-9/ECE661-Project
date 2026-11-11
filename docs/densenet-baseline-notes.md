# DenseNet CIFAR-10 Baseline: Weight Source and Verification Notes

Owner: Han Tang (Member C).

**Current status (2026-11-11): the baseline used for every reported result is
DenseNet-BC (1,000,618 parameters), trained from scratch on the shared split, at
validation accuracy 0.9492 (4,746/5,000). See section 8.**

Read the sections in that light, because the document grew chronologically and the
first half is no longer about the model we use:

| Sections | What they cover | Still live? |
| --- | --- | --- |
| 1-4 | A third-party pretrained DenseNet-121 checkpoint, its provenance, and an unexplained accuracy gap | **Historical.** That checkpoint was dropped; `pretrained` now defaults to `False`. The section-4 gap no longer affects any result. |
| 5-7 | Convention and alignment with teammates' branches; the pretrained-vs-scratch problem | Resolved, with the package-collision note in section 7 updated to record what actually happened |
| 8 onward | The from-scratch DenseNet-BC run, load-path verification, split identity, and the cross-model table | **Live.** This is the baseline. |

The title keeps "Weight Source" because documenting weight sources is a proposal
commitment, and the chain from third-party checkpoint to from-scratch training is
itself part of that record.

## 1. Weight source

| Field | Value |
|---|---|
| Hub repo | [`edadaltocg/densenet121_cifar10`](https://huggingface.co/edadaltocg/densenet121_cifar10) |
| File | `pytorch_model.bin` (4,392,661 bytes, 722 tensors) |
| License | MIT |
| Author's code | [`edadaltocg/detectors`](https://github.com/edadaltocg/detectors), `src/detectors/models/densenet.py` |
| Reported accuracy | 0.9391 (`eval_results.json`: `best_accuracy`, epoch 299; `last_accuracy` 0.9385) |

No course document requires training classifiers from scratch. Topic 5 says only
"Implement the Adversarial Patch generation process described in [1] for CIFAR-10
classifiers." Our proposal commits to documenting "architectures, **weight sources**,
preprocessing, and clean accuracy", which this file provides.

## 2. Architecture — verified against the author's implementation

The Hub model card advertises `timm.create_model("hf-hub:edadaltocg/densenet121_cifar10")`.
**This does not work.** It resolves to timm's standard `densenet121` (growth_rate=32,
num_init_features=64) and fails with shape mismatches. The checkpoint actually depends
on the author's `detectors` package, which registers a custom architecture under that name.

Reading `detectors/models/densenet.py` (`_create_densenet_small`), the real model is:

- `growth_rate=12`, `block_config=(6, 12, 24, 16)`, `num_init_features=24`, `bn_size=4`, `num_classes=10`
- `features.conv0` replaced with `Conv2d(3, 24, kernel_size=3, padding=1, bias=False)`
- `features.norm0` replaced with `nn.Identity()`
- `features.pool0` replaced with `nn.Identity()`

Note that timm's DenseNet fuses BatchNorm and ReLU into a single `BatchNormAct2d` at
`norm0`, so setting `norm0 = Identity()` removes **both** the normalization and the
stem activation. Our torchvision-based reimplementation must therefore also neutralize
torchvision's separate `relu0`, which it does. This is invisible to `load_state_dict`
because ReLU holds no parameters.

**Verification performed:** we instantiated the author's exact model (via timm
`_create_densenet` plus their documented substitutions), loaded the released
state_dict into both it and our [`models/densenet.py`](../models/densenet.py)
wrapper, and compared logits on identical input.

```
max abs diff: 0.0        EQUIVALENT: True
```

Both also load the released state_dict with `strict=True` and zero missing/unexpected keys.
Our implementation is bit-exact with the author's. **Architecture is ruled out as a source
of the accuracy discrepancy below.**

## 3. Preprocessing — a confirmed difference from our pipeline

Normalization constants match what we use (`detectors/data/constants.py`):

```
CIFAR10_DEFAULT_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_DEFAULT_STD  = (0.2023, 0.1994, 0.2010)
```

However, the author's `scripts/train.py` builds the eval transform through
`timm.data.resolve_data_config(model.default_cfg)` + `timm.data.create_transform(...)`,
with `crop_pct=0.875` and `interpolation="bilinear"`. Reproducing that call yields:

```
Compose(
    Resize(size=36, interpolation=bilinear, antialias=True)
    CenterCrop(size=(32, 32))
    MaybeToTensor()
    Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
)
```

The reported 0.9391 was therefore measured on images **upsampled to 36x36 and
center-cropped back to 32x32**, not on raw 32x32 CIFAR-10 images.

Section 4 measures the effect of this difference on the validation split.

## 4. Verification on the validation split (official pipeline)

Data: official torchvision CIFAR-10 pipeline, `cifar-10-python.tar.gz` downloaded from
`cs.toronto.edu`, MD5 verified against torchvision's expected checksum:

```
expected: c58f30108f718f92721af3b95e74349a
actual:   c58f30108f718f92721af3b95e74349a
```

Split: our shared stratified validation split (5,000 images, `val_fraction=0.1`,
`seed=42`). Measured by [`scripts/verify_densenet_baseline.py`](../scripts/verify_densenet_baseline.py).

| Preprocessing | Validation accuracy |
|---|---|
| raw 32x32 | 0.9542 (4771/5000) |
| Resize(36, bilinear) + CenterCrop(32) | **0.9990 (4995/5000)** |

**Interpretation.** These validation images are part of the 50,000-image training split
this checkpoint trained on, so both numbers are inflated and neither is a held-out result.
That is exactly what makes the comparison informative: a 300-epoch-trained network
evaluated the way it was trained should essentially saturate on its own training data, and
0.9990 does. The raw-32x32 path scores only 0.9542 **on data the model memorized**, which
is far too low for a correctly-fed network.

**Conclusion: `Resize(36) + CenterCrop(32)` is this checkpoint's native preprocessing, and
feeding raw 32x32 pixels puts the model slightly off-distribution.** Our usage is now
verified correct, which was the goal of this check.

### The test-split gap is NOT explained

Our earlier 0.8969 figure was measured on raw 32x32, i.e. through the non-native
preprocessing path. The validation results above show that this preprocessing choice
costs accuracy, so it is a **plausible contributor** to that gap — but how much of the
4.2-point difference it accounts for has **not been measured**, and nothing here
establishes that it is the whole story.

We have not re-measured the test split under the native transform, and deliberately will
not: the test split is reserved (section 5), and exact reproduction of the upstream number
is not required for this project. **The 0.8969 vs 0.9391 discrepancy therefore remains an
open, unexplained observation** and must be described that way in the report. Do not state
or imply that preprocessing accounts for it.

A further caveat applies to the upstream number itself. The author's `train.py` sets
`val_dataset = create_dataset(args.dataset, split="test")` — their "validation" set **is**
the CIFAR-10 test split, and `best.pth` is selected on it. The published 0.9391 is thus a
best-epoch-on-test figure with model selection performed on the same data, which is
optimistically biased. It is not a clean held-out number and should be cited with that
caveat in the report.

Other factors remain open and are recorded rather than resolved:

1. **Which checkpoint was released.** `train.py` saves `best.pth` and the card reports
   `best_accuracy` (0.9391); `last_accuracy` is 0.9385. Whether `pytorch_model.bin` is the
   best or the last checkpoint is unverified.
2. **Image decoding path.** The 0.8969 measurement decoded PNGs from a Hugging Face parquet
   mirror rather than the official binary batches. Whether that is lossless is
   **unverified and is not assumed**; it is now moot, since that measurement has been
   superseded by the official-pipeline results above.

## 5. Experimental convention: raw 32x32 input — CONFIRMED against Felix's VGG

> **Status (2026-11-06): the input convention is CONFIRMED.** Felix Xu's
> `feature/vgg-targeted` branch independently implements the identical convention, so no
> negotiation is needed on this point. Verified by reading his code, not by asking:
>
> - `models/vgg.py` docstring: "Map float [B, 3, 32, 32] pixels in [0, 1] to [B, 10] raw
>   logits... There is no ImageNet resizing, pretrained state, or output softmax" and
>   "Apply adversarial patches BEFORE calling this model."
> - His `CIFAR10Normalize` uses mean `(0.4914, 0.4822, 0.4465)` and std
>   `(0.2023, 0.1994, 0.2010)` — **bit-identical to the constants in `models/densenet.py`**.
> - His `datasets/official_cifar10.py` yields CHW float32 pixels in [0, 1] with no
>   normalization in the dataset.
>
> **Separately, the train/validation SPLIT is NOT aligned — see section 7.**

**The convention.** Models accept raw 32x32 CIFAR-10 images with pixel values in [0, 1].
The only preprocessing a model performs is its own channel normalization, applied
**inside** `forward()` after any patch has been placed. No resizing, no cropping, no
augmentation at evaluation time.

**This deliberately differs from how the DenseNet checkpoint was trained and evaluated.**
Its author used `Resize(36, bilinear) + CenterCrop(32)` (section 3). Under our convention
the model is fed off-distribution inputs relative to its training, and section 4 measures a
real accuracy cost from this: 0.9542 vs 0.9990 on the validation split. Whoever prepares
the VGG and ResNet baselines should check their own checkpoints' native transforms and
record any equivalent divergence.

**Why raw 32x32 regardless.** The native transform distorts the patch: a 32->36 upsample
scales patch pixels by 1.125, and the subsequent centre crop removes 2 pixels from each
edge, so a patch placed at or near a corner is **partially cropped away**. That breaks the
exact pixel semantics the size study (3x3 / 5x5 / 7x7 / 16x16) and the placement extension
depend on — a "3x3 patch at (0,0)" would no longer mean what it says.

**The cost, stated plainly.** Every classifier starts from a lower clean accuracy than its
published figure. This is a real limitation of our setup, not a free choice:

- Clean accuracy must be reported under our convention, never quoted from the model cards.
- A lower clean-correct pool means smaller ASR denominators, so ASR estimates carry more
  sampling noise, and the pool itself may be biased toward easier images — which could
  shift measured ASR in either direction.
- Cross-model transfer comparisons are affected unevenly if the three checkpoints diverge
  from their native preprocessing by different amounts.

These consequences must be carried into the report's limitations section rather than
treated as resolved.

## 6. Data split usage log

Per the proposal, "All patch selection and tuning will use training or validation data"
and the test split is reserved for final evaluation.

| Date | Split | Images | Purpose | Notes |
|---|---|---|---|---|
| 2026-11-02 | **test** | 10,000 (full) | One-off clean accuracy check of the DenseNet baseline (0.8969, raw 32x32) | Via a Hugging Face parquet mirror. Recorded here for disclosure. No tuning, model selection, or hyperparameter choice was made from this measurement. Superseded by the validation-split results in section 4; not repeated. |
| 2026-11-03 | train/val | 5,000 (val) | Preprocessing and model-usage verification (section 4) | Official torchvision pipeline, MD5 verified. No test data touched. |

**Going forward, baseline development, patch optimization, and all tuning use the
train/validation splits only.** The test split is reserved for final reported results.

## 7. Cross-branch alignment with Felix Xu's VGG work (checked 2026-11-06)

Verified by reading `origin/feature/vgg-targeted` at commit `6e1c967`, not from his
description of it.

### Aligned — no team negotiation needed

| Item | Status |
|---|---|
| Dataset source | **Same.** Both use `torchvision.datasets.CIFAR10(train=True, download=True)` from `cs.toronto.edu`, with the published archive MD5 verified. |
| Class order | **Same.** Both assert airplane..truck = 0..9; he additionally verifies `batches.meta`. |
| Pixel convention | **Same.** CHW float32 in [0, 1], no normalization in the dataset. |
| Normalization | **Same.** Inside the model, after patch insertion; identical mean/std constants. |
| No resize/crop | **Same.** He feeds raw 32x32 (section 5). |
| `attacks/patch.py` | **Identical file** on `feature/vgg-targeted` and `feature/resnet-untargeted`; the shared interface has not diverged. |
| Targeted ASR | **Same definition.** His `evaluation/targeted.py` uses `eligible = (clean == labels) & (labels != target)`, success `= eligible & (patched == target)`, and returns `None` for an empty denominator — matching `evaluation/metrics.py`. |

He also never instantiates the official test split at all (`official_test_instantiated: false`),
which is stricter than our usage log in section 6.

### NOT aligned — train/validation split

Both produce 45,000 train / 5,000 validation with exactly 500 validation images per class,
both nominally "seed 42". **The actual images differ almost completely.**

Measured directly, running both split functions over the same official labels:

```
val index sets IDENTICAL: False
val overlap: 494/5000 = 9.9%   (independent splits overlap ~10% by chance)
```

Cause: he permutes with a NumPy `PCG64` generator; `datasets/cifar10.py` uses Python's
`random.Random`. The same seed number in two different RNGs yields unrelated permutations.

**Consequence.** Transfer evaluation requires every model to be scored on the same images
in the same order — `evaluation.metrics.common_clean_correct` enforces identical labels in
identical order and will reject misaligned records.

**RESOLVED (2026-11-06): we adopted Felix's split.** His `datasets/official_cifar10.py` is
copied into this branch **verbatim** (verified by `diff` against
`origin/feature/vgg-targeted`), so the file is identical on both branches and merges
without conflict. Running his `record_dataset()` over our MD5-verified official archive
produced `data/cifar10/split_seed42.npz` and `provenance.json`. Confirmed identical to his:

```
saved split == his algorithm recomputed: True
val first 12 indices: [2, 3, 11, 14, 15, 45, 76, 83, 99, 105, 108, 109]
```

(Our previous `random.Random` split began `[5, 7, 29, 36, ...]` and is no longer used.)
The guarantee is structural, not a one-off check: his `OfficialCIFAR10.__init__`
recomputes the split on every load and raises if the saved indices disagree.

`datasets/cifar10.py` is now superseded for experiment work and kept only so the earlier
measurements in section 4 remain reproducible.

### Open methodological issue: pretrained vs. trained-from-scratch

Felix trains VGG16-BN **from scratch** (`models/vgg.py` is randomly initialized; his
`train` phase produces `training/best.pt`). Our DenseNet uses **third-party pretrained
weights trained on all 50,000 official training images**.

This is not a style difference; it biases the transfer study specifically:

- His VGG never sees its validation images, so his validation accuracy is genuinely held out.
- Our DenseNet was trained upstream on the full training partition, which **contains
  whichever 5,000 images we designate as validation**. Our validation accuracy is measured
  on data the network already fit — which is exactly why section 4 reads 0.9990.
- Aligning the split does **not** fix this. The leakage follows from the upstream training
  set, not from which subset we call validation.

So a transfer table mixing these two models compares a held-out number against a
memorized one.

**RESOLVED (2026-11-06): we train DenseNet from scratch.** `training/densenet.py` trains
the DenseNet-BC architecture (1,000,618 parameters) from random initialization on the
shared split, deliberately reusing Felix's recipe so the baselines differ in architecture
rather than training protocol: SGD lr 0.1 / momentum 0.9 / weight decay 5e-4,
`CosineAnnealingLR` to 0, batch size 128, 100 epochs, seed 42, and his
`datasets/augmentation.py` (RandomCrop 32 pad 4 + horizontal flip) copied verbatim.

This also retires the problems in sections 3 and 4: a model we train ourselves on raw
32x32 inputs has no preprocessing divergence, and the unexplained 0.8969 vs 0.9391 gap
becomes a historical note about a checkpoint we no longer use rather than an open issue
affecting our results.

The third-party checkpoint stays reachable via `DenseNet121CIFAR10(pretrained=True)` for
reproducing section 4 only. `pretrained` now defaults to `False`.

### Package collision — happened as predicted; authoritative loader recorded

Both branches add a `datasets/` package. His `datasets/__init__.py` re-exports
`CourseCIFAR10`; ours is empty. After a merge the tree would carry two CIFAR-10 loaders
(`datasets/cifar10.py` and `datasets/official_cifar10.py`) that disagree on the split —
a silent-wrong-results hazard rather than a merge conflict Git would flag.

**This is now the state of the tree, and the hazard is real.** Measured 2026-11-11:
the two loaders' validation sets share only **494 of 5,000** images, which is what
independent 10% draws from 50,000 would overlap by chance. They are effectively
different splits.

**`datasets.official_cifar10.OfficialCIFAR10` is authoritative for every reported
number.** Every result in `artifacts/` comes from it; `scripts/transfer_eval.py`,
`scripts/targeted_transfer_eval.py` and `scripts/placement_experiment.py` all import
it and none import `datasets.cifar10`.

Three scripts still use the course loader: `scripts/eval_densenet_clean_accuracy.py`,
`scripts/verify_densenet_baseline.py` and `scripts/smoke_check_end_to_end.py`. None
produces a reported result — the first two predate the shared split and the third is
an integration check of patch bounds, locality and gradient flow, where the split does
not affect what is being asserted. So no reported number is contaminated, but any new
measurement script must import `official_cifar10`, and a reader comparing a number
from those three scripts against anything in `artifacts/` is comparing across splits.

## 8. From-scratch training result (run 2026-11-06, Colab T4)

The from-scratch run described in section 7 completed 100/100 epochs.

| Quantity | Value |
| --- | --- |
| Best validation accuracy | **0.9492** |
| Final epoch (99) validation accuracy | 0.9488 |
| Final epoch training accuracy | 0.9991 |
| Final epoch training loss | 0.0056 |
| Final epoch validation loss | 0.2077 |
| Parameters | 1,000,618 |

Command (seed 42, defaults otherwise):

```
python -m scripts.train_densenet --device cuda \
    --data-root <official CIFAR-10 root> \
    --output-dir results/densenet-seed42
```

Checkpoint: `results/densenet-seed42/best.pt`, written by `training/densenet.py` and
loadable with `models.densenet.load_trained_densenet`. The payload records the
architecture dict, the raw-[0,1] 32x32 input contract, the normalization constants, the
full `TrainConfig`, the dataset `provenance.json`, and the torch version.

Notes on the numbers, stated plainly rather than interpreted favourably:

- Training accuracy 0.9991 against validation 0.9492 is a ~5 point generalization gap.
  That is ordinary for a 1M-parameter DenseNet-BC on CIFAR-10 with only crop+flip
  augmentation, but it does mean the final epochs were fitting the training split, not
  improving the model.
- Validation accuracy is now a genuinely held-out number: these 5,000 images were never
  in the training loop. It is therefore **not** comparable to the 0.9990 in section 4,
  which was measured on images the third-party checkpoint had already fit.
- Best (0.9492) and final (0.9488) differ by 4 images out of 5,000. The best-epoch
  selection is within noise of simply taking the last epoch; do not report 0.9492 as
  evidence that early stopping helped.
- Test-split accuracy has **not** been measured for this model. Section 6's usage log
  still applies: the test split stays unused until the final reported numbers.

### Load-path verification — PASS (2026-11-06)

`scripts/verify_trained_densenet.py` loaded `best.pt` through
`models.densenet.load_trained_densenet` (the path the patch attacks will use), asserted
eval mode and frozen parameters, and re-measured the official validation split. Reported
PASS, i.e. the re-measured accuracy matched the value stored at training time to within
1e-6. The checkpoint round-trips exactly and is cleared for attack experiments.

Artifacts on Drive at `ECE661/results/densenet-seed42/`: `best.pt` (4.2 MB, weights
only), `last.pt` (8.1 MB, weights plus SGD momentum buffers and scheduler state),
`history.json` (23 KB, all 100 epochs). The best checkpoint predates the final epoch by
roughly one epoch, consistent with 0.9492 at epoch ~98 and 0.9488 at epoch 99.

These stay out of the repository per AGENTS.md (no large checkpoints committed).

### Split identity confirmed across all three members (2026-11-09)

The team's three baselines provably train and validate on the same images.

`split_seed42.npz` byte hashes do NOT agree across machines, and that is
expected rather than a problem. `np.savez` writes a zip, and Python's
`zipfile` stamps each member with a "create system" field of 0 on Windows and
3 elsewhere. Felix Xu's run was on Windows (`D:\ECE661\...`); ours is on
Linux (Colab). Identical indices, different bytes. Verified directly: writing
the same arrays with `create_system` forced to 0 and to 3 yields different
SHA-256 values. NumPy is not involved -- it pins member timestamps to
1980-01-01, so repeated writes on one platform are byte-identical.

So `provenance.json`'s `split_file_sha256`, and the `split_file_sha256` in
Yirong Xu's patch manifest, are single-machine tamper checks, not portable
fingerprints. `datasets/official_cifar10.py` uses it correctly (comparing
against the same machine's provenance); cross-machine comparisons must not.

Two portable checks replace it, both in `scripts/diagnose_split.py`:

  - A content hash over the indices in a fixed canonical encoding (sorted,
    int64, little-endian), which ignores storage encoding entirely. Ours:
    `ed373bbd8013965adb0d151f812194b25e5e2fbc6a38e29d128f995984b2fc14`.
  - The decisive empirical test: evaluate a teammate's checkpoint on our
    validation split and compare against the accuracy they recorded on
    theirs. Felix's VGG16-BN reproduced his recorded 0.9398 exactly
    (4699/5000) on our split, so the two validation sets hold the same 5,000
    images. `scripts/transfer_eval.py` now treats this, not the file hash, as
    the hard gate before reporting any ASR.

Baseline accuracies on this shared split, all trained from scratch with the
same recipe (SGD lr 0.1 / momentum 0.9 / weight decay 5e-4, cosine annealing,
batch 128, 100 epochs, seed 42, crop+flip augmentation):

| Model | Validation accuracy | Parameters |
| --- | --- | --- |
| VGG16-BN (Felix Xu) | 0.9398 | 15,253,578 |
| DenseNet-BC (ours) | 0.9492 | 1,000,618 |
| ResNet-18 (Yirong Xu) | 0.9536 | 11,173,962 |

### Comparison to teammates — done (2026-11-09)

All three numbers now come from this same split, so the table above is the one the
report should use. Yirong's ResNet-18 checkpoint was obtained and verified by SHA-256
against `victim/best_checkpoint_sha256` in `artifacts/resnet-untargeted/manifest.json`
(`c5eca7fc...`), which matters because it is the model every transferred patch was
optimized against: the white-box reference row is measured on those exact weights
rather than on a later retraining.

Each model reproduced its owner's recorded accuracy to the digit when evaluated here
(ResNet 0.9536 = 4,768/5,000, DenseNet 0.9492 = 4,746/5,000, VGG 0.9398 =
4,699/5,000), which is the gate each evaluation script applies before reporting any
ASR. Note that DenseNet-BC reaches higher accuracy than VGG16-BN with 1/15th the
parameters; `docs/transfer-results.md` discusses this as one candidate explanation for
DenseNet being the harder receiver, without establishing it.

Results built on this baseline: `docs/transfer-results.md` (untargeted transfer),
`docs/targeted-transfer-results.md` (targeted transfer),
`docs/placement-results.md` (the placement extension), and
`docs/results-summary.md` (all four consolidated for the report).
