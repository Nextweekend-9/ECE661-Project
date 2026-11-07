# CIFAR-10 VGG baseline

> **Historical experimental notes.** This document is not the reproduction guide
> for the official CIFAR-10 experiment. Follow the
> [official CIFAR-10 experiment guide](official-cifar10-experiments.md) instead.

`datasets.CourseCIFAR10(root, split="train" | "val")` reads existing local
`{split}-images-batch.npy` / `{split}-labels-batch.npy` files using read-only
memory maps. The course data has 45,000 training and 5,000 validation samples.
It retains file order and split membership; it never downloads or re-splits.
The unlabeled test split is deliberately unsupported.

Images on disk are uint8 `[N,32,32,3]`; labels are integers `[N]` in 0–9.
Samples are contiguous float32 `[3,32,32]` pixels in `[0,1]` and int64 labels.
Supply the data directory at runtime; shared modules have no machine-specific
default path. Tiny arrays in the same format are accepted for unit tests.

`models.VGG16BN()` has 13 Conv-BN-ReLU layers in blocks of 2/2/3/3/3,
with channels 64/128/256/512/512, 3x3 convolutions (padding 1), and five 2x2
max pools. The final feature map is 512x1x1. The classifier is
512 -> 512 -> 512 -> 10, with ReLU and dropout 0.5 after the first two linear
layers. These 13 convolution + 3 linear layers form the CIFAR-adapted VGG16.
All weights are randomly initialized; no pretrained weights are accessed.

The public model accepts raw `[0,1]` `[B,3,32,32]` pixels and returns logits
`[B,10]`. It internally applies mean `(0.4914,0.4822,0.4465)` and standard
deviation `(0.2023,0.1994,0.2010)`, matching the local course ResNet notebook.
These are fixed reference constants, not statistics computed from validation
or test data. Do not normalize in the dataset or normalize twice.

For future attacks, the order is `apply_patch -> model` (normalization is inside
the model). Use `model.eval().requires_grad_(False)` to freeze classifier
weights and BatchNorm/dropout behavior, while keeping autograd enabled so
loss gradients reach the patch. Normalization uses differentiable tensor
operations and registered buffers. The caller is responsible for pixel bounds;
the model does not clip inputs.

Run from the repository root in `ece661-project`:

```powershell
python -B -m pytest -p no:cacheprovider tests -q
python -B -m scripts.smoke_vgg --data-root "D:\ECE661\hw2\data" --device cuda --batch-size 2
```

The second command loads one training batch and checks forward, cross-entropy,
and backward gradients. It verifies split sizes but does not evaluate validation
accuracy, read test arrays, update weights, or save checkpoints. Use `--device
cpu` on machines without CUDA. The batch size is limited to 1–8.

## Reproducible training

The entry point is `python -m scripts.train_vgg`. The existing model and dataset
adapter are reused without changing their contracts. `datasets.augmentation`
wraps only the training dataset with tensor-based `RandomCrop(32, padding=4)`
(constant zero padding) and `RandomHorizontalFlip(p=0.5)`. Both operate on CHW
float pixels in `[0,1]`; validation reads the original dataset unchanged.

Defaults match the initial training recipe:

| Setting | Value |
|---|---|
| Optimizer | SGD, momentum 0.9, weight decay 0.0005 |
| Initial learning rate | 0.1 |
| Scheduler | CosineAnnealingLR, T_max=100, eta_min=0 |
| Maximum epochs | 100 |
| Batch size | 128, no dropped samples |
| Seed | 42 |
| Precision | float32, no AMP |
| Workers / CPU threads | 0 / 4 |
| Deterministic algorithms | enabled |

Arguments configure data/output paths, device, learning rate, momentum, weight
decay, batch size, maximum epochs, seed, workers, CPU threads, determinism, and
progress frequency. Workers default to zero to avoid Windows spawn/mmap overhead.
The script rejects any batch size leaving a final training batch of one because
VGG's last BatchNorm operates on 1x1 spatial features. It does not silently drop
that sample. The supplied batch size 128 gives 351 full batches and one batch
of 72 samples.

A one-epoch pilot (from the project environment, repository root):

```powershell
python -B -m scripts.train_vgg --data-root "D:\ECE661\hw2\data" --output-dir results/vgg-pilot-seed42-20261104 --device cuda --run-epochs 1
```

`--run-epochs 1` limits this invocation to one additional epoch and keeps the
100-epoch cosine schedule. This is different from `--max-epochs 1`, which would
change the schedule. The scheduler steps once AFTER each epoch's training and
validation. Epoch 1 uses LR 0.1 throughout; its next LR is approximately
0.099975328. No second epoch runs in this pilot. Omit `--run-epochs` only when a
full training run is intended and authorized.

`evaluation.clean.evaluate_clean(model, loader, device)` is the independent
clean evaluation function. It runs under `no_grad`, disables training behavior,
and restores the previous model mode. Pass a labeled, non-augmented loader.
Both training and validation metrics use sample-weighted cross-entropy and
accuracy; CSV accuracies are fractions, not percentages. Training accuracy is
measured online with augmentation, dropout and changing weights, so it is not
the clean accuracy of the final model on the training split.

Each output directory contains:

- `config.json`: full runtime training configuration.
- `metrics.csv`: per-epoch train/validation loss, accuracy and sample counts,
  current and next learning rate, synchronized elapsed seconds, and CUDA peak
  allocated/reserved memory in MiB when available.
- `last.pt`: the most recent completed epoch, for resume.
- `best.pt`: updated only on a strict improvement in validation accuracy;
  ties retain the earlier checkpoint. Validation loss is not the selection rule.

Epoch timing includes training and validation (and their loaders), excluding
model initialization and checkpoint/log I/O. CUDA memory is PyTorch allocator
peak usage, not total system-wide GPU memory reported by nvidia-smi.

Checkpoints contain architecture, epoch (1-based completed count), model,
optimizer and scheduler state, normalization/augmentation metadata, configuration,
metric history, software versions and Python/NumPy/CPU/CUDA RNG states. They are
loaded with `torch.load(..., weights_only=True)`; entire model objects are not
pickled. Files use temporary-write/replace to reduce partial-file risk.

Resume from an epoch boundary in the SAME output directory, for example:

```powershell
python -B -m scripts.train_vgg --data-root "D:\ECE661\hw2\data" --output-dir results/vgg-pilot-seed42-20261104 --device cuda --resume results/vgg-pilot-seed42-20261104/last.pt --run-epochs 1
```

This example would perform the NEXT epoch; it is not an evaluation-only command.
It has not been run as part of the one-epoch pilot. New runs refuse to overwrite
nonempty output directories. Resume restores optimizer momentum, the next LR,
schedule position, RNG state, best accuracy and CSV history; it verifies training
hyperparameters and normalization compatibility. Use the checkpoint directory
so an earlier `best.pt` is preserved. Restore the same nondefault hyperparameters
on the command line when resuming.

Shuffle/worker generators are derived from seed and epoch, and all sample-level
augmentation uses seeded torch RNG. Deterministic algorithms, disabled cuDNN
benchmarking, and a cuBLAS workspace configuration are the defaults. Exact
reproduction requires the same data files, software/hardware, worker/thread
counts and settings; cross-device/version bitwise identity is not promised.
Resume is supported only at completed epoch boundaries, not mid-batch.

Non-finite losses or gradient norms stop training with an explicit error. No
mixed precision, gradient clipping, test-set evaluation, or automatic downloads
are used. The infinite gradient-norm limit is only a finite-value guard.

Before full training, review pilot behavior, agree on this recipe and
preprocessing across model owners, and select any additional seeds. Final
accuracy/ASR requires a separate labeled evaluation set; the course test arrays
alone cannot provide those metrics.

## Measured one-epoch pilot (2026-11-04)

The command above was executed in `ece661-project` on NVIDIA RTX 5080 with
Python 3.11.16, PyTorch 2.14.0+cu130, Torchvision 0.29.0+cu130, CUDA runtime
13.0 and driver 610.88. It used the default configuration, seed 42, float32
and deterministic execution. Exactly one real-data epoch was trained.

| Measurement | Observed value |
|---|---|
| Training samples / batches | 45,000 / 352 |
| Training loss / online accuracy | 1.9143032515 / 24.8733% |
| Validation samples | 5,000 |
| Validation loss / clean accuracy | 1.6863393618 / 32.54% |
| Epoch 1 LR / next LR | 0.1 / 0.09997532801828658 |
| Training / validation seconds | 8.53794 / 0.24063 |
| Synchronized train + validation seconds | 8.77857 |
| CUDA peak allocated / reserved MiB | 572.4883 / 692.0 |

Artifacts are local and Git-ignored under
`results/vgg-pilot-seed42-20261104/`. Both `best.pt` and `last.pt` describe
completed epoch 1 and are 122,127,745 bytes each. After the run, a separate
reload-only check restored all 58 optimizer parameter states, scheduler
`last_epoch=1`, `T_max=100` and the next learning rate. Re-evaluating the full
validation split reproduced the recorded loss and accuracy exactly. Best/last
checkpoints produced identical logits on a fixed validation batch (maximum
absolute difference 0). All saved model tensors were finite; no numerical or
runtime warnings were emitted by the pilot or reload check.

The full CPU suite executed successfully: 70 tests, including the original 55
and 15 focused training/evaluation/resume tests. Epoch-boundary equivalence is
tested with a tiny synthetic classifier and stochastic augmentation; no second
real-data VGG epoch was run. This pilot establishes pipeline operation, not
convergence or an adequate final attack baseline.
