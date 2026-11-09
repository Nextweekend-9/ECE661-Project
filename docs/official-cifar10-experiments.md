# Official CIFAR-10 VGG and targeted patch experiments

Use the existing `ece661-project` Conda environment. Import `OfficialCIFAR10`
explicitly from `datasets.official_cifar10`. The four official experiment files
are self-contained relative to the already tracked repository code and reuse
the shared VGG, preprocessing, training, attack, and evaluation implementations.

The completed run used Python 3.11.16, PyTorch 2.14.0+cu130, Torchvision
0.29.0+cu130, NumPy 2.4.6, pandas 3.1.0, matplotlib 3.11.2, pytest 9.2.0,
CUDA 13.0, and an NVIDIA RTX 5080. See `environments/README.md` for the
platform-specific PyTorch setup and `requirements.txt` for shared dependencies.
Use the same software/hardware for numerical reproduction; deterministic seeds
alone do not guarantee identical results across versions or compute backends.

## Which Files Should I Use?

Run **only `scripts/official_cifar10_experiment.py`** as the experiment entry
point, using the four commands below in order: `prepare` (official download and
split), `train` (fresh VGG), `attack` (44 patch runs and ASR evaluation), and
`report` (checkpoint reload checks, tables, and figures).

| Role | Files | What teammates need to do |
|---|---|---|
| Official entry point and supporting files | `scripts/official_cifar10_experiment.py`, `datasets/official_cifar10.py`, `tests/test_official_cifar10.py`, this document | Use the entry point; keep these four files alongside the tracked repository. |
| Core shared modules | `models/vgg.py`, `datasets/augmentation.py`, `training/vgg.py`, `attacks/patch.py`, `attacks/targeted.py`, `evaluation/clean.py`, `evaluation/targeted.py`, and their package initializers | Keep these sources; the entry point calls them automatically. |
| Imported helper providers | `scripts/pilot_targeted_patch.py`, `scripts/targeted_step_study.py` | Keep these tracked files, but do not run their CLIs. The official entry point imports state snapshots/fingerprints, CSV writing, sample-sequence recording, and frozen-model checks from them. |
| Current import compatibility dependency | `datasets/course_cifar10.py` | Keep this tracked source file: `datasets/__init__.py`, shared training, and the helper providers import its class. The official workflow never constructs that class or loads its data. |
| Not required by the official workflow | `scripts/train_vgg.py`, `scripts/smoke_vgg.py`, `scripts/targeted_size_study.py`, `scripts/targeted_matrix.py`, `scripts/report_targeted_matrix.py`, `scripts/analyze_targeted_results.py` | Do not run these scripts for official reproduction. `scripts/check_env.py` is an optional environment diagnostic. |

The course adapter is therefore still an **import-time source dependency**;
this is distinct from a dataset dependency. No HW2 arrays, prior checkpoint,
historical result directory, or untracked script is required. Training and
validation use only `OfficialCIFAR10`. Attack and report phases load
`<output-dir>/training/best.pt` produced by the official `train` phase, with
official source, split, and class metadata checked before use.

For setup, use `environments/README.md` and `requirements.txt`. The remaining
tracked tests validate shared components; they are not additional experiment
steps. The four official files reuse tracked helper sources, so retain the
tracked repository rather than copying only the entry-point script.

## Dataset and labels

`prepare` downloads a fresh Toronto archive through torchvision's download
utility into a new directory and verifies its published MD5. It refuses nonempty
dataset directories and extracts only the five training batches and metadata.
`batches.meta` must declare
the exact official order: airplane, automobile, bird, cat, deer, dog, frog,
horse, ship, truck (IDs 0 through 9).

The project loader independently verifies the published MD5 of `data_batch_1`
through `data_batch_5` and `batches.meta` before unpickling any of them. It never
constructs torchvision's `CIFAR10`, whose integrity check also reads `test_batch`
even with `train=True`. Training, validation, attack, model selection, and
provenance recording never open or hash `test_batch`; an existing test file is
left untouched, and its absence does not prevent loading.

Downloading and verifying the complete official archive is a transport operation:
the archive contains both partitions, but preparation/recovery extract only the
six required training inputs. No standalone test file is extracted, opened, or
deserialized. HW2/HW4 data are not used. Existing split/provenance files remain
compatible and are never rewritten by the adapter.

For the official 50,000 training images, a local NumPy PCG64 generator seeded
42 permutes each class's original row indices. The first 500/class form
validation, and the remaining 4,500/class form training. Both index arrays are
sorted into original source order, then saved in `split_seed42.npz`. Training
loaders shuffle separately. The adapter recomputes and verifies this split.
`provenance.json` records class mapping, source-file fingerprints, archive
fingerprint, algorithm, NumPy version, sizes, and per-class counts. Keep these
files with any dataset copy shared between teammates.

Images remain CHW float32 pixels in [0,1] until the unchanged VGG preprocessing.
The adapter provides numeric labels and saved official row indices. The
model normalizes internally after patch insertion.

## Sequential reproduction

Run from the repository root after activating the configured environment. This
reproduction path works in a clean checkout and requires no existing dataset,
checkpoint, or result. The commands below download and run the complete
experiment; do not execute them
for an import-only check.

Choose a **fresh dataset directory** for a new download and a **fresh output
directory** for a new experiment. Use the same paths in every phase:

```powershell
conda activate ece661-project
python -B -m scripts.official_cifar10_experiment prepare --data-root data/cifar10-official-reproduction --output-dir results/official-cifar10-seed42-reproduction
python -B -m scripts.official_cifar10_experiment train --data-root data/cifar10-official-reproduction --output-dir results/official-cifar10-seed42-reproduction
python -B -m scripts.official_cifar10_experiment attack --data-root data/cifar10-official-reproduction --output-dir results/official-cifar10-seed42-reproduction
python -B -m scripts.official_cifar10_experiment report --data-root data/cifar10-official-reproduction --output-dir results/official-cifar10-seed42-reproduction
```

Each phase refuses a nonempty destination subdirectory; historical files are
never overwritten. The new run updates its own best/last checkpoints and logs
as epochs finish. No automatic resume, historical checkpoint/patch reuse, or
dataset fallback is implemented. A partial run is preserved for inspection.
The saved dataset may be reused for another fresh training run by skipping
`prepare`; the adapter verifies its existing split and class metadata.

## Training and targeted ASR

Training reuses the existing architecture, augmentation, epoch, optimizer,
scheduler, evaluation, and checkpoint functions. The small explicit orchestration
loop selects the new adapter without monkeypatching shared globals. Configuration
metadata extends `TrainConfig` with the official source, class names, and split
fingerprint. All original defaults are retained: random initialization, 100
epochs, SGD LR 0.1/momentum 0.9/weight decay 0.0005, cosine annealing, batch 128,
seed 42, deterministic algorithms, crop/padding 4, and horizontal flip.

The attack phase verifies checkpoint source/split/class metadata before running
40 fresh target/size configurations and four prespecified official-airplane
repeats (7x7/16x16, seeds 43/44). Each uses 500 Adam steps, LR 0.05, batch 128,
bottom-right placement, non-target training samples only, and no augmentation.
The control is the unchanged initialization for that size/seed/location.
For each target/seed, all sizes use the same actual training-row sequence.
ASR includes only clean-correct, non-target validation images.
Its numerator counts eligible images predicted as the intended target after
patch insertion; its denominator counts all eligible images. The random control
uses the same denominator. Exact counts and per-image predictions are saved.

## Outputs and checks

- `training/`: best.pt, last.pt, per-epoch metrics, configuration, provenance,
  training curves, runtime, and exact best-checkpoint metric reproduction.
- `targeted/`: 44 fresh patches with optimizer states, configuration, pixel and
  gradient diagnostics, actual sample sequences, training probes, exact ASR
  counts, per-image validation predictions/probabilities, and integrity checks.
- `report/`: independent 44-patch reload audit, exact results, optimized/random
  heatmaps, per-class comparisons, patch gallery, seed plots, and English summary;
  vector PDFs and 300-dpi PNGs are provided.

Run `python -B -m pytest tests -q -p no:cacheprovider` for existing and focused
offline tests. These do not download data. Real-data checks and checkpoint
reproduction also run during the experiment; report only actually executed
checks. New sources/docs are visible to Git; data/results are already ignored.

`tests/test_official_cifar10_isolation.py` uses actual file-access audit hooks to
guard test-file access, verify all six input checksums, and exercise preparation
and the ResNet/VGG official dataset-loading entry points with offline fixtures.

Official source: https://www.cs.toronto.edu/~kriz/cifar.html
Torchvision API: https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.CIFAR10.html

