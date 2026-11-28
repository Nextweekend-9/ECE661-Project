# ECE661 Adversarial Patch Attack

Duke University, Fall 2026, Group 9

This project evaluates digital universal adversarial patches on CIFAR-10
classifiers. Experiments cover untargeted and targeted white-box attacks,
ResNet-to-VGG and ResNet-to-DenseNet transfer, and a DenseNet placement
extension. The results do not establish physical-world robustness.

## Team responsibilities

- Felix Xu: VGG targeted attacks, consolidated results, final-results audit,
  and publication figures.
- Yirong Xu: ResNet targeted and untargeted attacks.
- Han Tang: transferability, DenseNet, and placement extension.

## Data and evaluation

The official CIFAR-10 training partition is split deterministically by class
into 45,000 training and 5,000 validation images. Training and patch
optimization use the training split; validation supports model and design
selection. The separate 10,000-image official test split is used for final
evaluation, not tuning. Historical validation results and final-test results
are explicitly distinguished in [the results summary](docs/results-summary.md).

Patches are inserted into RGB pixels in [0, 1] before model normalization.
For white-box and transfer experiments, their fixed evaluation location is
the bottom-right corner. Sizes are 3x3, 5x5, 7x7 and 16x16 pixels. Placement
experiments instead distinguish the training-position corner from held-out
top-left positions, for fixed and randomized training arms.

Clean accuracy uses all evaluated images. Untargeted ASR counts patched
misclassifications among the evaluated model's clean-correct images. Targeted
ASR counts predictions of the designated target among clean-correct images
whose true class is not the target. Transfer uses each receiver's own eligible
subset, which can differ in membership across models. A same-size and
same-position unoptimized random patch is evaluated on the same eligible
images; placement arms share the control for each size, seed, and evaluation
condition. The learned-minus-random gap is reported in percentage points.
Targeted and untargeted ASRs have different success conditions and denominators
and must not be compared directly as relative effectiveness.

ResNet white-box and transfer final tests use patch seeds 42, 43 and 44;
placement uses the same three seeds. VGG targeted has three seeds only for
airplane at 7x7 and 16x16; all other target/size combinations have one seed.
Targeted aggregate results first average available seeds within each class and
then weight the ten classes equally. Class SD, seed SD, and seed range are
different measures; seed SD is undefined for a single seed.

## Results and figures

- [Consolidated final-test results](final_results/consolidated/README.md): 464
  configuration records and 36 size/condition summaries, generated from six
  source CSVs with hashes and count-derived metrics.
- [Publication figures](final_results/publication_figures/README.md): the
  preferred candidates for the final report and poster, with captions,
  provenance, and review records. Figure 9 compares validation with test;
  Figure 10 shows only verified VGG examples.
- [Final-results audit](final_results/audit/final_results_audit.md): evidence,
  outstanding verification limitations, and the original transfer heatmap's
  clipped negative-gap color mapping. Original figures remain available as
  historical artifacts.
- [Results summary](docs/results-summary.md): historical validation and
  separately identified final-test transfer and placement findings.
- [AI disclosure](docs/AI_DISCLOSURE.md): centralized account of assistance
  and the scope of human review.

## Reproduction and local inputs

Use Python 3.11 and install platform-appropriate PyTorch and Torchvision
separately; shared dependencies are listed in `requirements.txt`. The
[environment guide](environments/README.md) describes platform setup. The
requirements file is not a complete pinned environment, so exact reproduction
may depend on the recorded package and hardware versions.

To regenerate the consolidated numerical layer from the six existing final
CSV inputs, without model inference or patch optimization:

```console
python -m scripts.consolidate_final_results --output results/consolidated-reproduction
python -m pytest -p no:cacheprovider tests/test_consolidate_final_results.py -q
```

Reproducing original model evaluations requires the official CIFAR-10
dataset and split/provenance files, trusted original classifier checkpoints,
and the exact stored patch/control artifacts, with their recorded hashes.
Checkpoints and downloaded data are not generally committed. In particular,
the original ResNet classifier checkpoint required to independently verify
the ResNet example predictions was unavailable during the recorded audit.
The VGG final-test evaluation also requires its original local 44 patch
checkpoints and validation summaries; Figure 9's checks require the original
white-box validation sources and manifests. Do not substitute a different
checkpoint or generate replacement patches when reproducing recorded results.
See the [VGG experiment guide](docs/official-cifar10-experiments.md),
[ResNet guide](docs/resnet-untargeted.md), and each final-test manifest for
precise provenance and full experiment commands. Full retraining and
evaluation are separate, potentially expensive operations.

Recorded SHA-256 values identify exact file bytes. Git stores the three
white-box source CSVs with LF line endings, while their historical source
hashes identify CRLF working-tree bytes. The repository's Git attributes
make a Git checkout use the recorded line endings on every platform and also
protect other hash-bound figure inputs. Existing working trees may predate
these attributes; verify them before use. Git archives and source ZIPs do not
necessarily reproduce checkout conversion. The raw and Git-object hashes,
scope and checks are documented in [source integrity](docs/source-integrity.md).

## Repository map

- `models/`, `attacks/`, `training/`, `datasets/`, `evaluation/`: classifier,
  patch, dataset and metric implementations.
- `scripts/`, `tests/`: experiment orchestration, result generation and tests.
- `artifacts/`: tracked patch handoffs and recorded validation artifacts.
- `final_results/`: original final-test outputs, consolidated results, audit
  evidence, and publication figure candidates.
- `docs/`, `environments/`, `configs/`: project documentation, setup and
  configuration. Local data, checkpoints, and transient runs are excluded by
  `.gitignore` where applicable.

## References and project documents

- [Official project topics](docs/project-topics-2026.pdf),
  [guidelines](docs/project-guidelines-2026.pdf), and
  [course overview](docs/course-project-overview-2026.pdf).
- [Group 9 submitted proposal](docs/group9-submitted-proposal.pdf).
- Brown et al., *Adversarial Patch* (2017),
  [arXiv:1712.09665](https://arxiv.org/abs/1712.09665),
  [local PDF](docs/references/brown-adversarial-patch-2017.pdf).

The course documents are authoritative. The Topic 5 reference points to
arXiv:2002.05709 (SimCLR); the adversarial patch paper is arXiv:1712.09665.
