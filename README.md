
# ECE661 Adversarial Patch Attack

Duke University — Fall 2026

**Group 9**

## Project Overview

Implementation and evaluation of universal adversarial patch attacks on CIFAR-10 classifiers.

## Main Experiments

1. Untargeted patch attacks
2. Targeted patch attacks across 10 classes
3. Patch sizes: 3x3, 5x5, 7x7, 16x16
4. Transferability across ResNet, VGG, DenseNet
5. Fixed vs. randomized patch placement

## Team

- Felix Xu: Targeted attacks, VGG
- Yirong Xu: Untargeted attacks, ResNet
- Han Tang: Transferability, DenseNet, placement experiments

## Status

The official CIFAR-10 VGG16-BN baseline and targeted patch experiments are
complete and tested.

## VGG Targeted Attack — Official CIFAR-10

The official entry point is `scripts/official_cifar10_experiment.py`. Its four
phases download official CIFAR-10 and prepare the deterministic train/validation
split, train VGG16-BN from scratch, run 40 targeted configurations plus 4 seed
repetitions, and generate ASR evaluation results, tables, and figures.

See the [official CIFAR-10 experiment guide](docs/official-cifar10-experiments.md)
for environment setup and reproduction commands. No HW2 data, historical
checkpoints, or historical experiment outputs are required.

## Part A: ResNet Untargeted Adversarial Patch

Part A implements a CIFAR-adapted ResNet-18 victim classifier and universal untargeted adversarial patch attacks on CIFAR-10.

The implementation includes 3x3, 5x5, 7x7, and 16x16 patches, matched random-patch baselines, and attack success rate (ASR) evaluation restricted to clean-correct samples.

The trained patches and their random controls are available in [`artifacts/resnet-untargeted/`](artifacts/resnet-untargeted/).

See [`docs/resnet-untargeted.md`](docs/resnet-untargeted.md) for setup, training and attack commands, patch loading, transferability interfaces, and checkpoint availability.

## References and Project Documents

- [Official project topics](docs/project-topics-2026.pdf): Topic 5, page 6, defines the technical requirements.
- [Official project guidelines](docs/project-guidelines-2026.pdf): deliverables, presentation expectations, and grading.
- [Official course project overview](docs/course-project-overview-2026.pdf): schedule, extension expectations, and AI-use disclosure policy.
- [Group 9 submitted proposal](docs/group9-submitted-proposal.pdf): planned implementation, evaluation protocol, and team responsibilities.
- Brown et al., *Adversarial Patch* (2017), arXiv:1712.09665: [paper page](https://arxiv.org/abs/1712.09665), [online PDF](https://arxiv.org/pdf/1712.09665), [local PDF](docs/references/brown-adversarial-patch-2017.pdf). The downloaded unversioned URL currently serves v2, revised May 17, 2018.

Official course requirements are authoritative; the submitted proposal describes our planned implementation. Original course and proposal PDF contents are preserved.

Reference correction: Topic 5 labels its reference as Brown et al., *Adversarial Patch*, but links to arXiv:2002.05709, which is *A Simple Framework for Contrastive Learning of Visual Representations* (SimCLR). Use the verified arXiv:1712.09665 reference above; the original course PDF has not been altered. References for other project topics do not expand this project's scope.
