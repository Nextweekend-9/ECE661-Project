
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
