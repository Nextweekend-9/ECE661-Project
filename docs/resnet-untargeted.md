# Part A: ResNet Untargeted Adversarial Patch

Part A trains a CIFAR-adapted ResNet-18 victim and optimizes one universal untargeted patch at each of 3x3, 5x5, 7x7, and 16x16 pixels. Each learned patch has an unchanged, same-size random initialization as its matched control. The main modules are [`models/resnet.py`](../models/resnet.py), [`attacks/patch.py`](../attacks/patch.py), [`attacks/train_untargeted.py`](../attacks/train_untargeted.py), and [`evaluation/untargeted.py`](../evaluation/untargeted.py). The entry points are [`scripts/train_resnet.py`](../scripts/train_resnet.py) and [`scripts/run_untargeted_patch.py`](../scripts/run_untargeted_patch.py).

## Dataset and victim model

Run commands from the repository root in a Python 3.11 environment with PyTorch, Torchvision, NumPy, and the dependencies in [`requirements.txt`](../requirements.txt). The following dataset command explicitly downloads the official CIFAR-10 archive into a **new, empty** root and records `provenance.json` and `split_seed42.npz`:

```sh
python -B -c "from datasets.official_cifar10 import prepare_dataset; prepare_dataset('data/cifar10-official')"
```

[`OfficialCIFAR10`](../datasets/official_cifar10.py) uses the official 50,000-image training partition and a deterministic, class-stratified seed-42 split: 45,000 training images and 5,000 disjoint validation images. Training alone uses random crop with four-pixel padding and random horizontal flip. The official test partition is reserved for final evaluation.

`CIFARResNet18` starts from random weights (`torchvision.models.resnet18(weights=None)`). It replaces the stem with a 3x3, stride-1 convolution, removes initial max-pooling, and uses a 10-class classifier. Inputs are float32 RGB images of shape `[B,3,32,32]` in `[0,1]`. The model normalizes internally, exactly once, with mean `(0.4914, 0.4822, 0.4465)` and standard deviation `(0.2023, 0.1994, 0.2010)`, then returns raw logits.

## Training and patch experiments

The verified full baseline recipe is 100 epochs, batch size 64, SGD with learning rate 0.05, momentum 0.9 and weight decay 0.0005, `CosineAnnealingLR` stepped once per completed epoch, seed 42, and CUDA with zero data-loader workers. Use a fresh output directory; the training entry point refuses to overwrite an existing run:

```sh
python -B -m scripts.train_resnet --mode full --device cuda --data-root data/cifar10-official --output-dir results/resnet/my-full-run --epochs 100 --batch-size 64 --learning-rate 0.05 --momentum 0.9 --weight-decay 0.0005 --seed 42 --num-workers 0 --log-every 50
```

The best-validation checkpoint is then `results/resnet/my-full-run/full/best.pt`. It is **not committed to Git** and can be shared separately upon request. Verify its SHA-256 against the [artifact manifest](../artifacts/resnet-untargeted/manifest.json) when using the completed Part A patches.

Run one patch size per invocation, using a fresh output directory for each. Replace `3` in the example with `5`, `7`, or `16` and choose a corresponding new output directory. Full mode optimizes on training images only, then evaluates all 5,000 validation images:

```sh
python -B -m scripts.run_untargeted_patch --mode full --device cuda --data-root data/cifar10-official --checkpoint results/resnet/my-full-run/full/best.pt --output-dir results/resnet/my-patch-size-3 --patch-size 3 --steps 500 --batch-size 128 --learning-rate 0.05 --seed 42 --log-every 25
```

The patch optimizer is Adam. Placement is fixed at the bottom right, using zero-based `(top, left)` coordinates: `(29,29)`, `(27,27)`, `(25,25)`, and `(16,16)` for sizes 3, 5, 7, and 16. Each full run saves `patch.pt`, `optimization.csv`, `evaluation.json`, and `config.json` under `<output-dir>/full/size-<size>/`.

## Patch handoff and transfer

The four committed patch files and their SHA-256 hashes are listed in the [manifest](../artifacts/resnet-untargeted/manifest.json). Load only trusted artifacts with `weights_only=True`. Each file contains `learned_patch`, `random_patch`, `location`, `patch_size`, and `checkpoint_sha256`:

```python
import torch
from attacks.patch import apply_patch

artifact = torch.load(
    "artifacts/resnet-untargeted/size-3.pt",
    map_location="cpu",
    weights_only=True,
)
learned_patch = artifact["learned_patch"]
random_patch = artifact["random_patch"]
location = artifact["location"]  # (top, left)

# images: unnormalized float RGB [B,3,32,32] in [0,1]
locations = torch.tensor(location, dtype=torch.long).view(1, 2).expand(len(images), 2)
patched_images = apply_patch(
    images, learned_patch.to(device=images.device, dtype=images.dtype), locations=locations
)
```

Apply either patch in pixel space **before** the receiving model's normalization. `apply_patch(images, patch, *, locations)` performs insertion only; it does not normalize, sample positions, or calculate loss. For cross-model transfer, evaluate the receiving model's clean predictions first. Untargeted ASR is the number of patched-incorrect predictions among its clean-correct images divided by that model's own clean-correct count. Use the same eligibility mask and fixed placement for the learned and random patches. Recalculate this denominator for every receiving model.

Existing ASR artifacts are **validation-only** results from the 5,000-image held-out training split. They are not official CIFAR-10 test results; the official test split remains untouched by this workflow.
