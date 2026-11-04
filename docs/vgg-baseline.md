# CIFAR-10 VGG baseline, stage 1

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
or test data. Do not normalize in the dataset or normalize twice. Augmentation
is deferred until the training recipe is agreed on.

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

Before full training, agree on optimizer/schedule, epochs, augmentation,
batch size, seeds, validation/checkpoint selection, and preprocessing conventions
across models. Final accuracy/ASR requires a separate labeled evaluation set;
the course test arrays alone cannot provide those metrics.
