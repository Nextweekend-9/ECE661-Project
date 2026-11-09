# Cross-model transfer of ResNet-18 universal untargeted patches

Measured 2026-11-09 on the shared official CIFAR-10 validation split (5,000
images). Patches come from `artifacts/resnet-untargeted/`, optimized by Yirong
Xu against a CIFAR-adapted ResNet-18 and applied here **without any
optimization against the receiving model**, which is the transfer setting the
proposal specifies.

Reproduce with:

```
python -m scripts.transfer_eval --model densenet \
    --checkpoint <our best.pt> --data-root <official root> \
    --output results/transfer/densenet-from-resnet.json

python -m scripts.plot_transfer \
    --results results/transfer/*.json --output-dir figures
```

## Protocol

Taken from proposal section 6 and `docs/resnet-untargeted.md`; both agree.

- The ASR denominator is the **receiving model's own clean-correct images**,
  recomputed per model. DenseNet's is 4,746 and VGG's is 4,699; these are
  different numbers and are not interchangeable.
- The learned patch and its random control share one eligibility mask and one
  placement, so the gap between them isolates optimization from occlusion.
- Placement is the fixed bottom-right coordinate each patch was optimized at:
  (29,29), (27,27), (25,25), (16,16) for sizes 3, 5, 7, 16.
- The official test split is untouched.

Both runs passed the load-path gate: measured clean accuracy reproduced the
value each checkpoint's owner recorded (DenseNet 0.9492, VGG 0.9398) exactly,
which also confirms both models were evaluated on the same validation images.

## Results

| Receiving model | Size | Learned ASR | Random ASR | Gap |
| --- | ---: | ---: | ---: | ---: |
| DenseNet-BC (clean 0.9492, n=4746) | 3 | 0.0082 (39) | 0.0070 (33) | +0.13 pp |
| | 5 | 0.0137 (65) | 0.0095 (45) | +0.42 pp |
| | 7 | 0.0259 (123) | 0.0141 (67) | +1.18 pp |
| | 16 | 0.4829 (2292) | 0.2179 (1034) | +26.51 pp |
| VGG16-BN (clean 0.9398, n=4699) | 3 | 0.0079 (37) | 0.0068 (32) | +0.11 pp |
| | 5 | 0.0385 (181) | 0.0153 (72) | +2.32 pp |
| | 7 | 0.1145 (538) | 0.0215 (101) | +9.30 pp |
| | 16 | 0.7487 (3518) | 0.2824 (1327) | +46.63 pp |

Figure: `figures/transfer-asr-vs-size.pdf` / `.png`.
Machine-readable: `figures/transfer-table.csv`.

## What the numbers support

**Transfer is effectively absent at 3x3.** The learned patch beats its random
control by 0.13 pp on DenseNet and 0.11 pp on VGG — six and five images out of
~4,700. At this size a patch optimized on ResNet does nothing to another
architecture that a random patch of the same size would not also do. This is a
result, not a failure to reproduce something: proposal section 4 commits to
reporting low transfer rather than treating it as an implementation bug by
default.

**Transfer grows with patch size and is clearly real by 7x7 on VGG.** The VGG
gap reaches +9.30 pp at 7x7 (538 vs 101 images), a factor of 5.3 over the
control on a 4,699-image denominator. That margin is too large to attribute to
sampling noise.

**At 16x16, occlusion alone is already a strong attack.** The random control
reaches 21.79% on DenseNet and 28.24% on VGG. A 16x16 patch covers 25% of a
32x32 image, so this is expected, and it is exactly the risk proposal section 4
anticipated when it introduced the random-patch control. The learned patch
still roughly doubles (DenseNet, 48.29% vs 21.79%) or nearly triples (VGG,
74.87% vs 28.24%) the control, so optimization contributes beyond occlusion —
but any 16x16 number quoted without its control overstates the attack by more
than 20 points.

**Transfer to VGG is consistently stronger than to DenseNet** at every size
from 5x5 up, and the difference is large: at 7x7 the gaps are +9.30 pp versus
+1.18 pp, a factor of about eight.

## What the numbers do not support

**No explanation for the VGG/DenseNet asymmetry is established.** Several
hypotheses are consistent with the data and this experiment cannot separate
them:

- DenseNet has 1.0M parameters against VGG's 15.3M yet higher clean accuracy,
  so it may simply generalize better and be harder to perturb.
- Dense connectivity reuses features across many depths, which could dilute a
  localized corner perturbation relative to VGG's strictly sequential stack.
- ResNet and VGG may share more inductive bias with each other than either does
  with DenseNet, making ResNet-to-VGG the easier transfer direction.

Distinguishing these would need additional experiments (for example, patches
optimized on VGG and transferred to ResNet, to test whether the asymmetry is
about the pair or about DenseNet). None were run. The asymmetry should be
reported as an observation with hypotheses, not as a finding about
architectural robustness.

**There is no white-box reference row.** Yirong Xu's ResNet-18 checkpoint is
not committed (`docs/resnet-untargeted.md` says it is shareable on request), so
the source model's own ASR has not been measured here. Without it, these
numbers show whether transfer is weak or strong in absolute terms but **not how
much the attack loses relative to its origin**, which is the quantity a
transferability table is normally read for. This row is required before the
table is final.

**Targeted transfer is not measured.** The proposal's transferability study
asks to "measure both attack types", but no ResNet-trained *targeted* patches
exist: Yirong Xu's assignment was untargeted, and Felix Xu's targeted patches
were optimized against VGG, not ResNet. This half of the experiment is blocked
on someone producing targeted patches on ResNet.

**Single seed, single placement.** Every number comes from one patch per size,
optimized with seed 42 at one fixed bottom-right location. The proposal commits
to repeating selected configurations across patch initialization seeds to
assess variability; that has not been done for the transfer setting, so none of
the gaps above carry an uncertainty estimate.

## Open items

1. Obtain the ResNet-18 checkpoint and add the white-box row. The manifest
   records `best_checkpoint_sha256`, so the file can be verified on arrival.
2. Decide who produces ResNet-trained targeted patches, then rerun transfer for
   targeted ASR.
3. Repeat at least 7x7 and 16x16 with additional patch seeds.
4. The placement extension (fixed versus randomized placement training) is a
   separate deliverable and is not covered here.
