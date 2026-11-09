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

All three runs passed the load-path gate: measured clean accuracy reproduced
the value each checkpoint's owner recorded (ResNet 0.9536, DenseNet 0.9492,
VGG 0.9398) exactly, which also confirms the three models were evaluated on
the same validation images.

The ResNet-18 checkpoint was verified by SHA-256 against
`victim/best_checkpoint_sha256` in the patch manifest, so the white-box row is
measured on the same weights the patches were optimized against, not on a
later retraining.

## Results

| Receiving model | Size | Learned ASR | Random ASR | Gap |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 **source, white-box** (clean 0.9536, n=4768) | 3 | 0.0040 (19) | 0.0031 (15) | +0.08 pp |
| | 5 | 0.0157 (75) | 0.0055 (26) | +1.03 pp |
| | 7 | 0.0470 (224) | 0.0101 (48) | +3.69 pp |
| | 16 | 0.8979 (4281) | 0.2007 (957) | +69.71 pp |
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

**The 3x3 patch is not a transfer failure — it never worked at its origin.**
The white-box row settles this. On ResNet itself the learned 3x3 patch beats
its occlusion control by 0.08 pp (19 vs 15 images out of 4,768), which is
*smaller* than the 0.13 pp and 0.11 pp gaps it produces on DenseNet and VGG.
There is no transfer loss to explain at this size because there was no attack
to lose: a 3x3 patch covers 0.9% of a 32x32 image and the optimization did not
turn that into a usable perturbation even with full white-box access.

This corrects how an earlier version of this document read the 3x3 row. Without
the white-box reference, near-zero gaps on two other architectures look like
weak transfer; with it, they are the expected behaviour of an attack that is
weak everywhere. Any 3x3 number in the report should be described as a failure
of the attack at that size, not as evidence about transferability.

**Transfer grows with patch size and is clearly real by 7x7 on VGG.** The VGG
gap reaches +9.30 pp at 7x7 (538 vs 101 images), a factor of 5.3 over the
control on a 4,699-image denominator. That margin is too large to attribute to
sampling noise.

**At 5x5 and 7x7 the patch is more effective on VGG than on the model it was
trained on.** This is the most surprising number in the table and it is stated
here rather than smoothed over. The white-box gap is +1.03 pp at 5x5 and
+3.69 pp at 7x7; the VGG transfer gaps at the same sizes are +2.32 pp and
+9.30 pp, roughly two and a half times larger. Transfer is normally bounded
above by the white-box case, so this inversion needs an explanation the present
data does not supply. The straightforward reading is that it says more about
VGG than about the patch: VGG has the lowest clean accuracy of the three
(93.98%) and 15.3M parameters, and may simply be the most fragile receiver at
these sizes. That reading is a hypothesis, not a result — see below.

**At 16x16 the expected ordering appears.** White-box 89.79% > VGG 74.87% >
DenseNet 48.29%, with gaps over control of +69.71, +46.63 and +26.51 pp. Read
against the white-box reference, the attack retains roughly two thirds of its
gap when moved to VGG and about 38% when moved to DenseNet. This is the row
the transferability claim in the report should rest on, because it is the only
size where the attack is strong at its origin and the ordering is coherent.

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

**The 5x5 and 7x7 inversion is unexplained.** A patch that beats its control by
more on VGG than on the model it was optimized against is not what the transfer
literature leads one to expect. Three readings fit the data and this experiment
separates none of them:

- VGG is simply the most fragile of the three models at these sizes, and that
  fragility outweighs the white-box advantage.
- The patches were optimized to a fixed number of steps; if optimization had
  not converged on ResNet, the white-box row understates what white-box access
  can do, and the inversion is an artifact of the attack budget rather than a
  property of VGG.
- Single seed and single placement (below) means neither the white-box nor the
  VGG number carries an uncertainty estimate, so part of the gap may be noise.

The second reading is checkable and should be checked: `artifacts/resnet-
untargeted/manifest.json` records the optimization budget, and rerunning the
white-box case with a longer schedule would show whether the ResNet gap rises.
Until that is done, the inversion should be reported as an observation, and no
claim of the form "the patch transfers better than it works at home" should be
made in the report.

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

1. ~~Obtain the ResNet-18 checkpoint and add the white-box row.~~ Done
   2026-11-09; the checkpoint was verified against the manifest SHA-256.
   Follow-up: rerun the white-box case with a longer optimization schedule to
   test whether the 5x5/7x7 inversion is an attack-budget artifact.
2. Decide who produces ResNet-trained targeted patches, then rerun transfer for
   targeted ASR.
3. Repeat at least 7x7 and 16x16 with additional patch seeds.
4. The placement extension (fixed versus randomized placement training) is a
   separate deliverable and is not covered here.
