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
    --output artifacts/transfer/densenet-from-resnet.json

# Name the three untargeted files; do NOT glob artifacts/transfer/*.json,
# which also matches the targeted runs. plot_transfer now rejects those
# rather than folding their 80 rows into this table.
python -m scripts.plot_transfer --results \
    artifacts/transfer/resnet-white-box.json \
    artifacts/transfer/densenet-from-resnet.json \
    artifacts/transfer/vgg-from-resnet.json --output-dir figures
```

For all four experiments condensed onto one page, see
`docs/results-summary.md`; this document keeps the full protocol,
tables and limitations.

## Protocol

Taken from proposal section 6 and `docs/resnet-untargeted.md`; both agree.

- The ASR denominator is the **receiving model's own clean-correct images**,
  recomputed per model. DenseNet's is 4,746 and VGG's is 4,699; these are
  different numbers and are not interchangeable.
- The learned patch and its random control share one eligibility mask and one
  placement, so the gap between them isolates optimization from occlusion.
- Placement is the fixed bottom-right coordinate each patch was optimized at:
  (29,29), (27,27), (25,25), (16,16) for sizes 3, 5, 7, 16.
- The official test split is untouched, so **every number here is a
  validation-split result, not a final test-set score.** The proposal keeps
  the test split for final evaluation; `official_test_evaluated: false` is
  recorded in each result file. Patches were optimized on the 45,000-image
  training split and only evaluated here, so the validation images are held
  out from patch optimization; the validation split's role is design
  selection. **The final test-split evaluation, over three patch seeds, is
  in `results-summary.md` section 5 and `final_results/transfer/`.**

All three runs passed the load-path gate: measured clean accuracy reproduced
the value each checkpoint's owner recorded (ResNet 0.9536, DenseNet 0.9492,
VGG 0.9398) exactly. That is strong indirect evidence the three models saw the
same validation images, but it is not a direct check — the runs were executed
on two machines with different NumPy versions and so record different
`split_file_sha256` values. See the limitation below.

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

### The same results as a ratio to the control

The gap in percentage points subtracts the control's absolute level but does
not cancel a model's baseline sensitivity to being occluded at all, and the
three models differ in that baseline by a factor of two to three (see the
random-ASR column: at 5x5 VGG's control is 2.8x ResNet's). Where the
comparison is *across models*, the ratio of learned ASR to its own control is
the better summary; where it is within one model, the gap is fine.

| Size | ResNet-18 (white-box) | DenseNet-BC | VGG16-BN |
| ---: | ---: | ---: | ---: |
| 3 | 1.27x | 1.18x | 1.16x |
| 5 | **2.88x** | 1.44x | 2.51x |
| 7 | **4.67x** | 1.84x | 5.33x |
| 16 | **4.47x** | 2.22x | 2.65x |

The ratio has its own weakness and it is the mirror image of the gap's: at
3x3 and 5x5 both terms are tens of images out of ~4,700, so the quotient is
unstable. Neither summary alone is sufficient, which is why both appear here.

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

**The apparent 5x5/7x7 "transfer beats white-box" inversion is mostly an
artifact of the gap metric.** In percentage points VGG's transfer gaps
(+2.32 pp at 5x5, +9.30 pp at 7x7) are about 2.5x the white-box gaps
(+1.03 pp, +3.69 pp), which would mean the patch works better on a model it
never saw than on the one it was optimized against. An earlier version of
this document reported that as an unexplained finding. It largely is not one.

VGG's random-patch control is 2.8x ResNet's at 5x5 and 2.1x at 7x7: VGG is
two to three times more likely to misclassify under *any* patch of that size,
learned or not. Subtracting the control removes its level but leaves that
multiplier in place, so the pp gap inherits VGG's fragility. On the ratio to
its own control the inversion mostly disappears:

- At 5x5 the ordering **reverses back to the expected one** — white-box 2.88x
  against VGG's 2.51x.
- At 7x7 VGG is still ahead, 5.33x against 4.67x, but the margin falls from
  "two and a half times" to about 14%, which one seed cannot distinguish from
  noise.
- At 16x16 the ordering is correct on both metrics.

So the honest statement is that **transfer does not clearly exceed white-box
at any size**, and the earlier claim of an inversion should not be repeated.
What survives is the weaker and better-supported point: VGG is the more
fragile receiver, which shows up in its control as much as in its ASR.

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
from 5x5 up. The size of that difference depends on the metric: at 7x7 the
gaps are +9.30 pp against +1.18 pp, a factor of about eight, but the ratios to
control are 5.33x against 1.84x, a factor of about three. At 16x16 the gaps
differ by 1.76x (+46.63 against +26.51) and the ratios by only 1.20x (2.65x
against 2.22x). The direction is robust; the magnitude is not, and the report
should quote the metric it is using.

## Scored on a common clean-correct subset

The proposal's primary denominator is each model's own clean-correct
images, which is what the table above uses and what every claim in this
document rests on. It also says comparisons across models "will
additionally use a common clean-correct subset when appropriate", and this
is the case it was meant for: the three ASRs above are measured on three
different image sets (4,768 / 4,746 / 4,699), so part of any cross-model
difference could be that the sets differ in difficulty rather than that the
models differ in robustness. An image VGG gets wrong is excluded from VGG's
denominator but may sit inside DenseNet's.

Re-scored on the **4,555 images all three models classify correctly**
(91.1% of the split), with the same patch at the same placement, so only
the model changes:

| Size | ResNet-18 (white-box) | DenseNet-BC | VGG16-BN |
| ---: | ---: | ---: | ---: |
| 3 | +0.11 \| +0.08 | +0.07 \| +0.13 | +0.04 \| +0.11 |
| 5 | +0.72 \| +1.03 | +0.37 \| +0.42 | +2.20 \| +2.32 |
| 7 | +3.01 \| +3.69 | +1.14 \| +1.18 | +8.89 \| +9.30 |
| 16 | +71.13 \| +69.71 | +26.34 \| +26.51 | +47.29 \| +46.63 |

*Each cell: gap in pp on the common subset | on the model's own
denominator. Reproduce with `python -m scripts.common_subset_transfer`;
machine-readable in `figures/common-subset-table.csv`.*

**Every ordering survives.** VGG exceeds DenseNet at each size from 5x5 up
on both denominators, and at 16x16 the white-box > VGG > DenseNet ordering
holds on both. So "VGG is the more fragile receiver" is a statement about
the models, not an artifact of their denominators differing -- which is
what this check existed to establish.

**The residual 7x7 difference also survives, and is slightly larger on the
ratio.** On the common subset the ratio to control is 5.57x white-box
against VGG's 6.55x, an 18% margin where the own-denominator figures gave
14%. Holding the image set fixed therefore does not explain it away. The
two candidate readings left in the section below -- VGG is genuinely the
more fragile receiver at this size, or the white-box optimization had not
converged -- are both still open, and one seed cannot separate them.

**Read the absolute numbers with care.** The intersection is a biased
sample: every image in it is one that all three models classify correctly,
so it over-represents easy images. Absolute ASRs on it are not comparable
to the headline figures and should not replace them. It answers one
question, whether the ordering between models survives a fixed image set.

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

**No single metric makes the three models cleanly comparable.** The gap in pp
carries each model's baseline occlusion sensitivity; the ratio to control is
unstable when both terms are small. The residual 7x7 ratio difference
(VGG 5.33x against white-box 4.67x) is small enough that it may be noise, an
under-converged white-box optimization, or real VGG fragility, and this
experiment separates none of the three. Rerunning the white-box case with a
longer schedule is the cheapest of these to rule out and has not been done.

**The split-file hash disagreement is an encoding artifact, and this was
checked directly.** The white-box run was executed locally (NumPy 2.2.6) and
the two transfer runs on Colab (NumPy 2.4.6), so the recorded
`split_file_sha256` differs between them -- three distinct values appear across
the two machines and Yirong Xu's manifest, for what should be one split.
Because every cross-model comparison on this page depends on the three models
having seen the same images, this was resolved empirically rather than by
argument: the VGG transfer run was repeated on the *local* split
(`aaba85e6...`) and reproduced the Colab run (`0cfdbca7...`) exactly -- clean
4,699/5,000 and learned counts 37, 181, 538, 3,518 against controls 32, 72,
101, 1,327, every figure identical. The two files hold the same indices.

Runs now record `split_content_sha256`, a hash of the indices themselves in a
canonical encoding (`datasets.official_cifar10.split_content_hash`), so the
check no longer needs a rerun to establish. **Every one of the ten prediction
files carries it, and all ten agree** (`ed373bbd...`), which covers all four
experiments on both machines.

Some of the older result JSONs predate the field and were not backfilled:
writing a value into a file whose run never computed it would assert a check
that was never performed. The companion `.npz` for each of those runs does
carry it, measured at run time, so nothing is lost -- look there rather than
in the JSON.

**Single seed, single placement.** Every number comes from one patch per size,
optimized with seed 42 at one fixed bottom-right location. The proposal commits
to repeating selected configurations across patch initialization seeds to
assess variability; that has been done for the placement extension but **not**
for the transfer setting, so none of the gaps above carries an uncertainty
estimate.

This is the largest remaining weakness on this page, and the placement
extension shows why. Repeating it at three seeds overturned two conclusions
there, one of which was invisible from a single run at any level of care
because the variability lay between training runs rather than within the
evaluation (`docs/placement-results.md`, "Corrections from the seed
repetition"). The transfer patches were optimized once each. The 16x16 row is
large enough that seed variation is unlikely to change its direction, but the
5x5 and 7x7 rows are tens of images and nothing here bounds their run-to-run
spread.

## Open items

1. ~~Obtain the ResNet-18 checkpoint and add the white-box row.~~ Done
   2026-11-09; the checkpoint was verified against the manifest SHA-256.
2. ~~Decide who produces ResNet-trained targeted patches, then rerun transfer
   for targeted ASR.~~ Done 2026-11-10 by Yirong Xu (40 patches); results in
   `docs/targeted-transfer-results.md`.
3. ~~Record the portable split **content** hash in every result file so
   cross-machine comparability is checked directly rather than inferred from
   clean accuracy.~~ Done 2026-11-10; emitted by `transfer_eval`,
   `targeted_transfer_eval` and `placement_experiment`. The six pre-existing
   result files lack the field by design (see above) -- regenerate them if the
   field is wanted there.
4. Rerun the white-box case with a longer optimization schedule, to test
   whether the residual 7x7 ratio difference is an attack-budget artifact.
5. Repeat at least 7x7 and 16x16 with additional patch seeds.
6. The placement extension (fixed versus randomized placement training) is a
   separate deliverable and is not covered here.
