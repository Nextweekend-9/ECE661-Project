# Results summary: transfer, targeted transfer, and the placement extension

**Read this file on its own.** It is the single entry point for everything
Han Tang (Member C) measured: the DenseNet baseline, untargeted and targeted
cross-model transfer, and the placement extension. It states the protocol it
needs, so the per-experiment documents are for depth, not for understanding
what follows. **Nothing here is new analysis** -- every figure is quoted from
a result file in `artifacts/` or `final_results/` and checked against it by
script.

> **Status: sections 1-4 are validation-split results; the final test is in
> section 5.** Sections 1-4 come from the 5,000-image validation split carved
> out of the training partition, at patch seed 42 for transfer. Patches are
> optimized on the remaining 45,000 training images and only *evaluated* on
> the validation split, so the validation images are held out from patch
> optimization; the validation split is where designs were chosen. Section 5
> is the final evaluation on the official CIFAR-10 test split (10,000
> images), with transfer repeated over three patch seeds. It confirms the
> placement findings and qualifies several transfer findings as
> seed-dependent. Read section 5 before quoting anything from sections 2-3.

| Experiment | Detail document | Result file |
| --- | --- | --- |
| DenseNet-BC baseline | `densenet-baseline-notes.md` | `checkpoints/densenet/best.pt` |
| Untargeted transfer | `transfer-results.md` | `artifacts/transfer/{resnet-white-box,densenet-from-resnet,vgg-from-resnet}.json` |
| Targeted transfer | `targeted-transfer-results.md` | `artifacts/transfer/{densenet,vgg}-targeted-from-resnet.json` |
| Placement extension | `placement-results.md` | `artifacts/placement/densenet-placement{,-seed43,-seed44,-budget-probe}.json` |

## How everything here was measured

The definitions live in `evaluation/metrics.py` and are shared by every
script below, which is what makes the four experiments comparable rather than
merely adjacent.

- **Clean accuracy** -- over every evaluated image.
- **Untargeted ASR** -- denominator is the images **the evaluated model
  itself** classifies correctly unpatched; a success is any patched
  prediction differing from the true label. The denominators are 4,768
  (ResNet), 4,746 (DenseNet) and 4,699 (VGG): different numbers, never
  interchangeable.
- **Targeted ASR** -- denominator is clean-correct images **whose true label
  is not the target**. An image already labelled "airplane" is excluded from
  the airplane row, because predicting airplane there is what the model was
  supposed to do. The denominator therefore changes per target class.
- **Occlusion control** -- every learned patch is paired with an unoptimized
  random patch of the same size at the same position, sharing one eligibility
  mask, so the difference isolates optimization from occlusion.
- An empty denominator is reported as `n/a`, never as `0.0`, so "no eligible
  images" cannot be read as "the attack failed".

Every rate below carries its numerator and denominator. **Sections 1-4 never
touch the official CIFAR-10 test split**: every number there is measured on
the shared 5,000-image validation split. Patches were optimized on the
45,000-image training split (all three training paths load `"train"`), so
the validation images were never seen by the optimizer; the validation split
is where design choices were made and compared. That is the protocol the
proposal specifies -- the test split is kept for final evaluation -- and
section 5 is that final evaluation.

**Transfer means no optimization against the receiving model.** The patches
were optimized against ResNet-18 and applied to DenseNet and VGG unchanged.
The ResNet row is therefore a white-box reference, not a transfer result, and
it exists so that "weak transfer" can be told apart from "weak attack".

## The one thing to get right before quoting any number

**Every ASR on this page is paired with a matched random-patch occlusion
control, and the control is often large.** A random 16x16 patch -- never
optimized, just pasted -- already causes misclassification on 20.1% of
ResNet's clean-correct images, 21.8% of DenseNet's and 28.2% of VGG's,
because it covers 25% of a 32x32 image. Quoting a 16x16 ASR without its
control overstates the attack by more than twenty points.

Two summaries of the control-adjusted result appear below, and they answer
different questions:

- **Gap (percentage points)** = learned ASR - control ASR. Use it to compare
  **sizes within one model**.
- **Ratio** = learned ASR / control ASR. Use it to compare **across models**.
  The three models differ in baseline occlusion sensitivity by two to three
  times, which subtraction does not cancel but division does. The ratio is in
  turn unstable at 3x3 and 5x5, where both terms are tens of images.

Report which one is being quoted. Mixing them produced one wrong conclusion
in an earlier draft (see "corrections" at the end).

## 1. DenseNet-BC baseline

Validation accuracy **0.9492 (4,746/5,000)** on the shared official CIFAR-10
split, reproduced exactly from the recorded value on every later run, which
is what gates the load path in each evaluation script.

All four experiments share one dataset split, verified by a portable content
hash (`ed373bbd...`) rather than by file bytes -- the file hash differs
across machines because NumPy's version changes the `.npy` encoding, and
three distinct values appeared for one split. Receiver checkpoints:
DenseNet `0665dd2c...`, VGG `fed9246e...`; patch source checkpoint
`c5eca7fc...` for both attack types. **So the four experiments are mutually
comparable, not merely adjacent.**

## 2. Untargeted transfer (ResNet-18 -> DenseNet, VGG)

| Size | ResNet-18 (white-box) | DenseNet-BC | VGG16-BN |
| ---: | ---: | ---: | ---: |
| 3 | 0.0040 / +0.08 pp / 1.27x | 0.0082 / +0.13 / 1.18x | 0.0079 / +0.11 / 1.16x |
| 5 | 0.0157 / +1.03 / 2.88x | 0.0137 / +0.42 / 1.44x | 0.0385 / +2.32 / 2.51x |
| 7 | 0.0470 / +3.69 / 4.67x | 0.0259 / +1.18 / 1.84x | 0.1145 / +9.30 / 5.33x |
| 16 | 0.8979 / +69.71 / 4.47x | 0.4829 / +26.51 / 2.22x | 0.7487 / +46.63 / 2.65x |

*Learned ASR / gap over control / ratio to control. Denominators: 4,768,
4,746 and 4,699 clean-correct images -- recomputed per model, never shared.*

**Findings.**

1. **3x3 is not a transfer failure; the attack never worked at its origin.**
   White-box 3x3 beats its control by 0.08 pp (19 against 15 images out of
   4,768), *less* than the 0.13 and 0.11 pp it reaches on DenseNet and VGG.
   There is no transfer loss to explain. Describe any 3x3 number as a failure
   of the attack at that size, not as evidence about transferability.
2. **Transfer is real by 7x7 on VGG and strong at 16x16 everywhere.** At
   16x16 the expected ordering holds on both metrics: white-box > VGG >
   DenseNet.
3. **VGG is the more fragile receiver, and this shows in its control as much
   as in its ASR.** Its random-patch control is 2.1-2.8x ResNet's at the
   small sizes. Transfer to VGG exceeds transfer to DenseNet at every size
   from 5x5 up, but the magnitude depends on the metric: at 7x7 it is 8x by
   gap and 3x by ratio.
4. **That ordering is not an artifact of the three denominators differing.**
   Re-scored on the 4,555 images all three models classify correctly (91.1%
   of the split), every ordering above survives: VGG > DenseNet at each size
   from 5x5 up, and white-box > VGG > DenseNet at 16x16. The residual 7x7
   difference survives too, slightly larger (ratio 6.55x on VGG against
   5.57x white-box), so holding the image set fixed does not explain it
   away. The intersection is a biased, easier sample, so its absolute ASRs
   do not replace the headline figures -- it answers only whether the
   ordering holds.

## 3. Targeted transfer (40 patches: 10 targets x 4 sizes)

**Confined to 16x16.** At 3x3, 5x5 and 7x7 all 60 cells are under +2 pp and
five are negative -- indistinguishable from pasting noise of the same size in
the same place.

The two attack types therefore differ in where they start working:
**untargeted transfer is already effective at 7x7** (+9.30 pp on VGG),
while **targeted transfer shows no clear effect below 16x16 in these
experiments**. The dead zone is wider for targeted attacks, which is the
expected direction -- forcing one specific class is a stronger demand than
forcing any error.

16x16, ordered by gap over control:

| Target | DenseNet ASR / gap | VGG ASR / gap |
| --- | ---: | ---: |
| airplane | 0.5750 / +57.34 | 0.7743 / +70.13 |
| automobile | 0.5347 / +53.12 | 0.7714 / +76.55 |
| truck | 0.4237 / +37.28 | 0.6087 / +51.59 |
| bird | 0.4068 / +27.67 | 0.5316 / +44.90 |
| deer | 0.2255 / +22.31 | 0.3900 / +37.63 |
| cat | 0.2205 / +19.02 | 0.1931 / +17.64 |
| ship | 0.1839 / +17.31 | 0.1620 / +16.16 |
| horse | 0.1119 / +11.10 | 0.0846 / +7.11 |
| frog | 0.1074 / +10.20 | 0.1954 / +18.19 |
| dog | 0.0997 / +9.37 | 0.0040 / +0.21 |

*The denominator excludes clean-correct images already labelled as the target
(4,252-4,302 on DenseNet, 4,209-4,263 on VGG), so it differs per row.*

**Findings.**

1. **The outcome depends more on the target class than on the receiving
   model.** On VGG the gap spans +0.21 pp (dog) to +76.55 pp (automobile), a
   factor of over three hundred. A single averaged targeted ASR conceals
   this entirely.
2. **Both models rank the targets similarly** -- vehicles easiest, animals
   hardest, dog hardest on each. Since the patches were optimized against
   neither receiver, this is a property the two have in common.
3. **Targeted is harder than untargeted on average; for the best target it
   is stronger on DenseNet but not on VGG.** Means: DenseNet 28.89% against
   48.29%, VGG 37.15% against 74.87%. The per-class targeted ASRs (VGG
   airplane 77.43% of 4,222, DenseNet airplane 57.50% of 4,264) cannot be
   set against the untargeted figures directly, because targeted ASR
   excludes images of the target class and untargeted ASR does not -- the
   denominators are different image sets. Scored as "any error" on the
   **same** clean-correct images from the saved predictions: VGG airplane
   72.61% (3,412/4,699) and automobile 74.61% (3,506/4,699) are both
   *below* untargeted's 74.87% (3,518/4,699); DenseNet airplane 54.64%
   (2,593/4,746) is above untargeted's 48.29% (2,292/4,746). An earlier
   draft claimed "stronger by both measures" on both models; that holds
   only for DenseNet.
4. **The white-box targeted row is >= 0.9956 for every class**, so the
   entire class-dependence arises in transfer, not in the attack. The
   difficulty is not "steer an image to dog" -- it is "carry that steering to
   another model". All 40 white-box configurations were re-measured locally
   and reproduced exactly (120 figures: learned successes, control successes
   and denominators), using a *separate* implementation of targeted ASR from
   the one that produced them.
5. **Occlusion can favour specific classes.** A random 16x16 patch sends 556
   DenseNet images to "bird" (13.0%) and 308 VGG images to "airplane"
   (7.3%), while most other targets see near zero. Roughly a third of bird's
   apparent success on DenseNet is the model's fallback preference under
   occlusion.

## 4. Placement extension (DenseNet)

**Design.** Two training arms at one shared budget -- 500 Adam steps,
lr 0.05, batch 128, the same patch initialization and the same training-row
sequence, asserted equal at runtime:

- **Fixed arm** -- every step places the patch at the bottom-right corner,
  matching how every patch in `artifacts/` was made.
- **Random arm** -- every image in every step gets an independent position.

**A block of positions is withheld from BOTH arms**: the top-left 25% of each
placement axis (6x6 positions at 7x7, 4x4 at 16x16) is never trained on by
either. The random arm's training region is the bottom-right square whose
coordinates are both past the block -- 400 of 676 valid positions at 7x7,
169 of 289 at 16x16 -- not the block's full complement (640 / 273); the
L-shaped strips in between are used by neither arm. Earlier text described
the region as the complement; the code never did that. How the random arm
would fare if trained on the complement instead is unmeasured, in either
direction. Without a held-out block, "unseen positions" would
be false for the random arm, which would have trained on everything, and the
comparison would quietly reduce to in-distribution versus out-of-distribution
with only one arm out of distribution.

The two evaluation conditions are therefore **training position**
(bottom-right, where the fixed arm trained) and **unseen positions** (inside
the withheld block, seen by neither arm).

**Run at three seeds (42, 43, 44)**, identical in every other respect. The
spread across seeds, not the mean, is where this experiment's answer lives.

| Size | Evaluated at | Fixed arm | Random arm | Control |
| --- | --- | ---: | ---: | --- |
| 7x7 | Training position | **+5.18** (3.08 .. 6.51) | +1.45 (1.03 .. 1.77) | 1.41-1.75% |
| 7x7 | Unseen positions | **+0.02** (-0.44 .. +0.78) | **+8.11** (5.92 .. 9.61) | 3.92-4.64% |
| 16x16 | Training position | **+67.43** (64.58 .. 69.41) | +58.91 (56.97 .. 62.07) | 20.40-21.79% |
| 16x16 | Unseen positions | +46.00 (**28.72 .. 57.16**) | **+49.14** (46.99 .. 50.25) | 31.31-33.67% |

**Findings.**

1. **Fixed-placement training wins at the position it trained on, at both
   sizes and in all three seeds**, with no overlap between the arms' ranges:
   +5.18 against +1.45 at 7x7, +67.43 against +58.91 at 16x16. The trade the
   proposal anticipated is real.
2. **At 7x7 the fixed arm retains nothing away from its training position.**
   +0.02 pp, with the three seeds straddling zero (-0.44, -0.27, +0.78), so
   it is indistinguishable from pasting noise of the same size in the same
   place. The random arm reaches +8.11 pp there. This is the extension's
   clearest result.
3. **At 16x16 what randomized training buys is reliability, not strength.**
   The means are close (+49.14 against +46.00), but the fixed arm's
   cross-seed spread is **28.45 pp against the random arm's 3.27 pp** -- nine
   times wider, against a binomial sampling floor of 0.88 pp, so it is real
   run-to-run variability. The fixed arm wins in two seeds and loses by
   21.5 pp in the third. A fixed-trained 16x16 patch is a gamble on
   relocation; a randomized-trained one is not.
4. **Four times the optimization budget matters less than changing the
   seed.** Giving only the random arm 2,000 steps instead of 500 moved every
   cell by under 0.61 pp, against cross-seed spreads of 3.27 and 28.45 pp.
   The budget is not what limits the random arm.
5. **Occlusion is position-dependent**, rising from ~1.4% to ~4.4% at 7x7 and
   ~21% to ~33% at 16x16 when the patch leaves the corner. Comparing a corner
   ASR against an interior ASR without their controls attributes to placement
   what is really occlusion.

## 5. Final evaluation on the official test split

Run by `scripts/run_transfer_placement_final.py`; tables and the gate by
`scripts/summarize_final_results.py`. Full tables are in
`final_results/transfer/{untargeted,targeted}/final_test_summary.md` and
`final_results/placement/final_test_summary.md`.
Figures and the transferability table for the report are generated from
those files by `python -m scripts.plot_final_results` and sit beside them.

**Protocol.** No patch was trained, tuned or selected on test data: every
patch is an existing committed file, verified by SHA-256. The test batch is
read by a separate loader (`datasets/official_test.py`, MD5-checked); the
training adapter still refuses it. Before any test pass, each receiver
reproduced its recorded validation accuracy. Then every seed-42 validation
count was re-measured through the same path and compared with the committed
result files: 8/8 untargeted, 80/80 targeted and 3/3 placement runs matched
exactly. Clean test accuracy: DenseNet 9420/10000, VGG 9293/10000 (the same
value `final_results/vgg/targeted` records with a separate script).

**Transfer was repeated over ResNet patch seeds 42, 43 and 44** (the seed-43
and seed-44 patches come from the ResNet branch); placement already had three
seeds.

**Placement: every finding of section 4 holds on test.** Fixed training wins
at its training position in every seed at both sizes (7x7 +4.93 against
+1.40; 16x16 +66.62 against +57.14). At 7x7 unseen positions the fixed arm
again straddles zero (-0.71, -0.35, +0.25) while the random arm keeps +8.42
(5.94 .. 10.42). At 16x16 unseen positions the fixed arm's seed spread is
28.07 pp against 3.52 pp, and seed 44 is again its collapse (+28.64).

**Transfer: the seed-42 test numbers repeat validation, but some findings
are properties of the seed-42 patches.**

- *Holds:* every untargeted gap is positive in every seed; at 16x16 the
  seed-mean ordering white-box (89.93% learned) > VGG (67.46%) > DenseNet
  (51.59%) holds; targeted attacks have a large effect only at 16x16; within
  a seed the two receivers rank targets alike (Spearman 0.60-0.94).
- *Seed-dependent:* VGG 7x7 untargeted gives +8.90, +4.76 and +0.65 pp, so
  the +9.30 pp of section 2 is the best seed, not a typical one. VGG
  out-transfers DenseNet at 7x7 in two seeds of three and at 16x16 in two of
  three (seed 43: +26.37 against +32.85).
- *Seed-dependent:* the easiest targets. Deer leads on both receivers in
  seeds 43 and 44. "Vehicles easiest, dog hardest" (section 3, finding 2)
  describes seed 42 only. One 16x16 target can move by over 50 pp between
  seeds (VGG deer +39.3 to +92.3).
- *Weakened:* "no clear effect below 16x16" holds for the means, but 6 of
  180 small-size targeted cells exceed +2 pp across seeds, all VGG 7x7 (max
  +5.05).

**Test minus validation**, gap in pp, all seeds: untargeted mean -0.19
(range -1.31 .. +0.56), targeted -0.03 (-1.49 .. +1.67), placement -0.56
(-2.25 .. +0.82). Seed-to-seed spread is much larger than the val-test shift,
so the seed, not the split, is what limits these conclusions.

## Claims the data does NOT support

Each of these is tempting, and each is wrong or unestablished.

1. **"The patch transfers better than it works white-box."** Retracted. It is
   an artifact of the pp gap not cancelling VGG's baseline fragility; on the
   ratio, 5x5 reverses to the expected ordering and 7x7's margin falls to
   ~14%, inside single-seed noise.
2. **"Targeted transfer is harder than untargeted at every size."** True of
   averages; false for the best target on DenseNet at 16x16 (finding 3.3).
   The VGG counter-example an earlier draft gave was an artifact of
   comparing rates over different denominators -- on the same images the
   VGG targeted patches cause slightly fewer errors than the untargeted one.
   **Any comparison across attack types must use one image set and one
   success definition** (any error on the model's clean-correct images).
3. **Comparing a targeted gap with an untargeted gap.** The two controls
   measure different things -- a random patch misclassifies easily but almost
   never produces one specific class -- so targeted gaps are inflated by
   construction. Compare **any-error rates on one image set** across attack
   types (see finding 3.3) -- not raw ASRs either, since the targeted
   denominator excludes the target class. On DenseNet at
   16x16 the mean targeted gap (+26.47 pp) and the untargeted gap (+26.51 pp)
   are nearly identical; that is a coincidence of two incomparable
   quantities, not a finding.
4. **Any mechanism for the target-class ordering.** The representation-
   similarity story (animal classes sit closer together) is consistent but
   untested. Per-class clean accuracy, derivable from the targeted
   denominators, does **not** explain it: ship has DenseNet's highest
   clean-correct count (494) but a low gap (+17.31), while airplane at 482
   reaches +57.34. Report the ordering as an observation with a candidate
   explanation.
5. **That randomized placement training stops helping at large patch
   sizes.** An earlier draft said so. The 16x16 "reversal" held in two seeds
   of three and reversed hard in the third; it was a property of seed
   42, not of patch size. Any size-qualified claim about the extension is
   unsupported.
6. **Why the fixed arm is unstable at 16x16.** Its unseen-position gap spans
   28 pp across seeds while its training-position gap spans 4.8 pp, so the
   instability is specific to relocation. Nothing here explains it.
7. **Uncertainty on anything except the placement extension.** The placement
   numbers have three seeds and are quoted with ranges. Every transfer
   number -- untargeted and targeted, all 92 cells -- still comes from one
   patch per configuration at seed 42 and carries no uncertainty estimate.
   That is why small-size transfer cells are called "indistinguishable from
   the control" rather than "zero". **This is the largest remaining weakness
   in the work**, and the placement extension is the reason to take it
   seriously: repeating that at three seeds overturned two conclusions, one
   of which no amount of care could have caught from a single run.
8. **Generalization beyond these pairs.** The placement extension is
   DenseNet-only. Whether ResNet-to-VGG is an easy direction specifically, or
   DenseNet is a hard receiver generally, would need patches optimized on
   VGG and transferred back; that was not run.

## Corrections made during analysis

Recorded because each would have produced a wrong sentence in the report.

| Claim | Why it was wrong | Commit |
| --- | --- | --- |
| "3x3 transfers poorly" | No white-box reference; the attack failed at its origin too | `ee1cd1a` |
| "Targeted is harder at every size" | True of means only | `0d1ab14` |
| "Transfer beats white-box at 5x5/7x7" | Gap metric does not cancel VGG's baseline fragility | `9a4cc16` |
| "The automobile patch reaches 77.43% on VGG" | That is airplane's raw ASR; automobile leads on the *gap*, not raw ASR | `94e889b` |
| "Six of the 60 small-size targeted cells are negative" | Five are; the table was right and the prose count was wrong | `94e889b` |
| "A fixed-trained 7x7 patch is worse than noise at unseen positions" | Seeds disagree on the sign (-0.44, -0.27, +0.78); the cell is zero | `93938bd` |
| "At 16x16 randomized training buys nothing" | Held in 2 seeds of 3; the fixed arm lost by 21.5 pp in the third | `93938bd` |
| "Patches were optimized against the validation images, so validation ASR is an optimistic estimate" | False: all three training paths optimize on the 45,000-image training split; validation is held out from the optimizer and used for design selection. Raised by both reviewers on PR #6 | this PR |
| "The random arm trains on every allowed position outside the held-out block" | The implementation draws each coordinate from `[withheld, limit)`, i.e. the bottom-right square (400 of 676 positions at 7x7, 169 of 289 at 16x16), not the block's complement (640 / 273); the L-shaped strips are used by neither arm. The code and its unit test always agreed; the docstring and the documents were wrong. Raised by Felix Xu on PR #6 | this PR |
| "For a favourable target, targeted is the stronger attack by both measures" (VGG and DenseNet) | Compared targeted ASR (denominator excludes the target class) with untargeted ASR (denominator does not). On the same clean-correct images, VGG airplane/automobile cause 72.61% / 74.61% any-error against untargeted's 74.87%; only DenseNet airplane (54.64% vs 48.29%) survives. Raised by Felix Xu on PR #6 | this PR |

## Reproducibility, and what is not in this branch

Every result file records the receiving checkpoint's SHA-256, the dataset
provenance, and the split fingerprint. All four experiments share source
checkpoint `c5eca7fc...` and split content hash `ed373bbd...`, which is what
licenses comparing them to each other.

**All three models' transfer results were independently reproduced on CPU**
after the originals were measured on a Colab T4: ResNet white-box (8 counts),
VGG untargeted (8), VGG targeted (80 counts and 80 denominators) and the full
white-box targeted row (80 and 80) were re-run locally and every count
matched exactly. Combined with the placement extension reproducing
bit-for-bit on a fresh GPU runtime, nothing in this summary depends on a
particular machine.

Commands are in each detail document's "Reproduce with" block.

**The two listed deliverables that were missing are now present.** Earlier the
placement experiment discarded the four patches it trained per run, and every
script recorded counts rather than prediction vectors, so "learned patch
images" and "clean and patched predictions" existed nowhere. Every experiment
was re-run after `evaluation/records.py` landed, and the artifacts are
committed: **32 patch tensors with a magnified PNG each**, and **10
prediction files** (int8 vectors, ~890 KB in total) covering all 328 evaluated
configurations.

Re-running was safe to do because the runs are reproducible: the 7x7 seed-42
configuration reproduced all four cells to the image on a fresh Colab runtime
(213/67, 141/67, 187/208, 625/208) with an identical per-step loss
trajectory. Reproducibility here is *observed*, not enforced -- patch
optimization does not set `torch.use_deterministic_algorithms`, unlike the
classifier training scripts -- and every re-run was checked count by count
against the published numbers before anything was replaced.

Those files are what made two checks possible that could not have been done
from counts alone: every published figure re-derives from them, and the
white-box targeted row was validated against an independently written
implementation.

**Both items that were open here are now closed.**

1. **Integration.** The 40 ResNet-targeted patches reached main with the
   ResNet pull requests, so `tests/test_targeted_transfer_eval.py` no longer
   skips; all 40 SHA-256s and the source checkpoint match.
2. **Final evaluation.** Done; see section 5. Every test result file records
   `official_test_evaluated: true`, the test-batch MD5 and the validation
   gate. Sections 1-4 still carry the selection effect of designs chosen on
   validation; section 5 is where that effect was measured, and it is small
   next to the spread across patch seeds.

## Figures

The figures below are the **validation-split, seed-42** versions. For the
report, use the test-split, three-seed figures in `final_results/` (section 5).

```
figures/transfer-asr-vs-size.pdf        untargeted: ASR vs size, one panel per model
figures/transfer-table.csv              adds ratio_to_control beside gap_pp
figures/targeted-transfer-heatmap.pdf   10 targets x 4 sizes, both receivers
figures/targeted-transfer-table.md      16x16 rows only; CSV has all 80
figures/placement-fixed-vs-random.pdf   grouped bars + per-seed dots and range
figures/placement-table.csv             the seed-42 run
figures/placement-seeds-table.csv       per-cell mean, range and sign agreement
```

`scripts/plot_placement.py` refuses a result file whose arms did not share one
optimization budget, so the budget probe can never be plotted as the headline
comparison.
