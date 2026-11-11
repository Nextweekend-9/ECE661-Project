# Results summary: transfer, targeted transfer, and the placement extension

Consolidates the four experiments owned by Han Tang into one page, for
drafting the report. Each section names the source document; go there for the
protocol, the full tables and the limitations. **Nothing here is new
analysis** -- every figure is quoted from a result file in `artifacts/`.

| Experiment | Source document | Result file |
| --- | --- | --- |
| DenseNet-BC baseline | `densenet-baseline-notes.md` | `checkpoints/densenet/best.pt` |
| Untargeted transfer | `transfer-results.md` | `artifacts/transfer/{resnet-white-box,densenet-from-resnet,vgg-from-resnet}.json` |
| Targeted transfer | `targeted-transfer-results.md` | `artifacts/transfer/{densenet,vgg}-targeted-from-resnet.json` |
| Placement extension | `placement-results.md` | `artifacts/placement/densenet-placement{,-budget-probe}.json` |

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

## 3. Targeted transfer (40 patches: 10 targets x 4 sizes)

**Confined to 16x16.** At 3x3, 5x5 and 7x7 all 60 cells are under +2 pp and
five are negative -- indistinguishable from pasting noise of the same size in
the same place. The untargeted attack had already escaped that dead zone at
7x7 (+9.30 pp on VGG); for targeted attacks it reaches all the way to 7x7.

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
3. **Targeted is harder than untargeted on average, but not for the best
   targets.** Means: DenseNet 28.89% against 48.29%, VGG 37.15% against
   74.87%. But on VGG the airplane patch reaches 77.43% (3,269/4,222) and
   automobile 77.14% (3,253/4,217), both above untargeted's 74.87%; on
   DenseNet airplane reaches 57.50% (2,452/4,264) against 48.29%. Targeted success implies misclassification, so for
   a favourable target it is the stronger attack by both measures.
4. **The white-box targeted row is ~1.0000 for every class**, so the entire
   class-dependence arises in transfer, not in the attack. The difficulty is
   not "steer an image to dog" -- it is "carry that steering to another
   model". (Carried from the patch manifest; 2 of 40 re-measured locally and
   reproduced exactly.)
5. **Occlusion can favour specific classes.** A random 16x16 patch sends 556
   DenseNet images to "bird" (13.0%) and 308 VGG images to "airplane"
   (7.3%), while most other targets see near zero. Roughly a third of bird's
   apparent success on DenseNet is the model's fallback preference under
   occlusion.

## 4. Placement extension (DenseNet)

Two training arms at one shared budget (500 Adam steps, lr 0.05, batch 128,
seed 42, same initialization, same training-row sequence): a **fixed** arm
always at the bottom-right corner, a **random** arm with an independent
position per image per step. A block of positions (top-left 25% of each axis)
was withheld from **both** arms, which is what makes "unseen positions" mean
the same thing for each.

| Size | Evaluated at | Fixed arm | Random arm | Control |
| --- | --- | ---: | ---: | --- |
| 7x7 | Training position | **+3.08** | +1.56 | 1.41% |
| 7x7 | Unseen positions | **-0.44** | **+8.79** | 4.38% |
| 16x16 | Training position | **+68.29** | +57.69 | 21.79% |
| 16x16 | Unseen positions | **+52.11** | +46.99 | 33.31% |

**Findings.**

1. **At 7x7 the anticipated trade is real and large in both directions.**
   Moved to positions it never saw, the fixed-trained patch scores **-0.44
   pp**: marginally *worse* than random noise of the same size in the same
   place. Optimizing against one position does not merely fail to
   generalize; it produces something with no value away from that position.
   The random arm goes the other way, +1.56 at the corner to +8.79 on unseen
   positions.
2. **At 16x16 the hypothesis is refuted.** The fixed arm wins at the training
   position *and* at unseen positions, keeping about 76% of its gap when
   relocated. Randomized training buys nothing.
3. **This is not an under-training artifact.** Giving only the random arm 4x
   the budget (2,000 steps against 500) moved it by at most 0.61 pp and the
   reversal survived: at 16x16 on unseen positions the fixed arm's lead
   narrowed from 5.12 to 4.70 pp -- 20 images out of 4,746 recovered for
   1,500 extra steps, with the random arm's loss oscillating rather than
   improving. The same probe re-ran the fixed arm unchanged and reproduced
   its counts exactly, confirming only the random arm differed.
4. **So the extension's answer is conditional.** The value of randomized
   placement training falls as the patch grows and has reversed by 16x16.
   **Do not write "randomized placement training improves placement
   robustness" without the size qualifier**; on this evidence it is true at
   7x7 and false at 16x16.
5. **Occlusion is position-dependent**, rising from 1.41% to 4.38% at 7x7 and
   21.79% to 33.31% at 16x16 when the patch leaves the corner. Comparing a
   corner ASR against an interior ASR without their controls attributes to
   placement what is really occlusion.

## Claims the data does NOT support

Each of these is tempting, and each is wrong or unestablished.

1. **"The patch transfers better than it works white-box."** Retracted. It is
   an artifact of the pp gap not cancelling VGG's baseline fragility; on the
   ratio, 5x5 reverses to the expected ordering and 7x7's margin falls to
   ~14%, inside single-seed noise.
2. **"Targeted transfer is harder than untargeted at every size."** True of
   averages, false for the best targets at 16x16 (finding 3.3).
3. **Comparing a targeted gap with an untargeted gap.** The two controls
   measure different things -- a random patch misclassifies easily but almost
   never produces one specific class -- so targeted gaps are inflated by
   construction. Compare **raw ASR** across attack types. On DenseNet at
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
5. **Any mechanism for the 16x16 placement reversal.** The "a 16x16 patch is
   dominated by how much it hides, not where" reading is consistent with the
   control rising to 33.31% in the interior, but consistency is not a test.
   An intermediate size (10x10, 12x12) would locate the crossover and was
   not run.
6. **Anything with an uncertainty estimate.** Every patch was optimized once,
   at seed 42. No confidence interval exists for any number on this page,
   which is why small-size cells are called "indistinguishable from the
   control" rather than "zero". The 7x7 -0.44 pp cell is six images below its
   control.
7. **Generalization beyond these pairs.** The placement extension is
   DenseNet-only. Whether ResNet-to-VGG is an easy direction specifically, or
   DenseNet is a hard receiver generally, would need patches optimized on
   VGG and transferred back; that was not run.

## Corrections made during analysis

Recorded because each would have produced a wrong sentence in the report.

| Claim | Why it was wrong | Commit |
| --- | --- | --- |
| "3x3 transfers poorly" | No white-box reference; the attack failed at its origin too | `8ecb151` |
| "Targeted is harder at every size" | True of means only | `e931e0b` |
| "Transfer beats white-box at 5x5/7x7" | Gap metric does not cancel VGG's baseline fragility | `21fd204` |
| "The automobile patch reaches 77.43% on VGG" | That is airplane's raw ASR; automobile leads on the *gap*, not raw ASR | this document's commit |

## Figures

```
figures/transfer-asr-vs-size.pdf        untargeted: ASR vs size, one panel per model
figures/transfer-table.csv              adds ratio_to_control beside gap_pp
figures/targeted-transfer-heatmap.pdf   10 targets x 4 sizes, both receivers
figures/targeted-transfer-table.md      16x16 rows only; CSV has all 80
figures/placement-fixed-vs-random.pdf   grouped bars, per-panel y scales
figures/placement-table.csv
```

`scripts/plot_placement.py` refuses a result file whose arms did not share one
optimization budget, so the budget probe can never be plotted as the headline
comparison.
