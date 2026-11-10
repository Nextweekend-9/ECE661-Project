# Placement extension: fixed versus randomized placement training

Measured 2026-11-10 on DenseNet-BC over the shared official CIFAR-10
validation split. This is the proposal's extension:

> **Extension** — Compare fixed-placement and random-placement training at
> selected sizes. Evaluate both on matched fixed and unseen positions, with
> the same optimization budget.

Reproduce with:

```
python -m scripts.placement_experiment --model densenet \
    --checkpoint <our best.pt> --data-root <official root> \
    --sizes 7 16 --steps 500 \
    --output artifacts/placement/densenet-placement.json

python -m scripts.plot_placement \
    --results artifacts/placement/densenet-placement.json --output-dir figures
```

## Design

Two training arms per patch size:

- **Fixed arm** — every step places the patch at the bottom-right corner,
  matching how every patch in `artifacts/` was made.
- **Random arm** — every image in every step gets an independent position.

**One optimization budget, one data order.** Both arms use 500 Adam steps,
lr 0.05, batch 128, seed 42, the same patch initialization, and the same
training-row sequence. The loader is rebuilt from the seed for each arm
rather than shared, because a shared loader advances its shuffle state and
the second arm would otherwise train on a different image order; the arms
would then differ by data as well as by placement. The initializations are
asserted equal at runtime.

**A block of positions is withheld from BOTH arms.** The random arm draws
uniformly from the allowed region only; the top-left 25% of each placement
axis is never used in training by either arm. Without this, "unseen
positions" would be false for the random arm, which would have trained on
everything, and the comparison would silently reduce to in-distribution
versus out-of-distribution with only one arm out of distribution.

Evaluation conditions:

| Condition | Meaning |
| --- | --- |
| Training position | Bottom-right, where the fixed arm trained |
| Unseen positions | Inside the withheld block, seen by neither arm |

## Results

Figure: `figures/placement-fixed-vs-random.pdf` / `.png`.
Machine-readable: `figures/placement-table.csv`.

Gap over the matched occlusion control, in percentage points:

| Size | Evaluated at | Fixed arm | Random arm | Control |
| --- | --- | ---: | ---: | --- |
| 7x7 | Training position | **+3.08** | +1.56 | 1.41% |
| 7x7 | Unseen positions | **-0.44** | **+8.79** | 4.38% |
| 16x16 | Training position | **+68.29** | +57.69 | 21.79% |
| 16x16 | Unseen positions | **+52.11** | +46.99 | 33.31% |

## What the numbers support

**At 7x7 randomized training works, and the effect is large.** Moved to
positions it never saw, the fixed-trained patch scores **-0.44 pp**: it is
marginally *worse* than random noise of the same size in the same place.
Optimizing against one position does not merely fail to generalize, it
produces something with no value away from that position. The
randomized-trained patch goes the other way, from +1.56 pp at the corner to
+8.79 pp on unseen positions.

**At 7x7 the trade the proposal anticipated is real and is visible in both
directions.** Randomized training costs about half the strength at the
training position (+1.56 against +3.08) and buys a result that survives
relocation. Neither arm dominates; which is better depends entirely on
whether the attacker controls placement at deployment time.

**At 16x16 randomized training buys nothing.** The fixed arm wins at the
training position (+68.29 against +57.69) **and** at unseen positions
(+52.11 against +46.99). The hypothesis that randomized placement improves
robustness to placement is refuted at this size on this model. A fixed-
trained 16x16 patch already relocates well, keeping about 76% of its gap.

**So the extension's answer is conditional, not general.** The value of
randomized placement training falls as the patch grows, and by 16x16 it has
reversed. The report must not state "randomized placement training improves
placement robustness" without the size qualifier; on this evidence that
claim is true at 7x7 and false at 16x16.

**Occlusion is position-dependent, so conditions must not be compared
across columns.** The random-patch control rises from 1.41% to 4.38% at 7x7
and from 21.79% to 33.31% at 16x16 when the patch moves off the corner:
central placements cover more informative pixels. Comparing a corner ASR
against an interior ASR without their controls would attribute to placement
what is really occlusion.

## What the numbers do not support

**No mechanism for the size reversal is established.** The obvious reading
is that a 16x16 patch covers 25% of a 32x32 image, so its effect is
dominated by how much it hides rather than by position-specific features,
leaving randomization nothing to buy. That is consistent with the control
rising to 33.31% in the interior, but consistency is not a test. An
intermediate size such as 10x10 or 12x12 would show whether the crossover is
gradual or abrupt, and was not run.

**One model, one seed, one held-out block.** Everything here is DenseNet at
seed 42, with the withheld region fixed to the top-left 25%. The 7x7
sign change (-0.44 pp) is six images out of 4,746 below the control and
could be noise; the direction is supported by the random arm's much larger
+8.79 pp, but the magnitude of the fixed arm's failure is not resolvable at
one seed. Whether the 16x16 reversal holds on VGG or ResNet is untested.

**"Unseen positions" means unseen during training, not adversarially
chosen.** Held-out positions are sampled uniformly from one withheld block.
A placement chosen to be worst-case for each patch would likely give lower
numbers for both arms, and that experiment was not run.

**The two arms are not equally converged, only equally budgeted.** The
proposal asks for one optimization budget and that is what was enforced. The
random arm optimizes a harder objective — one patch for many positions — so
equal steps need not mean equal convergence. If the random arm is simply
under-trained at 16x16, the reversal would be an artifact of the budget
rather than a property of patch size. Nothing here separates those.

## Open items

1. Add an intermediate size (10x10 or 12x12) to locate the crossover.
2. Repeat 7x7 at a second seed; the -0.44 pp cell is the single most
   quoted-worthy number here and currently rests on one run.
3. Test whether the 16x16 reversal survives a longer budget for the random
   arm, which is the one explanation above that is cheap to rule out.
4. Repeat on a second receiving model before generalizing beyond DenseNet.
