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

For all four experiments condensed onto one page, see
`docs/results-summary.md`; this document keeps the full protocol,
tables and limitations.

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

## Budget probe: is the 16x16 reversal just under-training?

The equal-budget result raises an obvious objection. The random arm
optimizes a harder objective — one patch that must work at many positions —
on the same 500 steps, so perhaps it loses at 16x16 simply because it has
not converged, and the reversal says nothing about patch size.

This was tested directly, by giving **only the random arm** four times the
budget (2,000 steps against the fixed arm's 500). That is deliberately not
the proposal's comparison, and the asymmetry is what makes it useful: the
test is one-sided. If the random arm still loses with 4x the steps,
under-training cannot be the explanation.

Reproduce with `--random-arm-steps 2000`; the run records
`shared_by_both_arms: false` and `scripts/plot_placement.py` refuses the file, so it
cannot be mistaken for the headline comparison.

| Size | Evaluated at | Fixed (500) | Random (500) | Random (2,000) | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| 7x7 | Training position | +3.08 | +1.56 | +1.60 | +0.04 |
| 7x7 | Unseen positions | -0.44 | +8.79 | +8.62 | -0.17 |
| 16x16 | Training position | +68.29 | +57.69 | +58.30 | +0.61 |
| 16x16 | Unseen positions | +52.11 | +46.99 | +47.41 | +0.42 |

**Quadrupling the budget moves the random arm by at most 0.61 pp, and the
reversal survives.** At 16x16 on unseen positions — the cell where the
hypothesis failed — the fixed arm's lead narrows from 5.12 pp to 4.70 pp.
In images that is a deficit of 243 going to 223 out of 4,746: 20 images
recovered for 1,500 extra steps, 8.2% of the gap. Extrapolating that rate
linearly, closing the remainder would take roughly 18,000 further steps,
about 37x the original budget — and the extrapolation is generous, because
the random arm's training loss is oscillating rather than improving by then
(13.01 at step 500, 13.50 at 1,000, 12.45 at 1,500, 11.83 at 2,000).

At 7x7 the extra steps do not help either, and on unseen positions the
random arm is marginally *lower* (-0.17 pp, eight images). So the budget is
not what limits either arm at either size.

**So the under-training explanation is ruled out, and the 16x16 reversal
stands as a property of the setting rather than of the schedule.** This is
the one explanation `docs/placement-results.md` previously listed as cheap
to eliminate, and it is now eliminated.

As a side benefit the probe re-ran the fixed arm unchanged, and it
reproduced the equal-budget run exactly — 213, 187, 4,275 and 4,054 images,
with identical controls — confirming the run is deterministic from its seed
and that only the random arm's training differed.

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

**The two arms are equally budgeted, not equally converged — but
under-training has now been ruled out as the explanation.** See the budget
probe below. The caveat that remains is narrower: the probe shows more steps
do not rescue the random arm, which is not the same as showing the two arms
reach comparable optima.

## Open items

1. Add an intermediate size (10x10 or 12x12) to locate the crossover.
2. Repeat 7x7 at a second seed; the -0.44 pp cell is the single most
   quoted-worthy number here and currently rests on one run.
3. ~~Test whether the 16x16 reversal survives a longer budget for the random
   arm, which is the one explanation above that is cheap to rule out.~~ Done
   2026-11-11 at 4x the budget: it survives. See the budget probe above.
4. Repeat on a second receiving model before generalizing beyond DenseNet.
