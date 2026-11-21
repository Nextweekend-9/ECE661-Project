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

**A block of positions is withheld from BOTH arms.** The held-out block is
the top-left square of placement space, 25% of each axis (6x6 = 36
positions at 7x7, 4x4 = 16 at 16x16). The random arm draws each coordinate
uniformly from the remaining span, so its **training region is the
bottom-right square** whose coordinates are both past the block: 20x20 = 400
positions at 7x7 and 13x13 = 169 at 16x16. That is *not* the full complement
of the held-out block (640 and 273 positions): the L-shaped strips where
exactly one coordinate falls inside the withheld range (240 positions at
7x7, 104 at 16x16) are used by neither arm. An earlier version of this
document and the code docstring described the training region as "every
allowed position outside the block", which was wrong; the unit test
`test_covers_its_whole_allowed_region` and the implementation always agreed
on the square. The random arm's results below are therefore results for a
patch trained on that square. Whether training on the full complement
instead -- which includes positions adjacent to the held-out block -- would
raise or lower its held-out ASR has not been measured, and no direction
should be assumed. Without a held-out block
at all, "unseen positions" would be false for the random arm, which would
have trained on everything, and the comparison would silently reduce to
in-distribution versus out-of-distribution with only one arm out of
distribution.

**The official test split is untouched**, so every number here is a
validation-split result rather than a final test-set score;
`official_test_evaluated: false` is recorded in each result file. Both arms
were trained on the training partition and scored on the validation split.
The final test-split re-evaluation of the same saved patches, which
confirms every finding below, is in `final_results/placement/` and
`results-summary.md` section 5.

Evaluation conditions:

| Condition | Meaning |
| --- | --- |
| Training position | Bottom-right, where the fixed arm trained |
| Unseen positions | Inside the withheld block, seen by neither arm |

## Results

Figure: `figures/placement-fixed-vs-random.pdf` / `.png`.
Machine-readable: `figures/placement-table.csv`,
`figures/placement-seeds-table.csv`.

Three runs at seeds 42, 43 and 44, identical in every other respect
(checkpoint, split, held-out block, schedule). `--seed` drives the patch
initialization, the placement draws and the data order together, so the
spread below is run-to-run variability of the whole pipeline. Gap over the
matched occlusion control, in percentage points:

| Size | Evaluated at | Fixed arm | Random arm | Control |
| --- | --- | ---: | ---: | --- |
| 7x7 | Training position | **+5.18** (3.08 .. 6.51) | +1.45 (1.03 .. 1.77) | 1.41-1.75% |
| 7x7 | Unseen positions | **+0.02** (-0.44 .. +0.78) | **+8.11** (5.92 .. 9.61) | 3.92-4.64% |
| 16x16 | Training position | **+67.43** (64.58 .. 69.41) | +58.91 (56.97 .. 62.07) | 20.40-21.79% |
| 16x16 | Unseen positions | +46.00 (**28.72 .. 57.16**) | **+49.14** (46.99 .. 50.25) | 31.31-33.67% |

Per seed, for the two cells where it matters:

| Cell | seed 42 | seed 43 | seed 44 |
| --- | ---: | ---: | ---: |
| 7x7 unseen, fixed arm | -0.44 | -0.27 | **+0.78** |
| 16x16 unseen, fixed arm | +52.11 | +57.16 | **+28.72** |
| 16x16 unseen, random arm | +46.99 | +50.19 | +50.25 |

**Two conclusions drawn from the seed-42 run alone do not survive this, and
both are corrected below.** Reproduce the aggregate with:

```
python -m scripts.aggregate_placement_seeds --results \
    artifacts/placement/densenet-placement.json \
    artifacts/placement/densenet-placement-seed43.json \
    artifacts/placement/densenet-placement-seed44.json
```

## Budget probe: does the random arm just need more steps?

The random arm optimizes a harder objective — one patch that must work at
many positions — on the same 500 steps, so it might simply be
under-trained. This was tested directly, by giving **only the random arm**
four times the budget (2,000 steps against the fixed arm's 500). The
asymmetry is deliberate and makes the test one-sided: if more steps barely
move the random arm, the budget is not what limits it.

**The probe ran at seed 42 only, before the seed repetition, and its
original framing has not survived that.** It was posed as "is the 16x16
reversal an under-training artifact?", which presupposed a reversal that
the three-seed result shows is not reliable (see corrections). What the
probe still establishes is the narrower and seed-independent point stated
below: extra steps do not help the random arm. Read it that way.

Reproduce with `--random-arm-steps 2000`; the run records
`shared_by_both_arms: false` and `scripts/plot_placement.py` refuses the file, so it
cannot be mistaken for the headline comparison.

| Size | Evaluated at | Fixed (500) | Random (500) | Random (2,000) | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| 7x7 | Training position | +3.08 | +1.56 | +1.60 | +0.04 |
| 7x7 | Unseen positions | -0.44 | +8.79 | +8.62 | -0.17 |
| 16x16 | Training position | +68.29 | +57.69 | +58.30 | +0.61 |
| 16x16 | Unseen positions | +52.11 | +46.99 | +47.41 | +0.42 |

**Quadrupling the budget moves the random arm by at most 0.61 pp.** Every
cell changes by less than a percentage point, and at 7x7 on unseen
positions it moves the wrong way (-0.17 pp, eight images). The random arm's
training loss is oscillating rather than improving over that range (13.01
at step 500, 13.50 at 1,000, 12.45 at 1,500, 11.83 at 2,000). **The budget
is not what limits the random arm**, and that conclusion does not depend on
the seed comparison, because it compares the random arm against itself.

For scale: 0.61 pp is small against the random arm's own cross-seed spread
at 16x16 unseen positions (3.27 pp) and tiny against the fixed arm's
(28.45 pp). **Four times the optimization budget matters less than changing
the seed.** That is the probe's most useful contribution now, and it is an
argument for reporting seed spread rather than for any claim about patch
size.

The probe also re-ran the fixed arm unchanged and reproduced the seed-42
run exactly — 213, 187, 4,275 and 4,054 images, with identical controls —
confirming a run is deterministic from its seed and that only the random
arm's training differed.

## What the numbers support

**The trade the proposal anticipated is real, and it holds at BOTH sizes.**
Fixed-placement training wins at the position it trained on, at every size
and in every one of the three seeds: +5.18 against +1.45 at 7x7, +67.43
against +58.91 at 16x16, with no seed overlapping. Randomized training pays
for that and buys relocation. Which arm is better depends entirely on
whether the attacker controls placement at deployment time.

**At 7x7 the randomized arm wins decisively away from the training
position.** +8.11 pp (5.92 to 9.61) against the fixed arm's +0.02 pp
(-0.44 to +0.78). The fixed arm's three runs straddle zero, so at unseen
positions a fixed-trained 7x7 patch is **indistinguishable from pasting
noise of the same size in the same place** -- it retains none of its
optimization. That is the extension's clearest result.

**What randomized training actually buys at 16x16 is reliability, not
strength.** The means are close and favour the random arm slightly
(+49.14 against +46.00), but the means are not the finding. The spreads
are:

| 16x16, unseen positions | mean | range | spread |
| --- | ---: | --- | ---: |
| Fixed arm | +46.00 | +28.72 .. +57.16 | **28.45** |
| Random arm | +49.14 | +46.99 .. +50.25 | **3.27** |

The fixed arm's run-to-run spread is **nine times** the random arm's, and
its binomial sampling floor is only 0.88 pp, so that 28.45 pp is real
variability between training runs rather than measurement noise. The fixed
arm beats the random arm in two seeds of three and then loses by 21.5 pp in
the third. **A fixed-trained 16x16 patch is a gamble on relocation; a
randomized-trained one is not.**

**So the extension's answer is about variance, which a single run cannot
express.** Randomized placement training does not reliably raise the mean
ASR at unseen positions, and at 7x7 it raises it enormously; what it does
at every size is make the unseen-position result repeatable. Report it that
way, with the ranges.

**Occlusion is position-dependent, so conditions must not be compared
across columns.** The random-patch control rises from 1.41% to 4.38% at 7x7
and from 21.79% to 33.31% at 16x16 when the patch moves off the corner:
central placements cover more informative pixels. Comparing a corner ASR
against an interior ASR without their controls would attribute to placement
what is really occlusion.

## What the numbers do not support

**There is no size reversal to explain.** An earlier version of this
document reported one and offered a mechanism for it. Both are withdrawn:
the reversal was a property of seed 42, not of patch size (see the
corrections section). Any sentence in the report of the form "randomized
placement training stops helping at large patch sizes" is unsupported.

**Why the fixed arm is so unstable at 16x16 is not established.** Its
unseen-position gap ranges over 28 pp across three seeds while its
training-position gap ranges over only 4.8 pp, so the instability is
specific to relocation rather than general run-to-run noise in patch
optimization. A plausible reading is that optimizing at one position can
land on either a position-specific feature exploit or a broadly disruptive
pattern, and only the latter relocates -- but nothing here tests that, and
three seeds cannot characterize a distribution.

**Three seeds give a range, not a confidence interval.** Every number above
is a mean of three with its observed min and max. That is enough to show
the 7x7 fixed cell straddles zero and that the 16x16 fixed arm is far more
variable than the random arm; it is not enough to quote a standard error,
and no significance test is performed anywhere in this document.

**One model, one held-out block.** Everything here is DenseNet with the
withheld region fixed to the top-left 25%. Whether the variance asymmetry
at 16x16 appears on VGG or ResNet is untested.

**"Unseen positions" means unseen during training, not adversarially
chosen.** Held-out positions are sampled uniformly from one withheld block.
A placement chosen to be worst-case for each patch would likely give lower
numbers for both arms, and that experiment was not run.

**Runs are bit-reproducible from `--seed`, and this was tested across
machines.** Patch optimization does not set `torch.use_deterministic_
algorithms` or `cudnn.deterministic` (unlike the classifier training
scripts, which all do), so reproducibility here is observed rather than
enforced. Observed twice: the budget probe re-ran the seed-42 fixed arm and
reproduced it exactly, and on 2026-11-11 the whole 7x7 seed-42
configuration was re-run on a fresh Colab runtime and reproduced all four
cells to the image -- 213/67, 141/67, 187/208, 625/208 -- with an identical
per-step loss trajectory (0.0046, 0.1441, 0.0763, 0.0548, 0.1007). A
re-run therefore cannot silently move these numbers, which is what made it
safe to regenerate the patch and prediction files for the runs that predated
them -- and they were regenerated, with every count checked against the
published values before anything was replaced. It is not a guarantee on
arbitrary hardware.

**The two arms are equally budgeted, not equally converged.** The budget
probe shows more steps do not move the random arm, which is not the same as
showing the two arms reach comparable optima. Note also that the probe was
run at one seed, so it inherits that limitation.

## Corrections from the seed repetition

Both of these were stated from the seed-42 run and are withdrawn. They are
recorded rather than deleted because each would otherwise have gone into the
report as a finding, and because the pattern — a single run licensing a
confident claim — is the thing the repetition was run to catch.

**1. "A fixed-trained 7x7 patch is worse than random noise at positions it
never saw."** The seed-42 gap was -0.44 pp. Across seeds it is -0.44, -0.27
and **+0.78**: the sign flips, so the cell is zero. The correct statement is
that the patch drops *to the level of* its occlusion control, retaining none
of its optimization. That is still a strong result; it is not the stronger
one originally claimed.

**2. "At 16x16 randomized training buys nothing; the fixed arm wins at both
the training position and unseen positions, so the hypothesis is refuted at
this size."** The fixed arm wins at unseen positions in two seeds of three
and loses by 21.5 pp in the third (+28.72 against +50.25). Its cross-seed
spread there is 28.45 pp against the random arm's 3.27 pp. There is no
reliable reversal, and with it goes the headline that the value of
randomized placement training "falls as the patch grows and has reversed by
16x16", plus the mechanism offered for it. What replaces them is the
variance finding above.

A note on why this was catchable in advance: the binomial sampling floor for
the 7x7 fixed cell is 0.42 pp, so -0.44 pp was about one standard deviation
from zero before any seed was repeated. The 16x16 failure was not
foreseeable that way — its floor is 0.88 pp against an apparent 5.12 pp lead
— because the variability there is between training runs, not within the
evaluation. **Only repetition exposes that kind, which is why the proposal
asks for it.**

## Open items — proposal commitments

1. ~~Repeat selected configurations across patch initialization seeds to
   assess variability.~~ Done 2026-11-11 at seeds 42, 43 and 44, both sizes,
   both arms. It overturned two conclusions; see the corrections above.
   The proposal schedules further repetition for Nov 24-30, so more seeds
   may still be added — the fixed arm at 16x16 would benefit most, since
   three runs cannot characterize a 28 pp spread.
2. ~~Test whether a longer budget rescues the random arm.~~ Done 2026-11-11
   at 4x the budget: it does not. See the budget probe above.

## Scope boundaries

Not required by the proposal. Recorded so that claims in the report stay
inside what was measured, not as work owed.

- **The fixed arm's instability at 16x16 has no established cause.** Three
  seeds show it; nothing here explains it or bounds its distribution.
- **No intermediate patch size was run.** 7x7 and 16x16 behave differently
  and 10x10 or 12x12 would show how the transition goes, but with the size
  reversal withdrawn there is no longer a crossover to locate — only a
  gradient from "randomized training wins hugely at unseen positions" to
  "randomized training wins on consistency".
- **One receiving model.** Everything is DenseNet; whether the variance
  asymmetry appears on VGG or ResNet is untested.
- **One held-out block**, the top-left 25% of each placement axis, sampled
  uniformly rather than adversarially; the random arm trains on the
  bottom-right square past it, not on the block's full complement.
