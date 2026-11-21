# Cross-model transfer of ResNet-18 universal targeted patches

Measured 2026-11-10 on the shared official CIFAR-10 validation split (5,000
images). The 40 patches (10 target classes x 4 sizes) come from
`artifacts/resnet-targeted/`, optimized by Yirong Xu against a CIFAR-adapted
ResNet-18 and applied here **without any optimization against the receiving
model**. This completes the half of proposal section 5's transferability
study that `docs/transfer-results.md` left open:

> **Transferability** — Apply ResNet-trained patches to VGG and DenseNet
> without target-model optimization; **measure both attack types**.

Reproduce with:

```
python -m scripts.targeted_transfer_eval --model densenet \
    --checkpoint <our best.pt> --data-root <official root> \
    --output artifacts/transfer/densenet-targeted-from-resnet.json

python -m scripts.plot_targeted_transfer \
    --results artifacts/transfer/*-targeted-from-resnet.json --output-dir figures
```

For all four experiments condensed onto one page, see
`docs/results-summary.md`; this document keeps the full protocol,
tables and limitations.

## Protocol

- **The denominator is the receiving model's clean-correct images whose true
  label differs from the target.** Images already labelled as the target are
  excluded: a patched prediction of "airplane" on an image that really is an
  airplane is the prediction the model was supposed to make. The denominator
  therefore changes with the target class (4,252 to 4,302 on DenseNet, 4,209
  to 4,263 on VGG) and no single number describes the table.
- The learned patch and its random control share one placement and one
  eligibility mask, so the gap isolates optimization from occlusion.
- Placement is the fixed bottom-right coordinate each patch was optimized at.
- The official test split is untouched, so **every number here is a
  validation-split result, not a final test-set score.** The proposal keeps
  the test split for final evaluation; `official_test_evaluated: false` is
  recorded in each result file. Patches were optimized on the 45,000-image
  training split and only evaluated here, so the validation images are held
  out from patch optimization; the validation split's role is design
  selection. **The final test-split evaluation, over three patch seeds, is
  in `results-summary.md` section 5 and `final_results/transfer/`.**

Both runs passed the load-path gate: measured clean accuracy reproduced the
value each checkpoint's owner recorded (DenseNet 0.9492, VGG 0.9398) exactly.
Those are the same clean-correct counts as the untargeted runs (4,746 and
4,699), and the patches' source checkpoint hash
(`c5eca7fc...`) is identical to the untargeted manifest's, so **targeted and
untargeted results on this page are directly comparable rather than merely
adjacent**.

## Results

Figure: `figures/targeted-transfer-heatmap.pdf` / `.png`.
Full 80-row grid: `figures/targeted-transfer-table.csv`.
16x16 rows: `figures/targeted-transfer-table.md`.

Gap over the occlusion control, in percentage points:

| Target | DenseNet 3 / 5 / 7 / 16 | VGG 3 / 5 / 7 / 16 |
| --- | --- | --- |
| 0 airplane | +0.1 / +0.2 / +1.4 / **+57.3** | +0.0 / +0.5 / +1.5 / **+70.1** |
| 1 automobile | +0.0 / +0.0 / +0.1 / **+53.1** | -0.0 / +0.0 / +0.3 / **+76.5** |
| 2 bird | +0.0 / +0.0 / +0.3 / **+27.7** | +0.1 / +1.0 / +1.9 / **+44.9** |
| 3 cat | +0.0 / +0.3 / -0.2 / **+19.0** | +0.4 / +0.7 / -0.1 / **+17.6** |
| 4 deer | +0.0 / +0.1 / +0.8 / **+22.3** | +0.0 / +0.0 / +0.5 / **+37.6** |
| 5 dog | -0.0 / +0.3 / +0.7 / **+9.4** | +0.1 / +0.1 / +0.2 / **+0.2** |
| 6 frog | +0.0 / +0.0 / +0.0 / **+10.2** | +0.0 / +0.0 / +0.1 / **+18.2** |
| 7 horse | +0.0 / +0.0 / +0.0 / **+11.1** | +0.0 / +0.2 / +0.2 / **+7.1** |
| 8 ship | +0.0 / +0.0 / +0.3 / **+17.3** | -0.0 / +0.1 / +0.0 / **+16.2** |
| 9 truck | +0.0 / +0.2 / +0.3 / **+37.3** | +0.2 / +0.5 / +0.4 / **+51.6** |

## What the numbers support

**Targeted transfer is confined to 16x16.** At 3x3, 5x5 and 7x7 every one of
the 60 cells is under +2 pp, and five are negative. Across both models and
all three small sizes the attack is indistinguishable from pasting noise of
the same size in the same place.

Stated against the untargeted results, so the two are not confused:
**untargeted transfer is already effective at 7x7** (+9.30 pp on VGG),
whereas **targeted transfer shows no clear effect below 16x16 in these
experiments**. Both attack types fail at 3x3. The dead zone is wider for the
targeted attack, which is the expected direction: forcing one specific class
is a stronger demand than forcing any error at all.

**Targeted transfer is harder than untargeted transfer on average, but not
for every target class.** Averaged over the ten targets, targeted ASR is
below untargeted ASR at every size on both receivers, and at small sizes the
margin is large: on VGG at 7x7 untargeted reaches 11.45% while the mean
targeted ASR is 0.74% and even the best target reaches 2.15%.

At 16x16 the averages keep that ordering (DenseNet 28.89% against 48.29%;
VGG 37.15% against 74.87%). The best targets come close to or exceed the
untargeted figure -- on VGG the airplane patch reaches 77.43% (3,269/4,222)
and the automobile patch 77.14% (3,253/4,217); on DenseNet the airplane
patch reaches 57.50% (2,452/4,264) -- but **those percentages cannot be
compared with the untargeted ASR directly**, because the denominators are
different image sets: targeted ASR excludes the images whose true label is
the target (4,222 or 4,217 on VGG, 4,264 on DenseNet), untargeted ASR does
not (4,699 and 4,746). A rate on a subset is not a rate on the whole.

The comparison that is valid asks one question of one image set: **of the
model's clean-correct images, how many does each patch cause to be
misclassified (any error)?** That is recomputed from the saved per-image
predictions (`artifacts/transfer/predictions/*.npz`), and it changes the
answer on VGG:

| Receiver, 16x16 | Untargeted patch, any error | Targeted patch, any error on the **same** images | Targeted stronger? |
| --- | --- | --- | --- |
| VGG, airplane | 74.87% (3,518/4,699) | 72.61% (3,412/4,699) | No |
| VGG, automobile | 74.87% (3,518/4,699) | 74.61% (3,506/4,699) | No |
| DenseNet, airplane | 48.29% (2,292/4,746) | 54.64% (2,593/4,746) | Yes |

On VGG the two best targeted patches cause slightly *fewer* errors than the
untargeted patch; on DenseNet the airplane patch causes more. An earlier
version of this page said that for a favourable target the targeted attack
"is the stronger attack by both measures" on both models. That was wrong for
VGG: it relied on "targeted success implies misclassification", which is
true image by image but does not license comparing rates over different
denominators. The claim survives only on DenseNet, and only for airplane.

Note that the best *raw ASR* and the best *gap* are different classes on VGG:
airplane leads on raw ASR (77.43%) while automobile leads on the gap
(+76.55 pp against airplane's +70.13 pp), because airplane's occlusion
control is far higher (7.30% against 0.59%). Quote whichever matches the
claim being made, and say which one it is. The proposal's expected ordering therefore
holds as a statement about averages and fails as a statement about what the
attack can achieve.

A caution on how to make this comparison: compare the **raw ASR**, not the
gap over control, across attack types. The two controls measure different
things — a random patch causes misclassification easily but almost never
produces one specific class — so the targeted gaps are inflated relative to
untargeted ones by construction. On DenseNet at 16x16 the mean targeted gap
(+26.47 pp) and the untargeted gap (+26.51 pp) are nearly identical, which
is a coincidence of two incomparable quantities rather than a finding.

**At 16x16 the outcome depends more on the target class than on the
receiving model.** On DenseNet the gap ranges from +9.4 pp (dog) to +57.3 pp
(airplane), a factor of six. On VGG it ranges from +0.2 pp (dog) to +76.5 pp
(automobile), a factor of over three hundred. Quoting a single averaged
targeted ASR would conceal this entirely.

**The two models rank the target classes similarly.** Airplane, automobile
and truck are the three easiest targets on both; dog and horse are among the
hardest on both. Dog is the single hardest on each. Since the patches were
optimized against neither model, this shared ordering is a property the two
receivers have in common, not an artifact of one architecture.

**Occlusion alone can favour specific classes, so the control is not
decorative.** A random 16x16 patch sends 556 DenseNet images to "bird"
(13.0%) and 350 VGG images (8.3%), while most other targets see near zero.
The raw learned ASR for bird on DenseNet is 40.68%; after subtracting its own
control the gap is +27.7 pp. Roughly a third of that apparent success is the
model's fallback preference under occlusion rather than anything the patch
learned.

## What the numbers do not support

**No mechanism for the class ordering is established.** Vehicle targets
(airplane, automobile, truck) transfer well and animal targets (dog, horse,
cat) transfer poorly, on both receivers. A plausible story is that CIFAR-10's
animal classes sit closer together in representation space, so steering an
image into one specific animal class is harder than steering it into a
visually distinctive vehicle class. **This experiment cannot test that**, and
the one piece of evidence now available argues against the simplest version
of it: per-class clean accuracy, recoverable from the targeted denominators
(see open item 3), does not predict target difficulty. Ship is the
best-classified class on DenseNet yet a poor target; airplane is classified
slightly worse yet the best target. Confirming the story would need a
representation-level analysis or a full clean confusion matrix, neither of
which was run.

One stronger constraint does hold. **The white-box targeted ASR is at or
above 0.9956 for all 10 classes at 16x16** (seven are 1.0000), so at the
source model the classes are indistinguishable in difficulty. The entire
class-dependence therefore arises in transfer: the hard part is not steering
an image to "dog", it is carrying that steering to another architecture.
That narrows what any explanation has to explain, without supplying one. Report the ordering as an observation with a candidate
explanation, not as a finding about class geometry.

**The dog result on VGG is unexplained and may not be real.** +0.21 pp
(17/4261 against a control of 8/4261) is total failure, while the same patch
family reaches +76.55 pp on automobile. Whether this reflects something about
the dog class, about that particular patch's optimization, or about a single
unlucky run cannot be determined from one seed.

**The white-box column is now first-hand.** It was previously carried from
the patch manifest with only two spot checks. On 2026-11-11 all 40
configurations were re-measured locally on the ResNet-18 checkpoint
(`c5eca7fc...`, verified against the manifest) using this repository's own
evaluation interface, and **every one reproduced exactly** -- learned
successes, random-control successes and eligible denominators, 120 figures
in total, no mismatches. Clean accuracy measured 0.9536 (4,768/5,000).

This is worth more than a provenance check. The recorded values were
produced by `evaluation/targeted.py` (Felix Xu's module, used by Yirong Xu's
training script) and re-measured here by `evaluation/metrics.py`, which is a
**separate implementation written independently**. Both define eligibility as
`(clean == labels) & (labels != target)` and both report an empty denominator
as `None` rather than `0.0`. Two independent implementations agreeing to the
image on all 40 configurations is the strongest available evidence that the
targeted ASR definition is applied consistently across the project, and it is
what licenses placing the white-box and transfer columns in one table.

**The split was verified across machines, by rerun rather than by hash.**
These runs were executed on Colab (NumPy 2.4.6) and record a different
`split_file_sha256` than the locally executed white-box untargeted run
(NumPy 2.2.6), because the NumPy version changes the `.npy` bytes inside the
archive. That disagreement is not evidence of a different split: repeating the
*untargeted* VGG transfer run on the local split reproduced the Colab counts
exactly (see `docs/transfer-results.md`), and these targeted runs used the same
Colab split and reproduced the same clean-correct counts (4,746 and 4,699).
Both runs' prediction files carry a portable `split_content_sha256` measured
at run time, and it agrees with every other run in the project
(`ed373bbd...`). Some of the older result JSONs predate that field and were
not backfilled.

**Single seed.** All 40 patches were optimized once, at seed 42, at one fixed
placement. None of the gaps above carries an uncertainty estimate, which is
why the small-size cells can only be called "indistinguishable from the
control" rather than "zero".

## Open items

1. ~~Re-measure the white-box targeted row locally so the transfer loss is
   first-hand across all 40 configurations.~~ Done 2026-11-11: all 40
   reproduced exactly. See "What the numbers do not support" above.
2. Repeat at least the 16x16 row at a second patch seed, to tell the class
   ordering apart from run-to-run variation.
3. ~~If the class ordering is to be discussed in the report, pair it with
   each receiver's clean confusion matrix.~~ Partly done 2026-11-11, and it
   **undercuts** the representation-similarity story rather than supporting
   it. Per-class clean-correct counts are recoverable from the targeted
   denominators at no extra cost (denominator = clean-correct minus
   clean-correct images already labelled as the target), giving for DenseNet
   [482, 482, 471, 455, 475, 444, 483, 476, 494, 484] and for VGG
   [477, 482, 463, 436, 476, 438, 472, 480, 490, 485], both summing exactly
   to their clean-correct totals. Cat and dog are lowest on both, as expected
   for CIFAR-10, but clean accuracy does not predict target difficulty: ship
   has DenseNet's **highest** clean-correct count (494) and only a +17.31 pp
   gap, while airplane at 482 reaches +57.34 pp. Dog is the one class low on
   both. A full confusion matrix (which classes are confused *with* which) is
   still unrun and is what the story actually needs.
