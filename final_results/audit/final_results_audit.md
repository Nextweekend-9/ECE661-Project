# Final-test audit

Felix Xu completed visual review of publication Figures 1-9 on 2026-11-27 and Figure 10 on 2026-11-27; scopes and file hashes are in the visual review ledger. Felix Xu also confirmed a separate responsible review of audit conclusions and limitations and the scientific meaning and captions of Figures 1-10, based on AI-assisted code review, numerical checks and automated test evidence. This is not an independent rerun of all experiments or a line-by-line code review. Subsequent ResNet sample-only verification is recorded below; the earlier audit JSON and Figure 10 evidence retain their audit-time statuses.

Existing figures: 21; PASS 14, FAIL 1, NOT VERIFIED 6.

## Original figures

| Status | Original figure | Evidence or limitation |
| --- | --- | --- |
| PASS | `final_results/resnet/untargeted/learned_vs_random_asr.png` | Count-derived data and original plot pixels reproduced; see `resnet_result_plots_verification.json`. |
| PASS | `final_results/resnet/untargeted/untargeted_attack_examples.png` | Original classifier sample-only inference and first eligible example selection agree with the saved records; see `resnet_attack_examples_verification.json`. |
| PASS | `final_results/resnet/untargeted/validation_vs_test.png` | Matched validation/test counts and original plot pixels reproduced; see `resnet_result_plots_verification.json`. |
| PASS | `final_results/resnet/targeted/learned_vs_random_asr.png` | Count-derived data and original plot pixels reproduced; see `resnet_result_plots_verification.json`. |
| PASS | `final_results/resnet/targeted/targeted_asr_heatmap.png` | Count-derived data and original plot pixels reproduced; see `resnet_result_plots_verification.json`. |
| PASS | `final_results/resnet/targeted/targeted_attack_examples.png` | Original classifier sample-only inference and first eligible example selection agree with the saved records; see `resnet_attack_examples_verification.json`. |
| PASS | `final_results/resnet/targeted/validation_vs_test.png` | Matched validation/test counts and original plot pixels reproduced; see `resnet_result_plots_verification.json`. |
| PASS | `final_results/vgg/targeted/learned_vs_random_asr.png` | Count-derived data and plot pixels reproduced. |
| PASS | `final_results/vgg/targeted/random_asr_heatmap.png` | Count-derived data and plot pixels reproduced. |
| PASS | `final_results/vgg/targeted/targeted_asr_heatmap.png` | Count-derived data and plot pixels reproduced. |
| PASS | `final_results/vgg/targeted/targeted_asr_vs_patch_size.png` | Count-derived data and plot pixels reproduced. |
| PASS | `final_results/vgg/targeted/targeted_attack_examples.png` | Original classifier sample-only inference and recorded logits were checked against the original figure; see attack_examples_verification.json. |
| PASS | `final_results/vgg/targeted/targeted_gap_heatmap.png` | Count-derived data and plot pixels reproduced. |
| PASS | `final_results/vgg/targeted/validation_vs_test.png` | Count-derived data and plot pixels reproduced. |
| NOT VERIFIED | `final_results/transfer/untargeted/asr_vs_patch_size.png` | Current source redraw differs in raster dimensions or pixels; plotted data were checked from counts but the original raster cannot be established as identical. |
| NOT VERIFIED | `final_results/transfer/untargeted/validation_vs_test.png` | Current source redraw differs in raster dimensions or pixels; plotted data were checked from counts but the original raster cannot be established as identical. |
| NOT VERIFIED | `final_results/transfer/targeted/targeted_16x16_by_seed.png` | Current source redraw differs in raster dimensions or pixels; plotted data were checked from counts but the original raster cannot be established as identical. |
| FAIL | `final_results/transfer/targeted/targeted_gap_heatmap.png` | The historical color mapping clips four negative seed-mean gaps to zero; one-decimal cell labels also display these values as 0.0. |
| NOT VERIFIED | `final_results/transfer/targeted/validation_vs_test.png` | Current source redraw differs in raster dimensions or pixels; plotted data were checked from counts but the original raster cannot be established as identical. |
| NOT VERIFIED | `final_results/placement/fixed_vs_random.png` | Current source redraw differs in raster dimensions or pixels; plotted data were checked from counts but the original raster cannot be established as identical. |
| NOT VERIFIED | `final_results/placement/validation_vs_test.png` | Current source redraw differs in raster dimensions or pixels; plotted data were checked from counts but the original raster cannot be established as identical. |

ResNet owner update (2026-11-29): Yirong Xu completed scoped human reviews of both final-test attacks, recorded in `final_results/resnet/untargeted/evaluation_manifest.json` and `final_results/resnet/targeted/evaluation_manifest.json`. The locally available baseline checkpoint at `results/resnet/full-20261106-seed42-100ep/full/best.pt` matches the recorded SHA-256 `c5eca7fc0abeb52861e5a15ccc1fba1a09ea359f4854bb599e05b79885030125`. Subsequent CPU sample-only inference and saved-record selection checks passed for both ResNet example figures; see `resnet_attack_examples_verification.json`. All five original ResNet result plots were subsequently redrawn in memory from count-checked results and matched the hash-verified original PNGs pixel-for-pixel; see `resnet_result_plots_verification.json` and `scripts/verify_resnet_result_plots.py`. The earlier checkpoint-unavailable findings in `audit_results.json` and `attack_examples_verification.json` describe the audit-time state and are retained because the latter is a hashed input to publication Figure 10. No full final-test inference or publication-figure redraw was performed.

- PASS: SHA-256 task-start comparison: 120 protected files unchanged.

- PASS: Figure 10 task snapshot comparison: 138 original, consolidated and Figure 1-9 PDF/PNG files unchanged; per-file hashes are in `figure10_task_integrity.json`. This records the task-time comparison.

- PASS: Figure 10 task automated tests: 37 passed and 0 failed with `python -m pytest -p no:cacheprovider tests/test_audit_final_results.py tests/test_publication_figures.py tests/test_attack_examples_figure10.py -q`. This records the task-time test run.

## Data and conclusions

- PASS: all six consolidated input hashes and deterministic consolidated files match current inputs; 576 transfer and placement split/configuration prediction records reproduce their integer counts. The `30` per-run JSON files match `576` CSV rows.
- PASS: matched validation/test comparison rows and available white-box validation-source counts checked: `{'transfer_untargeted': 24, 'transfer_targeted': 240, 'placement': 24, 'resnet_untargeted': 12, 'resnet_targeted': 120, 'vgg_targeted': 44, 'whitebox_validation_sources_verified': 176}`.
- PASS: 108 report values agree to their displayed precision; mismatches: 0.
- FAIL: the old targeted-transfer heatmap maps four small negative mean gaps to the zero end of a nonnegative color scale. Values are listed in `audit_results.json`.
- PASS: displayed true labels and patch pixel centers were checked against available official labels and hash-verified patch tensors. See `example_component_checks` for per-example statuses and RGB tolerances.
- PASS: `final_results/resnet/untargeted/untargeted_attack_examples.png` predictions: Original classifier sample-only inference and saved-record selection of the first eligible success and failure passed; see `resnet_attack_examples_verification.json`.
- PASS: `final_results/resnet/targeted/targeted_attack_examples.png` predictions: Original classifier sample-only inference and saved-record selection of the first eligible success and failure passed; see `resnet_attack_examples_verification.json`.
- PASS: all five original ResNet result plots: 12 untargeted and 120 targeted test configurations and their matched validation reports agree with the saved integer counts and patch identities; in-memory reconstructions match every original RGBA pixel. See `resnet_result_plots_verification.json`.
- PASS: `final_results/vgg/targeted/targeted_attack_examples.png` predictions: Original classifier sample-only inference and recorded logits were checked against the original figure; see attack_examples_verification.json.
- Sample-only evidence is in `attack_examples_verification.json` for VGG and `resnet_attack_examples_verification.json` for ResNet; no full-test inference was performed.
- The earlier audit found a stale single-seed final-test statement. `docs/results-summary.md` now distinguishes historical validation and the three-seed final test; the earlier finding is retained in the JSON history.
- The earlier audit found historical validation prose describing targeted attacks as harder on average than untargeted attacks; the updated summary distinguishes the metrics. Those raw ASRs have different success conditions and eligible sets; the text also discusses a separate same-image any-error comparison, which must not be confused with the raw-ASR claim.
- PASS: the aggregate size trend, matched controls and 16x16 untargeted source/receiver ordering in the final-test summaries agree with count-derived data. These observations do not imply monotonicity in every target or a causal mechanism.
- PASS: VGG 7x7 untargeted-transfer per-seed gaps are [8.899171419347896, 4.756268158829227, 0.6456472613795332]; the seed dependence described in the final-test report is visible in the data.
- PASS: placement seed-gap spreads by size, arm and position are recorded as `{'7_fixed_bottom_right_fixed_bottom_right': 3.280254777070063, '7_fixed_bottom_right_held_out_top_left': 0.9660297239915079, '7_random_bottom_right_training_region_fixed_bottom_right': 0.6050955414012742, '7_random_bottom_right_training_region_held_out_top_left': 4.479830148619957, '16_fixed_bottom_right_fixed_bottom_right': 5.297239915074314, '16_fixed_bottom_right_held_out_top_left': 28.067940552016978, '16_random_bottom_right_training_region_fixed_bottom_right': 4.171974522292999, '16_random_bottom_right_training_region_held_out_top_left': 3.5138004246284424}`. Three observed seeds describe variability, not a significance test.
- PASS: paired test-minus-validation gap statistics, in pp, are `{'transfer_untargeted': {'count': 24, 'mean': -0.19168154166666668, 'min': -1.307034, 'max': 0.559112}, 'transfer_targeted': {'count': 240, 'mean': -0.027804816666666666, 'min': -1.493048, 'max': 1.671411}, 'placement': {'count': 24, 'mean': -0.5638355833333334, 'min': -2.253792, 'max': 0.816537}}`. This is agreement within the observed configurations, not proof of equivalence.
- PASS: receiver clean-correct mask overlap on the official test set is `{'densenet_clean_correct': 9420, 'vgg_clean_correct': 9293, 'both_clean_correct': 9061, 'densenet_only': 359, 'vgg_only': 232}`; the receiver subsets are not identical. Targeted and untargeted ASR also use different success criteria and denominators. Digital one-model placement experiments do not establish physical robustness.
- Class SD, seed SD and seed ranges are distinct. VGG targeted has repeated seeds only for airplane at 7x7 and 16x16; no full-size three-seed uncertainty is justified.

AI assistance is documented in `docs/AI_DISCLOSURE.md`.
