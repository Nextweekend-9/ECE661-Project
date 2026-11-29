# ResNet untargeted final test

Official CIFAR-10 test: 9465/10000 clean correct (94.65%). Evaluated 12 existing patches; no optimization or model selection used test data.

ASR uses clean-correct images.
Each learned patch uses the same size and fixed placement as its original random control.
The learned-versus-random plot shows equal-weight means across three seeds.
CSV rates are percentages; improvement is in percentage points.

Mean test ASR by size (learned / random): 3x3: 0.42% / 0.25%; 5x5: 1.43% / 0.52%; 7x7: 4.49% / 1.14%; 16x16: 89.93% / 19.40%.

The validation comparison uses the same patch identities and metric definitions on a separate 5,000-image split.
The original ignored evaluation reports remain under results/resnet/.
The source test report's validation_verified field is false because that CLI sets it only for validation mode. The test CLI required the full validation report as a gate; the matching report and patch identities were checked during packaging.

Attack examples use seed 42, a 7x7 learned patch, and the first eligible success and failure in official test order (indices 25 and 0). They illustrate outcomes and are not representative frequencies. Images are reconstructed from the official test images and committed patch tensors; labels and predictions come from saved per-image records. No model inference was rerun when the figure was assembled; subsequent sample-only verification is recorded in `final_results/audit/resnet_attack_examples_verification.json`.

AI assistance: Codex assembled these tables and plots from saved reports. Yirong Xu completed a scoped human review on 2026-11-29 using historical records, Codex-assisted checks, source-code and numerical review, and visual inspection of the relevant content of publication Figures 1 and 9. This review was not an independent reproduction of the experiments or publication figures. The original ResNet result plots were subsequently reconstructed pixel-for-pixel. The review scope and limitations are recorded in `evaluation_manifest.json`; original-figure verification is recorded separately in `final_results/audit/final_results_audit.md`.
