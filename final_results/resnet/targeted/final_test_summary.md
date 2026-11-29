# ResNet targeted final test

Official CIFAR-10 test: 9465/10000 clean correct (94.65%). Evaluated 120 existing patches; no optimization or model selection used test data.

ASR uses clean-correct images whose true class differs from the target.
Each learned patch uses the same size and fixed placement as its original random control.
The learned-versus-random plot shows equal-weight means across ten target classes and three seeds.
CSV rates are percentages; improvement is in percentage points.

Mean test ASR by size (learned / random): 3x3: 0.07% / 0.03%; 5x5: 0.41% / 0.06%; 7x7: 1.54% / 0.13%; 16x16: 99.94% / 2.16%.

The validation comparison uses the same patch identities and metric definitions on a separate 5,000-image split.
The original ignored evaluation reports remain under results/resnet/.

Attack examples use seed 42, a 7x7 learned patch, and the first eligible success and failure in official test order (indices 25 and 0). They illustrate outcomes and are not representative frequencies. Images are reconstructed from the official test images and committed patch tensors; labels and predictions come from saved per-image records. No model inference was rerun when the figure was assembled; subsequent sample-only verification is recorded in `final_results/audit/resnet_attack_examples_verification.json`.

AI assistance: Codex assembled these tables and plots from saved reports. Yirong Xu completed a scoped human review on 2026-11-29 using historical records, Codex-assisted checks, source-code and numerical review, and visual inspection of the relevant content of publication Figures 2, 3, 4, and 9. This review was not an independent reproduction of the experiments or publication figures. The original ResNet result plots were subsequently reconstructed pixel-for-pixel. The review scope and limitations are recorded in `evaluation_manifest.json`; original-figure verification is recorded separately in `final_results/audit/final_results_audit.md`.
