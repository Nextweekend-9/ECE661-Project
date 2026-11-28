# Publication figures

Felix Xu completed visual review of Figures 1-9 on 2026-11-27 and Figure 10 on 2026-11-27. The ledger records the distinct scopes and exact PDF and PNG hashes. Felix Xu also reviewed the scientific meaning and captions of Figures 1-10. This review used AI-assisted code review, numerical verification and automated test evidence; it was not an independent rerun of all experiments or line-by-line code review. Original figure limitations and teammate verification remain as recorded in the audit.

These are the preferred figures for the final report. Figure 10 contains the verified VGG targeted original examples only; ResNet examples are excluded because their original classifier checkpoint is unavailable.

Figures use white backgrounds, DejaVu Sans and consistent accessible colors. Sources, original and metadata-revision hashes, metrics and captions are in `figure_manifest.json` and `figure_captions.md`. Figure 9 requires the local original VGG validation summary files listed in its manifest. ASR is percent; gap is percentage points. Class SD and seed variability are distinct; VGG targeted seed coverage is incomplete. Different attack types and receiver models use different eligible image sets.

Run `python -m scripts.plot_publication_figures` or `python -m scripts.plot_figure10` to check and preserve reviewed outputs. New or changed figures require a new review. AI assistance is documented in `../../docs/AI_DISCLOSURE.md`.
