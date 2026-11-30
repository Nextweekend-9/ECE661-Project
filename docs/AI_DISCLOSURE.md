# AI assistance disclosure

This record supports the mandatory AI-use section of the course Final Report. It
describes documented assistance rather than independent reproduction. For Yirong
Xu's work throughout the project, the only generative AI tools used were OpenAI
ChatGPT and VS Code Codex; specific historical model versions were not
consistently recorded.
Project members remain responsible for reviewing their contributions and the
final report's content and claims.

## Documented assistance

- Implementation and code review: Codex assisted Yirong Xu with implementing,
  modifying, debugging, and reviewing the ResNet-18 baseline, shared patch
  interface, untargeted optimization, targeted experiment entry points,
  multi-seed experiments, artifact export, and final-test evaluation scripts.
  It also checked cross-branch compatibility, checkpoints, data splits, and
  integration risks. Felix Xu provided the core targeted implementation, and
  Han Tang provided the shared evaluation interface. Separately, Codex revised
  portions of the VGG targeted final-test and matched random-control evaluation
  scripts, consolidation and audit scripts, figure-generation and
  example-verification scripts, and associated numerical and unit tests.
  Claude Code (Anthropic) assisted Han Tang with implementing and reviewing
  the DenseNet-BC baseline, the shared evaluation interface, and the transfer,
  placement, and final-test evaluation scripts.
- Evaluation and analysis: ChatGPT and Codex assisted with ResNet experiment
  design, configurations, and result discussion. Codex assisted with running
  the baseline, untargeted, targeted, seeds 42/43/44 repeat experiments, and
  final tests. Assistance also covered final-test result organization and the
  calculation, checking, and interpretation of counts, denominators, ASR,
  learned/random comparisons, gaps, aggregation, input hashes, plots, findings,
  and limitations. For Han Tang, Claude Code assisted with the Colab runs,
  validation reproduction gates, and the analysis of transfer and placement
  results across seeds.
- Communication and visualization: Codex assisted with organizing CSV and JSON
  records, plots, example figures, handoff documents, Git and PR descriptions,
  and team communication. ChatGPT assisted with project discussion, Final
  Report planning, review of experimental conclusions, human verification
  guidance, and drafting Codex prompts. AI assistance also covered portions of
  the analysis, repository documentation, summaries, audit records, captions,
  publication plots, and visualizations based on existing results and verified
  source images. For Han Tang, Claude Code assisted with the transfer and
  placement result figures and result documents.
- Automated validation: Codex assisted with writing and running CPU and CUDA
  tests, smoke tests, checkpoint and artifact hash checks, metric and aggregate
  consistency checks, source-integrity comparisons, and recorded numerical
  audits. During Final Report preparation, Codex-assisted checks used
  sample-only inference for the two original ResNet attack-example figures and
  pixel-for-pixel reconstructions for the five original ResNet statistical
  plots. The audit records state the methods, results, and limitations.
  For Han Tang, Claude Code assisted with unit tests for the evaluation,
  transfer, placement, and plotting scripts.

For the ResNet work, Yirong Xu participated in and approved the experimental
design, configurations, classifier choice, dataset split isolation, multi-seed
repeats, and use of shared team interfaces. Yirong independently checked the
shared patch's CPU/CUDA replacement and gradient behavior and completed scoped
human reviews of the ResNet untargeted and targeted final tests, covering
experiment provenance, key source code, metrics, data, publication figures,
and written conclusions. These human reviews are distinct from AI-assisted
automated checks and do not constitute full independent reproduction. The
Final Report review did not retrain models, rerun the full final tests, or
independently redraw the publication figures.

Han Tang ran the DenseNet, transfer, and placement experiments on Google
Colab and reviewed their final-test results and publication figures 5 to 9;
specific Claude model versions were not consistently recorded. This review
does not constitute full independent reproduction.

Felix Xu conducted the VGG baseline and targeted patch experiments and
reviewed the experimental protocol, all 44 final-test evaluations, 464
consolidated test records, and 36 statistical summaries. Felix also reviewed
the numerical audit, verification limitations, and the visual appearance,
scientific meaning, and captions of publication Figures 1–10. These reviews
were based on AI-assisted code review, numerical verification, automated
test evidence, and human confirmation, rather than full independent
reproduction or line-by-line code review.
