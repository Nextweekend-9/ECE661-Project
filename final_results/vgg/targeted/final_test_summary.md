# VGG targeted final test

Official test: 9293/10000 clean correct (92.93%). Evaluated 44 patches, with no optimization on test data.

Mean ASR across the ten target-class means by size: 3x3: 0.13% (class sample SD 0.16 pp), 5x5: 1.07% (class sample SD 1.95 pp), 7x7: 6.57% (class sample SD 11.40 pp), 16x16: 99.99% (class sample SD 0.01 pp).

Highest class/size mean: airplane 16x16 (100.00%); lowest: deer 3x3 (0.00%). Larger patches cover more pixels, which may increase attack capacity, but these observations do not establish causation.

Repeated seed results: airplane 7x7: 1.94% mean, 0.44 pp sample SD (n=3); airplane 16x16: 100.00% mean, 0.00 pp sample SD (n=3). Other configurations have one seed and no estimable seed SD.

Matched test minus validation ASR averages -0.04 pp across 44 configurations; range -0.43 to +0.61 pp. Both splits are independent and use the same eligible-image definition.

Examples show the first eligible success and failure in the fixed predeclared case order; they are illustrative, not representative frequencies. Digital fixed-corner evaluation on one classifier and incomplete seed coverage limit generalization. The seed-averaged class plot uses sample SD across class means, not uncertainty across seeds.

Owner review: Felix Xu confirmed review of VGG data isolation, experimental configuration, classifier freezing, patch optimization, targeted ASR, random controls, all 44 evaluations, and statistical methods. The review was recorded on 2026-11-27 and was based on AI-assisted code review, numerical verification, automated test evidence, and owner confirmation. It was not an independent rerun of every experiment or a line-by-line code review. See [AI disclosure](../../../docs/AI_DISCLOSURE.md).

Random controls are the original stored initial patches, evaluated without reoptimization. Random ASR is 3x3: 0.06% (class sample SD 0.05 pp), 5x5: 0.13% (class sample SD 0.08 pp), 7x7: 0.21% (class sample SD 0.15 pp), 16x16: 2.83% (class sample SD 3.47 pp). Learned minus random gaps are 3x3: +0.06 pp, 5x5: +0.94 pp, 7x7: +6.36 pp, 16x16: +97.16 pp. Each class is averaged over its available seeds first, then the ten classes receive equal weight. Class SD is across the ten seed-averaged class values; it is not seed SD.

Random control repeated seeds: airplane 7x7: 0.29% mean, 0.07 pp seed sample SD (n=3); airplane 16x16: 4.24% mean, 2.75 pp seed sample SD (n=3). Other configurations have one seed and no estimable seed SD.

Automated verification: 122 focused CPU tests passed. A 64-image integration check and all 44 full test evaluations completed. The original learned counts and eligible denominators matched each case; an independent audit recalculated all CSV rates and gaps, validation control counts, class/size aggregates, seed sample SDs, and the three new plot pixel arrays. Owner review was pending at the time of this automated verification; the subsequent completed review is described above.
