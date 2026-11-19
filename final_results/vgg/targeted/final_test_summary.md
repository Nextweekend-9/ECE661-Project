# VGG targeted final test

Official test: 9293/10000 clean correct (92.93%). Evaluated 44 patches, with no optimization on test data.

Mean ASR across the ten target-class means by size: 3x3: 0.13% (class sample SD 0.16 pp), 5x5: 1.07% (class sample SD 1.95 pp), 7x7: 6.57% (class sample SD 11.40 pp), 16x16: 99.99% (class sample SD 0.01 pp).

Highest class/size mean: airplane 16x16 (100.00%); lowest: deer 3x3 (0.00%). Larger patches cover more pixels, which may increase attack capacity, but these observations do not establish causation.

Repeated seed results: airplane 7x7: 1.94% mean, 0.44 pp sample SD (n=3); airplane 16x16: 100.00% mean, 0.00 pp sample SD (n=3). Other configurations have one seed and no estimable seed SD.

Matched test minus validation ASR averages -0.04 pp across 44 configurations; range -0.43 to +0.61 pp. Both splits are independent and use the same eligible-image definition.

Examples show the first eligible success and failure in the fixed predeclared case order; they are illustrative, not representative frequencies. Digital fixed-corner evaluation on one classifier and incomplete seed coverage limit generalization. The seed-averaged class plot uses sample SD across class means, not uncertainty across seeds.

AI assistance: Codex generated the evaluation script and analysis; human verification is pending.
