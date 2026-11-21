# Untargeted transferability table (official test split)

Learned ASR / gap over random control, seed mean over ResNet patch seeds 42, 43, 44 (gap min .. max) / ratio of means. ResNet-18 is the white-box source, from `final_results/resnet/untargeted`.

| Size | ResNet-18 (white-box) | DenseNet-BC | VGG16-BN |
| ---: | ---: | ---: | ---: |
| 3x3 | 0.42% / +0.18 (+0.11 .. +0.21) / 1.71x | 0.63% / +0.18 (+0.11 .. +0.23) / 1.40x | 0.74% / +0.28 (+0.22 .. +0.34) / 1.61x |
| 5x5 | 1.43% / +0.91 (+0.86 .. +0.97) / 2.74x | 1.30% / +0.35 (+0.27 .. +0.46) / 1.37x | 2.23% / +1.27 (+0.63 .. +2.32) / 2.33x |
| 7x7 | 4.49% / +3.35 (+3.04 .. +3.56) / 3.93x | 2.54% / +0.94 (+0.73 .. +1.11) / 1.59x | 6.64% / +4.77 (+0.65 .. +8.90) / 3.54x |
| 16x16 | 89.93% / +70.52 (+68.75 .. +72.82) / 4.63x | 51.59% / +29.75 (+25.93 .. +32.85) / 2.36x | 67.46% / +39.68 (+26.37 .. +47.19) / 2.43x |
