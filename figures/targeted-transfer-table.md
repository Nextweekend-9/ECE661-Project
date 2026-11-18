# Targeted transfer of ResNet-18 universal patches (16x16)

Only the 16x16 rows appear here. At 3x3, 5x5 and 7x7 every gap over the
occlusion control is under 2 pp on both receiving models, so those sizes
are reported as ineffective rather than tabulated; the full eighty-row
grid is in `targeted-transfer-table.csv`.

The denominator excludes clean-correct images whose true label already
equals the target, so it differs per target class and is printed with
every rate. `source_white_box_asr` is the value recorded in the patch
manifest by the patches' author, not re-measured here.

| Receiving model | Target | Learned ASR | Random ASR | Gap | White-box ASR |
| --- | --- | --- | --- | --- | --- |
| DenseNet-BC | 0 airplane | 0.5750 (2452/4264) | 0.0016 (7/4264) | +57.34 pp | 1.0000 |
| DenseNet-BC | 1 automobile | 0.5347 (2280/4264) | 0.0035 (15/4264) | +53.12 pp | 0.9998 |
| DenseNet-BC | 2 bird | 0.4068 (1739/4275) | 0.1301 (556/4275) | +27.67 pp | 1.0000 |
| DenseNet-BC | 3 cat | 0.2205 (946/4291) | 0.0303 (130/4291) | +19.02 pp | 1.0000 |
| DenseNet-BC | 4 deer | 0.2255 (963/4271) | 0.0023 (10/4271) | +22.31 pp | 1.0000 |
| DenseNet-BC | 5 dog | 0.0997 (429/4302) | 0.0060 (26/4302) | +9.37 pp | 1.0000 |
| DenseNet-BC | 6 frog | 0.1074 (458/4263) | 0.0054 (23/4263) | +10.20 pp | 0.9998 |
| DenseNet-BC | 7 horse | 0.1119 (478/4270) | 0.0009 (4/4270) | +11.10 pp | 1.0000 |
| DenseNet-BC | 8 ship | 0.1839 (782/4252) | 0.0108 (46/4252) | +17.31 pp | 0.9956 |
| DenseNet-BC | 9 truck | 0.4237 (1806/4262) | 0.0509 (217/4262) | +37.28 pp | 1.0000 |
| VGG16-BN | 0 airplane | 0.7743 (3269/4222) | 0.0730 (308/4222) | +70.13 pp | 1.0000 |
| VGG16-BN | 1 automobile | 0.7714 (3253/4217) | 0.0059 (25/4217) | +76.55 pp | 0.9998 |
| VGG16-BN | 2 bird | 0.5316 (2252/4236) | 0.0826 (350/4236) | +44.90 pp | 1.0000 |
| VGG16-BN | 3 cat | 0.1931 (823/4263) | 0.0167 (71/4263) | +17.64 pp | 1.0000 |
| VGG16-BN | 4 deer | 0.3900 (1647/4223) | 0.0137 (58/4223) | +37.63 pp | 1.0000 |
| VGG16-BN | 5 dog | 0.0040 (17/4261) | 0.0019 (8/4261) | +0.21 pp | 1.0000 |
| VGG16-BN | 6 frog | 0.1954 (826/4227) | 0.0135 (57/4227) | +18.19 pp | 0.9998 |
| VGG16-BN | 7 horse | 0.0846 (357/4219) | 0.0135 (57/4219) | +7.11 pp | 1.0000 |
| VGG16-BN | 8 ship | 0.1620 (682/4209) | 0.0005 (2/4209) | +16.16 pp | 0.9956 |
| VGG16-BN | 9 truck | 0.6087 (2565/4214) | 0.0928 (391/4214) | +51.59 pp | 1.0000 |
