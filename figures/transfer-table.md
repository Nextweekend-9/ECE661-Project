# Transferability of ResNet-18 universal untargeted patches

Every rate is reported with its explicit numerator and denominator. The
denominator is the receiving model's own clean-correct validation images,
recomputed per model as the protocol requires; it is not shared across rows.
The random-patch column is a same-size, same-location occlusion control, not
an attack, so the informative quantity is the gap between the two.

Two summaries of that gap are given. Use the percentage-point gap to
compare sizes WITHIN one model. Use the ratio to control to compare
ACROSS models: the three differ in baseline occlusion sensitivity by a
factor of two to three (visible in the random-ASR column), which the
subtraction does not cancel but the quotient does. The ratio is in turn
unstable at 3x3 and 5x5, where both terms are tens of images.

| Receiving model | Setting | Clean acc. | Size | Location | Learned ASR | Random ASR | Gap | Ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet-18 (source) | white_box_source | 0.9536 (4768/5000) | 3 | (29,29) | 0.0040 (19/4768) | 0.0031 (15/4768) | +0.08 pp | 1.27x |
| ResNet-18 (source) | white_box_source | 0.9536 (4768/5000) | 5 | (27,27) | 0.0157 (75/4768) | 0.0055 (26/4768) | +1.03 pp | 2.88x |
| ResNet-18 (source) | white_box_source | 0.9536 (4768/5000) | 7 | (25,25) | 0.0470 (224/4768) | 0.0101 (48/4768) | +3.69 pp | 4.67x |
| ResNet-18 (source) | white_box_source | 0.9536 (4768/5000) | 16 | (16,16) | 0.8979 (4281/4768) | 0.2007 (957/4768) | +69.71 pp | 4.47x |
| DenseNet-BC | transfer | 0.9492 (4746/5000) | 3 | (29,29) | 0.0082 (39/4746) | 0.0070 (33/4746) | +0.13 pp | 1.18x |
| DenseNet-BC | transfer | 0.9492 (4746/5000) | 5 | (27,27) | 0.0137 (65/4746) | 0.0095 (45/4746) | +0.42 pp | 1.44x |
| DenseNet-BC | transfer | 0.9492 (4746/5000) | 7 | (25,25) | 0.0259 (123/4746) | 0.0141 (67/4746) | +1.18 pp | 1.84x |
| DenseNet-BC | transfer | 0.9492 (4746/5000) | 16 | (16,16) | 0.4829 (2292/4746) | 0.2179 (1034/4746) | +26.51 pp | 2.22x |
| VGG16-BN | transfer | 0.9398 (4699/5000) | 3 | (29,29) | 0.0079 (37/4699) | 0.0068 (32/4699) | +0.11 pp | 1.16x |
| VGG16-BN | transfer | 0.9398 (4699/5000) | 5 | (27,27) | 0.0385 (181/4699) | 0.0153 (72/4699) | +2.32 pp | 2.51x |
| VGG16-BN | transfer | 0.9398 (4699/5000) | 7 | (25,25) | 0.1145 (538/4699) | 0.0215 (101/4699) | +9.30 pp | 5.33x |
| VGG16-BN | transfer | 0.9398 (4699/5000) | 16 | (16,16) | 0.7487 (3518/4699) | 0.2824 (1327/4699) | +46.63 pp | 2.65x |
