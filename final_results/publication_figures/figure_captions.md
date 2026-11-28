# Candidate figure captions

**Figure 1.** ResNet-18 untargeted white-box learned and matched random ASR on the official test set. Points are means of seeds 42, 43 and 44; bands show the seed minimum to maximum.

**Figure 2.** Targeted white-box learned and matched random ASR. Each target is averaged over its available seeds, then the ten target means are equally weighted. VGG has three seeds only for airplane at 7x7 and 16x16. No error bars are shown.

**Figure 3.** Targeted white-box learned ASR by target and patch size. Each cell averages the available seeds for that class and size; the common color scale is 0 to 100%.

**Figure 4.** Targeted white-box learned minus random gap by target and patch size. Cells are means over available seeds; the common diverging scale is -100 to +100 percentage points.

**Figure 5.** Untargeted learned and random ASR for the ResNet source and the two receivers. Points are seed means; shaded bands show the seed minimum to maximum. Each receiver uses its own clean-correct test images.

**Figure 6.** Targeted learned and random ASR for the ResNet source and the two receivers. Each point gives equal weight to the ten target-class seed means. No uncertainty bars are shown; receiver-specific eligible subsets differ.

**Figure 7.** Targeted transfer learned minus random gap by receiving model, target, and patch size. Cells average seeds 42, 43 and 44. The diverging scale is -100 to +100 percentage points, shared with the white-box gap heatmap.

**Figure 8.** DenseNet placement extension. Bars give the seed-mean learned minus shared-control gap for each training arm and test position; lines span the seed minimum to maximum and markers show the three individual seeds. The random arm trains in the bottom-right square and held-out evaluation uses the top-left block.

**Figure 9.** Matched validation and test configurations. Left panels show learned ASR; right panels show learned minus random gap. ResNet white-box validation controls come from the original validation artifacts. Each marker represents one configuration, not an independent test image.

**Figure 10.** Verified original VGG16-BN targeted examples on the official CIFAR-10 test set: index 342 is the original successful example and index 0 is the original failed example. Both use the seed-42 3x3 patch at the bottom-right corner, with airplane as the target. Original images and patch pixel values are unchanged. ResNet examples are excluded because their original classifier checkpoint is unavailable. These examples are illustrative, not representative frequencies.
