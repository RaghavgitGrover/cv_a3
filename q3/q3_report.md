# Q3 Report: Learning on Point Clouds

## 3.1 Losses and Metrics

### Plots
1. Training loss curve
2. Validation loss curve
3. Training accuracy curve
4. Validation accuracy curve

You can plot all in one image as save as losses.png or make multiple images if you want to show losses/accuracies separately.

### Final Classification Metrics
- Test loss: 0.6597
- Test accuracy: 88.55%

## 3.2 Permutation Invariance

- Original accuracy: 88.88%
- Permuted accuracy (after random shuffle of input points): 88.88%

Report the percentage of test samples for which the predicted class changes after permutation: 0.0%

Is the result what you expect?
Yes, this is completely expected. PointNet uses a symmetric function (max pooling) to aggregate point-wise features into a global feature vector. Since max pooling is invariant to the input order, permuting the input points does not change the resulting global feature vector passed to the classification head. Therefore, the network's predictions remain identical regardless of the permutation.

## 3.3 Critical Point Analysis and Robustness

### Visualizations (5 test samples)
For each sample, provide side-by-side view:
- Left: full point cloud
- Right: critical points highlighted over faint full cloud

Save either as **critical_points.png** or individual images for each sample.

### Robustness Experiment (critical-points-only input)
- Accuracy on original subset: 88.55%
- Accuracy on sparse critical-points-only subset: 86.56%

Does the accuracy drop? Briefly explain why based on the network’s architecture.
The accuracy drops very slightly (by roughly 1.98%). This minor drop is expected and highlights the robustness of PointNet. The network uses a max-pooling layer to extract a global feature vector from all the individual point features. This global vector is essentially determined entirely by a subset of "critical points" that yield the maximum activation values. Since the non-critical points don't dictate the max values, the global shape representation remains overwhelmingly intact even when they are removed. The very slight drop may be due to how batch normalization processes the variable sizes or zero-padded input versus the full batch statistics, but fundamentally the architecture inherently robustifies against missing non-critical points.
