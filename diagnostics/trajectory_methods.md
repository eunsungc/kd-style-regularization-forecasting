# Forecast-origin uncertainty and trajectory diagnostics

The uncertainty estimates answer different questions. The PM10 origin intervals hold the 16 trained model pairs fixed and vary the test origins. The synthetic seed interval holds the test bank fixed and varies the five fitted seed pairs. These are exploratory, pointwise estimates.

## PM10 at 93 updates

For each of the 5,213 consecutive test origins, retain its four forecast outputs, both models and all 16 paired initialization seeds. For each bootstrap replicate, draw overlapping moving blocks uniformly, with replacement, from all starts of complete blocks in the original order. Concatenate blocks and truncate the final block to 5,213 observations. The same sampled indices apply to every seed and model. Recompute each seed-specific RMSE across sampled origins and four leads, subtract the matched MSE model's RMSE from the smoothness model's, and average across seeds. The 2.5 and 97.5 percentiles of 5,000 replicates give each interval. The block lengths below are counts of forecast origins. Block lengths were examined as a sensitivity analysis. Intervals condition on the trained models.

| Leads | Smooth − MSE | Block 12 | Block 24 | Block 48 | Block 96 |
|---|---:|---:|---:|---:|---:|
| 4–7 | −0.572 | [−0.944, −0.158] | [−0.996, −0.126] | [−1.009, −0.072] | [−1.052, −0.027] |
| 8–11 | −1.072 | [−1.405, −0.754] | [−1.460, −0.711] | [−1.505, −0.657] | [−1.588, −0.588] |

Relative RMSE skill is 1 − mean model RMSE / baseline RMSE. Against persistence, MSE/smoothness skill is −1.87%/+1.67% at leads 4–7 and +1.43%/+7.11% at leads 8–11. Against ridge, the corresponding values are −10.55%/−6.71% and −2.57%/+3.34%. Against OLS, they are +16.04%/+18.96% and +18.26%/+22.97%.

## Large increments

Each four-output trajectory provides three signed adjacent increments. For the primary descriptive analysis, pool absolute increments across the three positions in the training targets and use their empirical 90th percentile (linear quantile interpolation). For PM10 use the 15,684 observed training targets. For the simulation use the clean analytical trajectories for the 1,024 training cases at the specified lead range. This use of clean truth is confined to post-training diagnostics. Retain every test increment at or above the training cutoff, including ties. First-difference MAE is mean |predicted signed increment − target signed increment| over qualifying increments and then across seeds. Report the equivalent mean absolute predicted increment and mean absolute target increment to describe amplitude.

For peak timing, define a separate training cutoff from the distribution of the largest absolute increment within each trajectory (90th percentile). Select test trajectories whose largest absolute increment meets that cutoff. Require a unique target peak among the three possible positions. For tied predicted peaks, award fractional credit (1 divided by the number tied) if the observed peak is one of them. Average over selected trajectories and seeds. Thus this measure reflects agreement on one of three adjacent-change positions, not continuous timing accuracy.

| Dataset, leads | Training increment cutoff | Test changes | Mean absolute change, target / MSE / smooth | Change MAE, MSE / smooth | Peak timing agreement, MSE / smooth |
|---|---:|---:|---|---|---|
| PM10, 4–7 | 12 | 1,167 of 15,639 | 20.462 / 3.712 / 1.833 | 20.053 / 20.394 | 33.2% / 33.3% (394 unique peaks) |
| PM10, 8–11 | 12 | 1,167 of 15,639 | 20.462 / 3.825 / 1.761 | 20.290 / 20.436 | 33.5% / 33.4% (394 unique peaks) |
| Synthetic noise 0.5, 4–7 | 0.568791 | 238 of 3,072 | 0.677 / 0.630 / 0.599 | 0.221 / 0.200 | 36.6% / 35.6% (87 unique peaks) |
| Synthetic noise 0.5, 8–11 | 0.512501 | 280 of 3,072 | 0.634 / 0.617 / 0.353 | 0.215 / 0.287 | 52.0% / 42.7% (90 unique peaks) |

The corresponding PM10 peak cutoff was 19. Of 400 qualifying test windows, 394 had a unique observed peak. PM10 timing was similar across methods and both predicted substantially smaller increments than observed for large changes. PM10 windows overlap, so large-change counts refer to adjacent within-window increments and can include repeated physical transitions. The synthetic peak cutoffs were 0.621473 and 0.558858. The training-defined and test-defined analyses are available separately in the summary JSON as train_defined_trajectory and trajectory. Test-defined results are sensitivity checks. The synthetic best-checkpoint analysis uses the submitted validation-selected checkpoints, independently of the equal-update comparisons.

## Heavy label noise in the simulation

For leads 8–11 and noise ratio 0.5, mean clean test RMSE was 0.23540 with MSE and 0.24081 with smoothness. The mean paired difference was +0.00542. The central 95% percentile interval obtained by enumerating all 5⁵ ordered bootstrap resamples of five seed pairs was [−0.00136, +0.01480]. An interval that instead resamples the 1,024 independent test trajectories 5,000 times with all five fitted seeds held fixed was [+0.00068, +0.01017]. The latter is conditional on these fits. Across all 3,072 increments, adjacent-change MAE decreased from 0.196 to 0.150. For the large-increment subset, it increased from 0.215 to 0.287. This supports local attenuation of sharp changes while the mean clean-RMSE difference remains uncertain across fitted seeds.

For leads 4–7 at the same noise ratio, mean clean RMSE decreased from 0.24494 to 0.23868 (difference −0.00626, paired-seed 95% interval [−0.00726, −0.00487]). Large-increment MAE decreased from 0.221 to 0.200.

**Supplementary figure caption.** Shape of high-noise synthetic forecasts at leads 8–11, using the original noisy-validation-selected checkpoints for five paired seeds. (a) Clean analytical truth, noisy labels and seed-mean predictions for one test trajectory. From cases whose largest absolute clean increment was at or above the 90th percentile of training peaks, we selected the median test peak by size, independently of the predictions (zero-based test index 420). (b) Mean absolute error of the predicted adjacent change over all 3,072 test increments and the 280 at or above the training absolute-increment cutoff of 0.512501.

## Verification

All individual evaluations were reconstructed from the stored test predictions and checked against the existing seed-specific metrics. An independent float64 residual sum verified each RMSE. For each block length, one resample was independently reconstructed by explicit origin indexing and matched the cumulative-sum algorithm to within 1e−9. Persistence, OLS and ridge were recomputed on the identical held-out rows. No model weights or selection thresholds were refitted.
