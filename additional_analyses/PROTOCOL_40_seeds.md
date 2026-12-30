# Synthetic MLP update counts: confirmation run (written before any fit, 2026-12-30)
Question: does smoothing change the number of updates to the noisy-validation threshold?
- Fixed: data bank, model, optimizer, 400-update budget, checks every 4 updates, beta per condition, three-check rule, thresholds from calibration seeds 3200-3203 (Section 6.3 of the paper). No re-tuning.
- New evaluation seeds: 5000-5039 (40 per condition), arms MSE, + Smooth, + Both; none used before. No seeds are added after looking.
- Primary: paired difference (+ Smooth minus MSE) in min(U, 400), mean with 95% paired t interval, for each of 8 conditions; Holm adjustment over the 8 p values.
- Secondary: runs reaching the threshold; + Both minus MSE; clean RMSE at update 93 for MSE, filtered MSE and + Smooth.
- All 8 conditions are reported whatever the outcome.
