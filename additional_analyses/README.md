# Additional analyses

Run from the repository root with NumPy and SciPy:

```sh
python3 additional_analyses/code/additional_tables.py
```

The script recomputes the update counts in Tables 8 and 9, the update contrasts in Table 10, Tables 14, 15 and 20, and the PM10 filter and directional-accuracy results in Sections 8.4 and 8.6. `additional_analyses/tables/additional_tables.txt` holds the expected output. Table 16 lists the pilot scores in `data/pm10_pilot_and_baselines.json`.

- `data/synthetic_mlp_histories.json`: validation RMSE every four updates and clean test RMSE for 160 evaluation fits (seeds 3000–3004) and 32 MSE calibration fits (seeds 3200–3203). These are CPU reruns of the original fits. The manuscript keeps the original clean RMSE values in Tables 8 and 9.
- `data/synthetic_filter_rmse.json`: clean test RMSE per seed for MSE forecasts, filtered MSE forecasts and forecasts trained with the penalty.
- `data/pm10_lstm_update93_filter.csv`: errors per seed of the LSTM forecasts at update 93 before and after filtering with β = 10. No observations or forecasts are included.
- `data/pm10_mlp_selected_filter.csv`: errors per seed of the PM10 MLP forecasts at the validation-selected checkpoints, before and after filtering with β = 10, with increment MAE and directional accuracy.
- `data/pm10_mlp_update93_filter.csv`: the same measures at update 93, from a rerun of the 64 MSE and smoothing fits. The rerun matches the original test RMSE of every fit to within 0.0001.
- `code/pm10_mlp_update93.py`: the training and filtering code of that rerun (needs PyTorch, a CUDA GPU and the PM10 input arrays, which are not included).
- `code/train_synthetic_mlp.py`: retrains the synthetic fits from the output of `code/generate_transport.py` (needs PyTorch).
- `tables/Supplementary_Tables_S1_S3.docx`: update counts and contrasts under the original same-seed thresholds (S1, S2) and the 40-seed comparison (S3).
- `PROTOCOL_40_seeds.md`: seeds and analysis of the 40-seed comparison, fixed before training.
- `data/synthetic_mlp_40seed_histories.json` and `code/synthetic_40_seeds.py`: its results and training code.
