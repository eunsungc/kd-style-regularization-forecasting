# Code and per-seed results

Code and per-seed results for the paper "Evaluating KD-Style Regularization and Compact Architectures for Short-Horizon Environmental Forecasting" by SeonHui Yu and Eun-Sung Jung (Hongik University).

## Contents

| Folder | Contents |
| --- | --- |
| `code/` | Generator of the synthetic transport data, scripts that rebuild the tables, and the numerical check of Section 3.6 |
| `data/`, `tables/` | Per-seed errors of the PM10 and synthetic MLP experiments and the tables computed from them |
| `early_learning/` | Recurrent-model experiment (Section 8.5): validation histories, errors per seed, protocols and training scripts |
| `additional_analyses/` | Independent threshold calibration, filtering of finished forecasts, directional accuracy, and the synthetic comparison with 40 seeds |
| `mlp_training_source/` | Training scripts of the MLP experiments and of the runs scored at equal updates |
| `diagnostics/` | Trajectory example and block-resampling notes |
| `docs/` | File descriptions and units of analysis |

## Tables S1–S3

The paper cites three tables that are kept here, in [`additional_analyses/tables/Supplementary_Tables_S1_S3.docx`](additional_analyses/tables/Supplementary_Tables_S1_S3.docx).

- Table S1: updates to the original same-seed thresholds in the synthetic MLP study
- Table S2: original paired contrasts
- Table S3: update counts and clean errors in the synthetic MLP study with 40 new seeds

## Reproduce the reported numbers

These commands run on a CPU from the repository root. They need Python 3.10 or later, and all but the first two need NumPy, SciPy and Matplotlib.

```sh
python3 code/reproduce.py                       # PM10 and synthetic MLP tables
python3 code/reproduce_table16.py               # Table 21
python3 additional_analyses/code/additional_tables.py
python3 early_learning/code/reproduce_tables.py --data early_learning/data --out reproduced_early
python3 early_learning/code/figure13.py --data early_learning/data --out reproduced_early
python3 code/generate_transport.py generated_transport
python3 code/check_section36.py generated_transport
```

Some file names keep the table numbers of an earlier version of the paper: `table14` is Table 18, `table15` is Table 19, and `table16` is Table 21.

With PyTorch, `additional_analyses/code/train_synthetic_mlp.py` retrains the synthetic MLPs from the generated data.

## Data not included

The PM10 observations were obtained from AirKorea (https://www.airkorea.or.kr). The processed PM10 arrays, the forecasts made from them and the trained checkpoints are not included. The PM10 results are given as errors per seed. The PM10 training scripts can be read but cannot be run without those arrays.

## Edited training scripts

In `mlp_training_source/` and `early_learning/training_source/`, server paths, the host name check and the GPU identifier were replaced after the experiments. Paths now start from the environment variable `EXPERIMENT_ROOT` (default `runs`), and the GPU is taken from `CUDA_VISIBLE_DEVICES`. `equal_updates_replay.py` imports `revision_pm10.py`, so add `early_learning/training_source` to `PYTHONPATH` to run it. The model, loss, optimizer and evaluation code was not changed. The SHA-256 values recorded in `early_learning/protocol/` refer to the scripts before this edit.

## License

The code and the per-seed results are released under the MIT License (see `LICENSE`).
