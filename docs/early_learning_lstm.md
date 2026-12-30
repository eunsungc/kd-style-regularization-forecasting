# Early learning in the recurrent models

The `early_learning` directory holds the recurrent-model experiment in Section 8.5, Tables 18 and 19, and Figure 13.

## Reproduce Figure 13 and Tables 18 and 19

From the repository root, use Python 3.10 or newer with NumPy, SciPy and Matplotlib. The following commands read the included CSV files and run on a CPU.

```sh
python early_learning/code/figure13.py --data early_learning/data --out reproduced_early
python early_learning/code/reproduce_tables.py --data early_learning/data --out reproduced_early
```

The first command generates the four-panel PNG and recomputes the early validation curves, their areas, and fixed-budget test differences. The second command recomputes all 432 threshold decisions and creates `table14.csv` (Table 18 of the paper) and `table15.csv` (Table 19). Compare the results with `early_learning/reference/`. Font availability and plotting-library versions can affect PNG rendering. The numerical CSVs support comparisons across systems.

## Check the analytical results in Section 3.6

`code/check_section36.py` checks Propositions 1 and 2 numerically. It needs NumPy and the synthetic arrays produced by the generator. It uses no PM10 data.

```sh
python code/generate_transport.py generated_transport
python code/check_section36.py generated_transport
```

Part 1 compares the exact temperature-scaled KL discrepancy with the quadratic term of Proposition 1 and with the uniform-weight form, using the standardized synthetic training targets as references and Gaussian residuals with standardized RMS 0.1, 0.3 and 1.0. It also tests the remainder bound in every case. Part 2 prints the filter factors of Proposition 2 for a four-lead window and compares the closed-form minimizer with a direct least-squares solution. The expected output is in `tables/section36_check.txt`.

## Outcomes and pairing

The PM10 experiment includes two architectures, two forecast windows, three objectives, and 16 evaluation seeds per condition. The synthetic experiment adds four label-noise levels and uses five evaluation seeds per condition. In each of the 144 matched groups, the three objectives share the initial network weights and minibatch order. The repository includes 432 fitted networks’ aggregate error records.

- `early_learning/data/validation_history.csv` contains the mean validation RMSE at update zero and every fourth training update. Only three consecutive qualifying checks after update zero count as attainment. The final PM10 validation check is at update 184, followed by the fixed-budget test at update 186. The final synthetic check and test are at update 400.
- `early_learning/data/lstm_by_seed.csv` contains aggregate test errors for each fitted network and fixed update. It also records the validation threshold, the confirmed update if attained, and test RMSE at that checkpoint. A blank confirmed-update field denotes a run that did not attain its threshold. The test metric uses observed PM10 targets and the exact clean transport solution for synthetic examples. Synthetic validation uses labels with the specified noise ratio.
- `early_learning/data/run_fingerprints.csv` records hashes of each network’s initial parameters and minibatch order. `early_learning/protocol/` contains frozen evaluation settings, the separate calibration seeds, and transferred smoothing coefficients. The GPU field of the four PM10 protocol files gives the GPU model instead of the original device identifier.
- `early_learning/reference/lstm_per_arm_summary.csv` and `lstm_contrasts.csv` summarize per-objective outcomes and paired differences. The two primary contrasts are MSE + KL versus MSE, and the combined loss versus MSE + KL. The direct combined-loss versus MSE comparison is secondary.

The recurrent protocol specified update 93 before evaluation. For the PM10 MLP comparison, we chose update 93 before replaying the paired runs at equal updates. The average validation RMSE through update 92 is an exploratory retrospective analysis of the checkpoints preceding that test. It uses trapezoidal integration on the four-update grid divided by 92. Each interval is calculated on paired training seeds and applies to the fixed dataset. Noise levels share underlying synthetic trajectories. The intervals are unadjusted for multiple comparisons.

## Execution records and data access

`early_learning/training_source/` holds the Python training, evaluation and verification scripts. They need the experiment registries of the original runs, the PM10 arrays and an RTX 6000 Ada GPU. See the note on edited scripts in the main README. The CPU commands above reproduce the reported analyses from the released aggregate errors. They require neither the training scripts nor the raw PM10 files. `code/generate_transport.py` and `docs/pm10_and_synthetic_mlp.md` document how to regenerate the synthetic examples. The release contains aggregate evaluation histories and errors. Individual PM10 observations, forecasts, network and checkpoint files are excluded.
