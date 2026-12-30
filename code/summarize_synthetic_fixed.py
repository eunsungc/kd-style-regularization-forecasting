"""Summarize paired, equal-update clean test RMSE on synthetic trajectories.

python3 summarize_synthetic_fixed.py aggregate.json --out-dir summaries
Add --no-plot to use only the Python standard library, or --format pdf for
a vector figure. Each JSON row supplies lead, noise, seed, arm, step and rmse.
The statistical unit is a training seed. Intervals are pointwise, two-sided,
paired t intervals across the five seeds, conditional on the fixed test data.
"""

import argparse
import csv
import itertools
import json
import math
import statistics as stats
import sys
from pathlib import Path


LEADS = (4, 8)
NOISE = (0.0, 0.1, 0.25, 0.5)
SEEDS = range(3000, 3005)
ARMS = ("mse", "smooth")
STEPS = range(1, 401)
SELECTED = {62, 93, 124, 186, 400}
T_DF4 = 2.7764451051977987  # 97.5th percentile of Student's t with df=4


def read_metrics(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
        raise ValueError("expected a JSON object with a rows array")
    metrics = {}
    for i, row in enumerate(payload["rows"], 1):
        if not isinstance(row, dict):
            raise ValueError(f"row {i} is not an object")
        lead, noise, seed, step, arm = (row.get(k) for k in ("lead", "noise", "seed", "step", "arm"))
        if any(type(value) is not int for value in (lead, seed, step)):
            raise ValueError(f"row {i}: lead, seed and step must be integers")
        if type(noise) not in (int, float) or noise not in NOISE:
            raise ValueError(f"row {i}: invalid noise level {noise}")
        if lead not in LEADS or seed not in SEEDS or step not in STEPS or arm not in ARMS:
            raise ValueError(f"row {i}: unexpected lead, seed, step or arm")
        key = (lead, noise, seed, step, arm)
        if key in metrics:
            raise ValueError(f"duplicate checkpoint {key}")
        value = row.get("rmse")
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid clean test RMSE at {key}: {value}")
        metrics[key] = float(value)
    for key in itertools.product(LEADS, NOISE, SEEDS, STEPS, ARMS):
        if key not in metrics:
            raise ValueError(f"missing checkpoint {key}")
    return metrics


def interval(values):
    mean = stats.mean(values)
    sd = stats.stdev(values)
    half_width = T_DF4 * sd / math.sqrt(len(values))
    return mean, sd, mean - half_width, mean + half_width


def summarize(metrics):
    summaries, trajectories = [], []
    for lead, noise, step in itertools.product(LEADS, NOISE, STEPS):
        mse = [metrics[lead, noise, seed, step, "mse"] for seed in SEEDS]
        smooth = [metrics[lead, noise, seed, step, "smooth"] for seed in SEEDS]
        delta = [b - a for a, b in zip(mse, smooth)]
        # A positive percentage always means lower RMSE with smoothness.
        percent = [-100.0 * d / a if a else None for a, d in zip(mse, delta)]
        defined = sum(p is not None for p in percent)
        if defined == len(SEEDS):
            pct_mean, _, pct_low, pct_high = interval(percent)
        else:
            pct_mean = pct_low = pct_high = None
        diff_mean, diff_sd, low, high = interval(delta)
        mse_mean, smooth_mean = stats.mean(mse), stats.mean(smooth)
        if not math.isclose(diff_mean, smooth_mean - mse_mean, rel_tol=1e-12,
                            abs_tol=1e-14 * max(1, mse_mean, smooth_mean)):
            raise ValueError(f"paired difference failed independent cross-check at {lead}/{noise}/{step}")
        for seed, a, b, d, p in zip(SEEDS, mse, smooth, delta, percent):
            trajectories.append(dict(lead=lead, noise=noise, seed=seed, step=step,
                                     mse_clean_rmse=a, smooth_clean_rmse=b,
                                     smooth_minus_mse=d, paired_reduction_pct=p))
        summaries.append(dict(
            lead=lead, noise=noise, step=step,
            role="PM10_comparison_step" if step == 93 else "descriptive",
            n=len(SEEDS), mse_mean_rmse=mse_mean, mse_sample_sd=stats.stdev(mse),
            smooth_mean_rmse=smooth_mean, smooth_sample_sd=stats.stdev(smooth),
            smooth_minus_mse=diff_mean, diff_sample_sd=diff_sd,
            diff_t95_low=low, diff_t95_high=high,
            paired_reduction_pct=pct_mean, pct_t95_low=pct_low, pct_t95_high=pct_high,
            pct_defined_n=defined,
            reduction_pct_of_means=(-100.0 * diff_mean / mse_mean if mse_mean else None),
            smooth_wins=sum(d < 0 for d in delta), ties=sum(d == 0 for d in delta),
            mse_wins=sum(d > 0 for d in delta),
        ))
    trajectories.sort(key=lambda r: (r["lead"], r["noise"], r["seed"], r["step"]))
    return summaries, trajectories


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_exports(directory, metrics):
    """Read the exported pairs and independently reproduce every reported mean."""
    groups = {}
    unique = set()
    with (directory / "per_seed_trajectories.csv").open(newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            lead, noise = int(r["lead"]), float(r["noise"])
            seed, step = int(r["seed"]), int(r["step"])
            key = (lead, noise, seed, step)
            a, b = float(r["mse_clean_rmse"]), float(r["smooth_clean_rmse"])
            if key in unique or (a, b) != tuple(metrics[(*key, arm)] for arm in ARMS):
                raise ValueError(f"exported pair does not match input at {key}")
            unique.add(key)
            groups.setdefault((lead, noise, step), []).append((a, b))
    if 2 * len(unique) != len(metrics):
        raise ValueError("trajectory export is incomplete")
    with (directory / "all_updates.csv").open(newline="", encoding="utf-8") as stream:
        all_rows = list(csv.DictReader(stream))
    with (directory / "selected_updates.csv").open(newline="", encoding="utf-8") as stream:
        selected_rows = list(csv.DictReader(stream))
    if selected_rows != [r for r in all_rows if int(r["step"]) in SELECTED]:
        raise ValueError("selected-update export does not match the corresponding full-trajectory rows")
    for r in all_rows:
        key = int(r["lead"]), float(r["noise"]), int(r["step"])
        pairs = groups.pop(key)
        means = (math.fsum(x[i] for x in pairs) / len(pairs) for i in (0, 1))
        if not all(math.isclose(value, float(r[k]), rel_tol=1e-13) for value, k in
                   zip(means, ("mse_mean_rmse", "smooth_mean_rmse"))):
            raise ValueError(f"exported means do not match paired input at {key}")
        if int(r["smooth_wins"]) != sum(b < a for a, b in pairs):
            raise ValueError(f"exported win count failed cross-check at {key}")
    if groups:
        raise ValueError("summary export is missing one or more updates")


def save_plot(path, summaries, trajectories):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    panels = {(lead, noise): [] for lead, noise in itertools.product(LEADS, NOISE)}
    for row in summaries:
        panels[row["lead"], row["noise"]].append(row)
    curves = {}
    for row in trajectories:
        curves.setdefault((row["lead"], row["noise"], row["seed"]), []).append(row["paired_reduction_pct"])
    fig, axes = plt.subplots(2, 4, figsize=(12.4, 5.65), sharex=True)
    color, gray = "#005e72", "#a6acb4"
    x = list(STEPS)
    for i, lead in enumerate(LEADS):
        for j, noise in enumerate(NOISE):
            ax = axes[i, j]
            panel = panels[lead, noise]
            mean = [r["paired_reduction_pct"] for r in panel]
            values = []
            for seed in SEEDS:
                curve = curves[lead, noise, seed]
                ax.plot(x, curve, color=gray, alpha=.49, lw=.65)
                values.extend(abs(value) for value in curve if value is not None)
            ax.axhline(0, lw=.8, color="#464f57")
            ax.axvline(93, lw=.75, color="#797979", ls="--")
            ax.plot(x, mean, color=color, lw=1.55)
            if mean[92] is not None:
                ax.scatter([93], [mean[92]], color=color, s=20, zorder=4)
            limit = (max(values, default=0) or 1) * 1.08
            ax.set_ylim(-limit, limit)
            ax.set_xlim(1, 400)
            ax.set_xticks([1, 93, 200, 300, 400])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
            ax.tick_params(labelsize=8, length=3)
            ax.spines[["right", "top"]].set_visible(False)
            if i == 0:
                ax.set_title(f"Label noise {noise:g}", fontsize=11)
            if j == 0:
                ax.set_ylabel(f"Leads {lead}–{lead+3}\nRMSE reduction (%)", fontsize=9)
    fig.suptitle("Clean test error at equal optimizer updates", fontsize=15, y=.975)
    fig.text(.5, .073, "Optimizer updates", ha="center", fontsize=10)
    handles = [Line2D([], [], color=gray, lw=1, label="Training seed"),
               Line2D([], [], color=color, lw=2, label="Mean paired reduction"),
               Line2D([], [], color="#797979", ls="--", lw=1, label="PM10 comparison step (93)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.subplots_adjust(left=.078, right=.988, bottom=.15, top=.86, wspace=.30, hspace=.31)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--no-plot", action="store_true", help="write CSV tables only")
    parser.add_argument("--format", choices=("png", "pdf", "svg"), default="png")
    args = parser.parse_args()
    try:
        metrics = read_metrics(args.aggregate)
        summaries, trajectories = summarize(metrics)
        selected = [r for r in summaries if r["step"] in SELECTED]
        out = args.out_dir
        out.mkdir(parents=True, exist_ok=True)
        save_csv(out / "all_updates.csv", summaries)
        save_csv(out / "selected_updates.csv", selected)
        save_csv(out / "per_seed_trajectories.csv", trajectories)
        verify_exports(out, metrics)
        print(f"Verified {len(metrics)} clean RMSE values, {len(trajectories)} matched pairs, "
              f"{len(summaries)} full-trajectory summaries, {len(selected)} selected summaries.")
        if not args.no_plot:
            try:
                save_plot(out / f"paired_reduction.{args.format}", summaries, trajectories)
            except ImportError as err:
                parser.exit(1, f"CSV tables verified. Install matplotlib to generate the figure, "
                               f"or request CSV only with --no-plot. {err}\n")
        print("Positive percentage denotes lower RMSE with smoothness. "
              "Intervals are pointwise across seeds; step 93 matches the primary PM10 comparison.")
        print("lead\tnoise\tstep\tmse_rmse\tsmooth_rmse\tdifference [95% t CI]\tmean paired reduction %\tsmooth wins")
        for r in selected:
            pct = r["paired_reduction_pct"]
            pct_text = "NA" if pct is None else f"{pct:.3f}"
            print(f"{r['lead']}-{r['lead']+3}\t{r['noise']:g}\t{r['step']}\t{r['mse_mean_rmse']:.5f}\t"
                  f"{r['smooth_mean_rmse']:.5f}\t{r['smooth_minus_mse']:.5f} "
                  f"[{r['diff_t95_low']:.5f}, {r['diff_t95_high']:.5f}]\t{pct_text}\t{r['smooth_wins']}/5")
    except (OSError, ValueError) as err:
        parser.exit(1, f"Error: {err}\n")


if __name__ == "__main__":
    sys.exit(main())
