"""Reproduce the fixed-budget tables and threshold summary from released metrics."""
import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TABLES = ROOT / "tables"


def read_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def same_cell(first, second):
    if first == second:
        return True
    try:
        return math.isclose(float(first), float(second), rel_tol=1e-12, abs_tol=1e-13)
    except ValueError:
        return False


def verify_table(new, reference):
    calc, saved = read_csv(new), read_csv(reference)
    if not calc or len(calc) != len(saved) or list(calc[0]) != list(saved[0]):
        raise ValueError(f"table shape mismatch for {reference.name}")
    for i, (a, b) in enumerate(zip(calc, saved), 1):
        for key in a:
            if not same_cell(a[key], b[key]):
                raise ValueError(f"table mismatch for {reference.name}, row {i}, column {key}")
    print(f"Verified {reference.name} ({len(calc)} rows)")


def write_threshold_table(path):
    seed_metrics = read_json("pm10_checkpoint_metrics.json")
    records = {(r["lead"], r["seed"], r["arm"], r["checkpoint"]): r for r in seed_metrics}
    if len(records) != len(seed_metrics):
        raise ValueError("duplicated checkpoint metric")
    summaries = read_json("pm10_threshold_intervals.json")
    arms = ("mse", "kl", "smooth", "both")
    output = []
    for summary in summaries:
        lead, scale = summary["lead"], summary["scale"]
        ckpt = "threshold_" + scale
        shared = [s for s in range(4300, 4316) if all((lead, s, a, ckpt) in records for a in arms)]
        for arm in arms:
            available = [s for s in range(4300, 4316) if (lead, s, arm, ckpt) in records]
            partial = summary["arms"][arm]
            if len(available) != partial["reached"]:
                raise ValueError("threshold attainment disagrees with preserved interval summary")
            for metric in ("step", "rmse"):
                key = {"step": "steps", "rmse": "test_rmse"}[metric]
                if available and not math.isclose(mean(records[lead,s,arm,ckpt][metric] for s in available),
                                                  partial[key]["mean"], rel_tol=1e-12):
                    raise ValueError(f"threshold mean mismatch {lead}, {scale}, {arm}, {metric}")
            for population, ids in (("successful_arm", available), ("all_four_succeeded", shared)):
                output.append(dict(lead=lead, threshold_scale=scale, validation_threshold=summary["threshold"],
                                   arm=arm, population=population, seeds_in_mean=len(ids), reached=len(available),
                                   total=16, mean_step=mean(records[lead,s,arm,ckpt]["step"] for s in ids) if ids else "",
                                   mean_rmse=mean(records[lead,s,arm,ckpt]["rmse"] for s in ids) if ids else ""))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, help="keep recalculated tables here")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        out = args.out_dir.resolve() if args.out_dir else Path(temp)
        if out == TABLES.resolve() or out == DATA.resolve():
            parser.error("choose an output folder separate from the released data and tables")
        out.mkdir(parents=True, exist_ok=True)
        scripts = ROOT / "code"
        subprocess.run([sys.executable, str(scripts / "summarize_equal_updates.py"),
                        str(DATA / "pm10_fixed_seed_metrics.json"), "--csv", str(out / "pm10_fixed.csv")],
                       check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, str(scripts / "summarize_synthetic_fixed.py"),
                        str(DATA / "synthetic_fixed_seed_metrics.json"), "--out-dir", str(out), "--no-plot"],
                       check=True, stdout=subprocess.DEVNULL)
        write_threshold_table(out / "pm10_thresholds.csv")
        for name in ("pm10_fixed.csv", "pm10_thresholds.csv", "all_updates.csv",
                     "selected_updates.csv", "per_seed_trajectories.csv"):
            verify_table(out / name, TABLES / name)


if __name__ == "__main__":
    main()
