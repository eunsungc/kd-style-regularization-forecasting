"""Compare paired PM10 test RMSE at equal optimizer steps.

Usage: python3 summarize_equal_updates.py aggregate.json [--csv summary.csv]
Input: {"rows": [{"lead": 4, "seed": 4300, "arm": "mse", "step": 93,
                 "rmse": 15.0, "roles": ["fixed", "smooth_stop"]}, ...]}
If a checkpoint serves multiple roles, list them together in its single row.
The 95% percentile interval resamples paired differences over training seeds.
"""

import argparse
import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path


LEADS = (4, 8)
SEEDS = tuple(range(4300, 4316))
ARMS = ("mse", "smooth")
FIXED_STEPS = (62, 93, 124, 186, 1860)
PRIMARY_STEP = 93
BOOTSTRAP_SEED = 20261211

# First sustained validation-threshold crossings from primary_seed_metrics.json,
# in seed order. None denotes a run that did not reach the validation goal.
ANCHOR_STEPS = {
    (4, "mse_stop"): (73, 80, 45, 112, 87, 44, 97, 44, 83, 81, None, None, 111, 68, 42, 83),
    (4, "smooth_stop"): (93, 85, 87, 111, 94, 64, 102, 64, 113, 79, 132, 74, 82, 100, 94, 87),
    (8, "mse_stop"): (70, 39, 62, 51, 72, 46, 69, None, 74, None, 70, 41, 47, 99, 42, 61),
    (8, "smooth_stop"): (93, 82, 64, 83, 75, 82, 100, 63, 99, 85, 139, 71, 90, 100, 83, 113),
}


def expected_roles():
    """Build one list of checkpoint roles shared by the two matched arms."""
    expected = {}
    for lead in LEADS:
        for position, seed in enumerate(SEEDS):
            for step in FIXED_STEPS:
                expected[lead, seed, step] = {"fixed"}
            for role in ("mse_stop", "smooth_stop"):
                step = ANCHOR_STEPS[lead, role][position]
                if step is not None:
                    expected.setdefault((lead, seed, step), set()).add(role)
    return expected


def read_metrics(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
        raise ValueError("input must be an object with a 'rows' array")
    expected = expected_roles()
    metrics = {}
    for number, row in enumerate(payload["rows"], start=1):
        if not isinstance(row, dict):
            raise ValueError(f"row {number} must be an object")
        lead, seed, step = (row.get(k) for k in ("lead", "seed", "step"))
        arm, rmse, roles = (row.get(k) for k in ("arm", "rmse", "roles"))
        if not all(type(v) is int for v in (lead, seed, step)) or arm not in ARMS:
            raise ValueError(f"row {number}: invalid lead, seed, step, or arm")
        key = (lead, seed, step, arm)
        if key in metrics:
            raise ValueError(f"duplicate checkpoint {key}")
        if key[:3] not in expected:
            raise ValueError(f"unplanned checkpoint {key}")
        if type(rmse) not in (int, float) or not math.isfinite(rmse) or rmse < 0:
            raise ValueError(f"invalid RMSE for {key}: {rmse}")
        if not isinstance(roles, list) or not all(isinstance(role, str) for role in roles):
            raise ValueError(f"invalid roles for {key}")
        if len(set(roles)) != len(roles) or set(roles) != expected[key[:3]]:
            raise ValueError(f"roles for {key}: expected {sorted(expected[key[:3]])}, got {roles}")
        metrics[key] = float(rmse)
    missing = [(*key, arm) for key in expected for arm in ARMS if (*key, arm) not in metrics]
    if missing:
        raise ValueError(f"{len(missing)} missing arm checkpoint(s), first: {missing[0]}")
    return metrics


def quantile(sorted_values, probability):
    position = (len(sorted_values) - 1) * probability
    lo = math.floor(position)
    hi = math.ceil(position)
    return sorted_values[lo] + (position - lo) * (sorted_values[hi] - sorted_values[lo])


def summarize(metrics, lead, endpoint, steps, replicates):
    pairs = [(metrics[lead, seed, step, "mse"], metrics[lead, seed, step, "smooth"])
             for seed, step in zip(SEEDS, steps) if step is not None]
    diffs = [smooth - mse for mse, smooth in pairs]
    rng = random.Random(BOOTSTRAP_SEED)
    size = len(diffs)
    bootstrap = sorted(math.fsum(rng.choices(diffs, k=size)) / size for _ in range(replicates))
    return {
        "lead": f"{lead}-{lead + 3}",
        "endpoint": endpoint,
        "analysis": "primary" if endpoint == f"fixed_{PRIMARY_STEP}" else "descriptive",
        "pairs": size,
        "mean_step": statistics.mean(s for s in steps if s is not None),
        "mse_rmse": statistics.mean(mse for mse, _ in pairs),
        "smooth_rmse": statistics.mean(smooth for _, smooth in pairs),
        "smooth_minus_mse": statistics.mean(diffs),
        "ci_low": quantile(bootstrap, 0.025),
        "ci_high": quantile(bootstrap, 0.975),
        "smooth_wins": sum(delta < 0 for delta in diffs),
        "ties": sum(delta == 0 for delta in diffs),
        "mse_wins": sum(delta > 0 for delta in diffs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("--csv", type=Path, help="also save the table as a CSV with full precision")
    parser.add_argument("--replicates", type=int, default=20000, help="paired bootstrap draws (default 20000)")
    args = parser.parse_args()
    if args.replicates < 2:
        parser.error("--replicates must be at least 2")
    if args.csv and args.csv.resolve() == args.aggregate.resolve():
        parser.error("input JSON and output CSV must be different files")
    try:
        metrics = read_metrics(args.aggregate)
        results = []
        for lead in LEADS:
            for step in FIXED_STEPS:
                results.append(summarize(metrics, lead, f"fixed_{step}", (step,) * len(SEEDS), args.replicates))
            for role in ("mse_stop", "smooth_stop"):
                results.append(summarize(metrics, lead, role, ANCHOR_STEPS[lead, role], args.replicates))
        fields = list(results[0])
        if args.csv:
            with args.csv.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(results)
        print("\t".join(fields))
        for row in results:
            print("\t".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row.values()))
    except (OSError, ValueError) as err:
        parser.exit(1, f"Error: {err}\n")


if __name__ == "__main__":
    sys.exit(main())
