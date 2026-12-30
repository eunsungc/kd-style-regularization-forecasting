"""Numerical checks for Section 3.6 (Propositions 1 and 2).

Usage
    python3 code/generate_transport.py generated_transport
    python3 code/check_section36.py generated_transport

Requires NumPy. No PM10 data are used.

Part 1 (Proposition 1). Reference targets are the standardized synthetic training labels.
Residuals are Gaussian with a chosen standardized RMS. For each case the script compares the
exact discrepancy in Equation (5) with (i) the quadratic term 0.5 * Var_p(r) and (ii) the
uniform-weight form ||v||^2 / (2H), and it tests the remainder bound (max r - min r)^3 / (6T).

Part 2 (Proposition 2). The script prints the factors 1 / (1 + gamma * l_k) of the path-graph
filter for H = 4 and checks the closed-form minimizer against a direct least-squares solution.
"""
import sys

import numpy as np

T, H = 3.0, 4


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def part1(path):
    tr = np.load(f"{path}/train.npz")
    sc = np.load(f"{path}/scalers.npz")
    rng = np.random.default_rng(20261211)
    print("Part 1. Second-order expansion of temperature-scaled KL (T = 3, H = 4)")
    print("lead noise resid_rms  mean_exact  ratio_quad  ratio_unif  corr_quad  corr_unif  bound_holds  p_min  p_max")
    for lead, sdkey in ((4, "lead4_clean_sd"), (8, "lead8_clean_sd")):
        for eta in (0.0, 0.5):
            y_raw = tr["clean_future"][:, lead:lead + H] + eta * sc[sdkey] * tr["label_eps"][:, lead:lead + H]
            y = (y_raw - sc["ym"]) / sc["ys"]
            p = softmax(y / T)
            for rms in (0.1, 0.3, 1.0):
                r = rng.normal(0.0, rms, size=y.shape)
                q = softmax((y + r) / T)
                exact = T * T * np.sum(p * (np.log(p) - np.log(q)), axis=1)
                rbar_p = np.sum(p * r, axis=1, keepdims=True)
                quad = 0.5 * np.sum(p * (r - rbar_p) ** 2, axis=1)
                v = r - r.mean(axis=1, keepdims=True)
                unif = np.sum(v ** 2, axis=1) / (2 * H)
                bound = (r.max(axis=1) - r.min(axis=1)) ** 3 / (6 * T)
                holds = bool(np.all(np.abs(exact - quad) <= bound + 1e-12))
                print(f"{lead:4d} {eta:5.2f} {rms:8.2f} {exact.mean():11.6f} {quad.mean() / exact.mean():10.4f} "
                      f"{unif.mean() / exact.mean():10.4f} {np.corrcoef(exact, quad)[0, 1]:9.5f} "
                      f"{np.corrcoef(exact, unif)[0, 1]:9.5f} {str(holds):>11s} {p.min():6.3f} {p.max():6.3f}")


def part2():
    print()
    print("Part 2. Path-graph filter for squared error plus the smoothness penalty (H = 4)")
    D = np.diff(np.eye(H), axis=0)
    lap = D.T @ D
    ell = 2 - 2 * np.cos(np.pi * np.arange(H) / H)
    assert np.allclose(np.sort(np.linalg.eigvalsh(lap)), ell)
    rng = np.random.default_rng(20261211)
    print("  beta    gamma  factor_k0  factor_k1  factor_k2  factor_k3  max_abs_diff_vs_least_squares")
    for beta in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        gamma = beta * H / (H - 1)
        factors = 1 / (1 + gamma * ell)
        closed = np.linalg.inv(np.eye(H) + gamma * lap)
        worst = 0.0
        for _ in range(200):
            mu = rng.normal(size=H)
            # minimize ||s - mu||^2 / H + beta * ||D s||^2 / (H - 1) as a stacked least-squares problem
            a = np.vstack([np.eye(H) / np.sqrt(H), np.sqrt(beta / (H - 1)) * D])
            b = np.concatenate([mu / np.sqrt(H), np.zeros(H - 1)])
            direct = np.linalg.lstsq(a, b, rcond=None)[0]
            worst = max(worst, float(np.max(np.abs(direct - closed @ mu))))
        print(f"{beta:6g} {gamma:8.4f} " + " ".join(f"{f:10.4f}" for f in factors) + f" {worst:12.2e}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    part1(sys.argv[1])
    part2()
