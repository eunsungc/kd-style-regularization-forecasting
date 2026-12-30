"""Generate the synthetic transport inputs and clean targets described in Section 6.

Requires NumPy. No PM10 data or network access are used. The standard-library
table reproduction workflow does not require this generator.
"""
import argparse
from pathlib import Path

import numpy as np


SPLITS = (("train", 1024, 5101), ("val", 256, 5102), ("test", 1024, 5103))


def profiles(amplitude, phase):
    times = np.arange(16, dtype=np.float64) * 0.25
    x = np.arange(32, dtype=np.float64) * 2 * np.pi / 32
    k = np.arange(1, 6, dtype=np.float64)
    angles = k[None, None, None, :] * (x[None, None, :, None] - 0.4 * times[None, :, None, None])
    angles = angles + phase[:, None, None, :]
    decay = np.exp(-0.01 * times[None, :, None] * k[None, None, :]**2)
    return 30 + np.sum(amplitude[:, None, None, :] * decay[:, :, None, :] * np.cos(angles), axis=-1)


def generate(out):
    out.mkdir(parents=True, exist_ok=True)
    for split, size, seed in SPLITS:
        rng = np.random.default_rng(seed)
        amplitude = rng.uniform(1, 4, size=(size, 5)) / np.arange(1, 6)
        phase = rng.uniform(0, 2 * np.pi, size=(size, 5))
        truth = profiles(amplitude, phase)
        input_eps = rng.normal(size=(size, 5, 32))
        label_eps = rng.normal(size=(size, 12)).astype("float32")
        if split == "train":
            xscale = float(truth[:, :5].std(dtype=np.float64))
            sigmas = [truth[:, 4+lead:8+lead, 0].std(dtype=np.float64) for lead in (4, 8)]
        obs = (truth[:, :5] + 0.25 * xscale * input_eps).astype("float32")
        if split == "train":
            mu = obs.mean((0, 1), dtype=np.float64)
            sd = obs.std((0, 1), dtype=np.float64)
            sd[sd < 1e-8] = 1
            ym, ys = obs[:, :, 0].mean(dtype=np.float64), obs[:, :, 0].std(dtype=np.float64)
            np.savez_compressed(out / "scalers.npz", mu=mu, sd=sd, ym=ym, ys=ys,
                                input_noise_scale=xscale, lead4_clean_sd=sigmas[0], lead8_clean_sd=sigmas[1])
        x = ((obs - mu.astype("float32")) / sd.astype("float32")).astype("float32")
        np.savez_compressed(out / f"{split}.npz", x=x, clean_future=truth[:, 4:16, 0].astype("float32"),
                            label_eps=label_eps, amplitude=amplitude, phase=phase)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    generate(parser.parse_args().out_dir)
