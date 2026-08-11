"""Fig.1(c): BCD convergence under three per-UAV power budgets.

Runs the full BCD (FP beamforming + DDPG trajectory) for Pmax in {0.1, 0.5, 1.0} W
and plots the sum rate vs. BCD iteration. Expected: ~6 iterations to a stationary
point, and higher Pmax -> higher rate (paper Fig.1c).

Usage:
    uv run python scripts/fig1c_convergence.py [--N 20] [--max-iter 6] [--ddpg-episodes 150]

Runtime scales with N (slots) and iteration counts. Defaults are a moderate
config (~minutes); raise N / ddpg-episodes for publication-quality runs.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")  # SCS "may be inaccurate" at loose eps

from muav_isac import bcd
from muav_isac import scenario as sc
from muav_isac.config import default_params

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=16)
    ap.add_argument("--max-iter", type=int, default=6)
    ap.add_argument("--bf-iters", type=int, default=5)
    ap.add_argument("--ddpg-episodes", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    histories = {}
    for pmax in (0.1, 0.5, 1.0):
        p = dataclasses.replace(default_params(), Pmax_W=pmax, N=args.N, T=args.N)
        net = sc.sample_network(p, np.random.default_rng(args.seed))   # same layout per seed
        print(f"=== Pmax = {pmax} W ===")
        res = bcd.bcd_solve(
            net, max_iter=args.max_iter, bf_iters=args.bf_iters,
            ddpg_episodes=args.ddpg_episodes, seed=args.seed, verbose=True,
        )
        histories[pmax] = res.rate_history
        print(f"  rate history: {[round(r, 3) for r in res.rate_history]}")

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for pmax, hist in histories.items():
        ax.plot(range(1, len(hist) + 1), hist, marker="o", label=fr"$P_u^{{\max}}={pmax}$ W")
    ax.set_xlabel("Iteration number")
    ax.set_ylabel("Sum rate (bps/Hz)")
    ax.set_title("Fig. 1(c): convergence of the proposed algorithm")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_png = os.path.join(RESULTS, "fig1c_convergence.png")
    fig.savefig(out_png, dpi=130)
    np.savez(
        os.path.join(RESULTS, "fig1c_convergence.npz"),
        **{f"pmax_{pmax}": np.asarray(h) for pmax, h in histories.items()},
    )
    print(f"saved {out_png}")


if __name__ == "__main__":
    main()
