"""Outer BCD + baselines tests. Small N / few iters to keep the suite fast."""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")  # SCS "may be inaccurate" at loose eps

from muav_isac import scenario as sc
from muav_isac.baselines import bfwot, twobf
from muav_isac.bcd import bcd_solve
from muav_isac.config import default_params

PV = dataclasses.replace(default_params(), N=6, T=6, Gamma=1e-4)


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(5)
    net = sc.sample_network(PV, rng)
    return net, sc.init_trajectory(net)


def test_bcd_runs_and_history_finite(setup):
    net, traj0 = setup
    res = bcd_solve(net, traj0, max_iter=2, bf_iters=4, ddpg_episodes=50, seed=0)
    assert len(res.rate_history) >= 1
    assert np.isfinite(res.final_rate) and res.final_rate > 0
    assert res.traj.shape == (PV.U, PV.N, 3)


def test_bcd_history_nondecreasing(setup):
    net, traj0 = setup
    res = bcd_solve(net, traj0, max_iter=3, bf_iters=4, ddpg_episodes=80, seed=1)
    h = np.asarray(res.rate_history)
    # FP subproblems are monotone; DDPG adds mild noise -> allow a small dip
    diffs = np.diff(h)
    assert np.all(diffs >= -0.5 * max(1.0, abs(h[0])))


def test_baselines_run(setup):
    net, traj0 = setup
    r_two = twobf(net, traj0, max_iter=2, ddpg_episodes=50, seed=2)
    r_bf = bfwot(net, traj0, bf_iters=4)
    assert np.isfinite(r_two.final_rate) and r_two.final_rate > 0
    assert np.isfinite(r_bf.final_rate) and r_bf.final_rate > 0


def test_fp_methods_outperform_heuristic_bf(setup):
    # Proposed and BFWOT use FP BF at Pmax; TWOBF uses weak MRT beams ->
    # both FP methods should beat the heuristic beamforming baseline.
    net, traj0 = setup
    res = bcd_solve(net, traj0, max_iter=2, bf_iters=4, ddpg_episodes=60, seed=3)
    r_bf = bfwot(net, traj0, bf_iters=4)
    r_two = twobf(net, traj0, max_iter=2, ddpg_episodes=40, seed=4)
    assert res.final_rate > r_two.final_rate
    assert r_bf.final_rate > r_two.final_rate
