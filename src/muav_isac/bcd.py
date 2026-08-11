"""Outer block-coordinate-descent loop (paper Algorithm 1 + 2 + 3).

Alternate the three subproblems until the sum rate converges:

    given trajectory o  ->  comm BF  (Alg.1)  ->  sensing BF (Alg.2)
    given beams g, i    ->  trajectory via DDPG (Alg.3)

The rate is measured *after* the two FP solves on the current trajectory, so
``rate_history`` is the convergence curve plotted in Fig.1c. The FP subproblems
are monotone, and DDPG is run with rate-based best-trajectory selection, so the
outer rate is (stochastically) non-decreasing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import scenario as sc
from .beamforming import comm, sensing
from .scenario import Network
from .trajectory.ddpg import train_ddpg
from .trajectory.env import TrajectoryEnv


@dataclass
class BCDResult:
    traj: np.ndarray                       # (U, N, 3) best trajectory
    g: dict                                # best comm beams {(u, lv): (N, M)}
    i: dict                                # best sensing beams {(u, lt): (N, M)}
    rate_history: list[float] = field(default_factory=list)
    final_rate: float = 0.0


def _zero_sensing(net: Network) -> dict:
    p = net.p
    return {(u, lt): np.zeros((p.N, p.M), dtype=complex)
            for u in range(p.U) for lt in range(net.Ku_list[u])}


def bcd_solve(
    net: Network,
    init_traj: np.ndarray | None = None,
    *,
    max_iter: int = 6,
    bf_iters: int = 6,
    ddpg_episodes: int = 300,
    ddpg_kwargs: dict | None = None,
    reward_scale: float = 10.0,
    seed: int = 0,
    tol: float = 1e-3,
    verbose: bool = False,
) -> BCDResult:
    """Run the full BCD. Returns a :class:`BCDResult` with rate history."""
    traj = init_traj.copy() if init_traj is not None else sc.init_trajectory(net)
    i_beams = _zero_sensing(net)

    rate_history: list[float] = []
    best = {"rate": -np.inf, "traj": traj.copy(), "g": None, "i": i_beams}

    for it in range(max_iter):
        snap = sc.compute_channels(net, traj)
        _, g_beams, _ = comm.comm_beamforming(net, snap, i_beams, max_iter=bf_iters)
        _, i_beams, _ = sensing.sensing_beamforming(net, snap, g_beams, max_iter=bf_iters)

        rate = sc.sum_rate(net, snap, g_beams, i_beams)
        rate_history.append(rate)
        if rate > best["rate"]:
            best = {"rate": rate, "traj": traj.copy(), "g": g_beams, "i": i_beams}
        if verbose:
            print(f"[BCD] iter {it}: sum rate = {rate:.4f}")

        if it > 0 and abs(rate_history[-1] - rate_history[-2]) <= tol * max(1.0, abs(rate_history[-2])):
            break

        # ---- trajectory update via DDPG (beams fixed) ----
        env = TrajectoryEnv(net, g_beams, i_beams, reward_scale=reward_scale)
        # bind g_beams/i_beams as defaults so the closure captures this iteration's beams
        eval_fn = lambda t, gb=g_beams, ib=i_beams: sc.sum_rate_h(
            net, sc.comm_channels(net, t), gb, ib
        )
        _agent, _rets, traj = train_ddpg(
            env, episodes=ddpg_episodes, seed=seed + it, eval_rate_fn=eval_fn,
            **(ddpg_kwargs or {}),
        )

    return BCDResult(
        traj=best["traj"], g=best["g"], i=best["i"],
        rate_history=rate_history, final_rate=rate_history[-1],
    )
