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
from .beamforming.cvxbuild import crb_thresholds, sensing_fisher_matrices
from .config import Params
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
    """Run the full BCD. Returns a :class:`BCDResult` with rate history.

    Robust monotone BCD: ``rate_history`` records the best rate seen so far, so it
    is non-decreasing even when DDPG (stochastic) or the FP solver (numerical,
    can fail on extreme trajectories) misbehaves. The FP solve is wrapped so that
    on failure we fall back to the best beams; the DDPG proposal is clipped to the
    area/altitude bounds and judged by the next iteration's re-solve.
    """
    p = net.p
    traj = init_traj.copy() if init_traj is not None else sc.init_trajectory(net)

    # Initial best (always feasible): MRT comm beams + CRB-feasible sensing beams
    # on the init trajectory. Using *zero* sensing here would be infeasible (it
    # violates the CRB) yet would score a higher comm rate than any feasible point
    # at tight Gamma, corrupting the monotone track -- so the baseline must itself
    # satisfy the CRB. The FP/DDPG loop then improves from here.
    snap0 = sc.compute_channels(net, traj)
    g_init = _mrt_beams(net, snap0)
    i_init = _crb_feasible_beams(net, snap0)
    best = {
        "rate": sc.sum_rate(net, snap0, g_init, i_init),
        "traj": traj.copy(),
        "g": g_init,
        "i": i_init,
    }
    i_beams = {k: v.copy() for k, v in i_init.items()}
    rate_history: list[float] = []

    for it in range(max_iter):
        snap = sc.compute_channels(net, traj)
        try:
            _, g_beams, _ = comm.comm_beamforming(net, snap, i_beams, max_iter=bf_iters)
            _, i_beams, _ = sensing.sensing_beamforming(net, snap, g_beams, max_iter=bf_iters)
            rate = sc.sum_rate(net, snap, g_beams, i_beams)
        except Exception:  # noqa: BLE001 - FP can fail many ways on extreme trajectories
            # (cvxpy DCP/SolverError, numpy linalg, ...); fall back to the best so far.
            g_beams, i_beams, rate = best["g"], best["i"], best["rate"]

        if rate > best["rate"]:
            best = {"rate": rate, "traj": traj.copy(), "g": g_beams, "i": i_beams}
        rate_history.append(best["rate"])          # monotone non-decreasing
        if verbose:
            print(f"[BCD] iter {it}: sum rate = {rate:.4f} (best {best['rate']:.4f})")

        if it > 0 and abs(rate_history[-1] - rate_history[-2]) <= tol * max(1.0, abs(rate_history[-2])):
            break

        # ---- trajectory update via DDPG (beams fixed to the best so far) ----
        env = TrajectoryEnv(net, best["g"], best["i"], reward_scale=reward_scale)

        # Select the best trajectory by rate with comm beams RE-POINTED to each
        # candidate trajectory's own channels (keeping FP per-beam power). Using the
        # stale beams here would make the straight-line init -- the beams' home -- the
        # surrogate optimum, so DDPG could never beat it and proposed would tie BFWOT.
        def _eval_rate(t, gb=best["g"], ib=best["i"]):
            h = sc.comm_channels(net, t)
            return sc.sum_rate_h(net, h, sc.realign_comm_beams(net, h, gb), ib)

        eval_fn = _eval_rate
        _agent, _rets, traj_new = train_ddpg(
            env, episodes=ddpg_episodes, seed=seed + it, eval_rate_fn=eval_fn,
            **(ddpg_kwargs or {}),
        )
        traj = _clip_trajectory(traj_new, p)

    return BCDResult(
        traj=best["traj"], g=best["g"], i=best["i"],
        rate_history=rate_history, final_rate=rate_history[-1],
    )


def _mrt_beams(net: Network, snap, per_beam_power: float = 0.1) -> dict:
    """Maximum-ratio comm beams (aligned to the serving channel) -- a stable fallback."""
    p = net.p
    g = {}
    for u in range(p.U):
        per = per_beam_power / max(net.Vu_list[u], 1)
        for lv, v in enumerate(net.user_of_uav[u]):
            h = snap.h[u, v]
            nrm = np.linalg.norm(h, axis=1, keepdims=True)
            g[(u, lv)] = (h / np.maximum(nrm, 1e-12)) * np.sqrt(per)
    return g


def _crb_feasible_beams(net: Network, snap) -> dict:
    """CRB-feasible sensing beams: along A^H A's top eigenvector, scaled to just
    meet the CRB threshold (Eq.5/9b), power-clamped to Pmax. A feasible baseline."""
    p = net.p
    AtA = sensing_fisher_matrices(snap)                      # (U, K, N, M, M)
    thr = crb_thresholds(snap, p)                            # (U, K, N)
    beams = {}
    for u in range(p.U):
        for lt, gk in enumerate(net.target_of_uav[u]):
            arr = np.empty((p.N, p.M), dtype=complex)
            for n in range(p.N):
                a_mat = (AtA[u, gk, n] + AtA[u, gk, n].conj().T) / 2
                w, V = np.linalg.eigh(a_mat)
                vmax = V[:, -1]
                lam = max(w[-1], 1e-12)
                scale = np.sqrt(min(thr[u, gk, n] / lam, p.Pmax_W))   # meet CRB, clamp power
                arr[n] = scale * vmax
            beams[(u, lt)] = arr
    return beams


def _clip_trajectory(traj: np.ndarray, p: Params) -> np.ndarray:
    """Clamp UAV positions to the area box and altitude range (hard guard)."""
    traj = traj.copy()
    traj[..., :2] = np.clip(traj[..., :2], 0.0, p.area_m)
    traj[..., 2] = np.clip(traj[..., 2], p.H_range[0], p.H_range[1])
    return traj
