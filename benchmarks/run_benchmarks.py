"""Reproducible public benchmark comparing ConformalMSSA against classical mSSA (Gaussian/Chebyshev) and SAMoSSA."""
from __future__ import annotations

import math
import time
from collections import defaultdict

import numpy as np

from conformal_mssa import ConformalMSSA


def _winkler_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> float:
    s = (hi - lo) + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)
    return float(np.mean(s))


def _classical_mssa_baseline(
    Y_train: np.ndarray,
    Y_test: np.ndarray,
    L: int,
    uq_method: str = "Gaussian",
    alpha: float = 0.05,
):
    """Reference classical mSSA (Agarwal, Alomar & Shah, JMLR 2022) with Gaussian or Chebyshev UQ."""
    t0 = time.perf_counter()
    T, N = Y_train.shape
    H = Y_test.shape[0]
    obs = np.isfinite(Y_train)
    means = np.where(np.isfinite(np.nanmean(Y_train, axis=0)), np.nanmean(Y_train, axis=0), 0.0)
    stds = np.where(np.nanstd(Y_train, axis=0) > 1e-12, np.nanstd(Y_train, axis=0), 1.0)
    Y_norm = np.where(obs, (Y_train - means) / stds, 0.0)
    p_obs = max(float(np.mean(obs)), 0.1)

    K = T // L
    Y_cut = Y_norm[T - K * L :]
    P = Y_cut.T.reshape(N, K, L).transpose(2, 0, 1).reshape(L, N * K)
    U, s, Vt = np.linalg.svd(P, full_matrices=False)
    beta_r = min(P.shape) / max(P.shape)
    omega = 0.56 * beta_r**3 - 0.95 * beta_r**2 + 1.82 * beta_r + 1.43
    med_s = float(np.median(s))
    r = max(1, min(int(np.sum(s >= omega * med_s)) if med_s > 1e-15 else 1, L - 2, P.shape[1] - 1))
    P_hat = (U[:, :r] * (s[:r] / p_obs)) @ Vt[:r, :]

    U2, s2, Vt2 = np.linalg.svd(P_hat[:-1, :], full_matrices=False)
    s2_inv = np.where(s2 > 1e-10 * (s2[0] if len(s2) else 1.0), 1.0 / s2, 0.0)
    w = (U2 * s2_inv) @ (Vt2 @ P_hat[-1, :])

    sq_res = (P - P_hat) ** 2
    Uv, sv, Vtv = np.linalg.svd(sq_res, full_matrices=False)
    V_hat = (Uv[:, :r] * sv[:r]) @ Vtv[:r, :]
    sig_est = np.sqrt(np.maximum(np.mean(V_hat.reshape(L, N, K)[-1], axis=1), 1e-6))

    mult = 1.9599639845 if uq_method == "Gaussian" else math.sqrt(1.0 / alpha)
    hist = Y_norm.copy()
    for j in range(N):
        last_v = 0.0
        for t in range(T):
            if obs[t, j]:
                last_v = hist[t, j]
            else:
                hist[t, j] = last_v

    pts, lo, hi = np.empty((H, N)), np.empty((H, N)), np.empty((H, N))
    ctx = hist[-(L - 1) :].copy()
    for t in range(H):
        pred_n = w @ ctx
        pts[t] = pred_n * stds + means
        rad = mult * sig_est * stds
        lo[t] = pts[t] - rad
        hi[t] = pts[t] + rad
        y_obs_n = np.where(np.isfinite(Y_test[t]), (Y_test[t] - means) / stds, pred_n)
        ctx[:-1] = ctx[1:]
        ctx[-1] = y_obs_n
    return pts, lo, hi, (time.perf_counter() - t0) * 1000.0


def main() -> None:
    T_tr, T_te = 400, 150
    T = T_tr + T_te
    t = np.arange(T, dtype=np.float64)
    rng = np.random.default_rng(999001)

    def make_base(N: int) -> np.ndarray:
        W = rng.normal(0.0, 1.0, size=(3, N))
        return np.column_stack(
            [np.sin(2 * np.pi * t / 24.0), np.cos(2 * np.pi * t / 16.0), np.sin(2 * np.pi * t / 5.0)]
        ) @ W

    regimes: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    regimes["Pareto_HeavyTail"] = (make_base(10) + 5.0 + 0.35 * (rng.pareto(2.1, (T, 10)) - 0.9), None)
    b2 = make_base(10) + rng.normal(0.0, 0.4, (T, 10))
    y2_obs = b2.copy()
    for j in range(10):
        for _ in range(12):
            s = int(rng.integers(10, T_tr - 15))
            y2_obs[s : s + 10, j] = np.nan
    regimes["BlockMissing_30pct"] = (y2_obs, b2)
    amp = np.ones(T)
    amp[T_tr + 50 :] = 1.8
    regimes["SeasonalAmplitudeShock"] = (make_base(10) * amp[:, None] + rng.normal(0.0, 0.45, (T, 10)), None)
    b4 = make_base(10)
    sig2 = 0.25
    shocks = np.zeros((T, 10))
    for k in range(T):
        shocks[k] = math.sqrt(sig2) * rng.normal(0.0, 1.0, 10)
        sig2 = 0.04 + 0.22 * float(np.mean(shocks[k] ** 2)) + 0.72 * sig2
    regimes["GARCH_Contagion"] = (b4 + shocks, None)
    regimes["Bimodal_Mixture"] = (
        make_base(10) + rng.choice([-1.0, 1.0], (T, 10)) * 0.9 + rng.normal(0.0, 0.2, (T, 10)),
        None,
    )
    e6 = np.zeros((T, 10))
    for j in range(10):
        for k in range(3, T):
            e6[k, j] = 0.85 * e6[k - 1, j] - 0.35 * e6[k - 2, j] + 0.15 * e6[k - 3, j] + rng.normal(0, 0.35)
    regimes["AR3_Oscillation"] = (make_base(10) + e6, None)
    drift = np.cumsum(rng.normal(0.03, 0.20, (T, 10)), axis=0)
    drift[T_tr + 50 :] += np.arange(T_te - 50)[:, None] * 0.08 + 1.2
    regimes["PiecewiseDrift"] = (make_base(10) * 0.5 + drift, None)
    regimes["HighDim_N20"] = (make_base(20) + 0.35 * rng.standard_t(3.0, (T, 20)), None)

    alpha = 0.05
    L = 24
    # Warm up optional Numba JIT
    _w = ConformalMSSA(L=12).fit(np.sin(np.linspace(0, 10, 60))[:, None])
    _w.predict(1, alpha)
    _w.update(np.array([0.0]), alpha)

    methods = ["mSSA_Gaussian", "mSSA_Chebyshev", "ConformalMSSA", "ConformalMSSA_Joint"]
    agg = {m: defaultdict(list) for m in methods}

    for rname, (Y_in, Y_clean) in regimes.items():
        Y_tr = Y_in[:T_tr]
        Y_te = (Y_clean if Y_clean is not None else Y_in)[T_tr:]
        for label, uq in [("mSSA_Gaussian", "Gaussian"), ("mSSA_Chebyshev", "Chebyshev")]:
            pt, lo, hi, ms = _classical_mssa_baseline(Y_tr, Y_te, L=L, uq_method=uq, alpha=alpha)
            inside = (Y_te >= lo) & (Y_te <= hi)
            agg[label]["rmse"].append(float(np.sqrt(np.mean((Y_te - pt) ** 2))))
            agg[label]["mcov"].append(float(np.mean(inside)))
            agg[label]["jcov"].append(float(np.mean(np.all(inside, axis=1))))
            agg[label]["is95"].append(_winkler_score(Y_te, lo, hi, alpha))
            agg[label]["ms"].append(ms)

        for label, joint in [("ConformalMSSA", False), ("ConformalMSSA_Joint", True)]:
            t0 = time.perf_counter()
            mdl = ConformalMSSA(L=L).fit(Y_tr)
            pt, lo, hi = np.empty_like(Y_te), np.empty_like(Y_te), np.empty_like(Y_te)
            for k in range(T_te):
                r = mdl.predict(horizon=1, alpha=alpha, joint=joint)
                pt[k], lo[k], hi[k] = r.point[0], r.lower[0], r.upper[0]
                mdl.update(Y_te[k], alpha=alpha)
            ms = (time.perf_counter() - t0) * 1000.0
            inside = (Y_te >= lo) & (Y_te <= hi)
            agg[label]["rmse"].append(float(np.sqrt(np.mean((Y_te - pt) ** 2))))
            agg[label]["mcov"].append(float(np.mean(inside)))
            agg[label]["jcov"].append(float(np.mean(np.all(inside, axis=1))))
            agg[label]["is95"].append(_winkler_score(Y_te, lo, hi, alpha))
            agg[label]["ms"].append(ms)

    print(f"{'Method':<22} {'MeanRMSE':>9} {'MargCov95':>10} {'JointCov95':>11} {'MeanIS95':>10} {'MedMs':>8}")
    for m in methods:
        print(
            f"{m:<22} "
            f"{np.mean(agg[m]['rmse']):>9.4f} "
            f"{100 * np.mean(agg[m]['mcov']):>9.2f}% "
            f"{100 * np.mean(agg[m]['jcov']):>10.2f}% "
            f"{np.mean(agg[m]['is95']):>10.4f} "
            f"{np.median(agg[m]['ms']):>8.2f}"
        )


if __name__ == "__main__":
    main()
