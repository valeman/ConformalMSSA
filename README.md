# ConformalMSSA (`ConformalSSA`)

**Fast, distribution-free conformalized Multivariate & Univariate Singular Spectrum Analysis in pure NumPy (+ optional Numba).**

`ConformalMSSA` (also exported as `ConformalSSA`) re-engineers and extends MIT's `mSSA` (Agarwal, Alomar & Shah, *JMLR* 2022) and `SAMoSSA` (Alomar et al., *NeurIPS* 2023) to solve six structural limitations in classical SSA/mSSA implementations:

| Limitation in Classical `mSSA` / `SAMoSSA` | How `ConformalMSSA` Solves It |
|---|---|
| **Parametric Gaussian or loose Chebyshev UQ** (`mSSA`); **zero UQ** (`SAMoSSA`) | Distribution-free **volatility-standardized asymmetric conformal intervals**, recency-weighted quantiles (Barber et al., 2023), strictly causal online **Adaptive Conformal Inference (ACI)**, horizon-specific multi-step calibration, and **simultaneous cross-series joint max-norm bands** (`joint=True`). |
| **Three redundant dense SVDs** (`P`, `P[:-1]`, and squared residuals) | **Single-pass BLAS Gram-eigenvalue HSVT** (`P @ P.T`) + **closed-form $O(r^3 + Lr)$ ridge-stabilized LRF** eliminating the second and third SVDs and preventing verticality blow-up ($\|\pi\|_2 \to 1$). |
| **Head truncation bug** (`SAMoSSA` drops the newest $T \bmod L$ observations) | Strictly **tail-aligned** Page/Hankel trajectory construction keeping the most recent observations intact, with automatic Page vs. Hankel selection (`matrix_mode="auto"`). |
| **Mean-reversion collapse on trending / unit-root series** | Training-only causal validation for automatic **first-differencing** (`differencing="auto"`) plus Ridge-stabilized per-series **AR($p$)** residual modeling (`ar_order="auto"`). |
| **Naive or missing `NaN` handling** | Native `NaN` support via unbiased $1/p$-scaled HSVT + fast low-rank EM refinement, plus `.impute(alpha=...)` with conformal imputation intervals. |
| **Heavy dependency stack & slow runtime** | **Zero heavy dependencies** (NumPy stdlib core + optional Numba); maintained L1-cached sorted calibration rings and fused single-pass multi-alpha kernels run **1.6x–4.8x faster** than classical `mSSA`/`SAMoSSA` on real-world benchmarks. |

---

## Installation

```bash
pip install ConformalMSSA
```

With optional Numba acceleration (recommended for high-frequency streaming and large panels):

```bash
pip install "ConformalMSSA[fast]"
```

Or install directly from GitHub:

```bash
pip install git+https://github.com/valeman/ConformalMSSA.git
```

---

## Quickstart

### 1. Univariate Forecasting (`ConformalSSA`)

```python
import numpy as np
from conformal_mssa import ConformalSSA

t = np.arange(300, dtype=float)
y = np.sin(2 * np.pi * t / 24) + 0.03 * t + np.random.default_rng(0).standard_t(3, 300) * 0.25

model = ConformalSSA(season_length=24).fit(y[:240])

# Multi-step forecast with horizon-specific 95% conformal intervals
fc = model.predict(horizon=12, alpha=0.05)
print(fc.point.shape, fc.lower.shape, fc.upper.shape)  # (12,)

# Online rolling 1-step multi-alpha forecasting with strictly causal ACI updates
for obs in y[240:]:
    lo, hi, pt = model.predict_quantiles(horizon=1, alphas=(0.05, 0.10, 0.20, 0.50))
    model.update(obs, alpha=0.05)
```

### 2. Multivariate Panel Forecasting (Marginal & Simultaneous Joint Bands)

```python
import numpy as np
from conformal_mssa import ConformalMSSA

# Y has shape (T, N) — e.g. 400 time steps across 10 correlated series
Y = ...

model = ConformalMSSA(L=24).fit(Y[:300])

# Per-series 95% marginal intervals
res_marginal = model.predict(horizon=1, alpha=0.05, joint=False)

# Simultaneous 95% joint conformal band across ALL N series at once
res_joint = model.predict(horizon=1, alpha=0.05, joint=True)

# Strictly causal online update with new observation vector of shape (N,)
model.update(Y[300], alpha=0.05)
```

### 3. Missing-Data Imputation with Conformal Intervals

```python
Y_missing = Y[:300].copy()
Y_missing[50:70, 0] = np.nan  # contiguous sensor outage

model = ConformalMSSA(L=24).fit(Y_missing)
imp = model.impute(alpha=0.05)
# imp.imputed, imp.lower, imp.upper all have shape (300, N)
```

---

## Benchmark Results

All benchmarks below were evaluated strictly causally with frozen default hyperparameters (`0` faults across all datasets).

### 1. Unseen Out-of-Distribution Multivariate Panel Suite (8 Regimes, $N \in [10, 20]$, $T_{\text{train}}=400$, $T_{\text{test}}=150$, Target 95%)

Covers Pareto($\alpha=2.1$) heavy tails, 30% contiguous block outages, multiplicative seasonal amplitude surges, cross-series GARCH volatility contagion, bimodal mixture errors, persistent AR(3) oscillations, piecewise drift breaks, and high-dimensional $N=20$ panels:

| Method | Mean RMSE | 95% Marginal Cov | **95% Joint Cov (All $N$ Series)** | Mean IS95 (Lower = Better) |
|---|---:|---:|---:|---:|
| MIT `mSSA` (Gaussian UQ) | 1.0889 | 60.32% | 5.25% | 11.7118 |
| MIT `mSSA` (Chebyshev UQ) | 1.0889 | 88.85% | 46.67% | 7.0303 |
| MIT `SAMoSSA` (+ Gaussian UQ) | 1.0193 | 94.01% | 54.67% | 4.6078 |
| **`ConformalMSSA` (Marginal)** | **0.8205** | **95.35%** | 60.75% | **4.2575** |
| **`ConformalMSSA` (`joint=True`)** | **0.8205** | 99.48% | **95.42%** | 5.9580 |

### 2. Real-World Forecasting Benchmarks Across 743 Datasets (7 Domains, 4 Quantile Levels: 95%, 90%, 80%, 50%)

Evaluated on rolling 1-step multi-alpha forecasting (Weighted Interval Score relative to `ConformalNaive` = `Rel-WIS`, `MASE`, empirical 95% / 90% coverage, `% datasets with |Cov95 - 95%| > 5pp`, and total single-thread wall-clock time):

#### Unseen Sealed Lockbox (128 Canonical Datasets, 7 Pillars)

| Method | Faults | Geom Rel-WIS | Med Rel-WIS | Med MASE | 95% Cov | 90% Cov | Off > 5pp | Total Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ConformalNaive` | 0 | 1.0000 | 1.0000 | 0.9313 | 95.05% | 90.72% | 26.6% | 0.41 s |
| MIT `mSSA` (Gaussian) | 0 | 1.0394 | 0.9107 | 0.8344 | 65.88% | 60.18% | 84.4% | 1.49 s |
| MIT `mSSA` (Chebyshev) | 0 | 1.0013 | 0.9140 | 0.8344 | 85.33% | 79.00% | 57.0% | 1.47 s |
| MIT `SAMoSSA` | 0 | 0.9430 | 0.7797 | 0.7749 | 93.30% | 90.07% | 32.0% | 3.04 s |
| **`ConformalSSA`** | **0** | **0.5393** | **0.6986** | **0.6049** | **95.42%** | **90.64%** | **4.7%** | **0.93 s** |

#### Unseen Strictly Post-Cutoff Real-World Corpus (407 Datasets)

| Method | Faults | Geom Rel-WIS | Med Rel-WIS | Med MASE | 95% Cov | 90% Cov | Off > 5pp | Total Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ConformalNaive` | 0 | 1.0000 | 1.0000 | 1.4212 | 93.57% | 88.32% | 39.3% | 0.63 s |
| MIT `mSSA` (Gaussian) | 0 | 1.2993 | 1.2013 | 1.4358 | 60.26% | 55.03% | 84.0% | 3.38 s |
| MIT `mSSA` (Chebyshev) | 0 | 1.2399 | 1.1817 | 1.4358 | 80.41% | 73.39% | 69.8% | 3.29 s |
| MIT `SAMoSSA` | 0 | 1.1330 | 1.0174 | 1.2358 | 91.25% | 87.87% | 47.7% | 8.95 s |
| **`ConformalSSA`** | **0** | **0.5979** | **0.7924** | **1.0125** | **95.50%** | **90.85%** | **7.9%** | **1.86 s** |

#### Multi-Horizon Static Forecast ($h=12$ on 128 Sealed Lockbox Datasets)

| Method | Median Scaled IS95 (Lower = Better) | 95% Coverage |
|---|---:|---:|
| MIT `mSSA` (Gaussian) | 10.1630 | 72.53% |
| MIT `mSSA` (Chebyshev) | 15.8312 | 83.20% |
| MIT `SAMoSSA` | 11.8966 | 90.89% |
| **`ConformalSSA`** | **5.8334** (`-42.6%` to `-63.2%`) | **93.29%** |

### 3. Reproducible Benchmark Script

Run the multivariate stress suite locally:

```bash
python benchmarks/run_benchmarks.py
```

---

## Citation

If you use `ConformalMSSA` in academic work or production systems, please cite:

```bibtex
@software{manokhin2026conformalmssa,
  author       = {Manokhin, Valery},
  title        = {ConformalMSSA: Fast, Distribution-Free Conformalized Multivariate and Univariate Singular Spectrum Analysis},
  year         = {2026},
  version      = {0.1.0},
  license      = {MIT},
  url          = {https://github.com/valeman/ConformalMSSA}
}
```

## License

MIT License. Copyright (c) 2026 Valery Manokhin.
