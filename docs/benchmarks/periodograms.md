# Periodograms

Wall-clock cost of one `harv.periodogram.periodogram` call for a single
source, under `jax.jit`, by model, prior mode, number of observations,
number of trial frequencies, and number of harmonics.

:::{note}
Generated from committed results; not rebuilt with the docs. See
{doc}`running-the-benchmarks`.
:::

## Run metadata

| device | date | platform | jax | harv | float64 |
|---|---|---|---|---|---|
| CPU (Intel(R) Xeon(R) w5-3435X) | 2027-01-01 | Linux / py3.14.5 | 0.11.2 | 0.2.1.dev195+g0fac1844b | yes |
| GPU (NVIDIA RTX 6000 Ada Generation) | 2027-01-01 | Linux / py3.14.5 | 0.11.2 | 0.2.1.dev195+g0fac1844b | yes |

`flat` is a fixed Gaussian amplitude prior, `period_dependent` a
`LinearPriorCallable` resolved at every trial period, and `profile` is
`prior=False` (amplitudes maximized). `eager` is the median of calling
`periodogram` directly, without `jax.jit`, at the baseline value of the
axis, after a first call has compiled the scan: that is what each call
in a plain Python loop over same-shape sources costs. The difference
from the jitted time is per-op dispatch of the code around the scan, plus
padding: a direct call pads the trial grid so that grids of similar length
share one compiled scan (10,000 periods become 12,288), and a jitted call
does not. `slope` is the log-log exponent of the
jitted times. † marks a profile-mode cell where `periodogram` lowered
`n_terms` to keep the trial model overdetermined, so it timed fewer
harmonics than the cell asked for; those cells are left out of `slope`
and the figures.

## Scaling with number of observations

Held at `n_grid=10,000`, `n_terms=2`.

**CPU (Intel(R) Xeon(R) w5-3435X)**

| series | 8 | 16 | 32 | 64 | 128 | 256 | slope | eager @ 64 |
|---|---|---|---|---|---|---|---|---|
| FourierRV flat | 11.8 ms | 15.5 ms | 18.4 ms | 25.4 ms | 36.9 ms | 65.4 ms | 0.47 | 37.0 ms |
| FourierRV period_dependent | 11.1 ms | 14.6 ms | 19.0 ms | 22.5 ms | 36.9 ms | 61.6 ms | 0.48 | 37.0 ms |
| FourierRV profile | 28.4 ms † | 62.5 ms | 69.1 ms | 84.7 ms | 110.4 ms | 174.2 ms | 0.36 | 101.7 ms |
| FourierAstrometry flat | 37.6 ms | 39.7 ms | 52.5 ms | 90.7 ms | 173.1 ms | 276.2 ms | 0.62 | 130.9 ms |
| FourierAstrometry period_dependent | 47.8 ms | 44.5 ms | 59.5 ms | 92.1 ms | 162.3 ms | 276.0 ms | 0.54 | 144.8 ms |
| FourierAstrometry profile | 87.2 ms † | 124.5 ms † | 256.3 ms | 308.4 ms | 386.1 ms | 562.5 ms | 0.37 | 374.6 ms |

**GPU (NVIDIA RTX 6000 Ada Generation)**

| series | 8 | 16 | 32 | 64 | 128 | 256 | slope | eager @ 64 |
|---|---|---|---|---|---|---|---|---|
| FourierRV flat | 0.4 ms | 0.4 ms | 0.4 ms | 0.5 ms | 0.6 ms | 0.9 ms | 0.25 | 7.7 ms |
| FourierRV period_dependent | 0.4 ms | 0.4 ms | 0.4 ms | 0.5 ms | 0.6 ms | 0.9 ms | 0.25 | 14.8 ms |
| FourierRV profile | 13.0 ms † | 18.3 ms | 19.4 ms | 8.62 s | 8.54 s | 8.51 s | 2.65 | 10.56 s |
| FourierAstrometry flat | 0.9 ms | 1.0 ms | 1.2 ms | 1.5 ms | 2.0 ms | 3.1 ms | 0.37 | 13.7 ms |
| FourierAstrometry period_dependent | 2.0 ms | 1.7 ms | 2.2 ms | 2.2 ms | 2.8 ms | 3.9 ms | 0.20 | 37.1 ms |
| FourierAstrometry profile | 28.3 ms † | 33.6 ms † | 53.1 ms | 15.23 s | 15.74 s | 16.20 s | 2.48 | 18.73 s |

![number of observations](figures/periodogram-n_obs.png)

## Scaling with number of trial frequencies

Held at `n_obs=64`, `n_terms=2`.

**CPU (Intel(R) Xeon(R) w5-3435X)**

| series | 1,000 | 10,000 | 100,000 | slope | eager @ 10,000 |
|---|---|---|---|---|---|
| FourierRV flat | 5.3 ms | 25.4 ms | 143.7 ms | 0.72 | 37.0 ms |
| FourierRV period_dependent | 5.5 ms | 22.5 ms | 145.0 ms | 0.71 | 37.0 ms |
| FourierRV profile | 11.7 ms | 84.7 ms | 683.4 ms | 0.88 | 101.7 ms |
| FourierAstrometry flat | 19.6 ms | 90.7 ms | 639.3 ms | 0.76 | 130.9 ms |
| FourierAstrometry period_dependent | 19.6 ms | 92.1 ms | 697.2 ms | 0.78 | 144.8 ms |
| FourierAstrometry profile | 46.3 ms | 308.4 ms | 2.79 s | 0.89 | 374.6 ms |

**GPU (NVIDIA RTX 6000 Ada Generation)**

| series | 1,000 | 10,000 | 100,000 | slope | eager @ 10,000 |
|---|---|---|---|---|---|
| FourierRV flat | 0.3 ms | 0.5 ms | 3.0 ms | 0.52 | 7.7 ms |
| FourierRV period_dependent | 0.4 ms | 0.5 ms | 3.0 ms | 0.45 | 14.8 ms |
| FourierRV profile | 862.3 ms | 8.62 s | 86.19 s | 1.00 | 10.56 s |
| FourierAstrometry flat | 0.7 ms | 1.5 ms | 10.2 ms | 0.57 | 13.7 ms |
| FourierAstrometry period_dependent | 0.7 ms | 2.2 ms | 19.1 ms | 0.72 | 37.1 ms |
| FourierAstrometry profile | 1.52 s | 15.23 s | 152.31 s | 1.00 | 18.73 s |

![number of trial frequencies](figures/periodogram-n_grid.png)

## Scaling with number of Fourier harmonics `n_terms`

Held at `n_grid=10,000`, `n_obs=64`.

**CPU (Intel(R) Xeon(R) w5-3435X)**

| series | 1 | 2 | 3 | 4 | slope | eager @ 2 |
|---|---|---|---|---|---|---|
| FourierRV flat | 15.4 ms | 25.4 ms | 41.0 ms | 46.8 ms | 0.83 | 37.0 ms |
| FourierRV period_dependent | 15.6 ms | 22.5 ms | 42.3 ms | 56.0 ms | 0.94 | 37.0 ms |
| FourierRV profile | 47.1 ms | 84.7 ms | 128.6 ms | 169.1 ms | 0.92 | 101.7 ms |
| FourierAstrometry flat | 63.1 ms | 90.7 ms | 118.4 ms | 139.2 ms | 0.57 | 130.9 ms |
| FourierAstrometry period_dependent | 64.3 ms | 92.1 ms | 120.5 ms | 140.8 ms | 0.57 | 144.8 ms |
| FourierAstrometry profile | 171.0 ms | 308.4 ms | 459.2 ms | 672.9 ms | 0.97 | 374.6 ms |

**GPU (NVIDIA RTX 6000 Ada Generation)**

| series | 1 | 2 | 3 | 4 | slope | eager @ 2 |
|---|---|---|---|---|---|---|
| FourierRV flat | 0.4 ms | 0.5 ms | 0.6 ms | 0.9 ms | 0.65 | 7.7 ms |
| FourierRV period_dependent | 0.4 ms | 0.5 ms | 0.6 ms | 1.2 ms | 0.75 | 14.8 ms |
| FourierRV profile | 6.20 s | 8.62 s | 11.05 s | 12.32 s | 0.51 | 10.56 s |
| FourierAstrometry flat | 1.1 ms | 1.5 ms | 2.5 ms | 3.4 ms | 0.84 | 13.7 ms |
| FourierAstrometry period_dependent | 1.5 ms | 2.2 ms | 5.0 ms | 6.5 ms | 1.10 | 37.1 ms |
| FourierAstrometry profile | 13.01 s | 15.23 s | 19.09 s | 23.50 s | 0.42 | 18.73 s |

![number of Fourier harmonics `n_terms`](figures/periodogram-n_terms.png)

## First-call compile cost

Median of `cold - warm` across every cell, the cold call against a cleared
JIT cache. Paid once per distinct data shape, whether or not the caller
wraps `periodogram` in `jax.jit`.

| device | compile |
|---|---|
| CPU (Intel(R) Xeon(R) w5-3435X) | 343.0 ms |
| GPU (NVIDIA RTX 6000 Ada Generation) | 561.5 ms |
