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
| FourierRV flat | 13.1 ms | 14.5 ms | 16.6 ms | 22.7 ms | 36.9 ms | 58.4 ms | 0.44 | 35.3 ms |
| FourierRV period_dependent | 13.0 ms | 16.1 ms | 17.6 ms | 23.6 ms | 36.1 ms | 60.6 ms | 0.43 | 40.8 ms |
| FourierRV profile | 28.4 ms † | 60.8 ms | 67.6 ms | 85.1 ms | 111.7 ms | 177.5 ms | 0.38 | 106.4 ms |
| FourierAstrometry flat | 28.4 ms | 31.0 ms | 42.6 ms | 77.3 ms | 137.7 ms | 257.0 ms | 0.66 | 114.2 ms |
| FourierAstrometry period_dependent | 39.1 ms | 38.1 ms | 43.9 ms | 77.8 ms | 144.6 ms | 252.0 ms | 0.57 | 121.8 ms |
| FourierAstrometry profile | 83.6 ms † | 126.5 ms † | 252.4 ms | 294.8 ms | 382.4 ms | 560.0 ms | 0.38 | 356.7 ms |

![number of observations](figures/periodogram-n_obs.png)

## Scaling with number of trial frequencies

Held at `n_obs=64`, `n_terms=2`.

**CPU (Intel(R) Xeon(R) w5-3435X)**

| series | 1,000 | 10,000 | 100,000 | slope | eager @ 10,000 |
|---|---|---|---|---|---|
| FourierRV flat | 5.3 ms | 22.7 ms | 142.8 ms | 0.71 | 35.3 ms |
| FourierRV period_dependent | 5.5 ms | 23.6 ms | 145.1 ms | 0.71 | 40.8 ms |
| FourierRV profile | 12.2 ms | 85.1 ms | 684.9 ms | 0.88 | 106.4 ms |
| FourierAstrometry flat | 17.5 ms | 77.3 ms | 612.5 ms | 0.77 | 114.2 ms |
| FourierAstrometry period_dependent | 16.0 ms | 77.8 ms | 654.3 ms | 0.81 | 121.8 ms |
| FourierAstrometry profile | 48.7 ms | 294.8 ms | 2.79 s | 0.88 | 356.7 ms |

![number of trial frequencies](figures/periodogram-n_grid.png)

## Scaling with number of Fourier harmonics `n_terms`

Held at `n_grid=10,000`, `n_obs=64`.

**CPU (Intel(R) Xeon(R) w5-3435X)**

| series | 1 | 2 | 3 | 4 | slope | eager @ 2 |
|---|---|---|---|---|---|---|
| FourierRV flat | 15.2 ms | 22.7 ms | 39.5 ms | 50.6 ms | 0.89 | 35.3 ms |
| FourierRV period_dependent | 15.2 ms | 23.6 ms | 39.6 ms | 58.6 ms | 0.96 | 40.8 ms |
| FourierRV profile | 47.4 ms | 85.1 ms | 133.3 ms | 170.5 ms | 0.93 | 106.4 ms |
| FourierAstrometry flat | 51.4 ms | 77.3 ms | 94.1 ms | 119.2 ms | 0.59 | 114.2 ms |
| FourierAstrometry period_dependent | 49.4 ms | 77.8 ms | 100.0 ms | 119.3 ms | 0.64 | 121.8 ms |
| FourierAstrometry profile | 163.8 ms | 294.8 ms | 456.0 ms | 668.8 ms | 1.00 | 356.7 ms |

![number of Fourier harmonics `n_terms`](figures/periodogram-n_terms.png)

## First-call compile cost

Median of `cold - warm` across every cell, the cold call against a cleared
JIT cache. Paid once per distinct data shape, whether or not the caller
wraps `periodogram` in `jax.jit`.

| device | compile |
|---|---|
| CPU (Intel(R) Xeon(R) w5-3435X) | 357.3 ms |
