# Rejection sampling

Wall-clock scaling of harv's `RejectionSampler`
across model parameterizations, dataset sizes, prior library sizes, and
`batch_size`. Every number here is measured, not modelled.

:::{note}
This page is generated from committed benchmark results and is **not**
rebuilt when the docs build — ReadTheDocs has no GPU. To regenerate it, see
{doc}`running-the-benchmarks`.
:::

## Run metadata

| device | date | platform | jax | harv | float64 | top_k |
|---|---|---|---|---|---|---|
| CPU (Intel(R) Xeon(R) w5-3435X) | 2027-01-01 | Linux / py3.14.5 | 0.11.2 | 0.2.1.dev195+g0fac1844b | yes | 256 |
| GPU (NVIDIA RTX 6000 Ada Generation) | 2027-01-01 | Linux / py3.14.5 | 0.11.2 | 0.2.1.dev195+g0fac1844b | yes | 256 |

All cells use `top_k` selection, which gives a static output shape so that
timings are not contaminated by recompilation as the accepted-sample count
changes (see the Top-K selection section of the design spec).

## What the numbers say

Computed from the results in this page, on the hardware above. The
interpretation is fixed; the figures are not, so regenerating on your
own machine ({doc}`running-the-benchmarks`) updates them rather than
contradicting them.

### The GPU advantage grows with library size

CPU time divided by GPU time is 0.9-8.0x at `M=1e4` and 25.3-65.5x at `M=1e7`. The reason is in the
slopes: cost is near-linear in `M` on CPU and clearly sublinear on
GPU, because a small library cannot fill the device. Below roughly
`M=1e5` a GPU call is dominated by fixed cost, not by work — the smallest warm call measured here is 14 ms on GPU against 24 ms on CPU.

**Consequence for population runs.** That floor is paid once per
source. Millions of sources at small `M` spend most of their time in
per-call overhead, so a GPU pays off through *bigger libraries*, not
through more calls. See {doc}`/at-scale`.

### Throughput, in millions of prior samples per second

Sustained rate at `M=1e7`, `n_obs=64`, in-memory library.
This is the number to plan a run from.

| parameterization | CPU (Intel(R) Xeon(R) w5-3435X) | GPU (NVIDIA RTX 6000 Ada Generation) |
|---|---|---|
| StandardRV | 0.97 | 30.1 |
| SqrtEccRV | 0.96 | 29.5 |
| FourierRV | 0.60 | 32.5 |
| StandardAstrometry | 0.62 | 15.7 |
| ThieleInnesAstrometry | 0.13 | 6.7 |
| FourierAstrometry | 0.16 | 10.6 |

The spread across parameterizations is real work, not noise: the
astrometric models carry more linear columns than the RV ones, and the
Thiele-Innes variant also integrates its exact prior numerically. The
sampler skips that integral for samples with negligible likelihood, so
the cost depends on the data. With very few observations almost no
sample is negligible, so small `n_obs` can cost more than large `n_obs`,
and the Thiele-Innes `slope` in `n_obs` is not a power law. See
`skip_negligible_samples` in {doc}`/at-scale`.

### The speedup is free

Across all 66 cells measured on both devices, the largest relative
difference in `ln_Z_int_ess` is 2.8e-10. Both runs pin float64,
and the GPU is not trading accuracy for speed — it is the same
arithmetic, faster.

### How much `batch_size` matters

- **CPU (Intel(R) Xeon(R) w5-3435X)**: slowest/fastest `batch_size` at fixed `M` spans 1.13-1.21x.
- **GPU (NVIDIA RTX 6000 Ada Generation)**: slowest/fastest `batch_size` at fixed `M` spans 1.13-1.28x.

This inverts the guidance the design spec used to give. Setting
`batch_size = n_prior_samples` on GPU is not the lever it was
assumed to be; the device is already saturated at far smaller
batches.
The knob sets the working-set size of the `(batch, n_obs, n_linear)`
intermediate.

:::{warning}
Every CPU cell here is a **single process on an otherwise idle node**, so
these are per-core ceilings, not per-node predictions. Under many-rank
contention the optimum moves *down*, because ranks compete for memory
bandwidth — a large batch that wins alone can starve a full node. Measure
it under the contention you will actually run. See {doc}`/at-scale`.
:::

### Streaming from HDF5 costs the GPU much more than the CPU

- **CPU (Intel(R) Xeon(R) w5-3435X)**: 1.06-1.25x of the in-memory time.
- **GPU (NVIDIA RTX 6000 Ada Generation)**: 1.65-2.16x of the in-memory time.

The absolute I/O cost is similar; what differs is what it is
competing with. On CPU the compute is slow enough to hide the
reads. On GPU the compute is fast enough that the reads become
the run.
Keep the library in memory whenever it fits, and reserve the HDF5 path
for libraries that genuinely cannot.

### Compilation is a per-shape tax, and it is higher on GPU

- **CPU (Intel(R) Xeon(R) w5-3435X)**: 2.1-5.3 s per distinct input shape.
- **GPU (NVIDIA RTX 6000 Ada Generation)**: 4.4-11.0 s per distinct input shape.

Paid once per shape, so a population loop over identically-shaped data
amortizes it to nothing — and a catalog with a different epoch count per
source pays it *per source*, which is why bucketing epoch counts is the
first thing to do with real astrometry. See {doc}`/at-scale`.

## Scaling with number of observations

Varying number of observations.
All other axes are held at the baseline: `n_obs=64`, `M=1e6`, `batch_size=1e5`, in-memory cache.

**CPU (Intel(R) Xeon(R) w5-3435X)** — median wall time

| parameterization | 8 | 16 | 32 | 64 | 128 | 256 | slope |
|---|---|---|---|---|---|---|---|
| FourierAstrometry | 2.47 s | 2.87 s | 3.93 s | 6.20 s | 11.45 s | 20.16 s | +0.62 |
| FourierRV | 784.1 ms | 927.8 ms | 1.22 s | 1.70 s | 2.61 s | 4.23 s | +0.49 |
| SqrtEccRV | 607.2 ms | 645.3 ms | 808.5 ms | 1.04 s | 1.52 s | 2.43 s | +0.40 |
| StandardAstrometry | 801.5 ms | 876.8 ms | 1.14 s | 1.63 s | 2.50 s | 4.31 s | +0.49 |
| StandardRV | 601.7 ms | 645.4 ms | 795.1 ms | 1.03 s | 1.50 s | 2.41 s | +0.40 |
| ThieleInnesAstrometry | 59.93 s | 5.47 s | 6.45 s | 6.89 s | 9.84 s | 12.88 s | -0.24 |

**GPU (NVIDIA RTX 6000 Ada Generation)** — median wall time

| parameterization | 8 | 16 | 32 | 64 | 128 | 256 | slope |
|---|---|---|---|---|---|---|---|
| FourierAstrometry | 63.8 ms | 68.4 ms | 80.4 ms | 112.0 ms | 174.8 ms | 280.8 ms | +0.44 |
| FourierRV | 25.4 ms | 28.6 ms | 34.8 ms | 48.5 ms | 71.8 ms | 89.2 ms | +0.39 |
| SqrtEccRV | 40.1 ms | 41.6 ms | 53.6 ms | 51.4 ms | 76.6 ms | 124.7 ms | +0.31 |
| StandardAstrometry | 42.9 ms | 47.6 ms | 57.3 ms | 88.0 ms | 133.2 ms | 225.7 ms | +0.49 |
| StandardRV | 25.3 ms | 29.8 ms | 38.6 ms | 50.5 ms | 75.1 ms | 125.6 ms | +0.46 |
| ThieleInnesAstrometry | 2.26 s | 137.9 ms | 158.3 ms | 180.8 ms | 221.5 ms | 351.5 ms | -0.32 |

**Speedup** — CPU (Intel(R) Xeon(R) w5-3435X) / GPU (NVIDIA RTX 6000 Ada Generation) (>1 means GPU (NVIDIA RTX 6000 Ada Generation) is faster)

| parameterization | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| FourierAstrometry | 38.7x | 42.0x | 48.9x | 55.4x | 65.5x | 71.8x |
| FourierRV | 30.9x | 32.5x | 35.0x | 35.1x | 36.3x | 47.5x |
| SqrtEccRV | 15.1x | 15.5x | 15.1x | 20.2x | 19.8x | 19.5x |
| StandardAstrometry | 18.7x | 18.4x | 19.9x | 18.5x | 18.8x | 19.1x |
| StandardRV | 23.8x | 21.6x | 20.6x | 20.3x | 20.0x | 19.2x |
| ThieleInnesAstrometry | 26.5x | 39.7x | 40.7x | 38.1x | 44.4x | 36.6x |

`slope` is the exponent of a log-log least-squares fit: 1.0 is linear
in number of observations, 0.0 is free.

![Scaling with number of observations](figures/rejection-n_obs.png)

## Scaling with prior library size

Varying prior library size $M$.
All other axes are held at the baseline: `n_obs=64`, `M=1e6`, `batch_size=1e5`, in-memory cache.

**CPU (Intel(R) Xeon(R) w5-3435X)** — median wall time

| parameterization | 10000 | 100000 | 1000000 | 10000000 | slope |
|---|---|---|---|---|---|
| FourierAstrometry | 112.1 ms | 703.1 ms | 6.20 s | 61.59 s | +0.92 |
| FourierRV | 30.2 ms | 185.8 ms | 1.70 s | 16.72 s | +0.92 |
| SqrtEccRV | 24.5 ms | 115.8 ms | 1.04 s | 10.37 s | +0.88 |
| StandardAstrometry | 38.1 ms | 212.1 ms | 1.63 s | 16.11 s | +0.88 |
| StandardRV | 23.6 ms | 117.4 ms | 1.03 s | 10.26 s | +0.89 |
| ThieleInnesAstrometry | 206.9 ms | 806.9 ms | 6.89 s | 76.90 s | +0.86 |

**GPU (NVIDIA RTX 6000 Ada Generation)** — median wall time

| parameterization | 10000 | 100000 | 1000000 | 10000000 | slope |
|---|---|---|---|---|---|
| FourierAstrometry | 14.5 ms | 23.9 ms | 112.0 ms | 940.2 ms | +0.61 |
| FourierRV | 17.1 ms | 20.0 ms | 48.5 ms | 307.3 ms | +0.41 |
| SqrtEccRV | 25.9 ms | 19.6 ms | 51.4 ms | 339.5 ms | +0.38 |
| StandardAstrometry | 21.2 ms | 27.5 ms | 88.0 ms | 636.4 ms | +0.49 |
| StandardRV | 15.4 ms | 19.0 ms | 50.5 ms | 332.7 ms | +0.44 |
| ThieleInnesAstrometry | 26.0 ms | 42.2 ms | 180.8 ms | 1.49 s | +0.59 |

**Speedup** — CPU (Intel(R) Xeon(R) w5-3435X) / GPU (NVIDIA RTX 6000 Ada Generation) (>1 means GPU (NVIDIA RTX 6000 Ada Generation) is faster)

| parameterization | 10000 | 100000 | 1000000 | 10000000 |
|---|---|---|---|---|
| FourierAstrometry | 7.8x | 29.4x | 55.4x | 65.5x |
| FourierRV | 1.8x | 9.3x | 35.1x | 54.4x |
| SqrtEccRV | 0.9x | 5.9x | 20.2x | 30.5x |
| StandardAstrometry | 1.8x | 7.7x | 18.5x | 25.3x |
| StandardRV | 1.5x | 6.2x | 20.3x | 30.9x |
| ThieleInnesAstrometry | 8.0x | 19.1x | 38.1x | 51.8x |

`slope` is the exponent of a log-log least-squares fit: 1.0 is linear
in prior library size $M$, 0.0 is free.

![Scaling with prior library size](figures/rejection-n_prior_samples.png)

## Effect of `batch_size`

Varying `batch_size`.
All other axes are held at the baseline: `n_obs=64`, `M=1e6`, `batch_size=1e5`, in-memory cache.

**CPU (Intel(R) Xeon(R) w5-3435X)** — median wall time

| parameterization | 10000 | 100000 | 1000000 | slope |
|---|---|---|---|---|
| StandardAstrometry | 1.50 s | 1.63 s | 1.76 s | +0.03 |
| StandardAstrometry M=10,000,000 | 14.92 s | 16.11 s | 14.21 s | -0.01 |
| StandardRV | 1.05 s | 1.03 s | 895.9 ms | -0.03 |
| StandardRV M=10,000,000 | 10.59 s | 10.26 s | 8.74 s | -0.04 |

**GPU (NVIDIA RTX 6000 Ada Generation)** — median wall time

| parameterization | 10000 | 100000 | 1000000 | slope |
|---|---|---|---|---|
| StandardAstrometry | 97.7 ms | 88.0 ms | 76.6 ms | -0.05 |
| StandardAstrometry M=10,000,000 | 720.2 ms | 636.4 ms | 642.9 ms | -0.02 |
| StandardRV | 58.5 ms | 50.5 ms | 51.3 ms | -0.03 |
| StandardRV M=10,000,000 | 400.7 ms | 332.7 ms | 349.8 ms | -0.03 |

**Speedup** — CPU (Intel(R) Xeon(R) w5-3435X) / GPU (NVIDIA RTX 6000 Ada Generation) (>1 means GPU (NVIDIA RTX 6000 Ada Generation) is faster)

| parameterization | 10000 | 100000 | 1000000 |
|---|---|---|---|
| StandardAstrometry | 15.3x | 18.5x | 22.9x |
| StandardAstrometry M=10,000,000 | 20.7x | 25.3x | 22.1x |
| StandardRV | 17.9x | 20.3x | 17.5x |
| StandardRV M=10,000,000 | 26.4x | 30.9x | 25.0x |

`slope` is the exponent of a log-log least-squares fit: 1.0 is linear
in `batch_size`, 0.0 is free.

![Effect of `batch_size`](figures/rejection-batch_size.png)

## In-memory library vs streamed HDF5 cache

Varying prior-cache backend.
All other axes are held at the baseline: `n_obs=64`, `M=1e6`, `batch_size=1e5`, in-memory cache.

**CPU (Intel(R) Xeon(R) w5-3435X)** — median wall time

| parameterization | hdf5 | memory |
|---|---|---|
| StandardAstrometry | 2.02 s | 1.63 s |
| StandardAstrometry M=10,000,000 | 20.10 s | 16.11 s |
| StandardRV | 1.11 s | 1.03 s |
| StandardRV M=10,000,000 | 10.83 s | 10.26 s |

**GPU (NVIDIA RTX 6000 Ada Generation)** — median wall time

| parameterization | hdf5 | memory |
|---|---|---|
| StandardAstrometry | 149.5 ms | 88.0 ms |
| StandardAstrometry M=10,000,000 | 1.24 s | 636.4 ms |
| StandardRV | 83.4 ms | 50.5 ms |
| StandardRV M=10,000,000 | 717.3 ms | 332.7 ms |

**Speedup** — CPU (Intel(R) Xeon(R) w5-3435X) / GPU (NVIDIA RTX 6000 Ada Generation) (>1 means GPU (NVIDIA RTX 6000 Ada Generation) is faster)

| parameterization | hdf5 | memory |
|---|---|---|
| StandardAstrometry | 13.5x | 18.5x |
| StandardAstrometry M=10,000,000 | 16.3x | 25.3x |
| StandardRV | 13.3x | 20.3x |
| StandardRV M=10,000,000 | 15.1x | 30.9x |

## First-call compile cost

Median of `cold - warm` across every cell, where the cold call runs against
a cleared JIT cache. This is compilation plus one execution minus one
execution, so it estimates compile time alone.

The type-check hooks were on for CPU (Intel(R) Xeon(R) w5-3435X) and GPU (NVIDIA RTX 6000 Ada Generation). They add to the
compile time, usually by less than 15%, and a few milliseconds at most to
each call made outside `jax.jit`, such as `RejectionSampler.run` or the
`eager` periodogram timings. Jitted calls are not affected.

| parameterization | CPU (Intel(R) Xeon(R) w5-3435X) | GPU (NVIDIA RTX 6000 Ada Generation) |
|---|---|---|
| FourierAstrometry | 2.63 s | 4.37 s |
| FourierRV | 2.05 s | 5.07 s |
| SqrtEccRV | 2.61 s | 5.57 s |
| StandardAstrometry | 2.64 s | 6.38 s |
| StandardRV | 2.40 s | 5.14 s |
| ThieleInnesAstrometry | 5.35 s | 11.03 s |

Compile cost is paid once per distinct input shape. In a population loop
over many sources with identical data shapes it is amortized to nothing;
for a single one-off fit it can dominate.
