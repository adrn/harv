# Running the benchmarks

How to regenerate {doc}`rejection` and {doc}`periodograms`. This is a developer page:
the benchmarks are not part of the test suite and never run on CI.

## Quick reference

The full sequence, both benchmarks on both devices. Each benchmark writes to its own
folder under `benchmarks/results/` and each report reads only its own folder, so either
half can be re-run alone; see {ref}`rejection-sampler-benchmark` and
{ref}`periodogram-benchmark` below.

```bash
# One-time: install the benchmark tooling. `bench-cuda` adds CUDA-enabled jaxlib and
# is what makes the GPU run a GPU run; it is a no-op off Linux, so this one command
# is correct everywhere. Drop it if you only want CPU numbers.
uv sync --group bench --group bench-cuda

# Confirm JAX actually sees the GPU -- you should see a CudaDevice:
uv run --no-sync python -c "import jax; print(jax.devices())"

# Verify the harness works (~30 s, 24 tiny cells across both benchmarks, exercises
# the whole pipeline). Writes outside benchmarks/results/ so it cannot contaminate a
# real run, and renders to its own files so it cannot overwrite the committed pages.
HARV_NO_TYPECHECK=1 uv run --no-sync pytest \
    benchmarks/test_rejection_scaling.py benchmarks/test_periodogram_scaling.py \
    --bench --bench-smoke --benchmark-json=benchmarks/smoke/smoke.json
uv run --no-sync python benchmarks/report.py \
    --results benchmarks/smoke --out benchmarks/smoke/rejection.md --include-smoke
uv run --no-sync python benchmarks/report_periodogram.py \
    --results benchmarks/smoke --out benchmarks/smoke/periodograms.md --include-smoke

# Clear out old runs: each report merges EVERY *.json in its results folder.
rm -f benchmarks/results/rejection/*.json benchmarks/results/periodogram/*.json

# Rejection sampler (about an hour on the CPU, 10 minutes on the GPU).
HARV_NO_TYPECHECK=1 JAX_PLATFORMS=cpu uv run --no-sync pytest \
    benchmarks/test_rejection_scaling.py --bench --bench-expect=cpu \
    --benchmark-json=benchmarks/results/rejection/cpu.json
HARV_NO_TYPECHECK=1 uv run --no-sync pytest \
    benchmarks/test_rejection_scaling.py --bench --bench-expect=gpu \
    --benchmark-json=benchmarks/results/rejection/gpu.json

# Periodogram (about 3 minutes on the CPU, 50 minutes on the GPU).
HARV_NO_TYPECHECK=1 JAX_PLATFORMS=cpu uv run --no-sync pytest \
    benchmarks/test_periodogram_scaling.py --bench --bench-expect=cpu \
    --benchmark-json=benchmarks/results/periodogram/cpu.json
HARV_NO_TYPECHECK=1 uv run --no-sync pytest \
    benchmarks/test_periodogram_scaling.py --bench --bench-expect=gpu \
    --benchmark-json=benchmarks/results/periodogram/gpu.json

# Regenerate both docs pages and their figures.
uv run --no-sync python benchmarks/report.py
uv run --no-sync python benchmarks/report_periodogram.py

git add benchmarks/results docs/benchmarks
```

## Running both CPU and GPU from one install

One environment is enough. Installing CUDA-enabled jaxlib keeps the CPU backend, and
`JAX_PLATFORMS` selects the backend for each run:

| Run | Command prefix | Backend |
|---|---|---|
| CPU | `JAX_PLATFORMS=cpu` | CPU, even with a working GPU present |
| GPU | *(nothing)* | GPU, because JAX prefers it when visible |

So the CPU and GPU runs of each benchmark in the quick reference differ by exactly that
one variable, and all of them come from the single
`uv sync --group bench --group bench-cuda`.

Each run also passes `--bench-expect`, which checks `jax.default_backend()` before
collection and aborts in seconds on a mismatch:

```
ERROR: --bench-expect=gpu but JAX is on 'cpu' (cpu). JAX falls back to CPU when
CUDA-enabled jaxlib or the driver is missing; ...
```

This matters because a filename says nothing about which device ran: the reports
label each device from `jax.devices()[0]`. Without the guard, a GPU run that silently
fell back to CPU produces `gpu.json` as a second CPU dataset with the same device label
as `cpu.json`. The reports refuse to merge the two rather than silently dropping half
of the data, but the problem only appears after the hours of the run are spent.

The runs are independent, so order does not matter and you can do them on
different days; each report merges whatever is in its own results folder.

## Installing with GPU support

The base install is deliberately CPU-only. `jax` ships without CUDA, and the `bench`
group does not add it, so:

```bash
uv sync --group bench      # -> [CpuDevice(id=0)], always
```

That environment is correct for the CPU half of the comparison, but it cannot produce a
GPU number. The `bench-cuda` group adds CUDA-enabled jaxlib:

```bash
uv sync --group bench --group bench-cuda
uv run --no-sync python -c "import jax; print(jax.devices())"
# want: [CudaDevice(id=0)]  (or several)
```

`bench-cuda` is `jax[cuda13]` behind a `sys_platform == 'linux'` marker, because the
CUDA plugin wheels are only published for Linux and without the marker `uv lock`
cannot resolve on macOS or Windows. On a Mac the group installs nothing and the
command above is harmless, which is why the quick reference includes it unconditionally. It is a
separate group rather than part of `bench` so a CPU-only run does not pull several GB
of NVIDIA wheels.

`cuda13` needs a driver from the CUDA 13 era. On an older driver, change the group in
`pyproject.toml` to `jax[cuda12]`; to use a system CUDA install rather than the bundled
wheels, use the matching `-local` extra (`jax[cuda13-local]`), which must match your
local CUDA closely. `jax` 0.8 publishes `cuda12`, `cuda12-local`, `cuda13`, and
`cuda13-local`.

It is a large download the first time. `uv sync` also *removes* anything not in the
lockfile, so install this way rather than with a bare `uv pip install`; otherwise the
next `uv sync` silently removes the GPU support. (Every benchmark command here passes
`--no-sync` so that a long run cannot be disturbed while it is running.)

### If it still says CpuDevice

- `nvidia-smi`: if this fails, the problem is the driver, not JAX.
- A too-old driver shows up as an initialization error or a silent CPU fallback.
  `cuda13` is the stricter of the two; `cuda12` supports older drivers.
- Using a system CUDA install instead of the bundled wheels? Use the `-local` extra,
  which must match your local CUDA closely.
- The fallback prints a warning and keeps going:

  ```
  An NVIDIA GPU may be present on this machine, but a CUDA-enabled jaxlib is not
  installed. Falling back to cpu.
  ```

A fallback produces a mislabeled CPU dataset that is only caught after the run (see
"Running both CPU and GPU from one install"), so check the device before starting.

## Why the incantation looks like that

`JAX_PLATFORMS=cpu`
: Forces the CPU run even when CUDA-enabled jaxlib is installed. Without it JAX picks
the GPU when one is visible, so the GPU run omits it. The rejection sampler
splits each batch over every local device, so the benchmarks measure one device only
while exactly one is visible. On CPU, leave `JAX_NUM_CPU_DEVICES` unset (JAX's
default is one CPU device). On a multi-GPU machine, expose one GPU, e.g. with
`CUDA_VISIBLE_DEVICES=0`. See "Running both CPU and GPU from one install".

`HARV_NO_TYPECHECK=1`
: Skips the beartype/jaxtyping import hooks in the root `conftest.py`. Those hooks
check arguments whenever Python calls a harv function. They don't slow down compiled
code, but they inflate the first-call compile number, and add up to a few milliseconds
to each call made outside `jax.jit` (`RejectionSampler.run`, and the `eager`
periodogram timings).
Leave it unset for the ordinary test suite, which wants the checks.

`--bench`
: Required. Without it every benchmark skips, so a stray `pytest benchmarks/`
cannot start a multi-hour run by accident.

`--benchmark-json=...`
: pytest-benchmark prints a table but does not persist anything by default. The
JSON is what the report scripts consume; without this flag a finished run leaves
nothing behind. pytest-benchmark writes it from `pytest_sessionfinish` (i.e., after
every benchmark has run), so `benchmarks/conftest.py` creates the parent
directory and checks it is writable at startup. Otherwise a mistyped path would
discard hours of compute at the very end.

## Flags

| Flag | Default | What it does |
|---|---|---|
| `--bench` | off | Required opt-in. Everything skips without it. |
| `--bench-smoke` | off | 24 tiny cells (6 rejection, 18 periodogram) that exercise tables, slope fitting, and plotting in ~30 s. |
| `--bench-full` | off | Full cartesian product (~650 rejection and 432 periodogram cells) instead of the star design. |
| `--bench-rounds N` | 5 | Timed rounds per cell, after one warmup round. `3` cuts roughly a third off the wall clock. |
| `--bench-expect cpu\|gpu` | off | Abort before collection unless JAX is on that backend. |
| `--bench-cache-dir DIR` | pytest temp | Where HDF5 prior caches live. Point it somewhere persistent to reuse them between runs. |

Useful pytest selectors: `-k StandardRV` runs one rejection parameterization,
`-k "n64 and memory"` one slice of its grid, and `-k "FourierRV and profile"` one
periodogram series.

## Why this never runs on CI

Three independent reasons, so that no single mistake exposes CI to a multi-hour job:

1. `benchmarks/` is outside `testpaths = ["README.md", "tests", "src"]`, and CI runs
   bare `pytest` with no path arguments.
2. `pytest-benchmark` lives in the `bench` dependency group. CI installs
   `uv sync --no-default-groups --group test`, so the plugin is not even present.
3. `--bench` is required; without it every benchmark skips.

To confirm that the first of these still holds after changing the pytest configuration:

```bash
uv run --no-sync pytest --collect-only -q | grep -c benchmarks/   # must print 0
```

(rejection-sampler-benchmark)=
## Rejection sampler

`benchmarks/test_rejection_scaling.py` times `RejectionSampler.run_with_samples` and
renders into {doc}`rejection` through `benchmarks/report.py`. To re-run it alone:

```bash
rm -f benchmarks/results/rejection/*.json
HARV_NO_TYPECHECK=1 JAX_PLATFORMS=cpu uv run --no-sync pytest \
    benchmarks/test_rejection_scaling.py --bench --bench-expect=cpu \
    --benchmark-json=benchmarks/results/rejection/cpu.json
HARV_NO_TYPECHECK=1 uv run --no-sync pytest \
    benchmarks/test_rejection_scaling.py --bench --bench-expect=gpu \
    --benchmark-json=benchmarks/results/rejection/gpu.json
uv run --no-sync python benchmarks/report.py
```

### What is measured

One `RejectionSampler.run_with_samples(...)` call per grid cell, with `top_k=256`.
`top_k` is deliberate: it gives a static output shape, so every cell solves for
the linear parameters of the same number of rows. Under plain rejection, that
number, and whether it compiles again, would depend on the data rather than on
the axis under test.

Each cell records a cold call against a cleared JIT cache, then a warmup round,
then `--bench-rounds` timed rounds. Every timed call is wrapped in
`jax.block_until_ready`. On GPU, JAX dispatch is asynchronous, so without it the
timer would measure how fast Python can enqueue work.

float64 is pinned on. harv enables it on import anyway, but
`benchmarks/conftest.py` sets it first so the import stays silent and the flag is on
before any array exists. float32 changes the sampler's *arithmetic* rather than just
its precision, so a float32 timing would not describe how harv is run in practice.

### The grid

A *star* design: each curve varies one axis with the rest pinned to the baseline
(`n_obs=64`, `M=1e6`, `batch_size=1e5`, in-memory cache, `top_k=256`).

| Curve | Varies | Over |
|---|---|---|
| `n_obs` | 8 … 256 observations | all 6 parameterizations |
| `n_prior_samples` | 1e4 … 1e7 | all 6 parameterizations |
| `batch_size` | 1e4, 1e5, 1e6 | `StandardRV`, `StandardAstrometry` at M = 1e6, 1e7 |
| `backend` | in-memory vs HDF5 | `StandardRV`, `StandardAstrometry` at M = 1e6, 1e7 |

66 measurements after deduplication (curves share baseline points; they are timed
once and reported by all curves that contain them). `--bench-full` expands to the
full product when a curve looks like it is hiding an interaction.

Axes, baselines, and the simulated systems are defined in `benchmarks/grid.py`, which
is the source of truth; this table is a summary.

### Cost and resources

About an hour on a Xeon w5-3435X and 10 minutes on an RTX 6000 Ada, dominated by the
~16 cells at `M = 1e7`.

Memory: prior libraries are built once per parameterization at that
parameterization's largest required size and sliced down, with an
`lru_cache(maxsize=1)` so only one is resident. At `M = 1e7` a Gaia library is
roughly 500 MB. On GPU it lives in device memory.

Disk: the HDF5 caches for the `backend` curve need ~2 GB. They go to a pytest temp
directory unless `--bench-cache-dir` says otherwise.

### Adding a parameterization or an axis

Both live in `benchmarks/grid.py`:

- **New parameterization**: add its name to `PARAMETERIZATIONS` and a `case` to
  `build_prior_and_model`. The Fourier parameterizations have no data-driven prior
  defaults by design, so every scale must be passed explicitly.
- **New axis**: add the values, add a curve to `curve_definitions`, and add the
  axis to `AXIS_LABELS` / `NUMERIC_AXES` in `benchmarks/report.py`. Numeric axes
  get a fitted log-log slope column and a figure; categorical ones get a table.

Run `--bench-smoke` after either change; it catches a broken `report.py` before a
long run rather than after it.

(periodogram-benchmark)=
## Periodogram

`benchmarks/test_periodogram_scaling.py` times `harv.periodogram.periodogram` and
renders into {doc}`periodograms` through `benchmarks/report_periodogram.py`. To re-run
it alone:

```bash
rm -f benchmarks/results/periodogram/*.json
HARV_NO_TYPECHECK=1 JAX_PLATFORMS=cpu uv run --no-sync pytest \
    benchmarks/test_periodogram_scaling.py --bench --bench-expect=cpu \
    --benchmark-json=benchmarks/results/periodogram/cpu.json
HARV_NO_TYPECHECK=1 uv run --no-sync pytest \
    benchmarks/test_periodogram_scaling.py --bench --bench-expect=gpu \
    --benchmark-json=benchmarks/results/periodogram/gpu.json
uv run --no-sync python benchmarks/report_periodogram.py
```

### What is measured

One jitted `periodogram` call per grid cell, on simulated data from the same
generators as the rejection benchmark, over a fixed frequency grid (`period_min=1 d`,
`period_max=3000 d`, `n_grid` points). As there, each cell records a cold call against
a cleared JIT cache, then a warmup round, then `--bench-rounds` timed rounds, each
wrapped in `jax.block_until_ready`.

Each cell also records `n_terms_effective`, read with `jax.eval_shape`: profile mode
(`prior=False`) lowers `n_terms` when the trial model would be underdetermined, and
the report marks those cells and leaves them out of slope fits. Each series' baseline
cell additionally records `eager_seconds`, the median of calling `periodogram`
directly without `jax.jit` after a first call has compiled the scan.

### The grid

The same *star* design, around a baseline of `FourierAstrometry`, flat prior,
`n_terms=2`, `n_obs=64`, `n_grid=1e4`. Every curve is drawn for both Fourier models
under all three prior modes (`flat`, `period_dependent`, `profile`), because the modes
take different code paths.

| Curve | Varies | Over |
|---|---|---|
| `n_obs` | 8 … 256 observations | 2 models × 3 prior modes |
| `n_grid` | 1e3, 1e4, 1e5 trial frequencies | 2 models × 3 prior modes |
| `n_terms` | 1 … 4 harmonics | 2 models × 3 prior modes |

66 measurements after deduplication; `--bench-full` expands to the 432-cell product.
`benchmarks/periodogram_grid.py` is the source of truth for axes and baselines.

### Cost and resources

About 1.5 minutes on a laptop CPU (Apple M4 Max), dominated by the `n_grid=1e5`
profile-mode cells. On a GPU (RTX 6000 Ada) it takes about 50 minutes, almost all of it
in the profile-mode cells with 64 or more observations, which are much slower there than
on a CPU. The scan is a single `jax.vmap` over the grid with no chunking, so
peak memory grows with `n_grid × n_obs`; the `n_grid=1e5` cells are also a memory
probe, which matters most on a GPU.

### Adding a model, prior mode, or axis

Models and prior modes are `MODELS` / `PRIORS` in `benchmarks/periodogram_grid.py`,
with the matching prior in `build_prior` in `benchmarks/test_periodogram_scaling.py`.
A new axis needs values and a curve in `curve_definitions`, plus an `AXIS_LABELS`
entry in `benchmarks/report_periodogram.py`. Run `--bench-smoke` afterwards: its
periodogram cells cover every model and prior mode.

## Gaia likelihood cost (`test_gaia_likelihood.py`)

A much smaller benchmark tracks the single-device cost of one realistic
workload rather than scaling: the Gaia-4 DR4 epoch astrometry (93 epochs) with the
priors of the Gaia-4 case study, for the Standard and Thiele-Innes
parameterizations, plus a micro-benchmark of the Kepler solve
(`true_anomaly_from_mean` against `jaxoplanet`'s solver). The case
`thiele_innes_unscreened` sets `skip_negligible_samples=False`, so its ratio to
`thiele_innes` is what that option saves. It evaluates the exact prior for all
10<sup>6</sup> draws, which takes most of the few minutes that the whole file needs:

```bash
HARV_NO_TYPECHECK=1 JAX_PLATFORMS=cpu uv run --group bench --group dev pytest \
    benchmarks/test_gaia_likelihood.py --bench \
    --benchmark-json=benchmarks/results/likelihood/<label>-cpu.json
```

The number to read is `extra_info.ns_per_sample` (per prior draw, from the fastest
round) and, for the solver, `extra_info.ns_per_element`. Results go in the
`likelihood/` subdirectory so `report.py`, which only reads `results/rejection/*.json`,
never sees them; it also skips any record that is not a grid cell, so running
`pytest benchmarks/` whole is safe.

## Rejection memory (`test_rejection_memory.py`)

This one tracks peak memory rather than time: one `RejectionSampler.run` over 10<sup>6</sup>
and 10<sup>7</sup> prior draws, and over 10<sup>7</sup> with `max_samples_in_memory=10**6`,
for both `top_k` and rejection. Each run is a fresh subprocess that reports its own
peak RSS, so the cells do not share a high-water mark. It takes a few minutes on CPU:

```bash
HARV_NO_TYPECHECK=1 JAX_PLATFORMS=cpu uv run --group bench --group dev pytest \
    benchmarks/test_rejection_memory.py --bench \
    --benchmark-json=benchmarks/results/memory/<label>-cpu.json
```

Read `extra_info.peak_rss_mb`. The chunked 10<sup>7</sup> cell should sit near the
10<sup>6</sup> cell, not the unchunked 10<sup>7</sup> one. The committed result,
`benchmarks/results/memory/m4max-cpu.json`, is from an Apple M4 Max with jax 0.11.2.
Peak RSS does not depend on how busy the machine is, so a shared machine is fine for
this one. On a GPU, host RSS does not
measure the library, so read `extra_info.device_peak_bytes` instead.
