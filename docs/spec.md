# harv — Design Specification

**harv** is a JAX-native Python package for inferring Keplerian orbital parameters of
binary star or star-exoplanet systems from Gaia epoch astrometry and/or radial velocity
data.
It also fits Hipparcos intermediate astrometric data, alone or jointly with Gaia. Relative
astrometry and 2-d absolute astrometry from other instruments are planned
(§Absolute and relative astrometry).
It is designed to be the computational backbone for binary-star and exoplanet population
science with Gaia DR4.

______________________________________________________________________

## Scientific context

A star with a companion --- a two-body system --- produces two observable signals
layered on top of ordinary stellar astrophysical astrometry and spectroscopy:

- **Astrometric wobble** — the photocenter of the system traces an ellipse on the sky
  as the companion orbits. Gaia's epoch astrometry measures the along-scan projection
  of this motion in units of milliarcseconds (mas), together with the 5-parameter
  astrometric solution (reference position, proper motion, parallax).

- **Radial velocity (RV) variation** — the line-of-sight velocity of the star (or its
  photocenter) oscillates with the orbital period. Spectrographs measure this directly
  in km/s.

Combining both datasets jointly constrains the orbit much more than either alone and
breaks degeneracies between inclination, parallax, and semi-major axis.

The target use case is **photocentric SB1 systems**: single-lined spectroscopic binaries
or stars with non-luminous companions whose combined light centroid traces the
photocenter orbit. The package also supports analysis of Gaia-only astrometry or RV-only
datasets.

______________________________________________________________________

## Core design principles

1. **JAX throughout.** All computation inside the likelihood and sampler is JAX code
   so that it JIT-compiles, vmaps, and can run on GPU/TPU. External boundaries (data
   loading, Numpy simulation helpers) may use NumPy.

1. **equinox Modules as pytrees.** All state-bearing objects (`KeplerianBody`,
   likelihood classes, parameter structs, the sampler itself) are `eqx.Module`
   subclasses, which makes them valid JAX pytrees. This allows `jax.vmap` and
   `jax.jit` to work on batches of parameters without any extra bookkeeping.

1. **Units via unxt.** Physical quantities carry units using the `unxt.Quantity` type,
   which is itself a JAX pytree. Units are stripped at the innermost computation
   boundary with `ustrip`, keeping all array math JAX-compatible. Type aliases like
   `Time = Literal["time"]` and `Speed = Literal["speed"]` make unit constraints
   readable at the type-annotation level.

1. **Two-level parameterization.** Every observable model has a clean split between
   *nonlinear* orbital parameters (which are awkward to marginalize over because they
   appear nonlinearly in the forward model) and *linear* parameters (which appear only
   in a linear design matrix and can be analytically marginalized out). The rejection
   sampler exploits this split directly.

1. **No global state.** Component models close over data; samplers combine models and
   priors; random state passes explicitly as JAX key values.

1. **Double precision, on by default.** `import harv` enables
   `jax_enable_x64` and warns that it did, unless the caller has already
   expressed a preference. The marginalized likelihood is a Cholesky plus
   Woodbury path, the truncation normalizers add an alternating sum on top of
   it (see §Support-constrained and mixture linear priors), and a barycentric
   time in float32 has a resolution of 0.25 days: a BJD of 2460123.125 is
   stored as 2460123.0. None of that survives float32.

   Import is the only moment that works. JAX's flag is global and cannot be set
   per array -- asking for a float64 array while it is off silently returns
   float32 -- so harv cannot opt in locally, and no later moment repairs an
   array already built at the wrong precision. A user's data object is
   constructed before any sampler exists, so enabling it in a sampler would be
   too late.

   **Opting out:** set `JAX_ENABLE_X64` yourself and harv leaves it alone.
   `JAX_ENABLE_X64=0` keeps float32 and accepts degraded results;
   `JAX_ENABLE_X64=1`, or a `jax.config.update` before the import, means the
   flip has already happened and no warning is emitted. `conftest.py` and
   `benchmarks/conftest.py` both take the second route, so neither the suite
   nor the benchmarks see the warning.

   Code with a precision-dependent threshold still derives it from
   `jnp.finfo(dtype).eps` rather than hard-coding a float64 constant, so it
   degrades honestly rather than silently for a caller who opted out.

______________________________________________________________________

## Type annotations and runtime checking

### Annotation conventions

All module fields and function signatures use **jaxtyping** shape-and-dtype annotations
built on top of **unxt.Quantity**. The canonical aliases live in `harv.custom_types`:

| Alias                 | Definition                                                              | Use for                                       |
| --------------------- | ----------------------------------------------------------------------- | --------------------------------------------- |
| `ScalarQTime`         | `Real[Q["time"], ""]`                                                   | Scalar time quantities (period, time_peri, …)    |
| `ScalarQLength`       | `Real[Q["length"], ""]`                                                 | Scalar length quantities (semi-major axis, …) |
| `ScalarQMass`         | `Real[Q["mass"], ""]`                                                   | Scalar mass quantities                        |
| `ScalarQSpeed`        | `Real[Q["speed"], ""]`                                                  | Scalar velocity quantities                    |
| `ScalarQAngle`        | `Real[Q["angle"], ""]`                                                  | Scalar angle quantities                       |
| `ScalarQAngularSpeed` | `Real[Q["angular_speed"], ""]`                                          | Scalar angular speed quantities               |
| `ScalarQDimless`      | `Real[Q["dimensionless"], ""]`                                          | Scalar dimensionless quantities               |
| `Vec3QLength`         | `Real[Q["length"], "3"]`                                                | 3-vector position returns                     |
| `Vec3QSpeed`          | `Real[Q["speed"], "3"]`                                                 | 3-vector velocity returns                     |
| `BatchVec3QLength`    | `Real[Q["length"], "3 *batch"]`                                         | Batched 3-vector positions                    |
| `BatchVec3QSpeed`     | `Real[Q["speed"], "3 *batch"]`                                          | Batched 3-vector velocities                   |
| `ScalarQAny`          | `Real[AbstractQuantity, ""]`                                            | Scalar Quantity of any dimension              |
| `BatchQTime`, etc.    | `Real[Q[dim], "*batch"]`                                                | Batched Quantities (scalar or array)          |
| `BatchFloat`          | `Float[jax.Array, "*batch"] \| BatchQDimless`                           | Dimensionless batched values                  |
| `BatchFloatLike`      | `Float[jax.Array, "*batch"] \| np.floating \| float \| int \| BatchQDimless` | Dimensionless batched *inputs*          |
| `NTime`, `NAngle`, `NSpeed`, … | `Real[Q[dim], "n"]`                                            | 1-d arrays of observations                    |
| `NQAny`               | `Real[AbstractQuantity, "n"]`                                           | 1-d array of any dimension                    |
| `NFloatArray`         | `Float[jax.Array, "n"]`                                                 | Plain JAX float arrays                        |
| `ScalarFloatLike`     | `Float[jax.Array, ""] \| np.floating \| float \| int \| ScalarQDimless` | Dimensionless scalar *inputs*                 |

Two conventions hold across the whole table, and a violation of either is a bug:

- **Shape prefix:** `Scalar*` is shape `""`, `N*` is shape `"n"` (one entry per
  observation), `Batch*` is `"*batch"`, `Vec3*` is `"3"`.
- **`*Like` suffix:** a bare alias is the narrow, stored type; the `*Like` alias
  is the wide union of what a field or argument *accepts*. `ScalarFloatLike` and
  `BatchFloatLike` are the two that exist.

Dimension literal aliases (`Time = Literal["time"]`, `Speed = Literal["speed"]`, etc.)
are also exported for use in `Q[Time]`-style annotations elsewhere.

### `ScalarFloatLike` and `float_converter`

Dimensionless scalar fields (e.g. eccentricity, sin/cos of angles) accept a wide union
of input types via `ScalarFloatLike` and normalize them to bare `Float[jax.Array, ""]` at
storage time using `float_converter`:

```python
class KeplerianBody(eqx.Module):
    eccentricity: ScalarFloatLike = eqx.field(converter=float_converter)
```

`float_converter` calls `ustrip(AllowValue, "", x)`, which strips units from a
dimensionless `Q` or passes through plain scalars, always producing a 0-d JAX
array.

### Annotation semantics

Field annotations describe the **accepted input type**, not necessarily the stored type.
When a field has a `converter`, the stored type is whatever the converter returns. For
example, `eccentricity: ScalarFloatLike` accepts `float`, `int`, `jax.Array`, or a
dimensionless `Q`, but after `float_converter` the stored value is always
`Float[jax.Array, ""]`.

### No `from __future__ import annotations`

Modules checked by beartype **must not** use `from __future__ import annotations`.
That directive turns all annotations into strings, which prevents jaxtyping and beartype
from inspecting them at runtime. Python 3.12+ provides native `X | Y` union syntax, so
the future import is unnecessary.

### Runtime checking with beartype

The jaxtyping import hook activates beartype checking for annotated functions and
methods:

```python
# conftest.py
from jaxtyping import install_import_hook

install_import_hook("harv.kepler", "beartype.beartype")
```

The first argument is the package prefix to instrument; the second is the **string**
path to the typechecker callable (not a direct import). This ensures that every public
method in `harv.kepler` validates its argument shapes and dtypes at call time during
tests.

Setting the environment variable `HARV_NO_TYPECHECK` skips the hooks entirely. It
exists for the benchmark harness (`benchmarks/`, see `docs/benchmarks/running-the-benchmarks.md`):
beartype decorates Python-level functions, and the hot paths are called inside
`jax.vmap` under `eqx.filter_jit`, so there the checks run once at *trace* time. That
does not slow down compiled code, but it does inflate the first-call compile cost the
benchmarks report, and adds up to a few milliseconds to each call made outside
`jax.jit`. Leave it unset everywhere else -- the test suite wants the checks.

### Trace-friendly validation

Runtime checks that guard field *values* (as opposed to types) inside `__check_init__`
must use `eqx.error_if` instead of Python `if … raise`. Plain conditionals attempt to
concretize JAX tracers, which breaks inside `jax.vmap` and `jax.jit`.

```python
def __check_init__(self):
    eqx.error_if(
        self.eccentricity,
        (self.eccentricity < 0) | (self.eccentricity >= 1),
        "eccentricity must be in [0, 1)",
    )
```

`eqx.error_if` inserts a runtime assertion into the traced computation graph that
raises `EquinoxRuntimeError` (a subclass of `RuntimeError`) when the condition is true.
This works correctly under all JAX transformations.

**Exception:** Checks on static metadata (e.g. verifying that unit dimensions are
consistent) can remain as plain `if … raise ValueError`, since those values are never
traced.

______________________________________________________________________

## Package structure

```
src/harv/
├── __init__.py              # Curated top level; see __all__. Does NOT import harv.io
├── custom_types.py          # Unit-dimension Literal aliases + Batch*/N*/Scalar* aliases
├── distributions.py         # QuantityDistribution (QD) unit-aware wrapper
├── io.py                    # save_sampler, load_sampler, read_hipparcos_iad,
│                            #   read_bhumi_astrometry, read_bhumi_rv (import harv.io explicitly)
├── _optional_deps.py        # get_mpl, get_arviz -- lazy optional-dependency imports
├── data/                    # Observation data classes + stack/indicator helpers
│   ├── datasets.py          # AbstractData, AbstractAstrometryData,
│   │                        #   AlongScanAstrometryData, RVData
│   ├── containers.py        # AbstractDatasetContainer, SystemData, SourceData
│   └── helpers.py           # stack_datasets, build_indicator_matrix
├── kepler/                  # Orbit mechanics (JAX)
│   ├── orbits.py            # Low-level building blocks and orbit functions
│   ├── body.py              # KeplerianBody
│   ├── orientation.py       # KeplerianOrientation + Thiele-Innes
│   ├── nbody_system.py      # AbstractNBodySystem, TwoBodySystem
│   ├── masses.py            # binary/astrometric mass functions, companion_mass
│   └── constants.py         # G, c
├── models/                  # Component models (likelihood + parameterization)
│   ├── parameterizations/   # Parameter declarations and design matrices
│   │   ├── base.py          # AbstractParameterization base class
│   │   ├── rv.py            # StandardRV, SqrtEccRV, ThieleInnesRV
│   │   ├── gaia.py          # StandardAstrometry, ThieleInnesAstrometry
│   │   └── fourier.py       # FourierRV, FourierAstrometry (Kepler-free)
│   ├── priors/              # HarvPrior and the prior-building machinery
│   │   ├── prior.py         # HarvPrior
│   │   ├── callables.py     # PeriodDependentKPrior,
│   │   │                    #   PeriodDependentSemiMajorAxisPrior,
│   │   │                    #   ParallaxDependentProperMotionPrior
│   │   ├── defaults.py      # default_sb2_prior
│   │   └── _helpers.py      # _make_period_prior, _apply_overrides, ... (private)
│   ├── extensions/          # Pluggable model modifiers
│   │   ├── base.py          # ParamInfo, AbstractExtension
│   │   ├── jitter.py        # Jitter (excess variance)
│   │   ├── trend.py         # MonomialTrend
│   │   ├── multi_survey.py  # MultiSurveyOffset
│   │   ├── multi_survey_jitter.py  # MultiSurveyJitter (per-instrument jitter)
│   │   └── gp.py            # GP (Gaussian Process covariance)
│   ├── component.py         # AbstractComponentModel (marginalization, numpyro)
│   ├── rv.py                # RVModel (final)
│   ├── astrometry.py        # AlongScanAstrometryModel (final)
│   ├── joint.py             # JointModel (composition of components)
│   ├── null.py              # null_model (no-companion model + prior)
│   └── _helpers.py          # PriorDist, LinearPriorCallable, _needs_explicit_sampling
├── samplers/
│   ├── base.py              # AbstractSampler (shared base)
│   ├── rejection.py         # RejectionSampler
│   ├── numpyro.py           # NumpyroSampler (MCMC with warm-start)
│   ├── samples.py           # Samples container, SampleColumns, pad_and_stack_samples
│   ├── conversion.py        # convert_parameterization
│   ├── prior_cache.py       # make_prior_cache
│   └── _prior_resolution.py # shared marginalized/explicit-name resolution (private)
├── periodogram/             # Periodogram-informed interim period priors
│   ├── grid.py              # frequency_grid
│   ├── core.py              # periodogram(), PeriodogramResult
│   └── priors.py            # tempered_period_prior, peak_period_prior,
│                            #   attach_interim_period_prior
├── stats/                   # Statistical utilities
│   ├── eccentricity.py      # HALF_NORMAL_ECC, HalfNormalDisk, KippingDisk
│   ├── grid_density.py      # LogGridDensity
│   ├── numpyro_ext.py       # vendored numpyro-ext (MarginalizedLinear, ...)
│   ├── marginalized.py      # diagonal-noise fast path; truncated / mixture
│   │                        #   linear priors (harv-owned)
│   └── linear_op.py         # vendored linear operators
├── plot.py                  # get_time_grid and plotting utilities
└── simulate/                # Synthetic data generators
    ├── rv.py                # simulate_rv_sb1_data, simulate_rv_multi_survey_data
    ├── astrometry.py        # simulate_gaia_epoch_astrometry
    ├── scan_law.py          # Gaia scanning law utilities
    └── source.py            # Source motion models (for simulation)
```

`HarvPrior` lives in `harv.models.priors`, not `harv.samplers` -- a prior is a
statement about the model, and the samplers consume it. It is re-exported at the
top level as `harv.HarvPrior`.

### Public namespaces

- **`harv`** has what a typical fit needs: the data containers, the models, every
  parameterization and extension, `HarvPrior`, `tied`, `QD` and the samplers. Plotting
  and file I/O are not at the top level: use `harv.plot` and `import harv.io`.
- **`harv.models`** has every public name of its submodules, so nothing about a model
  needs a deeper import: the models, parameterizations, extensions, priors and prior
  callables, ties, `null_model`, and the base classes for writing new ones
  (`AbstractParameterization`, `AbstractExtension`, `ParamInfo`, `LinearPosterior`). The
  one exception is `harv.models.component`'s `BLOCK_CORRELATION_WARNING` threshold.
- **`harv.kepler`** likewise re-exports all of `harv.kepler.orbits`.
- `harv.data`, `harv.samplers`, `harv.stats`, `harv.periodogram`, `harv.simulate`,
  `harv.distributions` and `harv.io` are imported by name for the rest.

Names are listed in each `__all__`; `tests/system/test_import.py` enforces the rules
above.

______________________________________________________________________

## Data layer (`harv.data`)

### `AbstractData`

The root base class for all observational datasets. Carries a `time: Q["time"]`
array (barycentric TCB) and an optional keyword-only `time_ref` reference epoch
(defaults to the mean observation time via `__check_init__`). Subclasses add the
observed quantities and their uncertainties. Declares abstract class variables
`_obs_name` and `_err_name` that point to the observation and error field names.

`AbstractData` exposes `n_obs` (the number of observations; the length of
`time`) and `time_span` (the time baseline, `max(time) - min(time)`, as a time
`Quantity` in the unit of `time`). `time_span` is jit/vmap-safe, including under
`jax.vmap` over stacked datasets.

### `AlongScanAstrometryData`

`AlongScanAstrometryData` (via `AbstractAstrometryData`) stores along-scan epoch
astrometry for a single source. The model is not tied to one mission, but `scan_angle`
uses the Gaia convention (the measurement is `sin θ · Δα* + cos θ · Δδ`). Other missions
must be converted to it first: Hipparcos intermediate astrometric data gives
`cos ψ · Δα* + sin ψ · Δδ`, so `θ = π/2 − ψ_Hip`. The class was formerly named
`GaiaAstrometryData`, and that name remains as an alias
(`GaiaAstrometryData is AlongScanAstrometryData`), exported from `harv` and `harv.data`:

| Field             | Units         | Description                             |
| ----------------- | ------------- | --------------------------------------- |
| `time`            | time          | Barycentric observation times           |
| `al_position`     | angle (mas)   | Along-scan position residuals           |
| `al_position_err` | angle (mas)   | Per-observation 1σ uncertainties        |
| `scan_angle`      | angle (rad)   | Scan angle θ (Gaia convention)          |
| `parallax_factor` | dimensionless | AL parallax factor H_ϖ(t)               |
| `time_ref`           | time          | Reference epoch (defaults to mean time) |
| `reference`       | (deg, deg)    | Sky point the offsets are measured from, or `None` |

The along-scan model is (see §Gaia astrometry likelihood), following the Gaia local plane
coordinate convention (Lindegren & Bastian, GAIA-C3-TN-LU-LL-061-08, Eqs. 4 & 6):

```
y_AL(t) = α₀ sin(θ) + δ₀ cos(θ)
         + (μ_α sin(θ) + μ_δ cos(θ)) · (t − time_ref)
         + ϖ · H_ϖ(t)
         + a · [(B X + G Y) sin(θ) + (A X + F Y) cos(θ)]
```

where θ is the position angle of the scan, A, B, F, G are Thiele-Innes constants that
encode the orbit orientation, f is the true anomaly, and X, Y are the Thiele-Innes
orbital coordinates:

```
X = (1 − e²) cos(f) / (1 + e cos(f))      [= cos(E) − e]
Y = (1 − e²) sin(f) / (1 + e cos(f))      [= √(1−e²) sin(E)]
```

`AlongScanAstrometryData` has a `plot(ax, **kwargs)` method that renders the observations
as error-bars on the given matplotlib `Axes`. Default style: black markers with grey
error bars; all keyword arguments are forwarded to `ax.errorbar()` and override the
defaults.

#### Reference point (`reference`, `with_reference`)

`al_position` is an offset from a fixed sky point, the *reference point*: `ra0` and
`dec0` are the source's offsets from it at `time_ref` (`Δα* = Δα cos δ`, in the tangent
plane at the reference point), while `pmra`, `pmdec` and `parallax` are absolute. The
reference point is a convention, not a parameter.

`reference` is an optional, keyword-only, static field: the reference point's ICRS
`(ra, dec)`. It accepts a pair of angle `Quantity`s or plain floats in degrees, and is
stored as a tuple of two floats in degrees. `None` (the default) means the reference
point is not recorded, which is enough for a fit of one dataset, and was the only
behaviour before this field existed.

`with_reference(ra, dec) -> AlongScanAstrometryData` returns the same observations
measured from a new reference point. Moving the tangent point both shifts and rotates
the plane: local north at the new point is turned by the meridian convergence
`φ = PA₂₁ + π − PA₁₂` (about `Δα sin δ`), where `PA₁₂` is the position angle of the
new point seen from the old one and `PA₂₁` the reverse. Ignoring the rotation costs
~0.2-1 mas even for points 1″ apart away from the equator. An along-scan value is a dot
product, so a common rotation of position and scan direction leaves it unchanged, and
the transform below. If the new point equals the current one after conversion to
radians, the observations are returned unchanged with the new `reference` (both
position angles are undefined there). The transform is:

```
θ_new = θ + φ
y_new = y + ξ sin θ_new + η cos θ_new
```

with `(ξ, η)` the old reference point projected (gnomonic, in mas) onto the tangent
plane at the new one. The approximation drops terms of second order in the
separation and in the source's distance from the reference points: about 10⁻³ mas
at 30″ and 5×10⁻³ mas at 1′, at any declination. That's negligible for the
arcsecond-scale offsets between one source's catalog positions. It raises
`ValueError` if `reference` is `None`, since the transform needs the old point, and if
`perspective_epoch` is set and the point moves: the perspective correction rescaled the
positions, so the shift above would no longer apply.

Datasets fit jointly must use one reference point (see §Shared reference epoch).

#### Tangent-plane coordinates and perspective acceleration

The offsets are gnomonic (central) projections onto the tangent plane at the reference
point: `(ξ, η) = (e_α·u, e_δ·u) / (p·u)` for a direction `u`, with `p` the reference
point and `e_α`, `e_δ` local east and north there. Gaia DR4 epoch astrometry uses
exactly this projection about `(ra0, dec0)` (Gaia DR4 documentation, §4.5.1, eqs.
4.138 and 4.142), and the Hipparcos IAD is defined in Hipparcos's tangent plane.

In these coordinates the linear model above is exact for a source in uniform 3-D
motion with no radial velocity. A straight line in space projects to a straight line
in the tangent plane, so there is no curvature term (the `μ² Δt² tan δ` departure
from uniform motion belongs to `(α cos δ, δ)` coordinates, not to these). A radial
velocity changes the distance, and the exact path becomes

```
(ξ, η)(t) = [(ξ₀, η₀) + μ (t − time_ref)] / (1 + μ_r (t − time_ref)),
μ_r = ϖ v_r / A
```

with `μ_r` the radial proper motion (the sixth astrometric parameter) and
`A = 1 au`. Expanded, this is the familiar perspective acceleration `−2 μ μ_r t²`.

This form holds for a source at the reference point. In general the denominator's rate
is `c = (p·v)/(p·r)` at `time_ref`, which for a source offset from the reference point
by `(ξ₀, η₀)` (radians) with tangent-plane proper motion `(μ_ξ, μ_η)` is

```
c = μ_r (1 + ξ₀² + η₀²) − (ξ₀ μ_ξ + η₀ μ_η)
```

so transverse motion bends the path too, even with `v_r = 0`. The second term is about
`|ξ₀| μ`: negligible when the reference point is the source's position at `time_ref`,
but 0.5 mas over 26 yr for Barnard's star referred to its Hipparcos position.

`with_perspective_correction(radial_velocity, parallax, *, offset=None,
proper_motion=None)` removes it exactly, given these reference values: it multiplies
`al_position` and `al_position_err` by `1 + c (t − time_ref)`, which turns the data
back into the linear model with the measurement noise scaled to match.
`radial_velocity` is a velocity `Quantity` and `parallax` an angle `Quantity`; `offset`
is the source's `(ra0, dec0)` at `time_ref` and `proper_motion` its `(pmra, pmdec)`
(angle and angular-speed `Quantity` pairs, e.g. from a catalog). Omitting `offset` means
`(ξ₀, η₀) = 0`; `offset` without `proper_motion` raises, as does correcting data
whose `perspective_epoch` is already set. A positive `v_r` (receding)
gives a positive `μ_r`. The values enter only through `c`, so their errors matter at
second order. It returns a copy, with the static field `perspective_epoch` set to the
`time_ref` it used (JD, days; `None` on uncorrected data). Apply it after
`with_reference`, which refuses corrected data. The fitted `ra0`, `dec0`, `pmra`, `pmdec` and `parallax` are then the
values at that epoch.

Changing `time_ref` afterwards multiplies a dataset by `1 + μ_r (T_new − T_old)`. That
is harmless for one dataset (the linear parameters absorb it), but datasets corrected
about different epochs and fit with shared parameters disagree by about
`μ_r ΔT |y|`, as large as the effect being removed. So `SourceData`, `SystemData` and
`stack_datasets` require one `perspective_epoch` across along-scan datasets
(§Shared reference epoch): give every dataset the same explicit
`time_ref` before correcting it.

What the correction leaves out:

- **The observer's offset along the line of sight.** The exact denominator is
  `1 + μ_r Δt − ϖ b_p(t)`, with `b_p` the observer's barycentric position along the
  line of sight (≤ 1 au). Its effect on the data is about `|ξ| ϖ`, with `|ξ|` the
  source's offset from the reference point, so it is small when the reference point is
  near the source. For Gaia DR4 alone (reference point at the mean position),
  `|ξ| ≲ μ · 3 yr`: about 0.001 mas for μ = 1″/yr and ϖ = 100 mas, and about 0.08 mas
  for Barnard's star (10″/yr, 548 mas). Over a 26-yr Hipparcos-Gaia baseline it is
  about `μ · 26 yr · ϖ` (0.004 mas for HD 4747, 0.7 mas for Barnard's star). It needs
  the observer's ephemeris, which along-scan data do not carry.
- **The error in `μ_r`** from the reference `v_r` and `ϖ`: about `2 μ δμ_r Δt²` over
  the baseline (1 km/s in `v_r` is about 0.02 mas over 26 yr for HD 4747).
- **The orbit's line-of-sight component**, about `a / d` relative to the data.
- **Light-time**, which rescales the time axis by `1 + v_r/c` and so changes the
  effective `μ_r` by that factor.

### `RVData`

`RVData` stores RV observations from a single instrument:

| Field    | Units        | Description                                         |
| -------- | ------------ | --------------------------------------------------- |
| `time`   | time         | Barycentric observation times                       |
| `rv`     | speed (km/s) | Measured radial velocities                          |
| `rv_err` | speed (km/s) | Per-observation 1σ uncertainties                    |
| `time_ref`  | time         | Reference epoch (defaults to mean observation time) |

The RV model is:

```
RV(t) = K · [cos(ω + f(t)) + e · cos(ω)] + v₀
```

where K is the semi-amplitude, ω is the argument of pericenter, and v₀ is the
systemic velocity.

`RVData` has a `plot(ax, *, rv_unit=None, add_labels=True, relative_to_time_ref=False, phase_fold=None, **kwargs)` method that renders the observations as error-bars on the
given matplotlib `Axes`. Default style: black markers with grey error bars; all keyword
arguments are forwarded to `ax.errorbar()` and override the defaults.

- `phase_fold`: a `Q["time"]` period. When provided, the x-axis shows
  `(time - time_ref) / phase_fold mod 1` (orbital phase in \[0, 1)) instead of absolute
  time. Mutually exclusive with `relative_to_time_ref`.

### Indexing data objects

All concrete `AbstractData` subclasses (`RVData`, `AlongScanAstrometryData`) support
integer and slice indexing to extract a subset of observations:

```python
data[0]  # first observation — returns a length-1 RVData (1-d shape preserved)
data[:10]  # first 10 observations
data[mask]  # boolean mask
```

Fields whose shape matches the observation count are sliced; scalar fields (`time_ref`)
are passed through unchanged. Integer keys are promoted to length-1 slices so all
arrays remain 1-d.

### `SourceData`

`SourceData` is a named dictionary of datasets for a single source. It is the natural
container for multi-instrument observations and for combined astrometry + RV analyses:

```python
data = SourceData(
    gaia=AlongScanAstrometryData(...),
    keck=RVData(...),
    espresso=RVData(...),
)
```

Each dataset is accessed by name (`data["keck"]`). `SourceData` provides
`get_datasets_by_type(data_type)`, `keys()`, `values()`, and `items()` for iteration,
plus a `plot(ax=None, *, add_legend=True, color_cycler=None, **kwargs)` method that
inherits the shared implementation on `AbstractDatasetContainer`. `SourceData.plot()`
raises `TypeError` if the contained datasets are not all the same concrete type, since
overlaying heterogeneous datasets (e.g. RV in km/s and astrometry in mas) on one axes
is meaningless. Use `get_datasets_by_type(...)` to filter first if needed. All
datasets share one `time_ref`, see §Shared reference epoch. `time_span` is the
baseline across all datasets (the latest observation in any dataset minus the
earliest), in the first dataset's time unit, and is jit/vmap-safe like
`AbstractData.time_span`.

For multi-instrument fits of one data type, `stacked_by_type(data_type)` concatenates
the datasets (in dict order), `indicator_data_by_type(data_type, reference)` also
returns the offset indicator matrix for `MultiSurveyOffset`, and
`instrument_index_by_type(data_type)` also returns the per-observation instrument
index for `MultiSurveyJitter` (wrappers around the helpers below). All three stack in
the same order, so their outputs can be combined.

**Important:** `SourceData` is for heterogeneous or multi-instrument data for a
*single stellar photocenter*. It is *not* the right container for SB2 systems (see
§`SystemData` for SB2).

### `SystemData`

`SystemData(eqx.Module)` is a generic named-component container for multi-body
systems. Each component holds a `DatasetType` (e.g. `RVData`,
`AlongScanAstrometryData`) representing observations of a distinct physical body or
photocenter in a gravitationally bound system.

```python
data = SystemData(
    primary=RVData(time_1, rv_1, rv_err_1),
    secondary=RVData(time_2, rv_2, rv_err_2),
)
data["primary"]  # → RVData
len(data)  # → 2
```

Components are passed as keyword arguments; the number and names are
user-defined (not restricted to "primary"/"secondary").

`SystemData` provides the same dict-like interface as `SourceData`:
`__getitem__`, `keys()`, `values()`, `items()`, `get_datasets_by_type(data_type)`,
`plot(...)` (inherited; no homogeneity check is needed because the constructor
already enforces one), plus:

- `time_ref` — delegates to the first component's `time_ref` (all components share
  it, see §Shared reference epoch)
- `time_span` — the baseline across all components, as for `SourceData`
- `_get_obs()` — concatenates observations across all components (key order)
- `_get_obs_err()` — concatenates uncertainties across all components (key order)

`SystemData` is explicitly *not* a `SourceData`. The components measure different
physical bodies (e.g. anti-phase RV motion in an SB2), not the same source through
different instruments. Eventually `SystemData` and `SourceData` will compose:
per-component spectroscopy in a `SystemData` alongside unresolved photocenter
astrometry in `SourceData` or a standalone `AlongScanAstrometryData`.

### Shared reference epoch (`time_ref`)

Every dataset in a `SourceData` or `SystemData` carries the same `time_ref`, because
the shared `phase_peri` (and the astrometric proper-motion epoch) is measured from it.
Both constructors take a keyword-only `time_ref: Q["time"] | None = None`, and the
shared value is resolved in this order:

1. **Explicit:** `SourceData(time_ref=t0, **datasets)` sets `t0` on every dataset,
   replacing whatever `time_ref` each one carried.
1. **Already shared:** if every dataset already has the same `time_ref`, that value is
   kept.
1. **Otherwise:** the mean of all observation times across the datasets.

Rule 2 is what lets a reference epoch survive being put in a container. For example,
RV datasets built with `RVData(..., time_ref=t0)` and placed in a `SourceData` keep
`t0`. A dataset cannot record whether its `time_ref` was set explicitly or filled in by
`__check_init__` (the mean of its own times), so rule 2 applies to any agreeing values.
It never changes the result for datasets built without a `time_ref`: if their per-dataset
means all agree, the mean over all observations equals that same value.

A container holding a single dataset follows the same rules; only an explicit
`time_ref` changes it. Because the keyword is reserved, a dataset cannot be named
`time_ref`. Values are compared after converting to the first dataset's `time_ref`
unit, and the selection uses `jnp.where`, so construction does not concretize
tracers.

**Shared reference point.** The along-scan datasets of one `SourceData` (one source)
must also agree on `reference` (§Reference point): either every one has
`reference=None`, or every one has the same point. A mix of `None` and a point, or two
different points, raises `ValueError` naming the datasets; use `with_reference` to
move them onto one point first. `SystemData` does not check `reference`: its
components are distinct bodies (e.g. the two stars of a wide binary), each naturally
measured from its own point, and a model that shares positions between them must put
them on one point itself. The containers never shift data themselves. `reference` is
static, so this check runs at construction without touching traced values.
`SourceData`, `SystemData` and `stack_datasets` all require one `perspective_epoch`
(§Tangent-plane coordinates and perspective acceleration).

### Helper functions

- `stack_datasets(datasets: dict[str, AbstractData]) -> AbstractData` — concatenates
  multiple datasets of the same type into a single stacked dataset. Static fields
  (e.g. `reference`) are not concatenated: they must be equal across the datasets
  (`ValueError` otherwise) and are passed through. The stacked
  `time_ref` follows rules 2-3 of §Shared reference epoch: datasets that share a
  `time_ref` (e.g. the datasets of one `SourceData`) keep it; otherwise it is the mean
  of the concatenated times.

- `build_indicator_matrix(datasets: dict[str, AbstractData], reference: str) -> tuple[AbstractData, jax.Array | None, tuple[str, ...] | None]` — stacks datasets
  and builds an indicator matrix for multi-survey data. Returns
  `(stacked_data, indicator_matrix, non_reference_instrument_names)`. The indicator
  matrix has shape `(n_obs_total, n_non_reference)` with 1s marking observations
  from each non-reference instrument.

- `build_instrument_index(datasets: dict[str, AbstractData]) -> tuple[AbstractData, jax.Array, tuple[str, ...]]` — stacks datasets and builds an integer index
  for multi-survey data. Returns `(stacked_data, instrument_index, instrument_names)`.
  `instrument_index` has shape `(n_obs_total,)` with `instrument_index[i] == j` when
  observation `i` belongs to `instrument_names[j]`. There is no reference instrument:
  every dataset is named, in dict order.

______________________________________________________________________

## Kepler mechanics (`harv.kepler`)

### Shared building blocks (`harv.kepler.orbits`)

Core orbit computation functions used by `harv.kepler`, `harv.models`, and
`harv.simulate`. All three consumers call these building blocks instead of duplicating
the math.

`mean_anomaly` and `true_anomaly_from_mean` accept and return `Q` objects
so callers never need to strip units themselves:

- `mean_anomaly(dt: BatchQTime, period: ScalarQTime) -> BatchQAngle` — `M = 2π · dt / period`
- `true_anomaly_from_mean(M: BatchQAngle, eccentricity: ScalarFloatLike) -> (sin f, cos f)` — solve Kepler's equation

`true_anomaly_from_mean` uses harv's own solver (`harv.kepler._kepler_solver.kepler`),
a JAX port of the orvara eccentric-anomaly solver (Brandt et al. 2021, §3.1), which
follows Raposo-Pulido & Peláez (2017): a per-eccentricity piecewise-quintic starting
guess (RPP's series in the `e → 1`, `M → 0` corner), `sin E`/`cos E` from a Taylor
series plus a square root, and one Householder step. It makes no trig calls, which
matters on CPU: XLA splits long elementwise chains into several loop fusions and
recomputes their producers in each one, so trig calls in the solver are paid
several times over inside a likelihood. Contract:

- `eccentricity` is a scalar (plain or dimensionless `Q`); batch over eccentricities
  with `jax.vmap`. A non-scalar eccentricity raises `ValueError`.
- `M` may have any shape and any range.
- Accuracy: Kepler's equation is satisfied to float64 round-off of the range-reduced
  `M` for all `0 ≤ e ≤ 0.99999`. The range reduction subtracts `2π floor(M / 2π)`
  (not `fmod`, which XLA:CPU does not vectorize), accurate to `|M| eps`: the
  rounding `M = 2π · dt / period` already carries. Beyond that `(sin f, cos f)`
  stay finite and within `1e-8` of the unit circle (tested to `e = 1 − 1e-12`; the worst case is
  near `e = 1 − 1e-8`, `M → 0`). `(sin f, cos f)` agree with a converged Newton solve
  to `1e-13` for `e ≤ 0.9` (the error grows as `(1 − e)^(-3/2)` above that, the
  conditioning of `f(M)` near pericenter).
- Gradients come from a `jax.custom_jvp` with the analytic derivatives of `f(M, e)`,
  not from differentiating the iteration.
- `kepler` is `jax.jit`-compiled, so eager callers (plotting, simulation) make one
  dispatch per call rather than one per operation.

`jaxoplanet` is not a runtime dependency; it is in the `test` group only, to
cross-check the solver.

`rv_shape` and `thiele_innes_unit` remain pure functions on raw JAX arrays
or dimensionless `Q` objects, because their inputs are always already dimensionless at every call site:

- `rv_shape(sin_f, cos_f, eccentricity, arg_peri)` — RV shape function: cos(ω+f) + e·cos(ω)
- `thiele_innes_unit(cos_ω, sin_ω, cos_Ω, sin_Ω, cos_i)` — unit Thiele-Innes constants (a=1)

Orbital-element conversions translate between equivalent element sets. They accept
and return `Q` objects, and back the parameterization-conversion machinery (see
"Parameterization conversion"):

- `campbell_from_thiele_innes(A, B, F, G)` — invert physical Thiele-Innes constants
  to Campbell elements `(semi_major_axis, arg_peri, lon_asc_node, cos_i)`; adopts the
  `cos_i ≥ 0` convention and wraps angles into `[0, 2π)`.
- `thiele_innes_from_campbell(semi_major_axis, arg_peri, lon_asc_node, cos_i)` — the
  forward direction, returning physical Thiele-Innes constants `(A, B, F, G)`.
- `ecc_omega_from_sqrte_cosw_sinw(sqrte_cosw, sqrte_sinw)` — `(e, ω) = (sqrte_cosw² + sqrte_sinw², atan2(sqrte_sinw, sqrte_cosw))`.
- `sqrte_cosw_sinw_from_ecc_omega(eccentricity, arg_peri)` — `(√e·cos ω, √e·sin ω)`.

Higher-level convenience functions compose these building blocks:

- `compute_true_anomaly_components(time, period, eccentricity, time_peri)` — returns (sin f, cos f) at given times
- `rv_at_times(times, period, eccentricity, time_peri, arg_peri, rv_semiamp, v_sys)` — evaluates the full RV model
- `astrometric_orbit_at_times(times, period, eccentricity, time_peri, arg_peri, cos_i, lon_asc_node, semi_major_axis)` — returns (Δra, Δdec) offsets

The building blocks are shape-agnostic: they work for both scalar inputs
(`KeplerianBody`) and batched inputs (`jax.vmap` over parameter structs).

### `KeplerianOrientation`

Stores the three Euler angles (ω, Ω, i) that orient the orbital plane relative to the
observer, stored as sin/cos pairs for numerical stability under `jax.grad`. Provides:

- `from_angles(arg_peri, lon_asc_node, inclination)` — construct from angle Quantities
- `from_thiele_innes(A, B, F, G)` — invert Thiele-Innes constants to recover
  orientation + semi-major axis
- `rotation_matrix` — 3×3 rotation matrix (ZXZ Euler: R_z(Ω) @ R_x(i) @ R_z(ω))
- `thiele_innes_constants(semi_major_axis)` — compute (A, B, F, G)

The Thiele-Innes linearization is central to the astrometric model: by factoring out
the semi-major axis `a`, the orbital contribution to the sky plane is a linear
combination of `a · (A sin ψ + B cos ψ)` and `a · (F sin ψ + G cos ψ)`. This makes
`a` a linear parameter that can be analytically marginalized.

**Sky frame.** `rotation_matrix` maps the orbital plane into the classical
(visual-binary and Gaia DR3) frame: x = North (Δδ), y = East (Δα\*), z = away from
the observer. This frame is left-handed on the sky; the rotation itself is an
ordinary one. Consequently the Thiele-Innes constants give
`Δδ = A X + F Y` and `Δα* = B X + G Y`, the z component of a velocity is the radial
velocity (positive = receding), and `lon_asc_node` is the node at which the body
recedes. With these conventions the same `(ω, Ω, i)` describe a star's astrometric
orbit and its RV curve `K [cos(ω + f) + e cos ω]` with
`K = 2π a sin i / (P √(1 − e²)) > 0`, where `a` is that star's barycentric
semi-major axis. `tests/unit/kepler/test_nbody_system.py` pins this against
`astrometric_orbit_at_times` and `rv_at_times`.

### `KeplerianBody`

A full Keplerian orbit: `period`, `eccentricity`, `semi_major_axis`, `time_peri`, and an
optional `KeplerianOrientation`. Provides `get_position(time)` and `get_velocity(time)`
in 3D, accounting for the orbit orientation. Both accept `BatchQTime` and return
`BatchVec3QLength` / `BatchVec3QSpeed` respectively. Alternative constructors:

- `from_masses(period, e, m_total, m_body, time_peri)` — uses Kepler's 3rd law to
  derive the barycentric semi-major axis from the total system mass and this body's mass.
- `get_mass(m_total)` — returns the body mass using Kepler's 3rd law.

`KeplerianBody` is the *physical* orbit model. The models layer uses its own
lighter-weight parameterizations (see "Parameterizations") that are shaped to the
specific inference problem.

### `TwoBodySystem`

Combines a primary mass with a `KeplerianBody` companion. Derives total mass and
companion mass from Kepler's third law. Provides barycentric and relative
positions/velocities for both components via `position_barycentric(time, body_idx)`,
`position_relative(time)`, `velocity_barycentric(time, body_idx)`, and
`velocity_relative(time)`.

The `KeplerianBody` is the companion's barycentric orbit, so the primary's orbit has
argument of pericenter `ω + π` (and semi-major axis scaled by `m_companion / m_primary`).
Positions and velocities are in the sky frame of §`KeplerianOrientation`.

### Mass functions (`harv.kepler.masses`)

Pure, unit-aware functions that turn posterior orbital elements into physical
masses and physical orbit sizes. They are shape-agnostic (scalar or batched
inputs) and `jax.jit` / `jax.vmap` friendly. Used by the `Samples` derived
quantities (see "`Samples` container").

- `binary_mass_function(period, rv_semiamp, eccentricity) -> Q["mass"]` —
  `f(m) = P K^3 (1 - e^2)^{3/2} / (2 pi G) = m_2^3 sin^3 i / (m_1 + m_2)^2`,
  returned in `Msun`.
- `astrometric_mass_function(a_physical, period) -> Q["mass"]` —
  `f(m) = 4 pi^2 a^3 / (G P^2)`, returned in `Msun`. With `a` the primary's
  barycentric (photocentre) orbit size this equals `m_2^3 / (m_1 + m_2)^2`
  (unseen-companion assumption).
- `companion_mass_from_mass_function(mass_function, m_primary, sin_i=1.0) -> Q["mass"]`
  — solves `m_2^3 sin^3 i / (m_1 + m_2)^2 = f` for `m_2` by bisection;
  `sin_i=1` yields the minimum companion mass.
- `semi_major_axis_physical(a_angular, parallax) -> Q["length"]` — physical
  semi-major axis `a = (a_angular / parallax)` in `AU`.

______________________________________________________________________

## Layered architecture overview

The package follows a layered separation of concerns:

1. **Parameterizations** (`harv.models.parameterizations`) -- declare parameter
   names, units, roles (linear / nonlinear), and build design matrices. This is
   the single source of truth for what parameters a model has.

1. **Component models** (`harv.models.component`, `harv.models.extensions`,
   `harv.models.rv`, `harv.models.astrometry`) -- combine data + parameterization +
   extensions,evaluate log-likelihoods (marginalized or explicit), generate numpyro
   models. Extensions are pluggable modifiers that add parameters and/or alter the
   design matrix or covariance (jitter, trends, offsets, GP).

1. **Composition** (`harv.models.joint`) -- `JointModel` composes multiple
   component models with shared orbital parameters.

1. **Samplers** (`harv.samplers`) -- thin wrappers that draw prior samples,
   evaluate model log-probs, and perform rejection / MCMC. Samplers do not
   hardcode parameter names; they discover them from the model and prior.

______________________________________________________________________

## Parameter metadata (`harv.models.extensions.base.ParamInfo`)

`ParamInfo(eqx.Module)` is a frozen descriptor for a single model parameter:

| Field    | Type   | Default | Description                                    |
| -------- | ------ | ------- | ---------------------------------------------- |
| `name`   | `str`  | --      | Parameter name (must not contain `"."`)        |
| `unit`   | `str`  | --      | Physical unit string (e.g. `"day"`, `"km/s"`)  |
| `linear` | `bool` | `False` | Whether the parameter enters the design matrix |

Parameter names must not contain `"."` -- dots are reserved for
`JointModel` component-qualified keys (e.g. `"rv.jitter"`).

______________________________________________________________________

## Parameterizations (`harv.models.parameterizations`)

### `AbstractParameterization`

An `eqx.Module` that declares which parameters a model uses and how to
build the design matrix. Subclasses implement:

- `params() -> tuple[ParamInfo, ...]` -- all parameter descriptors
  (nonlinear first, then linear).
- `design_matrix(sin_f, cos_f, ..., nonlinear_values)` -- build the design matrix
  from true-anomaly components and unit-stripped nonlinear values.
- `default_prior(**kwargs) -> HarvPrior` -- return a `HarvPrior` with
  sensible default distributions for the parameters this parameterization
  declares.  The signature (which scale arguments are accepted) is
  parameterization-specific.  The base-class definition raises
  `NotImplementedError`; every concrete `@final` parameterization overrides it.

Derived convenience methods:

- `nonlinear_params()` -- filter to nonlinear entries.
- `linear_params()` -- filter to linear entries.

Prior-correction hooks, for linear parameters whose physical prior is not the Gaussian
reference used to marginalize them (`ThieleInnesAstrometry`, `ThieleInnesRV`):

- `applies_linear_prior_correction` (static property, default `False`) -- whether the
  hooks below are called at all.
- `linear_log_prior_correction(posterior) -> Array | None` -- log correction added to
  the marginal likelihood. `posterior` is a `LinearPosterior(names, mean, cov,
  prior_scale, prior_loc, truncation)` (`harv.models.parameterizations.base`): the
  marginalized names and the conditional mean, and, when the reference prior is a
  single Gaussian, the conditional covariance and the reference prior's standard
  deviations and means (`None` for a mixture). For a single *truncated* Gaussian,
  `truncation` is the resolved reference prior (its box) and `mean`, `cov` are the
  untruncated Gaussian's, the conditional being that Gaussian restricted to the box;
  otherwise `truncation` is `None` and `mean` is the conditional (mixture) mean.
  Default `None`.
- `linear_log_prior_correction_bound(posterior) -> Array | None` -- a cheap upper bound
  on that correction, for `log_prob(upper_bound=True)` (§Three `log_prob` calling
  conventions). `None` means that no correction applies. `+inf` means that no bound is
  known: the default of a parameterization that applies a correction, and the result for
  a mixture reference. NaN means that the bound could not be computed. After either of
  the last two the correction itself must be evaluated. It raises like the correction
  when only some of the corrected names are marginalized.

  `ThieleInnesAstrometry` and `ThieleInnesRV` use one closed form. The correction is the
  log of an average, over the physical prior, of (reference posterior / reference
  prior), which cannot exceed the maximum of that ratio. With `N(m, S)` the corrected
  block's Gaussian posterior in units of the reference prior (zero mean, unit variance),

  ```
  ln correction <= -½ ln det S + ½ mᵀ (I − S)⁻¹ m − ln Φ
  ```

  where `Φ` is the reference posterior's mass inside the truncation box (1 without
  one), since a box multiplies the ratio by a probability over `Φ`. It holds for any
  normalized prior on the block. The code factorizes `S` and `(1 + 10⁻¹²) I − S`, so that
  a direction the data do not constrain stays factorizable (this lowers the bound by
  `~10⁻¹²` nats for a prior no wider than the reference), and returns NaN if either is
  not positive definite. Tests pin `bound >= correction − 10⁻⁶` over realistic and adversarial
  posteriors. The two come closest without information in the data, where the bound
  is 0 and the quadrature of §`ThieleInnesAstrometry` gives `−6·10⁻⁷`.
- `sample_linear_posterior(posterior, key, conditional_draw, *, use_mean=False) ->
  Array | None` -- a draw (or the mean) of the marginalized linear parameters under
  the corrected prior, given a draw (or the mean) `conditional_draw` of the reference
  conditional. Default `None`, which keeps `conditional_draw`.

### `StandardRV`

Standard RV parameterization: `(period, eccentricity, phase_peri, arg_peri, rv_semiamp, v_sys)`.

- Nonlinear: `period`, `eccentricity`, `phase_peri`, `arg_peri`.
- Linear: `rv_semiamp`, `v_sys`.
- Design matrix shape: `(n_obs, 2)` with columns `[rv_shape(t), 1]`.

Also provides `eccentricity(nonlinear_values)` and `strip_nonlinear_for_design(nonlinear_values)`.

`default_prior(*, period_min, period_max, sigma_K0, sigma_v0, period_ref=Q(1, "yr"), **kwargs)`
returns a `HarvPrior` with:

- `period`: `LogUniform(period_min, period_max)` wrapped in `QD`
- `eccentricity`: `TruncatedNormal(0, 0.5, low=0, high=1)`, a half-normal cut at `e = 1`
  (`harv.stats.eccentricity.HALF_NORMAL_ECC`; see §Eccentricity disks for why)
- `phase_peri`: `PeriodicUniform(0, 1)` (see §`PeriodicUniform`)
- `arg_peri`: `QD(PeriodicUniform(0, 2π), "rad")`
- `rv_semiamp` linear prior: `PeriodDependentKPrior(sigma_K0, period_ref)` — a callable
  that scales the K prior with period and eccentricity
- `v_sys` linear prior: `QD(Normal(0, sigma_v0), unit)`

Any nonlinear or linear prior can be overridden by name via `**kwargs`.

### `SqrtEccRV`

Alternative RV parameterization using `√e·cos(omega)` and `√e·sin(omega)`:

- Nonlinear: `period`, `sqrte_cosw`, `sqrte_sinw`, `mean_longitude`.
- Linear: `rv_semiamp`, `v_sys`.
- Design matrix shape: `(n_obs, 2)` -- same columns, different internal derivation.

`e = sqrte_cosw² + sqrte_sinw²` and `ω = atan2(sqrte_sinw, sqrte_cosw)`.
`mean_longitude` is the mean longitude at the data's `time_ref`,
`λ = ω + M(time_ref) = ω − 2π·phase_peri` (an angle, in `rad`). The model recovers
`phase_peri = (ω − λ) / 2π` and then solves Kepler's equation as for `StandardRV`.

This parameterization has better sampling geometry for low eccentricities. Near
`e = 0`, `ω` and `phase_peri` are individually unconstrained, but the data pin the
combination `λ`, since `ω + f ≈ λ + 2π(t − time_ref)/P`. Sampling
`(√e cos ω, √e sin ω, λ)` therefore removes both the polar singularity at `e = 0` and
the `ω`–`phase_peri` ridge; replacing only `(e, ω)` while keeping `phase_peri` leaves
the ridge, and NUTS mixes no better than with `StandardRV`.

The coordinates use `√e` rather than `e` because of the prior. The area element on the
disk is `e^{1/2} d(e^{1/2}) dω = de dω / 2`, so a prior `p(e)` with uniform `ω` has
density `p(e) / π` in these coordinates: flat for uniform `e`, flat at the origin for
the default half-normal, and only a mild cusp (`∝ e^{-0.133}`) for the Kipping prior. In `(e cos ω, e sin ω)` the same prior is
`p(e) / (2π e)`, whose spike at the origin NUTS under-samples (measured: the 1% quantile
of `e` came out ~10× too large). `e = x² + y²` also has a finite gradient at the origin.

`default_prior(*, period_min, period_max, sigma_K0, sigma_v0, period_ref=Q(1, "yr"), **kwargs)`
returns a `HarvPrior` with the same period / linear (`rv_semiamp`, `v_sys`) priors as
`StandardRV.default_prior`, plus:

- `mean_longitude`: `QD(PeriodicUniform(0, 2π), "rad")`, like `arg_peri` in `StandardRV`

Passing `phase_peri=` raises `TypeError`, since `SqrtEccRV` has no such parameter
and the override would otherwise be silently ignored as an extension prior. A `mean_longitude=` override must carry an angle unit (e.g.
`QD(PeriodicUniform(0, 2π), "rad")`), as for `arg_peri`.

- `sqrte_cosw`, `sqrte_sinw`: `joint(("sqrte_cosw", "sqrte_sinw"), HalfNormalDisk())`,
  the default half-normal eccentricity prior with uniform `omega`, written as a density
  on the unit disk (see §Joint nonlinear priors and §Eccentricity disks)

This is the same prior `StandardRV` puts on `(eccentricity, arg_peri)`, so the two
parameterizations target the same posterior and converting samples between them changes
nothing but sampling efficiency. Every draw is a bound orbit (`e < 1`). Pass
`**joint(("sqrte_cosw", "sqrte_sinw"), UnitDisk())` for a prior uniform on the disk,
which in these coordinates is uniform in `e`.

Override both names together, `default_prior(..., sqrte_cosw=d1, sqrte_sinw=d2)`; replacing
only one leaves the other's `JointPrior` incomplete and `HarvPrior` raises
`ValueError`. Independent scalar priors whose support extends past the disk (e.g.
`Uniform(-1, 1)` on each) admit unbound orbits; see `docs/sharp-bits.md`.

### `ThieleInnesRV`

RV parameterization whose orbit amplitudes are linear, the RV analogue of
`ThieleInnesAstrometry`. Expanding the RV shape,

```
v = K [cos(ω + f) + e cos ω] + v_sys
  = (K cos ω)(cos f + e) − (K sin ω) sin f + v_sys
```

so with `rv_kcosw = K cos ω` and `rv_ksinw = K sin ω` the model is linear in three
parameters and `arg_peri` leaves the sampled set:

- Nonlinear: `period`, `eccentricity`, `phase_peri` (3, against 4 for `StandardRV`).
- Linear: `rv_kcosw`, `rv_ksinw`, `v_sys`.
- Design matrix shape: `(n_obs, 3)` with columns `[cos f + e, −sin f, 1]`, built from
  the same `(sin_f, cos_f)` that `RVModel` gets from Kepler's equation.

The two amplitudes are the RV counterparts of the Thiele-Innes constants `C` and `H`
(scaled by `2π / (P √(1 − e²))`). Campbell values follow as
`K = hypot(rv_kcosw, rv_ksinw) ≥ 0` and `ω = atan2(rv_ksinw, rv_kcosw)`
(§Parameterization conversion).

`default_prior(*, period_min, period_max, sigma_K0, sigma_v0, period_ref=Q(1, "yr"),
**kwargs)` mirrors `StandardRV.default_prior`: `period`, `eccentricity`,
`phase_peri` and `v_sys` as there, and `rv_kcosw`, `rv_ksinw` each get
`PeriodDependentKPrior(sigma_K0, period_ref)`.

**The prior is exactly `StandardRV`'s.** The physical prior is the same as there: `K`
Gaussian with scale `σ_K(P, e)` (equivalently `|K|` half-normal) and `ω` uniform, so
`p(K = 0) > 0` and the period only scales it. In the amplitude plane that prior is
isotropic with density `∝ exp(−K²/2σ_K²) / K`, which diverges at the origin; no
Gaussian prior on the amplitudes has that shape (two Gaussians give a Rayleigh law on
`K`, which vanishes at `K = 0`). It is, however, a scale mixture of Gaussians:
`(rv_kcosw, rv_ksinw) | λ ~ N(0, λ σ_K² I)` with `λ ~ Beta(1/2, 1/2)`. harv integrates
`λ` out exactly as a correction to the Gaussian marginalization:

- The `PeriodDependentKPrior` Gaussians, `N(0, σ_K²)` on each amplitude, are the
  *reference* prior for the analytic marginalization, which gives `Z_gauss` and the
  amplitudes' conditional posterior `N(m, S)` (the 2×2 block, all other linear
  parameters marginalized).
- The physical prior is the reference times `√(2/π) σ_K / K`, so

  ```
  ln Z = ln Z_gauss + ln(√(2/π) σ_K) + ln E_post[1/K]
  E_post[1/K] = √(2/π) ∫₀^∞ det(I + u² S)^(−1/2) exp(−½ u² mᵀ (I + u² S)⁻¹ m) du
  ```

  using `1/K = √(2/π) ∫₀^∞ exp(−u² K²/2) du` and the closed-form Gaussian expectation
  of each term. The 1-D integral is smooth and bounded; it is evaluated with a fixed
  Gauss-Legendre rule after mapping `u` to a finite interval (a module constant, so
  the path stays `jit`/`vmap`/`grad` safe, as for §Support-constrained and mixture
  linear priors), with tests pinning its accuracy against adaptive quadrature over
  weak, strong and degenerate (`S` near-singular) cases, and against the same
  integral written in `S`'s eigenvalues (no `det S`). `det S` cancels as the
  amplitudes' correlation tends to 1, to about `ε cond(S) / 4` relative, which
  matters only for `m ≈ 0` (otherwise the integrand is cut off at `u ~ 1/|m|`):
  there the result is within `10⁻⁹` nats up to `cond(S) = 10⁸` (a posterior std
  ratio of `10⁴`), `~2·10⁻⁸` at `10¹²` and `~10⁻⁶` at `10¹³` (measured). The
  smaller eigenvalue is floored at `10⁻¹⁴` of the largest variance (a clamp on
  `det S`), so a combination pinned tighter than that, or a singular `S`, is
  treated as pinned at that level and the value and its gradient stay finite;
  with `m = 0` the exact value grows like `ln(1/ε)` as the pinning `ε` tightens,
  so there it is capped rather than exact. When the data carry no
  information (`m = 0`, `S = σ_K² I`) the correction is exactly zero.
- **Posterior draws** of the amplitudes use the same representation: the conditional
  posterior is the mixture over `u` of the Gaussians `N(m_u, S_u)` obtained by adding
  precision `u² I` to `S⁻¹`, with weights proportional to the integrand. Draw a node
  with those weights, then the amplitudes from its Gaussian, then the remaining linear
  parameters from their Gaussian conditional given the amplitudes.
- **It never runs with the Rayleigh prior.** The correction exists only on the
  marginalized path, so wherever it cannot apply harv raises rather than silently
  using the Gaussian amplitudes as the prior:
  - `ValueError` (naming the remedy: marginalize both amplitudes, or use
    `StandardRV`) whenever linear priors are in play (marginalized or sampled) and
    `rv_kcosw` and `rv_ksinw` are not both marginalized: a
    `marginalized_names` that omits either, a non-Gaussian prior on either (auto mode
    then samples it), `numpyro_model(..., marginalized=False)` (also for a
    `JointModel` holding a `ThieleInnesRV` component), the `RejectionSampler` or
    `NumpyroSampler` with such `marginalized_names`, an `extra_model` that sets
    either amplitude or leaves them unmarginalized, and an amplitude requested as
    marginalized but then given a value (`linear_values`, `explicit_linear`, or in
    auto mode the parameter dict) or a `Delta` prior. The check reads the set
    actually marginalized, once every value and `Delta` prior has taken its name
    out, on every marginalized path (single component and `JointModel`). The one
    exception is both amplitudes fixed by `Delta` priors, which needs no prior on
    them, where the fixed values go through marginalization (auto mode, or both
    listed in `marginalized_names`): the correction hooks then see a posterior
    holding neither and apply no correction (one holding only one raises). With
    `marginalized_names=()` and priors given, it raises: that call never applies
    the `Delta` values. Explicit evaluation without
    `linear_priors` is the bare likelihood, with no linear prior at all, so it is
    not refused (§Three `log_prob` calling conventions). An `extra_model` without
    linear priors is refused too unless it sets both amplitudes (its own prior on
    them): an amplitude it leaves out would otherwise sit at 0 with no prior.
  - A runtime error (`eqx.error_if`) unless the two amplitudes' reference priors are
    zero-mean with equal scales, the isotropic case the correction covers.
    `default_prior` raises `TypeError` when only one of `rv_kcosw`, `rv_ksinw` is
    overridden.
  - `NotImplementedError` when another marginalized parameter's prior is truncated or
    a mixture (no single Gaussian conditional).
- Nothing is evaluated at a point estimate.
  A test checks `ln Z` against brute-force integration over `(K, ω)` (a NumPy prototype agrees
  to Monte Carlo precision).

Joint RV + astrometry fits still need `StandardRV`/`StandardAstrometry`: tying
these amplitudes to the astrometric Thiele-Innes constants involves the parallax, which
is itself linear (§The RV / astrometry tie). A `JointModel` whose marginalization takes
the joint path (shared or tied linear parameters) raises `NotImplementedError` for a
`ThieleInnesRV` component; its per-component path works.

### `StandardAstrometry`

Standard along-scan astrometry parameterization:

- Nonlinear: `period`, `eccentricity`, `phase_peri`, `arg_peri`, `lon_asc_node`, `cos_i`.
- Linear: `ra0`, `dec0`, `pmra`, `pmdec`, `parallax`, `semi_major_axis`.
- Design matrix shape: `(n_obs, 6)` following Holl et al. (2022), Appendix A.

The design matrix columns are
`[sin(psi), cos(psi), sin(psi)*dt, cos(psi)*dt, H_parallax, TI_orbit]`
where the Thiele-Innes orbital element combines the (A, B, F, G) constants
with the X, Y orbital coordinates.

`default_prior(*, period_min, period_max, sigma_a0, sigma_parallax, sigma_pos,
sigma_vtan, period_ref=Q(1, "yr"), scale_parallax=None, **kwargs)` returns a
`HarvPrior` with:

- `period`, `eccentricity`, `phase_peri`, `arg_peri`: same defaults as
  `StandardRV.default_prior`
- `cos_i`: `Uniform(-1, 1)`
- `lon_asc_node`: `QD(PeriodicUniform(0, 2π), "rad")`
- `semi_major_axis`: `PeriodDependentSemiMajorAxisPrior(sigma_a0, period_ref,
  scale_parallax)` — a callable that scales the semi-major axis prior with period
  and parallax
- `parallax`: `QD(HalfNormal(sigma_parallax), "mas")` — marginalizable, but
  explicitly sampled by default because the `semi_major_axis` and proper-motion
  callables read its sampled value (§Linear prior classification, *Pinned*)
- `ra0`, `dec0`: `QD(Normal(0, sigma_pos), "mas")`
- `pmra`, `pmdec`: `ParallaxDependentProperMotionPrior(sigma_v0=sigma_vtan,
  scale_parallax=scale_parallax)` — a callable that scales the proper-motion prior
  with parallax, keeping the prior fixed in velocity space

`scale_parallax` (an angle, default `None`) is passed to the three callables. When
set, their widths use this fixed parallax (e.g. the catalog value) instead of the
sampled one, nothing reads `parallax`, and auto mode marginalizes it under its own
`HalfNormal(sigma_parallax)` prior. The value sets the widths only and never becomes
a prior on `parallax`. See §`PeriodDependentSemiMajorAxisPrior` for when to use it.

Any nonlinear or linear prior can be overridden by name via `**kwargs`. When a
linear prior is supplied directly (e.g. `parallax=QD(...)`), the corresponding
scale argument (`sigma_parallax`, etc.) must be omitted — passing both raises
`TypeError`.

### `ThieleInnesAstrometry`

Alternative astrometry parameterization that moves the four Thiele-Innes constants
`(A, B, F, G)` from the nonlinear to the linear parameter set, reducing the
nonlinear space from 6-D to 3-D.  This is the approach described in Hsieh et al.
("Astrometric Orbit Fitting with Marginalization over Linear Parameters").

- Nonlinear: `period`, `eccentricity`, `phase_peri`.
- Linear: `ra0`, `dec0`, `pmra`, `pmdec`, `parallax`, `ti_A`, `ti_B`, `ti_F`, `ti_G`.
- Design matrix shape: `(n_obs, 9)`.

**The prior is exactly `StandardAstrometry`'s.** With the correction on (the
default, `orientation_prior="exact"`) the physical prior is the one
`StandardAstrometry.default_prior` puts on the Campbell elements: `ω` and `Ω`
uniform, `cos i` uniform, and `a₀` half-normal with scale
`σ_a = sigma_a0 (P / period_ref)^(2/3) ϖ` (the signed Gaussian on `semi_major_axis`),
so the two parameterizations have the same evidence. No Gaussian prior on the four
constants has that shape, but it is a Gaussian scale mixture. With
`z₊ = (A + G + i(B − F)) / 2` and `z₋ = (A − G + i(B + F)) / 2`, harv's convention
(`thiele_innes_unit`) gives `z₊ = a₀ (1 + cos i) e^{i(Ω+ω)} / 2` and
`z₋ = a₀ (1 − cos i) e^{i(Ω−ω)} / 2`, and the physical prior is

```
U ~ Uniform(0, 1),  V ~ Beta(1/2, 1/2),
z₊ | U, V ~ N(0, σ_a² U² V I₂),  z₋ | U, V ~ N(0, σ_a² U² (1 − V) I₂)
```

(the moments `E[|z₊|^{2m} |z₋|^{2n}]` agree for all `m, n`). harv integrates
`(U, V)` out exactly as a correction to the Gaussian marginalization, the 2-D
analogue of `ThieleInnesRV`'s:

- The `ti_*` Gaussians are the *reference* prior for the analytic marginalization,
  which gives `Z_ref` and the conditional posterior `N(m, S)` of `z = (z₊, z₋)/σ_a`
  (the 4×4 block, all other linear parameters marginalized). `default_prior` makes
  them `N(0, 2σ_a²)` each, i.e. `N(0, σ_a² I)` on `z`, so the mixture covariances
  never exceed the reference and every term below stays finite. The correction reads
  `σ_a` as `ti_A`'s reference scale over `√2`.
- Given `(U, V)` the prior is Gaussian, so with `D = diag(d₊, d₊, d₋, d₋)`,
  `d₊ = U²V`, `d₋ = U²(1 − V)`, `C = (I − D)^{1/2}` and `M = D + C S C`,

  ```
  ln Z = ln Z_ref + ln E_{U,V}[ det(M)^{−1/2} exp(−½ mᵀC M⁻¹ C m) ]
  ```

  The integrand is bounded (it tends to the Savage-Dickey ratio
  `N(0; m, S) / N(0; 0, I)` as `U → 0`) and is a ratio of two polynomials in
  `(d₊, d₋)`, quadratic in each, whose coefficients are principal minors of `S`
  computed once per evaluation. When the data carry no information (`m = 0`,
  `S = I`) the correction is exactly zero.
- **Quadrature.** `(U, V)` are integrated with fixed-size Gauss-Legendre panels
  (module constants, so the path stays `jit`/`vmap`/`grad` safe), in polar
  coordinates `V = sin² x` (which removes the Beta endpoint singularities): an outer
  rule in `U` and, for each `U` node, an inner rule in `x`, each panel uniform in the
  smaller scale `s = U sin x` or `U cos x` (or in `ln s`). Panel edges follow the
  integrand, all under `stop_gradient`:
  - *Outer.* A few dozen probes of the log-integrand (max over a few `x`), spaced in
    `ln(U / (1 − U))` from below the smallest posterior width (every eigen-, pair and
    conditional width of `S`, so correlations between `z₊` and `z₋` count) to
    `1 − U ≈ 1 / 20(|m₊| + |m₋|)²`, place `ln U` panels evenly over where the
    integrand is within 15 nats of its top, with extra edges where it is 3 nats down
    and a linear panel below where it is negligible (or flat).
  - *Inner.* In the half of `x` where one pair has the smaller prior variance `s²`,
    the other's is at least `U²/2`, so the first sees an effective 2×2 posterior
    (`S`'s block conditioned on that prior); its widths and mean place a linear
    panel below half its smallest width, `ln s` panels above, and edges at its data
    cut-off levels. Far from the origin the integrand peaks at `U → 1`,
    `V = |m₊| / (|m₊| + |m₋|)`, with a width `∝ 1 / |m|` in `x`; edges at a few
    widths either side of it resolve the peak.
  About 4.4·10³ nodes. Tests pin the result to `≤ 10⁻⁴` nats against independent
  references (a dense graded rule, the same expectation written in `z` space, and
  adaptive quadrature): for posteriors up to `|m| = 15` (data demanding
  `a₀ = 15σ_a`), conditioning up to `10⁸`, and `z₊`/`z₋` correlations up to
  `1 − 10⁻⁸`, including near face-on, edge-on, sub-orbit and non-detection cases;
  realistic posteriors come out within `~10⁻⁶` (measured). `S` is floored at
  `10⁻¹⁴` of its largest variance, above rounding: a combination of `z` pinned
  tighter than that (a `z₊`/`z₋` correlation within ~`10⁻¹⁴` of 1, or a singular
  `S`) is treated as pinned at that level, so the value and its gradient stay
  finite. With `m = 0` the exact value grows like `ln(1/ε)` as the pinning `ε`
  tightens, so there it is capped rather than exact.
- **Posterior draws** use the same representation: the conditional posterior is the
  mixture over the quadrature nodes of the Gaussians obtained by adding precision
  `D⁻¹ − I` on `z`, with weights proportional to the integrand. Draw a node with
  those weights, then move the reference draw onto that node's Gaussian (Matheron's
  rule), which conditions every linear parameter at once.
- **Truncated references.** When another marginalized parameter has a truncated
  Gaussian prior (`parallax` under `scale_parallax`), the reference conditional is a
  truncated Gaussian. Each node's term is then multiplied by its posterior mass inside
  the box over that of the reference (`Φ_node / Φ_ref`), and draws come from the
  node's truncated Gaussian. Both masses are taken in the tail away from the mass
  (§Support-constrained and mixture linear priors, Numerics), so a reference many σ
  outside its box stays finite. Such a box acts as data at its edge, pulling `z`
  along its cross-covariance, so the rule's panels (probe range, outer and inner
  edges, large-amplitude peak) are placed for `z`'s conditional mean and
  covariance given the truncated parameter at the box's nearest edge (`m`, `S`
  when the reference mean is inside the box). Tests pin a parallax 30σ below its
  box, correlated 0.99 to 0.9999 with `Re z₊`, to `10⁻⁵` nats of a dense
  reference. A node whose conditional variance rounds to 0 is a point mass (box
  mass 1 or 0), and a node term that is not a number gets no weight, in the
  correction and in the draws, without changing the other nodes' weights. One constrained parameter is
  supported; `NotImplementedError` for more, and for a mixture prior on any
  marginalized parameter.
- **It never runs with the Gaussian `ti_*` as the prior.** The correction exists only
  on the marginalized path, so wherever it cannot apply harv raises rather than
  silently using the reference:
  - `ValueError` (naming the remedy: marginalize all four, use
    `StandardAstrometry`, or pass `orientation_prior="gaussian"`) whenever the
    four constants are not all marginalized while linear priors are in play
    (marginalized or sampled): a `marginalized_names` that omits any, a
    non-Gaussian prior on any (auto mode then samples it),
    `numpyro_model(..., marginalized=False)` (also for a `JointModel` holding such a
    component), the samplers with such `marginalized_names`, an `extra_model` that
    sets some of them or leaves them unmarginalized, and a constant
    requested as marginalized but then given a value or a `Delta` prior. As for
    `ThieleInnesRV`, the check reads the set actually marginalized, on every
    marginalized path; the one exception is all four fixed by `Delta` priors that go
    through marginalization (auto mode, or listed in `marginalized_names`), where
    the hooks see none of them and apply no correction (some only raises). With
    `marginalized_names=()` and priors given, it raises, as for `ThieleInnesRV`.
    Explicit evaluation without `linear_priors` is the bare likelihood and is not
    refused, and an `extra_model` without linear priors must set all four, as for
    `ThieleInnesRV`.
  - A runtime error (`eqx.error_if`) unless the four reference priors are zero-mean
    with equal scales. `default_prior` raises `TypeError` when only some of the four
    are overridden.
  - On the joint marginalization path (shared or tied linear parameters), at most one
    component may apply corrections (`NotImplementedError` otherwise); a block shared
    by several components counts once. That component's corrections and draws use the
    full joint posterior, factorized across its blocks (§`KeplerianCompanion`).
- **Cost.** About 4.4·10³ cheap node evaluations per likelihood call: ~25 µs per
  evaluation in a large CPU `vmap` (the rejection sampler), and ~0.3 ms for a single
  value-and-gradient call (NUTS). Relative to the Gaussian marginalization itself,
  the cost depends on the CPU: measured end to end in the rejection sampler on
  DR4-like data, it was 4–30× (4.4× on a 16-core x86 workstation, ~30× on an
  Apple M4 Max): the cheap path ran several times faster on the M4 Max, the quadrature about
  as fast on both. Those ratios are for evaluating every draw. The rejection sampler
  skips the quadrature for negligible draws (`skip_negligible_samples`, §Algorithm).
  Measured cost per prior draw in µs, all draws → with skipping, on Gaia-4 (with
  jitter) and on simulated DR4-like data (66 epochs over 5.5 yr, 0.1 mas, a 1 mas
  parallax under a 5 mas wide prior; S/N of the whole orbit after projecting out the
  five astrometric parameters; M4 Max, one JAX device, medians over five data seeds):

  | Data                 | `parallax` sampled | `scale_parallax` set |
  | -------------------- | ------------------ | -------------------- |
  | Gaia-4               | 29 → 1.7           | 63 → 3.0             |
  | no orbit             | 29 → 3.7           | 65 → 64              |
  | S/N 3                | 29 → 3.6           | 63 → 65              |
  | S/N 10               | 27 → 2.3           | 61 → 63              |
  | S/N 30               | 26 → 1.5           | 59 → 2.8             |
  | S/N 10, `P` = 3000 d | 27 → 2.7           | 62 → 59              |
  | S/N 30, `P` = 3000 d | 30 → 1.8           | 63 → 13              |

  `AugmentedThieleInnesAstrometry` cost 1.0 and 1.7–1.9 µs on the simulated data. With a
  sampled parallax, most draws have a parallax that the data exclude and are skipped
  whatever the orbit. Without that, only a strong orbit signal makes draws negligible.
- **Trade-offs against `StandardAstrometry`.** The two have the same prior and the
  same evidence; they differ in what is sampled, and what matters is the time to a
  target effective sample size, not the cost of one likelihood call. A time-to-ESS
  benchmark (ESS 256, the three parameterizations under rejection sampling and under
  NUTS warm-started from a short rejection run; simulated DR4-like data from S/N 0 to
  100, face-on, edge-on and partial orbits, the Gaia-4 pre-release astrometry, and the
  joint Hipparcos + DR4 fit of HD 4747) gave the measurements below.
  `docs/at-scale.md` ("Choosing an astrometric parameterization") turns them into user
  guidance: rejection sampling with a Thiele-Innes parameterization for
  non-detections, weak signals and orbits longer than the baseline, NUTS with
  `AugmentedThieleInnesAstrometry` for detected orbits.
  - *Rejection sampling.* `StandardAstrometry` samples `(ω, Ω, cos i)` on top of
    `(P, e, phase)`. Once the data constrain each angle to a fraction `f` of its
    range, the acceptance rate drops by roughly `f³` relative to
    `ThieleInnesAstrometry`, which marginalizes them; for a detected orbit that
    is orders of magnitude, far more than the per-call cost. The cost matters most
    where acceptance is already high (weak data, non-detections), and there few draws
    are needed. Measured: for detected orbits `StandardAstrometry` was 40–500×
    slower (no usable ESS at S/N ≥ 30), and for non-detections 2–5× slower than
    `AugmentedThieleInnesAstrometry`. At S/N ~100 and on Gaia-4 no parameterization
    reached a useful ESS with a sampled parallax. The two Thiele-Innes
    parameterizations are compared below, under `AugmentedThieleInnesAstrometry`.
  - *NUTS.* Dimension costs NUTS much less than it costs rejection sampling, so the
    per-call cost weighs more. `StandardAstrometry` is cheaper per gradient step
    than `ThieleInnesAstrometry`, but it needs 3–4× more steps per draw on
    simulated orbits and ~20× more on HD 4747: its angles carry the `(ω + π, Ω + π)`
    mirror and the near-face-on `ω`–`Ω` degeneracy, which NUTS does not cross well,
    and the Thiele-Innes parameterizations have neither, since the angles are
    marginalized. Measured: `AugmentedThieleInnesAstrometry` reached ESS 256 in
    5.5–10 s, the fastest or within 1 s of the fastest on every problem, with the
    fewest R̂ misses. `ThieleInnesAstrometry` was 7–9× slower (the gradient
    through the quadrature, mostly in warmup). `StandardAstrometry` was close on
    Gaia-only fits and ~6× slower than `AugmentedThieleInnesAstrometry` on
    HD 4747.
  - *`orientation_prior="gaussian"`* costs as much as the Gaussian marginalization
    alone but uses the Gaussian prior on the constants, which differs from the
    physical prior most where the prior matters: weak or non-detections, evidence
    comparisons, and short periods: for an unconstrained orbit the marginal
    likelihood with four Gaussian amplitudes falls as `P^(−8/3)` instead of
    `P^(−2/3)`, which pulls the period posterior to the shortest periods (shown in
    the astrometry parameterizations tutorial). Measured: it lowered ln Z by 0.7–6.7
    nats against the exact prior (2.2 on HD 4747) and shifted the posteriors, most on
    partial orbits, weak signals and HD 4747, so `"exact"` stays the default.
  - *`AugmentedThieleInnesAstrometry`* samples `(U, V)` instead of integrating
    them (§`AugmentedThieleInnesAstrometry`): the same prior, a likelihood call
    as cheap as the Gaussian marginalization, and a 5-D instead of 3-D nonlinear
    space. Under NUTS it is the fastest of the three (above). Under rejection sampling
    it needs more prior draws, and `ThieleInnesAstrometry` costs more per draw.
    `ThieleInnesAstrometry` relative to it, measured with `skip_negligible_samples` on
    the simulated data of the table above (median and range of the ratio over five data
    seeds; ESS of the evidence, at least 18 in every run):

    | Data                 | ESS per draw     | ESS/s, `parallax` sampled | ESS/s, `scale_parallax` set |
    | -------------------- | ---------------- | ------------------------- | --------------------------- |
    | no orbit             | 2.0 (1.5–2.5)    | 0.62 (0.42–0.78)          | 0.07 (0.05–0.10)            |
    | S/N 3                | 2.2 (2.0–2.5)    | 0.64 (0.58–0.74)          | 0.07 (0.06–0.12)            |
    | S/N 10               | 6.4 (5.1–9.8)    | 2.6 (2.2–4.5)             | 0.16 (0.14–0.19)            |
    | S/N 10, `P` = 3000 d | 13.8 (11.5–23.7) | 4.9 (4.7–9.6)             | 0.46 (0.35–0.96)            |
    | S/N 30, `P` = 3000 d | 5.9 (4.1–7.3)    | 3.5 (2.5–4.4)             | 0.78 (0.74–1.02)            |
    | S/N 30               | 3.0 (2.3–3.9)    | —                         | 2.0 (1.6–2.3)               |

    ESS per draw is for a sampled parallax, except at S/N 30 inside the baseline, where
    only `scale_parallax` gave an ESS above 10; `scale_parallax` changes it little. On
    the joint Hipparcos + DR4 fit of HD 4747 it was 8 (three sampler seeds). So with a
    sampled parallax `ThieleInnesAstrometry` is the faster one for detected and partial
    orbits. With `scale_parallax`, which is faster with either one,
    `AugmentedThieleInnesAstrometry` is, until the signal is strong enough for most
    draws to be skipped. On Gaia-4 with jitter and `scale_parallax`,
    `ThieleInnesAstrometry` got an ESS of 24–36 from 3·10⁶ draws in 9 s, and
    `AugmentedThieleInnesAstrometry` 5–8 from 10⁷ draws in 22 s (three sampler seeds).
    The ratios of ESS/s depend on the CPU's cost ratio (see Cost).

With `orientation_prior="gaussian"` no correction is applied and the `ti_*`
Gaussians *are* the prior (`default_prior` then gives each `N(0, σ_a²)`, as
before); everything above is skipped and nothing is required of the marginalization.
`applies_linear_prior_correction` (an `AbstractParameterization` property, `False`
by default) reports `orientation_prior == "exact"`; joint models read it to skip the
conditional solve and to refuse ties into the component (§Tied linear parameters).

Constructor parameters:

| Parameter                   | Type           | Default | Description                                                             |
| --------------------------- | -------------- | ------- | ----------------------------------------------------------------------- |
| `orientation_prior`         | `str`          | `"exact"` | `"exact"`: the physical prior (above). `"gaussian"`: the `ti_*` Gaussians are the prior. Anything else raises `ValueError`. |

After sampling with this parameterization, convert the Thiele-Innes linear parameters
to Campbell elements via
`samples.convert_parameterization(source=ThieleInnesAstrometry(...), target=StandardAstrometry())`
or the convenience wrapper `samples.thiele_innes_to_campbell()`.

**Limitation**: the RV forward model is not linear in `(A, B, F, G)`, so joint
RV+astrometry fits must use `StandardAstrometry`.

`default_prior(*, period_min, period_max, sigma_a0, sigma_parallax, sigma_pos,
sigma_vtan, period_ref=Q(1, "yr"), scale_parallax=None, **kwargs)` returns a
`HarvPrior` with:

- Nonlinear: `period` (log-uniform), `eccentricity` (half-normal, as `StandardRV`),
  `phase_peri` (`PeriodicUniform(0, 1)`).
- Linear: `ra0`, `dec0`, `pmra`, `pmdec`, `parallax` -- same defaults as
  `StandardAstrometry.default_prior`, including `scale_parallax`.
- Linear (TI constants): `ti_A`, `ti_B`, `ti_F`, `ti_G` -- each gets a
  `PeriodDependentSemiMajorAxisPrior(√2 sigma_a0, period_ref, scale_parallax)` with
  the correction on (the reference above), and `sigma_a0` itself with it off. Either
  way the width scales with period and parallax as `semi_major_axis` does in
  `StandardAstrometry`, which also keeps the units consistent (TI constants are
  angular; `sigma_a0` is a length). When the width reads the sampled `parallax`
  (`scale_parallax=None`), `parallax` stays explicitly sampled and the correction is
  conditional on it; with `scale_parallax` it is marginalized and the truncated
  reference above applies.

### `AugmentedThieleInnesAstrometry`

The exact prior of `ThieleInnesAstrometry` with its scale-mixture variables
`(U, V)` *sampled* instead of integrated. The three astrometry parameterizations put the
same physical prior on the orbit (`ω`, `Ω`, `cos i` uniform, `a₀` half-normal of scale
`σ_a`) and have the same evidence; they differ in what is sampled:

| Parameterization | Sampled | Orbit amplitudes (linear) |
|---|---|---|
| `StandardAstrometry` | `period`, `eccentricity`, `phase_peri`, `arg_peri`, `lon_asc_node`, `cos_i` | `semi_major_axis` |
| `AugmentedThieleInnesAstrometry` | `period`, `eccentricity`, `phase_peri`, `ti_u_mixture`, `ti_w_mixture` | `ti_z_plus_real`, `ti_z_plus_imag`, `ti_z_minus_real`, `ti_z_minus_imag` |
| `ThieleInnesAstrometry` | `period`, `eccentricity`, `phase_peri` | `ti_A`, `ti_B`, `ti_F`, `ti_G` |

Given `(U, V)` the prior on the orbit amplitudes is exactly Gaussian, so each
likelihood call is a plain Gaussian marginalization (no correction, no quadrature).
It is the recommended parameterization for NUTS; under rejection sampling it trades
the cheaper likelihood for more prior draws than `ThieleInnesAstrometry`
(§`ThieleInnesAstrometry`, Trade-offs, has the measured comparison). It is
exported from `harv.models.parameterizations`, like `ThieleInnesAstrometry`.

- Nonlinear: `period`, `eccentricity`, `phase_peri`, `ti_u_mixture` (`U`),
  `ti_w_mixture` (`w`, with `V = sin²(π w / 2)`). They are nuisance parameters of the
  prior with no physical meaning of their own. The sampled variable is `w` and not `V`
  because `w` is uniform, while `V`'s `Beta(1/2, 1/2)` density is infinite at 0 and 1.
  `optimize` and `Samples.map_sample` maximize the density in the sampled coordinates,
  so in `V` they would have no finite optimum: whenever the data allow one of `z₊`,
  `z₋` to vanish, that end would win whatever the likelihood says.
- Linear: `ra0`, `dec0`, `pmra`, `pmdec`, `parallax`, and the real and imaginary
  parts of `z₊ = (A + G + i(B − F))/2` and `z₋ = (A − G + i(B + F))/2`, the circular
  components of the Thiele-Innes constants in harv's convention
  (`thiele_innes_unit`): `z₊ = a₀ (1 + cos i) e^{i(Ω+ω)}/2`,
  `z₋ = a₀ (1 − cos i) e^{i(Ω−ω)}/2`.
- Design matrix shape: `(n_obs, 9)`: `ThieleInnesAstrometry`'s columns mapped
  through `A = Re z₊ + Re z₋`, `G = Re z₊ − Re z₋`, `B = Im z₊ + Im z₋`,
  `F = Im z₋ − Im z₊`.

`default_prior(*, period_min, period_max, sigma_a0, sigma_parallax, sigma_pos,
sigma_vtan, period_ref=Q(1, "yr"), scale_parallax=None, **kwargs)` returns a
`HarvPrior` with:

- Nonlinear: `period`, `eccentricity`, `phase_peri` as `ThieleInnesAstrometry`;
  `ti_u_mixture` and `ti_w_mixture ~ Uniform(0, 1)`.
- Linear: `ra0`, `dec0`, `pmra`, `pmdec`, `parallax` as
  `StandardAstrometry.default_prior`, including `scale_parallax`.
- Linear (amplitudes): `ti_z_plus_*` get `N(0, σ_a² U² V)` and `ti_z_minus_*` get
  `N(0, σ_a² U² (1 − V))`, with `σ_a = sigma_a0 (P / period_ref)^(2/3) ϖ` exactly as
  `PeriodDependentSemiMajorAxisPrior` gives `semi_major_axis` in
  `StandardAstrometry`. A callable prior, `MixtureScaledSemiMajorAxisPrior`
  (`harv.models.priors.callables`), wraps that class and multiplies its scale by
  `U √V = U sin(π w / 2)` or `U √(1 − V) = U cos(π w / 2)`; its `requires` adds `ti_u_mixture` and `ti_w_mixture`.
  Overriding the amplitude priors replaces the physical prior with whatever is
  given; nothing checks it.

Marginalizing the four amplitudes or sampling them are both exact: the prior is
Gaussian given the sampled `(U, V)`, so there is no prior correction
(`applies_linear_prior_correction` is `False`) and none of
`ThieleInnesAstrometry`'s refusals apply. NUTS samples `ti_u_mixture` and
`ti_w_mixture` through numpyro's support transform for the unit interval.

Converting samples: `a₀ = |z₊| + |z₋|`, `cos i = (|z₊| − |z₋|) / a₀`,
`Ω + ω = arg z₊`, `Ω − ω = arg z₋`, with the `(ω + π, Ω + π)` mirror chosen as for
`ThieleInnesAstrometry`. `samples.convert_parameterization` converts to
`ThieleInnesAstrometry` (the linear map above; `ti_u_mixture` and `ti_w_mixture` are
dropped) and to `StandardAstrometry` (through it), as does
`samples.thiele_innes_to_campbell()`. Converting *into* this class raises
`NotImplementedError`, since nothing supplies `(U, V)`.

Not supported:

- the periodogram, whose marginal likelihood at a fixed period needs `(U, V)`
  integrated out. The periodogram takes a Fourier `HarvPrior` only, so this
  class's prior, like `ThieleInnesAstrometry`'s, is refused by its existing
  `TypeError` for extra nonlinear priors, which names `FourierAstrometry`;
- joint RV + astrometry ties (`JointModel.for_rv_and_astrometry`), which need
  `StandardAstrometry`, as for `ThieleInnesAstrometry`.

### `FourierRV` and `FourierAstrometry` (Kepler-free)

Two **Kepler-free** parameterizations replace the Keplerian orbit with a
truncated Fourier series in the mean longitude `M = 2π(t − time_ref)/P` whose
coefficients are all *linear*. The only nonlinear parameter is `period` (none
at `n_terms = 0`): the periastron phase is absorbed into each `(cos, sin)`
amplitude pair, and eccentricity distortion of the orbit shape is absorbed by
the higher harmonics. **No Kepler solve occurs** — `RVModel` /
`AlongScanAstrometryModel` dispatch (at trace time, on the parameterization type) to
a mean-longitude branch instead of `_solve_kepler`.

`n_terms: int` is a **static** field; the parameter list is computed from it
(the same pattern as `MonomialTrend.order` / `MultiSurveyOffset`). `n_terms =
0` is the valid **null (no-signal) model**, which the periodogram uses as its
base model and `null_model` returns (§Null models). It has no harmonic columns
and so declares no `period`, and the models do not read one.

- `FourierRV(n_terms=H)` — nonlinear: `period` (for `H ≥ 1`). Linear:
  `cos_amp_k`, `sin_amp_k` for `k = 1..H` (unit kind `speed`), plus `v_sys`.
  Design matrix `(n_obs, 2H + 1)`: `[cos(kM), sin(kM)] for k = 1..H` plus a
  constant column.
- `FourierAstrometry(n_terms=H)` — nonlinear: `period` (for `H ≥ 1`).
  Linear: the same five astrometric-solution parameters as
  `StandardAstrometry` (`ra0`, `dec0`, `pmra`, `pmdec`, `parallax`), plus
  per harmonic the Thiele-Innes-like amplitudes `ti_A_k`, `ti_B_k`, `ti_F_k`,
  `ti_G_k`. Design matrix
  `(n_obs, 5 + 4H)`; per harmonic the four columns are
  `[cos(kM)·cosψ, cos(kM)·sinψ, sin(kM)·cosψ, sin(kM)·sinψ]` — the
  circular-orbit Thiele-Innes structure (i.e. `ThieleInnesAstrometry` at
  `e = 0`).

`default_prior(...)` requires **explicit** scales — `sigma_amp` (applied to
every harmonic amplitude; individual amplitudes may be overridden by name) plus
`sigma_v0` (RV) or `sigma_pos` / `sigma_pm` / `sigma_parallax` (Gaia). There is
deliberately **no data-driven default**: nothing in these classes inspects the
data. In particular there is **no centering**, so the `v_sys` / `ra0`/`dec0`
priors must be appropriate for the data's actual offsets. Every Gaia linear
prior is a plain Gaussian (including `parallax`, a zero-mean nuisance by
default) so the model marginalizes analytically; override `parallax=` with a
catalog-informed `Normal` when known.

At `n_terms = 0` there is no period and no amplitude, so the period bounds (or
`period=`) and the amplitude scales are optional and unused, and the returned
prior has no nonlinear priors. One set of arguments therefore builds both the
trial prior and the null prior.

These are first-class parameterizations: extensions that add linear columns
(`MultiSurveyOffset`, `MonomialTrend`) and the `RejectionSampler` work as
usual. They exist primarily to drive the periodogram through the standard
model/likelihood machinery (see "Periodogram and interim period priors").
Being Kepler-free they carry no orbital elements, so orbital-element-specific
analysis raises cleanly: `Samples` from these parameterizations do not
advertise the derived `time_peri` key (it requires a periastron phase), and
`binary_mass_function` / `companion_mass` / `convert_parameterization` /
Gaia sky-orbit plotting are not applicable.

### Parameter naming convention

All parameter names follow the rule: **use the standard descriptive name; abbreviate
only when the abbreviation is itself a recognized domain term.** Examples:

| Parameter name    | Rationale                                                                         |
| ----------------- | --------------------------------------------------------------------------------- |
| `period`          | Full word -- unambiguous                                                          |
| `eccentricity`    | Full word -- unambiguous                                                          |
| `phase_peri`      | Descriptive compound                                                              |
| `arg_peri`        | `arg` is the standard abbreviation for *argument* in orbital mechanics            |
| `mean_longitude`  | Full descriptive name (`λ`, at `time_ref`; `SqrtEccRV`)                        |
| `rv_semiamp`      | `rv` is universally recognized; avoids ambiguity with astrometric semi-major axis |
| `v_sys`           | $v\_\\text{sys}$ is the standard notation for systemic velocity                   |
| `pmra`, `pmdec`   | `pm` is the standard abbreviation for *proper motion*                             |
| `ra0`, `dec0`     | `ra` and `dec` are standard coordinate abbreviations                              |
| `semi_major_axis` | Full descriptive name -- no universally short form                                |
| `cos_i`           | Stores cosine of inclination directly (prior is uniform in `cos_i`)               |
| `lon_asc_node`    | Descriptive; `lon` abbreviates *longitude*                                        |

**Physics symbols vs parameter names:** In mathematical descriptions (equations,
docstrings explaining the model), the physics symbols $K$ (semi-amplitude) and $v_0$
(systemic velocity) are standard and should be used. The API-level parameter names
(`rv_semiamp`, `v_sys`) appear in function signatures, dict keys, and struct fields.

### Former names

The astrometry classes describe any along-scan data, not only *Gaia*'s, so their names
do not say "Gaia". The names released in v0.2.0 remain as plain aliases, without a
warning. They will be deprecated in the future; new code should not use them.

| Name                              | Former name                  |
| --------------------------------- | ---------------------------- |
| `AlongScanAstrometryData`         | `GaiaAstrometryData`         |
| `AlongScanAstrometryModel`        | `GaiaAstrometryModel`        |
| `StandardAstrometry`              | `StandardGaiaAstrometry`     |
| `ThieleInnesAstrometry`           | `ThieleInnesGaiaAstrometry`  |
| `FourierAstrometry`               | `FourierGaiaAstrometry`      |
| `JointModel.for_rv_and_astrometry` | `JointModel.for_rv_and_gaia` |
| `harv.plot.plot_astrometry`       | `plot_gaia_astrometry`       |
| `harv.plot.plot_sky_orbit`        | `plot_gaia_sky_orbit`        |

An alias stays in the module that defines its class, because a sampler saved with
`save_sampler` names the class by module and name. For the same reason the astrometry
parameterizations stay in `parameterizations/gaia.py`. "Gaia" remains in the names of
things that are specific to it, e.g. `simulate_gaia_epoch_astrometry`.

### Naming conventions across the package

These hold for every public name -- arguments, attributes, functions, modules --
and for local variables derived from them. They are normative: a name that
violates one is a bug in the code, not an exception to the rule.

1. **Time is `time_`, never `t_`.** `time`, `time_ref`, `time_peri`, `time_span`,
   `time_grid`, `time_unit`. The observation array on every `AbstractData` is
   `time`, so its companions spell it out too.

1. **`ln_` is natural log; `log10_` is base 10.** `ln_likelihood`, `ln_prior`,
   `ln_posterior`, `max_ln_likelihood`, `ln_Z_int`, `ln_density`, `ln_prob_ln`,
   and `samples["log10_period"]`. Exactly two carve-outs, both because the name
   is not ours to pick: `log_prob` is numpyro's `Distribution` method, and "Log"
   inside a *distribution's own name* stays (`dist.LogUniform`, the class
   `LogGridDensity`).

1. **Counts are `n_<thing>`.** `n_obs`, `n_samples`, `n_prior_samples`,
   `n_terms`, `n_grid`. `num_*` appears only where it is a numpyro passthrough:
   `num_chains`, `num_warmup`, `num_samples` on `NumpyroSampler.run`.

1. **Trig functions separate with `_`:** `sin_i`, `cos_i`, `sin_arg_peri`,
   `cos_lon_asc_node`.

1. **Masses are `m_<role>`:** `m_primary`, `m_total`, `m_companion`, `m_body`.

1. **RNG:** every harv-owned callable that consumes randomness takes a
   **required, keyword-only** `key: jax.Array` -- `RejectionSampler.run` /
   `.run_with_samples`, `NumpyroSampler.run` / `.optimize`, `HarvPrior.sample` /
   `.sample_nonlinear`, `sample_conditional_linear`, `make_prior_cache`. This
   follows equinox, harv's module framework, whose `key` is keyword-only
   throughout; `jax.random.*` puts the key first positionally because there the
   key *is* the primary input, which is not true of `run(data, ...)`.
   There is no default: harv never draws entropy of its own, so a run is
   reproducible from its key alone -- the same reason `jax.random` has no
   implicit global state.

   Two exceptions, both forced: `QuantityDistribution.sample(key, sample_shape)`
   and `LogGridDensity.sample(key, sample_shape)` implement numpyro's
   `Distribution` interface and must match its positional signature.
   `harv.simulate.*` is NumPy-backed (`np.random.SeedSequence`) and takes
   `seed: int`.

   `key` means a PRNG key and nothing else; a parameter *name* argument is
   called `param` (`Samples.median(param)`, `Samples.percentile(param, ...)`).

1. **Abbreviate only when the abbreviation is itself a domain term.** `arg_peri`,
   `pmra`, `rv`, `lon_asc_node` qualify. `nl_` (nonlinear) and `multisurv` did
   not, and were expanded.

1. **Type aliases** follow the shape-prefix and `*Like`-suffix rules in
   §Annotation conventions.

1. **Modules:** a module whose contents are entirely private takes a leading
   underscore (`models/_helpers.py`, `models/priors/_helpers.py`,
   `samplers/_prior_resolution.py`); one exposing public names does not
   (`data/helpers.py`). The abstract base of a subpackage is `base.py`.

#### Deliberate non-uniformities

Checked and kept as-is; they are not drift:

- **`sigma_vtan` vs `sigma_pm`** are different quantities, not two names for
  one. `sigma_vtan` is a physical tangential velocity (`ScalarQSpeed`, e.g.
  km/s) fed through `ParallaxDependentProperMotionPrior`; `sigma_pm` is a flat
  angular scale (`ScalarQAngularSpeed`, e.g. mas/yr) on the Fourier
  parameterizations, which make no data-driven prior choices.
- **`a_physical` / `a_angular`** in `harv.kepler.masses` keep the short `a`:
  expanding them collides with the sibling function name
  `semi_major_axis_physical`.
- **`HarvPrior`** is package-prefixed to avoid colliding with the far more
  common word "prior" at call sites.

### The `period` convention

The period prior is typically a `dist.LogUniform(period_min, period_max)` wrapped in a
`QD` to carry the unit. At sampling time, the sampler converts period draws from the
prior's unit to the data's time unit before constructing parameter values.

### `phase_peri` vs `time_peri`

Models use `phase_peri = time_peri / period` (dimensionless, range 0-1) rather than an
absolute `time_peri`. This decouples the phase from the period scale, simplifies the
prior (uniform on [0, 1]), and avoids the need to specify a reference epoch in the
prior. `Samples` exposes a derived `"time_peri"` key that reconstructs the absolute time
as `phase_peri * period + time_ref`. For `SqrtEccRV` samples, which carry
`mean_longitude` instead, `phase_peri` is first recovered as
`(atan2(sqrte_sinw, sqrte_cosw) − mean_longitude) / 2π`. `time_peri` is listed in
`keys()` only when `period` and either `phase_peri` or all of `sqrte_cosw`,
`sqrte_sinw` and `mean_longitude` are present; otherwise asking for it raises
`KeyError`.

### Parameterization conversion

Parameter values can be converted between supported parameterizations without
re-running the sampler.

The standalone helper
`harv.samplers.convert_parameterization(nonlinear, linear, *, source, target)`
converts two parameter dictionaries and returns new `(nonlinear, linear)`
dictionaries in the target representation.

`Samples.convert_parameterization(source=..., target=...)` wraps the same logic and
returns a new `Samples`, preserving `metadata`, `model_type`, and
`linear_extension_names`.

The first implementation supports **single-component** parameterizations only:

- RV: `StandardRV <-> SqrtEccRV`, via `(e, ω)` and
  `mean_longitude = (ω − 2π·phase_peri)` wrapped to `[0, 2π)`, and back with
  `phase_peri = ((ω − mean_longitude) / 2π) mod 1` and `arg_peri` wrapped to
  `[0, 2π)` (the range of `StandardRV`'s default prior)
- RV: `ThieleInnesRV -> StandardRV`, via `rv_semiamp = hypot(rv_kcosw, rv_ksinw)` and
  `arg_peri = atan2(rv_ksinw, rv_kcosw)` wrapped to `[0, 2π)` (`period`,
  `eccentricity`, `phase_peri` and `v_sys` unchanged), and back with
  `rv_kcosw = K cos ω`, `rv_ksinw = K sin ω`
- Gaia astrometry: `StandardAstrometry <-> ThieleInnesAstrometry`

Any extra parameters not declared by the source parameterization (for example,
extension parameters like jitter or polynomial-trend coefficients) are preserved
unchanged. Joint / namespaced sample dicts are out of scope for this first pass and
must raise a clear error.

### `Samples.thiele_innes_to_campbell()`

When sampling with `ThieleInnesAstrometry`, the posterior `Samples` object carries
the Thiele-Innes constants `ti_A, ti_B, ti_F, ti_G` as linear parameters.
`samples.thiele_innes_to_campbell()` is a convenience wrapper around
`Samples.convert_parameterization(...)` that converts them to the physical Campbell
elements `semi_major_axis, arg_peri, lon_asc_node, cos_i` using the standard inversion:

```
u = (A²+B²+F²+G²) / 2
v = A·G − B·F
a_0 = sqrt(u + sqrt(max(u² − v², 0)))
ω + Ω = atan2(B − F, A + G)
ω − Ω = atan2(−B − F, A − G)
cos i = |v / a_0²|    # cos_i ≥ 0 convention
```

The method returns a new `Samples` with the TI constants replaced by the Campbell
elements. If no TI constants are present, it is a no-op. The 2-fold degeneracy
inherent in pure astrometry (face-on reflections) means `cos_i` is not unique; the
convention `cos_i ≥ 0` is adopted.

______________________________________________________________________

## Extensions (`harv.models.extensions`)

### `AbstractExtension`

An `eqx.Module` base class providing three inference-time hooks:

1. `extra_params() -> tuple[ParamInfo, ...]` -- declare new parameters
   (nonlinear and/or linear). **Required** (abstract).
1. `modify_design_matrix(X, data, nonlinear_values) -> jax.Array` -- append columns
   to the design matrix. Default: passthrough.
1. `modify_covariance(cov, data, nonlinear_values) -> jax.Array` -- modify the data
   covariance (diagonal 1-d or full 2-d). Default: passthrough.

Extensions compose -- a model applies them in order, so earlier extensions'
columns appear before later ones in the design matrix.

Plot-specific behavior is handled privately by plotting helpers rather than by
the public extension base API.

### `Jitter`

Declares one nonlinear parameter (`jitter`). Adds `jitter**2` to the diagonal
of the covariance via `modify_covariance`. Works on both 1-d (diagonal) and
2-d (full) covariance representations.

```python
from harv.models import Jitter

ext = Jitter(obs_unit="km/s")
```

### `MonomialTrend`

Appends monomial trend columns to the design matrix:

- **RV** (`astrometry=False`): columns `(t - time_ref)^k` for `k = 1..order`.
- **Astrometry** (`astrometry=True`): two columns per order
  `sin(psi) * dt^(k+1)` and `cos(psi) * dt^(k+1)`, with exponent `k+1` to
  avoid degeneracy with the base proper-motion columns.

Trend column names: `trend_1`, `trend_2`, ... (RV) or
`trend_ra_1`, `trend_dec_1`, ... (astrometry). All are linear parameters.

### `MultiSurveyOffset`

Stores a pre-computed indicator matrix and appends it as extra linear-parameter
columns. Each column corresponds to a non-reference instrument.

```python
from harv.models import MultiSurveyOffset

ext = MultiSurveyOffset(indicator_matrix, ("espresso", "keck"), "km/s")
```

### `FrameOffset`

A local offset between one dataset's reference frame and the frame of the others,
e.g. Hipparcos relative to Gaia. Over a few arcseconds a small rotation and spin of
the frame shift positions and proper motions uniformly, so it adds four linear
parameters: `frame_ra`, `frame_dec` (mas) and `frame_pmra`, `frame_pmdec` (mas/yr).
Their columns are `sin θ`, `cos θ`, `sin θ · Δt` and `cos θ · Δt`, with
`Δt = time − epoch`. `epoch` (a time `Quantity` on the data's time axis) is required:
it fixes what `frame_ra`, `frame_dec` mean, and should be the epoch at which the
frame tie's position uncertainty is quoted (J1991.25 for Hipparcos), so that the
position priors are independent of the proper-motion priors. It is a fixed field, not
derived from the data, so a slice of the data predicts the same as the full dataset.

```python
from astropy.time import Time
from harv.models import FrameOffset

ext = FrameOffset(
    epoch=Q(Time("J1991.25").jd, "day")
)  # time_unit="yr", must match pm_time_unit
```

Its `ParamInfo` units are the dimension names `"angle"` and `"angular_speed"`, which
`AlongScanAstrometryModel` maps to the data's unit and that unit per `pm_time_unit`, as
for its own parameters (mas and mas/yr for data in mas). The model raises `ValueError`
if `time_unit` and `pm_time_unit` are different units, since the priors would then be
read in the wrong one, and `periodogram` builds its models with the `FrameOffset`'s
`time_unit`. Other extensions' linear
parameters, including those with the default unit `""`, take the observation unit.

Put it on the component whose frame differs (Hipparcos; Gaia defines the frame). It
does something only when that component shares `ra0`, `dec0`, `pmra` and `pmdec` with
the others: without sharing, its columns repeat the component's own. Then only the
prior separates it from the source's motion, so it has no default prior: pass a
Gaussian for each parameter (e.g. `linear_priors["hip.frame_pmra"]`). The
Hipparcos-to-ICRS alignment is good to ±0.6 mas at J1991.25 and ±0.25 mas/yr per axis
(Kovalevsky et al. 1997), a conservative choice.

### `PerspectiveAcceleration`

Fits the radial proper motion `μ_r = ϖ v_r / A` (§Tangent-plane coordinates and
perspective acceleration) as one nonlinear parameter, `mu_r` (unit
`1/yr`). The exact model is the linear one divided by `1 + μ_r (t − time_ref)`,
so the extension divides every design-matrix row by that factor: the model stays
linear in the linear parameters, and `ra0`, `dec0`, `pmra`, `pmdec` and `parallax` are
the values at `time_ref`.

```python
from harv.models import PerspectiveAcceleration

ext = PerspectiveAcceleration()  # mu_r in 1/yr
```

- It must be the model's last extension, so that it scales every column;
  `AlongScanAstrometryModel` raises `ValueError` otherwise.
- It raises `ValueError` on data already corrected with
  `with_perspective_correction` (`perspective_epoch` set): fit `μ_r` or correct the data
  with a fixed one, not both.
- `mu_r` needs a prior in `extension_priors` (e.g. `QD(dist.Uniform(a, b), "1/yr")`).
  The radial velocity is derived from the samples, `v_r = mu_r · 1 au / parallax`,
  which keeps the model free of the bilinear `ϖ × v_r` term. The fitted `mu_r` is the
  denominator's rate `c` (§Tangent-plane coordinates and perspective acceleration), so
  this holds when the reference point is the source's position at `time_ref` (as for
  Gaia data about its own `(ra0, dec0)`). Otherwise `v_r = (mu_r + ra0·pmra +
  dec0·pmdec) · 1 au / (parallax (1 + ra0² + dec0²))`, with the offsets in radians.
- Over a single mission the signal is the perspective acceleration `−2 μ μ_r t²`,
  so the precision on `v_r` scales roughly as `1/(μ ϖ)`. Any other acceleration of
  the source along its proper motion (a companion's pull, for instance) is degenerate
  with it unless it is modelled.
- To fit several sources at once (e.g. the two stars of a wide binary, which share
  `v_r` to within their orbital motion), give each component its own
  `PerspectiveAcceleration` and put `mu_r` in `JointModel.shared_params`.

### `KeplerianCompanion`

One more Keplerian companion in a model, as an extension. The model's own
parameterization stays the first companion, with its bare parameter names, so all
single-companion behaviour (priors, ties, `Samples` analysis, plots) is unchanged for
it; each extra companion is one `KeplerianCompanion`.

```python
from harv.models import KeplerianCompanion

ext = KeplerianCompanion(ThieleInnesAstrometry(), name="b")
```

Fields: `parameterization` (the companion's own, wrapped) and `name` (static, a short
identifier such as `"b"`; letters, digits and no `"."` or `"_"`).

- **Supported parameterizations:** `ThieleInnesAstrometry`,
  `AugmentedThieleInnesAstrometry` or `StandardAstrometry` for along-scan data,
  and `ThieleInnesRV` or `StandardRV` for RVs. Others raise `TypeError` in
  `__check_init__`. The Thiele-Innes ones sample fewer parameters per companion. The
  standard ones sample the orientation (`arg_peri_b`, and `lon_asc_node_b` and
  `cos_i_b` for astrometry); they apply no prior correction, and they are the ones a
  joint RV + astrometry fit can tie (§The RV / astrometry tie).
- **Parameters:** the wrapped parameterization's parameters with the suffix
  `_<name>`, except its background linear parameters (`v_sys`; `ra0`, `dec0`, `pmra`,
  `pmdec`, `parallax`), which the model already has. For `name="b"` around
  Thiele-Innes astrometry: nonlinear `period_b`, `eccentricity_b`, `phase_peri_b`;
  linear `ti_A_b`, `ti_B_b`, `ti_F_b`, `ti_G_b`. Around the augmented
  parameterization there are also the nonlinear `ti_u_mixture_b` and
  `ti_w_mixture_b`, and the linear parameters are `ti_z_plus_real_b`, ... Nonlinear units are the wrapped
  parameterization's (`period_b` a time); linear ones are its dimension names, which
  the model maps to the data's units as for its own parameters (§`FrameOffset`).
  Unlike other extension parameters, the companion's nonlinear parameters are
  unit-wrapped from their priors like the model's own orbit parameters
  (`_base_nonlinear_names` includes them), so a `period_b` prior may be in any time
  unit.
- **Model types:** an `RVModel` takes an RV parameterization and an
  `AlongScanAstrometryModel` an along-scan one, whichever parameterization the model
  itself uses; RV and astrometry do not mix (`TypeError`),
  and two companions with the same
  `name` raise `ValueError`.
- **Design matrix:** `modify_design_matrix` strips the suffix from its own nonlinear
  values, solves Kepler's equation with the same function the model uses (one shared
  module-level helper; no copy of the orbit math), calls the wrapped
  parameterization's `design_matrix`, drops the background columns and appends the
  orbit columns. So a model with one `KeplerianCompanion` predicts exactly the sum of
  the two companions' signals plus one background.
- **Prior correction:** the correction hook is widened for `ThieleInnesRV` (above):
  instead of the conditional-mean values alone it receives the marginalized names,
  the conditional mean and covariance, and the resolved reference prior scales, and
  returns the log correction (or `None`). `ThieleInnesAstrometry`'s exact prior
  uses the same hook. `AbstractExtension` gets the same hook
  (default `None`), and `AbstractComponentModel.log_prob` adds every extension's
  correction to the parameterization's on the marginalized path; posterior draws go
  through the matching sampling hook. `KeplerianCompanion` delegates both, and the
  correction's upper bound, to the
  wrapped parameterization with the suffix stripped, so a companion gets the same
  treatment as a first companion. The marginalization checks
  (`_require_amplitudes_marginalized`) cover the companion's amplitudes too.

  **Several corrected blocks are factorized.** A model with a companion holds two (or
  more) blocks of corrected amplitudes: the model's own Thiele-Innes or `ThieleInnesRV`
  constants and each companion's. The exact correction `E_post[w₁(x₁) w₂(x₂)]` does not
  factor when the joint Gaussian posterior correlates the blocks, and its nested
  quadrature (about 2 × 10⁷ node pairs for two Thiele-Innes blocks) is too slow for a
  likelihood. So each block's correction is computed from that block's marginal of the
  conditional posterior (its sub-vector of the mean, sub-block of the covariance and its
  own reference scales), and the log corrections add. Posterior draws likewise draw
  each block from its own corrected marginal, then the remaining linear parameters from
  the Gaussian reference conditional given all drawn blocks (Matheron's rule on the
  reference draw). With one truncated reference parameter outside the blocks
  (`parallax` under `scale_parallax`) that conditional is truncated: the constrained
  parameter is drawn from its truncated conditional first, then the rest given it.
  With one block nothing changes. The blocks' upper bounds add too, and bound the
  factorized sum. The factorization is exact when the blocks are uncorrelated in
  the posterior and approximate otherwise. Measured against the nested quadrature on
  Gaia-like along-scan data (70 epochs over 5 yr, 0.1 mas): periods 600 d and 2500 d
  give block correlations 0.3–0.4 and errors ≤ 0.002 nats; β Pic-like 3.3 yr and
  20 yr companions give correlations ≈ 0.8 and errors of 0.02–0.2 nats on 5 yr (the
  20 yr orbit is mostly position, motion and acceleration there), and ≈ 0.3 and
  ≤ 0.03 nats on 10 yr; 1205 d and 1300 d give 0.94 and about 1 nat.

  **`AugmentedThieleInnesAstrometry` avoids the approximation.** Given its sampled
  `(U, V)` the amplitude prior is Gaussian, so such an orbit has no correction and is
  not a corrected block. A model with at most one corrected block is exact however
  correlated the orbits are: every orbit augmented, or all but one. This is the
  parameterization to use for correlated companions and for NUTS; the cost is two more
  sampled parameters per augmented orbit.

  **Diagnostic.** `AbstractComponentModel.corrected_block_correlation(values, data, *,
  linear_priors, marginalized_names=None)` returns the largest absolute posterior
  correlation between two different corrected blocks at one sample (`0` with fewer
  than two blocks; `jit`/`vmap` safe). With a truncated marginalized parameter it is
  the truncated posterior's correlation. The rejection sampler (on the accepted samples)
  and `NumpyroSampler.run` (on the posterior draws) evaluate it on up to 256 samples,
  evenly spaced so that every chain counts, after the run and raise one `UserWarning` when it exceeds
  `harv.models.component.BLOCK_CORRELATION_WARNING = 0.5`. The threshold is above the
  0.3 one might expect because correlation alone predicts the error poorly (it also
  depends on how far the data move each block from its prior): below 0.5 every case
  measured was within 0.06 nats. `JointModel.corrected_block_correlation` is the same quantity from
  the joint posterior, or the largest over the components when each marginalizes its
  own linear parameters, and the samplers check it too.
- **Priors:** `KeplerianCompanion.default_prior(**kwargs)` calls the wrapped
  parameterization's `default_prior(**kwargs)` and returns
  `(extension_priors, linear_priors)`: the nonlinear priors and the non-background
  linear priors, keyed with the suffix. The background scale arguments
  (`sigma_v0`, `sigma_pos`, `sigma_vtan`, `sigma_parallax`) are not needed. Pass them to `HarvPrior(extension_priors=...,
  linear_priors=...)` or merge them into an existing prior. `PeriodDependentKPrior`
  and `PeriodDependentSemiMajorAxisPrior` get a static `suffix` field (default `""`)
  so that they read `period_b` and `eccentricity_b`; `MixtureScaledSemiMajorAxisPrior`
  follows its `base`'s suffix, also for `ti_u_mixture_b` and `ti_w_mixture_b`; `parallax` stays bare, since it
  belongs to the source. The suffix is the full string appended (`suffix="_b"`), and
  `requires` carries it. `default_prior` raises `TypeError` for any other callable
  whose `requires` names one of the companion's own parameters, or that does not
  declare `requires`: it would read the model's orbit instead. Set such a prior on the
  suffixed name in the returned `linear_priors`.
- **Order:** it must come before `PerspectiveAcceleration`, which must be last
  (`ValueError` otherwise).
- **In a `JointModel`:** the same companion seen by several components (Hipparcos and
  Gaia) shares its nonlinear parameters through `shared_params` (e.g. `"period_b"`)
  and its linear ones through `shared_linear_params` (e.g. `"ti_A_b"`). On the joint
  path a corrected block whose names are all shared is one block, however many
  components declare it, and its units come from the first component that declares it.
  One component, in any position, must declare every
  distinct block (`NotImplementedError` otherwise, naming the fix: share the constants or turn the
  correction off in all but one component); their corrections are factorized as
  above, from the joint posterior. On the per-component path each component corrects
  its own blocks. A `ThieleInnesRV` companion, like a `ThieleInnesRV` model, is refused
  on the joint path.
- **Sampling:** each Thiele-Innes or `ThieleInnesRV` companion adds three sampled
  parameters, an augmented one five, a `StandardRV` one four and a
  `StandardAstrometry` one six. The rejection sampler works unchanged but only when the extra companions
  have narrow priors (from imaging, say); the general path is NUTS, warm-started from
  a rejection run.
- **Derived quantities:** `samples.companion("b")` gives the companion's samples under
  bare names, and `samples["time_peri_b"]` and the other derived keys work directly
  (§`Samples`).
- **Elsewhere:** ties take a `suffix` and `JointModel.for_rv_and_astrometry` ties every
  companion (§Tied linear parameters); `periodogram(..., fixed_params=...)` searches for
  one more companion with the known ones in the model; the simulators take
  `companions=`; `null_model` drops every companion.
- **Not supported:** more than one truncated marginalized parameter with several
  corrected blocks (`NotImplementedError`).

### `MultiSurveyJitter`

Per-instrument jitter, so that one noisy instrument does not inflate the errors of
the others (as a single shared `Jitter` would). Stores an integer
`instrument_index` (shape `(n_obs,)`, mapping each stacked observation to an
instrument) and declares one nonlinear parameter per instrument, named
`f"jitter_{instrument}"` (`jitter_espresso`, ...;
the prefix keeps them distinct from `MultiSurveyOffset`'s bare instrument names).
Every instrument gets a jitter: there is no reference instrument.
`modify_covariance` adds each observation's `jitter_<instrument>**2` to its diagonal
variance (1-d or 2-d covariance), and raises `ValueError` if the index length does
not match the data.

```python
from harv.models import MultiSurveyJitter

# From a container; the index follows source_data.stacked_by_type(RVData) order.
ext = MultiSurveyJitter.from_source_data(source_data, RVData, "km/s")

# Or from an explicit index.
stacked, index, names = source_data.instrument_index_by_type(RVData)
ext = MultiSurveyJitter(index, names, "km/s")

# One prior per jitter parameter, with per-instrument overrides.
priors = ext.priors(
    QD(dist.HalfNormal(1.0), "km/s"), apf=QD(dist.HalfNormal(5.0), "km/s")
)
# -> {"jitter_espresso": ..., "jitter_apf": ...}; pass as **priors to default_prior.
```

Each instrument adds one nonlinear dimension, so rejection-sampling acceptance
drops as instruments are added. `plot_rv` narrows the extension to each dataset
(matched by name) when drawing per-instrument jitter error bars.

### `GP`

Gaussian Process covariance extension. Adds the kernel matrix `K(t, t')` to
the observation covariance, enabling correlated-noise modeling while preserving
compatibility with the linear marginalization framework.

```python
from harv.models import GP, ParamInfo

gp = GP(
    kernel_builder=lambda hp: (
        hp["gp_amp"] ** 2 * tinygp.kernels.ExpSquared(hp["gp_scale"])
    ),
    hyperparams=(
        ParamInfo("gp_amp", "km/s"),
        ParamInfo("gp_scale", "day"),
    ),
    time_unit="day",
)
```

Requires `tinygp` (optional dependency).

______________________________________________________________________

## Component models (`harv.models`)

### `AbstractComponentModel`

The abstract base class for single-data-type models. Combines data,
parameterization, extensions, and linear prior into a single object that
evaluates the log-likelihood and generates numpyro models.

Subclasses must implement:

- `_param_infos() -> tuple[ParamInfo, ...]` -- all parameter descriptors.
- `_base_design_matrix(nonlinear_values) -> jax.Array` -- base design matrix.
- `_strip_obs() -> (obs, obs_err)` -- unit-stripped observation arrays.
- `_obs_unit() -> str` -- observation unit string.

Subclasses declare these fields:

- `data` -- observation data.
- `parameterization` -- declares parameter names and design matrix.
- `linear_priors: dict | None` -- per-parameter priors for marginalization.
- `extensions: tuple` -- model extensions.

The base class methods `log_prob`, `sample_conditional_linear`, and
`numpyro_model` accept an optional `data` keyword that defaults to
`self.data` when `None`. Concrete subclasses do not need to override these
methods just to pass their data.

**Derived queries:**

- `_all_linear_names()` / `_all_nonlinear_names()` -- from `_param_infos()`.
- `_base_nonlinear_names()` -- base parameterization nonlinear names only
  (excludes extension params like jitter).
- `_auto_marginalized_names()` -- classifies linear priors: Gaussian ->
  marginalize, non-Gaussian -> explicit.
- `_linear_param_units()` -- map of linear parameter name to unit string.

### Linear prior classification (auto mode)

When `log_prob(values)` is called with only a flat dict of values (no explicit
`marginalized_names`), the model auto-classifies which linear params to
marginalize based on `linear_priors`:

| Prior type                                    | Classification | Treatment                            |
| --------------------------------------------- | -------------- | ------------------------------------ |
| `dist.Normal` or `QD(Normal)`                 | Gaussian       | Analytically marginalized            |
| `dist.HalfNormal` / `dist.TruncatedNormal`    | Truncated      | Analytically marginalized            |
| `dist.MixtureSameFamily` over the above       | Mixture        | Analytically marginalized            |
| `LinearPriorCallable`                         | Callable       | Called, result marginalized          |
| *read by another prior's `requires`*          | Pinned         | Sampled explicitly alongside NL      |
| `dist.Delta` or `QD(Delta)`                   | Fixed          | Treated as explicit (value fixed)    |
| `tied(source, scale)`                         | Tied           | Folded into the source's column      |
| anything else (`dist.Uniform`, `Gamma`, …)    | Non-Gaussian   | Sampled explicitly alongside NL      |

Support-constrained and mixture Gaussians are marginalized by
`harv.stats.marginalized` (see §Support-constrained and mixture linear priors).
This is why the table has no "non-Gaussian → sampled" row for `HalfNormal`: the
distinction that matters is no longer Gaussian vs not, but *inside the Gaussian
family* (Normal, truncated Normal, or a mixture of those) vs outside it.

**The `Pinned` row is the only exception to "marginalize whatever you can".** A
`LinearPriorCallable` may declare `requires`, naming the parameter values it
reads from the dict it is called with; any linear parameter named there must stay
explicitly sampled, because a marginalized parameter has no sampled value for the
callable to read. This is what keeps `parallax` explicit under
`StandardAstrometry.default_prior` — `PeriodDependentSemiMajorAxisPrior` and
`ParallaxDependentProperMotionPrior` both read it — while signed SB2
semi-amplitudes, which nothing reads, are marginalized. Passing `scale_parallax`
to the Gaia `default_prior` removes the dependency (the callables then omit
`parallax` from `requires`), so `parallax` is marginalized. Keys may be
component-qualified (`"astro.parallax"`), so a dependency resolves inside the
declaring prior's namespace first and then at the top level.

A *Fixed* prior is never a sample site. On the marginalized path it enters the
marginalized set and is reclassified, with its value extracted, by
`AbstractComponentModel._handle_delta_priors`; under `marginalized=False` it is
recorded with `numpyro.deterministic`. Sampling it would hand NUTS a site whose
log-prob is `-inf` almost everywhere — stuck chains with no error.

One classifier decides the row, and the **order of its tests is normative**:
a `TiedPrior` is *Tied* before anything else (see §Tied linear parameters); then a
prior outside the marginalizable family is *Non-Gaussian* first, before the
pinned test, because the fix the *Pinned* row implies — drop the dependency —
would leave a `Gamma` prior that still cannot be marginalized. Then *Pinned*,
then *Fixed*, then *Marginalized*. `RejectionSampler.summary()` and the
`verbose=True` advisory both render that one classification rather than
re-deriving it, so the two introspection surfaces cannot disagree about a
parameter or point at different fixes.

Explicitly-sampled linear priors must have their values present in the `values`
dict alongside the nonlinear parameters. The model extracts them automatically in
auto mode.

Marginalization is always *possible* for a wider set than auto mode chooses: a
name listed in `marginalized_names` is honoured whenever the math supports it,
except a pinned one whose prior would be integrated out. The samplers (and
`HarvPrior.sample`) reject such a name in `marginalized_names` with a `ValueError`
when they resolve the marginalized set, naming the parameter and the fixes (drop it
from `marginalized_names`, or remove the dependency, e.g. `scale_parallax` for the
Gaia widths). Without that check the reading callable would raise `KeyError`
mid-trace. A pinned `Delta` is still fixed and a pinned non-Gaussian prior still
sampled explicitly, as for any other name. A model's own
`log_prob(marginalized_names=...)` still gets the callable's `KeyError`, or the tie's
`ValueError` (§Tied linear parameters).

### The `LinearPriorCallable` contract

A linear prior may be given as a callable, so that the prior on a linear parameter
can depend on the values of the nonlinear parameters. The contract is:

```python
LinearPriorCallable = Callable[
    [dict[str, Any]], QuantityDistribution | dist.Distribution
]
```

The callable receives a **plain dict** keyed by bare parameter name and must return a
distribution the marginalization accepts -- a `Normal`, a truncated Normal
(`HalfNormal` / `TruncatedNormal`), or a `MixtureSameFamily` over those -- bare, or
wrapped in a `QuantityDistribution` to declare its unit. Resolved finite bounds are
corrected for automatically, so a callable returning a truncated prior is handled
identically to one supplied directly. The dict contains:

- every **nonlinear** parameter value sampled so far (`period`, `eccentricity`, …),
- every **explicit** (non-marginalized) **linear** parameter value sampled so far, and
- `eccentricity`, even under a parameterization that does not carry it as a
  parameter, when the parameterization can derive one.

The third bullet exists because callables like `PeriodDependentKPrior` are written
against the standard parameter names. `SqrtEccRV` carries `(sqrte_cosw, sqrte_sinw)` instead,
so without this the default `rv_semiamp` prior could not be evaluated at all. The value
comes from `AbstractParameterization.derived_eccentricity(nonlinear_values)`, which returns
`None` by default -- covering both parameterizations that already carry `eccentricity`
(nothing to derive) and the Kepler-free Fourier bases (no eccentricity exists) -- and is
overridden by `SqrtEccRV`. Shared priors in a `JointModel` are the one exception:
components need not agree on a parameterization, so no derivation is attempted there.

The second bullet is why `parallax` is readable by callable priors: it is sampled
explicitly rather than marginalized. A callable declares what it reads via an
optional `requires` attribute (a class attribute or a property), and any linear
parameter named there is pinned to explicit sampling (see §Linear prior
classification):

| callable                            | `requires`                                                        |
| ----------------------------------- | ----------------------------------------------------------------- |
| `PeriodDependentKPrior`             | `("period", "eccentricity")`, suffixed by `suffix` (§`KeplerianCompanion`) |
| `PeriodDependentSemiMajorAxisPrior` | `("period", "eccentricity", "parallax")`; without `"parallax"` when `scale_parallax` is set |
| `ParallaxDependentProperMotionPrior`| `("parallax",)`; `()` when `scale_parallax` is set                |

A callable may also declare `support`, one of `"real"` (the default),
`"positive"` or `"negative"`, saying which support the distribution it returns
will have. Like `requires` this is *static* metadata read at trace time, not
inferred from the returned object, because the sampler needs the answer before
it can call the callable. It is used to pick the bijector for warm-start init
values: a `support="positive"` site starting from `K = 28` must start at
`log 28`, not at `28` read as an unconstrained coordinate.

Undeclared means unconstrained, so an existing callable needs no change, and a
callable that returns a truncated prior without declaring `support` is still
marginalized correctly. Declaring an unrecognized value raises `ValueError`.

`requires` is optional and defaults to `()`, so a user-supplied callable needs no
change. Omitting it on a callable that *does* read a linear parameter reproduces the
pre-existing failure: the parameter is marginalized, disappears from the dict, and the
callable raises `KeyError` with an explanatory message. Callables are not
introspected -- harv reads the declaration, not the code.

Values that carry units are `unxt.Q`-wrapped, so a callable can do
`ustrip("", params["period"] / self.period_ref)` without assuming a unit; dimensionless values
(e.g. `eccentricity`) are bare arrays. In a `JointModel`, component-specific values are
additionally reachable under their qualified `"component.param"` key.

Callables are resolved once per likelihood evaluation, inside the sampler trace, so they
must be JAX-traceable: no Python branching on parameter *values*. Branching on dict
*keys* (as the `parallax` guard above does) is fine — that is static structure.

### Three `log_prob` calling conventions

1. **Auto mode** (recommended): `model.log_prob(values)` where `values` is a
   flat dict containing nonlinear params and any explicit-linear params.
1. **Manual marginalization**: pass `marginalized_names` to control exactly
   which linear params to marginalize.
1. **Explicit evaluation**: no `linear_priors`. The bare likelihood at the given
   linear values, from `linear_values` or, as in auto mode, the values dict (a
   `JointModel` routes each component's, shared names included, and derives each
   default tie's target from its source, e.g. `K = c a` for
   `JointModel.for_rv_and_astrometry`); a missing one is `0`. It applies no linear prior,
   exact or reference, for any parameterization: priors live in the numpyro model
   and the samplers. Nothing is marginalized, so `marginalized_names` are ignored
   (a `JointModel` uses each shared linear value in every component that has it),
   except for a parameterization that applies a linear prior correction
   (`ThieleInnesRV`, `ThieleInnesAstrometry`): there a non-empty
   `marginalized_names` raises `ValueError` naming the fix (pass `linear_priors`,
   or `marginalized_names=()` for the bare likelihood), as does building a
   marginalized numpyro model for it without `linear_priors`.

`log_prob(..., upper_bound=False)` is a keyword of component models and `JointModel`.
With `True` it returns an upper bound on the log-likelihood that is cheap to evaluate,
and the exact value where nothing is expensive. `+inf` or NaN means that no bound is
known for these values. A sampler can so ask any model for a bound without knowing what
makes its likelihood expensive; `RejectionSampler` uses it to find the prior draws whose
exact value can matter. What is expensive today is the linear prior correction, which
is replaced by its `linear_log_prior_correction_bound` (§`AbstractParameterization`), so
a model or a call without a correction returns the exact value.

### Predicting the model at arbitrary times

Three related entry points, all taking `(nonlinear_values, linear_values, ...)`
in that order:

- `AbstractComponentModel.predict(nonlinear_values, linear_values, data)` --
  the full model prediction at the data's own times.
- `RVModel.predict_at_times(nonlinear_values, linear_values, times, *,
  time_ref, obs_unit="km/s")` -- the RV model on an arbitrary time grid, with
  no observed-data object required. Backs the orbit curves in `plot_rv`.
- `AlongScanAstrometryModel.predict_orbit_sky(nonlinear_values, linear_values,
  times)` -- sky-plane orbital offsets `(dRA, dDec)`, the *orbit only* (no
  proper motion, parallax, or zero-point). Delegates to
  `parameterization.sky_orbit(nonlinear_values, linear_values, times)`, so it
  works for both `StandardAstrometry` and `ThieleInnesAstrometry`.
  Not defined for `FourierAstrometry`, which has no Campbell elements.

### `chi_squared`

`chi_squared(nonlinear_values, linear_values, data) -> jax.Array` returns the
goodness-of-fit statistic `χ² = rᵀ C⁻¹ r` for one fully-specified parameter set,
where `r = y_obs - X y` is the residual and `C` is the extension-modified
observation covariance (so jitter inflation and GP covariances are included).
Unlike `log_prob`, it does not marginalize the linear parameters. It backs
`Samples.chi2` / `Samples.reduced_chi2`.

### `RVModel`

`@final` concrete model for radial velocity data. Models are **pure templates**:
no data or linear prior are stored as fields. Both are passed at call time.

| Field              | Type                         | Default        |
| ------------------ | ---------------------------- | -------------- |
| `parameterization` | `StandardRV \| SqrtEccRV` | `StandardRV()` |
| `extensions`       | `tuple`                      | `()`           |

### `AlongScanAstrometryModel`

`@final` concrete model for along-scan epoch astrometry. Models are **pure templates**.
Formerly named `GaiaAstrometryModel`; that name remains as an alias, exported from
`harv` and `harv.models`. `Samples.from_hdf5` (via `from_columns`) reads a stored
`model_type` of `"GaiaAstrometryModel"` as `"AlongScanAstrometryModel"`, so samples
saved before the rename still warm-start joint fits and stack with new samples. The
aliases (§Former names) and this mapping are temporary back-compat, to be dropped after a
deprecation period. Every piece of it, tests included, carries the comment tag
`Back-compat (2026-12 rename)`.

| Field              | Type                       | Default                    |
| ------------------ | -------------------------- | -------------------------- |
| `data`             | `AlongScanAstrometryData`       | (required)                 |
| `parameterization` | `AbstractParameterization` | `StandardAstrometry()` |
| `linear_priors`     | `dict \| None`             | `None`                     |
| `extensions`       | `tuple`                    | `()`                       |

Overrides `_linear_param_units()` because astrometric linear params have mixed
units (mas vs mas/yr for proper motions).

### `JointModel`

Composes multiple `AbstractComponentModel` instances with shared orbital parameters.

| Field           | Type                                | Default    |
| --------------- | ----------------------------------- | ---------- |
| `components`    | `dict[str, AbstractComponentModel]` | (required) |
| `shared_params` | `tuple[str, ...]`                   | (required) |
| `shared_linear_params` | `tuple[str, ...]`            | `()`       |
| `default_linear_priors` | `dict[str, LinearPriorDist]` | `{}`      |

**Factory classmethods:**

- `JointModel.for_sb2(prior, *, extensions=(), shared_params=None, shared_linear_params=None)` --
  build an SB2 `JointModel` from a `default_sb2_prior` prior. Automatically routes
  component-qualified linear-prior keys such as `"primary.rv_semiamp"` / `"secondary.rv_semiamp"`
  (or whatever names are in `component_names`) to the respective component models and declares all
  other linear-prior keys (e.g. `v_sys`) as shared. Defaults `shared_params` to
  `("period", "eccentricity", "phase_peri", "arg_peri")`.
- `JointModel.for_rv_and_astrometry(components, *, shared_params=None)` -- build a
  JointModel for combined RV + along-scan astrometry. Same default shared_params.
  Defaults `shared_linear_params=()` — all linear priors must be fully qualified.
  Requires the standard RV and astrometry parameterizations, and by default ties the RV
  semi-amplitude to the astrometric orbit (unseen companion); see §Tied linear
  parameters. Each `KeplerianCompanion` found in both kinds of component is shared
  and tied too.

**Parameter namespacing:** Shared orbital params use bare names (`"period"`).
Component-specific nonlinear params use `"component_name.param_name"` convention
(e.g. `"rv.jitter"`). Linear params are per-component by default. Names listed
in `JointModel.shared_linear_params` are shared across all components: the
prior under that name must match across components, and the parameter appears
once at the top level of `sample_conditional_linear` and in flattened sample
output (no component namespacing). Extension parameters follow the same rule: one
listed in `shared_params` (nonlinear, e.g. `PerspectiveAcceleration`'s `mu_r`) or in
`shared_linear_params` (linear) has one bare key, so its prior is given once (bare,
in `extension_priors`), it is drawn once, and every component that declares it
receives the same value. Extensions read the raw draw in the unit their `ParamInfo`
declares, so the components must declare a shared extension parameter with one unit,
and a `QD` prior on any nonlinear extension parameter must be in that unit
(`ValueError` otherwise; extensions that declare no unit are not checked). The
numpyro builders re-attach units only to base (orbit) parameters, never to extension
parameters. For SB2, the default
`shared_linear_params=("v_sys",)` ensures correct joint marginalization of the
systemic velocity.

**Key methods:**

- `log_prob(nonlinear_values, data, *, linear_priors=None, upper_bound=False)` -- splits flat dict into per-component
  dicts, routes explicit linear values, sums component log-likelihoods.
- `sample_conditional_linear(nonlinear_values, data, *, key, linear_priors=None)` -- returns
  `dict[str, dict[str, jax.Array]]` keyed by component name.
- `numpyro_model(nonlinear_priors, data, linear_priors, *, marginalized=True)` -- builds
  a joint numpyro model.
  **Explicit linear routing:** Explicitly sampled linear parameters (e.g. a parallax
  pinned by the Gaia default callables) are sampled alongside nonlinear params and appear in the flat `nonlinear_values` dict.
  `JointModel._route_explicit_linear` copies them to the correct component's dict.

### Tied linear parameters

A linear parameter can be *tied* to another: its value is `scale(θ) × source`, where
`scale` depends only on nonlinear and explicitly sampled values. A tie is a
conditional delta prior and is declared like any other linear prior, in
`linear_priors`, with `tied(source, scale, suffix="")` (`harv.tied`,
`harv.models.tied`):

```python
linear_priors = {
    **astrom_linear_priors,
    "rv.v_sys": QD(dist.Normal(0, 10), "km/s"),
    "rv.rv_semiamp": tied(
        "astrom.semi_major_axis", scale=rv_semiamp_per_semi_major_axis
    ),
}
```

`tied` returns a `TiedPrior` (`harv.models.ties`) with `source`, the
component-qualified name of the linear parameter it follows, and `scale`, a function
of a parameter dict returning a `Q` in `[tied parameter unit] / [source unit]`. `scale`
follows the `LinearPriorCallable` conventions: it receives the *source* component's
values as that component's callable priors would: nonlinear values, explicitly
*sampled* linear values with units (not `Delta`-fixed ones), and derived
eccentricity. An optional `requires` attribute
names what it reads. For an extra companion (§`KeplerianCompanion`), `suffix="_b"`
makes the same `scale` read that companion's orbit: it finds `period_b` under `period`,
and so on, while the source's own parameters (`parallax`, ...) stay bare, in `requires`
too. Linear parameters named in `requires` are pinned to explicit
sampling, resolved in the source component's namespace and then among the shared
linear parameters (bare keys, e.g. an SB2's `v_sys`).

Because `scale` is known given the sampled values, the tied parameter adds no
dimension to the marginalized Gaussian: its design column, multiplied by `scale`, is
added to the source's column of the joint marginalized Gaussian, and the source's
prior is the prior on both. `sample_conditional_linear`, and hence `Samples`, carry
the derived value `scale × source` under the tied parameter's own name.

Rules:

- ties are a `JointModel` feature; a `TiedPrior` reaching a single-component model
  raises `NotImplementedError`, as does `numpyro_model(marginalized=False)`;
- the tied key and `source` must be component-qualified linear parameters
  (`ValueError`); the two may be in the same component or in different ones. The
  source may be a shared linear parameter; the tied key may not (`ValueError`), since
  tying it would unshare it for one component;
- the source must be analytically marginalized (`ValueError`), and must not itself
  be tied (`ValueError`);
- a tied parameter is never sampled: the samplers add it to the marginalized set even
  when a user-supplied `marginalized_names` omits it;
- any tie puts the model on the joint marginalization path (as shared linear
  parameters do), so Gaussian-mixture linear priors are unavailable there; the joint
  path adds the `linear_log_prior_correction`s of the (at most one) correcting
  component (§`KeplerianCompanion`), given the joint conditional posterior, as the per-component path does. It also forms one dense covariance over all
  rows whenever any component's covariance is 2-D (e.g. a GP on the RVs), which is
  much more expensive than the per-component path for large astrometric data sets;
- a tied parameter's component must not apply such a correction, i.e. neither its
  parameterization's nor any `KeplerianCompanion`'s `applies_linear_prior_correction` may be
  `True` (`NotImplementedError`): `ThieleInnesAstrometry`'s exact prior, applied
  when `orientation_prior="exact"`, needs its four constants to have independent
  reference priors;
- a linear parameter that a tie's `scale` reads from another component (e.g.
  `astro.parallax`) is pinned at the joint level, so `explicit_params` and
  `marginalized_params` report it as explicit.

`JointModel.default_linear_priors` holds model-supplied linear priors, merged under the
user's `linear_priors` everywhere they are read (the model's entry points and the
samplers' effective prior); the user's entries win.

#### The RV / astrometry tie (unseen companion)

When the companion contributes no light, the photocenter traces the star's orbit, so
in the sky-frame convention of §`KeplerianOrientation` (shared `ω`, `Ω`, `i`):

```
K = c · a,   c = 2π sin i / (P √(1 − e²) ϖ)
```

with `a / ϖ` read as AU. `rv_semiamp_per_semi_major_axis(params)`
(`harv.models.ties`) computes `c`, with
`requires = ("period", "eccentricity", "cos_i", "parallax")`. `c` divides by the
parallax, so its prior must have positive support (the default `HalfNormal` does): a
negative parallax draw flips the sign of the tie, which is exactly the mirror orbit
the tie excludes. The tie reads the *sampled* parallax, so a tied fit keeps
`astro.parallax` pinned even when the Gaia widths use `scale_parallax`. A fixed
parallax in `c` would not just misjudge a prior width, it would put the error of that
parallax straight into `K / a`.

`JointModel.for_rv_and_astrometry` requires every component to be an `RVModel` with
`StandardRV` or a `AlongScanAstrometryModel` with `StandardAstrometry` (`TypeError`
otherwise, pointing to `Samples.thiele_innes_to_campbell()` for Thiele-Innes fits),
and with one of each, and the orbit (`period`, `eccentricity`, `phase_peri`,
`arg_peri`) shared, sets the default
`{"<rv>.rv_semiamp": tied("<astrom>.semi_major_axis", scale=rv_semiamp_per_semi_major_axis)}`.

Extra companions are tied the same way. For every `KeplerianCompanion` name found in both
an RV and an astrometry component, `for_rv_and_astrometry` adds that companion's orbit
(`period_b`, `eccentricity_b`, `phase_peri_b`, `arg_peri_b`) to the default
`shared_params` and ties `"<rv>.rv_semiamp_b"` to `"<astrom>.semi_major_axis_b"` with
`suffix="_b"`. Such a companion must wrap `StandardRV` and `StandardAstrometry`
(`TypeError` otherwise): the tie needs `sin i`, which is not a linear function of the
Thiele-Innes constants. With an explicit `shared_params`, only the orbits whose
parameters it lists are shared, and only those with a shared `arg_peri` are tied, so
other parameterizations are allowed. A companion in one kind of component only (say, a
close-in planet seen in the RVs) stays that component's own, untied. While any tie is in
place, an RV component must not apply a prior correction, so an RV-only companion then
needs `StandardRV`, not `ThieleInnesRV` (`NotImplementedError`).

So `K` is tied unless `"<rv>.rv_semiamp"` is given a prior, which fits `K` freely
(e.g. for a luminous companion). Fixing the relative sign of `K` and `a` is also what
lets the RVs break the astrometric `(ω + π, Ω + π)` degeneracy.

Warm starts: an astrometry-only posterior contains the orbit and its
`(ω + π, Ω + π)` mirror equally, but under the tie only one of them fits the RVs. To
initialize a tied fit from astrometry-only samples, optimize both and start from the
better one:

```python
candidates = astrom_samples.map_sample().with_astrometric_mirror()
joint_init = joint_sampler.optimize(candidates, joint_data, key=key)
joint_mcmc = joint_sampler.run(joint_data, init_samples=joint_init.map_sample(), ...)
```

`optimize` initializes sites the astrometry fit lacks (e.g. `rv.jitter`) as
numpyro's default strategy would, and component-specific names are mapped onto the
joint model's (§MCMC sampling).

**Future: luminous companions.** With a luminous companion the photocenter orbit is
`a = a₁ ϖ (1 − β / B)` (`β` the companion's fractional flux, `B = q / (1 + q)`), so
the same tie works with a `scale` that also reads `q` and `β` (new nonlinear
parameters). It becomes singular when `β = B` (the photocenter does not move while
`K` does); sharing a latent physical amplitude `a₁` between the components instead
avoids that, and also expresses the SB2 mass-ratio tie `K₂ = −K₁ / q`.

**Perspective acceleration.** With a reference `v_r` and `ϖ`, perspective
acceleration is removed exactly in the data (§Tangent-plane coordinates and
perspective acceleration); `PerspectiveAcceleration` fits `μ_r = ϖ v_r / A` instead,
which avoids the bilinear `pm × v_r` tie between the proper motions and the systemic
velocity, since `μ_r` itself is the parameter. **Future:** tying `μ_r` to an RV
model's `v_sys` would need `parallax` sampled explicitly (`μ_r = ϖ v_sys / A` is
bilinear in two linear parameters).

### Null models

`harv.models.null_model(model, prior) -> (null_model, null_prior)` returns the
model with no companion and the prior to use with it. The two uses are a Bayes
factor for the companion (the difference of the two `ln_Z_int`) and draws from
the null posterior, e.g. to simulate null data sets for a false-alarm
probability.

- An `RVModel` maps to an `RVModel` with `FourierRV(n_terms=0)` (a constant
  `v_sys`), and a `AlongScanAstrometryModel` to one with
  `FourierAstrometry(n_terms=0)` (the 5-parameter astrometric solution).
  Every other field is kept, so the extensions and `pm_time_unit` are the same, except
  that every `KeplerianCompanion` is dropped along with its priors. To compare two
  companions with one instead, use the model without the second companion.
- The null prior has no nonlinear priors and keeps exactly the linear and
  extension priors the null model declares. Under the Gaia defaults the
  `pmra` / `pmdec` callables, which read `parallax`, stay (so `parallax` is
  still sampled; §Linear prior classification), and `semi_major_axis` goes. The
  two models therefore share the prior on every parameter they have in common,
  and the Bayes factor compares like with like.
- A kept callable prior whose `requires` names a parameter the null model does
  not have (e.g. a `v_sys` prior that reads `period`) raises `ValueError`. It is
  not replaced, because the companion and null priors would then differ. The
  check reads `requires` only: a callable that reads `period` without declaring
  it gets past `null_model` and raises `KeyError` when the null model is first
  evaluated. Probing the callables instead would need parameter values with
  units, which come from the data.
- A `JointModel` raises `NotImplementedError`, and any other model `TypeError`.

The null model runs through the existing samplers:

- `RejectionSampler` treats jitter and an explicitly sampled `parallax` as
  usual. With nothing to sample at all (RV without jitter, or Gaia with
  `scale_parallax`), every prior draw has the same likelihood, which is
  evaluated once. `ln_Z_int` is then exact, `ln_Z_int_ess` equals
  `n_prior_samples` up to rounding, and every row is accepted, each with its own
  draw of the linear parameters from their conditional posterior. Cap the
  output with `max_posterior_samples`.
- `NumpyroSampler` needs a sample site. With none (the case above, under
  `marginalized=True`), `run` and `optimize` raise `ValueError` pointing to
  `RejectionSampler`.
- A prior library is pointless when there is nothing to sample, since `run`
  is already exact. `HarvPrior.sample` (and so `make_prior_cache`) and
  `RejectionSampler.run_with_samples` raise `ValueError` pointing to
  `RejectionSampler.run`, the latter also for a library that carries columns
  the null model does not use.

```python
null, null_prior = hm.null_model(model, prior)
kw = dict(
    key=key,
    n_prior_samples=1_000_000,
    max_posterior_samples=256,
    return_evidence_stats=True,
)
with_companion = RejectionSampler(prior, model).run(data, **kw)
without = RejectionSampler(null_prior, null).run(data, **kw)
ln_bf = with_companion.metadata["ln_Z_int"] - without.metadata["ln_Z_int"]
```

Both `ln_Z_int` carry Monte Carlo error (`ln_Z_int_mcse`, §Interpreting
acceptance). The companion's is usually the larger, and the null's is zero when
it has nothing to sample.

**Future: `JointModel`.** The null of a joint model is a joint model of the
components' nulls: the shared orbit and any tie go, and shared linear
parameters (an SB2's `v_sys`) stay shared.

### Numpyro model generation

Each component model has a `numpyro_model(nonlinear_priors, *, marginalized=True)`
method that returns a no-argument callable suitable for `numpyro.infer.MCMC`:

- **Marginalized** (`marginalized=True`): samples nonlinear params via
  `numpyro.sample`, samples non-Gaussian linear params explicitly, then
  calls `model.log_prob(values)` in auto mode so that Gaussian linear params
  are analytically marginalized.
- **Full** (`marginalized=False`): samples all params (nonlinear + linear),
  each linear parameter as its own named site. The priors are independent per
  parameter, so one joint site would carry a diagonal covariance and be the same
  distribution; a site each is that distribution without the extra machinery,
  and it accepts every prior family — truncated, mixture-free callables,
  `Delta` — rather than only the untruncated single Gaussians one
  `MultivariateNormal` can express. Plain priors are drawn before callables, so
  a callable sees the values named in its `requires`.

`JointModel.numpyro_model` composes per-component log-probs with shared
nonlinear sampling.

In both modes a parameter with a `Delta` prior is fixed: it is recorded with
`numpyro.deterministic`, so it is not a coordinate of the sampler. This holds for
nonlinear parameters, for each name of a joint `Delta`, and for linear parameters that
are not marginalized. The returned `Samples` still carry it, with its fixed value.

In both modes, the data log-likelihood (the marginal one when
`marginalized=True`) enters as a single `numpyro.factor` site named `"ln_lik"`.
The site name is public: `numpyro.handlers.block(model, hide=["ln_lik"])` is the
prior model, and `numpyro.infer.util.log_likelihood(model, params)["ln_lik"]`
evaluates the likelihood, which is how other inference libraries use a harv model
(see the nested-sampling case study).

Every model function harv returns, including `NumpyroSampler`'s `extra_model`
variant, runs inside `numpyro.validation_enabled(False)`. numpyro ≥ 0.22 validates
distribution arguments by default, and NUTS traces the model eagerly at
init-strategy placeholders that ignore the priors (e.g. a parallax in (-2, 2) mas).
At such a point a derived scale such as `ParallaxDependentProperMotionPrior`'s
`σ_{v,0} · ϖ` can be non-positive and would raise when the distribution is built.
Only that construction-time argument check is disabled. numpyro's support check on
sample values runs afterwards, in `log_density`, and NUTS evaluates that under `jit`,
where validation never fires. As before numpyro 0.22, such a point has a NaN
log-density and gets no prior mass.

### `QuantityDistribution` / `QD`

`QuantityDistribution` (alias `QD`, in `harv.distributions`) pairs a numpyro
distribution with the physical unit of its samples:

```python
from harv.distributions import QD  # or: from harv import QD

# Scalar (period in days):
qd = QD(dist.LogUniform(50., 2000.), "day")
sample = qd.sample(key)  # → Q(array, "day")

# Multivariate (mixed units):
qd = QD(
    dist.MultivariateNormal(loc=jnp.zeros(6), ...),
    ("mas", "mas", "mas/yr", "mas/yr", "mas", "mas"),
)
```

### `PeriodDependentKPrior`

`PeriodDependentKPrior` (in `harv.models.priors.callables`) implements `LinearPriorCallable`.
It computes a period- and eccentricity-dependent scale for the RV semi-amplitude
prior, following the Joker's default:

```
σ_K(P, e) = σ_{K,0} · (P / P₀)^{-1/3} · (1 - e²)^{-1/2}
```

This keeps the prior approximately constant in companion mass at fixed primary mass.
`__call__` receives a `dict[str, Any]` containing `"period"` and `"eccentricity"` (see
[The `LinearPriorCallable` contract](#the-linearpriorcallable-contract)) and returns a
`QD(dist.Normal(0, σ_K_stripped), unit)`.

Fields:

- `sigma_K0: Q["speed"]` — scale at reference period
- `period_ref: Q["time"]` — reference period
- `support: Literal["real", "positive", "negative"] = "real"` (static) — sign
  constraint. `"real"` returns the `Normal` above unchanged; the other two return
  `QD(TruncatedNormal(0, σ_K, low=0), unit)` / `(..., high=0)`, which are
  marginalized analytically (see §Support-constrained and mixture linear priors).
  `HalfNormal` is positive-only, so `K < 0` requires the general truncated form.

  The constrained forms exist for SB2 (see `default_sb2_prior`).

Declares `requires = ("period", "eccentricity")`.

#### Why the default amplitude priors are sign-free

The single-component defaults (`rv_semiamp` here, `semi_major_axis` under
`PeriodDependentSemiMajorAxisPrior`) are symmetric about zero, so posteriors contain
negative amplitudes. The sign is not physical: `K → −K` with `arg_peri → arg_peri + π`
predicts the same RVs, and for astrometry `a → −a` pairs with a `π` shift of `arg_peri`
or `lon_asc_node`. With uniform angle priors the sign-free posterior is the
`K ≥ 0` posterior plus its exact mirror. `Samples.wrap_angles()` maps one onto the
other, and the evidence is the same under either prior.

Truncating at zero would cost rejection-sampling efficiency and buy nothing in the
posterior. The acceptance rate is `Z / max L`. Truncation leaves `Z` unchanged and
roughly doubles `max L`, because each angle then carries the whole marginal likelihood
rather than half of it. Mirror-branch draws are valid posterior samples once wrapped.
Measured with `StandardRV` and 10⁶ prior draws, `support="positive"` accepted 36–55
samples where the sign-free prior accepted 88–109 (six epochs at 1 km/s), and about
12,000 where it accepted about 23,500 (four epochs at 3 km/s). Each run was also about
30% slower, because a truncated prior leaves the plain-Gaussian fast path of
§Support-constrained and mixture linear priors.

Two further reasons:
- A truncated default would use one of that section's two exact constrained-parameter
  slots in every model.
- `ThieleInnesAstrometry` gives each of its genuinely signed Thiele-Innes
  constants the same `PeriodDependentSemiMajorAxisPrior`.

The cost of the mirror shows up instead when NUTS is warm-started from rejection
output; §MCMC sampling covers that. A sign prior remains available as
`PeriodDependentKPrior(..., support="positive")` or any truncated prior passed by name.

### `PeriodDependentSemiMajorAxisPrior`

`PeriodDependentSemiMajorAxisPrior` (in `harv.models.priors.callables`) implements
`LinearPriorCallable`. It computes a period- and parallax-dependent scale for the
astrometric semi-major axis prior:

```
σ_a(P, ϖ) = σ_{a,0} · (P / P₀)^{2/3} · ϖ
```

where `σ_{a,0}` is in physical length units (e.g. AU) and `ϖ` is the parallax in
mas. Since 1 AU at 1 mas parallax subtends 1 mas, the product gives the angular
semi-major axis scale in mas.

This keeps the prior approximately constant in companion mass at fixed primary mass
and accounts for the distance dependence of angular semi-major axis. Unlike the RV
amplitude, there is **no eccentricity dependence**.

`__call__` receives a `dict[str, Any]` containing `"period"`, `"eccentricity"`, and
`"parallax"`, and returns `QD(dist.Normal(0, σ_a_stripped), unit)` in the unit of the
parallax used for `ϖ`. It reads the sampled `"parallax"` unless `scale_parallax` is
set, and raises `KeyError` if it needs that value and `parallax` has been
analytically marginalized away.

Fields:

- `sigma_a0: Q["length"]` — semi-major axis scale at reference period (e.g. AU)
- `period_ref: Q["time"]` — reference period
- `scale_parallax: Q["angle"] | None = None` — a fixed parallax for `ϖ`

**Fixed-parallax widths.** By default `ϖ` is the sampled parallax, which pins
`parallax` to explicit sampling (`requires`). For a parallax measured to `σ_ϖ` under
the default half-normal prior of width `σ_prior`, sampling it costs the rejection
sampler a factor of about `σ_prior / (2√2 σ_ϖ)` in ESS per prior draw (twice that for a
normal prior), whether or not an orbit is detected. Measured on the simulated data of
§`ThieleInnesAstrometry`, where this is 79: 58–89 (medians over five data seeds, for
both Thiele-Innes parameterizations). Draws without a sampled parallax cost more, so
ESS per second gained 2.7–11 with `ThieleInnesAstrometry` and 31–51 with
`AugmentedThieleInnesAstrometry`. (Gaia-4 and S/N 30 inside the baseline are left out:
without `scale_parallax` their ESS was below 10.) With
`scale_parallax` set (e.g. to the catalog parallax), `requires` drops `"parallax"`
and the parallax is marginalized under its own prior. The joint linear prior is then
(truncated) Gaussian, so the parallax is integrated out exactly, including its
covariance with `semi_major_axis` (or the Thiele-Innes constants) near `P = 1 yr`.
The one approximation is in the widths, which are off by the fractional error of
`scale_parallax`. A catalog parallax that absorbed part of an unmodeled orbit is off
by at most about `a₀`. Guidance:

- use it when `σ_ϖ / ϖ ≲ 0.1`; otherwise sample the parallax, which then costs less;
- keep the broad prior on `parallax` itself; `scale_parallax` sets widths only and is
  not a prior on `parallax`;
- afterwards, compare the posterior parallax with `scale_parallax`.

The marginalized `HalfNormal` parallax is support-constrained, so it leaves the
plain-Gaussian fast path and takes one of the two exact constrained-parameter slots
(§Support-constrained and mixture linear priors). In `default_prior`,
`scale_parallax` reaches only the default callables; a prior passed by name is used
as given. `scale_parallax` must be a positive, finite angle: `__check_init__` raises
`TypeError` for a non-angle, and the callables check the value with `eqx.error_if`
where the width uses it (not in `__check_init__`, whose discarded result `jit` would
drop), so a value `≤ 0` or NaN, e.g. a negative catalog parallax, raises under `jit`
too.

### `ParallaxDependentProperMotionPrior`

`ParallaxDependentProperMotionPrior` (in `harv.models.priors.callables`) implements
`LinearPriorCallable`. It computes a parallax-dependent scale for the proper motion
prior, keeping the prior fixed in velocity space:

```
σ_μ(ϖ) = σ_{v,0} [AU/yr] · ϖ
```

where `σ_{v,0}` is converted from the user-supplied velocity units to AU/yr
internally, and `ϖ` is the parallax. Since 1 AU/yr at 1 mas parallax corresponds
to 1 mas/yr of proper motion, the product gives the angular proper motion scale in
the same angular unit as the parallax per year.

This keeps the velocity prior constant across distances — a source at larger
distance (smaller parallax) gets a proportionally smaller proper motion prior scale.

`__call__` receives a `dict[str, Any]` containing `"parallax"` and returns
`QD(dist.Normal(0, σ_μ), parallax_unit + "/yr")`, where `parallax_unit` is the unit
of the parallax used for `ϖ`. It reads the sampled `"parallax"` unless
`scale_parallax` is set, and raises `KeyError` if it needs that value and `parallax`
has been analytically marginalized away.

Fields:

- `sigma_v0: Q["speed"]` — velocity dispersion scale (e.g. km/s)
- `scale_parallax: Q["angle"] | None = None` — a fixed parallax for `ϖ`; see
  *Fixed-parallax widths* under §`PeriodDependentSemiMajorAxisPrior`

______________________________________________________________________

## Prior (`harv.models.priors.HarvPrior`)

`HarvPrior` holds numpyro distributions over all nonlinear parameters and a
per-parameter linear prior. It is an `eqx.Module`.

### Fields

| Field               | Type                                           | Description                                                |
| ------------------- | ---------------------------------------------- | ---------------------------------------------------------- |
| `nonlinear_priors`  | `dict[str, PriorDist \| JointPrior]`           | Nonlinear parameter priors (see §Joint nonlinear priors)   |
| `linear_priors`      | `LinearPriorDist`                              | Per-parameter linear priors                                |
| `extension_priors`  | `dict[str, PriorDist]` (KW_ONLY, default `{}`) | Priors for extension params (jitter, GP hyperparams, etc.) |

### Joint nonlinear priors

A single distribution can span several nonlinear parameters. Build the entries with
`harv.joint(names, distribution)`, which returns one dict entry per name, each holding
the same `JointPrior(names, distribution)` (in `harv.distributions`):

```python
import numpyro.distributions as dist

import harv
from harv.stats import PeriodicUniform, UnitDisk

nonlinear_priors = {
    "period": harv.QD(dist.LogUniform(2.0, 1000.0), "day"),
    **harv.joint(("sqrte_cosw", "sqrte_sinw"), UnitDisk()),
    "mean_longitude": harv.QD(PeriodicUniform(0.0, 6.283185307179586), "rad"),
}
# {"sqrte_cosw": JointPrior(...), "sqrte_sinw": JointPrior(...)} inside the dict
```

A joint prior may span dimensioned parameters. Wrap the distribution in a `QD` whose
`unit` is a tuple with one unit per name (`""` for a dimensionless one). The inner
distribution samples in those units, and each name gets its own unit back:

```python
harv.joint(("period", "eccentricity"), harv.QD(period_ecc_dist, ("day", "")))
```

The keys stay one bare string per parameter. This is required, not a style choice: JAX
sorts dict keys when it flattens a pytree, so a dict mixing `str` and `tuple` keys
cannot be flattened, and samplers flatten the prior under `eqx.filter_jit`. It also
means code that only lists nonlinear names or looks up their units needs no special
case.

Validation:

- `JointPrior.__check_init__`: at least two distinct names, `batch_shape == ()` and
  `event_shape == (len(names),)` on the (unwrapped) distribution (`ValueError`);
  `distribution` is a bare `numpyro` `Distribution`, or a `QuantityDistribution` whose
  `unit` is a tuple of `len(names)` strings (otherwise `TypeError`). `names` may be any
  sequence of strings (a bare string, or a non-string name, is a `TypeError`: prior dict
  keys must sort together under `jit`) and is stored as a tuple.
- `HarvPrior.__check_init__`: every name of a `JointPrior` maps to the same `names`
  and an equal `distribution` (`eqx.tree_equal`; `joint` shares one object; when the
  leaves are traced, e.g. a `HarvPrior` rebuilt inside `filter_jit`, only the pytree
  structure is compared, since a traced value cannot be checked in Python), and a
  `JointPrior` sits only under one of its own names (`ValueError`). A partial override, such as
  replacing only `sqrte_cosw` through `default_prior(..., sqrte_cosw=...)`, therefore raises;
  override all of its names together. `linear_priors` and `extension_priors` hold no
  `JointPrior` (`TypeError`); a `default_prior` override for names the
  parameterization does not have lands in `extension_priors`.
- Every consumer of the nonlinear priors (sampling, `ln_prior`, numpyro, warm starts)
  groups them through one helper, which re-checks the grouping: each name belongs to
  exactly one prior, every name of a `JointPrior` is a key of the dict, and every
  copy of a `JointPrior` holds an equal distribution, units included (`ValueError`). This catches inconsistent dicts built without `__check_init__`,
  e.g. through `eqx.tree_at` or pytree unflattening.

Semantics:

- **Sampling** draws once per `JointPrior`, with shape `(n_samples, k)`, and splits
  the trailing axis across `names` in order. Everything downstream (`Samples`, prior
  caches, warm starts, `convert_parameterization`) sees ordinary per-name scalars, so
  the prior-cache layout is unchanged.
- **`ln_prior`** evaluates the joint `log_prob` once on the stacked values: the pair
  above contributes a single `-log(π)`.
- **numpyro** samples one site, named by joining the names with `","` (here
  `"sqrte_cosw,sqrte_sinw"`), and records each name as a `numpyro.deterministic` site. Posteriors
  are therefore keyed by the plain names, and warm-start values given per name are
  stacked into the joint site before being unconstrained with
  `biject_to(distribution.support)`. A warm-start point on the support's edge (a MAP on
  the disk rim) would unconstrain to `±inf` or `NaN`, so for a finite init point inside
  the (closed) support these are clamped (`±inf` to `±30`, `NaN` to `0`). The check is
  per chain. A non-finite init is passed through, so it still fails loudly, and a
  finite init *outside* the support raises `ValueError` naming the site (rather than
  being silently moved to the clamped value). This applies to every site NUTS
  warm-starts, not only joint ones. A warm start must carry all of a joint's names or none of them
  (`ValueError`). A joint distribution used with NUTS needs a
  support with a registered bijector (`UnitDisk` has one).
- **`JointModel`** sees ordinary per-name keys, so shared and qualified-name
  resolution is unchanged.

Joint priors are the single mechanism for dependent nonlinear priors. A conditional
prior such as `p(P) · p(e | P)` is a joint distribution whose `sample`/`log_prob`
implement that factorization; there is no separate conditional-prior concept. See
§Planned features › Chain-distribution helper for joint priors.

### Constructing a prior

To build a default prior, call `default_prior(...)` on a concrete parameterization
instance.  Each parameterization owns its required scale-argument signature; see
the [Parameterizations](#parameterizations-harvmodelsparameterizations) section
for the per-parameterization defaults and signatures.

```python
import harv.models as hm

# RV
prior = hm.StandardRV().default_prior(
    period_min=Q(50, "day"),
    period_max=Q(1000, "day"),
    sigma_K0=Q(30, "km/s"),
    sigma_v0=Q(10, "km/s"),
)

# Alternative RV parameterization
prior = hm.SqrtEccRV().default_prior(
    period_min=Q(50, "day"),
    period_max=Q(1000, "day"),
    sigma_K0=Q(30, "km/s"),
    sigma_v0=Q(10, "km/s"),
)

# Gaia astrometry
prior = hm.StandardAstrometry().default_prior(
    period_min=Q(100, "day"),
    period_max=Q(3000, "day"),
    sigma_a0=Q(5.0, "AU"),
    sigma_parallax=Q(10.0, "mas"),
    sigma_pos=Q(100.0, "mas"),
    sigma_vtan=Q(50.0, "km/s"),
)
```

These factories do **not** provide parameter-less defaults — the user must supply
at minimum the period bounds and the relevant amplitude scale, since those depend
on the science case (binary stars, compact objects, and exoplanets have very
different characteristic scales and timescales).

Direct `__init__` construction is always supported for fully custom configurations.

Per-parameter overrides flow through `**kwargs` (e.g.
`hm.StandardRV().default_prior(..., eccentricity=dist.Uniform(0, 0.5))`).  Names not
declared by the parameterization land in `extension_priors` for resolution at
sampling time against the model's declared extension parameters. An
`extension_priors` entry that no extension of the model declares (by qualified or bare
name) raises `ValueError` at that point, rather than being silently ignored: e.g.
`SqrtEccRV().default_prior(..., eccentricity=...)` names a parameter `SqrtEccRV` does
not have.

Parallax is classified as explicit automatically -- not because `HalfNormal`
cannot be marginalized (it can; see §Support-constrained and mixture linear
priors) but because the default `semi_major_axis` and proper-motion priors
*read* its sampled value, declaring it in their `requires` (see §Linear prior
classification).  For exoplanet searches where the catalog parallax is
trustworthy, override `semi_major_axis` / `pmra` / `pmdec` with priors that do
not depend on parallax, or set `marginalized_names=("parallax", ...)` on the
sampler and accept the callables' `KeyError`.

#### `default_sb2_prior` (module-level)

```python
from harv.models import default_sb2_prior

default_sb2_prior(
    *,
    period_min: Q["time"],     # required
    period_max: Q["time"],     # required
    sigma_K0: Q["speed"],      # required — RV amplitude scale
    sigma_v0: Q["speed"],      # required — systemic velocity scale
    period_ref: Q["time"] = Q(1.0, "yr"),
    component_names: tuple[str, str] = ("primary", "secondary"),
    signed_semiamp: bool = True,
    **kwargs,          # per-parameter or extension prior overrides (e.g. jitter=QD(...))
) -> HarvPrior
```

A module-level factory (not a classmethod on `HarvPrior`) because SB2 is a
joint composition of two `StandardRV` components rather than a single
parameterization.  Pairs naturally with `JointModel.for_sb2(prior=...)`.

Same orbital defaults as `StandardRV.default_prior` but with linear parameters keyed by
component name:

- `{component_names[0]}.rv_semiamp`, `{component_names[1]}.rv_semiamp`: both use
  `PeriodDependentKPrior(sigma_K0, period_ref)`, with `support="positive"` and
  `support="negative"` respectively when `signed_semiamp=True` (the default)
- `v_sys`: `QD(Normal(0, sigma_v0), unit)` (shared across components)

#### Signed semi-amplitudes (`signed_semiamp`)

**The secondary's antiphase motion is carried by a negative `rv_semiamp`, not by
`phase_peri`.** `rv_shape` is exactly odd in the argument of pericenter,

```
S(omega) = cos(omega + f) + e cos(omega),    S(omega + pi) = -S(omega)
```

so `K · S(omega + pi)` and `(-K) · S(omega)` are the same curve. `for_sb2`
shares **both** `arg_peri` and `phase_peri` across the components — they pass
pericenter of their barycentric orbits at the same instant and share `f(t)` —
so flipping the sign of `K` is the only mechanism available.

Sign-free priors on both semi-amplitudes therefore admit an exact two-fold
degeneracy: `(K_1, K_2, omega)` and `(-K_1, -K_2, omega + pi)` predict identical
RVs for *both* components, so a symmetric prior weights them equally and the
`arg_peri` posterior comes out bimodal with modes 180° apart. They also leave
prior mass on the unphysical *same-sign* region, where both stars sit on the same
side of the barycenter.

`signed_semiamp=True` pins `K_1 > 0` and `K_2 < 0`, selecting one branch and
excluding the same-sign region, as a statement in the prior rather than a
post-hoc repair. Both priors are still marginalized analytically — this is the
motivating case for §Support-constrained and mixture linear priors, and the one
that requires `Z_post` to be exact for *two* constrained parameters.

`Samples.wrap_angles()` also repairs the sign pattern after the fact: the shared
`arg_peri` shift flips both semi-amplitudes together, mapping
`(K_1 < 0, K_2 > 0, omega)` onto `(K_1 > 0, K_2 < 0, omega + pi)`. So the mirror
branch alone does not justify the sign prior. Excluding it costs rejection
acceptance, for the reason given in §Why the default amplitude priors are
sign-free. Measured with 5×10⁵ prior draws, the signed prior accepted about 545
samples where the sign-free prior accepted about 1040 (8 epochs over 60 days at
5 km/s), and 181,000 where it accepted 362,000 (the 4-epoch weakly constrained
fixture). What justifies the signed default is the same-sign region. The
`arg_peri` symmetry cannot remove it because it flips both semi-amplitudes at once,
so only the prior excludes it. Under the signed prior `wrap_angles` is a no-op.

**This changed the default.** `signed_semiamp=False` restores the older sign-free
priors.

### Multi-survey RV offsets

When multiple instruments observe the same star, their zero-points may differ by an
additive offset.  Pass non-reference offset priors as `**kwargs` keyed by instrument
name to `StandardRV().default_prior(...)`; the reference instrument's offset is
absorbed by `v_sys`.

```python
import harv.models as hm

prior = hm.StandardRV().default_prior(
    period_min=Q(50, "day"),
    period_max=Q(1000, "day"),
    sigma_K0=Q(30, "km/s"),
    sigma_v0=Q(10, "km/s"),
    espresso=QD(dist.Normal(0, 5.0), "km/s"),  # offset for non-reference inst.
)
assert "espresso" in prior.extension_priors
```

The offsets are additional linear parameters appended to the design matrix by a
`MultiSurveyOffset` extension via `indicator_matrix`. Because they are in
`linear_priors`, they are passed directly to the model — no manual merging needed.

### Jitter (excess variance)

Jitter adds excess variance in quadrature to the observation errors:

$$\\sigma\_\\mathrm{eff} = \\sqrt{\\sigma\_\\mathrm{obs}^2 + s^2}$$

where $s$ is the jitter value sampled from its prior.

Jitter requires **two** things:

1. A prior — supplied as `jitter=QD(...)` in `**kwargs` to any `default_*` method, or
   directly in `extension_priors` when constructing `HarvPrior` manually.
1. A `Jitter` extension — passed as `extensions=(Jitter(obs_unit=...), ...)` to the
   sampler. The sampler validates at run time that every declared extension parameter
   has a matching entry in `prior.extension_priors`, and that every entry there is
   declared by some extension.

```python
from harv.models import Jitter
from harv.models import HarvPrior
from harv.samplers import RejectionSampler
from harv.distributions import QD
import numpyro.distributions as dist

# Via default_prior **kwargs:
import harv.models as hm

prior = hm.StandardRV().default_prior(
    period_min=Q(50, "day"),
    period_max=Q(1000, "day"),
    sigma_K0=Q(30, "km/s"),
    sigma_v0=Q(10, "km/s"),
    jitter=QD(dist.HalfNormal(1.0), "km/s"),  # stored in extension_priors
)
sampler = RejectionSampler(prior, extensions=(Jitter(obs_unit="km/s"),))

# Or with explicit HarvPrior construction:
prior = HarvPrior(
    nonlinear_priors=...,
    linear_priors=...,
    extension_priors={"jitter": QD(dist.HalfNormal(1.0), "km/s")},
)
sampler = RejectionSampler(prior, extensions=(Jitter(obs_unit="km/s"),))
```

For a `JointModel`, use the component-qualified key in `extension_priors`:

```python
prior = HarvPrior(
    nonlinear_priors=...,
    linear_priors=...,
    extension_priors={"rv.jitter": QD(dist.HalfNormal(1.0), "km/s")},
)
sampler = RejectionSampler(prior, joint)
```

Jitter is implemented via the `Jitter` extension, which adds `jitter**2` to the
observation covariance diagonal.

For a separate jitter per instrument, use `MultiSurveyJitter` instead, with one
`jitter_<instrument>` prior per instrument (`MultiSurveyJitter.priors` builds them):

```python
stacked, indicator, offset_names = source_data.indicator_data_by_type(
    RVData, reference="hires"
)
jitter_ext = MultiSurveyJitter.from_source_data(source_data, RVData, "km/s")
prior = hm.StandardRV().default_prior(
    ...,
    apf=QD(dist.Normal(0, 5.0), "km/s"),  # offset of apf relative to hires
    **jitter_ext.priors(QD(dist.HalfNormal(1.0), "km/s")),  # jitter_hires, jitter_apf
)
model = RVModel(
    extensions=(MultiSurveyOffset(indicator, offset_names, "km/s"), jitter_ext)
)
```

### `sample_nonlinear`

`sample_nonlinear(n_samples, *, key) -> dict[str, jax.Array]` draws from all nonlinear
priors. Returns bare JAX arrays regardless of whether the distribution is wrapped in
`QuantityDistribution`. This is a low-level primitive; user code should prefer
`HarvPrior.sample(...)` (below).

### `sample`

```python
prior.sample(
    n_samples: int,
    *,
    key: jax.Array,
    model: AbstractComponentModel | JointModel,
    return_logprobs: bool = False,
    marginalized_names: tuple[str, ...] | None = None,
    verbose: bool = False,
) -> Samples
```

Draws a *complete* prior sample for ``model`` — base nonlinear params, any
nonlinear extension params declared by ``model.extensions`` (jitter, GP hypers,
…), and any linear params from ``linear_priors`` that are sampled explicitly
rather than analytically marginalized. ``model`` is required because the set of
extension and explicit-linear params is determined by the model template.

`marginalized_names` mirrors `RejectionSampler.marginalized_names` and controls
which linear params are marginalized (and so *not* drawn here). With the default
`None`, every linear param that can be marginalized is (the Gaussian ones),
leaving only the non-Gaussian linear priors explicit. When set, every linear
param not in the set is sampled explicitly — even Gaussian ones. To build a
prior library (in memory or via `make_prior_cache`) for a sampler with a custom
`marginalized_names`, pass the **same** value here so the explicit-linear keys
match what `run_with_samples` expects.

`verbose=True` warns when a non-Gaussian linear prior cannot be marginalized and
is drawn here instead; see **Warnings and verbosity** below.

Returns a `Samples` container (the same one produced by the rejection sampler
for posteriors), with units restored from each `QuantityDistribution`. The
`linear` field is empty in the common Gaussian-linear case. `ln_likelihood`
is always `None`; `ln_prior` is populated when `return_logprobs=True`, summing
the nonlinear (base + extension) prior log-densities — matching the
convention used by `RejectionSampler.run(..., return_logprobs=True)`.

Use `prior.sample(...)` to (a) inspect a draw, (b) hand a pre-computed library
to `RejectionSampler.run_with_samples(...)`, or (c) seed a chunked HDF5 cache
via `make_prior_cache(...)`.

______________________________________________________________________

## Sampler base (`harv.samplers.base.AbstractSampler`)

Every sampler holds a prior and a model. `AbstractSampler` declares the shared
fields (`prior`, `model`, `marginalized_names`, `verbose`) and `get_extensions()`. Concrete
samplers (`RejectionSampler`, `NumpyroSampler`) add algorithm-specific fields (e.g.
`batch_size` on `RejectionSampler`) and implement their own `run()`. The
concrete samplers are marked `@final` per the project's abstract-final pattern.

Models are **pure templates** — they hold no data or linear prior. Both are passed
at call time (`run(data, ...)`) so the same model instance can be reused across
different datasets.

Constructor: `Sampler(prior, model)` where `model` is a fully-built
`AbstractComponentModel` or `JointModel`.

### Warnings and verbosity

harv splits its warnings into two classes:

- **Advisory** warnings report a normal, correctly-handled situation. They are
  **silent by default** and are emitted only when `verbose=True`. Two exist: a
  non-Gaussian linear prior that cannot be analytically marginalized and is
  therefore sampled explicitly (`samplers/_prior_resolution.py`, also reachable
  via `HarvPrior.sample(..., verbose=True)`), and BFGS non-convergence, per sample
  in `NumpyroSampler.optimize` and on the potential energy in
  `NumpyroSampler.inverse_mass_matrix` (`samplers/numpyro.py`).
- **Ignored-argument** warnings report that harv could not honour something the
  user asked for (`plot_rv(show_signal_components=True)` with no RV data,
  `n_samples` not divisible by `num_chains`, ...). These always fire; `verbose`
  has no effect on them.

`verbose` is a static field, so it is threaded down to the emission site as a
plain Python flag rather than implemented with warning filters -- nothing in harv
mutates the global `warnings` state.

______________________________________________________________________

## Rejection sampler (`harv.samplers.rejection.RejectionSampler`)

Implements the rejection sampling algorithm from
[Price-Whelan et al. 2017](https://arxiv.org/abs/1701.08160) (The Joker). The core
idea: because the likelihood is analytically marginalized over linear parameters, it
can be evaluated cheaply for millions of nonlinear prior samples, making rejection
sampling efficient.

### Fields

| Field                | Type                                   | Description                                                  |
| -------------------- | -------------------------------------- | ------------------------------------------------------------ |
| `prior`              | `HarvPrior`                       | Prior distributions for sampling                             |
| `model`              | `AbstractComponentModel \| JointModel` | Model template (no data or linear prior stored)              |
| `marginalized_names` | `tuple[str, ...] \| None`              | Optional subset of linear params to analytically marginalize |
| `verbose`            | `bool` (static)                        | Emit advisory warnings (default: `False`)                    |
| `batch_size`         | `int` (static)                         | Samples vmapped at once (default: 100,000)                   |
| `min_evidence_ess`   | `float` (static)                       | Evidence-ESS bar for the under-resolution warning (default: 3.0; see "Interpreting acceptance") |
| `max_samples_in_memory` | `int \| None` (static)             | Most prior draws `run` holds at once; above it `run` works in chunks (default: `None`, no limit; see §`run`). With `n_requested_samples`, only the chunk cap (§Iterative rejection) |
| `skip_negligible_samples` | `bool` (static)                   | Skip the exact prior calculation for prior samples whose likelihood is provably negligible (default: `True`; see §Algorithm). No effect on a model without a prior correction |

`get_extensions()` walks the attached model: returns `model.extensions` for a
single component model, or `dict[component_name, tuple[Extension, ...]]` for a
`JointModel` (preserving per-component associations like `"primary.jitter"` vs
`"secondary.jitter"`). The same method is inherited by `NumpyroSampler`.

### Algorithm

1. **Prior sampling.** Draw `n_prior_samples` from the nonlinear priors in
   `HarvPrior`. Also samples any non-Gaussian explicit linear params and
   jitter parameters from their priors. With `max_samples_in_memory` set and
   exceeded, steps 1-3 run chunk by chunk (see §`run`). With
   `n_requested_samples` set, they run in doubling chunks that stop once
   enough samples are accepted (see §Iterative rejection).

1. **Likelihood evaluation** (batched). For each batch of `batch_size` samples,
   wrap unit-bearing parameters as `Quantity` objects and evaluate
   `jax.vmap(model.log_prob)(values)`. If `marginalized_names` is not set, the
   model auto-classifies which linear params to marginalize from its own
   `linear_priors`. If `marginalized_names` is set on the sampler, that subset is
   passed through explicitly.
   Evaluated via `jax.lax.fori_loop` to bound memory. A model with nothing to
   sample (§Null models) has one likelihood for every draw, evaluated once.

   **Negligible samples** (`skip_negligible_samples`). If the model integrates a
   prior correction (`applies_linear_prior_correction`, on the parameterization or
   an extension), the sampler first evaluates `log_prob(..., upper_bound=True)`
   (§Three `log_prob` calling conventions) for every row, and the exact value only
   where it can matter. In each chunk (the library, one chunk of it in the chunked
   paths, or one batch read from disk):

   1. Evaluate the rows with the largest bounds exactly: `m` rows, or `top_k` if
      that is more, rounded up to a multiple of `m`. `m` is 1024, at most
      `batch_size`, rounded up to divide over the devices.
   1. Set a floor 40 nats below the best of these values. With `top_k`, lower it to
      the `top_k`-th best of them if that is smaller.
   1. Evaluate the other rows whose bound is above the floor (minus `10⁻³`, for the
      quadrature's own error), or is infinite or NaN, `m` at a time. The rest get
      `-inf`.

   A skipped row still counts in `n_prior_samples`. Rejection would have accepted it
   with probability below `e^-40`, all of them together change `Z` by a relative
   `N e^-40` at most (`4·10⁻¹²` for `N = 10⁶`), and none is among the `top_k` best.
   Every row is evaluated instead if more than half pass step 3, which costs only the
   bounds and step 1 on top. On an M4 Max CPU that added about 2% with
   `ThieleInnesAstrometry` and `scale_parallax`, but 35–55% with `ThieleInnesRV`, whose
   quadrature is no more expensive than the rest of its likelihood (8–100 epochs; it
   ran 1.7–2.6× faster on clear detections). No bound is evaluated in a chunk of `2 max(m, top_k)`
   rows or fewer, or for a model with nothing to sample. The floor comes from the
   chunk alone, so its result does not depend on the order of the chunks. Step 1 runs
   on every chunk, so whatever the exact calculation refuses still raises. The
   sampler does not know which parameterization it has: a new one gets this by
   returning a finite `linear_log_prior_correction_bound`.

1. **Selection.** One of two mutually exclusive policies:

   - **Rejection** (default). Normalize weights to `max` and accept samples
     where `Uniform() < weight`. The number of survivors depends on how
     constraining the data are.
   - **Top-K by weight** (`top_k=k`). Take the `k` prior samples with the
     largest importance weights, via `jax.lax.top_k` on the log-likelihood
     array, ordered by decreasing weight. Ranking by log-likelihood is
     identical to ranking by log-weight (the normalization is a per-run
     constant), so no `logsumexp` is needed and there is no intermediate
     normalized array to become `NaN` when every likelihood is non-finite.
     Non-finite log-likelihoods sort last and carry zero weight regardless of
     `ignore_non_finite`. The output length is exactly `k` for every dataset —
     see §Top-K selection.

1. **Cap** (rejection only). If `max_posterior_samples` is set and more than
   that many samples were accepted, randomly subsample to
   `max_posterior_samples` without replacement, with a NumPy generator seeded
   from `key`. This happens *before* linear-parameter sampling, so that step 5
   only draws for the rows that are kept.

1. **Linear parameter sampling.** For each (kept) accepted nonlinear sample,
   call `model.sample_conditional_linear(values, data, key=key)` to draw the marginalized
   linear parameters from their conditional posterior, honoring the sampler's
   `marginalized_names` override when present. The rows are padded, by repeating
   them, to the next power of two (above 4096, the next multiple of 4096), but not
   beyond `top_k`, `max_posterior_samples` or `n_requested_samples`, and the padding
   is dropped afterwards. So a new accepted count compiles only when its
   padded length is new, which matters for population-scale loops that reuse one
   sampler over many datasets. Padding does not change the draws.

1. **Return** a `Samples` object.

### `run` method

```python
sampler.run(
    data: AbstractData | AbstractDatasetContainer,
    *,
    key: jax.Array,              # required -- harv draws no entropy of its own
    n_prior_samples: int,
    n_requested_samples: int | None = None,
    max_posterior_samples: int | None = None,
    top_k: int | None = None,
    ignore_non_finite: bool = False,
    return_logprobs: bool = False,
    return_evidence_stats: bool = False,
) -> Samples
```

`data` is the first positional argument and is passed through to `model.log_prob`
at each evaluation. It is validated at the entry point: a single-component model
requires an `AbstractData` subclass (`RVData`, `AlongScanAstrometryData`); a `JointModel`
requires an `AbstractDatasetContainer` (`SystemData`, `SourceData`) keyed by
component name (e.g. `SourceData(rv=rv_data, astro=astro_data)`). Passing a bare
`dict` or any other object raises `TypeError`. After validation, `run` and
`run_with_samples` give models and extensions the data with `reference=None`, as
`periodogram` does: it is static, so each source's own value would compile again.
`perspective_epoch` is kept, so each new epoch compiles.

- `n_requested_samples` -- when set, draw the library in doubling chunks and
  stop as soon as this many samples are accepted, returning exactly this many;
  `n_prior_samples` is then the most draws the run may make (see §Iterative
  rejection). Default: `None` (draw all `n_prior_samples` at once).
- `max_posterior_samples` -- cap on the number of accepted samples returned.
  Mutually exclusive with `top_k`; passing both raises `ValueError`.
- `top_k` -- when set, skip rejection and return exactly `top_k` samples by
  importance weight (see §Top-K selection). Default: `None`.
- `ignore_non_finite` -- when `True`, any `NaN` or infinite log-likelihoods
  are treated as rejected samples by replacing them with `-inf` before the
  rejection step. Default: `False`. On the `top_k` path this is a no-op:
  non-finite log-likelihoods always sort last and carry zero weight.
- `return_logprobs` -- when `True`, the returned `Samples` carries per-sample
  log-probabilities: `ln_likelihood` (the marginal log-likelihood) and
  `ln_prior` (the summed nonlinear-prior log-density). These enable
  `Samples.map_sample()` and the `Samples.ln_posterior` property. Default:
  `False`. Supported by both `RejectionSampler.run` and `NumpyroSampler.run`.
  Forced on by `top_k`.
- `return_evidence_stats` -- when `True`, add prior-Monte-Carlo evidence
  statistics to `Samples.metadata`, estimated from the **full** `(M,)`
  log-likelihood array before selection. Default: `False`. Forced on by
  `top_k`. Keys:

  | key | meaning |
  | --- | --- |
  | `ln_Z_int` | log-evidence, `logsumexp(ln L) - ln M` |
  | `ln_Z_int_mcse` | delta-method MC standard error on `ln_Z_int`, `sqrt(max(0, 1/ESS - 1/M))` |
  | `ln_Z_int_ess` | Kish effective sample size of the importance weights, `(Σ L)² / Σ L²` |
  | `max_ln_likelihood` | `max(ln L)` over the library |
  | `n_prior_samples` | library size `M` |

  `ln_Z_int_ess` is the diagnostic for whether the prior library resolved this
  posterior at all: `ESS ≲ 10` means it did not, and the result is a
  localization rather than a posterior. The under-resolution warning is
  emitted regardless of this flag; see "Interpreting acceptance" below.

**Libraries larger than memory (`max_samples_in_memory`).** By default `run`
holds the whole library at once: every drawn parameter, its log-likelihood and
its rejection uniform. That is about 100 bytes per draw at peak for the
four-parameter `StandardRV` prior (`benchmarks/test_rejection_memory.py`, results
in `benchmarks/results/memory/m4max-cpu.json`), so 10⁹ draws do not fit on a
48 GB GPU. With `max_samples_in_memory = C` and `n_prior_samples > C`, `run`
draws and evaluates the library in `ceil(n_prior_samples / C)` chunks of `C`
draws and keeps only a running summary between chunks:

- the sums `logsumexp(ln L)` and `logsumexp(2 ln L)`, `max ln L` and the
  count, from which the evidence statistics follow exactly;
- with `top_k`, the best `top_k` rows so far, merged chunk by chunk with
  earlier rows first on ties, so the selection is the one a single top-K over
  the concatenated chunks makes;
- for rejection, the rows that pass the accept test `u < exp(ln L - max ln L)`
  against the running maximum, with their uniforms. The maximum only rises, so
  a row that fails once fails at the end, and the row holding the maximum
  always passes (`u < 1`). After the last chunk the kept rows are exactly the
  rows the same test accepts against the overall maximum, in library order, and
  a non-finite maximum accepts nothing. `max_posterior_samples` then subsamples
  this set with the same `_subsample_indices` call as the unchunked path, so
  only the rows it keeps are copied to the device.

The results are exact for the library drawn, but the library is a different
draw. Chunk `i` takes its prior draws from `jax.random.fold_in(sample_key, i)`
and its uniforms from `jax.random.fold_in(rej_key, i)`, where
`sample_key, rej_key = jax.random.split(key)`, so a chunked run and an
unchunked run with the same key return different (equally valid) samples.
`ignore_non_finite` is applied to each chunk before it is reduced. Full chunks
share one compiled shape. The last chunk is drawn at its own size, padded to a
multiple of `batch_size` and trimmed like an unchunked run, so it costs one more
compilation and fewer than `batch_size` extra draws. Each chunk is reduced
before the next is drawn (the loop waits for the device), so no more than one
chunk is live at a time. With `n_prior_samples <= C`, or the default `None`,
`run` takes the unchunked path, and its output is bit-identical to a sampler
without the field set.

Peak memory is then about one chunk plus the kept rows. The `top_k` rows stay
on the device; the rejection candidates, whose count changes every chunk, are
kept in host memory, one set of arrays per chunk, so adding a chunk never
copies the earlier ones, which are re-tested only when the maximum rises.
Under a nearly flat likelihood most rows pass the
rejection test, so the rejection candidates can still grow toward the whole
library; `top_k` keeps exactly `top_k` rows.
`run_with_samples` ignores the field, except as the chunk cap for
`n_requested_samples` (§Iterative rejection): an in-memory library is already
in memory, and an HDF5 library is always streamed `batch_size` rows at a time
through the same reduction (§`run_with_samples`). Errors: `ValueError` at
construction if `max_samples_in_memory` is not a positive integer multiple of
`batch_size`, and from `run` if `top_k` exceeds it.

### Iterative rejection (`n_requested_samples`)

A constraining dataset accepts a handful of draws per million, a weak one
accepts thousands. `n_requested_samples=N` asks for `N` posterior samples
without guessing the library size up front, as The Joker's
`iterative_rejection_sample` does: `n_prior_samples` becomes the maximum
library size, and `run` draws only as much of it as it needs.

`run` draws and evaluates the library in chunks whose sizes double. Chunk `i`
has `min(batch_size · 2^i, C, remaining)` draws, where `remaining` is
`n_prior_samples` less the draws already made and `C`, the chunk cap, is
`max_samples_in_memory`, or when that is `None`, `2^20` rounded down to a
multiple of `batch_size` (at least `batch_size`). Each chunk goes through the
same running reduction as the `max_samples_in_memory` path (§`run`): its draws
come from `jax.random.fold_in(sample_key, i)` and its uniforms from
`jax.random.fold_in(rej_key, i)`, and the kept candidates are retested whenever
the running maximum rises. After each chunk:

- if at least `N` rows pass the test against the current maximum, `run` stops
  and returns exactly `N` of them, a uniform subsample drawn with the same
  `_subsample_indices` call `max_posterior_samples` uses;
- if the library has reached `n_prior_samples` with fewer than `N` accepted,
  `run` returns every accepted row and emits a `UserWarning` giving the count
  and the remedies: raise `n_prior_samples`, or draw the posterior with
  `NumpyroSampler(prior, model).run(data, init_samples=samples)` from this
  rejection warm start.

**Exactness.** The returned rows are an exact rejection sample of the library
actually drawn: every candidate is retested against the final running maximum,
so they are the rows the one-shot test would accept on that library. The
stopping rule, which looks at the accepted count, only decides how large that
library is. The caveat is The Joker's: the library is smaller than
`n_prior_samples`, and the acceptance bar is the maximum over the draws made so
far. A sharply peaked likelihood that the first chunks never sample near clears
`N` against a low maximum and stops early with a localization, not a posterior
(§Interpreting acceptance). The under-resolution warning still fires on
`ln_Z_int_ess`, computed over the library drawn. A `NaN` log-likelihood without
`ignore_non_finite` makes the maximum `NaN`, which accepts nothing, so the run
draws the whole budget and warns.

**Compiles.** Chunk sizes are `batch_size` times a power of two, so their
compiles are shared across rounds, calls and datasets. The cap, when it is not
such a multiple, adds one shape, and the final partial chunk adds one more,
drawn and padded as on the `max_samples_in_memory` path. A run that stops at
chunk `i` returns the same rows for any `n_prior_samples` that leaves chunks
`0..i` whole.

**Interactions.**

- Mutually exclusive with `top_k` and with `max_posterior_samples`: combining
  them raises `ValueError`, as does `n_requested_samples < 1`.
- `max_samples_in_memory` is used only as the chunk cap. The iterative path
  always streams, whatever `n_prior_samples` is.
- `metadata["n_prior_samples"]` records the size of the library drawn, and is
  written whenever `n_requested_samples` is set, so a caller can see how far
  the run went. `return_evidence_stats` adds the other evidence statistics,
  computed over that library.
- The output differs from a non-iterative run with the same key: the chunks are
  a different draw (equally valid), as on the `max_samples_in_memory` path.

`run_with_samples` takes the same argument; the cap is the library's length.

- **In memory** (`Samples`): the library is read in library order, in the same
  doubling chunks, evaluated chunk by chunk, with chunk `i`'s uniforms from
  `jax.random.fold_in(rej_key, i)`. The rows after the stopping chunk are never
  evaluated. `randomize_prior_order` is ignored, as it is without
  `n_requested_samples`.
- **HDF5:** the cache is already read and reduced one `batch_size` batch at a
  time, in the order `randomize_prior_order` sets, with the batch at file
  position `b` taking its uniforms from `jax.random.fold_in(rej_key, b)`. The
  stopping rule is checked after every batch, and the rest of the file is not
  read. Doubling buys nothing here: the batch shape is already fixed and the
  loop already waits for the device after each batch.

### Interpreting acceptance

The rejection step accepts each prior draw with probability `exp(L − max L)`,
where `max L` is the maximum marginal log-likelihood **over the drawn prior
samples**. The accepted-sample *count* is therefore only a meaningful posterior
size once `max L` has converged to the true peak `L*`. When the likelihood is
sharply peaked (high SNR, dense sampling), a broad prior may never sample near
the peak: `max L` sits far below `L*`, and the sampler "accepts" a handful of
poor fits simply because it never saw a good one. Concentrating the prior (e.g.
a periodogram-informed period prior) then *finds* the peak, raising `max L` — so
it can report **fewer** accepted samples against the correct (higher) bar even
though it resolved the posterior far better. **Comparing raw accept counts
across priors is misleading until `max_ln_likelihood` has converged.**

The reliable diagnostic is the evidence effective sample size
(`ln_Z_int_ess = (Σ L)² / Σ L²`): the number of prior draws that effectively
contribute to the marginal-likelihood integral. When it is O(1), the integral —
and the `max`-normalization — is dominated by a single draw, so the run is
under-resolved.

- `run(...)` and `run_with_samples(...)` emit a `UserWarning` when
  `ln_Z_int_ess < RejectionSampler.min_evidence_ess` (the evidence is dominated
  by that few effective draws), regardless of `return_evidence_stats`. It is a
  filterable `UserWarning`; silence it in population loops via
  `warnings.catch_warnings`.
- `Samples.acceptance_diagnostics(*, min_evidence_ess=MIN_EVIDENCE_ESS)`
  (requires `return_evidence_stats=True`) returns `{n_prior_samples,
  n_accepted, evidence_ess, min_evidence_ess, max_ln_likelihood, ln_Z_int,
  well_resolved, message}` for inspection.

**The threshold is a convention, and is user-controlled.** There is no sharp
transition to calibrate against; `harv.samplers.samples.MIN_EVIDENCE_ESS = 3.0`
is the default because it is where the delta-method MC error on `ln_Z_int`
(`ln_Z_int_mcse = sqrt(1/ESS − 1/M)`) reaches ≈0.6 nats — the log-evidence
uncertain at the factor-of-two level. Set it per sampler
(`RejectionSampler(prior, model, min_evidence_ess=10.0)`, a static field) or
per call (`samples.acceptance_diagnostics(min_evidence_ess=10.0)`); `0.0`
silences the check and `float("inf")` always flags.

**Recommended workflow for peaked likelihoods:** use the rejection sampler
(ideally with a periodogram-informed period prior) to *locate* the mode — check
that `max_ln_likelihood` stops rising as `n_prior_samples` increases and across
seeds — then continue with `NumpyroSampler(prior, model).run(data,
init_samples=...)` to draw the posterior. In this regime the rejection stage is
a mode-finder, not a posterior sampler: even with the period pinned, the joint
(eccentricity, phase, `arg_peri`) volume at high SNR is a tiny acceptance target.
### Top-K selection (`top_k`)

Rejection returns a data-dependent number of rows — ~1000 for an unconstrained
system, ~1 for a well-constrained one. Population-scale workflows need a uniform
output: one `run_with_samples` call per system, every call yielding the same
number of rows so the results form a rectangular table. `top_k=k` provides that
by keeping the `k` highest-importance-weight prior draws *with their weights*
instead of accept/rejecting.

The output shape is static in `k`: a `top_k` gather is by index, so the `jax.vmap`
in the linear-parameter step sees one shape forever. Rejection has to bring its
boolean mask to the host and pad the accepted rows (§Algorithm, step 5), so it
still compiles once for each new padded length.

`top_k` forces `return_logprobs=True` and `return_evidence_stats=True`, because
`Samples["weight"]` is reconstructed from `ln_likelihood` plus the `ln_Z_int` and
`n_prior_samples` metadata. It adds one further metadata key:

| key | meaning |
| --- | --- |
| `weight_captured` | `Samples["weight"].sum()` — the fraction of total posterior mass the returned `k` samples capture |

Two diagnostics are reported because they answer different questions, and a
system can pass one while failing the other:

- `ln_Z_int_ess` — *did the library sample this posterior?*
- `weight_captured` — *was `k` big enough?* ~1.0 means ample; 0.1 means 90% of
  the posterior mass was truncated away.

**The returned samples are weighted, and truncation biases them.** Treating them
as equal-weight posterior draws is wrong, and `Σ w f / Σ w` over a truncated
top-K set is biased whenever `weight_captured` is not close to 1 — however large
`k` is in absolute terms. See `docs/sharp-bits.md`.

Errors: `ValueError` if `top_k` is combined with `max_posterior_samples`, if
`top_k < 1`, or if `top_k` exceeds the prior library size (returning fewer than
`top_k` rows would defeat the fixed-shape contract the caller depends on).

### `batch_size` and GPU support

The `batch_size` field controls how many samples are vmapped at once within a
`fori_loop`. It sets the working-set size of the `(batch, n_obs, n_linear)`
intermediate.

**Measured, superseding earlier advice.** This section previously said to set
`batch_size = n_prior_samples` on GPU "to let XLA fully utilize the device". The
`batch_size` curve in `docs/benchmarks/rejection.md` does not support that: across the whole
sweep (`1e4` to `1e6`) the best and worst batch sizes differ by 1.13-1.28x on the GPU
and 1.13-1.21x on the CPU, and at `M = 1e7` the best measured GPU batch was `1e5`, not
the largest. The device is already saturated at far smaller batches.

On CPU the optimum **inverts under many-rank contention** -- a large batch that wins on
an idle core can starve a full node of memory bandwidth. The default of 100,000 remains
a reasonable starting point on CPU; tune it under the contention you will actually run.
See `docs/at-scale.md`.

**Exact Thiele-Innes prior.** A model whose parameterization or extensions integrate a
prior correction (`applies_linear_prior_correction`) holds hundreds of quadrature nodes
per row in the likelihood and thousands in the posterior draws, so a batch is split
further: 10,000 rows at a time for the likelihood and 1,000 for the draws, in both
samplers and in the periodogram (`harv.models._helpers._vmap_corrected`). That is about
0.25 GB per orbit for either step, whatever `batch_size` or the number of accepted
samples. Measured on an M4 Max at the default `batch_size`, one likelihood batch peaked
at 0.9 GB instead of 4.7 GB and took the same time. Other models are not split.

`batch_size` bounds the likelihood's working set, not the library: `run` still
holds every draw and its log-likelihood until selection. `max_samples_in_memory`
bounds that (§`run`), and must be a multiple of `batch_size`.

**Multiple devices.** `RejectionSampler` uses every local device
(`jax.local_devices()`) with no option to set. Each likelihood batch is split across
them with `jax.shard_map`, and `run`'s prior draws are split across them too.

- **Device count:** it uses the largest number of devices that divides `batch_size`.
  If that is fewer than all of them, it emits a `UserWarning`, once per process per
  `batch_size`, saying how many it used and asking for a `batch_size` divisible by
  the device count.
- **Results:** the device count doesn't change them (§RNG). The same key gives
  identical prior draws, and ln-likelihoods equal to floating-point rounding.
- **Outputs:** they come back on one device, uncommitted, as for `NumpyroSampler`.
- **CPUs:** by default a CPU is one device, however many cores it has. Set
  `jax.config.update("jax_num_cpu_devices", N)` or `JAX_NUM_CPU_DEVICES=N` before
  jax runs its first operation; a later setting is silently ignored.
  `numpyro.set_host_device_count(N)` also works.
- **GPUs:** each one is already a device.

Measured with `benchmarks/test_gaia_likelihood.py::test_gaia4_rejection[standard]`
(`run_with_samples` over a 10⁶-draw library, default `batch_size`), jax 0.11.2, on an
Apple M4 Max (12 performance + 4 efficiency cores), as the minimum of 5 rounds:

| `JAX_NUM_CPU_DEVICES` | time | speed-up |
| --- | --- | --- |
| 1 | 1.57 s | 1.0x |
| 4 | 0.66 s | 2.4x |
| 8 | 0.58 s | 2.7x |

The likelihood stops scaling at about 6 devices on that machine, so more devices
than performance cores buy little.

### `summary` method

`summary() -> str` returns a plain-ASCII, sectioned-table description of how the
configured sampler will treat each parameter — useful for inspecting a `(prior, model,
marginalized_names)` setup before running. It performs **no sampling** and is
side-effect-free (it never runs in verbose mode, since the table itself surfaces
the marginalization classification that the advisory warning would report).

The string contains:

- a header with the model class, the parameterization class (per component for a
  `JointModel`), the active extensions, and a `parameters` line giving the count of
  sampled vs. marginalized parameters (plus tied ones, if any);
- a **Nonlinear parameters** table — base orbital params plus any nonlinear extension
  params (marked `(ext)`), which are always sampled explicitly; omitted when there
  are none (a null model without jitter);
- a **Linear parameters** table classifying each linear param as:
  - `marginalized` — analytically integrated out (in the effective marginalized
    set);
  - `sampled` — a prior the marginalization cannot handle at all (e.g.
    `dist.Uniform`), drawn explicitly;
  - `sampled (read by prior)` — marginalizable in itself, but another prior's
    callable reads its value (`requires`), so it must stay explicit. This is
    `parallax` under the Gaia defaults. Distinguished from the next case because
    the fix is different: drop the dependency, not the `marginalized_names` entry;
  - `sampled (could marg.)` — marginalizable but excluded via `marginalized_names`;
  - `tied to <source>` — set by `tied(...)` (see §Tied linear parameters); neither
    sampled nor marginalized on its own.

Each row shows the prior-distribution type and unit. The classification reuses the same
`effective_linear_prior` / marginalized-name resolution that `run` uses, so the summary
matches the actual run behavior. Print it with `print(sampler.summary())`.

### Pre-computed prior samples (`run_with_samples`)

When the same prior library is reused across many datasets, draw it once with
`HarvPrior.sample(...)` (in memory) or `make_prior_cache(...)` (HDF5) and feed
it back via `run_with_samples`:

```python
sampler.run_with_samples(
    data: AbstractData | AbstractDatasetContainer,
    prior_samples: Samples | str | os.PathLike,
    *,
    key: jax.Array,              # required
    n_requested_samples: int | None = None,
    max_posterior_samples: int | None = None,
    top_k: int | None = None,
    ignore_non_finite: bool = False,
    return_logprobs: bool = False,
    return_evidence_stats: bool = False,
    randomize_prior_order: bool = True,
) -> Samples
```

`prior_samples` dispatches on type:

- `Samples` — in-memory cache returned by `prior.sample(...)`. Requires every
  key the (prior, model) bundle expects to be present; any missing keys raise
  `ValueError` listing them. Extra keys are ignored, so a superset cache (e.g. a
  jitter cache reused by a non-jitter sampler) is reused safely.
- `str | os.PathLike` — path to an HDF5 cache (see `make_prior_cache`). The
  file is streamed `batch_size` rows at a time via contiguous h5py slices, so
  the file may be much larger than RAM. Same key handling as the in-memory
  branch: missing keys raise, extra keys are ignored. Each batch goes through
  the running reduction `run` uses for chunks under `max_samples_in_memory`
  (§`run`): the evidence sums, and either the running best `top_k` rows
  (earlier-read rows first on ties, so the selection is identical to one top-K
  over the rows in the order they were read) or the rejection candidates. So
  memory does not grow with the library size, except that the rejection
  candidates can approach the whole library under a nearly flat likelihood.
  The rejection uniforms for the batch at file position `b` come from
  `jax.random.fold_in(rej_key, b)`, with `rej_key = jax.random.fold_in(key, 1)`
  here (the in-memory branch draws its uniforms from the same `rej_key`). So
  which rows are accepted does not depend on `randomize_prior_order`, but their
  order does, and so does everything assigned by position in that order: the
  conditional linear draws (one key per row) and the rows `max_posterior_samples`
  keeps. The accepted rows are not the ones the in-memory branch accepts for the
  same library and key, which draws one uniform array for the whole library.

Both branches return parameters in declaration order: the prior's nonlinear
parameters, then the extensions', then any explicitly sampled linear ones. The
order never depends on set iteration, so it is the same in every process
whatever `PYTHONHASHSEED` is (results written by separate processes, as in
harv-hq's shards, must agree on it).

`randomize_prior_order` (HDF5 path only): when `True` (default), batch *order*
is permuted via `jax.random.permutation(jax.random.fold_in(key, 4), n_batches)`
(`fold_in(key, 2)` and `fold_in(key, 3)` seed the linear draws and the
`max_posterior_samples` subsample). Each
batch is still a single contiguous h5py slice — no random seeks, no read
amplification. Set to `False` for strictly sequential reads (reproducibility /
debugging).

The other keyword arguments behave exactly as on `run`; for
`n_requested_samples` see §Iterative rejection. This is the intended
entry point for `top_k`: one shared prior library, one call per system, exactly
`top_k` rows out of every call. Top-K selection depends only on the
log-likelihoods, so it selects the same library draws whatever
`randomize_prior_order` is, up to ties: rows with equal log-likelihoods (e.g.
`-inf`) are kept in read order.

### Building a prior cache (`make_prior_cache`)

```python
from harv.samplers import make_prior_cache

make_prior_cache(
    prior: HarvPrior,
    model: AbstractComponentModel | JointModel,
    n_samples: int,
    filename: str | os.PathLike,
    *,
    key: jax.Array,
    batch_size: int = 100_000,
    return_logprobs: bool = False,
    marginalized_names: tuple[str, ...] | None = None,
) -> None
```

Writes `n_samples` prior draws to an HDF5 file without materializing more than
`batch_size` rows in memory. Each batch is drawn from an independent subkey
via `jax.random.fold_in(key, i)`, so on-disk row order is i.i.d.

`marginalized_names` is forwarded to `HarvPrior.sample` and must match the
consuming sampler's `marginalized_names` (see above).

The on-disk layout is identical to `Samples.to_hdf5` (see "`to_hdf5` /
`from_hdf5`" below): nonlinear and linear datasets under `nonlinear/` and
`linear/` groups (with `@unit` attrs, each dataset keeping its parameter's
dtype), metadata under `metadata/`, and `ln_prior` as a top-level dataset when
`return_logprobs=True`. A prior cache is therefore loadable directly via
`Samples.from_hdf5(path)` for inspection.

### MCMC sampling (`NumpyroSampler`)

MCMC functionality lives on `NumpyroSampler(prior, model)`. The `run()` method
takes the data and an optional `Samples` warm-start from `RejectionSampler.run()`,
builds a numpyro model automatically from the component model's `numpyro_model()`
method, draws one starting position per chain from the rejection posterior (if
provided), runs MCMC, and returns a new `Samples` object. Its arrays live on
a single device even when chains run in parallel across devices (numpyro returns
those sharded per chain), because every eager use of a sharded array is a
multi-device dispatch. They sit uncommitted on the default device, so they can
seed another parallel run.

```python
mcmc_sampler = NumpyroSampler(prior, model)
mcmc_samples = mcmc_sampler.run(
    data,
    init_samples=rej_samples.wrap_angles(),
    key=jax.random.key(42),
    num_warmup=500,
    num_samples=1000,
    num_chains=4,
)
```

Warm-start samples may come from a fit of one component of a `JointModel` (e.g. the
astrometry alone). When `samples.model_type` names the class of exactly one
component, that component's own nonlinear names are moved onto whichever joint site
exists, bare or component-qualified (`jitter` -> `astrom.jitter`, and `cos_i` ->
`astrom.cos_i` when the joint prior is keyed that way), as explicit linear parameters
already are (`parallax` -> `astrom.parallax`). Shared orbital names need no mapping. `run` needs a
value for every sampled site; `optimize` starts missing ones from a uniform draw
in unconstrained space, as numpyro's default initialization does.

A nonlinear site draws its value in its prior's unit, so each warm-start value is
converted to that unit first: an `arg_peri` stored in `deg` starts a chain at the same
angle under a prior in `rad`. A value without a unit, or one whose prior has none, is
used as it is. Explicit linear values are converted when their prior is a `QD`;
otherwise they are read in the sample's own unit, which must be the data's unit, as it
is in rejection output.

The default angle and `phase_peri` priors are `PeriodicUniform`, whose sites NUTS
samples as a point in the plane, so chains cross `0 = 2π` freely. A warm-start value
enters at radius `√(2·regularized)` (§`PeriodicUniform`). A well-constrained periodic
site is a narrow streak along the radius in that plane, diagonal unless the angle is a
multiple of `π/2`, and a diagonal mass matrix cannot adapt to it. When the kernel is
`HMC` or `NUTS` (or a subclass) and `kernel_kwargs` holds no `dense_mass`, `run`
therefore passes `dense_mass=[(site,), ...]`: one dense block per periodic site, every
other site diagonal. It adds no blocks when there is an `inverse_mass_matrix` in
`kernel_kwargs`, because its layout would contradict them. A `PeriodicUniform(lows, highs).to_event(n)` site, whose support
wraps the interval in `independent`, is one periodic site and gets one block. The sites
come from the same seeded trace of the numpyro model that selects the init sites
(below), so joint and component-qualified names are those numpyro uses. A `dense_mass`
the caller passes is used unchanged.

Under the sign-free default amplitude priors (§Why the default amplitude priors are
sign-free), rejection output holds each orbit together with its `K → −K` twin. NUTS
cannot cross between the twins. Chains started in different twins therefore report bad
r_hat and ESS on the angles, even when each chain mixes well on its own. When the chain
starting points carry both signs of the first `rv_semiamp` key, or of the first
`semi_major_axis` key (which also catches the `lon_asc_node + π` twin of an untied joint
fit), `run` raises a `UserWarning`. It leaves the starting points as given.
`init_samples=rej_samples.wrap_angles()` starts every chain with non-negative amplitudes.
`wrap_angles` puts the angles it shifts in `[0, 2π)`, the range of the default angle
priors, so a prior on another interval needs its own wrap. A single chain never triggers the warning, and neither does a
sign-constrained prior (e.g. signed SB2). Astrometry-only fits keep the separate
`(ω + π, Ω + π)` mirror, which no amplitude sign identifies (see
`with_astrometric_mirror`).

Both sampler classes own marginalization policy. Set
`marginalized_names=(...)` on `RejectionSampler` or `NumpyroSampler` to request
an explicit subset of linear parameters to marginalize. Names whose priors the
marginalization genuinely cannot handle (`dist.Uniform`, `dist.Gamma`, …) are
still sampled explicitly even if they appear in that tuple; truncated and
mixture Gaussians are *not* in that category and are honoured. Pass
`verbose=True` to be warned when a name is dropped.

`NumpyroSampler.run` also accepts `return_logprobs` (default `False`). When
`True` the returned `Samples` carries `ln_likelihood` (the marginal
log-likelihood, re-evaluated via `model.log_prob` over the posterior draws) and
`ln_prior` (the summed nonlinear-prior log-density). This requires
`marginalized=True` and no `extra_model`; other configurations raise
`NotImplementedError`.

`run` passes three things through to numpyro:

- `progress_bar` (default `True`) goes to `numpyro.infer.MCMC`.
- `kernel_kwargs` goes to the kernel constructor:
  `kernel(numpyro_model, **kernel_kwargs)` (e.g. `{"target_accept_prob": 0.9}`, or a
  dense mass matrix from §`NumpyroSampler.inverse_mass_matrix`).
- `mcmc_kwargs` goes to `numpyro.infer.MCMC` (e.g. `thinning`, `progress_rate`). A
  key that duplicates a `run` argument (`num_chains`, `progress_bar`, ...) raises
  `TypeError`. `postprocess_fn` is passed on as-is, but harv's conversion assumes
  `get_samples()` returns the model's own sites.

Nothing is passed to `MCMC.run`: harv sets `init_params` itself, and
`extra_fields` would be dropped, because only `get_samples()` is read.
`init_params` holds a value for each of the model's unobserved sample sites and
nothing else: numpyro treats every init key as a coordinate, and a key with no
site (a marginalized linear parameter, or one `extra_model` fixes) would be a flat
dimension that sends every NUTS tree to its maximum depth. A key in
`extra_init_params` that names no sample site raises `ValueError`.

Two model variants are supported via `marginalized`:

- `marginalized=True` (default): MCMC explores nonlinear subspace only; Gaussian
  linear params are analytically marginalized inside the likelihood, then
  conditionally sampled afterward to populate the returned `Samples`.
- `marginalized=False`: MCMC samples all parameters jointly (nonlinear + linear).

A model with no sample site at all (a null model without jitter, §Null models, or one
whose unmarginalized parameters are all fixed, linear ones included) raises `ValueError`
from `run`, `optimize` and `inverse_mass_matrix`, whether or not it is marginalized. If a
linear parameter is free, `RejectionSampler` is exact there.

### `NumpyroSampler.optimize(samples, data, *, key, max_passes=10, tol=1e-4) -> Samples`

Refines each input sample to the local posterior MAP with BFGS
(`jax.scipy.optimize.minimize`). Each sample in *samples* is a warm start for an
independent run that maximises `log_prior + marginal_log_likelihood` at the
constrained parameter values. BFGS steps in numpyro's unconstrained coordinates,
but the objective carries no Jacobian term (it is not numpyro's
`potential_energy`), so the optimum is the MAP in the prior's own coordinates.

The samples are optimized together. Their unconstrained starting points are
stacked into one array and the solver runs under `jax.jit(jax.vmap(...))`, so it
compiles once per call whatever the number of samples. Because BFGS often quits
early when its line search fails, each sample restarts BFGS up to `max_passes`
times from the previous result and stops when the loss change falls below `tol`.
It keeps the lowest-loss point, counting the warm start itself, so it never
returns a point worse than its warm start. After a failed line search, jax's BFGS
can return a point whose loss is not the one it reports (e.g. a jitter so large that
its square overflows), so each pass is scored by re-evaluating the loss at the point
it returned. A pass that ends at a NaN or no lower loss never replaces the best
point; instead the best point takes one downhill gradient step (the best of 20
halving steps, the longest at most 1), because a restart from the same place would
fail the same way. The first pass
is compared against an infinite loss, so `max_passes=1` never converges. A
sample that never meets `tol` gets a `UserWarning`, only when `verbose=True`.

Sites the samples lack (e.g. `rv.jitter` when an astrometry-only fit starts a
joint model) start from a uniform draw on (-2, 2) in unconstrained space, as
numpyro's `init_to_uniform` does, drawn per sample from *key*. As numpyro's
`find_valid_initial_params` does, a sample whose starting log density is not
finite redraws those sites, up to 100 times. A sample whose starting log density
is still not finite raises a `ValueError` that names it and says whether its own
values are non-finite, every draw of the missing sites failed, or (with nothing
missing) the warm start lies where a prior or the likelihood is undefined.

Unlike `run`, `optimize` does not warn when the samples carry both signs of an
amplitude: each sample is refined on its own, and mixed twins are its expected
input (e.g. `with_astrometric_mirror`).

Linear parameters at the returned MAP are taken as the conditional posterior
**mean** (equal to the conditional MAP since the conditional is Gaussian), not
a random draw. This matters when the conditional posterior is highly correlated
(e.g. Thiele-Innes constants with sub-orbit data coverage), where a draw can be
many sigma from the mean along degenerate directions and the nonlinear
TI→Campbell conversion would amplify that noise.

The returned `Samples` carries `ln_likelihood` and `ln_prior` re-evaluated at
the optimised points. Particularly useful when `RejectionSampler.run` returns a
single sample inside a posterior mode -- this moves it from a random acceptance
point to the mode peak.

Only the marginalized path is supported (matches `run(marginalized=True)`).
`extra_model` is not supported.

### `NumpyroSampler.inverse_mass_matrix(sample, data, *, max_passes=10, tol=1e-4) -> dict[tuple[str, ...], Array]`

Returns a dense inverse mass matrix for NUTS from the posterior's curvature at its
mode. It is meant for the case `optimize` was built for: rejection sampling returns
one sample, or a few inside one mode, and the mode is narrow or strongly correlated, so
warmup started from numpyro's identity mass matrix spends its steps learning the
mode's scales. Nothing uses it by default; `run` takes it through `kernel_kwargs`:

```python
key_opt, key_run = jax.random.split(key)
best = mcmc_sampler.optimize(rej_samples, data, key=key_opt).map_sample()
inv_mass = mcmc_sampler.inverse_mass_matrix(best, data)
mcmc_samples = mcmc_sampler.run(
    data,
    init_samples=best,
    key=key_run,
    kernel_kwargs={"dense_mass": True, "inverse_mass_matrix": inv_mass},
)
```

Starting from *sample*'s unconstrained values, BFGS minimizes numpyro's
`potential_energy`: the negative log joint in unconstrained coordinates, log-Jacobian
included, which is the density NUTS samples. It uses the restart loop of `optimize`,
with the same `max_passes` and `tol`. The matrix is the inverse Hessian at that
minimum, i.e. the Laplace approximation to NUTS's target. `optimize` cannot supply this
point: it maximizes the posterior without the log-Jacobian, and a site whose best value
lies on the edge of its support (a `HalfNormal` jitter that the errors already explain,
or `e → 0` for a near-circular orbit) ends deep in the exp or logit tail of its
unconstrained coordinate. The curvature there is near zero, and its inverse would give
that coordinate a variance of order `1e4` or more where the posterior's is of order 1.
`optimize`'s output is therefore a good starting point, not a requirement. A run that
does not converge within `max_passes` restarts gets a `UserWarning`, only when
`verbose=True`, as in `optimize`.

The matrix is laid out as numpyro lays out a dense mass matrix: sites sorted by name,
each raveled in turn, so a joint site such as `"sqrte_cosw,sqrte_sinw"` fills two rows,
and a site whose unconstrained shape differs from its constrained one fills as many
rows as it has unconstrained coordinates. The returned dict has a single key, the tuple
of all sorted site names, which is how numpyro keys a dense block. The matrix is
returned exactly symmetric.

The sites are those of `run(marginalized=True)` without `extra_model`, so the matrix
fits only that configuration, and only with `dense_mass=True`. With
`marginalized=False`, with `extra_model`, or with a `dense_mass` that splits the sites
into other blocks, numpyro fails with an `AssertionError` about conflicting site names.
Without `dense_mass`, `run` adds no periodic blocks (§MCMC sampling) and numpyro keeps
only the matrix's diagonal.

Three checks raise a `ValueError`, and eigenvalues are never clipped:

- *sample* is not exactly one unbatched sample (`n_samples == 1` and
  `batch_shape == ()`), or it lacks a sampled site. A missing site is not drawn, as
  `optimize` would draw it, because the curvature at a random value says nothing about
  the mode.
- The Hessian is not finite: the model returns NaN or inf at the point (e.g. a NaN in
  the sample, or an eccentricity at 1). The error says the curvature could not be
  evaluated; refining the sample does not help.
- The symmetrized Hessian is not positive definite: its smallest eigenvalue is not
  above `d · eps · max|λ|` (`d` the dimension, `eps` the float epsilon). BFGS stopped
  at a saddle or on a direction the posterior is flat along, and the error suggests
  starting nearer the mode, e.g. from `optimize`.
  A near-circular orbit under `StandardRV` is the common flat case: at `e ≈ 0` the data
  constrain only the combination of `arg_peri` and `phase_peri`, and their
  `PeriodicUniform` priors (whose transform is rotation-invariant) add no curvature
  along it. Fit such orbits with `SqrtEccRV`, whose `mean_longitude` the data pin.

Only the marginalized model is supported, as for `optimize`.

With numpyro's default `adapt_mass_matrix=True` the matrix is only warmup's starting
value. It sets the initial step size and the metric of the initial fast window (the
first 75 steps for a warmup of 150 or more); at the end of the first slow window numpyro
replaces it with the regularized covariance of that window's draws, exactly as it would
replace an identity start. Pass `"adapt_mass_matrix": False` to keep it for the whole
run. A warmup shorter than 20 steps is a single window, and the mass matrix is never
adapted.

______________________________________________________________________

## `Samples` container (`harv.samplers.samples.Samples`)

Stores the posterior samples returned by `RejectionSampler.run()` or
`NumpyroSampler.run()`.

### Fields

| Field                    | Type                       | Description                                                  |
| ------------------------ | -------------------------- | ------------------------------------------------------------ |
| `nonlinear`              | `dict[str, Q]`             | Nonlinear parameter samples with units                       |
| `linear`                 | `dict[str, Q]`             | Linear parameter samples with units                          |
| `metadata`               | `dict[str, Any]` (static)  | JSON-friendly scalars only — see invariant below             |
| `linear_extension_names` | `tuple[str, ...]` (static) | Linear extension param names (offsets, trends, etc.)         |
| `model_type`              | `str` (static)             | Model class name (e.g. `"RVModel"`, `"AlongScanAstrometryModel"`) |
| `ln_likelihood`          | `jax.Array \| None`        | Per-sample marginal log-likelihood (see `return_logprobs`)   |
| `ln_prior`               | `jax.Array \| None`        | Per-sample nonlinear-prior log-density (see `return_logprobs`) |

`ln_likelihood` and `ln_prior` are optional pytree leaves: they are `None`
unless the sampler was run with `return_logprobs=True`. They are carried
through slicing, `wrap_angles`, and `convert_parameterization`, and persisted
by `to_hdf5` / `from_hdf5`.

#### `metadata` invariant

`metadata` is an `eqx.field(static=True)` dict, so its contents are *not*
pytree leaves -- they participate in JIT-cache identity. To keep this
well-defined, the dict must contain only JSON-friendly scalars
(`int` / `float` / `str` / `bool`); a JAX array (including a `unxt.Q`, which
wraps one) placed in a static field triggers equinox's
"A JAX array is being set as static!" warning and breaks the invariant.

Quantity-valued entries are stored in **split form**: the value goes under
`<name>` (as a `float` / `int`) and the unit string under `<name>_unit`.
One convention applies in-memory and on disk -- the samplers produce this
shape, `to_hdf5` writes the dict entries one-for-one as HDF5 attrs, and
`from_hdf5` loads them back the same way. Keys harv writes itself:

- `time_ref` (`float`) + `time_ref_unit` (`str`) -- the reference epoch in the
  source data's time unit.
- `num_chains` (`int`) -- written by `NumpyroSampler.run()`.
- `ln_Z_int`, `ln_Z_int_mcse`, `ln_Z_int_ess`, `max_ln_likelihood` (`float`)
  and `n_prior_samples` (`int`) -- written by `RejectionSampler` when
  `return_evidence_stats=True` or `top_k` is set. See §`run` method.
  `n_prior_samples` alone is also written when `n_requested_samples` is set
  (§Iterative rejection).
- `weight_captured` (`float`) -- written by `RejectionSampler` when `top_k` is
  set. See §Top-K selection.

For Q-aware reads, use `samples.meta` -- a `collections.abc.Mapping` view
that reassembles `<name>` + `<name>_unit` pairs into `Q` instances on the
fly and hides the `_unit` companions from iteration:

```python
samples.meta["time_ref"]  # Q(0.0, "day")
samples.meta["num_chains"]  # 1 (no _unit companion -> bare value)
list(samples.meta)  # ["time_ref", "num_chains"] (no "time_ref_unit")
```

Drop down to `samples.metadata` for raw dict access (e.g. when you need
to construct a new `Samples` with the same metadata).

### Dict-style and index access

`samples["key"]` dispatches to appropriate unit restoration:

- Nonlinear params (`"period"`, `"eccentricity"`, `"phase_peri"`, etc.) → `Q`
  with units
- Linear params (`"rv_semiamp"`, `"v_sys"`, `"ra0"`, etc.) → `Q` with units
- Derived keys, each listed by `keys()` only when it can be computed: its inputs
  exist under bare names, with no namespaced copies (so joint samples get them
  when those inputs are shared or don't collide):
  - `"log10_period"` → dimensionless array (`log10(period in data time units)`;
    absent for joint samples with per-component periods)
  - `"time_peri"` → `Q` (derived from `phase_peri * period + time_ref`; see
    §`phase_peri` vs `time_peri` for `SqrtEccRV` samples)
  - `"inclination"` → `Q` in radians (`arccos(cos_i)`, with `cos_i` from the
    Thiele-Innes constants when the samples carry those instead)
  - `"binary_mass_function"` → `Q` in `Msun` (present only for samples carrying
    `period`, `eccentricity` and an RV amplitude, `rv_semiamp` or `ThieleInnesRV`'s
    `(rv_kcosw, rv_ksinw)`, so not for `SqrtEccRV`)
  - `"semi_major_axis_AU"` → `Q` in `AU` (present only for samples carrying
    `parallax` and an angular orbit size: `semi_major_axis`, the four `ti_*`
    constants or the four `ti_z_*` amplitudes)
  - Each of the above for every extra companion, with its suffix (`"time_peri_b"`,
    `"inclination_b"`, `"semi_major_axis_AU_b"`, ...): `samples["<key>_b"]` is
    `samples.companion("b")["<key>"]`. A stored column with a derived name belongs to its
    own orbit: `companion("b")` renames `time_peri_b` to `time_peri`, and drops a bare
    `time_peri`
  - `"weight"` → dimensionless array; equivalent to the `weight` property
    below. Deliberately **not** listed by `keys()`, since `keys()` enumerates
    model parameters and drives the default axes of `plot_corner` / `to_arviz`
    and the all-key form of `median()`.

Integer, slice, or array keys return a new `Samples` with all parameter arrays
sliced along the *leading* axis:

```python
samples[0]  # first sample — returns Samples with shape (1,) arrays
samples[:100]  # first 100 samples
samples[mask]  # boolean mask
```

Integer keys are promoted to length-1 slices so all arrays remain at least 1-d.
Static fields (`model_type`, `metadata`, `linear_extension_names`) are passed
through unchanged.

### Extra parameter columns

`Samples.nonlinear` may carry **extra dimensionless columns** beyond the
parameters declared by the model — per-sample derived quantities attached by
tools or user code (e.g. Jacobian factors for population reweighting). Extra
columns behave exactly like parameters: they flow through indexing/slicing,
`pad_and_stack_samples`, and `to_hdf5` / `from_hdf5` unchanged. When stacking,
every input must carry the same key set, so attach extra columns to *every*
per-source `Samples` before stacking.

Reserved extra-column names:

- `ln_interim_period_prior` — the per-sample interim period prior log-density
  (per unit natural-log period), written by
  `harv.periodogram.attach_interim_period_prior` (see "Periodogram and interim
  period priors"). The key is exported as
  `harv.periodogram.LN_INTERIM_PERIOD_PRIOR_KEY`.

Parameter arrays may carry one or more leading batch dimensions -- for example
`(N_stars, K_max)` after [`pad_and_stack_samples`](#stacking-per-entity-samples).
In that case, integer / slice / array indexing slices the leading axis (the
batch axis), and `n_samples` is the trailing-axis length (samples per entity);
the leading shape is exposed via `batch_shape`.

### Stacking per-entity Samples

`harv.samplers.pad_and_stack_samples(samples_list, *, pad_value=float('nan')) -> tuple[Samples, jax.Array]`
combines a sequence of per-entity `Samples` (each with 1-D parameter arrays of
possibly differing length) into one batched `Samples` of shape `(N, K_max)`
plus a `(N, K_max)` boolean mask that is `True` at non-padded positions. All
inputs must share `model_type`, `linear_extension_names`, and the set of
nonlinear / linear keys with matching units per key (mismatches raise
`ValueError`). `ln_likelihood` and `ln_prior` are stacked iff every input
carries them, with `-inf` as the log-space padding sentinel; otherwise the
stacked `Samples` has `None` for those fields. `metadata` is inherited from
the first entry.

### Methods

- `keys() -> list[str]` — nonlinear + linear + derived parameter names
- `component(name) -> Samples` — the samples of one component of a joint model
  (e.g. one star of an SB2): that component's `"<name>.<param>"` parameters under
  their bare names, plus the shared (unprefixed) parameters; other components'
  parameters are dropped. `ln_likelihood`, `ln_prior`, and `metadata` are the
  joint model's, unchanged, and `model_type` becomes `"<model_type>.<name>"`.
  Raises `KeyError` if no parameter belongs to `name`.
- `companion_names -> tuple[str, ...]` — names of the extra companions
  (§`KeplerianCompanion`) in the samples, e.g. `("b",)`; `()` for one orbit. Read from
  the parameter names (a `period_<name>` with its `phase_peri_<name>`), so it also
  works for samples read from a file.
- `companion(name) -> Samples` — the samples of one extra companion, as if it were
  the only one: its orbit parameters under their bare names (`period_b` → `period`,
  `ti_A_b` → `ti_A`), the source's own parameters (`parallax`, `v_sys`, ...) and
  extension parameters unchanged, and the orbit parameters of the model's own orbit
  and of every other companion dropped (`ln_interim_period_prior` too: it belongs to
  the model's `period`). Every method that reads one orbit then works on it:
  `convert_parameterization`, `thiele_innes_to_campbell`, `companion_mass`,
  `phase_coverage`, ... `ln_likelihood`, `ln_prior` and `metadata` are the full
  model's, and `model_type` becomes `"<model_type>.<name>"`, as in `component`. In
  joint samples the suffix is stripped after any `"<component>."` prefix, so
  `companion` and `component` combine in either order. `KeyError` if there is no such
  companion. It is for derived quantities: `chi2` needs the full samples and model.
- `n_samples -> int` — number of samples per batch entry (trailing-axis
  length; equals total samples for a flat 1-D `Samples`). Read from the linear
  parameters when there are no nonlinear ones (a null model), and `0` when
  there are neither
- `batch_shape -> tuple[int, ...]` — leading batch dimensions
  (empty tuple for a flat `Samples`; e.g. `(N_stars,)` after
  `pad_and_stack_samples`)
- `median(param=None)` — median of one parameter, or of all of them
- `percentile(param, percentiles=(16, 50, 84))` — compute percentiles
- `summary(params=None)` — dict of statistics (median, mean, std, p16, p84)
- `wrap_angles() -> Samples` — return a new `Samples` enforcing the convention
  `K >= 0`, `a >= 0`. Applied in two steps: (1) negative `rv_semiamp` is flipped
  by shifting `arg_peri` by `pi`, which flips *both* `rv_semiamp` and
  `semi_major_axis`; (2) any `semi_major_axis` still negative afterward is
  flipped by shifting `lon_asc_node` by `pi`, which flips `semi_major_axis`
  alone (`lon_asc_node` does not enter the RV model). Both shifted angles are
  wrapped to `[0, 2*pi)`. A single `arg_peri` shift cannot make both `K` and `a`
  positive when their signs disagree, so the `lon_asc_node` shift is required.
  The orbit predicted by the wrapped sample is identical to the original.

  `SqrtEccRV` samples have no `arg_peri`. There the same `ω → ω + π` twin is applied
  where `rv_semiamp < 0`: negate `rv_semiamp`, `sqrte_cosw` and `sqrte_sinw`, and
  shift `mean_longitude` by `π` (in its stored angular unit, wrapped to one turn).
  `phase_peri` is unchanged.

  No-op when neither `arg_peri` nor all three `SqrtEccRV` angles are present, or when
  no entries are negative. Each extra companion's orbit (`rv_semiamp_b`, `arg_peri_b`,
  ...) is wrapped the same way, on its own.

  For SB2 samples the `rv_semiamp` keys are component-namespaced and *all* of
  them flip together with the single shared `arg_peri` shift, which is the
  correct SB2 canonicalization: `(K_1 < 0, K_2 > 0)` maps onto
  `(K_1 > 0, K_2 < 0)`. It is triggered by the *first* `rv_semiamp` key, so under
  `default_sb2_prior(signed_semiamp=True)` — where that key is constrained
  positive — it is a no-op. It cannot repair a genuine same-sign sample, since it
  flips both semi-amplitudes at once; only the sign prior excludes that region.
  See §Signed semi-amplitudes.
- `with_astrometric_mirror() -> Samples` — return `2 * n_samples` samples: each
  sample followed by a copy with `arg_peri` and `lon_asc_node` both shifted by `pi`
  (wrapped to `[0, 2*pi)`) and any `rv_semiamp` negated. Astrometry alone cannot tell
  an orbit from this mirror (the Thiele-Innes constants are unchanged), and with
  `rv_semiamp` negated it is an exact symmetry of every untied model; a tied
  RV + astrometry model (§Tied linear parameters) is what tells them apart.
  `wrap_angles` cannot: without `rv_semiamp` both mirrors already satisfy `a >= 0`,
  and with it, applying `wrap_angles` to the mirrors maps them back onto the
  originals (so do not wrap candidates before evaluating them). `ln_likelihood` /
  `ln_prior` are dropped. Angles may be stored in any angular unit; mirrors are
  interleaved along the last (sample) axis, so batched `Samples` work and a padding
  mask doubles with `np.repeat(mask, 2, axis=-1)`. Every extra companion with both
  angles has a mirror of its own, so with `k` such orbits in all there are
  `2^k * n_samples` samples, one per combination. `ValueError` if no orbit has both
  angles, or one has several of either.
- `convert_parameterization(source=..., target=...) -> Samples` — convert the stored
  parameter values between supported single-component RV or Gaia parameterizations.
  Extra non-base parameters are preserved unchanged; unsupported families or
  namespaced sample dicts raise a clear error.
- `thiele_innes_to_campbell() -> Samples` — convenience wrapper for the Gaia
  `ThieleInnesAstrometry -> StandardAstrometry` conversion.
- `to_arviz(params=None)` -- export to `arviz.InferenceData`
- `to_columns() -> SampleColumns` / `Samples.from_columns(columns)` -- flat
  NumPy columns plus structure; see "`to_columns` / `from_columns`" below
- `to_hdf5(filename)` / `from_hdf5(filename)` -- HDF5 persistence, built on
  `to_columns`; see "`to_hdf5` / `from_hdf5`" below
- `plot_corner(params=None, truths=None, **kwargs)` — corner plot via arviz
- `ln_posterior -> jax.Array` — per-sample log-posterior (`ln_prior +
  ln_likelihood`); raises `ValueError` if either was not stored
- `weight -> jax.Array` — per-sample importance weight,
  `exp(ln_likelihood - logsumexp(ln L))`, normalized over the **full** prior
  library. Reconstructed rather than stored: the normalization is
  `ln_Z_int + ln(n_prior_samples)`, both from the evidence metadata that `top_k`
  / `return_evidence_stats=True` writes. Because the normalization spans the
  whole library, `weight.sum()` is the posterior mass these samples capture and
  is **less than 1** whenever samples were truncated, so expectations need
  `w / w.sum()`. Raises `ValueError` if `ln_likelihood` or the evidence metadata
  is missing, or if the `Samples` is batched — `pad_and_stack_samples` inherits
  metadata from the first entry only, so a stacked normalization would be
  silently wrong for the others. Also reachable as `samples["weight"]`.

#### `to_columns` / `from_columns`

The format-neutral mapping between a `Samples` and a table. Every persistence
format is built on it (`to_hdf5` here; Parquet results in `harv-hq`), so the
structure of a `Samples` is defined in one place and no writer reassembles one
by hand.

```python
@final
@dataclass(frozen=True)
class SampleColumns:                 # exported from harv.samplers
    columns: dict[str, np.ndarray]
    units: dict[str, str]
    nonlinear_names: tuple[str, ...]
    linear_names: tuple[str, ...]
    model_type: str
    linear_extension_names: tuple[str, ...]
    metadata: dict[str, int | float | str | bool]

Samples.to_columns() -> SampleColumns
Samples.from_columns(columns: SampleColumns) -> Samples   # classmethod
```

- `columns` holds every nonlinear and linear parameter (including extra
  columns such as `ln_interim_period_prior`), in `nonlinear` then `linear`
  order, plus `ln_likelihood` and `ln_prior` when the `Samples` carries them.
  Arrays are NumPy and keep the full parameter shape: 1-D for a flat
  `Samples`, `(*batch_shape, n_samples)` for a batched one.
- `units` maps every parameter to its unit string (`""` for dimensionless).
  The two log-probability columns are dimensionless and have no entry.
- `metadata` is a copy holding only the JSON-friendly scalars the `metadata`
  invariant allows; anything else is dropped, as `to_hdf5` always has.
- `to_columns` raises `ValueError` if a parameter is named `ln_likelihood` or
  `ln_prior` (reserved for the log-probability columns), or if a name appears
  in both `nonlinear` and `linear`.
- `from_columns` accepts any array-like columns and converts them to JAX
  arrays, converts numpy scalars in `metadata` to Python scalars (file readers
  such as h5py and pyarrow return numpy scalars, which the static field cannot
  hold). A named parameter with no column or no unit raises `KeyError` naming
  it.

`Samples.from_columns(samples.to_columns())` reproduces `samples` exactly:
values, units, parameter order, log-probabilities, `model_type`,
`linear_extension_names`, and `metadata`.

#### `to_hdf5` / `from_hdf5`

`to_hdf5(filename)` writes one `Samples` per file from `to_columns()`:
parameters as datasets under `nonlinear/` and `linear/` with a `unit`
attribute, `ln_likelihood` / `ln_prior` as top-level datasets when present, and
`model_type`, the comma-joined `linear_extension_names`, `n_samples`, and every
`metadata` entry as attributes of `metadata/`. `from_hdf5(filename)` reads that
layout into a `SampleColumns` and returns `Samples.from_columns(...)`. Files
written before the `linear_extension_names` rename, which store it as
`offset_names`, still load. HDF5 iterates datasets in name order, so parameters
come back sorted by name within each group.

#### Sample analysis

Ported from `thejoker.samples_analysis`. Methods that need the observed time
sampling take the `data` object. The time-based methods (`period_unimodal`,
`period_modes`, `max_phase_gap`, `phase_coverage`, `periods_spanned`,
`phase_coverage_per_period`) need only the orbital `period` and the data's
times, so they also accept joint-model samples whose `period` is shared by
every component (as in `JointModel.for_sb2`), with a container (`SystemData`,
`SourceData`) as `data`: they then use every component's observation times and
the container's shared `time_ref`. Joint samples with per-component periods
raise `NotImplementedError`. `map_sample` and `acceptance_diagnostics` work on
any samples. The goodness-of-fit methods below need one component's model and
raise `NotImplementedError` for samples with any namespaced (joint-model)
parameter (use `component(name)` first). The derived-quantity methods read only
the bare parameter names they need, so they work on joint samples whose inputs are
shared or don't collide (e.g. RV + Gaia from `JointModel.for_rv_and_astrometry`, whose
only namespaced parameters are typically the per-component jitters). They raise
`NotImplementedError` when an input they read is namespaced, e.g. an SB2's
`primary.rv_semiamp`.

- `map_sample(return_index=False) -> Samples` — the maximum a posteriori sample
  (highest `ln_posterior`), as a length-1 `Samples`. Requires `return_logprobs`.
  NaN `ln_posterior` values are never selected, so a diverged `optimize` candidate
  cannot become the warm start; `ValueError` if every value is NaN.
- `acceptance_diagnostics(*, min_evidence_ess=MIN_EVIDENCE_ESS) -> dict` —
  whether the rejection run resolved the posterior (see "Interpreting
  acceptance"). Requires `return_evidence_stats`.
- `period_unimodal(data) -> bool` — whether the period samples lie in one mode.
- `period_modes(data, n_clusters=2) -> (bool, Q, ndarray)` — K-means clustering
  of `log(period)` into modes (needs the optional `scikit-learn` dependency).
- `max_phase_gap(data) -> ndarray` — largest circular phase-coverage gap, per
  sample.
- `phase_coverage(data, n_bins=10) -> ndarray` — fraction of phase bins occupied.
- `periods_spanned(data) -> ndarray` — number of periods spanned by the data.
- `phase_coverage_per_period(data) -> ndarray` — max observations within one
  period.

#### Goodness of fit

- `chi2(data, model) -> jax.Array` — per-sample :math:`\chi^2` against the data,
  evaluated from the model prediction; see
  `AbstractComponentModel.chi_squared`. The `model` argument is the
  single-component model used for the fit.
- `reduced_chi2(data, model, *, dof=None) -> jax.Array` — per-sample reduced
  :math:`\chi^2` (`chi2 / dof`). `dof` defaults to `n_obs - n_params`, counting
  every fitted parameter (orbital + linear + extension); pass `dof=` to override.

`chi2` differs from the stored `ln_likelihood`, which is the *marginal*
log-likelihood (linear parameters integrated out) rather than a goodness-of-fit
statistic.

#### Derived physical quantities

These wrap the pure functions in `harv.kepler.masses` (see "Mass functions"). The RV
amplitude is `rv_semiamp` or `hypot(rv_kcosw, rv_ksinw)`; the angular orbit size is
`semi_major_axis` or that of the Thiele-Innes constants, so Thiele-Innes samples need
no conversion first. They read the model's own orbit; for an extra companion use
`samples.companion(name)`.

- `binary_mass_function() -> Q` — RV binary mass function, in `Msun`.
- `semi_major_axis_AU() -> Q` — physical semi-major axis (`AU`) from the angular
  size and parallax (astrometry samples).
- `companion_mass(m_primary, *, sin_i=None) -> Q` — companion mass given the primary
  mass `m_primary`. With several companions each orbit is treated as a two-body orbit,
  so `m_primary` is the mass of everything inside it (the star plus any inner
  companions, which hardly matter for planets). Samples whose astrometric inputs (orbit size, `parallax`,
  `period`) are usable use the unseen-companion astrometric mass function and ignore
  `sin_i`; this includes joint RV + Gaia samples, which carry both. Otherwise RV
  samples use the binary mass function (default `sin_i=1`, i.e. the minimum
  companion mass).
- `minimum_companion_mass(m_primary) -> Q` — convenience for `companion_mass(m_primary, sin_i=1)`.

______________________________________________________________________

## Statistical utilities (`harv.stats`)

Distributions and linear-algebra helpers that are not specific to any one
model. `harv.stats.numpyro_ext` and `harv.stats.linear_op` were **vendored**
from `numpyro-ext` (see "Why `MarginalizedLinear` from numpyro-ext?"). Upstream is
no longer maintained, so harv owns these copies and edits them as needed (e.g. the
support-aware `UnitDisk`); there is nothing to re-sync. They remain exempt from
linting and type checking, as inherited code. `harv.stats.marginalized` is
harv-owned and checked normally: it holds the diagonal-noise fast path
`DiagonalMarginalizedLinear`, and widens both Gaussian integrals to truncated and
mixture priors by *composition*.

### `LogGridDensity`

`harv.stats.LogGridDensity` is a numpyro `Distribution` over `x > 0` whose pdf
is **piecewise-linear in `u = ln x`** on fixed knots `(ln_grid, ln_density)`.
It is the backbone of the periodogram prior builders (see "Prior builders"),
but has nothing periodogram-specific in it:

- `ln_density` is the *unnormalized* log-density w.r.t. `d(ln x)`;
  normalization is trapezoid-exact. Zero density (`-inf` log-density) knots
  are allowed, and `arg_constraints` admits them (`less_than(inf)`, not
  `real_vector`, which rejects every non-finite value) so the class validates
  under `numpyro.enable_validation()`.
- `log_prob(x)` is the density **per unit x** (same convention as
  `dist.LogUniform`); `ln_prob_ln(x) = log_prob(x) + ln x` is the density per
  unit `ln x` and is invariant under a change of x's unit.
- `cdf` / `icdf` are closed-form per segment (piecewise-quadratic CDF;
  "citardauq" quadratic inversion, stable as the slope → 0); `sample` is
  inverse-CDF. All operations are shape-static and jit/vmap-safe; instances
  with equal knot counts share a pytree structure.
- `support` is `constraints.interval(exp(ln_grid[0]), exp(ln_grid[-1]))`, so
  `biject_to` and hence `NumpyroSampler` MCMC continuation work. Caveat: the
  gradient of `log_prob` is discontinuous at the knots (acceptable for NUTS
  in practice).
- The edge knots must survive a round trip through `exp`/`log`, which can land
  an ulp outside the domain. `support` and `log_prob` apply the **same**
  tolerance, derived from `jnp.finfo(dtype).eps` rather than hard-coded, so
  they never disagree about an edge value — a period sitting exactly on the
  domain edge would otherwise pass `log_prob` and still be rejected by
  `biject_to(support)` under NUTS.

Wrapped in a `QD` (e.g. `QD(LogGridDensity(...), "day")`) it is a **drop-in
period prior**: pass it via the `period=` override of any `default_prior(...)`
or set `nonlinear_priors["period"]` directly. **No sampler changes are
involved anywhere in this feature.**

### `UnitDisk`

`harv.stats.UnitDisk` re-exports `numpyro_ext.UnitDisk`: uniform on the
unit disk, `event_shape=(2,)`, `log_prob = -log(π)` inside the closed disk and `-inf`
outside it (so stale samples from a wider prior get `ln_prior = -inf`), with a registered
`biject_to(unit_disk)` so NUTS can sample it. On `(sqrte_cosw, sqrte_sinw)` it
implies a uniform `e`.

### `PeriodicUniform`

`harv.stats.PeriodicUniform(low, high, *, regularized=10.0)` is a uniform distribution
on `[low, high)` for a periodic parameter, whose two ends are the same point. It is the
default prior on every angle (`arg_peri`, `lon_asc_node`, `mean_longitude`, as
`QD(PeriodicUniform(0, 2π), "rad")`) and on `phase_peri` (`PeriodicUniform(0, 1)`).
`low` and `high` must be finite with `high > low` elementwise, and `regularized`
positive and finite; the constructor raises `ValueError` otherwise, whatever
`validate_args` says. Bounds are checked only when concrete, so the distribution can
still be built under `jit`.

Its `sample` makes the same `jax.random.uniform` call as `dist.Uniform(low, high)`, so
a rejection run gives bit-identical output under either prior. Its `log_prob` is
`-log(high - low)`, broadcast to the input's shape, as for `Uniform`, so `ln_prior`
is unchanged too. The two differ only in their `support`, and so only under NUTS and
`optimize`.

The support is the closed interval `[low, high]`, carrying `regularized`, and
`biject_to` maps it to `PeriodicTransform`. NUTS then samples the parameter through a
point `x` in the plane, with `r = |x|`:

- forward: `y = low + (high − low) · (atan2(x₀, x₁) mod 2π) / 2π`, with a `y` that
  rounds to `high` returned as `low`, so every value lies in `[low, high)`
- inverse: `x = √(2·regularized) · (sin φ, cos φ)`, with `φ = 2π (y − low) / (high − low)`
- `log|J| = regularized · log r² − r²/2 + log((high − low) / 2π)`

The map is not a bijection: the radius is an extra dimension that the model never sees.
The `log|J|` term gives it a proper density, `∝ r^(2·regularized + 1) exp(−r²/2)`
after integrating over the angle, so NUTS samples it alongside `y`, and `y` stays
uniform. The `r^(2·regularized)` factor keeps chains away from the origin, where a
small step in `x` turns the angle a long way. The inverse puts a warm start at `r² = 2·regularized`, where the
unconstrained density peaks along each ray, so a chain (or `optimize`'s `AutoDelta`)
begins at the radial mode. Such a site holds two numbers per chain in unconstrained
space. `forward_shape` / `inverse_shape` declare the extra axis to numpyro, and the
warm-start unconstraining (§Joint nonlinear priors) carries it.

When the data pin the parameter to a width `σ`, the site is a narrow streak along the
radius, about `√(2·regularized)·σ` wide and `0.7` long, pointing in the direction of
the angle, so a diagonal mass matrix fits it badly. `NumpyroSampler.run` gives each
periodic site its own dense mass block (§MCMC sampling). On high-S/N `StandardRV` fits
(`ω = π/4`, `e = 0.3`, `σ_ω` from 0.009 to 0.0005), NUTS with the blocks took 20 to 39
leapfrog steps per draw against 15 to 18 under `Uniform` priors, at 0.7 to 1.3 times
their ESS per gradient; with a diagonal mass matrix it took 160 to 715.

A chain therefore moves through `0 = 2π` as it does through any other angle, and a
posterior pinned at `ω ≈ 0` is sampled as one mode, where a hard-edged `Uniform`
truncates it at the edge the chain starts on. The transform is the only place the ends
are joined. A value outside `[low, high]` is not wrapped into it, so a warm start there
still raises `ValueError` in both `run` and `optimize`; `wrap_angles`, the sample
conversions and `campbell_from_thiele_innes` all return angles in `[0, 2π)`, the
default interval. Overriding an angle prior with a plain `Uniform` brings the edges
back.

A posterior near the wall comes back split between values just above `low` and just
below `high`, so a plain mean, median or percentile of the raw values (and r_hat or ESS
on them) is misleading; `docs/sharp-bits.md` says how to handle it.

### Eccentricity disks

`harv.stats.eccentricity` holds the two 1-D eccentricity priors and, for each, a
distribution over `(√e cos ω, √e sin ω)` with `omega ~ Uniform(-π, π)`:

| 1-D prior | disk | |
| --- | --- | --- |
| `HALF_NORMAL_ECC = TruncatedNormal(0, 0.5, low=0, high=1)` | `harv.stats.HalfNormalDisk` | the default of every `default_prior` |
| `KIPPING_2013_ECC = Beta(0.867, 3.03)` (Kipping 2013) | `harv.stats.KippingDisk` | opt-in; thejoker's default |

The default serves exoplanets, binaries and compact objects alike. Its mode is at
`e = 0`, where tides leave many short-period orbits, and it falls monotonically to 13.5%
of that density at `e = 1`. It still puts 12% of its mass above `e = 0.7`, where Kipping
puts 2% (Gaia BH3 has `e ≈ 0.73`), and 17% below `e = 0.1`. It is also much cheaper to
sample than the Beta (inverse CDF, no gamma rejection loop). To reproduce thejoker's prior,
pass `eccentricity=dist.Beta(0.867, 3.03)`, or `**joint(("sqrte_cosw", "sqrte_sinw"),
KippingDisk())` under `SqrtEccRV`.

Both disks share `AbstractEccentricityDisk`, whose abstract property `ecc_prior` each
final subclass sets as a class attribute; the base cannot be instantiated. (numpyro's
`DistributionMeta` conflicts with `ABCMeta`, so the base uses a private metaclass that
combines the two.) `event_shape=(2,)`, no parameters, and `support = unit_disk`, so
they reuse `UnitDisk`'s bijector under NUTS. The density is
`log_prob = ecc_prior.log_prob(e) - log(π)` with `e = x² + y²`, for `e < 1`, and `-inf`
outside the open disk. Integer inputs are promoted to float. `e` is clamped to
`[tiny, 1 − eps]` of its dtype so the origin gives a finite value and gradient (the
Kipping density diverges there). `HalfNormalDisk` is the default joint prior on
`("sqrte_cosw", "sqrte_sinw")` in `SqrtEccRV.default_prior`.

### Diagonal-noise marginalization (`DiagonalMarginalizedLinear`)

`harv.stats.marginalized.DiagonalMarginalizedLinear` is the same Gaussian integral
as the vendored `MarginalizedLinear` -- `y = X beta + eps` with
`beta ~ N(mu, diag(s^2))` and `eps ~ N(m, diag(v))` -- with the same `log_prob(y)`
and `conditional(y)` (a `MultivariateNormal` with `precision_matrix = Lambda`),
specialized to diagonal noise. `build_marginalized` picks it whenever the noise is
an unbatched `dist.Normal` (every model without a GP) and the design matrix is a
single `(n, k)` with `k <= 8`; a full noise covariance (a GP) keeps the vendored
class, and so does `k > 8`, where the per-pair sums no longer beat the vendored
matmul under `vmap` and compile slower. It is the rejection sampler's
marginalization hot path.

Every length-`n` quantity is a sufficient statistic computed as its own reduction:
each entry of `G = X^T W X` (`W = diag(1/v)`) is one column-pair sum, and so are
`b0 = X^T W (y - m)` and `(y - m)^T W (y - m)`. With `Lambda = G + diag(1/s^2)` and
`rb = b0 - G mu`,

```
ln p(y) = -1/2 [ (y-m)^T W (y-m) - 2 mu.b0 + mu^T G mu - rb^T Lambda^-1 rb
                 + ln|Lambda| + sum ln s^2 + sum ln v + n ln 2 pi ]
conditional mean = Lambda^-1 (mu / s^2 + b0)
```

Each reduction reads only `y - m` and single columns of `X`, and no `(n, k, k)`
array appears in the graph, so under the sampler's `vmap` XLA fuses every sum into
the producer of `X`. (The residual form `y - m - X mu` mixes all `k` columns per
element, and XLA then stops fusing.) Only the primal is built this way: `G` and
`(b0, yy)` each carry a `jax.custom_jvp` whose rule is written with matmuls, so
gradients and `jax.hessian` (the NUTS mass matrix) cost what the vendored class's
do. With a zero prior mean (the default) it agrees with the vendored class to
round-off. A nonzero mean adds round-off of about `eps * mu^T G mu`, which grows as
`n (|mu| / sigma)^2`: a `v_sys` prior mean of 3e4 m/s with 0.5 m/s errors and
`n = 100` gives ~1e-4 nats, still far below what a sampler resolves.

`prior_loc` / `prior_scale` may be `(k,)` or `(C, k)`: a leading mixture axis
shares `G` and `b0` across components, and `log_prob` then returns `(C,)`. Like the
vendored class it exposes `conditional_precision_matrix` and its lower Cholesky
factor `conditional_inv_tril`, which is all `GeneralizedMarginalizedLinear` reads
from its inner integral. Batch the design matrix with `jax.vmap`; a batched one
raises `ValueError`, as does a `noise_var` or `value` whose length is not `n`, or a
prior whose trailing axis is not `k`. An integer design matrix or `value` is promoted
to float. `docs/math-notes/diagonal-marginalization.md` derives all of this.

### Support-constrained and mixture linear priors (`harv.stats.marginalized`)

The Gaussian integral -- `DiagonalMarginalizedLinear` for diagonal noise, the
vendored `MarginalizedLinear` for a full noise covariance -- integrates the linear
parameters out under a *Gaussian* prior. `harv.stats.marginalized` widens that to
two further families without touching either class:

- a **support-constrained** (truncated) Gaussian -- `parallax > 0`, or the signed
  SB2 semi-amplitudes `K_1 > 0`, `K_2 < 0`;
- a **mixture** of Gaussians sharing one support.

`HalfNormal(s)` is not a special case: it *is* `TruncatedNormal(0, s, low=0)`,
and the generic form costs no more to implement than the one-sided one.

#### The correction

For a prior restricted to a box `S`,

```
ln p(y) = ln p_untrunc(y) + ln Z_post - ln Z_prior
Z_prior = integral over S of N(beta | mu, diag(s^2))     # the prior
Z_post  = integral over S of N(beta | beta_hat, Sigma)   # the conditional posterior
```

with `beta_hat` the conditional mean and `Sigma = Lambda^-1`,
`Lambda = diag(1/s^2) + X^T C^-1 X` (already computed by either Gaussian integral
as `conditional_precision_matrix`, with Cholesky factor `conditional_inv_tril`).

`Z_prior` **factorizes exactly, for any number of constrained parameters**,
because the prior covariance is diagonal. `Z_post` does not: `X^T C^-1 X`
couples the linear parameters, so it is a Gaussian *rectangle probability* over
the constrained sub-block. Hence the dimensional limit:

| constrained params | `Z_post` |
| ------------------ | -------- |
| 0                  | `1`; the plain Gaussian fast path is taken unchanged |
| 1                  | exact, one `log_ndtr` difference on that parameter's marginal |
| 2                  | exact up to quadrature, via a bivariate rectangle probability |
| 3 or more          | `NotImplementedError`, naming the offending parameters |

**Conditional independence is not available as a shortcut.** The coupling is
real and data-dependent. Measured under `StandardRV` at the true period,
`corr(rv_semiamp, v_sys)` in the conditional posterior runs from 0.2 to 0.96
across eccentricities and observation counts -- it does not vanish, because
`(X^T C^-1 X)_{12}` is the inverse-variance-weighted mean of the RV-shape column
and finite irregular sampling gives no reason for that to be zero. For the SB2
pair `corr(K_1, K_2)` (coupled only through the shared `v_sys` column) the size
depends on how well the data constrain the orbit: ~0.001 for 24 precise epochs
over 4.4 periods, where the constraint is also inactive and costs nothing, rising
to ~0.4 on four low-precision epochs inside part of one period -- the
partial-arc regime where a sign prior earns its keep. Coupling and constraint
bite together, which is exactly why `Z_post` must be the real two-dimensional
integral.

#### Numerics

The bivariate rectangle probability uses Plackett's identity written in
`theta = arcsin(rho)` rather than in the correlation, which cancels the
`(1 - t^2)^(-1/2)` singularity and leaves a bounded, smooth integrand that a
fixed 64-node Gauss-Legendre rule resolves for all `|rho| < 1`. The rule is a
module constant, so the whole path is `jit` / `vmap` / `grad` safe.

Four numerical properties are contractual, and each is pinned by tests:

- **Signed sums collapse to `-inf` past the working precision rather than
  returning a value they cannot justify.** Corner-wise inclusion-exclusion
  cancels, and unguarded it returns finite values *far too high* (a true
  `ln P` of -44 reported as -17, measured in float32), which would over-weight a draw the
  truncation is meant to forbid. The guard holds back a margin below `-ln(eps)`,
  because it can only test the computed total -- the quantity the cancellation
  corrupts. In the float64 harv runs in, the error is 7e-14 for `ln P` above -8
  and 4e-11 above -20, any finite result is within 7e-5, and the floor sits near
  `ln P = -32`. The budget is derived from the dtype, so it tightens correctly if
  a caller drops to single precision. Erring to `-inf` under-weights rather than
  over-weights, and only discards weight already below the precision floor.
- **Infinite bounds never enter the arithmetic.** `(-inf - loc) / scale` would
  differentiate to `NaN` via `0 * inf`, and a `jnp.where` on the bound does not
  help because `where` evaluates both branches under `grad`. An unbounded side is
  therefore never *computed*: because the finiteness flags are static, those
  slots are filled with a literal infinity, which is a constant carrying no
  gradient path. `log_ndtr(±inf)` is exact, and the infinite corners of the
  bivariate rectangle are reduced statically before the quadrature sees them.
- **A vanishing correlation is an ordinary point, not a singularity.** `rho` is
  *exactly* zero whenever the two constrained columns are supported on disjoint
  rows with no shared column — two components each carrying their own `v_sys`,
  say — because the `X^T C^-1 X` cross term is then an exact zero. Plackett's
  integral term is therefore carried as a signed *weight* rather than folded
  into the log as `ln|arcsin rho|`, whose derivative is infinite there. Both
  forms give the same value, but the second gives `NaN` gradients at a point a
  joint model reaches routinely.
- **A box far in a tail is tiny, not empty.** The univariate box mass
  `ln[Φ(hi) − Φ(lo)]` is evaluated on the reflected interval `[−hi, −lo]` when
  `lo > 0`, so both bounds sit in the lower tail, where `log_ndtr` is accurate.
  Otherwise a box many σ above the mean would round both `Φ` to 1 and give
  `ln 0 = -inf` (and `NaN` gradients) for a mass that is merely small. A bound
  beyond `10¹⁵⁰` σ is treated as infinite and kept off `log_ndtr`'s derivative,
  so second derivatives stay finite too. An interval with no mass (zero width,
  or both bounds past that range) is `-inf` with a finite gradient, never `NaN`.
- **A degenerate normalizer scores `-inf`, never `+inf` or `NaN`.** `ln Z_prior`
  underflows only for a box absurdly far out (past `10¹⁵⁰` σ, above), and every
  component's `ln Z_post` can collapse at once by the
  guard above.
  Both are reported as `-inf`, and the conditional's component weights and
  truncated mean fall back to finite values whose draws are rejected on their
  log-prob. A `NaN` escaping either would propagate through the rejection
  sampler's `logsumexp` evidence and top-K comparison across the whole batch.

The quadrature constants are held as NumPy arrays, not JAX arrays, so their
dtype is decided where they are *used*. Materializing them at import would pin
them to float32 whenever `import harv` precedes
`jax.config.update("jax_enable_x64", True)`, costing eight orders of magnitude
of accuracy while the cancellation guard still sized its budget from the
float64 operands — see §Core design principles, Double precision.

#### Conditional draws

`conditional(y)` exposes the same `.mean` / `.sample(key)` surface the rest of
harv already calls, and both are **exact** for up to two constrained parameters:

- `.mean` is the truncated mean, obtained by differentiating `ln Z_post` rather
  than from closed-form truncated moments: since
  `grad_m ln Z = Sigma^-1 (E_S[beta] - m)`, the mean is
  `beta_hat + Sigma @ grad_m(ln Z_post)(beta_hat)`. Exact for every
  supported case, including the induced shift of the *unconstrained*
  coordinates, and zero when nothing is truncated.
- `.sample(key)` draws the constrained coordinates first, then the remainder from
  one exact Gaussian conditional. One constrained coordinate is a 1-D truncated
  normal (numpyro's, which reflects around the base location and so stays exact
  tens of sigma into a tail, where a probability-scale inverse CDF piles every
  draw onto the bound); two use the closed-form rectangle CDF inverted by
  fixed-step bisection. The bisection bracket is anchored on the conditional
  mean rather than on the bound: the coordinates are standardized on the mean,
  so a bracket running `[bound, bound + 24]` excludes the entire posterior bulk
  whenever the bound lies further than that below the mean. That is the ordinary
  case for a constraint the data do not fight, and the resulting draws are wrong
  by orders of magnitude. **No Gibbs and no rejection loop** -- both would be
  biased or unbounded exactly where the constraint bites. Measured: in a quadrant holding
  `Z_post ~ 4e-5`, rejection sampling kept 17 of 400,000 draws while the exact
  sampler returned a full set matching the analytic truncated mean.

The cost sits in the right place: `log_prob` runs once per prior draw (~1e7) and
costs one rectangle probability, while `conditional(y).sample` runs only for
*accepted* samples, so the ~40 evaluations bisection needs are immaterial.

#### Mixtures

Mixture components live on the **batch axis** of the inner integral's prior,
which both `DiagonalMarginalizedLinear` and `MarginalizedLinear` support, so a
mixture needs no new linear algebra:
`inner.log_prob(y)` returns one value per component and the answer is a weighted
`logsumexp`. When several parameters carry mixtures the joint prior is the
Cartesian product of their components with product weights, so the component
count is `prod(K_i)` -- static, and multiplicative by construction.

Because every component shares the same support, the indicator factors out of the
mixture sum and the prior normalizer is the **mixture** normalizer
`Z_mix = sum_c w_c Z_prior_c`, subtracted **once**:

```
ln p(y) = logsumexp_c(ln w_c + ln p_untrunc_c(y) + ln Z_post_c)
          - logsumexp_c(ln w_c + ln Z_prior_c)
```

Assembling this from per-component *truncated* log-probs -- each of which has
already divided by its own `Z_prior_c` -- gives a different and wrong answer, and
`Z_prior_c` varies across components even under a shared box, so it does not
cancel. This is the one place a plausible-looking implementation is silently
wrong, and it has a dedicated brute-force test.

#### Scope

- The untruncated case returns the Gaussian integral bare:
  `DiagonalMarginalizedLinear` for diagonal noise and `k <= 8`, the vendored
  `MarginalizedLinear` for a full (GP) covariance or `k > 8`; a truncated or mixture
  prior wraps the same choice (see §Diagonal-noise marginalization).
- Truncated priors work in `JointModel`; bounds ride the same per-slot layout as
  the means and scales. **Mixture linear priors inside a `JointModel` raise
  `NotImplementedError`** -- their components would multiply across the joint
  slot layout.
- Non-marginalized numpyro models (`marginalized=False`) sample a truncated
  prior as its own site, which is how signed SB2 semi-amplitudes work on that
  path, whether the prior is supplied directly or returned by a
  `LinearPriorCallable`. A **mixture** is the one family that is not sampleable
  as a single site and raises `NotImplementedError`; marginalize it instead,
  where mixtures are supported.
- One linear parameter takes one *scalar* prior. A batched `loc`/`scale` raises
  `ValueError` rather than being read as an equal-weight mixture, whose weights
  would not sum to one; a mixture is declared with `dist.MixtureSameFamily`,
  which carries explicit weights.

______________________________________________________________________

## Periodogram and interim period priors (`harv.periodogram`)

The rejection sampler's acceptance rate is dominated by how much prior mass
falls near the data's true period. `harv.periodogram` builds a **per-source
interim period prior** from a periodogram of that source's data: prior mass
concentrates near plausible periods (dramatically higher acceptance at fixed
`n_prior_samples`), while a log-uniform mixture "floor" preserves full period
support so the samplings remain valid for downstream hierarchical inference.

### The Δ log-marginal-likelihood statistic

The periodogram scans **period only**, and owns no likelihood machinery of its
own: it is a thin `jax.vmap` of `model.log_prob(...)` over the period grid,
using the Kepler-free Fourier parameterizations (see "`FourierRV` and
`FourierAstrometry`"), whose amplitudes are all linear and therefore
analytically marginalized by the standard model path.

```
delta_ln_likelihood(f) = ln L(f) − ln L_base
```

- `ln L(f)` = `model.log_prob({"period": 1/f, ...}, data, linear_priors=...)`
  with `FourierX(n_terms=H)`.
- `ln L_base` = the same call with `FourierX(n_terms=0)` — the null model of
  §Null models (RV: the constant offset alone; Gaia: the 5-parameter
  astrometric solution alone). It declares no period and carries no Fourier
  columns, so it is period-independent and evaluated **once** — *unless* one of
  its own linear priors is a `LinearPriorCallable`, which resolves against the
  trial period and so makes the baseline vary across the grid. That case is
  detected and the base model is evaluated on the grid too;
  `PeriodogramResult.ln_likelihood_base` is a scalar in the common case and a
  per-frequency array in that one. The scan always passes the base model the
  trial period and `e = 0`, though it declares neither; only a callable prior
  on a base column reads them.

Δ is therefore a per-frequency log Bayes factor of "base + orbit harmonics" vs.
the base model, **under exactly the priors supplied** by the required `prior`
argument. Because the base columns appear in *both* models, their power cancels
in Δ — for Gaia this is what suppresses scan-law / parallax / proper-motion
*signal* (the base model by itself produces no peaks at one year or at the
scan-law periods). It does **not** remove *aliases*: a real orbit at `f₀`
convolved with the sidelobes `f_s` of the source's astrometric spectral window
(which sit near the scan-law frequencies) still produces peaks at `|f₀ ± f_s|`,
and at moderate S/N an alias can outrank the true period. More harmonics
(`n_terms ≥ 2`, the default) often demote the alias for eccentric orbits but do
not guarantee it. Treat the periodogram as a period-finder for the interim prior,
not a final answer. Its log-uniform floor keeps prior support at the true period,
and the posterior samples then carry both modes with their relative weights. See
Ramirez Delgado et al. (in prep.) for the Gaia DR4 analysis.

`eccentricity = 0` is adopted inside the periodogram: the Fourier trial model
has no eccentricity, but `e = 0` is passed alongside `period` so that
eccentricity-dependent amplitude priors (e.g. `PeriodDependentKPrior`) resolve
through the standard prior machinery. It is ignored by the Fourier design
matrix.

`n_terms` must be at least 1 (`ValueError` otherwise — with no harmonic the
trial model *is* the base model and every Δ would be zero; `n_terms = 0`
remains valid on the parameterization itself). It defaults to 2.

A trial model with fewer than **two observations per linear column** is not
comfortably overdetermined, and `periodogram` emits a `UserWarning` per dataset
when the request falls below that bar. Column counts are derived from the
parameterization and any linear extensions, so extension columns count against
the same budget.

The bar is a convention, and deliberately sits well above the `n_obs = n_cols`
point where the design matrix actually loses rank — a model flagged by it is
usually still overdetermined. It is placed where recovery of the true period
empirically begins to fall off, which tracks the observations-per-column ratio
rather than the absolute column count: on simulated RV data, recovery drops by
roughly 40% as the ratio crosses 2, at 10 epochs (H=2 → H=3) and again at 14
(H=3 → H=4). Below the bar a weakly-constrained trial model fits almost any
trial period, so spurious alias peaks come to dominate and a prior built from
such a periodogram can *hurt* acceptance. The check engages only when the
harmonics could not be reliably estimated anyway; where multi-term genuinely
helps (eccentric orbits with adequate sampling) it does not.

The warning states the ratio it measured rather than calling the model
overfit, since at (say) 7 columns and 10 observations it is not.

**Only profile mode also reduces `n_terms`**, and the asymmetry is the
difference between the two statistics rather than a policy choice:

- **Marginal** (the default): the amplitude prior regularizes, so `M = I + BᵀB`
  is at least the identity and Δ stays finite and well-posed however
  rank-deficient the design matrix is. Nothing distinguishes the point where
  columns outnumber observations, so there is no breakdown point to key a cap
  to. The requested `n_terms` is used unchanged and the warning stands alone.
  Recovery does still degrade smoothly as harmonics are added on sparse data —
  the warning is what says so, and the caller decides.
- **Profile** (`prior=False`): the least-squares solve is unregularized, so once
  the columns outnumber the observations χ² hits zero at every trial period and
  the statistic is *identically flat*, carrying no period information for any
  data. That is a hard failure rather than a degradation, so `n_terms` is
  reduced (floored at 1) to keep the model overdetermined.

`PeriodogramResult.n_terms` reports the effective value used, which equals the
requested value in marginal mode.

**Containers** (`SourceData`, `SystemData`): each dataset's Δ is evaluated on
the shared grid and summed — one periodogram per source; per-dataset Δ are kept
in `PeriodogramResult.per_dataset`. Multiple RV instruments are handled by
passing a `MultiSurveyOffset` extension (offset columns are marginalized in
both models, as with any model).

Other data types raise `NotImplementedError` (2-d absolute/relative astrometry
is future work; see "Planned features").

#### Profile mode (`prior=False`)

Classical periodograms *maximize* over the linear amplitudes instead of
integrating them out. `prior=False` computes that statistic, for comparison
against Lomb-Scargle and kepmodel:

```
ln L_prof = -1/2 r̂ᵀ C⁻¹ r̂ - 1/2 ln|2πC|,  r̂ = y - X β̂  (β̂ the GLS solution)
delta_ln_likelihood(f) = ln L_prof(f) - ln L_prof,base
                       = 1/2 (χ²_base - χ²_trial(f))
```

Evaluated by `AbstractComponentModel._log_prob_profile`, which reuses the same
design matrix and the same (extension-modified) covariance as the marginal path.
`PeriodogramResult.statistic` is `"profile"`; `ln_likelihood_base` is the base
model's profile log-likelihood.

**It is not a limiting case of the marginal statistic.** As the amplitude priors
widen, `Δ_marginal → Δ_profile - (1/2)(d_trial - d_base)·ln Λ → -∞`: the trial
model has more columns than the base, so the Occam factor grows without bound
rather than cancelling. The two statistics are computed by different code paths
because they are different quantities.

Consequences:

- **Δ_profile ≥ 0 everywhere.** The trial model nests the base one, so extra
  columns can only lower χ². A no-signal source still shows a few nats of
  structure, where Δ_marginal goes negative once the Occam factor beats the fit.
- **No priors are consulted at all**, so `prior_params` alongside `prior=False`
  raises `TypeError` rather than being silently ignored, and Δ is exactly
  invariant to a constant offset (the `v_sys` / `ra0` / `dec0` columns are
  fitted, not shrunk) — where the marginal statistic is invariant only in the
  wide-prior limit.
- **The base model is evaluated once.** With no priors there is no
  `LinearPriorCallable` to resolve against the trial period, and the `n_terms=0`
  model carries no period dependence.
- **`n_terms` is capped here and only here.** The marginal likelihood stays
  finite when columns outnumber observations because the prior regularizes; the
  least-squares solve does not — χ² would hit zero at every frequency and Δ
  would flatten at `(1/2)χ²_base`. Profile mode therefore reduces `n_terms` to
  keep the trial model overdetermined, where marginal mode only warns. See
  "The Δ log-marginal-likelihood statistic" above.
- **`False` may not appear inside a per-dataset mapping** (`TypeError`): a log
  Bayes factor and a `(1/2)Δχ²` are not commensurable, so summing them across a
  container's datasets is meaningless. Pass `prior=False` for the whole
  periodogram instead.
- Extensions still apply to both models, but their columns are fitted rather
  than shrunk — e.g. `MultiSurveyOffset` recovers each instrument's offset
  exactly. That is the correct kepmodel-comparable behaviour.

### `frequency_grid`

```python
frequency_grid(
    data=None, *,
    period_min,               # required; its unit sets the grid unit (1/unit)
    period_max=None,          # default: max_period_factor * time_span
    time_span=None,              # alternative to data (exactly one required)
    samples_per_peak=8,       # oversampling per peak width 1/time_span
    max_period_factor=1.0,
    n_grid=None,              # explicit grid size override
) -> Q["frequency"]           # uniform in frequency, ascending
```

**Cross-source shape stability:** pass the same `(period_min, period_max,
n_grid)` (or one precomputed grid) for every source in a population so the
resulting prior pytree structure is identical and the sampler JIT-compiles
once for all sources.

Giving all three also makes the call **data-independent**: the time baseline is
consulted only to size the grid, so it is computed only when `period_max` or
`n_grid` is missing, and a fully specified grid never touches `data` at all.
That is what makes `frequency_grid` — and `periodogram` through it — traceable.
A grid whose size comes from the data cannot be traced under any arrangement,
because `n_grid` is then an output *shape*.

### `periodogram` and `PeriodogramResult`

```python
periodogram(
    data,                     # RVData | AlongScanAstrometryData | container
    frequency_grid=None,      # explicit grid; exclusive with every grid kwarg
                              #   (period_min/period_max/samples_per_peak/n_grid)
    *,
    prior,                    # REQUIRED: HarvPrior (or {dataset_name: HarvPrior}),
                              #   or False for profile mode (see above)
    period_min=None, period_max=None, samples_per_peak=None, n_grid=None,
    n_terms=2,
    extensions=(),            # linear-column extensions (or per-dataset mapping)
    prior_params=None,        # values callable priors need but the scan does not
    fixed_params=None,        # values of the extensions' nonlinear parameters
) -> PeriodogramResult
```

`PeriodogramResult` is an `eqx.Module` with fields `frequency`,
`delta_ln_likelihood`, `ln_likelihood_base` (scalar, or per-frequency when the
base model is period-dependent), `time_span`, `time_ref`, optional
`per_dataset` (per-dataset Δ for container inputs), and static `n_terms` and
`statistic` (`"marginal"` | `"profile"`); plus `period` (property,
`1/frequency`), `max_period()` (the period with the highest non-NaN
`delta_ln_likelihood`; NaN if all are NaN, so it stays traceable), and
`plot(ax=None, x="period" | "frequency")`.

**Repeated scans compile once.** Calls with the same model, prior types and
array shapes reuse one compiled kernel, whatever the values of the data, prior
scales, `prior_params` and `fixed_params`. Grids of similar length share it too: the
trial periods are padded, by repeating the last one, to the next power of two (above
4096, the next multiple of 4096), and the result is trimmed. Inside a caller's
`jax.jit`, which compiles for the grid's own length anyway, nothing is padded. Models
and extensions are given the data with `reference=None`: it is static, so each
source's own value would compile again. `perspective_epoch` is static too but is
kept, because an extension may use its value, so each new epoch compiles.

Callable priors and the `kernel_builder` of a `GP` extension must be hashable, pure
JAX-traceable functions, because they are traced once and reused. A later change to a
global or attribute they read is silently ignored (pass changing values through
`prior_params`, or `fixed_params` for a `kernel_builder`), and they must not branch in
Python on `prior_params`, `fixed_params`, or their own array or `Quantity` fields.
Python numbers in these two reach them as floating-point arrays. A function defined
anew for every call compiles every time. Only the 32 most recently used kernels are
kept, so such a loop does not run out of memory.

**`jax.jit` / `jax.vmap` over sources.** `periodogram` is traceable, and
`jax.vmap` over a batched data pytree gives one periodogram per source, in
every mode — marginal and profile, non-callable and `LinearPriorCallable`
priors, single datasets and containers. Two conditions:

1. **The grid must be shape-fixed** — an explicit `frequency_grid`, or
   `period_min`/`period_max`/`n_grid` all supplied (see `frequency_grid`
   above).
1. **The stacked sources must share an observation count**, since `n_obs` is a
   shape. Padding/masking to batch heterogeneous sources is separate future
   work; see "Batch inference over many datasets".

Everything else `periodogram` does in Python is static — `n_obs` and the
`_effective_n_terms` column arithmetic are shape-level, units and `n_terms` are
static fields, and prior validation happens once at trace time (its
`UserWarning`s likewise fire once per trace, not per source). The whole
`PeriodogramResult` returns from the trace: `n_terms` and `statistic` stay
static, and `time_span` is a traced scalar rather than a concrete one. Its methods
and `period` are per-source (typed 1-D), so on a batched result vmap them too,
e.g. `jax.vmap(lambda r: r.max_period())(result)`.

### Priors are explicit

`prior` is **required**. Passing `False` selects profile mode (above) — the one
documented exception to everything in this section, since it consults no priors
at all. Otherwise it is an ordinary `HarvPrior` for the Fourier trial model,
normally built by `FourierRV(n_terms=H).default_prior(...)` /
`FourierAstrometry(n_terms=H).default_prior(...)`. The periodogram makes
**no data-driven prior choices** — it never inspects the data to set a scale,
does no centering, and keeps no table of column names: Δ is a log Bayes factor
under exactly the priors given. Consequences:

- The `v_sys` / `ra0` / `dec0` priors must suit the data's actual offsets
  (there is no centering). Δ becomes invariant to a constant offset only in the
  limit that the offset prior is wide enough to absorb it.
- Amplitude priors may be `LinearPriorCallable`s (e.g. `PeriodDependentKPrior`,
  the primary path) — they resolve per trial period through the standard prior
  machinery, with `e = 0` adopted, and so intentionally tilt Δ. Values such a
  prior needs but the scan does not provide are passed as
  `periodogram(..., prior_params={"parallax": ...})`; they are bound into the
  callables, **not** merged into the nonlinear values, because `log_prob`'s auto
  mode would reclassify a linear name like `parallax` as an explicit, fixed
  column and silently change the model. `period` and `eccentricity` are rejected
  there — the scan owns both.
- Extensions adding linear columns (`MultiSurveyOffset`, `MonomialTrend`) are
  passed via `extensions=` and apply to both the trial and base models; their
  priors come from `prior.extension_priors` as usual. The periodogram can
  neither scan nor marginalize an extension's nonlinear parameters (`Jitter`, `GP`,
  `KeplerianCompanion`), so each needs a value in `fixed_params`, held fixed in both the
  trial and base models; `TypeError` if one is missing, or if `fixed_params` names a
  parameter no extension declares. Give orbit parameters with units; other quantities
  are converted to the extension's unit. For a container, each dataset takes the names
  its own extensions declare, so a shared name has one value.
- **Searching for one more companion.** With the known orbit as a `KeplerianCompanion` in
  `extensions` and its period, eccentricity, phase and any other nonlinear parameters in
  `fixed_params`, Δ is the evidence for an additional signal: the known companion's
  linear amplitudes are marginalized again at every trial period, in both models, so
  they are free to trade off with the new signal. Its priors go in
  `prior.extension_priors` or `prior.linear_priors`, as in a fit. The known orbit's
  uncertainty is not propagated. For along-scan data a `ThieleInnesAstrometry`
  companion runs its exact-prior quadrature at every trial period, so prefer
  `AugmentedThieleInnesAstrometry` or `StandardAstrometry` on a large grid.
- Prior/data mismatches raise `TypeError`: extra nonlinear priors (e.g. handing
  it a `StandardRV` prior), unknown linear names, or missing linear entries.
  For containers, `prior` may be a `{dataset_name: HarvPrior}` mapping (a
  single prior may be shared when all datasets are of one type).

**The amplitude prior: period-dependent is the primary path.** The Fourier
amplitudes take the same physically-motivated priors harv's *Keplerian*
parameterizations already default to, removing an asymmetry rather than adding a
convention:

| | period-dependent (primary) | flat (alternative) |
| --- | --- | --- |
| RV | `sigma_K0` + `period_ref` → `PeriodDependentKPrior`, `σ_K ∝ P^(-1/3)` | `sigma_amp` |
| Gaia | `sigma_a0` + `period_ref` → `PeriodDependentSemiMajorAxisPrior`, `σ_a ∝ P^(2/3)` | `sigma_amp` |

The opposite exponents are one Kepler law seen twice: `a ∝ P^(2/3)`, and RV
measures a velocity — the same orbit differentiated, costing one power of `P`.
The two forms are mutually exclusive (`TypeError` if both, or if a scale is
given without its `period_ref`), and there is still **no data-driven default** for
either scale.

`sigma_0` is the amplitude expected for the companion being searched for **at
`period_ref`**, not a global width. This is the one real behavioural difference from a
flat prior, and it is a footgun: where too wide a flat prior is merely wasteful,
too large a `sigma_0` tilts the periodogram toward long periods and can let a
long-period alias outrank the true mode. The mechanism is that the Occam factor
only reaches `d·ln σ(P)` once `σ²λ(P) ≫ 1`, so the scale sets how much of the
grid feels the tilt.

**Gaia needs a parallax, and that is a real limitation.** `σ_a` is a physical
length until multiplied by a parallax, which the periodogram marginalizes rather
than samples — so the value is supplied at scan time via `prior_params` (below).
It sets the prior's *scale* only: the parallax column stays in the design matrix
and is still fitted and marginalized. Supplying a point value restricts this
path to sources with a well-measured parallax; see
`TODO(parallax-marginalization)` in `harv.models.parameterizations.fourier` for
the moment-matched and fully-marginalized routes and why the latter is not a
drop-in. RV has no equivalent dependence — `PeriodDependentKPrior` needs only
`period` and `eccentricity`, both of which the scan owns.

### Prior builders

Both builders map a `PeriodogramResult` onto ln-period knots on the requested
domain `[period_min, period_max]`, returning a `QD`-wrapped
[`LogGridDensity`](#loggriddensity), and both **mix in a log-uniform floor of
weight `floor`** (λ, default 0.1).

The domain defaults to the grid range and **must lie within it** — a domain
reaching past the grid raises `ValueError`. The periodogram is evidence only
where it was evaluated, so treating the un-evaluated region as Δ = 0 would let
it outrank the grid whenever Δ is negative everywhere (the ordinary no-signal
case, where the Occam factor beats the fit) and hand a no-signal source a prior
concentrated on periods nobody looked at. A strict *subset* of the grid is
supported and renormalized; to widen the domain, widen the periodogram. Bounds
are compared with a small tolerance and then clipped, so passing back the exact
`period_min` / `period_max` that built the grid is safe despite the round trip
through `1/f`. Since a log-uniform is constant in `ln P`, the mixture is
itself a grid density — one distribution class covers everything.

```python
tempered_period_prior(result, *, beta=1.0, floor=0.1,
                      period_min=None, period_max=None, unit=None) -> QD
```

Density per unit ln-period `∝ (1−λ)·exp(β·Δ)/Z + λ·log-uniform`. `beta=0`
reduces to an exact log-uniform; `beta=1` treats the periodogram as a
likelihood times log-uniform. Note that on high-SNR data `exp(Δ)` can be
narrower than the grid spacing; the piecewise-linear density then smears the
peak to roughly one knot spacing (increase `samples_per_peak` to resolve it).

```python
peak_period_prior(result, *, height_drop=10.0, max_peaks=8, peak_width=None,
                  floor=0.1, period_min=None, period_max=None, unit=None) -> QD
```

Amplitude-agnostic alternative: strict local maxima of Δ **within `height_drop`
nats of the global maximum** each get a top-hat in ln-period of full frequency
width `peak_width` (default `1/time_span`) with **equal mass** `1/n_peaks`
regardless of amplitude. Each top-hat is normalized by its mass *as the knots
sample it* (the measure `LogGridDensity` actually integrates), so the share is
exact rather than approximate — including for a peak clipped by the domain edge
or one whose width falls below the knot spacing. The criterion is *relative to the best peak*, so it is
scale-invariant across data types — RV periodograms span hundreds of nats,
while astrometry periodograms (the orbit is a small perturbation on the
marginalized 5-parameter astrometric signal) span only a few; an absolute
threshold would silently reject every astrometry peak. Candidate maxima within
one peak width of a stronger peak are suppressed (real periodograms carry
hundreds of spurious local maxima), and at most `max_peaks` survivors are kept —
bounding the dilution so each peak carries at least `(1−floor)/max_peaks`. The
global maximum always qualifies, so the fallback (a `UserWarning` degrading to
a pure log-uniform on the same knots, preserving the pytree structure) fires
only for a perfectly flat or monotonic periodogram.

Usage:

```python
import harv.periodogram as hp

# The Fourier trial model's own prior: required, and entirely explicit.
fourier_prior = hm.FourierRV(n_terms=2).default_prior(
    period_min=Q(2.0, "day"),
    period_max=Q(2000.0, "day"),
    sigma_amp=Q(30.0, "km/s"),
    sigma_v0=Q(10.0, "km/s"),
)
result = hp.periodogram(
    data,
    prior=fourier_prior,
    period_min=Q(2.0, "day"),
    period_max=Q(2000.0, "day"),
)
prior = hm.StandardRV().default_prior(
    period=hp.tempered_period_prior(result, beta=1.0, floor=0.1),
    sigma_K0=Q(30.0, "km/s"),
    sigma_v0=Q(10.0, "km/s"),
)
samples = RejectionSampler(prior, RVModel()).run(
    data, key=jax.random.key(0), n_prior_samples=100_000
)
```

### Hierarchical inference bookkeeping (interim priors)

Per-source interim priors remain valid for Hogg/Myers/Bovy-style population
reweighting: the per-source estimator
`Z_n(α)/Z_int,n ≈ (1/K_n) Σ_k p(θ_nk|α) / p_int,n(θ_nk)` is importance
sampling of each source's integral, and conditioned on the data each source's
interim prior is a fixed, exactly-normalized proposal that is divided out
exactly (its data-dependence does not bias the estimator). Requirements:

1. **Support** — `p_int,n(P) > 0` wherever the population prior can put mass.
   The λ floor guarantees this *across the periodogram grid*, and bounds the
   importance weights by `1/λ` relative to a log-uniform interim prior.
   `floor=0` voids the guarantee (a `UserWarning` is emitted). Since the prior
   domain cannot reach past the grid, the grid itself is what must span every
   period the population prior can populate: set `period_min` / `period_max` on
   `periodogram` (or `frequency_grid`) accordingly, not on the builder.
   A prior built from a **profile** periodogram (`prior=False`) is still a valid
   proposal — the floor still guarantees support, and the estimator needs only a
   fixed normalized proposal — but it is less principled: since Δ_profile ≥ 0, a
   no-signal source still shows structure that tempering will concentrate on.
   Prefer the marginal statistic for building priors, and profile mode for
   comparison against classical periodograms.
1. **Per-source evaluability** — the reweighting needs `ln p_int,n` at each
   retained sample. `attach_interim_period_prior(samples, period_prior)`
   evaluates and stores it as the reserved extra column
   `ln_interim_period_prior` (see "Extra parameter columns"), which flows
   through `pad_and_stack_samples` into the population step. It works for any scalar-unit period prior, including
   `QD(LogUniform, ...)` for the classic shared-prior case.
1. **Interim evidence** — the per-source `Z_int,n` from
   `run(..., return_evidence_stats=True)` (`metadata["ln_Z_int"]`) enters the
   population likelihood as usual; nothing changes with per-source priors.

**Measure convention:** the stored `ln_interim_period_prior` is the log-density
**per unit natural-log period** (`log_prob(P) + ln(P/unit)`), which is invariant
under the prior's time unit. Convert to a density in `log10 P` by adding
`ln(ln 10)`; to a density in P (unit u) by subtracting `ln(P/u)`. Population
densities must be expressed in the same measure before forming weight ratios.

### Per-source priors vs. the shared prior cache

Per-source interim priors are incompatible with reusing one
`make_prior_cache` library across sources (the period column's distribution
differs per source). The intended path is **per-source on-the-fly prior
sampling** with a shared grid configuration: identical knot counts give an
identical prior pytree structure, so the sampler JIT-compiles once for the
whole population. A cache-resampling utility (replacing the period column of
a shared cache per source) is future work — see "Planned features".

______________________________________________________________________

## Plotting utilities (`harv.plot`)

### `get_time_grid`

```python
get_time_grid(
    times, period, *,
    span_buffer_factor=0.1, n_points_per_period=256,
    max_time_grid=int(1e6), min_time_grid=None,
)
```

Returns a dense time grid for plotting orbit curves, spanning
`[min(times) - buffer, max(times) + buffer]` where
`buffer = max(span * span_buffer_factor, 0.5 * period)`, with spacing
`period / n_points_per_period`, clamped to `[min_time_grid, max_time_grid]`.

### `plot_rv`

```python
plot_rv(
    samples,
    data=None,
    model=None,
    *,
    n_samples=128,
    time_grid=None,
    show_signal_components=False,
    relative_to_time_ref=False,
    relative_to_median_v_sys=False,
    phase_fold_median=False,
    apply_median_offsets=True,
    plot_kwargs=None,
    data_plot_kwargs=None,
    extra_err_plot_kwargs=None,
    color_cycler=None,
    ax=None,
    **kwargs,
)
```

Draw posterior RV curves over observed data. Handles multi-instrument offsets,
phase folding, and optional extension contributions (GP conditional mean,
polynomial trend overlays, jitter error bars). When `ax=None` a new figure is
created and returned; otherwise draws into `ax` and returns `None`.

- `samples` -- `Samples` from rejection or MCMC sampling.
- `data` -- `RVData`, `SourceData`, `SystemData`, or `None`. When `None`, only
  posterior orbit curves are drawn (no data points), in the unit of the samples' RV
  amplitudes.
- `extensions` -- tuple of `AbstractExtension` instances. `plot_rv()` has
  built-in plotting support for currently supported plot-aware extensions,
  specifically GP conditional-mean overlays, monomial trend overlays in the
  time-domain branch, and jitter-driven error-bar widening.
- `time_grid` -- optional explicit time grid used to evaluate and plot the
  posterior orbit curves. When omitted, `plot_rv()` builds a default dense grid
  from the data baseline (or a one-period phase grid when phase folding).
- `show_signal_components` -- when `True`, switch from plotting the total RV
  model to plotting the Keplerian curve and the combined extension-driven RV
  contribution as separate curves. This decomposition view is only supported
  for time-domain RV plots with observed data.
- `phase_fold_median` -- when `True`, fold to orbital phase using the median-period
  sample. Only the reference orbit is drawn (multiple samples on a phase axis
  defined by one period would be misleading). When plot-aware extensions are
  present, the reference sample's extension contribution is subtracted from the
  data before folding so the Keplerian orbit overlays the phase-folded points.
- `apply_median_offsets` -- when `True` (default), shift non-reference instrument
  data by the posterior median offset parameter.

With a `MultiSurveyJitter` and per-instrument `data` (e.g. a `SourceData`), each
dataset's widened error bars use its own instrument's jitter: the extension is
narrowed to the dataset whose name matches an instrument. A dataset that matches no
instrument must have as many rows as the extension's index (e.g. the stacked data),
otherwise `plot_rv` raises `ValueError`.

Curves are evaluated for all drawn samples at once (vectorized over draws, in
chunks to bound memory), and each *distinct* curve set is drawn once: instruments
that map to the same component model share one set (e.g. one `RVModel` over
several instruments with a `MultiSurveyOffset`), a `JointModel` gets one set per
component, and a model with a GP gets one set per instrument because the GP is
conditioned on that instrument's data. Orbit curves use colour-cycle entries not
taken by any data series.

### `plot_astrometry`

```python
plot_astrometry(
    samples,
    data,
    model=None,
    *,
    data_plot_kwargs=None,
    sky_orbit_kwargs=None,
    figsize=(10, 5),
    axes=None,
    **kwargs,
)
```

Draw a two-panel goodness-of-fit figure for a **single** epoch-astrometry
posterior sample. `samples` must contain exactly one sample — select one
beforehand with `samples[i]` (by index) or `samples.map_sample()` (the maximum
a posteriori sample); a `Samples` with any other number of samples raises
`ValueError`.

1. **Sky-projected orbital ellipse** for the sample (delegates to
   `plot_sky_orbit`), with each epoch shown as a scan-direction
   segment at the model-predicted photocenter offset.
1. **Along-scan position residual vs time** — the observed `al_position` minus
   the full predicted model for the sample (orbital wobble + parallax + proper
   motion + zero-point), drawn with measurement error bars and a dashed line at
   zero.

When `axes=None`, a new 1x2 figure is created and returned; otherwise draws into
the two given axes `(sky, residual)` and returns `None`.

### `plot_sky_orbit`

```python
plot_sky_orbit(
    samples,
    data=None,
    model=None,
    *,
    n_grid=500,
    errorbar_scale=1.0,
    plot_kwargs=None,
    data_plot_kwargs=None,
    ax=None,
    **kwargs,
)
```

Draw a single astrometric photocenter orbit on the sky. When `data` is provided,
each epoch is rendered as a short line segment in the scan direction at the
model-predicted photocenter offset, with half-length equal to
`errorbar_scale * al_position_err`.

- `samples` -- a `Samples` containing **exactly one** sample; any other count
  raises `ValueError`. Select one with `samples[i]` or `samples.map_sample()`.
- `data` -- `AlongScanAstrometryData` or `None`.
- `model` -- `AlongScanAstrometryModel` or `None`; `None` uses a bare
  `AlongScanAstrometryModel()`. The orbit path is obtained from
  `model.predict_orbit_sky(...)`, so both Standard and Thiele-Innes
  parameterizations work.

All three plotting entry points take `(samples, data, model)` in that order.

______________________________________________________________________

## Serialization utilities (`harv.io`)

### `save_sampler` / `load_sampler`

```python
from harv.io import save_sampler, load_sampler

save_sampler(path, sampler)  # -> None
load_sampler(path)  # -> sampler
```

Persist a fully-constructed sampler (prior, parameterization, extensions) to
disk using Python `pickle`. The round-trip preserves all Python objects including
numpyro distribution objects in static pytree fields.

A `ThieleInnesAstrometry` saved by v0.2.0, which had no `orientation_prior`, loads as
`orientation_prior="gaussian"`, the prior it stood for. One saved with
`apply_jacobian_correction=True` raises `ValueError`, since that approximate correction
no longer exists.

```python
import harv
from harv.io import load_sampler, save_sampler

sampler = harv.RejectionSampler(prior, extensions=(jitter,))
save_sampler("sampler.pkl", sampler)

# Later:
sampler2 = load_sampler("sampler.pkl")
samples = sampler2.run(data, key=jax.random.key(0))
```

### `read_bhumi_astrometry`

```python
from harv.io import read_bhumi_astrometry

read_bhumi_astrometry(path, *, time_ref=None)  # -> AlongScanAstrometryData
```

Reads the Gaia DR4 epoch astrometry in an HDF5 file downloaded from
[Bhumi](https://bhumi.flatironinstitute.org). Bhumi copies the rows of Gaia's
`epoch_astrometry` table to the group `timeseries/epoch_astrometry`: one row per
field-of-view transit, with the per-CCD columns stored as arrays of 10 (the SM CCD, then
AF1 to AF9). A per-CCD column in which any row is null is stored as ragged rows instead,
and an empty row means that no CCD has a value.

**Which measurements.** A CCD is used if `used_by_agis_al` is true and its position,
error, scan angle and time are finite. The SM CCD is never used, because its errors are
underestimated. Transits with no used CCD, or with a null `parallax_factor_al` or
`obs_time_bary_corr`, are dropped.

**What it returns.** One observation per transit, with `w_i = 1 / centroid_pos_error_al²`
over the used CCDs:

- `time`: the weighted mean of `obs_time_tcb` plus the transit's `obs_time_bary_corr`
  (both in ns, from J2010.0), as JD (TCB) in days.
- `al_position`: the weighted mean of `centroid_pos_al` (mas).
- `al_position_err = (Σ w_i)^{-1/2}`. This is the formal error. The table's
  `agis_source_excess_noise` is not added, because an orbit inflates it; use `Jitter`.
- `scan_angle`: the weighted circular mean of `scan_pos_angle`, which is already in harv's
  convention. The angles within a transit can straddle ±180°, where a plain mean is wrong.
- `parallax_factor = parallax_factor_al`.
- `reference = (ra0, dec0)`, Gaia's reference point for the source.
- `time_ref` as given, or J2017.5 (TCB), the DR4 reference epoch. The fitted `ra0`,
  `dec0`, `pmra` and `pmdec` are then at the epoch of the catalog values.

It raises `ValueError` if the group is missing, no transit is left, or the reference
point differs between transits.

Files from the Gaia archive (CSV, VOTable) hold the same columns, but there is no reader
for them yet.

### `read_bhumi_rv`

```python
from harv.io import read_bhumi_rv

read_bhumi_rv(path, *, time_ref=None, valid_only=True)  # -> RVData
```

Reads the Gaia DR4 epoch radial velocities in the same file, from the group
`timeseries/epoch_rv_single` (Gaia's `rvs_epoch_parameters_single`, one row per transit):

- `time = obs_time_rv`, as JD (TCB) in days. This column counts days from J2010.0 and,
  unlike the astrometry's `obs_time_tcb`, already includes the barycentric correction.
- `rv = radial_velocity` (barycentric) and `rv_err = radial_velocity_error` (km/s), which
  includes Gaia's correction for underestimated uncertainties.
- `time_ref` as given, or J2017.5, so that the RVs and the astrometry of a source share it
  (§Shared reference epoch).

Transits without a finite velocity and error are dropped. By default, so are those with
`rv_validity_flag` false. For faint stars that can be every transit, and
`valid_only=False` keeps them; they can include outliers of hundreds of km/s. If nothing
is left the reader raises `ValueError`, which says how many velocities were measured. A
missing group also raises `ValueError`.

### `read_hipparcos_iad`

```python
from harv.io import read_hipparcos_iad

read_hipparcos_iad(path, *, time_ref=None)  # -> AlongScanAstrometryData
```

Reads a Hipparcos intermediate astrometric data (IAD) file from the 2007
re-reduction (van Leeuwen 2007; the "Hip2" format, as written by the Java tool and on
the 2014 DVD's "resrec" files that Brandt et al. 2021 recommend). The 1997 format is
not supported.

**Format.** Header lines start with `#`. The reader finds three of them by column name
rather than by position, each followed by a line of values: the line naming `isol_n`
(`isol_n % 10` is the solution type; the same line gives `F2`), the line naming `NOB`,
and the line naming `RAdeg` (followed by the
catalog solution: `RAdeg DEdeg Plx pm_RA pm_DE …`, then for 7- and 9-parameter
solutions `dpmRA dpmDE` and `ddpmRA ddpmDE`). Fields a solution type doesn't use
are written as `---` and read as NaN. Every other line is a record
`IORB EPOCH PARF CPSI SPSI RES SRES`: orbit number, epoch in Julian years from
J1991.25, parallax factor, `cos ψ`, `sin ψ`, abscissa residual and its error (mas).

**What it returns.** The residuals are relative to the catalog solution, so the reader
adds it back, measuring positions from the catalog position (which becomes
`reference`):

```
y = RES + cos ψ · (μ_α* t + g_α* t²/2 + ġ_α* t³/6)
        + sin ψ · (μ_δ t + g_δ t²/2 + ġ_δ t³/6) + ϖ · PARF
```

with `t = EPOCH` in years, and the acceleration terms `g` (`dpm`) and `ġ` (`ddpm`) only
for 7- and 9-parameter solutions. `CPSI` and `SPSI` are rounded to four decimals, so
the reader first normalizes them to unit length; the added-back motion then uses the
same direction as the model's `sin θ`, `cos θ`. It returns an `AlongScanAstrometryData` with:

- `time`: `J1991.25 + EPOCH`, as JD in days. These are TT; harv treats times as TCB,
  and the difference (under a minute) is negligible for orbits.
- `al_position = y` and `al_position_err = u · SRES` (mas), where
  `u = (F2 √(2/9ν) + 1 − 2/9ν)^{3/2}` and `ν = N − n_par` (accepted records minus
  solution parameters) is the Hip2 error scale from the header's goodness of fit `F2`
  (Michalik et al. 2014, eq. B.4). The catalog uncertainties include it, so a
  weighted fit to the returned data reproduces them.
- `scan_angle = atan2(cos ψ, sin ψ)`, i.e. `θ = π/2 − ψ` (§`AlongScanAstrometryData`).
- `parallax_factor = PARF`.
- `reference = (RAdeg, DEdeg)`, the catalog position at J1991.25.
- `time_ref` as given, or the default (the mean time).

Records with `SRES ≤ 0` are rejected observations in this format and are dropped. If the
number of accepted records differs from the header's `NOB` (observations used by the
solution), the file may contain rejected records that are not marked, and the reader
warns (`UserWarning`) without changing the data (G. M. Brandt et al. 2021, App. A).
Solution types other than 5, 7 and 9 (stochastic, VIM, orbital) raise `ValueError`:
their residuals are relative to models this reader does not add back. A file with no
records left, with no more records than solution parameters, or without those header
lines, also raises `ValueError`.

#### Joint Hipparcos + Gaia epoch fits

The Hipparcos and Gaia datasets measure the same photocenter, so all of the
along-scan model's parameters are shared. This is a `JointModel` of two
`AlongScanAstrometryModel`s sharing the orbit and every linear parameter:

```python
hip = read_hipparcos_iad("H012345.d").with_reference(ra_ref, dec_ref)
gaia = AlongScanAstrometryData(..., reference=(ra_ref, dec_ref))
data = SourceData(hip=hip, gaia=gaia)

model = JointModel(
    components={"hip": AlongScanAstrometryModel(), "gaia": AlongScanAstrometryModel()},
    shared_params=(
        "period",
        "eccentricity",
        "phase_peri",
        "arg_peri",
        "lon_asc_node",
        "cos_i",
    ),
    shared_linear_params=(
        "ra0",
        "dec0",
        "pmra",
        "pmdec",
        "parallax",
        "semi_major_axis",
    ),
)
```

The default `StandardAstrometry` priors apply unchanged, keyed by bare names. The
Gaia AL positions must be measured from a known point (e.g. the Gaia catalog
position), which is then the shared `reference`. `SourceData` refuses datasets with
different reference points (§Shared reference epoch).

Two further steps make the shared model match the data over the 25-yr baseline:

- **Perspective acceleration.** Give every dataset the same explicit `time_ref`
  (e.g. `read_hipparcos_iad(path, time_ref=T)`), then apply
  `with_perspective_correction(v_r, ϖ)` to each with the same reference values
  (§Tangent-plane coordinates and perspective acceleration). If the shared reference
  is not the source's position at `time_ref` (e.g. the Hipparcos catalog position with
  a Gaia-epoch `time_ref`), also pass `offset` and `proper_motion`. There is no
  curvature term to correct.
- **Frame offset.** Add `FrameOffset(epoch=J1991.25)` to the Hipparcos component's extensions, with
  Gaussian priors on its four parameters (§`FrameOffset`).

Sharing `pmra` and `pmdec` across missions also assumes that every companion whose
period is not short compared with the 25-yr gap is in the model. A companion that a
per-mission trend absorbs within each mission still changes the proper motion between
them, and the shared fit would put that change into the frame offset or the orbit.

Known limitations, each planned for a later change:

- **Photocenters in different bands.** Hipparcos (Hp) and Gaia (G) see different
  photocenters for a luminous companion (§Future: luminous companions).

______________________________________________________________________

## Simulation utilities (`harv.simulate`)

### `simulate_rv_sb1_data`

Generates a synthetic `RVData` for a single-lined spectroscopic binary. All three
simulators take `companions={name: elements}` to add more orbits: each `elements` dict
holds every orbital argument of that simulator (nothing is drawn at random), the signals
add, and `true_params` gains the elements with the suffix `_<name>`, as
§`KeplerianCompanion` names them. Companions do not interact.
All orbital parameters have random defaults if not specified. Returns
`(data, true_params)`. Uses NumPy RNG (not JAX) because this is a one-off setup step.

### `simulate_rv_multi_survey_data`

Generates a `SourceData` with multiple `RVData` instruments and
per-instrument zero-point offsets. Takes an `instruments` dict mapping instrument
names to their offset (or `None` for the reference instrument). Returns
`(source_data, true_params)`.

### `simulate_gaia_epoch_astrometry`

Generates a synthetic `AlongScanAstrometryData` with 5-parameter astrometry plus
Keplerian orbital motion. Includes a simplified (sinusoidal) parallax factor model via
`fake_parallax_factor`. For real Gaia data, the parallax factors come from the Gaia
epoch astrometry tables directly. Returns `(data, true_params)`.

### `GaiaReducedCommandedScanLaw`

Loads and queries the Gaia commanded scanning law (as processed HEALPix-indexed data)
to produce realistic observation times and scan angles for simulation.

______________________________________________________________________

## Key design decisions and trade-offs

### Why `cos_i` instead of `i`?

Inclination `i` has a prior that is uniform in `cos(i)` for an isotropically
distributed orbit population. Sampling `cos_i ~ Uniform(-1, 1)` is therefore the
natural prior, and it avoids the singularity at `i = 0` or `i = π`. The raw `cos_i`
value is stored throughout; inclination in radians is only a derived quantity exposed
via `Samples["inclination"]`.

### Why Thiele-Innes rather than (ω, Ω, i, a) directly?

The Thiele-Innes constants (A, B, F, G) appear linearly in the astrometric model. This
means `a` (the semi-major axis in angular units) is a *linear* parameter and can be
marginalized analytically. Fitting for (ω, Ω, i, a) directly would make `a` a
nonlinear parameter. The price is that the Thiele-Innes constants mix orientation with
amplitude, but since we marginalize them out, that is acceptable.

### Why `MarginalizedLinear` from numpyro-ext?

Analytic marginalization over Gaussian linear parameters given a Gaussian prior is a
standard result, but implementing it carefully (handling the Woodbury identity,
numerics, gradients) is non-trivial. numpyro-ext provides a tested implementation that
also gives us `.conditional()` to draw from the posterior conditional — which is
exactly what the rejection sampler needs for the linear parameter sampling step.

Truncated and mixture priors are added *around* it, in the harv-owned
`harv.stats.marginalized` (see §Support-constrained and mixture linear priors).
The wrapper duck-types the only two methods harv calls — `log_prob(y)` and
`conditional(y)` — so every call site is unchanged and the new code is linted and
type-checked normally.

### Why `eqx.field(static=True)` for metadata fields?

Fields marked `static=True` in equinox are not treated as pytree leaves — they are
compared structurally (by value) when JAX traces a new JIT-compiled function. This is
appropriate for metadata that controls the computation graph (like `batch_size`) or
for strings that have no gradient. Concretely, if `batch_size` changes, JAX re-traces;
if it stays the same, the cached compilation is reused.

______________________________________________________________________

## Known bugs

Defects in current behavior, recorded with enough analysis that picking one up does
not require re-deriving it. Fixing a bug removes its entry. Features that are absent
rather than wrong belong in "Planned features and known gaps" below.

None currently open.

______________________________________________________________________

## Planned features and known gaps

### Chain-distribution helper for joint priors

A conditional joint prior such as `p(P) · p(e | P)` is written today as a hand-made 2-D
`numpyro` distribution (see the period–eccentricity case study). If that proves painful,
add a distribution built from a marginal and a conditional callable, implementing
`sample`/`log_prob` as the product, with a composed bijector for NUTS. It would plug
into `joint(...)` as is, so the prior plumbing does not change.

### JointModel non-marginalized MCMC

`JointModel.numpyro_model(marginalized=False)` currently raises
`NotImplementedError`. Implementing this requires composing per-component
full-model numpyro builders with shared nonlinear param sampling.

### Batch inference over many datasets

A common population-level workflow is: define a single prior, generate a large library
of prior samples once, then run rejection sampling against many datasets (e.g. thousands
of Gaia sources). The current API creates a separate model and `RejectionSampler` per
dataset, which means:

1. **Redundant prior sampling** -- the same prior draws are regenerated for every
   dataset even though they only depend on the prior, not the data.
1. **JIT retracing** -- if datasets have different numbers of observations (different
   array shapes), JAX recompiles the likelihood evaluation kernel for each new shape.

The planned design separates prior sampling from likelihood evaluation:

- **Prior samples are drawn once** and reused across all datasets.
- **Likelihood evaluation is batched** over datasets, with automatic padding/masking
  to a common observation count so that a single JIT-compiled kernel handles all
  datasets without retracing.
- A high-level entry point handles the padding, batching, rejection step, and
  linear-parameter sampling internally.
- The implementation should support **chunked/batched execution** over datasets to
  control memory usage, and be designed with **multi-device and GPU parallelism** in
  mind (e.g. `jax.shard_map` over devices, as `RejectionSampler` already does
  for each likelihood batch).

### Fourier companions (nuisance orbits)

Not implemented; to be revisited. The idea is a companion modeled by the Kepler-free
Fourier basis (`FourierRV`, `FourierAstrometry`) instead of a `KeplerianCompanion`,
for a second orbit that is only marginalized over. Its eccentricity and phase would not
be sampled. A prototype (December 2026, not in the package) gave:

- **Prior.** To leading order in eccentricity, harmonic `k` of a Kepler orbit has an
  amplitude of `s_k = c_k e^(k-1)` times the first, with `c_k = (k/2)^(k-1) / (k-1)!`
  for RVs and `c_k / k` for positions, so its prior width should shrink by the same
  factor, evaluated at an rms eccentricity. The harmonics must also share the mixture
  variables of the exact prior: one `V ~ Beta(1/2, 1/2)` for RVs, integrated
  numerically as in `ThieleInnesRV`, or one `(U, V)` for astrometry, sampled as in
  `AugmentedThieleInnesAstrometry`. The prior on `K` or `a_0` then stays
  half-normal for the first harmonic. Independent Gaussians instead put zero density
  at zero amplitude, and lowered `ln Z` by 1 to 3 when the companion was weak or
  absent.
- **Speed.** With rejection sampling, about 2 times more evidence ESS per second than a
  Keplerian companion for a clearly detected RV companion, and no gain for a weak or
  absent one or for astrometry (sampling `(U, V)` costs what skipping the second
  quadrature saves).
- **Accuracy.** With two harmonics and harv's default eccentricity rms (0.44), `ln Z`
  was about 0.9 below the Keplerian companion's for a clear RV companion. An rms of 0.2
  removed the difference, but that is a different eccentricity prior.

The existing options cover most of this: a circular `KeplerianCompanion`,
`AugmentedThieleInnesAstrometry` for every orbit, or a `MonomialTrend` (see
`docs/at-scale.md`, "Marginalizing over a possible second companion"). Reasons to
revisit: large RV surveys with mildly eccentric second companions, or NUTS, which was
not tested. The tests used one simulated system per case. An implementation would also
need a period-dependent `K` prior that does not require an eccentricity, and clear
errors for derived quantities that a Fourier companion does not have.

### Publishing the math notes

`docs/math-notes/thiele-innes-priors.md` derives and illustrates the exact orientation
prior behind `ThieleInnesRV`, `ThieleInnesAstrometry` and
`AugmentedThieleInnesAstrometry`. `docs/math-notes/diagonal-marginalization.md` derives
the marginal likelihood behind `DiagonalMarginalizedLinear`. Both are orphan pages for now:
the docs build renders them under `math-notes/`, but no page links to them, and they are left
out of the docs search. Consider making them public: remove the front matter that hides them,
add a `math-notes/index.md` with a toctree, and link that from `docs/index.md`. Until then, do
not link to them from the public docs.

### Prior-cache resampling for per-source interim priors

`harv.periodogram` interim period priors are per-source, so they cannot reuse
a single shared `make_prior_cache` library. A planned utility would take a
shared prior cache and, per source, resample/reweight the period column to a
tailored interim prior — combining the cache's one-time prior-draw cost with
per-source period priors.

### Streaming prior-cache loop performance

Two known costs in `RejectionSampler._evaluate_from_hdf5`, the batch loop behind
`run_with_samples` on an HDF5 cache. Their sum has been measured once, on CPU
(end of the first item); the `benchmarks/` harness is where to measure them
properly, on GPU for the first.

1. **Each batch waits for the device, which serializes reads and compute.** The
   rejection path needs the number of candidates that survive each batch, and
   the top-k path waits so that reads cannot run ahead of the device and keep
   several batches alive. Without the wait, the h5py read of the next batch
   would overlap the current likelihood evaluation; with it, the two alternate.
   Options: wait on the previous batch instead (one batch of read-ahead); prune
   the rejection candidates only every N batches. Measured on CPU
   (jax 0.11.2, an Apple M4 Max shared with other jobs, a 200,000-row RV cache,
   a broad posterior that accepts 19% of draws, `batch_size=1000`, fastest of
   five warm calls): 1.3-1.6 s for the earlier keep-every-row path, 1.8-1.9 s
   streamed. Jitting `_accept_mask` made no difference beyond that scatter.
   Under heavier contention the same pair took 6 s and 11 s, since per-batch
   dispatch suffers most from a busy machine. With `batch_size=10_000` the two
   took the same time.
1. **Per-batch merge overhead.** The top-k merge and the evidence sums are one
   jitted call per batch (`_fold_top_k`), so their cost does not grow with the
   number of parameters. The rejection path jits only the sums (`_fold_sums`);
   gathering its candidates still takes one eager op per parameter.
   `_fold_top_k` recompiles for every new `(kept length, batch length)` while the
   kept buffer is filling (only when `batch_size < top_k`) and wherever a partial
   batch lands. Option: a fixed buffer of `2 * top_k` rows. Routing in-memory
   `Samples` libraries through the same loop would also remove the separate
   full-array top-k/evidence path and the `evidence_stats` override on
   `_finalize_posterior`.

### Profile-mode periodogram on a GPU

`periodogram(..., prior=False)` is far slower on a GPU than on a CPU for a source with
64 or more observations, but not with 32 or fewer (nothing in between was measured). With
10,000 trial periods and `n_terms=2`, `FourierRV` takes 19 ms at 32 observations and
8.6 s at 64, where the CPU takes 0.09 s;
`FourierAstrometry` goes from 53 ms to 15.2 s (`docs/benchmarks/periodograms.md`, RTX
6000 Ada, jax 0.11.2). The marginal modes are not affected.

The likely cause is the SVD inside the `jnp.linalg.lstsq` call of `_log_prob_profile`.
On a GPU, JAX solves a batch of SVDs in one call only if both matrix dimensions are at
most 32, and otherwise loops over the batch, here one matrix per trial period. The
matrix is `(n_obs, n_linear)`, so `n_obs` sets the limit.

Option, not yet tried on a GPU: take the `R` factor of a QR decomposition of `[X y]`
(whitened) and run the least-squares solve on that. It has `n_linear + 1` rows whatever
`n_obs` is, and gives the same χ² to rounding (checked on a CPU, including collinear
columns). It keeps the SVD, which the solve needs because the trial columns can be
collinear with the base ones, and JAX 0.11.2 does batch the QR on a GPU. Until then, run
profile mode on a CPU.

### Periodogram for 2-d astrometry

`harv.periodogram.periodogram` currently supports `RVData` and
`AlongScanAstrometryData` (both 1-d observables). Absolute and relative astrometry
(2-d position time series) will need a 2-d periodogram variant once those data
and model types exist.

### Absolute and relative astrometry

**In place.** Along-scan epoch astrometry from Gaia DR4 and Hipparcos
(§`read_hipparcos_iad`), on one reference point and `time_ref`, with `FrameOffset` for
the Hipparcos frame and exact perspective acceleration, fixed
(`with_perspective_correction`) or fitted (`PerspectiveAcceleration`)
(§Joint Hipparcos + Gaia epoch fits).

**Not planned: catalog-level astrometry.** Gaia DR2 and DR3 catalog solutions (and the
Hipparcos-Gaia Catalog of Accelerations, HGCA, built from Hipparcos and Gaia EDR3) are
fits to subsets of the observations that DR4 publishes epoch by epoch: DR2 used the first
22 months and EDR3/DR3 the first 34 of DR4's 66. So no catalog value may be combined
with DR4 epoch astrometry, or the HGCA with the Hipparcos IAD, for the same source: the
same measurements would count twice and the posterior would be too narrow. Hipparcos
IAD plus DR4 epoch data carries all of that information and more (the curvature within
each mission). Catalog data would only serve reproducing pre-DR4 fits or sources
without usable DR4 epoch data. If that is ever needed, a catalog solution is a linear
projection of the epoch model, `c = A y` with `A = (Dᵀ W D)⁻¹ Dᵀ W` for the mission's
5-parameter design `D` at its scans, so its design matrix is `A X_epoch` and it stays
linear in the linear parameters; the containers must then refuse it alongside DR4 epoch
data or the IAD of the same source.

**Roadmap**, in order:

1. **RVs with long-baseline astrometry.** Ground-based RVs over decades pin the
   eccentricity and mass that astrometry alone leaves loose (HD 4747 B in the Hipparcos and Gaia tutorial).
   Needs the RV tie with Thiele-Innes astrometry, or the Campbell parameterization.
2. **Hipparcos IAD robustness.** Repair the corrupted records of the 2014 IAD
   (G. M. Brandt et al. 2021, Appendix A; the reader only warns on an `NOB` mismatch
   today), and optionally its error recalibration.
3. **Several companions.** A second companion's pull changes the proper motion across
   the 25-yr Hipparcos-Gaia gap, so sharing `pmra`, `pmdec` needs every such companion
   modelled (e.g. β Pic b and c). Implemented as `KeplerianCompanion` (§Extensions),
   and used for β Pic b and c in the astrometry tutorials; RV and astrometry companions
   are tied with the standard parameterizations. Several corrected blocks are factorized,
   with a correlation diagnostic.
   - **Exact Thiele-Innes prior.** Implemented: `ThieleInnesAstrometry` integrates
     the physical prior's `(U, V)` scale mixture by fixed 2-D quadrature
     (§`ThieleInnesAstrometry`), replacing the earlier zeroth-order
     correction; tests check it against brute-force integration
     over `(a₀, ω, Ω, cos i)`. `AugmentedThieleInnesAstrometry` samples `(U, V)`
     instead. Settled by a time-to-ESS benchmark of the three parameterizations
     (§`ThieleInnesAstrometry`, Trade-offs): `"exact"` stays the default. The
     rejection sampler runs the quadrature only for draws that can matter
     (`skip_negligible_samples`, §Algorithm). Sampling `V` while integrating `U` is
     not planned for now, because in the regimes it could speed up,
     `AugmentedThieleInnesAstrometry`, `ThieleInnesAstrometry` on partial orbits, or
     NUTS already reach the target ESS about as fast, and it would add a second code
     path to the sampler.
4. **Relative astrometry** (separation and position angle, or offsets, of an imaged
   companion from its host). The relative orbit is linear in its Thiele-Innes
   constants. For a companion too faint to move the photocenter, the host's reflex orbit is the relative
   one times `−M_B / (M_A + M_B)`, so sampling that mass fraction keeps one set of
   Thiele-Innes constants linear and shared between the two data types.
5. **2-d absolute astrometry** (RA/Dec time series from ground-based or HST imaging):
   two rows per epoch on the same linear model, with a `FrameOffset`-like nuisance per
   instrument.
6. **2-d periodogram** for 4 and 5 (§Periodogram for 2-d astrometry).
7. **Observer line-of-sight term** in the perspective correction (about `|ξ| ϖ`; needs
   the observer's ephemeris, which along-scan data do not carry).
8. **Gaia RUWE / UEVA** as an extra, non-linear likelihood term, only if a case study
   needs it.
9. **Luminous companions** with different photocenters in Hp and G (§Future: luminous
   companions).

### Source motion models (`harv.simulate.source`)

`simulate/source.py` contains an incomplete `AbstractSource` hierarchy for modeling
astrometric source motion (linear proper motion, small-angle approximation,
accelerated motion from a Keplerian companion). Not yet functional.

### Pluggable trend basis

The current `MonomialTrend` extension uses a monomial basis. To support alternative
bases (Chebyshev, B-splines), replace with a `TrendBasis` protocol:

```
class TrendBasis(Protocol):
    n_basis: int
    names: tuple[str, ...]          # one per output column
    def __call__(
        self, times: jax.Array, time_ref: float,
    ) -> jax.Array:                 # (n_obs, n_basis)
        ...
```

**Key contract**: The basis must NOT include a constant column (order 0), since that
role is already filled by `v_sys` / `ra0` / `dec0`.

### JIT compile time (TTFX)

First-call JIT compile time is measured per parameterization by the benchmark
harness (`docs/benchmarks/rejection.md`, "First-call compile cost") as `cold - warm` against a
cleared JIT cache. It has not yet been *optimized*. Potential approaches: smaller
pytrees, pre-compilation of hot paths, compile-time caching.

Compile cost is paid once per distinct input shape, so it amortizes to nothing in a
population loop over sources with identical data shapes, and can dominate a one-off
fit.

______________________________________________________________________

## API sketch

The intended user-facing interface for common use cases:

```python
import jax
import numpyro.distributions as dist
from unxt import Q
from harv.data import RVData
from harv.distributions import QD
from harv.models import RVModel, AlongScanAstrometryModel, JointModel
from harv.models import Jitter, MultiSurveyOffset
from harv.models import HarvPrior
from harv.samplers import NumpyroSampler, RejectionSampler

# --- Minimal RV-only case ---
import harv.models as hm

data = RVData(time, rv, rv_err)
prior = hm.StandardRV().default_prior(
    period_min=Q(50, "day"),
    period_max=Q(1000, "day"),
    sigma_K0=Q(30, "km/s"),
    sigma_v0=Q(10, "km/s"),
)
sampler = RejectionSampler(prior, RVModel())
samples = sampler.run(data, key=jax.random.key(0), n_prior_samples=500_000)

# With max posterior samples:
samples = sampler.run(
    data, key=jax.random.key(0), n_prior_samples=500_000, max_posterior_samples=128
)

# --- Evidence for a companion: Bayes factor against the null model ---
null, null_prior = hm.null_model(RVModel(), prior)  # constant v_sys, same v_sys prior
kw = dict(
    key=jax.random.key(0),
    n_prior_samples=500_000,
    max_posterior_samples=128,
    return_evidence_stats=True,
)
ln_bf = (
    RejectionSampler(prior, RVModel()).run(data, **kw).metadata["ln_Z_int"]
    - RejectionSampler(null_prior, null).run(data, **kw).metadata["ln_Z_int"]
)

# --- RV with custom extensions and parameterization ---
from harv.models import SqrtEccRV

sampler = RejectionSampler(
    prior,
    RVModel(parameterization=SqrtEccRV(), extensions=(Jitter(obs_unit="km/s"),)),
)
samples = sampler.run(data, key=jax.random.key(0), n_prior_samples=500_000)

# --- Periodogram-informed interim period prior ---
import harv.periodogram as hp

# The periodogram runs a Kepler-free Fourier model; its priors are explicit:
fourier_prior = hm.FourierRV(n_terms=2).default_prior(
    period_min=Q(2, "day"),
    period_max=Q(2000, "day"),
    sigma_amp=Q(30, "km/s"),
    sigma_v0=Q(10, "km/s"),
)
result = hp.periodogram(
    data, prior=fourier_prior, period_min=Q(2, "day"), period_max=Q(2000, "day")
)
prior = hm.StandardRV().default_prior(
    period=hp.tempered_period_prior(
        result, beta=1.0, floor=0.1
    ),  # or peak_period_prior
    sigma_K0=Q(30, "km/s"),
    sigma_v0=Q(10, "km/s"),
)
samples = RejectionSampler(prior, RVModel()).run(
    data, key=jax.random.key(0), n_prior_samples=100_000
)
samples = hp.attach_interim_period_prior(  # for population reweighting
    samples, prior.nonlinear_priors["period"]
)

# --- Gaia astrometry only ---
prior = hm.StandardAstrometry().default_prior(
    period_min=Q(0.3, "yr"),
    period_max=Q(10, "yr"),
    sigma_a0=Q(1e3, "AU"),
    sigma_parallax=Q(100.0, "mas"),
    sigma_pos=Q(1e3, "mas"),
    sigma_vtan=Q(200, "km/s"),
)
sampler = RejectionSampler(prior, AlongScanAstrometryModel())
samples = sampler.run(gaia_data, key=jax.random.key(0), n_prior_samples=1_000_000)

# --- Joint astrometry + RV ---
# All linear-prior keys must be qualified ("rv.rv_semiamp", "astro.parallax", etc.)
joint = JointModel.for_rv_and_astrometry(
    components={
        "rv": RVModel(extensions=(Jitter(obs_unit="km/s"),)),
        "astro": AlongScanAstrometryModel(),
    },
)
# No "rv.rv_semiamp" prior: K is tied to the astrometric orbit (unseen companion).
# Give "rv.rv_semiamp" a prior to fit K freely instead.
sampler = RejectionSampler(joint_prior, joint)
samples = sampler.run(
    SourceData(rv=rv_data, astro=gaia_data),
    key=jax.random.key(0),
    n_prior_samples=1_000_000,
)

# --- MCMC continuation ---
mcmc_sampler = NumpyroSampler(prior, RVModel())
mcmc_samples = mcmc_sampler.run(
    data,
    init_samples=samples.wrap_angles(),
    num_chains=4,
    num_warmup=500,
    num_samples=2000,
    key=jax.random.key(42),
)

# --- Post-sampling analysis ---
mcmc_samples["period"]  # Quantity in data time units
mcmc_samples["eccentricity"]  # dimensionless array
mcmc_samples.median("rv_semiamp")  # median semi-amplitude
mcmc_samples.summary()  # dict of all statistics
mcmc_samples.plot_corner()  # arviz corner plot
harv.plot.plot_rv(mcmc_samples, data)  # RV curve with data overlay
harv.plot.plot_astrometry(mcmc_samples.map_sample(), gaia_data)  # single sample

from harv.io import save_sampler  # `harv.io` is not imported by `harv`

save_sampler("sampler.pkl", sampler)  # persist sampler
mcmc_samples.to_hdf5("out.h5")  # persistence
```
