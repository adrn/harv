# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `harv.io.read_hipparcos_iad` reads Hipparcos 2007 intermediate astrometric data as `AlongScanAstrometryData`, for fits of Hipparcos alone or jointly with *Gaia* epoch astrometry. A new tutorial fits HD 4747 this way.
- `AlongScanAstrometryData.reference` records the sky position the along-scan data are measured from, and `with_reference(ra, dec)` moves the data to another one.
- `AlongScanAstrometryData.with_perspective_correction` removes the perspective acceleration caused by a known radial velocity. Call it after `with_reference`, which raises on corrected data. The `PerspectiveAcceleration` extension instead fits the radial proper motion `mu_r`, so astrometry alone can measure a radial velocity (see the new 61 Cygni case study).
- `FrameOffset` extension: a position and proper-motion offset between one dataset's reference frame and the others', e.g. Hipparcos relative to *Gaia*. Its `time_unit` must match the model's `pm_time_unit`.
- `harv.models.null_model(model, prior)` returns the no-companion version of a model and its prior, for Bayes factors. It keeps the extensions, except that every `KeplerianCompanion` is dropped. `RejectionSampler` evaluates a model with nothing left to sample exactly.
- `NumpyroSampler.inverse_mass_matrix(sample, data)` returns a dense inverse mass matrix from the curvature at the posterior mode, to start NUTS from through `kernel_kwargs`.
- `max_samples_in_memory` option on `RejectionSampler`: draw and evaluate a larger prior library in chunks of this size, so that it does not have to fit in memory.
- `PeriodicUniform` distribution (`harv.stats`): a uniform prior on an angle or phase whose two ends are joined for NUTS.
- `time_span` property on datasets and containers: the time baseline of the data.
- `harv.io.read_bhumi_astrometry` and `harv.io.read_bhumi_rv` read Gaia DR4 epoch astrometry and epoch radial velocities from an HDF5 file downloaded from [Bhumi](https://bhumi.flatironinstitute.org).
- `MultiSurveyJitter` extension for a separate jitter term per instrument in multi-survey fits, with `MultiSurveyJitter.from_source_data` and `MultiSurveyJitter.priors` helpers. `plot_rv` uses each instrument's own jitter for its error bars.
- `build_instrument_index` helper and `SourceData.instrument_index_by_type` for building the per-observation instrument index.
- New section in the RV tutorial on multi-survey jitter.
- `n_requested_samples` option on `RejectionSampler.run` and `run_with_samples`: draw the prior library in doubling chunks and stop once that many samples are accepted, like The Joker's `iterative_rejection_sample`.
- `ThieleInnesRV`, a linear RV parameterization: the amplitudes `rv_kcosw`, `rv_ksinw` and `v_sys` are linear, so only `period`, `eccentricity` and `phase_peri` are sampled. Its prior is exactly `StandardRV`'s (half-normal `K` with the period-dependent scale, uniform `arg_peri`), applied as an exact correction to a Gaussian reference prior on the amplitudes, and posterior draws are exact. Convert to and from `StandardRV` with `harv.samplers.conversion` (`samples.convert_parameterization`). It needs both amplitudes marginalized: sampling them, `numpyro_model(..., marginalized=False)`, or an `extra_model` that leaves either amplitude unset and unmarginalized (with or without linear priors), raises `ValueError`. A near-singular amplitude covariance is floored at `10⁻¹⁴` of its largest variance, so the correction stays finite.
- `AugmentedThieleInnesAstrometry`, a third astrometry parameterization with the same prior as `StandardAstrometry` and `ThieleInnesAstrometry`. It samples the two mixture variables of the exact orientation prior (`ti_u_mixture`, `ti_v_mixture`, both uniform on (0, 1)) instead of integrating them, so a likelihood call costs as much as a plain Gaussian marginalization, with five sampled parameters instead of three. Its linear orbit amplitudes are the circular components of the Thiele-Innes constants (`ti_z_plus_real`, `ti_z_plus_imag`, `ti_z_minus_real`, `ti_z_minus_imag`). Convert its samples to `ThieleInnesAstrometry` or `StandardAstrometry` with `samples.convert_parameterization`.
- `MixtureScaledSemiMajorAxisPrior`, the amplitude prior of `AugmentedThieleInnesAstrometry`: `PeriodDependentSemiMajorAxisPrior` with its scale multiplied by `u sin(π v / 2)` or `u cos(π v / 2)`, for `u` = `ti_u_mixture` and `v` = `ti_v_mixture`.
- `KeplerianCompanion` extension: one more Keplerian companion in an RV model (wrapping `ThieleInnesRV` or `StandardRV`) or an along-scan astrometry model (wrapping `ThieleInnesAstrometry`, `AugmentedThieleInnesAstrometry` or `StandardAstrometry`), with parameters suffixed `_<name>` (e.g. `period_b`, `ti_A_b`) and `KeplerianCompanion.default_prior`. The companion gets the same exact amplitude prior as the model's own orbit. With two or more corrected blocks the correction is factorized: each block's correction uses that block's marginal posterior, which is exact when the blocks are uncorrelated and approximate otherwise. `AugmentedThieleInnesAstrometry` orbits need no correction, so they stay exact when the orbits are correlated. `AbstractComponentModel.corrected_block_correlation` (and the same method on `JointModel`) reports the largest posterior correlation between blocks, and the rejection and NUTS samplers warn once per run when it exceeds 0.5. `PeriodDependentKPrior` and `PeriodDependentSemiMajorAxisPrior` gain a `suffix` field so they read a companion's `period_b` and `eccentricity_b`; `MixtureScaledSemiMajorAxisPrior` follows them.
- Derived quantities for every companion: `samples.companion("b")` returns one extra companion's samples under bare names, so `companion_mass`, `thiele_innes_to_campbell`, `phase_coverage`, etc. work on it; `samples.companion_names` lists them, and `samples["time_peri_b"]`, `samples["inclination_b"]`, `samples["semi_major_axis_AU_b"]`, `samples["binary_mass_function_b"]` and `samples["log10_period_b"]` work directly.
- `JointModel.for_rv_and_astrometry` shares and ties every companion that has a `KeplerianCompanion` of the same name in both the RV and the astrometry component (`K_b = c_b a_b`). Both must wrap the standard parameterizations (`TypeError` otherwise). `tied(..., suffix="_b")` declares such a tie by hand. `Samples.wrap_angles`, `Samples.with_astrometric_mirror` and the mixed-sign warm-start warning treat each companion's orbit on its own.
- `fixed_params` argument of `periodogram`: values for the extensions' nonlinear parameters, held fixed in the trial and base models. With a `KeplerianCompanion` this searches for one more companion next to a known one; it also allows a fixed `Jitter`.
- `companions` argument of `simulate_rv_sb1_data`, `simulate_rv_multi_survey_data` and `simulate_gaia_epoch_astrometry`, to add more orbits to simulated data.
- New astrometry tutorial that fits β Pic b and c together with Hipparcos and *Gaia* DR4 data.
- `harv.models` now has every public model, parameterization, extension and prior name, e.g. `harv.models.ThieleInnesAstrometry` and `harv.models.PeriodDependentKPrior`, so the deeper imports are no longer needed. `harv` itself now has every parameterization and `SystemData`, and `harv.kepler` has the conversion functions of `harv.kepler.orbits`, such as `campbell_from_thiele_innes`.
- `LinearPosterior` and a wider prior-correction hook on `AbstractParameterization`: `linear_log_prior_correction` now receives the full Gaussian conditional posterior (a `LinearPosterior`) instead of its mean, and the new `sample_linear_posterior` draws the linear parameters under the corrected prior.

### Changed

- `GaiaAstrometryData` and `GaiaAstrometryModel` are renamed `AlongScanAstrometryData` and `AlongScanAstrometryModel`, since they also describe Hipparcos data. The old names still work as aliases, and saved `Samples` load under the new name.
- The other astrometry names drop "Gaia" for the same reason: `StandardGaiaAstrometry`, `ThieleInnesGaiaAstrometry` and `FourierGaiaAstrometry` are now `StandardAstrometry`, `ThieleInnesAstrometry` and `FourierAstrometry`; `JointModel.for_rv_and_gaia` is `for_rv_and_astrometry`; and `plot_gaia_astrometry` and `plot_gaia_sky_orbit` in `harv.plot` are `plot_astrometry` and `plot_sky_orbit`. The old names still work as aliases, without a warning, and saved samplers that name the old classes find the new ones. The aliases will be deprecated in the future.
- The default priors on `arg_peri`, `lon_asc_node`, `mean_longitude` and `phase_peri` are `PeriodicUniform` instead of `Uniform`. The prior is the same and rejection sampling gives identical results, but NUTS chains now cross from one end of the interval to the other instead of stopping there. `NumpyroSampler.run` also gives each of these parameters its own dense mass-matrix block, unless `kernel_kwargs` has `dense_mass` or `inverse_mass_matrix`.
- `NumpyroSampler.optimize` refines all samples in one compiled, vectorized solve instead of one at a time, so many samples cost little more than one. It never returns a point worse than its warm start, and it raises `ValueError` for a warm start whose log density is not finite.
- Marginalizing the linear parameters is faster for data with uncorrelated errors, most of all for many observations, and the Kepler solver is faster on CPUs.
- **Breaking:** along-scan datasets in one `SourceData` must have the same `reference` and the same perspective-correction epoch (`ValueError` otherwise).
- **Breaking:** an extension parameter named in `JointModel`'s `shared_params` or `shared_linear_params` is now one parameter with one bare key (`mu_r`, not `a.mu_r` and `b.mu_r`), so its prior is given once.
- **Breaking:** a `QD` prior on a nonlinear extension parameter that declares a unit must be in that unit (`ValueError` otherwise). Before, the unit was ignored.
- **Breaking:** `FourierRV(n_terms=0)` and `FourierAstrometry(n_terms=0)` no longer have a `period` parameter.
- `NumpyroSampler.run` raises `ValueError` for a key in `extra_init_params` that is not a sampled parameter, instead of ignoring it.
- `RejectionSampler.run_with_samples` on an HDF5 file reads the library in batches, so the file can be larger than memory. For the same key, it accepts different rows than before.
- `Samples.binary_mass_function`, `semi_major_axis_AU`, `companion_mass` and `samples["inclination"]` accept Thiele-Innes samples (`ti_*`, `ti_z_*`, or `rv_kcosw` and `rv_ksinw`) without converting them first. Such samples now list these derived keys in `keys()`, so they also appear in the default `median()`, `summary()` and `plot_corner()`. For joint RV and *Gaia* samples with Thiele-Innes astrometry, `companion_mass` and `minimum_companion_mass` now return the astrometric mass and ignore `sin_i`, as they already did for `StandardAstrometry`; before, they used the RV mass function.
- **Breaking:** `ThieleInnesAstrometry` now applies the exact physical prior by default: uniform `arg_peri` and `lon_asc_node`, isotropic inclination (uniform `cos_i`) and a half-normal `semi_major_axis`, the same prior as `StandardAstrometry`. The new `orientation_prior` argument selects it: `"exact"` (the default) or `"gaussian"`, the old default. Before, the correction was off by default and only reachable through `from_data` or by setting `a_floor`. The old correction was an approximation evaluated at the conditional mean; the new one integrates the prior exactly, so the two parameterizations now give the same evidence.
  - Evidence values change: by about 2-3 in ln Z relative to the old approximate correction, and by up to several relative to the plain Gaussian prior on the Thiele-Innes constants. Posterior orbit samples change accordingly.
  - To keep the old Gaussian-prior behavior, pass `ThieleInnesAstrometry(orientation_prior="gaussian")`.
  - A `ThieleInnesAstrometry` sampler saved with `save_sampler` in v0.2.0 loads with `orientation_prior="gaussian"`, the prior it had. One saved with `apply_jacobian_correction=True` raises `ValueError`.
  - The correction is a fixed ~4.4·10³-node quadrature, within 10⁻⁴ nats of brute force even for strong correlations between the constants and orbits many `sigma_a0` out. It makes a Thiele-Innes likelihood evaluation about 15 times costlier in a large `vmap` (the rejection sampler) and its gradient about 8 times. `orientation_prior="gaussian"` is as fast as before but keeps the Gaussian prior; `AugmentedThieleInnesAstrometry` is as fast with the exact prior.
  - With the correction on, all four `ti_*` constants must be marginalized under the default zero-mean, equal-scale Gaussian priors. Sampling any of them, `numpyro_model(..., marginalized=False)`, an `extra_model` that leaves some unset and unmarginalized, or overriding only some of the four priors now raises (`ValueError` / `TypeError`) instead of silently using the Gaussian prior. A mixture prior on any marginalized parameter, or more than one truncated one, raises `NotImplementedError`.
  - In a `JointModel` with shared or tied linear parameters, at most one component may apply a prior correction, and nothing may be tied into such a component (`NotImplementedError`). Since the correction is now on by default, this applies to `ThieleInnesAstrometry` components unless they pass `orientation_prior="gaussian"`.
- Explicit evaluation without `linear_priors`, for every parameterization (these used to give wrong results without an error):
  - `log_prob` uses the linear values in the values dict when `linear_values` is not given. It used to ignore them and use 0.
  - Through `JointModel` it uses each component's values, shared ones included, instead of 0 for all, and applies the model's default ties: `JointModel.for_rv_and_astrometry(...).log_prob(values, data, marginalized_names=())` uses `K = c a` instead of the given (or a zero) `K`.

### Fixed

- NUTS runs through `NumpyroSampler.run` no longer carry a spurious flat dimension for each marginalized linear parameter. Those made every tree run to its maximum depth, so runs were many times slower than needed; the draws themselves were correct.
- A `Delta` prior on a nonlinear parameter now fixes it in `NumpyroSampler`. Before, it was sampled, and the run failed.
- `summary()`, `median()`, `plot_corner()` and `to_arviz()` no longer fail on joint samples with namespaced parameters such as `rv.jitter`, and the derived masses work on joint samples whose inputs are unambiguous.
- `NumpyroSampler.optimize` no longer ends at a point with an infinite loss (e.g. an overflowing jitter) when BFGS's line search fails. jax's BFGS can report the loss of a different point than the one it returns, and the restart loop trusted it; it now evaluates the loss itself and recovers from the failure.
- A truncated linear prior whose box lies far in the upper tail of the prior or of the conditional posterior (e.g. a positive parallax whose conditional mean is tens of σ below 0) no longer gives `log_prob = -inf` or NaN gradients: the box mass is now computed in the tail away from the mass, so it stays finite down to ~`e^-10^299`, and a box with no mass is `-inf` with a finite gradient, never NaN. Draws there were rejected outright before; they now get their (tiny) correct weight.

### Removed

- The `apply_jacobian_correction` argument of `ThieleInnesAstrometry` (in v0.2.0): use `orientation_prior` instead, `"exact"` for `True` and `"gaussian"` for `False`. Passing the old name raises `TypeError`.
- `ThieleInnesAstrometry.from_data`: use `ThieleInnesAstrometry()` (or `ThieleInnesAstrometry(orientation_prior="gaussian")`). The exact prior derives nothing from the data.
- The `a_floor`, `sin2i_floor` and `log_uniform_in_a` arguments of `ThieleInnesAstrometry`. They configured the old approximate correction; the exact prior needs no floors. Drop them from constructor calls.

## [0.2.0] - (2026-11-30)

## [0.1.0] - (2026-11-25)

- First release
