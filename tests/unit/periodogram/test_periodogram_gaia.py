"""Unit tests for the Gaia astrometry and joint paths of harv.periodogram."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from unxt import Q, ustrip

import harv.models as hm
import harv.periodogram as hp
from harv.data import SourceData
from harv.models.extensions import FrameOffset, PerspectiveAcceleration
from harv.simulate import simulate_gaia_epoch_astrometry, simulate_rv_sb1_data

P_TRUE = Q(100.0, "day")


def _gaia_prior(n_terms: int = 2):
    """Explicit Fourier prior for the Gaia periodogram."""
    return hm.FourierAstrometry(n_terms=n_terms).default_prior(
        period_min=Q(1.0, "day"),
        period_max=Q(5000.0, "day"),
        sigma_amp=Q(20.0, "mas"),
        sigma_pos=Q(500.0, "mas"),
        sigma_pm=Q(500.0, "mas/yr"),
        sigma_parallax=Q(500.0, "mas"),
    )


def _rv_prior(n_terms: int = 2):
    return hm.FourierRV(n_terms=n_terms).default_prior(
        period_min=Q(1.0, "day"),
        period_max=Q(5000.0, "day"),
        sigma_amp=Q(30.0, "km/s"),
        sigma_v0=Q(50.0, "km/s"),
    )


def _sim_gaia(seed: int = 3, **kwargs: object):
    defaults: dict[str, object] = {
        "n_obs": 80,
        "period": P_TRUE,
        "eccentricity": 0.2,
        "semi_major_axis": Q(2.0, "mas"),
        "parallax": Q(20.0, "mas"),
        "mu_alpha": Q(15.0, "mas/yr"),
        "mu_delta": Q(-8.0, "mas/yr"),
        "al_error": Q(0.05, "mas"),
    }
    defaults.update(kwargs)
    return simulate_gaia_epoch_astrometry(seed=seed, **defaults)


def _peak_within_grid_steps(result, p_true, n_steps: int = 2) -> bool:
    f = ustrip("1/day", result.frequency)
    df = float(f[1] - f[0])
    f_true = 1.0 / float(ustrip("day", p_true))
    f_peak = float(f[jnp.argmax(result.delta_ln_likelihood)])
    return abs(f_peak - f_true) < n_steps * df


class TestGaiaRecovery:
    def test_orbit_recovery(self):
        data, _ = _sim_gaia()
        result = hp.periodogram(data, prior=_gaia_prior(), period_min=Q(20.0, "day"))
        assert _peak_within_grid_steps(result, P_TRUE)

    def test_scan_law_and_parallax_suppression(self):
        """With no orbit, parallax + proper motion produce no periodogram peak.

        The five base astrometric columns appear in both the base and
        trial-period models, so their power must cancel — in particular there
        must be no spurious peak near one year from the parallax signal.
        """
        data, _ = _sim_gaia(semi_major_axis=Q(0.0, "mas"))
        result = hp.periodogram(data, prior=_gaia_prior(), period_min=Q(20.0, "day"))
        assert float(jnp.max(result.delta_ln_likelihood)) < 5.0
        # Specifically check the region around 1 year:
        p = ustrip("day", result.period)
        near_year = (p > 300.0) & (p < 430.0)
        assert float(jnp.max(result.delta_ln_likelihood[near_year])) < 5.0


class TestJoint:
    def test_joint_source_data(self):
        gaia_data, _ = _sim_gaia()
        rv_data, _ = simulate_rv_sb1_data(
            seed=11,
            n_obs=30,
            period=P_TRUE,
            eccentricity=0.2,
            rv_semiamp=Q(5.0, "km/s"),
            rv_err=Q(0.3, "km/s"),
        )
        source = SourceData(gaia=gaia_data, rv=rv_data)
        priors = {"gaia": _gaia_prior(), "rv": _rv_prior()}
        result = hp.periodogram(source, prior=priors, period_min=Q(20.0, "day"))

        assert result.per_dataset is not None
        assert set(result.per_dataset) == {"gaia", "rv"}
        total = result.per_dataset["gaia"] + result.per_dataset["rv"]
        assert jnp.allclose(result.delta_ln_likelihood, total, atol=1e-3)
        assert _peak_within_grid_steps(result, P_TRUE)

    def test_joint_peak_at_least_single_dataset(self):
        """The summed Δ at the true period exceeds each dataset's alone."""
        gaia_data, _ = _sim_gaia()
        rv_data, _ = simulate_rv_sb1_data(
            seed=11,
            n_obs=30,
            period=P_TRUE,
            eccentricity=0.2,
            rv_semiamp=Q(5.0, "km/s"),
            rv_err=Q(0.3, "km/s"),
        )
        source = SourceData(gaia=gaia_data, rv=rv_data)
        f = hp.frequency_grid(source, period_min=Q(20.0, "day"))
        priors = {"gaia": _gaia_prior(), "rv": _rv_prior()}
        result = hp.periodogram(source, f, prior=priors)
        i_true = jnp.argmin(
            jnp.abs(ustrip("1/day", f) - 1.0 / float(ustrip("day", P_TRUE)))
        )
        joint_val = float(result.delta_ln_likelihood[i_true])
        for delta in result.per_dataset.values():
            assert joint_val >= float(delta[i_true]) - 1e-3


def test_profile_mode_runs_on_gaia():
    """The 5-column astrometric base model through the profile path."""
    data, _ = _sim_gaia()
    result = hp.periodogram(data, prior=False, period_min=Q(20.0, "day"))
    assert result.statistic == "profile"
    assert result.delta_ln_likelihood.shape == result.frequency.shape
    assert bool(jnp.all(jnp.isfinite(result.delta_ln_likelihood)))


class TestJitVmap:
    """Gaia periodogram under ``jax.vmap`` over sources.

    The callable-amplitude-prior path (``sigma_a0``/``period_ref`` plus
    ``prior_params``) resolves priors inside the trace, so it is covered here
    rather than only in the RV tests.
    """

    def test_vmap_callable_prior(self):
        with jax.enable_x64(new_val=True):
            grid = hp.frequency_grid(
                time_span=Q(2000.0, "day"), period_min=Q(20.0, "day"), n_grid=64
            )
            prior = hm.FourierAstrometry(n_terms=2).default_prior(
                period_min=Q(20.0, "day"),
                period_max=Q(2000.0, "day"),
                sigma_a0=Q(0.1, "AU"),
                period_ref=Q(1.0, "yr"),
                sigma_pos=Q(500.0, "mas"),
                sigma_pm=Q(500.0, "mas/yr"),
                sigma_parallax=Q(500.0, "mas"),
            )
            kw = {"prior": prior, "prior_params": {"parallax": Q(20.0, "mas")}}

            sources = [_sim_gaia(seed=s)[0] for s in range(3)]
            run = jax.jit(jax.vmap(lambda d: hp.periodogram(d, grid, **kw)))
            got = run(jax.tree.map(lambda *xs: jnp.stack(xs), *sources))

            assert got.delta_ln_likelihood.shape == (3, grid.shape[0])
            for i, d in enumerate(sources):
                want = hp.periodogram(d, grid, **kw)
                np.testing.assert_allclose(
                    got.delta_ln_likelihood[i],
                    want.delta_ln_likelihood,
                    rtol=1e-8,
                    atol=1e-8,
                )


def test_frame_offset_in_another_time_unit():
    """The column's time unit cannot change a profile periodogram."""
    data, _ = simulate_gaia_epoch_astrometry(
        seed=5,
        n_obs=40,
        period=Q(300.0, "day"),
        eccentricity=0.0,
        semi_major_axis=Q(1.0, "mas"),
        inclination=Q(50.0, "deg"),
        parallax=Q(10.0, "mas"),
        al_error=Q(0.1, "mas"),
    )
    grid = Q(jnp.linspace(1 / 500, 1 / 100, 20), "1/day")
    day, yr = (
        hp.periodogram(
            data,
            grid,
            prior=False,
            extensions=(FrameOffset(epoch=data.time_ref, time_unit=unit),),
        )
        for unit in ("day", "yr")
    )
    np.testing.assert_allclose(
        day.delta_ln_likelihood, yr.delta_ln_likelihood, rtol=1e-6
    )


def test_perspective_acceleration_refuses_corrected_data():
    """The scan drops the correction's epoch, but not that there was one."""
    data, _ = _sim_gaia()
    kwargs = {
        "prior": False,
        "period_min": Q(20.0, "day"),
        "extensions": (PerspectiveAcceleration(),),
        "fixed_params": {"mu_r": 1e-6},
    }
    result = hp.periodogram(data, **kwargs)
    assert jnp.all(jnp.isfinite(result.delta_ln_likelihood))
    corrected = data.with_perspective_correction(Q(100.0, "km/s"), Q(20.0, "mas"))
    with pytest.raises(ValueError, match="already corrected"):
        hp.periodogram(corrected, **kwargs)
