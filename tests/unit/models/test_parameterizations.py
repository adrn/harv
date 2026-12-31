"""Unit tests for RV and astrometry parameterizations."""

import jax
import jax.numpy as jnp

from harv.kepler.orbits import thiele_innes_unit
from harv.models.extensions.base import ParamInfo
from harv.models.parameterizations.base import (
    AbstractParameterization,
    LinearPosterior,
)
from harv.models.parameterizations.gaia import (
    StandardAstrometry,
    ThieleInnesAstrometry,
)
from harv.models.parameterizations.rv import StandardRV


def _post(linear_map):
    """A mean-only LinearPosterior."""
    names = tuple(linear_map)
    mean = (
        jnp.stack([jnp.asarray(linear_map[n]) for n in names])
        if names
        else jnp.zeros(0)
    )
    return LinearPosterior(names, mean, None, None)


class TestStandardRV:
    def test_params_names(self):
        p = StandardRV()
        names = [pi.name for pi in p.params()]
        assert names == [
            "period",
            "eccentricity",
            "phase_peri",
            "arg_peri",
            "rv_semiamp",
            "v_sys",
        ]

    def test_nonlinear_linear_split(self):
        p = StandardRV()
        nl = p.nonlinear_params()
        lin = p.linear_params()
        assert len(nl) == 4
        assert len(lin) == 2
        assert all(not pi.linear for pi in nl)
        assert all(pi.linear for pi in lin)

    def test_params_returns_paraminfo(self):
        p = StandardRV()
        for pi in p.params():
            assert isinstance(pi, ParamInfo)

    def test_design_matrix_shape(self):
        p = StandardRV()
        n_obs = 10
        key = jax.random.key(42)
        sin_f = jax.random.normal(key, (n_obs,))
        cos_f = jax.random.normal(key, (n_obs,))
        nonlinear_values = {"eccentricity": 0.3, "arg_peri": 0.5}
        X = p.design_matrix(sin_f, cos_f, nonlinear_values)
        assert X.shape == (n_obs, 2)

    def test_design_matrix_second_col_ones(self):
        p = StandardRV()
        n_obs = 5
        sin_f = jnp.zeros(n_obs)
        cos_f = jnp.ones(n_obs)
        nonlinear_values = {"eccentricity": 0.0, "arg_peri": 0.0}
        X = p.design_matrix(sin_f, cos_f, nonlinear_values)
        # Second column (v_sys) should always be ones
        assert jnp.allclose(X[:, 1], 1.0)

    def test_design_matrix_jit(self):
        p = StandardRV()
        sin_f = jnp.array([0.1, 0.2, 0.3])
        cos_f = jnp.array([0.9, 0.8, 0.7])
        nonlinear_values = {"eccentricity": 0.2, "arg_peri": 1.0}

        @jax.jit
        def fn(sf, cf):
            return p.design_matrix(sf, cf, nonlinear_values)

        X = fn(sin_f, cos_f)
        assert X.shape == (3, 2)

    def test_eqx_module_no_leaves(self):
        """StandardRV should be an eqx.Module with no dynamic leaves."""
        p = StandardRV()
        leaves, _ = jax.tree.flatten(p)
        assert leaves == []


class TestStandardAstrometry:
    def test_params_names(self):
        p = StandardAstrometry()
        names = [pi.name for pi in p.params()]
        assert names == [
            "period",
            "eccentricity",
            "phase_peri",
            "arg_peri",
            "lon_asc_node",
            "cos_i",
            "ra0",
            "dec0",
            "pmra",
            "pmdec",
            "parallax",
            "semi_major_axis",
        ]

    def test_nonlinear_linear_split(self):
        p = StandardAstrometry()
        nl = p.nonlinear_params()
        lin = p.linear_params()
        assert len(nl) == 6
        assert len(lin) == 6
        assert all(not pi.linear for pi in nl)
        assert all(pi.linear for pi in lin)

    def test_design_matrix_shape(self):
        p = StandardAstrometry()
        n_obs = 15
        key = jax.random.key(0)
        sin_f = jax.random.normal(key, (n_obs,))
        cos_f = jax.random.normal(key, (n_obs,))
        dt = jax.random.uniform(key, (n_obs,))
        sin_psi = jax.random.normal(key, (n_obs,))
        cos_psi = jax.random.normal(key, (n_obs,))
        parallax_factor = jax.random.uniform(key, (n_obs,))
        nonlinear_values = {
            "eccentricity": 0.3,
            "arg_peri": 0.5,
            "lon_asc_node": 1.0,
            "cos_i": 0.8,
        }
        X = p.design_matrix(
            sin_f, cos_f, dt, sin_psi, cos_psi, parallax_factor, nonlinear_values
        )
        assert X.shape == (n_obs, 6)

    def test_design_matrix_jit(self):
        p = StandardAstrometry()
        n = 5
        key = jax.random.key(1)
        sin_f = jax.random.normal(key, (n,))
        cos_f = jax.random.normal(key, (n,))
        dt = jax.random.uniform(key, (n,))
        sin_psi = jax.random.normal(key, (n,))
        cos_psi = jax.random.normal(key, (n,))
        pf = jax.random.uniform(key, (n,))
        nonlinear_values = {
            "eccentricity": 0.1,
            "arg_peri": 0.0,
            "lon_asc_node": 0.0,
            "cos_i": 1.0,
        }

        @jax.jit
        def fn(sf, cf, _dt, sp, cp, _pf):
            return p.design_matrix(sf, cf, _dt, sp, cp, _pf, nonlinear_values)

        X = fn(sin_f, cos_f, dt, sin_psi, cos_psi, pf)
        assert X.shape == (n, 6)

    def test_static_registered(self):
        p = StandardAstrometry()
        leaves, _ = jax.tree.flatten(p)
        assert leaves == []


class TestThieleInnesAstrometry:
    def test_params_names(self):
        p = ThieleInnesAstrometry()
        names = [pi.name for pi in p.params()]
        assert names == [
            "period",
            "eccentricity",
            "phase_peri",
            "ra0",
            "dec0",
            "pmra",
            "pmdec",
            "parallax",
            "ti_A",
            "ti_B",
            "ti_F",
            "ti_G",
        ]

    def test_nonlinear_linear_split(self):
        p = ThieleInnesAstrometry()
        nl = p.nonlinear_params()
        lin = p.linear_params()
        assert len(nl) == 3
        assert len(lin) == 9
        assert all(not pi.linear for pi in nl)
        assert all(pi.linear for pi in lin)

    def test_design_matrix_shape(self):
        p = ThieleInnesAstrometry()
        n_obs = 15
        key = jax.random.key(0)
        sin_f = jax.random.normal(key, (n_obs,))
        cos_f = jax.random.normal(key, (n_obs,))
        dt = jax.random.uniform(key, (n_obs,))
        sin_psi = jax.random.normal(key, (n_obs,))
        cos_psi = jax.random.normal(key, (n_obs,))
        parallax_factor = jax.random.uniform(key, (n_obs,))
        nonlinear_values = {"eccentricity": 0.3}
        X = p.design_matrix(
            sin_f, cos_f, dt, sin_psi, cos_psi, parallax_factor, nonlinear_values
        )
        assert X.shape == (n_obs, 9)

    def test_design_matrix_jit(self):
        p = ThieleInnesAstrometry()
        n = 5
        key = jax.random.key(1)
        sin_f = jax.random.normal(key, (n,))
        cos_f = jax.random.normal(key, (n,))
        dt = jax.random.uniform(key, (n,))
        sin_psi = jax.random.normal(key, (n,))
        cos_psi = jax.random.normal(key, (n,))
        pf = jax.random.uniform(key, (n,))
        nonlinear_values = {"eccentricity": 0.1}

        @jax.jit
        def fn(sf, cf, _dt, sp, cp, _pf):
            return p.design_matrix(sf, cf, _dt, sp, cp, _pf, nonlinear_values)

        X = fn(sin_f, cos_f, dt, sin_psi, cos_psi, pf)
        assert X.shape == (n, 9)

    def test_design_matrix_matches_standard(self):
        """TI parameterization orbit columns should equal StandardAstrometry's.

        When ti_A, ti_B, ti_F, ti_G equal the Thiele-Innes constants derived from
        the Campbell angles, the orbit contribution X @ theta should match.
        """
        n = 8
        key = jax.random.key(42)
        sin_f = jax.random.normal(key, (n,))
        cos_f = jax.random.normal(key, (n,))
        dt = jax.random.uniform(key, (n,))
        sin_psi = jax.random.normal(key, (n,))
        cos_psi = jax.random.normal(key, (n,))
        pf = jax.random.uniform(key, (n,))

        a0 = 2.5
        ecc, arg_peri, lon_asc_node, cos_i = 0.3, 0.8, 1.1, 0.6
        A, B, F, G = thiele_innes_unit(
            jnp.cos(arg_peri),
            jnp.sin(arg_peri),
            jnp.cos(lon_asc_node),
            jnp.sin(lon_asc_node),
            cos_i,
        )

        std = StandardAstrometry()
        nl_std = {
            "eccentricity": ecc,
            "arg_peri": arg_peri,
            "lon_asc_node": lon_asc_node,
            "cos_i": cos_i,
        }
        X_std = std.design_matrix(sin_f, cos_f, dt, sin_psi, cos_psi, pf, nl_std)
        orbit_std = X_std[:, 5] * a0  # Standard: 6th col scaled by a0

        ti = ThieleInnesAstrometry()
        nl_ti = {"eccentricity": ecc}
        X_ti = ti.design_matrix(sin_f, cos_f, dt, sin_psi, cos_psi, pf, nl_ti)
        # Orbit contribution from TI: X_ti columns 5-8 @ [A, B, F, G]
        orbit_ti = (
            X_ti[:, 5] * A * a0
            + X_ti[:, 6] * B * a0
            + X_ti[:, 7] * F * a0
            + X_ti[:, 8] * G * a0
        )

        assert jnp.allclose(orbit_std, orbit_ti, atol=1e-5)

    def test_linear_log_prior_correction_default_none(self):
        """StandardAstrometry returns None from the base hook."""
        p = StandardAstrometry()
        result = p.linear_log_prior_correction(_post({}))
        assert result is None
        assert p.linear_log_prior_correction_bound(_post({})) is None

    def test_unknown_correction_is_unbounded(self):
        """A correction with no bound of its own must always be evaluated."""

        class Corrected(AbstractParameterization):
            def params(self):
                return (ParamInfo("a", "", linear=True),)

            @property
            def applies_linear_prior_correction(self):
                return True

            def linear_log_prior_correction(self, posterior):
                return posterior.mean[0]

        assert Corrected().linear_log_prior_correction_bound(_post({"a": 1.0})) == (
            jnp.inf
        )

    def test_exact_prior_on_by_default(self):
        """The exact physical prior is the default (spec §ThieleInnesAstrometry)."""
        p = ThieleInnesAstrometry()
        assert p.orientation_prior == "exact"
        assert p.applies_linear_prior_correction is True

    def test_gaussian_orientation_prior_returns_none(self):
        """With the switch off, linear_log_prior_correction returns None."""
        p = ThieleInnesAstrometry(orientation_prior="gaussian")
        assert p.applies_linear_prior_correction is False
        assert p.linear_log_prior_correction(_post({})) is None

    def test_no_constants_marginalized_returns_none(self):
        """All four fixed (e.g. Delta priors): nothing to correct."""
        assert (
            ThieleInnesAstrometry().linear_log_prior_correction(_post({"ra0": 0.0}))
            is None
        )
