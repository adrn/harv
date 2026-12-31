"""Tests for KeplerianCompanion (docs/spec.md §`KeplerianCompanion`).

The factorized prior correction is checked against a brute-force oracle: the exact
two-block correction ``ln E_post[w_1(x_1) w_2(x_2)]``, integrated with the product
of the two blocks' own (U, V) quadrature rules over the closed-form 8-D Gaussian
ratio. That oracle is exact up to quadrature and does not factorize.
"""

import dataclasses
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
import scipy.stats
from jax.scipy.special import logsumexp
from unxt import Q

import harv
from harv.data import AlongScanAstrometryData, RVData
from harv.distributions import QuantityDistribution as QD
from harv.kepler.orbits import rv_at_times
from harv.models.astrometry import AlongScanAstrometryModel
from harv.models.component import (
    BLOCK_CORRELATION_WARNING,
    _Corrector,
    _corrected_draw,
    _linear_posterior,
    _log_prior_correction,
    _max_block_correlation,
)
from harv.models.extensions import (
    Jitter,
    KeplerianCompanion,
    PerspectiveAcceleration,
)
from harv.models.parameterizations import (
    AugmentedThieleInnesAstrometry,
    FourierAstrometry,
    FourierRV,
    SqrtEccRV,
    StandardAstrometry,
    StandardRV,
    ThieleInnesRV,
)
from harv.models.parameterizations.base import LinearPosterior
from harv.models.parameterizations.gaia import (
    _TI_NAMES,
    ThieleInnesAstrometry,
    _ti_all_coeffs,
    _ti_inner_nodes,
    _ti_inner_panels,
    _ti_outer,
    _ti_problem,
)
from harv.models.priors.callables import (
    MixtureScaledSemiMajorAxisPrior,
    PeriodDependentKPrior,
    PeriodDependentSemiMajorAxisPrior,
)
from harv.models.rv import RVModel
from harv.samplers import rejection
from harv.samplers.numpyro import _build_extra_numpyro_model
from harv.samplers.rejection import _warn_block_correlation
from harv.simulate import simulate_gaia_epoch_astrometry, simulate_rv_sb1_data
from harv.stats.marginalized import ResolvedLinearPrior

TI = ThieleInnesAstrometry()
ATI = AugmentedThieleInnesAstrometry()
TI_B = tuple(n + "_b" for n in _TI_NAMES)
PLX = 51.4  # mas, beta Pic


def _astro_model(*extensions: object) -> AlongScanAstrometryModel:
    return AlongScanAstrometryModel(
        parameterization=TI, extensions=(KeplerianCompanion(TI, name="b"), *extensions)
    )


def _sim_astro(pc, ac, pb, ab, *, seed=3, baseline=5.0, n_obs=70, err=0.1):
    """Gaia-like along-scan data of two orbits plus one background.

    The second orbit is simulated on the first's epochs and scan angles, noise-free
    and without background, and added.
    """
    common = {"al_error": Q(err, "mas"), "time_ref": Q(0.0, "day")}
    d1, _ = simulate_gaia_epoch_astrometry(
        seed=seed,
        n_obs=n_obs,
        baseline=Q(baseline, "yr"),
        period=Q(pc, "day"),
        eccentricity=0.1,
        time_peri=Q(0.3 * pc, "day"),
        arg_peri=Q(1.0, "rad"),
        lon_asc_node=Q(0.55, "rad"),
        inclination=Q(88.0, "deg"),
        semi_major_axis=Q(ac, "mas"),
        parallax=Q(PLX, "mas"),
        mu_alpha=Q(4.0, "mas/yr"),
        mu_delta=Q(80.0, "mas/yr"),
        **common,
    )
    d2, _ = simulate_gaia_epoch_astrometry(
        times=d1.time,
        scan_angle=d1.scan_angle,
        parallax_factor=d1.parallax_factor,
        period=Q(pb, "day"),
        eccentricity=0.05,
        time_peri=Q(0.6 * pb, "day"),
        arg_peri=Q(4.0, "rad"),
        lon_asc_node=Q(0.55, "rad"),
        inclination=Q(89.0, "deg"),
        semi_major_axis=Q(ab, "mas"),
        parallax=Q(0.0, "mas"),
        mu_alpha=Q(0.0, "mas/yr"),
        mu_delta=Q(0.0, "mas/yr"),
        al_error=Q(1e-12, "mas"),
        time_ref=Q(0.0, "day"),
    )
    data = AlongScanAstrometryData(
        time=d1.time,
        al_position=d1.al_position + d2.al_position,
        al_position_err=d1.al_position_err,
        scan_angle=d1.scan_angle,
        parallax_factor=d1.parallax_factor,
        time_ref=d1.time_ref,
    )
    values = {
        "period": Q(pc, "day"),
        "eccentricity": 0.1,
        "phase_peri": 0.3,
        "period_b": Q(pb, "day"),
        "eccentricity_b": 0.05,
        "phase_peri_b": 0.6,
    }
    return data, values


def _astro_priors(sigma_c=1.0, sigma_b=3.0):
    """Gaussian reference priors: sqrt(2) sigma_a on each Thiele-Innes constant."""
    lin = {n: dist.Normal(0.0, 100.0) for n in ("ra0", "dec0", "pmra", "pmdec")}
    lin["parallax"] = dist.Normal(PLX, 5.0)
    lin |= {n: dist.Normal(0.0, np.sqrt(2) * sigma_c) for n in _TI_NAMES}
    lin |= {n: dist.Normal(0.0, np.sqrt(2) * sigma_b) for n in TI_B}
    return lin


def _posterior(model, values, data, priors):
    c = model._build_marginalized_linear(
        values, model._all_linear_names(), {}, data, priors
    )
    return _linear_posterior(c.dist, c.dist.conditional(c.obs), c.marg_names)


def _nodes(prob):
    """The (d+, d-) nodes and log-weights of one block's (U, V) rule."""
    u, wu, rule = _ti_outer(prob, _ti_all_coeffs(prob))
    panels = jax.vmap(_ti_inner_panels, (0, None))(u, rule)
    dp, dm, w = jax.vmap(_ti_inner_nodes)(u, *panels)
    return dp.reshape(-1), dm.reshape(-1), jnp.log((wu[:, None] * w).reshape(-1))


def _ln_ratio(m, S, d):
    """``ln N``-ratio of the node prior ``N(0, D)`` over the reference ``N(0, I)``."""
    c = jnp.sqrt(1 - d)
    L = jnp.linalg.cholesky(jnp.diag(d) + c[:, None] * S * c[None, :])
    y = jax.scipy.linalg.solve_triangular(L, c * m, lower=True)
    return -jnp.sum(jnp.log(jnp.diag(L))) - 0.5 * y @ y


def _brute_two_blocks(post):
    """Exact ``ln E_post[w_1 w_2]`` for the model's and companion b's constants."""
    probs = []
    for names in (_TI_NAMES, TI_B):
        rename = dict(zip(names, _TI_NAMES, strict=True))
        local = post._replace(names=tuple(rename.get(n, n + "~") for n in post.names))
        probs.append(_ti_problem(local))
    ii = np.concatenate([p.idx for p in probs])
    R = jax.scipy.linalg.block_diag(*(p.to_z for p in probs))
    m = R @ post.mean[ii]
    S = R @ post.cov[np.ix_(ii, ii)] @ R.T
    (p1, q1, l1), (p2, q2, l2) = (_nodes(p) for p in probs)
    d2 = jnp.stack([p2, p2, q2, q2], -1)

    def row(node):
        dp, dm, lw = node
        d = jnp.concatenate(
            [jnp.broadcast_to(jnp.stack([dp, dp, dm, dm]), d2.shape), d2], -1
        )
        return lw + logsumexp(l2 + jax.vmap(lambda dd: _ln_ratio(m, S, dd))(d))

    return float(logsumexp(jax.lax.map(row, (p1, q1, l1), batch_size=64)))


def _correctors(model, post):
    return [_Corrector(h, post) for h in model._correction_hooks()]


# --------------------------------------------------------------------------------
# Construction, parameters, ordering


class TestConstruction:
    def test_params_are_suffixed_minus_background(self):
        ext = KeplerianCompanion(TI, name="b")
        assert [(p.name, p.unit, p.linear) for p in ext.extra_params()] == [
            ("period_b", "time", False),
            ("eccentricity_b", "", False),
            ("phase_peri_b", "", False),
            *((n, "angle", True) for n in TI_B),
        ]
        rv = KeplerianCompanion(ThieleInnesRV(), name="c2")
        assert [p.name for p in rv.extra_params()] == [
            "period_c2",
            "eccentricity_c2",
            "phase_peri_c2",
            "rv_kcosw_c2",
            "rv_ksinw_c2",
        ]

    @pytest.mark.parametrize("name", ["", "b_1", "b.1", "b c", "é"])
    def test_rejects_bad_names(self, name):
        with pytest.raises(ValueError, match="letters and digits"):
            KeplerianCompanion(TI, name=name)

    @pytest.mark.parametrize(
        "param",
        [SqrtEccRV(), FourierRV(n_terms=1), FourierAstrometry(n_terms=1)],
    )
    def test_rejects_other_parameterizations(self, param):
        msg = "supports ThieleInnesAstrometry, Augmented.* and StandardRV;"
        with pytest.raises(TypeError, match=msg):
            KeplerianCompanion(param, name="b")

    @pytest.mark.parametrize(
        ("model", "param"),
        [
            (RVModel, ThieleInnesRV()),
            (AlongScanAstrometryModel, TI),
            (AlongScanAstrometryModel, ATI),
            (RVModel, StandardRV()),
            (AlongScanAstrometryModel, StandardAstrometry()),
        ],
    )
    def test_rejects_two_companions_with_one_name(self, model, param):
        """Their columns and priors would silently merge into one companion's."""
        b, c = (KeplerianCompanion(param, name=n) for n in "bc")
        assert model(parameterization=param, extensions=(b, c)).extensions == (b, c)
        with pytest.raises(ValueError, match="unique names"):
            model(parameterization=param, extensions=(b, b))

    def test_rejects_wrong_data_type(self):
        with pytest.raises(TypeError, match="needs ThieleInnesRV"):
            RVModel(
                parameterization=ThieleInnesRV(),
                extensions=(KeplerianCompanion(TI, name="b"),),
            )
        with pytest.raises(TypeError, match="needs ThieleInnesAstrometry"):
            AlongScanAstrometryModel(
                parameterization=TI,
                extensions=(KeplerianCompanion(ThieleInnesRV(), name="b"),),
            )

    def test_must_come_before_perspective_acceleration(self):
        ext = KeplerianCompanion(TI, name="b")
        with pytest.raises(ValueError, match="after any KeplerianCompanion"):
            AlongScanAstrometryModel(
                parameterization=TI, extensions=(PerspectiveAcceleration(), ext)
            )
        model = AlongScanAstrometryModel(
            parameterization=TI, extensions=(ext, PerspectiveAcceleration())
        )
        assert model._all_nonlinear_names()[-1] == "mu_r"

    def test_linear_units_follow_the_data(self):
        data, _ = _sim_astro(600.0, 0.5, 2500.0, 3.0)
        units = _astro_model()._linear_param_units(data)
        assert all(units[n] == "mas" for n in TI_B)

    def test_orbit_parameters_are_unit_wrapped(self):
        assert {"period_b", "eccentricity_b", "phase_peri_b"} <= set(
            _astro_model(Jitter())._base_nonlinear_names()
        )

    def test_exported(self):
        assert harv.KeplerianCompanion is KeplerianCompanion
        assert harv.models.KeplerianCompanion is KeplerianCompanion


# --------------------------------------------------------------------------------
# Design matrix and prediction


class TestDesignMatrix:
    def test_astrometry_columns_are_the_two_single_models(self):
        data, values = _sim_astro(600.0, 0.5, 2500.0, 3.0)
        one = AlongScanAstrometryModel(parameterization=TI)
        b = {k.removesuffix("_b"): v for k, v in values.items() if k.endswith("_b")}
        X = _astro_model()._full_design_matrix(values, data)
        X1 = one._full_design_matrix(values, data)
        X2 = one._full_design_matrix(b, data)
        assert X.shape == (data.time.shape[0], 13)
        np.testing.assert_allclose(X, jnp.concatenate([X1, X2[:, 5:]], axis=1))

    def test_rv_columns_are_the_two_single_models(self):
        data, _ = simulate_rv_sb1_data(seed=1, n_obs=30)
        values = {
            "period": Q(30.0, "day"),
            "eccentricity": 0.2,
            "phase_peri": 0.1,
            "period_c": Q(800.0, "day"),
            "eccentricity_c": 0.4,
            "phase_peri_c": 0.7,
        }
        comp = KeplerianCompanion(ThieleInnesRV(), name="c")
        model = RVModel(parameterization=ThieleInnesRV(), extensions=(comp,))
        one = RVModel(parameterization=ThieleInnesRV())
        c = {k.removesuffix("_c"): v for k, v in values.items() if k.endswith("_c")}
        X = model._full_design_matrix(values, data)
        X1 = one._full_design_matrix(values, data)
        X2 = one._full_design_matrix(c, data)
        np.testing.assert_allclose(X, jnp.concatenate([X1, X2[:, :2]], axis=1))

    def test_rv_prediction_is_the_sum_of_two_simulated_orbits(self):
        orbit = {"period": 30.0, "ecc": 0.2, "tp": 3.0, "w": 1.1, "K": 7.0}
        comp = {"period": 800.0, "ecc": 0.4, "tp": 560.0, "w": 2.5, "K": 3.0}
        data, _ = simulate_rv_sb1_data(
            seed=1,
            n_obs=30,
            period=Q(orbit["period"], "day"),
            eccentricity=orbit["ecc"],
            time_peri=Q(orbit["tp"], "day"),
            arg_peri=Q(orbit["w"], "rad"),
            rv_semiamp=Q(orbit["K"], "km/s"),
            v_sys=Q(5.0, "km/s"),
            rv_err=Q(1e-12, "km/s"),
        )
        # The simulator's data carries its own time_ref; phases here are from 0.
        data = RVData(
            time=data.time, rv=data.rv, rv_err=data.rv_err, time_ref=Q(0.0, "day")
        )
        rv_c = rv_at_times(
            data.time,
            Q(comp["period"], "day"),
            comp["ecc"],
            Q(comp["tp"], "day"),
            Q(comp["w"], "rad"),
            Q(comp["K"], "km/s"),
            Q(0.0, "km/s"),
        )
        model = RVModel(
            parameterization=ThieleInnesRV(),
            extensions=(KeplerianCompanion(ThieleInnesRV(), name="c"),),
        )
        nl = {}
        lin = {"v_sys": 5.0}
        for sfx, o in (("", orbit), ("_c", comp)):
            nl |= {
                f"period{sfx}": Q(o["period"], "day"),
                f"eccentricity{sfx}": o["ecc"],
                f"phase_peri{sfx}": o["tp"] / o["period"],
            }
            lin |= {
                f"rv_kcosw{sfx}": o["K"] * np.cos(o["w"]),
                f"rv_ksinw{sfx}": o["K"] * np.sin(o["w"]),
            }
        got = model.predict(nl, {k: jnp.asarray(v) for k, v in lin.items()}, data)
        want = data.rv.ustrip("km/s") + rv_c.ustrip("km/s")
        np.testing.assert_allclose(got, want, atol=1e-9)

    def test_astrometry_prediction_is_the_sum_of_two_simulated_orbits(self):
        kw = {"n_obs": 40, "time_ref": Q(0.0, "day"), "al_error": Q(1e-12, "mas")}
        d1, t1 = simulate_gaia_epoch_astrometry(
            seed=2, period=Q(500.0, "day"), eccentricity=0.3,
            time_peri=Q(100.0, "day"), parallax=Q(20.0, "mas"), **kw,
        )  # fmt: skip
        d2, t2 = simulate_gaia_epoch_astrometry(
            times=d1.time, scan_angle=d1.scan_angle,
            parallax_factor=d1.parallax_factor, period=Q(2000.0, "day"),
            eccentricity=0.1, time_peri=Q(1500.0, "day"), parallax=Q(0.0, "mas"),
            mu_alpha=Q(0.0, "mas/yr"), mu_delta=Q(0.0, "mas/yr"), **kw,
        )  # fmt: skip
        nl = {
            "period": t1["period"],
            "eccentricity": t1["eccentricity"],
            "phase_peri": 0.2,
            "period_b": t2["period"],
            "eccentricity_b": t2["eccentricity"],
            "phase_peri_b": 0.75,
        }
        lin = {
            "ra0": 0.0,
            "dec0": 0.0,
            "pmra": t1["mu_alpha"].ustrip("mas/yr"),
            "pmdec": t1["mu_delta"].ustrip("mas/yr"),
            "parallax": 20.0,
        }
        for sfx, t in (("", t1), ("_b", t2)):
            lin |= {f"ti_{k}{sfx}": t[k].ustrip("mas") for k in "ABFG"}
        lin = {k: jnp.asarray(v) for k, v in lin.items()}
        got = _astro_model().predict(nl, lin, d1)
        want = d1.al_position.ustrip("mas") + d2.al_position.ustrip("mas")
        np.testing.assert_allclose(got, want, atol=1e-8)


# --------------------------------------------------------------------------------
# Factorized prior correction


def _block_diagonal_posterior(seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(4, 4))
    B = rng.normal(size=(4, 4))
    cov = jax.scipy.linalg.block_diag(
        A @ A.T * 0.05 + 0.02 * np.eye(4), B @ B.T * 0.3 + 0.1 * np.eye(4)
    )
    mean = jnp.concatenate([rng.normal(0, 1, 4), rng.normal(0, 3, 4)])
    scale = jnp.concatenate([jnp.full(4, np.sqrt(2)), jnp.full(4, 3 * np.sqrt(2))])
    return LinearPosterior((*_TI_NAMES, *TI_B), mean, cov, scale, jnp.zeros(8))


class TestFactorizedCorrection:
    def test_uncorrelated_blocks_are_exact(self):
        """Zero cross-covariance: the sum of single-block corrections is exact."""
        post = _block_diagonal_posterior()
        model = _astro_model()
        got = float(_log_prior_correction(_correctors(model, post)))
        single = TI.linear_log_prior_correction(post) + TI.linear_log_prior_correction(
            post._replace(names=(*(n + "~" for n in _TI_NAMES), *_TI_NAMES))
        )
        assert got == pytest.approx(float(single), abs=1e-12)
        assert got == pytest.approx(_brute_two_blocks(post), abs=1e-9)
        assert float(_max_block_correlation(_correctors(model, post))) == 0.0

    def test_bound_is_never_below_exact(self):
        """Each block's own bound, by the companion's suffixed names (spec)."""
        post = _block_diagonal_posterior()
        shift = jnp.linspace(-3, 3, 50)[:, None]

        def both(mean) -> tuple:
            p = post._replace(mean=mean)
            hooks = _astro_model()._correction_hooks()
            return tuple(
                jnp.stack(
                    [getattr(h, f"linear_log_prior_correction{s}")(p) for h in hooks]
                )
                for s in ("_bound", "")
            )

        bound, exact = jax.jit(jax.vmap(both))(post.mean + shift)
        assert bound.shape == (50, 2)
        assert jnp.all(bound >= exact - 1e-6)
        assert not jnp.allclose(bound[:, 0], bound[:, 1])  # one per block

    def test_weakly_correlated_blocks_err_little(self):
        """Periods 600 d and 2500 d over 5 yr: correlation < 0.5, error < 0.01 nats.

        Measured: correlation 0.38 and 0.29, error -0.0014 and -0.0019 nats.
        """
        for seed in (3, 7):
            data, values = _sim_astro(600.0, 0.5, 2500.0, 3.0, seed=seed)
            model = _astro_model()
            post = _posterior(model, values, data, _astro_priors())
            cs = _correctors(model, post)
            rho = float(_max_block_correlation(cs))
            err = float(_log_prior_correction(cs)) - _brute_two_blocks(post)
            assert rho < BLOCK_CORRELATION_WARNING
            assert abs(err) < 0.01

    def test_beta_pic_like_on_a_five_year_arc(self):
        """3.3 yr and 20 yr companions on 5 yr of Gaia-like data are correlated.

        The 20 yr orbit is mostly position, motion and acceleration over 5 yr, and
        so is part of the 3.3 yr one: correlation ~0.8 (the diagnostic fires) and an
        error of 0.04-0.2 nats. On a 10 yr arc the correlation drops to ~0.3.
        """
        data, values = _sim_astro(1205.0, 0.5, 7305.0, 3.0, seed=3)
        model = _astro_model()
        post = _posterior(model, values, data, _astro_priors())
        cs = _correctors(model, post)
        err = float(_log_prior_correction(cs)) - _brute_two_blocks(post)
        assert float(_max_block_correlation(cs)) > BLOCK_CORRELATION_WARNING
        assert abs(err) < 0.3

        data, values = _sim_astro(1205.0, 0.5, 7305.0, 3.0, seed=3, baseline=10.0)
        post = _posterior(model, values, data, _astro_priors())
        cs = _correctors(model, post)
        err = float(_log_prior_correction(cs)) - _brute_two_blocks(post)
        assert float(_max_block_correlation(cs)) < BLOCK_CORRELATION_WARNING
        assert abs(err) < 0.03

    def test_close_periods_are_flagged(self):
        """Periods 1205 d and 1300 d: correlation 0.94, factorization off by ~1 nat."""
        data, values = _sim_astro(1205.0, 0.5, 1300.0, 0.5)
        model = _astro_model()
        post = _posterior(model, values, data, _astro_priors(1.0, 1.0))
        cs = _correctors(model, post)
        err = float(_log_prior_correction(cs)) - _brute_two_blocks(post)
        assert float(_max_block_correlation(cs)) > 0.9
        assert abs(err) > 0.5
        rho = model.corrected_block_correlation(
            {**values, "parallax": PLX}, data, linear_priors=_astro_priors(1.0, 1.0),
            marginalized_names=model._all_linear_names(),
        )  # fmt: skip
        assert float(rho) == pytest.approx(float(_max_block_correlation(cs)))

    @pytest.mark.parametrize("box", [(-0.01, 0.01), (0.3, 5.0), (50.0, 60.0)])
    def test_correlation_is_the_truncated_posteriors(self, box):
        """Two blocks that are only correlated once the parallax is truncated."""
        rho = 0.7
        cov = jnp.array([[1.0, 0.0, rho], [0.0, 1.0, rho], [rho, rho, 1.0]])
        names = ("ti_A", "ti_A_b", "parallax")
        inf = jnp.full(2, jnp.inf)
        prior = ResolvedLinearPrior(
            loc=jnp.zeros((1, 3)),
            scale=jnp.ones((1, 3)),
            ln_weights=jnp.zeros(1),
            low=jnp.append(-inf, box[0]),
            high=jnp.append(inf, box[1]),
            low_finite=(False, False, True),
            high_finite=(False, False, True),
            names=names,
        )
        z, unit = jnp.zeros(3), jnp.ones(3)
        plain = LinearPosterior(names, z, cov, unit, z)
        cut = LinearPosterior(names, z, cov, unit, z, prior)

        def hook(n):
            return SimpleNamespace(_required_marginalized=lambda: ((n,), ""))

        def correlation(post):
            blocks = [_Corrector(hook(n), post) for n in names[:2]]
            return float(_max_block_correlation(blocks))

        assert correlation(plain) == 0.0
        # x = rho * parallax + noise, so only Var(parallax) changes.
        var = scipy.stats.truncnorm(*box).var()
        want = abs(rho**2 * (var - 1)) / (1 + rho**2 * (var - 1))
        assert correlation(cut) == pytest.approx(want, abs=2e-3)

    def test_log_prob_adds_both_corrections(self):
        data, values = _sim_astro(600.0, 0.5, 2500.0, 3.0)
        priors = _astro_priors()
        model = _astro_model()
        names = model._all_linear_names()
        c = model._build_marginalized_linear(values, names, {}, data, priors)
        post = _linear_posterior(c.dist, c.dist.conditional(c.obs), c.marg_names)
        want = c.dist.log_prob(c.obs) + _log_prior_correction(_correctors(model, post))
        got = model.log_prob(
            values, data, linear_priors=priors, marginalized_names=names
        )
        assert float(got) == pytest.approx(float(want), rel=1e-12)
        assert float(got) != pytest.approx(float(c.dist.log_prob(c.obs)), abs=1e-3)

    def test_log_prob_bound_is_an_upper_bound(self):
        """Both blocks' bounds add, for uncorrelated and for correlated periods."""
        data, values = _sim_astro(600.0, 0.5, 2500.0, 3.0)
        model, priors = _astro_model(), _astro_priors()

        def lp(period_b, upper_bound):
            v = {**values, "period_b": Q(period_b, "day")}
            return model.log_prob(
                v, data, linear_priors=priors, upper_bound=upper_bound
            )

        periods = jnp.geomspace(100.0, 1e4, 50)
        exact, bound = (
            jax.jit(jax.vmap(lambda p, b=b: lp(p, b)))(periods) for b in (False, True)
        )
        assert jnp.all(bound >= exact - 1e-6)
        assert jnp.max(bound - exact) > 1  # not the exact value again

    @pytest.mark.parametrize("unknown", [jnp.inf, jnp.nan])
    def test_one_unknown_bound_makes_the_sum_unknown(self, unknown):
        def corrector(value):
            hook = SimpleNamespace(linear_log_prior_correction_bound=lambda _: value)
            return _Corrector(hook, _block_diagonal_posterior())

        blocks = [corrector(jnp.asarray(v)) for v in (-3.0, unknown, 2.0)]
        got = _log_prior_correction([*blocks, corrector(None)], bound=True)
        np.testing.assert_equal(float(got), unknown)

    def test_log_prob_under_jit_and_vmap(self):
        data, values = _sim_astro(600.0, 0.5, 2500.0, 3.0)
        priors = _astro_priors()
        model = _astro_model()
        names = model._all_linear_names()

        def lp(v):
            return model.log_prob(
                v, data, linear_priors=priors, marginalized_names=names
            )

        eager = lp(values)
        assert jnp.allclose(jax.jit(lp)(values), eager, rtol=1e-6)
        batch = {
            "period": Q(jnp.full(3, 600.0), "day"),
            "eccentricity": jnp.full(3, 0.1),
            "phase_peri": jnp.full(3, 0.3),
            "period_b": Q(jnp.array([2400.0, 2500.0, 2600.0]), "day"),
            "eccentricity_b": jnp.full(3, 0.05),
            "phase_peri_b": jnp.full(3, 0.6),
        }
        out = jax.vmap(lp)(batch)
        assert out.shape == (3,)
        assert jnp.allclose(out[1], eager, rtol=1e-6)
        assert jnp.all(jnp.isfinite(out))


# --------------------------------------------------------------------------------
# AugmentedThieleInnesAstrometry companions


class TestAugmentedCompanion:
    def test_params(self):
        ext = KeplerianCompanion(ATI, name="b")
        assert [p.name for p in ext.extra_params()] == [
            "period_b", "eccentricity_b", "phase_peri_b",
            "ti_u_mixture_b", "ti_w_mixture_b",
            "ti_z_plus_real_b", "ti_z_plus_imag_b",
            "ti_z_minus_real_b", "ti_z_minus_imag_b",
        ]  # fmt: skip
        assert not ext.applies_linear_prior_correction

    @pytest.mark.parametrize("own", [TI, ATI])
    def test_columns_are_the_two_single_models(self, own):
        data, values = _sim_astro(600.0, 0.5, 2500.0, 3.0)
        values |= dict.fromkeys(("ti_u_mixture", "ti_w_mixture"), 0.5)
        values |= {n + "_b": 0.5 for n in ("ti_u_mixture", "ti_w_mixture")}
        b = {k.removesuffix("_b"): v for k, v in values.items() if k.endswith("_b")}
        model = AlongScanAstrometryModel(
            parameterization=own, extensions=(KeplerianCompanion(ATI, name="b"),)
        )
        X1 = AlongScanAstrometryModel(parameterization=own)._full_design_matrix(
            values, data
        )
        X2 = AlongScanAstrometryModel(parameterization=ATI)._full_design_matrix(b, data)
        np.testing.assert_allclose(
            model._full_design_matrix(values, data),
            jnp.concatenate([X1, X2[:, 5:]], axis=1),
        )

    def test_default_prior_reads_the_companion(self):
        """Every callable reads the suffixed names, and scales as the bare one does."""
        scales = {
            "period_min": Q(100.0, "day"),
            "period_max": Q(1e4, "day"),
            "sigma_a0": Q(1.0, "AU"),
        }
        ext_p, lin_p = KeplerianCompanion(ATI, name="b").default_prior(**scales)
        assert sorted(ext_p) == [
            "eccentricity_b", "period_b", "phase_peri_b",
            "ti_u_mixture_b", "ti_w_mixture_b",
        ]  # fmt: skip
        assert len(lin_p) == 4
        bare = ATI.default_prior(
            **scales, sigma_parallax=Q(1.0, "mas"), sigma_pos=Q(1.0, "mas"),
            sigma_vtan=Q(1.0, "km/s"),
        ).linear_priors  # fmt: skip
        orbit = {
            "period": Q(8.0, "yr"), "eccentricity": 0.2,
            "ti_u_mixture": 0.5, "ti_w_mixture": 0.9,
        }  # fmt: skip
        plx = {"parallax": Q(10.0, "mas")}
        for name, prior in lin_p.items():
            assert isinstance(prior, MixtureScaledSemiMajorAxisPrior)
            assert set(prior.requires) == {*(n + "_b" for n in orbit), "parallax"}
            got = prior({**{n + "_b": v for n, v in orbit.items()}, **plx})
            want = bare[name.removesuffix("_b")]({**orbit, **plx})
            assert got.distribution.scale == pytest.approx(want.distribution.scale)

    def test_exact_where_the_factorization_fails(self):
        """1205 d and 1300 d, averaged over companion b's (U, V).

        The model's own orbit stays the one corrected block, so the average must be
        the brute-force two-block evidence; two corrected blocks miss it by ~1 nat.
        """
        data, values = _sim_astro(1205.0, 0.5, 1300.0, 0.5)
        priors = _astro_priors(1.0, 1.0)
        two = _astro_model()
        c = two._build_marginalized_linear(
            values, two._all_linear_names(), {}, data, priors
        )
        post = _linear_posterior(c.dist, c.dist.conditional(c.obs), c.marg_names)
        want = float(c.dist.log_prob(c.obs)) + _brute_two_blocks(post)

        ext = KeplerianCompanion(ATI, name="b")
        model = AlongScanAstrometryModel(parameterization=TI, extensions=(ext,))
        lin = {n: p for n, p in priors.items() if n not in TI_B}
        # U and v ~ Uniform(0, 1); the priors below are set at V = sin^2(pi v / 2).
        x, w = np.polynomial.legendre.leggauss(32)
        x, w = 0.5 * (x + 1), 0.5 * w
        u, v = (g.ravel() for g in np.meshgrid(x, np.sin(0.5 * np.pi * x) ** 2))

        def lp(uv):
            nl = {**values, "ti_u_mixture_b": uv[0], "ti_w_mixture_b": uv[1]}
            sp = uv[0] * jnp.sqrt(uv[1])
            sm = uv[0] * jnp.sqrt(1 - uv[1])
            z = {
                p.name: dist.Normal(0.0, sp if "plus" in p.name else sm)
                for p in ext.extra_params()
                if p.linear
            }
            return model.log_prob(
                nl, data, linear_priors={**lin, **z},
                marginalized_names=model._all_linear_names(),
            )  # fmt: skip

        lps = jax.lax.map(lp, jnp.stack([u, v], -1), batch_size=64)
        got = float(logsumexp(lps + jnp.log(jnp.asarray(np.outer(w, w).ravel()))))
        assert got == pytest.approx(want, abs=1e-3)


# --------------------------------------------------------------------------------
# Posterior draws


class TestDraws:
    def test_blocks_come_from_their_own_corrected_marginals(self):
        """Each block equals its hook's draw; the rest is conditioned on both."""
        data, values = _sim_astro(600.0, 0.5, 2500.0, 3.0)
        model = _astro_model()
        post = _posterior(model, values, data, _astro_priors())
        cs = _correctors(model, post)
        key = jax.random.key(3)
        ref = post.mean + jnp.linalg.cholesky(post.cov) @ jax.random.normal(
            jax.random.key(4), post.mean.shape
        )
        got = _corrected_draw(cs, key, ref, use_mean=False)
        for i, c in enumerate(cs):
            own = c.hook.sample_linear_posterior(
                post, jax.random.fold_in(key, 1 + i), ref
            )
            ix = np.array(
                [post.names.index(n) for n in c.hook._required_marginalized()[0]]
            )
            np.testing.assert_allclose(got[ix], own[ix], rtol=1e-10)
        # The rest: Gaussian conditional given both blocks, here at the reference.
        blocks = np.array([post.names.index(n) for n in (*_TI_NAMES, *TI_B)])
        rest = np.setdiff1d(np.arange(len(post.names)), blocks)
        S = post.cov
        expect = ref[rest] + S[np.ix_(rest, blocks)] @ jnp.linalg.solve(
            S[np.ix_(blocks, blocks)], got[blocks] - ref[blocks]
        )
        np.testing.assert_allclose(got[rest], expect, rtol=1e-8)

    def test_uncorrelated_blocks_means_are_the_single_block_means(self):
        post = _block_diagonal_posterior()
        model = _astro_model()
        got = _corrected_draw(
            _correctors(model, post), jax.random.key(0), post.mean, use_mean=True
        )
        one = TI.sample_linear_posterior(
            post, jax.random.key(0), post.mean, use_mean=True
        )
        np.testing.assert_allclose(got[:4], one[:4], rtol=1e-10)
        assert not np.allclose(got[4:], post.mean[4:])

    def test_sample_conditional_linear_returns_both_blocks(self):
        data, values = _sim_astro(600.0, 0.5, 2500.0, 3.0)
        model = _astro_model()
        out = model.sample_conditional_linear(
            {**values, "parallax": PLX},
            data,
            key=jax.random.key(0),
            linear_priors={**_astro_priors(), "parallax": dist.Delta(PLX)},
        )
        assert set(out) == set(model._all_linear_names())
        assert all(jnp.isfinite(out[n]) for n in TI_B)

    def test_truncated_reference_with_two_blocks(self):
        """A marginalized parallax with a box: draws stay in it, blocks as hooks'."""
        data, values = _sim_astro(600.0, 0.5, 2500.0, 3.0)
        priors = {**_astro_priors(), "parallax": dist.TruncatedNormal(
            PLX, 0.5, low=PLX - 0.05, high=PLX + 0.05)}  # fmt: skip
        model = _astro_model()
        assert jnp.isfinite(model.log_prob(values, data, linear_priors=priors))
        draws = jax.vmap(
            lambda k: model.sample_conditional_linear(
                values, data, key=k, linear_priors=priors
            )
        )(jax.random.split(jax.random.key(0), 64))
        plx = draws["parallax"]
        assert jnp.all((plx >= PLX - 0.05) & (plx <= PLX + 0.05))
        assert float(jnp.std(plx)) > 0
        mean = model.sample_conditional_linear(
            values, data, key=jax.random.key(0), linear_priors=priors, use_mean=True
        )
        assert PLX - 0.05 < float(mean["parallax"]) < PLX + 0.05
        assert all(jnp.all(jnp.isfinite(draws[n])) for n in TI_B)


# --------------------------------------------------------------------------------
# Marginalization requirements and priors


def test_companion_amplitudes_must_be_marginalized():
    """Also when the model's own constants carry no correction."""
    data, values = _sim_astro(600.0, 0.5, 2500.0, 3.0)
    priors = _astro_priors()
    model = AlongScanAstrometryModel(
        parameterization=ThieleInnesAstrometry(orientation_prior="gaussian"),
        extensions=(KeplerianCompanion(TI, name="b"),),
    )
    names = tuple(n for n in model._all_linear_names() if n != "ti_A_b")
    with pytest.raises(ValueError, match="KeplerianCompanion 'b'"):
        model.log_prob(
            {**values, "ti_A_b": jnp.asarray(0.0)}, data, linear_priors=priors,
            marginalized_names=names,
        )  # fmt: skip
    with pytest.raises(ValueError, match="KeplerianCompanion 'b'"):
        model.numpyro_model({}, data, priors, marginalized=False)
    assert jnp.isfinite(model.log_prob(values, data, linear_priors=priors))


def test_extra_model_must_cover_the_companion_too():
    """An extra_model that fixes only the model's own amplitudes is refused.

    Without linear priors the companion's would otherwise sit at 0 with no prior.
    """
    model = RVModel(
        parameterization=ThieleInnesRV(),
        extensions=(KeplerianCompanion(ThieleInnesRV(), name="c"),),
    )
    data, _ = simulate_rv_sb1_data(seed=1, n_obs=8)
    priors = {
        n + suffix: d
        for suffix in ("", "_c")
        for n, d in (
            ("period", QD(dist.Uniform(40.0, 60.0), "day")),
            ("eccentricity", dist.Uniform(0.0, 0.5)),
            ("phase_peri", dist.Uniform(0.0, 1.0)),
        )
    }
    own = ("rv_kcosw", "rv_ksinw")

    def run(fixed):
        fn = _build_extra_numpyro_model(
            model,
            priors,
            lambda _: {n: jnp.asarray(1.0) for n in fixed},
            marginalized=False,
            marginalized_names=None,
            data=data,
            effective_linear_prior=None,
        )
        return numpyro.handlers.trace(
            numpyro.handlers.seed(fn, jax.random.key(0))
        ).get_trace()

    with pytest.raises(ValueError, match="KeplerianCompanion 'c'"):
        run(own)
    site = run((*own, *(n + "_c" for n in own)))["ln_lik"]
    assert bool(jnp.isfinite(site["fn"].log_prob(site["value"])))


class TestDefaultPrior:
    def test_astrometry(self):
        ext = KeplerianCompanion(TI, name="b")
        ext_p, lin_p = ext.default_prior(
            period_min=Q(100.0, "day"), period_max=Q(1e4, "day"), sigma_a0=Q(1.0, "AU")
        )
        assert sorted(ext_p) == ["eccentricity_b", "period_b", "phase_peri_b"]
        assert sorted(lin_p) == sorted(TI_B)
        p = lin_p["ti_A_b"]
        assert isinstance(p, PeriodDependentSemiMajorAxisPrior)
        assert p.suffix == "_b"
        assert p.requires == ("period_b", "eccentricity_b", "parallax")
        assert p.sigma_a0 == Q(np.sqrt(2.0), "AU")

    def test_rv_and_background_scales_are_not_needed(self):
        ext = KeplerianCompanion(ThieleInnesRV(), name="c")
        ext_p, lin_p = ext.default_prior(
            period_min=Q(10.0, "day"), period_max=Q(1e4, "day"), sigma_K0=Q(5.0, "km/s")
        )
        assert sorted(lin_p) == ["rv_kcosw_c", "rv_ksinw_c"]
        assert lin_p["rv_kcosw_c"].requires == ("period_c", "eccentricity_c")
        assert "period_c" in ext_p

    def test_suffixed_callables_read_the_companion(self):
        k = PeriodDependentKPrior(Q(30.0, "km/s"), Q(1.0, "yr"), suffix="_b")
        values = {"period_b": Q(8.0, "yr"), "eccentricity_b": 0.0}
        assert k(values).distribution.scale == pytest.approx(15.0)
        with pytest.raises(KeyError):
            k({"period": Q(8.0, "yr"), "eccentricity": 0.0})
        a = PeriodDependentSemiMajorAxisPrior(Q(1.0, "AU"), Q(1.0, "yr"), suffix="_b")
        qd = a({"period_b": Q(8.0, "yr"), "parallax": Q(10.0, "mas")})
        assert qd.distribution.scale == pytest.approx(40.0)
        assert dataclasses.replace(a, suffix="").requires[0] == "period"


def test_default_prior_refuses_a_callable_that_would_read_the_wrong_orbit():
    """A custom callable reads bare ``period``: the model's own orbit, not c's."""

    class ReadsPeriod:
        requires = ("period",)

        def __call__(self, params):
            return QD(dist.Normal(0.0, params["period"].ustrip("day")), "km/s")

    comp = KeplerianCompanion(ThieleInnesRV(), name="c")
    period = {"period_min": Q(10.0, "day"), "period_max": Q(100.0, "day")}
    with pytest.raises(TypeError, match="period_c"):
        comp.default_prior(**period, rv_kcosw=ReadsPeriod(), rv_ksinw=ReadsPeriod())
    # Without ``requires`` there is no telling what it reads.
    undeclared = dict.fromkeys(("rv_kcosw", "rv_ksinw"), ReadsPeriod().__call__)
    with pytest.raises(TypeError, match="does not declare"):
        comp.default_prior(**period, **undeclared)
    normal = QD(dist.Normal(0.0, 5.0), "km/s")
    _, linear = comp.default_prior(**period, rv_kcosw=normal, rv_ksinw=normal)
    assert linear == {"rv_kcosw_c": normal, "rv_ksinw_c": normal}


def test_correlation_warning_looks_at_every_chain():
    """Chains are concatenated: a bad mode in the last one must still warn."""
    n = 1000
    rho = jnp.where(jnp.arange(4 * n) < 3 * n, 0.0, 0.9)
    data, _ = _sim_astro(600.0, 0.5, 2500.0, 3.0)

    class Model(AlongScanAstrometryModel):
        def corrected_block_correlation(
            self, nonlinear_values, data, *, linear_priors, marginalized_names=None
        ):
            del data, linear_priors, marginalized_names
            return nonlinear_values["rho"]

    model = Model(parameterization=TI, extensions=(KeplerianCompanion(TI, name="b"),))
    with pytest.warns(UserWarning, match=r"0\.90"):
        _warn_block_correlation(model, {"rho": rho}, data, {}, None)


@pytest.mark.filterwarnings("ignore:Corrected linear blocks:UserWarning")
def test_correlation_check_compiles_once(count_compiles):
    """The number of accepted samples changes with every dataset."""
    data, values = _sim_astro(600.0, 0.5, 2500.0, 3.0)
    model, priors = _astro_model(), _astro_priors()
    few, many = (
        jax.tree.map(lambda v, n=n: jnp.full(n, v), values | {"parallax": PLX})
        for n in (100, 300)
    )
    _warn_block_correlation(model, few, data, priors, None)
    with count_compiles() as compiles:
        _warn_block_correlation(model, many, data, priors, None)
    assert compiles.count == 0


def test_correlation_check_takes_an_unhashable_prior(monkeypatch):
    """NUTS allows one, so the check must not fail after the chains have run."""

    @dataclasses.dataclass  # eq without frozen: no hash
    class Unhashable:
        sigma: float

        def __call__(self, params):
            del params
            return dist.Normal(0.0, self.sigma)

    data, values = _sim_astro(600.0, 0.5, 2500.0, 3.0)
    rows = jax.tree.map(lambda v: jnp.full(3, v), values | {"parallax": PLX})
    model, priors = _astro_model(), _astro_priors() | {"ra0": Unhashable(100.0)}
    # Any correlation warns, which shows that it was computed.
    monkeypatch.setattr(rejection, "BLOCK_CORRELATION_WARNING", -1.0)
    with pytest.warns(UserWarning, match="Corrected linear blocks"):
        _warn_block_correlation(model, rows, data, priors, None, jit_per_call=True)


def test_null_model_drops_every_companion():
    """No companion at all: the background and the other extensions stay."""
    prior = TI.default_prior(
        period_min=Q(100.0, "day"), period_max=Q(1e4, "day"), sigma_a0=Q(1.0, "AU"),
        sigma_parallax=Q(20.0, "mas"), sigma_pos=Q(100.0, "mas"),
        sigma_vtan=Q(100.0, "km/s"),
    )  # fmt: skip
    b = KeplerianCompanion(TI, name="b")
    b_nl, b_lin = b.default_prior(
        period_min=Q(100.0, "day"), period_max=Q(1e4, "day"), sigma_a0=Q(1.0, "AU")
    )
    jitter = {"jitter": dist.HalfNormal(1.0)}
    prior = harv.HarvPrior(
        prior.nonlinear_priors, prior.linear_priors | b_lin, b_nl | jitter
    )
    null, null_prior = harv.models.null_model(
        _astro_model(Jitter(obs_unit="mas")), prior
    )
    assert [type(e) for e in null.extensions] == [Jitter]
    assert set(null_prior.extension_priors) == {"jitter"}
    assert set(null_prior.linear_priors) == {"ra0", "dec0", "pmra", "pmdec", "parallax"}


def test_correlation_warning_skips_an_empty_run():
    """Zero accepted samples: length-0 arrays, no zero-size reduction."""
    data, values = _sim_astro(600.0, 0.5, 2500.0, 3.0)
    empty = jax.tree.map(lambda _: jnp.zeros(0), values | {"parallax": PLX})
    _warn_block_correlation(_astro_model(), empty, data, _astro_priors(), None)


def test_companion_exact_prior_needs_linear_priors():
    """Marginalized names without priors would drop the companion's exact prior."""
    data, values = _sim_astro(600.0, 0.5, 2500.0, 3.0)
    model = AlongScanAstrometryModel(
        parameterization=ThieleInnesAstrometry(orientation_prior="gaussian"),
        extensions=(KeplerianCompanion(TI, name="b"),),
    )
    with pytest.raises(ValueError, match="needs its linear"):
        model.log_prob(values, data, marginalized_names=model._all_linear_names())
