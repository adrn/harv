"""Unit tests for the OutlierMixture extension and its model-layer support.

Spec §OutlierMixture; the math is ``docs/outlier-likelihood.md``.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from jax.scipy.special import logsumexp
from jax.scipy.stats import norm
from unxt import Q

from harv import GaiaAstrometryData, GaiaAstrometryModel, JointModel, RVData, RVModel
from harv.data import SourceData
from harv.distributions import QD
from harv.models.extensions import AbstractExtension, OutlierMixture
from harv.models.extensions.outliers import FLAG_KEY

SCALE = Q(5.0, "km/s")
SIGMA = 2.0  # km/s
LP = {
    "rv_semiamp": QD(dist.Normal(5.0, 5.0), "km/s"),
    "v_sys": QD(dist.Normal(0.0, 10.0), "km/s"),
}
NL = {
    "period": Q(100.0, "day"),
    "eccentricity": 0.3,
    "phase_peri": 0.1,
    "arg_peri": Q(1.0, "rad"),
}
F = 0.2


def _rv(err=SIGMA) -> RVData:
    """Six RV points; the fourth sits far from the others."""
    return RVData(
        time=Q(jnp.array([0.0, 21.0, 47.0, 66.0, 90.0, 133.0]), "day"),
        rv=Q(jnp.array([3.0, -2.0, 1.5, 25.0, -4.0, 2.0]), "km/s"),
        rv_err=Q(jnp.broadcast_to(jnp.asarray(err), (6,)), "km/s"),
    )


def _model() -> RVModel:
    return RVModel(extensions=(OutlierMixture(scale=SCALE),))


def _with(flags=None, f=F) -> dict:
    values = {**NL, "outlier_fraction": f}
    if flags is not None:
        values[FLAG_KEY] = jnp.asarray(flags, dtype=float)
    return values


class _Promote(AbstractExtension):
    """Test-only: turns a diagonal covariance into a full one, like GP does."""

    def extra_params(self):
        return ()

    def modify_covariance(self, cov, data, nonlinear_values):
        return jnp.diag(cov) if cov.ndim == 1 else cov


class TestExtension:
    def test_declares_outlier_fraction(self):
        params = OutlierMixture(scale=SCALE).extra_params()
        assert [(p.name, p.linear) for p in params] == [("outlier_fraction", False)]

    def test_adds_flagged_scale_in_observation_units(self):
        ext = OutlierMixture(scale=Q(5000.0, "m/s"))  # converted to the data's km/s
        cov = jnp.full(6, 4.0)
        flags = jnp.array([0.0, 1.0, 0.5, 0.0, 1.0, 0.0])
        out = ext.modify_covariance(cov, _rv(), {FLAG_KEY: flags})
        assert jnp.allclose(out, cov + 25.0 * flags)

    def test_without_flags_is_a_no_op(self):
        cov = jnp.full(6, 4.0)
        out = OutlierMixture(scale=SCALE).modify_covariance(cov, _rv(), {})
        assert out is cov

    def test_rejects_a_full_covariance(self):
        ext = OutlierMixture(scale=SCALE)
        with pytest.raises(NotImplementedError, match="diagonal"):
            ext.modify_covariance(jnp.eye(6), _rv(), {FLAG_KEY: jnp.zeros(6)})


class TestComponentModel:
    def test_flag_conditional_log_prob_matches_inflated_errors(self):
        flags = jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 1.0])
        got = _model().log_prob(_with(flags), _rv(), linear_priors=LP)
        err = jnp.sqrt(SIGMA**2 + flags * 25.0)
        want = RVModel().log_prob(NL, _rv(err), linear_priors=LP)
        assert jnp.allclose(got, want, rtol=1e-12)

    def test_marginalized_entry_points_require_flags(self):
        model = _model()
        with pytest.raises(ValueError, match="no closed form"):
            model.log_prob(_with(), _rv(), linear_priors=LP)
        with pytest.raises(ValueError, match="no closed form"):
            model.sample_conditional_linear(
                _with(), _rv(), key=jax.random.key(0), linear_priors=LP
            )

    @pytest.mark.parametrize("order", [0, 1])
    def test_rejects_a_full_covariance_in_either_order(self, order):
        exts = (OutlierMixture(scale=SCALE), _Promote())
        model = RVModel(extensions=exts if order == 0 else exts[::-1])
        linear = {"rv_semiamp": jnp.asarray(5.0), "v_sys": jnp.asarray(0.0)}
        with pytest.raises(NotImplementedError, match="diagonal"):
            model.log_prob(_with(), _rv(), linear_values=linear)

    def test_rejects_two_outlier_mixtures(self):
        ext = OutlierMixture(scale=SCALE)
        model = RVModel(extensions=(ext, ext))
        with pytest.raises(ValueError, match="at most one"):
            model.log_prob(_with(), _rv(), linear_values={"v_sys": jnp.asarray(0.0)})

    def test_explicit_likelihood_is_the_per_point_mixture(self):
        linear = {"rv_semiamp": jnp.asarray(6.0), "v_sys": jnp.asarray(1.0)}
        got = _model().log_prob(_with(), _rv(), linear_values=linear)
        resid = jnp.asarray(_rv().rv.value) - RVModel().predict(NL, linear, _rv())
        want = jnp.sum(
            jnp.log(
                (1 - F) * norm.pdf(resid, 0.0, SIGMA)
                + F * norm.pdf(resid, 0.0, jnp.sqrt(SIGMA**2 + 25.0))
            )
        )
        assert jnp.allclose(got, want, rtol=1e-12)

    def test_explicit_likelihood_at_zero_fraction_is_gaussian(self):
        linear = {"rv_semiamp": jnp.asarray(6.0), "v_sys": jnp.asarray(1.0)}
        got = _model().log_prob(_with(f=0.0), _rv(), linear_values=linear)
        want = RVModel().log_prob(NL, _rv(), linear_values=linear)
        assert jnp.allclose(got, want, rtol=1e-12)

    def test_explicit_likelihood_under_jit_and_grad(self):
        model, data = _model(), _rv()

        def ln_lik(f, k):
            return model.log_prob(
                _with(f=f),
                data,
                linear_values={"rv_semiamp": k, "v_sys": jnp.asarray(1.0)},
            )

        value = jax.jit(ln_lik)(0.2, 6.0)
        grads = jax.jit(jax.grad(ln_lik, argnums=(0, 1)))(0.2, 6.0)
        assert jnp.isfinite(value)
        assert all(jnp.isfinite(g) for g in grads)

    def test_outlier_probability_is_the_responsibility(self):
        linear = {"rv_semiamp": jnp.asarray(6.0), "v_sys": jnp.asarray(1.0)}
        got = _model().outlier_probability(_with(), linear, _rv())
        resid = jnp.asarray(_rv().rv.value) - RVModel().predict(NL, linear, _rv())
        out = F * norm.pdf(resid, 0.0, jnp.sqrt(SIGMA**2 + 25.0))
        want = out / (out + (1 - F) * norm.pdf(resid, 0.0, SIGMA))
        assert got.shape == (6,)
        assert jnp.allclose(got, want, rtol=1e-10)
        assert int(jnp.argmax(got)) == 3  # the discrepant point

    def test_flags_do_not_change_the_explicit_paths(self):
        # The flags are summed out there; passing them along must not add s^2 twice.
        linear = {"rv_semiamp": jnp.asarray(6.0), "v_sys": jnp.asarray(1.0)}
        model, flags = _model(), jnp.ones(6)
        for method in (model.outlier_probability, model._log_prob_explicit):
            with_flags = method(_with(flags), linear, _rv())
            assert jnp.allclose(with_flags, method(_with(), linear, _rv()))

    def test_outlier_probability_needs_the_extension(self):
        with pytest.raises(ValueError, match="needs an OutlierMixture"):
            RVModel().outlier_probability(NL, {"v_sys": jnp.asarray(0.0)}, _rv())

    def test_marginal_sum_over_flags_matches_integrated_explicit_likelihood(self):
        """note Eq. (marginal-sum) == integral of Eq. (explicit) times the beta prior.

        The left side sums the flag-conditional marginals (the marginalized path)
        over all 2^6 flag vectors; the right side integrates the explicit mixture
        likelihood (the NUTS path) times N(beta | prior) over (K, v_sys) on a grid.
        """
        model, data = _model(), _rv()
        flags = jnp.array(list(itertools.product([0.0, 1.0], repeat=6)))
        lng = jax.vmap(lambda b: model.log_prob(_with(b), data, linear_priors=LP))(
            flags
        )
        n_out = flags.sum(1)
        lhs = logsumexp(lng + n_out * jnp.log(F) + (6 - n_out) * jnp.log1p(-F))

        k = jnp.linspace(-25.0, 35.0, 601)
        v = jnp.linspace(-50.0, 50.0, 1001)
        kk, vv = (a.ravel() for a in jnp.meshgrid(k, v))

        def ln_integrand(k_, v_):
            ln_lik = model.log_prob(
                _with(), data, linear_values={"rv_semiamp": k_, "v_sys": v_}
            )
            return ln_lik + norm.logpdf(k_, 5.0, 5.0) + norm.logpdf(v_, 0.0, 10.0)

        ln_f = jax.lax.map(lambda x: ln_integrand(*x), (kk, vv), batch_size=65536)
        rhs = logsumexp(ln_f) + jnp.log((k[1] - k[0]) * (v[1] - v[0]))
        assert jnp.allclose(lhs, rhs, atol=1e-6)


def _joint_data(rv_err=0.5) -> SourceData:
    rng = np.random.default_rng(42)
    n_ast, n_rv = 20, 8
    astro = GaiaAstrometryData(
        time=Q(jnp.linspace(0.0, 1500.0, n_ast), "day"),
        al_position=Q(jnp.asarray(rng.normal(0.0, 0.3, n_ast)), "mas"),
        al_position_err=Q(jnp.full(n_ast, 0.1), "mas"),
        scan_angle=Q(jnp.asarray(rng.uniform(0, 2 * np.pi, n_ast)), "rad"),
        parallax_factor=jnp.asarray(rng.uniform(-1, 1, n_ast)),
    )
    rv = RVData(
        time=Q(jnp.linspace(200.0, 1700.0, n_rv), "day"),
        rv=Q(jnp.asarray(rng.normal(0.0, 3.0, n_rv)), "km/s"),
        rv_err=Q(jnp.broadcast_to(jnp.asarray(rv_err), (n_rv,)), "km/s"),
    )
    return SourceData(rv=rv, astro=astro)


JOINT_LP = {
    "astro.ra0": QD(dist.Normal(0.0, 10.0), "mas"),
    "astro.dec0": QD(dist.Normal(0.0, 10.0), "mas"),
    "astro.pmra": QD(dist.Normal(0.0, 20.0), "mas/yr"),
    "astro.pmdec": QD(dist.Normal(0.0, 20.0), "mas/yr"),
    "astro.parallax": QD(dist.Normal(5.0, 1.0), "mas"),
    "astro.semi_major_axis": QD(dist.Normal(0.0, 2.0), "mas"),
    "rv.v_sys": QD(dist.Normal(0.0, 10.0), "km/s"),
}
JOINT_NL = {
    "period": Q(300.0, "day"),
    "eccentricity": 0.3,
    "phase_peri": 0.2,
    "arg_peri": Q(1.0, "rad"),
    "lon_asc_node": Q(2.0, "rad"),
    "cos_i": 0.4,
    "astro.parallax": jnp.asarray(5.0),
}


def _joint(rv_extensions=()) -> JointModel:
    return JointModel.for_rv_and_gaia(
        components={
            "rv": RVModel(extensions=rv_extensions),
            "astro": GaiaAstrometryModel(),
        }
    )


class TestJointModel:
    @pytest.mark.parametrize("tied", [True, False], ids=["joint-path", "per-component"])
    def test_routed_flags_match_inflated_errors(self, tied):
        lp = (
            JOINT_LP
            if tied
            else {**JOINT_LP, "rv.rv_semiamp": QD(dist.Normal(0.0, 30.0), "km/s")}
        )
        flags = jnp.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        values = {**JOINT_NL, "rv.outlier_fraction": F, f"rv.{FLAG_KEY}": flags}
        got = _joint((OutlierMixture(scale=SCALE),)).log_prob(
            values, _joint_data(), linear_priors=lp
        )
        err = jnp.sqrt(0.25 + flags * 25.0)
        want = _joint().log_prob(JOINT_NL, _joint_data(err), linear_priors=lp)
        assert jnp.allclose(got, want, rtol=1e-12)

    def test_joint_path_requires_flags(self):
        values = {**JOINT_NL, "rv.outlier_fraction": F}
        with pytest.raises(ValueError, match="no closed form"):
            _joint((OutlierMixture(scale=SCALE),)).log_prob(
                values, _joint_data(), linear_priors=JOINT_LP
            )

    def test_outlier_probability_per_component(self):
        model = _joint((OutlierMixture(scale=SCALE),))
        values = {**JOINT_NL, "rv.outlier_fraction": F, f"rv.{FLAG_KEY}": jnp.zeros(8)}
        linear = model.sample_conditional_linear(
            values, _joint_data(), key=jax.random.key(0), linear_priors=JOINT_LP
        )
        p = model.outlier_probability(values, linear, _joint_data())
        assert set(p) == {"rv"}
        assert p["rv"].shape == (8,)
        assert bool(jnp.all((p["rv"] >= 0) & (p["rv"] <= 1)))
