"""Tests for the ThieleInnesRV parameterization (docs/spec.md §ThieleInnesRV).

The prior is meant to be exactly StandardRV's (Gaussian K, uniform omega), so the
main oracle is StandardRV itself: its marginal likelihood (K and v_sys integrated
analytically) averaged over a fine, uniform omega grid.
"""

from collections.abc import Iterator
from typing import ClassVar

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from jax.scipy.special import logsumexp
from scipy import integrate
from unxt import Q

import harv.models as hm
from harv.data import RVData, SystemData
from harv.distributions import QuantityDistribution as QD
from harv.models.parameterizations.base import LinearPosterior
from harv.models.parameterizations.rv import (
    StandardRV,
    ThieleInnesRV,
    _inv_k_terms,
)
from harv.models.rv import RVModel
from harv.samplers.numpyro import _build_extra_numpyro_model
from harv.samplers.rejection import RejectionSampler
from harv.simulate.rv import simulate_rv_sb1_data

from .test_thiele_innes_exact import _bound_and_exact, _random_posteriors

_AMPS = ("rv_kcosw", "rv_ksinw")
SIGMA_K = 8.0  # km/s, reference scale of both amplitudes
SIGMA_V = 20.0
NL = {"period": Q(50.0, "day"), "eccentricity": 0.3, "phase_peri": 0.2}
TI_PRIORS = {
    "rv_kcosw": dist.Normal(0.0, SIGMA_K),
    "rv_ksinw": dist.Normal(0.0, SIGMA_K),
    "v_sys": dist.Normal(0.0, SIGMA_V),
}
STD_PRIORS = {
    "rv_semiamp": dist.Normal(0.0, SIGMA_K),
    "v_sys": dist.Normal(0.0, SIGMA_V),
}

# (rv_semiamp, arg_peri, n_obs, time span in days, rv_err): weak, strong, and a
# short arc of a 50-day orbit, where the two amplitude columns nearly coincide.
CASES = {
    "weak": (0.5, 1.0, 12, 120.0, 2.0),
    "strong": (15.0, 4.0, 15, 120.0, 0.3),
    "degenerate": (3.0, 2.5, 6, 1.5, 0.05),
}


def _data(rv_semiamp, arg_peri, n_obs, span, rv_err, seed=0):
    rng = np.random.default_rng(seed)
    t = Q(jnp.asarray(np.sort(rng.uniform(0, span, n_obs))), "day")
    blank = RVData(
        time=t, rv=Q(jnp.zeros(n_obs), "km/s"), rv_err=Q(jnp.ones(n_obs), "km/s")
    )
    nl = {**NL, "arg_peri": Q(arg_peri, "rad")}
    rv = RVModel().predict(
        nl, {"rv_semiamp": jnp.asarray(rv_semiamp), "v_sys": jnp.asarray(1.5)}, blank
    )
    rv = rv + rv_err * jnp.asarray(rng.normal(size=n_obs))
    return RVData(time=t, rv=Q(rv, "km/s"), rv_err=Q(jnp.full(n_obs, rv_err), "km/s"))


def _ln_z_standard(data, n_grid=4096):
    """StandardRV's marginal likelihood, averaged over a uniform omega grid.

    The integrand is periodic in omega, so the rectangle rule converges
    exponentially fast.
    """
    model = RVModel()
    w = jnp.arange(n_grid) * (2 * jnp.pi / n_grid)

    def lp(arg_peri):
        nl = {**NL, "arg_peri": Q(arg_peri, "rad")}
        return model.log_prob(nl, data, linear_priors=STD_PRIORS)

    return logsumexp(jax.vmap(lp)(w)) - jnp.log(n_grid)


def _ln_integral_quad(m, S):
    """``ln int_0^inf g(u) du`` by adaptive quadrature in ``ln u``."""
    m, S = np.asarray(m), np.asarray(S)
    tr, det = np.trace(S), np.linalg.det(S)

    def h(x):
        u2 = np.exp(2 * x)
        D = 1 + u2 * tr + u2**2 * det
        quad = (m @ m + u2 * (m @ (tr * np.eye(2) - S) @ m)) / D
        return np.exp(-0.5 * u2 * quad + x) / np.sqrt(D)

    lam = np.linalg.eigvalsh(S)
    scales = -0.5 * np.log(np.concatenate([lam, [m @ m + 1e-300]]))
    lo, hi = scales.min() - 40.0, -0.5 * np.log(lam[0]) + 40.0
    pts = np.sort(np.clip(scales, lo, hi))
    val, _ = integrate.quad(h, lo, hi, points=pts, limit=1000, epsabs=0, epsrel=1e-12)
    return np.log(val)


class TestParameterization:
    def test_params(self):
        p = ThieleInnesRV()
        assert [x.name for x in p.nonlinear_params()] == [
            "period",
            "eccentricity",
            "phase_peri",
        ]
        assert [x.name for x in p.linear_params()] == ["rv_kcosw", "rv_ksinw", "v_sys"]
        assert p.applies_linear_prior_correction

    def test_default_prior(self):
        prior = ThieleInnesRV().default_prior(
            period_min=Q(2.0, "day"),
            period_max=Q(1000.0, "day"),
            sigma_K0=Q(30.0, "km/s"),
            sigma_v0=Q(50.0, "km/s"),
        )
        assert set(prior.nonlinear_priors) == {"period", "eccentricity", "phase_peri"}
        ref = StandardRV().default_prior(
            period_min=Q(2.0, "day"),
            period_max=Q(1000.0, "day"),
            sigma_K0=Q(30.0, "km/s"),
            sigma_v0=Q(50.0, "km/s"),
        )
        assert prior.linear_priors["rv_kcosw"] == ref.linear_priors["rv_semiamp"]
        assert prior.linear_priors["rv_ksinw"] == ref.linear_priors["rv_semiamp"]

    @pytest.mark.parametrize("arg_peri", [0.0, 1.0, 4.0])
    def test_design_matches_standard(self, arg_peri):
        data = _data(*CASES["weak"])
        rv_semiamp = 7.0
        std = RVModel().predict(
            {**NL, "arg_peri": Q(arg_peri, "rad")},
            {"rv_semiamp": jnp.asarray(rv_semiamp), "v_sys": jnp.asarray(2.0)},
            data,
        )
        ti = RVModel(parameterization=ThieleInnesRV()).predict(
            NL,
            {
                "rv_kcosw": rv_semiamp * jnp.cos(arg_peri),
                "rv_ksinw": rv_semiamp * jnp.sin(arg_peri),
                "v_sys": jnp.asarray(2.0),
            },
            data,
        )
        assert jnp.allclose(ti, std, rtol=1e-12, atol=1e-12)


class TestExactEvidence:
    @pytest.mark.parametrize("case", list(CASES))
    def test_matches_standard_marginalized_over_omega(self, case):
        """The headline claim: ThieleInnesRV's evidence is StandardRV's, exactly."""
        data = _data(*CASES[case])
        model = RVModel(parameterization=ThieleInnesRV())
        got = model.log_prob(NL, data, linear_priors=TI_PRIORS)
        assert got == pytest.approx(float(_ln_z_standard(data)), abs=1e-7)

    def test_correction_is_needed(self):
        """Without the correction the Rayleigh K prior gives a different answer."""
        data = _data(*CASES["weak"])
        model = RVModel(parameterization=ThieleInnesRV())
        c = model._build_marginalized_linear(
            NL, model._all_linear_names(), {}, data, TI_PRIORS
        )
        assert abs(float(c.dist.log_prob(c.obs) - _ln_z_standard(data))) > 1e-2

    @pytest.mark.parametrize("sigma", [1e-3, 2.0, 300.0])
    def test_zero_without_information(self, sigma):
        post = LinearPosterior(
            ("rv_kcosw", "rv_ksinw", "v_sys"),
            jnp.zeros(3),
            jnp.diag(jnp.array([sigma**2, sigma**2, 5.0])),
            jnp.array([sigma, sigma, 5.0]),
            jnp.zeros(3),
        )
        corr = ThieleInnesRV().linear_log_prior_correction(post)
        assert abs(float(corr)) < 1e-12

    def test_none_when_neither_amplitude_is_marginalized(self):
        post = LinearPosterior(("v_sys",), jnp.zeros(1), jnp.eye(1), jnp.ones(1))
        p = ThieleInnesRV()
        assert p.linear_log_prior_correction(post) is None
        assert p.linear_log_prior_correction_bound(post) is None
        assert p.sample_linear_posterior(post, jr.key(0), jnp.zeros(1)) is None

    def test_bound_is_never_below_exact(self):
        """The cheap bound of the correction (spec §`AbstractParameterization`)."""
        m, S = _random_posteriors(5000, 2)
        m[:2], S[0] = 0.0, np.eye(2)  # no information: both are 0
        post = LinearPosterior(_AMPS, m[0], S[0], jnp.full(2, SIGMA_K), jnp.zeros(2))
        bound, exact = _bound_and_exact(
            ThieleInnesRV(), post, SIGMA_K * m, SIGMA_K**2 * S
        )
        nan = np.isnan(bound)
        assert nan.mean() < 0.01
        assert np.all(nan | (bound >= exact - 1e-6))

    def test_needs_gaussian_posterior(self):
        post = LinearPosterior(("rv_kcosw", "rv_ksinw"), jnp.zeros(2), None, None)
        with pytest.raises(NotImplementedError, match="untruncated Gaussian"):
            ThieleInnesRV().linear_log_prior_correction(post)


class TestQuadrature:
    @staticmethod
    def _cases(n=60, seed=1) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        rng = np.random.default_rng(seed)
        for _ in range(n):
            s1 = 10 ** rng.uniform(-4, 1)
            s2 = s1 / 10 ** rng.uniform(0, 8)
            th = rng.uniform(0, np.pi)
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            S = R @ np.diag([s1**2, s2**2]) @ R.T
            m = rng.normal(size=2) * s1 * 10 ** rng.uniform(-3, 3)
            yield m, S

    def test_matches_adaptive_quadrature(self):
        """Fixed panels vs scipy over weak, strong and near-singular (m, S)."""
        for m, S in self._cases():
            got = logsumexp(_inv_k_terms(jnp.asarray(m), jnp.asarray(S))[1])
            assert float(got) == pytest.approx(_ln_integral_quad(m, S), abs=1e-8)

    @staticmethod
    def _ln_integral_eig(lam) -> float:
        """``ln int g`` for ``m = 0`` from ``S``'s eigenvalues alone: no ``det(S)``."""
        lam = np.asarray(lam)

        def h(x):
            return np.exp(x - 0.5 * np.sum(np.log1p(np.exp(2 * x) * lam)))

        pts = np.sort(-0.5 * np.log(lam))
        val, _ = integrate.quad(
            h, pts[0] - 40, pts[-1] + 40, points=pts, limit=1000, epsrel=1e-12
        )
        return np.log(val)

    @staticmethod
    def _rotated(lam, th=0.6) -> np.ndarray:
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        return R @ np.diag(lam) @ R.T

    @pytest.mark.parametrize("ratio", [1e-4, 1e-8, 1e-10])
    def test_correlated_zero_mean(self, ratio):
        """A correlated S against the integral written in its eigenvalues.

        m = 0 is the hard case, where g's tail reaches u = 1/sqrt(eig_min); the
        reference never forms det(S), which cancels as S's correlation -> 1.
        """
        got = logsumexp(
            _inv_k_terms(jnp.zeros(2), jnp.asarray(self._rotated([1.0, ratio])))[1]
        )
        assert float(got) == pytest.approx(
            self._ln_integral_eig([1.0, ratio]), abs=1e-8
        )

    def test_near_singular_is_capped_at_the_floor(self):
        """Eigenvalues 1 and ~1.3e-16: the smaller is rounding, and is floored.

        det(S) cancels to a few significant digits here, so the value is that of
        S with its smaller eigenvalue raised to 1e-14 of the largest variance,
        and value and gradient stay finite.
        """
        S = np.array(
            [
                [0.9126678074548391, 0.2823212366975176],
                [0.2823212366975176, 0.08733219254516093],
            ]
        )
        f = lambda m, S: logsumexp(_inv_k_terms(m, S)[1])  # noqa: E731
        got = f(jnp.zeros(2), jnp.asarray(S))
        lam_max = np.trace(S)  # to ~1e-16
        floor = 1e-14 * S[0, 0]
        ref = self._ln_integral_eig([floor * np.trace(S) / lam_max, lam_max])
        assert float(got) == pytest.approx(ref, abs=1e-6)
        for m in (jnp.zeros(2), jnp.asarray([0.3, -0.3])):
            gm, gS = jax.grad(f, argnums=(0, 1))(m, jnp.asarray(S))
            assert jnp.all(jnp.isfinite(gm))
            assert jnp.all(jnp.isfinite(gS))

    def test_grad_finite_at_zero_mean(self):
        """No-information and isotropic S: eigh and log|m| must not leak NaN."""
        f = lambda m, S: logsumexp(_inv_k_terms(m, S)[1])  # noqa: E731
        gm, gS = jax.grad(f, argnums=(0, 1))(jnp.zeros(2), 4.0 * jnp.eye(2))
        assert jnp.all(jnp.isfinite(gm))
        assert jnp.all(jnp.isfinite(gS))


class TestPosteriorDraws:
    N = 40_000

    def _setup(self):
        data = _data(*CASES["weak"], seed=3)
        model = RVModel(parameterization=ThieleInnesRV())
        return data, model

    def test_draws_match_importance_resampled_reference(self):
        data, model = self._setup()
        draws = jax.vmap(
            lambda k: model.sample_conditional_linear(
                NL, data, key=k, linear_priors=TI_PRIORS
            )
        )(jr.split(jr.key(0), self.N))

        # Reference: the Gaussian-reference conditional reweighted by 1/K, the
        # ratio of the physical prior to the reference.
        c = model._build_marginalized_linear(
            NL, model._all_linear_names(), {}, data, TI_PRIORS
        )
        ref = jax.vmap(c.dist.conditional(c.obs).sample)(jr.split(jr.key(1), self.N))
        w = 1.0 / jnp.hypot(ref[:, 0], ref[:, 1])
        w = w / w.sum()

        def stats(kc, ks, vs, weights):
            K = jnp.hypot(kc, ks)
            return jnp.array(
                [
                    weights @ K,
                    weights @ K**2,
                    weights @ (kc / K),
                    weights @ (ks / K),
                    weights @ vs,
                ]
            )

        uniform = jnp.full(self.N, 1.0 / self.N)
        got = stats(draws["rv_kcosw"], draws["rv_ksinw"], draws["v_sys"], uniform)
        want = stats(ref[:, 0], ref[:, 1], ref[:, 2], w)
        # The draws are not ~Rayleigh: the reference K mean is clearly larger.
        rayleigh = stats(ref[:, 0], ref[:, 1], ref[:, 2], uniform)
        assert rayleigh[0] - want[0] > 0.3
        assert jnp.allclose(got, want, atol=0.04, rtol=0.03)

    def test_use_mean_is_the_exact_posterior_mean(self):
        data, model = self._setup()
        got = model.sample_conditional_linear(
            NL, data, key=jr.key(0), linear_priors=TI_PRIORS, use_mean=True
        )
        c = model._build_marginalized_linear(
            NL, model._all_linear_names(), {}, data, TI_PRIORS
        )
        ref = jax.vmap(c.dist.conditional(c.obs).sample)(jr.split(jr.key(1), 400_000))
        w = 1.0 / jnp.hypot(ref[:, 0], ref[:, 1])
        want = (w / w.sum()) @ ref
        vec = jnp.array([got["rv_kcosw"], got["rv_ksinw"], got["v_sys"]])
        assert jnp.allclose(vec, want, atol=0.02)


class TestTransformations:
    def test_log_prob_jit_vmap_grad(self):
        data = _data(*CASES["strong"])
        model = RVModel(parameterization=ThieleInnesRV())

        def lp(period, ecc):
            nl = {**NL, "period": Q(period, "day"), "eccentricity": ecc}
            return model.log_prob(nl, data, linear_priors=TI_PRIORS)

        periods = jnp.array([30.0, 50.0, 70.0])
        eccs = jnp.array([0.1, 0.3, 0.5])
        batched = jax.jit(jax.vmap(lp))(periods, eccs)
        eager = jnp.array([lp(p, e) for p, e in zip(periods, eccs, strict=True)])
        assert jnp.allclose(batched, eager, rtol=1e-12)
        g = jax.grad(lp, argnums=(0, 1))(50.0, 0.3)
        assert all(jnp.isfinite(x) for x in g)

    def test_sample_conditional_jit(self):
        data = _data(*CASES["strong"])
        model = RVModel(parameterization=ThieleInnesRV())
        f = jax.jit(
            lambda k: model.sample_conditional_linear(
                NL, data, key=k, linear_priors=TI_PRIORS
            )
        )
        out = f(jr.key(2))
        assert all(jnp.isfinite(v) for v in out.values())


class TestJoint:
    def test_joint_marginalization_path_refuses(self):
        data = _data(*CASES["weak"])
        model = hm.JointModel(
            components={
                "a": RVModel(parameterization=ThieleInnesRV()),
                "b": RVModel(),
            },
            shared_params=("period", "eccentricity", "phase_peri"),
            shared_linear_params=("v_sys",),
        )
        priors = {
            **{f"a.{k}": v for k, v in TI_PRIORS.items() if k != "v_sys"},
            "b.rv_semiamp": STD_PRIORS["rv_semiamp"],
            "v_sys": STD_PRIORS["v_sys"],
        }
        nl = {**NL, "b.arg_peri": Q(1.0, "rad")}
        with pytest.raises(NotImplementedError, match="ThieleInnesRV"):
            model.log_prob(nl, SystemData(a=data, b=data), linear_priors=priors)


@pytest.mark.filterwarnings("ignore:Under-resolved rejection run:UserWarning")
def test_rejection_sampler_recovers_orbit():
    data, _ = simulate_rv_sb1_data(
        seed=7,
        n_obs=20,
        period=Q(73.0, "day"),
        eccentricity=0.25,
        rv_semiamp=Q(12.0, "km/s"),
        rv_err=Q(0.3, "km/s"),
    )
    prior = ThieleInnesRV().default_prior(
        period_min=Q(2.0, "day"),
        period_max=Q(1000.0, "day"),
        sigma_K0=Q(30.0, "km/s"),
        sigma_v0=Q(50.0, "km/s"),
    )
    model = RVModel(parameterization=ThieleInnesRV())
    sampler = RejectionSampler(prior, model, batch_size=20_000)
    samples = sampler.run(data, n_prior_samples=200_000, key=jr.key(0))
    conv = samples.convert_parameterization(source=ThieleInnesRV(), target=StandardRV())
    period = float(jnp.median(conv["period"].ustrip("day")))
    K = float(jnp.median(conv["rv_semiamp"].ustrip("km/s")))
    assert period == pytest.approx(73.0, rel=0.02)
    assert pytest.approx(12.0, rel=0.1) == K


class TestNeverSilentlyRayleigh:
    """Wherever the exact K-prior correction cannot apply, ThieleInnesRV raises."""

    @staticmethod
    def _model_data() -> tuple[RVModel, RVData]:
        return RVModel(parameterization=ThieleInnesRV()), _data(*CASES["weak"])

    def test_full_numpyro_model_refuses(self):
        model, data = self._model_data()
        with pytest.raises(ValueError, match="StandardRV"):
            model.numpyro_model(
                {"period": dist.Uniform(10, 100)}, data, TI_PRIORS, marginalized=False
            )

    @pytest.mark.parametrize(
        "marg", [("rv_kcosw", "v_sys"), ("v_sys",), ("rv_ksinw",), ()]
    )
    def test_partial_marginalization_refuses(self, marg):
        model, data = self._model_data()
        explicit = {
            n: jnp.asarray(1.0) for n in model._all_linear_names() if n not in marg
        }
        with pytest.raises(ValueError, match="StandardRV"):
            model.log_prob(
                NL,
                data,
                linear_priors=TI_PRIORS,
                marginalized_names=marg,
                linear_values=explicit,
            )

    def test_non_gaussian_amplitude_prior_refuses(self):
        model, data = self._model_data()
        priors = {**TI_PRIORS, "rv_ksinw": dist.Uniform(-10.0, 10.0)}
        with pytest.raises(ValueError, match="StandardRV"):
            model.log_prob({**NL, "rv_ksinw": 1.0}, data, linear_priors=priors)

    def test_sample_conditional_partial_refuses(self):
        model, data = self._model_data()
        with pytest.raises(ValueError, match="StandardRV"):
            model.sample_conditional_linear(
                {**NL, "rv_kcosw": jnp.asarray(1.0), "rv_ksinw": jnp.asarray(1.0)},
                data,
                key=jr.key(0),
                linear_priors=TI_PRIORS,
                marginalized_names=("v_sys",),
            )

    def test_hook_refuses_one_amplitude(self):
        post = LinearPosterior(
            ("rv_kcosw", "v_sys"),
            jnp.zeros(2),
            jnp.eye(2),
            jnp.ones(2),
            jnp.zeros(2),
        )
        with pytest.raises(ValueError, match="StandardRV"):
            ThieleInnesRV().linear_log_prior_correction(post)
        with pytest.raises(ValueError, match="StandardRV"):
            ThieleInnesRV().linear_log_prior_correction_bound(post)

    def test_default_prior_needs_both_overrides(self):
        with pytest.raises(TypeError, match="rv_kcosw"):
            ThieleInnesRV().default_prior(
                period_min=Q(2.0, "day"),
                period_max=Q(1000.0, "day"),
                sigma_K0=Q(30.0, "km/s"),
                sigma_v0=Q(50.0, "km/s"),
                rv_ksinw=dist.Normal(0.0, 3.0),
            )

    @pytest.mark.parametrize(
        "override",
        [
            {"rv_ksinw": dist.Normal(0.0, 2 * SIGMA_K)},  # unequal scales
            {
                "rv_kcosw": dist.Normal(1.0, SIGMA_K),  # nonzero mean
                "rv_ksinw": dist.Normal(1.0, SIGMA_K),
            },
        ],
    )
    def test_reference_prior_must_be_isotropic_and_zero_mean(self, override):
        model, data = self._model_data()
        with pytest.raises(Exception, match="zero-mean"):
            jax.block_until_ready(
                model.log_prob(NL, data, linear_priors={**TI_PRIORS, **override})
            )


def test_rejection_sampler_with_sampled_amplitudes_refuses():
    """Prior-cache amplitudes would be N(0, sigma_K^2) each: a Rayleigh K prior."""
    data, _ = simulate_rv_sb1_data(seed=7, n_obs=12)
    prior = ThieleInnesRV().default_prior(
        period_min=Q(2.0, "day"),
        period_max=Q(1000.0, "day"),
        sigma_v0=Q(50.0, "km/s"),
        rv_kcosw=QD(dist.Normal(0.0, 30.0), "km/s"),
        rv_ksinw=QD(dist.Normal(0.0, 30.0), "km/s"),
    )
    model = RVModel(parameterization=ThieleInnesRV())
    sampler = RejectionSampler(prior, model, marginalized_names=("v_sys",))
    with pytest.raises(ValueError, match="StandardRV"):
        sampler.run(data, n_prior_samples=1000, key=jr.key(0))


@pytest.mark.parametrize("marginalized", [False, True])
@pytest.mark.parametrize("fixed", [(), ("rv_kcosw",), _AMPS])
def test_extra_model_refuses(fixed, marginalized):
    """extra_model: refused unless both amplitudes stay free and marginalized."""
    model = RVModel(parameterization=ThieleInnesRV())
    data = _data(*CASES["weak"])
    priors = {
        "period": QD(dist.Uniform(40.0, 60.0), "day"),
        "eccentricity": dist.Uniform(0.0, 0.5),
        "phase_peri": dist.Uniform(0.0, 1.0),
    }
    fn = _build_extra_numpyro_model(
        model,
        priors,
        lambda _: {n: jnp.asarray(1.0) for n in fixed},
        marginalized,
        None,
        data,
        TI_PRIORS,
    )
    run = numpyro.handlers.seed(fn, jr.key(0))
    if marginalized and not fixed:  # both amplitudes marginalized: the exact path
        assert "ln_lik" in numpyro.handlers.trace(run).get_trace()
        return
    with pytest.raises(ValueError, match="StandardRV"):
        run()


@pytest.mark.parametrize("marginalized", [False, True])
@pytest.mark.parametrize("fixed", [(), ("rv_kcosw",), _AMPS])
def test_extra_model_without_linear_priors(fixed, marginalized):
    """Without a linear-prior dict, amplitudes extra_model leaves out are refused.

    They would otherwise sit at 0 in the bare likelihood, with no prior. Setting
    both is the user's own reparameterization and runs.
    """
    model = RVModel(parameterization=ThieleInnesRV())
    priors = {
        "period": QD(dist.Uniform(40.0, 60.0), "day"),
        "eccentricity": dist.Uniform(0.0, 0.5),
        "phase_peri": dist.Uniform(0.0, 1.0),
    }
    fn = _build_extra_numpyro_model(
        model,
        priors,
        lambda _: {n: jnp.asarray(1.0) for n in fixed},
        marginalized,
        None,
        _data(*CASES["weak"]),
        None,
    )
    run = numpyro.handlers.seed(fn, jr.key(0))
    if fixed == _AMPS and not marginalized:
        site = numpyro.handlers.trace(run).get_trace()["ln_lik"]
        assert bool(jnp.isfinite(site["fn"].log_prob(site["value"])))
        return
    # marginalized=True with no priors also refuses v_sys (no linear_priors).
    with pytest.raises(ValueError, match=r"StandardRV|linear_priors"):
        run()


@pytest.mark.parametrize("builder", ["extra_model", "numpyro_model"])
def test_amplitudes_fixed_by_delta_priors_build(builder):
    """Both amplitudes fixed by Delta priors, only v_sys marginalized: allowed.

    The build-time checks must count Delta priors as fixed, as
    ``_build_marg_blocks`` does; one Delta alone is still refused.
    """
    model = RVModel(parameterization=ThieleInnesRV())
    data = _data(*CASES["weak"])
    priors = {
        "period": QD(dist.Uniform(40.0, 60.0), "day"),
        "eccentricity": dist.Uniform(0.0, 0.5),
        "phase_peri": dist.Uniform(0.0, 1.0),
    }

    def build(lp):
        if builder == "numpyro_model":
            return model.numpyro_model(priors, data, lp, marginalized_names=("v_sys",))
        return _build_extra_numpyro_model(
            model,
            priors,
            lambda _: {},
            marginalized=True,
            marginalized_names=("v_sys",),
            data=data,
            effective_linear_prior=lp,
        )

    one = {**TI_PRIORS, "rv_kcosw": dist.Delta(jnp.asarray(1.0))}
    both = {**one, "rv_ksinw": dist.Delta(jnp.asarray(0.5))}
    tr = numpyro.handlers.trace(numpyro.handlers.seed(build(both), jr.key(0)))
    site = tr.get_trace()["ln_lik"]
    assert bool(jnp.isfinite(site["fn"].log_prob(site["value"])))
    with pytest.raises(ValueError, match="StandardRV"):
        numpyro.handlers.seed(build(one), jr.key(0))()


def test_extra_model_without_linear_priors_standard_runs():
    """The check is a no-op for StandardRV: the bare likelihood runs as before."""
    priors = {
        "period": QD(dist.Uniform(40.0, 60.0), "day"),
        "eccentricity": dist.Uniform(0.0, 0.5),
        "phase_peri": dist.Uniform(0.0, 1.0),
        "arg_peri": QD(dist.Uniform(0.0, 6.0), "rad"),
    }
    fn = _build_extra_numpyro_model(
        RVModel(),
        priors,
        lambda _: {},
        marginalized=False,
        marginalized_names=None,
        data=_data(*CASES["weak"]),
        effective_linear_prior=None,
    )
    site = numpyro.handlers.trace(numpyro.handlers.seed(fn, jr.key(0))).get_trace()
    assert bool(jnp.isfinite(site["ln_lik"]["fn"].log_prob(site["ln_lik"]["value"])))


class TestActualMarginalizedSetIsChecked:
    """Amplitudes requested as marginalized but made explicit later, by a value or a
    ``Delta`` prior, are refused too: the check reads the marginalized set actually
    built, on every path (spec §ThieleInnesRV)."""

    ALL = (*_AMPS, "v_sys")
    VALUES: ClassVar = {n: jnp.asarray(1.0) for n in _AMPS}

    def _calls(self, how):
        """``(log_prob, sample_conditional_linear)`` thunks for one bypass route."""
        model, data = RVModel(parameterization=ThieleInnesRV()), _data(*CASES["weak"])
        nl, extra = NL, {}
        kw = {"linear_priors": TI_PRIORS, "marginalized_names": self.ALL}
        if how == "auto_values":  # auto mode: values in the parameter dict
            kw = {"linear_priors": TI_PRIORS}
            nl = {**NL, **self.VALUES}
        elif how == "manual_values":
            extra = dict(self.VALUES)
        elif how == "value_and_delta":
            kw["linear_priors"] = {**TI_PRIORS, "rv_ksinw": dist.Delta(1.0)}
            extra = {"rv_kcosw": jnp.asarray(1.0)}
        else:  # one_delta
            kw["linear_priors"] = {**TI_PRIORS, "rv_ksinw": dist.Delta(1.0)}
        return (
            lambda: model.log_prob(nl, data, linear_values=extra or None, **kw),
            lambda: model.sample_conditional_linear(
                nl, data, key=jr.key(0), explicit_linear=extra or None, **kw
            ),
        )

    # Auto-mode sampling ignores values of marginalized names, so it has no
    # "auto_values" route.
    @pytest.mark.parametrize(
        ("how", "path"),
        [
            ("auto_values", 0),
            *(
                (how, path)
                for how in ("manual_values", "value_and_delta", "one_delta")
                for path in (0, 1)
            ),
        ],
    )
    def test_refuses(self, how, path):
        with pytest.raises(ValueError, match="StandardRV"):
            self._calls(how)[path]()

    @pytest.mark.parametrize("wrap", [False, True], ids=["Delta", "QD_Delta"])
    @pytest.mark.parametrize("joint", [False, True], ids=["single", "JointModel"])
    @pytest.mark.parametrize("manual", [False, True], ids=["auto", "manual"])
    def test_both_fixed_by_delta_is_allowed(self, manual, joint, wrap):
        """Both fixed: no prior on them is needed, so no correction, in every mode
        (spec): a finite likelihood, and draws that keep the fixed values."""
        data = _data(*CASES["weak"])
        delta = {
            n: QD(dist.Delta(1.0), "km/s") if wrap else dist.Delta(1.0) for n in _AMPS
        }
        priors = {**TI_PRIORS, **delta}
        model = RVModel(parameterization=ThieleInnesRV())
        sd = data
        if joint:
            sd = SystemData(a=data, b=data)
            model = hm.JointModel(
                components={"a": model, "b": RVModel()},
                shared_params=("period", "eccentricity", "phase_peri"),
            )
            priors = {
                **{f"a.{k}": v for k, v in priors.items()},
                **{f"b.{k}": v for k, v in STD_PRIORS.items()},
            }
        kw = {"linear_priors": priors}
        if manual:
            kw["marginalized_names"] = tuple(priors) if joint else self.ALL
        nl = {**NL, "b.arg_peri": Q(1.0, "rad")} if joint else NL
        lp = model.log_prob(nl, sd, **kw)
        out = model.sample_conditional_linear(nl, sd, key=jr.key(0), **kw)
        out = out["a"] if joint else out
        assert bool(jnp.isfinite(lp))
        assert all(float(out[n]) == pytest.approx(1.0) for n in _AMPS)

    def test_marginalizing_without_priors_raises(self):
        """Marginalized names without linear_priors raise for the exact prior,
        rather than silently evaluating explicitly without it (review, PR 132)."""
        data = _data(*CASES["weak"])
        given = {n: jnp.asarray(1.0) for n in self.ALL}
        model = RVModel(parameterization=ThieleInnesRV())
        joint = hm.JointModel(
            components={"a": model, "b": RVModel()},
            shared_params=("period", "eccentricity", "phase_peri"),
        )
        values = {
            **NL,
            "b.arg_peri": Q(1.0, "rad"),
            "b.rv_semiamp": jnp.asarray(1.0),
            "b.v_sys": jnp.asarray(1.0),
            **{f"a.{n}": v for n, v in given.items()},
        }
        sd = SystemData(a=data, b=data)
        calls = (
            lambda: model.log_prob(
                NL, data, marginalized_names=self.ALL, linear_values=given
            ),
            lambda: model.log_prob(
                NL, data, marginalized_names=("v_sys",), linear_values=given
            ),
            lambda: joint.log_prob(
                values, sd, marginalized_names=("a.v_sys", "b.v_sys")
            ),
        )
        for call in calls:
            with pytest.raises(ValueError, match="pass linear_priors"):
                call()
        assert bool(jnp.isfinite(model.log_prob(NL, data, linear_values=given)))

    @pytest.mark.parametrize("all_fixed", [True, False], ids=["all", "one"])
    def test_auto_mode_delta_with_given_values(self, all_fixed):
        """Auto mode with Delta-fixed amplitudes whose values also sit in the values
        dict (a posterior row from a fixed run): all fixed gives the Delta-fixed
        likelihood, as on HEAD; one fixed still raises (review round 8)."""
        model, data = RVModel(parameterization=ThieleInnesRV()), _data(*CASES["weak"])
        priors = dict(TI_PRIORS)
        fixed = _AMPS if all_fixed else _AMPS[:1]
        priors.update({n: dist.Delta(1.0) for n in fixed})
        given = {**NL, **{n: jnp.asarray(1.0) for n in fixed}}
        if all_fixed:
            want = model.log_prob(NL, data, linear_priors=priors)
            got = model.log_prob(given, data, linear_priors=priors)
            assert float(got) == pytest.approx(float(want))
        else:
            with pytest.raises(ValueError, match="StandardRV"):
                model.log_prob(given, data, linear_priors=priors)

    @pytest.mark.parametrize("n_delta", [2, 1])
    def test_delta_with_empty_marginalized_names(self, n_delta):
        """marginalized_names=() with priors raises, even with every amplitude
        Delta-fixed: that call never applies the Delta values (review round 7).
        All-Delta works where they are applied, through marginalization
        (test_all_fixed_by_delta_is_allowed)."""
        model, data = RVModel(parameterization=ThieleInnesRV()), _data(*CASES["weak"])
        delta = {n: dist.Delta(1.0) for n in _AMPS[:n_delta]}
        priors = {**TI_PRIORS, **delta}
        values = {**NL, **self.VALUES, "v_sys": jnp.asarray(1.0)}
        calls = (
            lambda: model.log_prob(
                values, data, linear_priors=priors, marginalized_names=()
            ),
            lambda: model.sample_conditional_linear(
                values, data, key=jr.key(0), linear_priors=priors, marginalized_names=()
            ),
        )
        for call in calls:
            with pytest.raises(ValueError, match="StandardRV"):
                call()

    @pytest.mark.parametrize("path", [0, 1], ids=["log_prob", "sample"])
    def test_joint_model_one_delta_refuses(self, path):
        """The per-component path (the joint one refuses ThieleInnesRV outright);
        JointModel drops values of marginalized names, so Delta is its route."""
        data = _data(*CASES["weak"])
        model = hm.JointModel(
            components={"a": RVModel(parameterization=ThieleInnesRV()), "b": RVModel()},
            shared_params=("period", "eccentricity", "phase_peri"),
        )
        priors = {
            **{f"a.{k}": v for k, v in TI_PRIORS.items()},
            "a.rv_ksinw": dist.Delta(1.0),
            **{f"b.{k}": v for k, v in STD_PRIORS.items()},
        }
        kw = {"linear_priors": priors, "marginalized_names": tuple(priors)}
        nl = {**NL, "b.arg_peri": Q(1.0, "rad")}
        sd = SystemData(a=data, b=data)
        calls = (
            lambda: model.log_prob(nl, sd, **kw),
            lambda: model.sample_conditional_linear(nl, sd, key=jr.key(0), **kw),
        )
        with pytest.raises(ValueError, match="StandardRV"):
            calls[path]()
