"""Tests for ThieleInnesGaiaAstrometry's exact physical prior.

docs/spec.md §ThieleInnesGaiaAstrometry: with the correction on, the prior on the
Thiele-Innes constants is StandardGaiaAstrometry's (uniform omega, Omega, cos i and a
half-normal a_0), integrated as a (U, V) Gaussian scale mixture by fixed quadrature.
The oracles here never use that mixture: the evidence is checked against a brute-force
integral over (a_0, omega, Omega, cos i) through harv's own ``thiele_innes_unit`` (and
once through StandardGaiaAstrometry itself), the quadrature against adaptive
quadrature of the same integrand, and the draws against importance-reweighted
reference draws.
"""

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
from harv.data import SourceData
from harv.distributions import QuantityDistribution as QD
from harv.kepler.orbits import thiele_innes_unit
from harv.models.astrometry import AlongScanAstrometryModel
from harv.models.parameterizations.base import LinearPosterior
from harv.models.parameterizations.gaia import (
    _TI_TO_Z,
    StandardGaiaAstrometry,
    ThieleInnesGaiaAstrometry,
)
from harv.samplers.numpyro import _build_extra_numpyro_model
from harv.samplers.rejection import RejectionSampler
from harv.simulate.astrometry import simulate_gaia_epoch_astrometry
from harv.stats.marginalized import ResolvedLinearPrior

TI = ("ti_A", "ti_B", "ti_F", "ti_G")
SIGMA_A = 2.0  # mas: the physical a_0 scale; the reference is sqrt(2) SIGMA_A
PERIOD = 400.0  # day
NL = {"period": Q(PERIOD, "day"), "eccentricity": 0.3, "phase_peri": 0.2}
OTHER = {
    "ra0": dist.Normal(0.0, 50.0),
    "dec0": dist.Normal(0.0, 50.0),
    "pmra": dist.Normal(0.0, 50.0),
    "pmdec": dist.Normal(0.0, 50.0),
    "parallax": dist.Normal(10.0, 5.0),
}
PRIORS = {**OTHER, **{n: dist.Normal(0.0, np.sqrt(2.0) * SIGMA_A) for n in TI}}

# (semi_major_axis [mas], inclination [deg], al_error [mas], data baseline [day]):
# a weak signal, a strong one, near face-on, a non-detection, and a sub-orbit arc
# where the orbit columns nearly coincide with proper motion and acceleration.
CASES = {
    "weak": (0.4, 60.0, 1.0, 1800.0),
    "strong": (1.5, 60.0, 0.3, 1800.0),
    "face_on": (1.5, 8.0, 0.3, 1800.0),
    "nondetection": (0.0, 60.0, 0.3, 1800.0),
    "sub_orbit": (1.5, 120.0, 0.3, 150.0),
}


def _data(a, inc, err, baseline, seed=1):
    data, _ = simulate_gaia_epoch_astrometry(
        seed=seed,
        n_obs=60,
        baseline=Q(baseline, "day"),
        period=Q(PERIOD, "day"),
        eccentricity=0.3,
        time_peri=Q(0.2 * PERIOD, "day"),
        arg_peri=Q(0.7, "rad"),
        lon_asc_node=Q(2.1, "rad"),
        inclination=Q(inc, "deg"),
        semi_major_axis=Q(a, "mas"),
        parallax=Q(10.0, "mas"),
        mu_alpha=Q(3.0, "mas/yr"),
        mu_delta=Q(-2.0, "mas/yr"),
        al_error=Q(err, "mas"),
        time_ref=Q(0.0, "day"),
    )
    return data


def _model(correct=True):
    return AlongScanAstrometryModel(
        parameterization=ThieleInnesGaiaAstrometry(apply_jacobian_correction=correct)
    )


def _reference_posterior(data) -> LinearPosterior:
    """The conditional under the Gaussian reference, as the hooks receive it."""
    model = _model()
    names = model._all_linear_names()
    c = model._build_marginalized_linear(NL, names, {}, data, PRIORS)
    cond = c.dist.conditional(c.obs)
    prior = c.dist.prior_distribution
    return LinearPosterior(
        c.marg_names,
        cond.mean,
        cond.covariance_matrix,
        jnp.sqrt(prior.variance),
        prior.mean,
    )


def _ti_block(post):
    ix = np.array([post.names.index(n) for n in TI])
    return np.asarray(post.mean)[ix], np.asarray(post.cov)[np.ix_(ix, ix)]


def _ln_ratio_brute(post, n_ang=256, n_cos=256):
    """ln(Z_phys / Z_ref) by integrating the physical prior directly.

    ``t = a tau(omega, Omega, cos i)`` with ``tau`` from harv's
    ``thiele_innes_unit``; the signed-Gaussian ``a`` (half-normal ``|a|``) is
    integrated in closed form, ``omega`` and ``Omega`` by the periodic trapezoid
    rule and ``cos i`` by Gauss-Legendre.
    """
    m, S = _ti_block(post)
    P = np.linalg.inv(S)
    s2 = 2 * SIGMA_A**2  # reference variance of each constant
    ln_const = (
        -0.5 * m @ P @ m
        - 0.5 * np.linalg.slogdet(2 * np.pi * S)[1]
        + 2 * np.log(2 * np.pi * s2)
    )
    x, w = np.polynomial.legendre.leggauss(n_cos)
    phi = 2 * np.pi * np.arange(n_ang) / n_ang
    w_, O_ = (jnp.asarray(g) for g in np.meshgrid(phi, phi, indexing="ij"))
    trig = (jnp.cos(w_), jnp.sin(w_), jnp.cos(O_), jnp.sin(O_))
    terms = []
    for ci, wc in zip(x, w, strict=True):
        tau = np.stack(thiele_innes_unit(*trig, float(ci)), -1)
        q = 1 + SIGMA_A**2 * (
            np.einsum("...i,ij,...j->...", tau, P, tau) - np.sum(tau**2, -1) / s2
        )
        beta = tau @ (P @ m)
        lv = -0.5 * np.log(q) + 0.5 * SIGMA_A**2 * beta**2 / q
        terms.append(np.log(wc / 2) + logsumexp(lv) - np.log(lv.size))
    return ln_const + float(logsumexp(np.array(terms)))


def _ln_integrand_np(m, S, u, x):
    """The (U, V) integrand from its definition, ``V = sin^2 x`` (spec)."""
    d = np.array([1, 1, 0, 0]) * (u * np.sin(x)) ** 2
    d = d + np.array([0, 0, 1, 1]) * (u * np.cos(x)) ** 2
    c = np.sqrt(1 - d)
    M = np.diag(d) + c[:, None] * S * c[None, :]
    _, logdet = np.linalg.slogdet(M)
    return -0.5 * logdet - 0.5 * (c * m) @ np.linalg.solve(M, c * m)


def _ln_integral_adaptive(m, S):
    grid = [
        _ln_integrand_np(m, S, u, x)
        for u in np.geomspace(1e-4, 1, 40)
        for x in np.linspace(1e-4, np.pi / 2 - 1e-4, 80)
    ]
    scale = max(grid)

    def inner(u):
        return integrate.quad(
            lambda x: np.exp(_ln_integrand_np(m, S, u, x) - scale),
            0,
            np.pi / 2,
            epsabs=0,
            epsrel=1e-10,
            limit=400,
        )[0]

    val = integrate.quad(inner, 0, 1, epsabs=0, epsrel=1e-10, limit=400)[0]
    return scale + np.log(2 / np.pi * val)


def _z_block(post):
    """``(m, S)`` of ``z / sigma_a``."""
    m, S = _ti_block(post)
    R = _TI_TO_Z / SIGMA_A
    return R @ m, R @ S @ R.T


@pytest.fixture(scope="module")
def posteriors():
    return {name: _reference_posterior(_data(*case)) for name, case in CASES.items()}


class TestExactEvidence:
    @pytest.mark.parametrize("case", list(CASES))
    def test_matches_brute_force_physical_prior(self, posteriors, case):
        post = posteriors[case]
        got = ThieleInnesGaiaAstrometry().linear_log_prior_correction(post)
        want = _ln_ratio_brute(post)
        assert float(got) == pytest.approx(want, abs=1e-4)

    def test_brute_force_is_converged(self, posteriors):
        post = posteriors["strong"]
        assert _ln_ratio_brute(post) == pytest.approx(
            _ln_ratio_brute(post, n_ang=384, n_cos=384), abs=1e-6
        )

    def test_log_prob_equals_standard_averaged_over_orientation(self):
        """End to end: the same evidence as StandardGaiaAstrometry (spec)."""
        data = _data(*CASES["weak"])
        got = _model().log_prob(NL, data, linear_priors=PRIORS)

        std = AlongScanAstrometryModel(parameterization=StandardGaiaAstrometry())
        std_priors = {**OTHER, "semi_major_axis": dist.Normal(0.0, SIGMA_A)}

        def lp(w, Om, ci):
            nl = {
                **NL,
                "arg_peri": Q(w, "rad"),
                "lon_asc_node": Q(Om, "rad"),
                "cos_i": ci,
            }
            return std.log_prob(nl, data, linear_priors=std_priors)

        n = 32
        phi = 2 * jnp.pi * jnp.arange(n) / n
        x, wc = np.polynomial.legendre.leggauss(n)
        grid = jnp.meshgrid(phi, phi, jnp.asarray(x), indexing="ij")
        ln = jax.jit(jax.vmap(lp))(*(g.ravel() for g in grid)).reshape(n, n, n)
        want = logsumexp(ln + jnp.log(jnp.asarray(wc) / 2)) - 2 * jnp.log(n)
        assert float(got) == pytest.approx(float(want), abs=1e-4)

    def test_correction_is_needed(self, posteriors):
        """The Gaussian reference alone is off by nats; so was the old correction."""
        for post in posteriors.values():
            c = ThieleInnesGaiaAstrometry().linear_log_prior_correction(post)
            assert abs(float(c)) > 0.5

    @pytest.mark.parametrize("scale", [0.5, 2.0])
    def test_zero_without_information(self, scale):
        post = LinearPosterior(
            TI, jnp.zeros(4), scale**2 * jnp.eye(4), jnp.full(4, scale), jnp.zeros(4)
        )
        c = ThieleInnesGaiaAstrometry().linear_log_prior_correction(post)
        assert abs(float(c)) < 1e-4


class TestQuadrature:
    """The fixed (U, V) rule against adaptive quadrature of the same integrand."""

    @pytest.mark.parametrize("case", ["weak", "strong", "face_on", "sub_orbit"])
    def test_matches_adaptive_quadrature(self, posteriors, case):
        post = posteriors[case]
        m, S = _z_block(post)
        got = ThieleInnesGaiaAstrometry().linear_log_prior_correction(post)
        assert float(got) == pytest.approx(_ln_integral_adaptive(m, S), abs=1e-4)

    @pytest.mark.parametrize(
        ("m", "w"),
        [
            ([0.6, -0.2, 0.01, 0.005], 1e-3),  # strong, very nearly face-on
            ([1e-4, 2e-4, -1e-4, 0.0], 1e-4),  # tiny amplitude, very strong data
            ([0.4, 0.3, -0.3, 0.4], 0.02),  # edge-on
        ],
        ids=["face_on_strong", "small_amplitude", "edge_on"],
    )
    def test_extreme_posteriors(self, m, w):
        m = np.asarray(m)
        rng = np.random.default_rng(0)
        A = rng.normal(size=(4, 4))
        S = w**2 * (np.eye(4) + 0.3 * (A @ A.T) / 4)
        post = LinearPosterior(
            TI,
            jnp.asarray(np.linalg.solve(_TI_TO_Z, m)),
            jnp.asarray(np.linalg.solve(_TI_TO_Z, np.linalg.solve(_TI_TO_Z, S).T)),
            jnp.full(4, np.sqrt(2.0)),
            jnp.zeros(4),
        )
        got = ThieleInnesGaiaAstrometry().linear_log_prior_correction(post)
        assert float(got) == pytest.approx(_ln_integral_adaptive(m, S), abs=1e-4)


class TestPosteriorDraws:
    N = 40_000

    @staticmethod
    def _reference_draws(data, n, key) -> tuple:
        """Gaussian-reference draws and their physical/reference prior ratio."""
        model = _model()
        c = model._build_marginalized_linear(
            NL, model._all_linear_names(), {}, data, PRIORS
        )
        ref = jax.vmap(c.dist.conditional(c.obs).sample)(jr.split(key, n))
        ix = jnp.array([c.marg_names.index(t) for t in TI])
        z = ref[:, ix] @ jnp.asarray(_TI_TO_Z).T
        rp, rm = jnp.hypot(z[:, 0], z[:, 1]), jnp.hypot(z[:, 2], z[:, 3])
        ln_w = -rp * rm / SIGMA_A**2 - jnp.log((rp + rm) * rp * rm)
        return ref, c.marg_names, jax.nn.softmax(ln_w)

    @staticmethod
    def _stats(values, names, weights) -> jax.Array:
        z = values[:, [names.index(t) for t in TI]] @ jnp.asarray(_TI_TO_Z).T
        rp, rm = jnp.hypot(z[:, 0], z[:, 1]), jnp.hypot(z[:, 2], z[:, 3])
        a0, cos_i = rp + rm, (rp - rm) / (rp + rm)
        return jnp.array(
            [
                weights @ a0,
                weights @ a0**2,
                weights @ cos_i,
                weights @ values[:, names.index("parallax")],
            ]
        )

    def test_draws_match_importance_reweighted_reference(self):
        data = _data(*CASES["strong"])
        model = _model()
        draws = jax.jit(
            jax.vmap(
                lambda k: model.sample_conditional_linear(
                    NL, data, key=k, linear_priors=PRIORS
                )
            )
        )(jr.split(jr.key(0), self.N))
        ref, names, w = self._reference_draws(data, 400_000, jr.key(1))
        got = self._stats(
            jnp.stack([draws[n] for n in names], -1),
            names,
            jnp.full(self.N, 1 / self.N),
        )
        want = self._stats(ref, names, w)
        unweighted = self._stats(ref, names, jnp.full(len(ref), 1 / len(ref)))
        assert jnp.allclose(got, want, rtol=2e-3, atol=2e-3)
        # ...and the reweighting is visible at that tolerance
        assert not jnp.allclose(unweighted, want, rtol=2e-3, atol=2e-3)

    def test_use_mean_is_the_exact_posterior_mean(self):
        data = _data(*CASES["strong"])
        got = _model().sample_conditional_linear(
            NL, data, key=jr.key(0), linear_priors=PRIORS, use_mean=True
        )
        ref, names, w = self._reference_draws(data, 400_000, jr.key(2))
        want = w @ ref
        vec = jnp.array([got[n] for n in names])
        assert jnp.allclose(vec, want, atol=3e-3)

    def test_truncated_reference_draws(self):
        """scale_parallax marginalizes parallax under a HalfNormal: a truncated box."""
        data = _data(*CASES["strong"])
        param = ThieleInnesGaiaAstrometry()
        prior = param.default_prior(
            period_min=Q(10.0, "day"),
            period_max=Q(1000.0, "day"),
            sigma_a0=Q(0.2, "AU"),
            sigma_parallax=Q(10.0, "mas"),
            sigma_pos=Q(50.0, "mas"),
            sigma_vtan=Q(50.0, "km/s"),
            scale_parallax=Q(10.0, "mas"),
        )
        model = AlongScanAstrometryModel(parameterization=param)
        assert "parallax" in model.marginalized_params(prior.linear_priors)
        draws = jax.vmap(
            lambda k: model.sample_conditional_linear(
                NL, data, key=k, linear_priors=prior.linear_priors
            )
        )(jr.split(jr.key(3), 2000))
        assert all(bool(jnp.all(jnp.isfinite(v))) for v in draws.values())
        assert bool(jnp.all(draws["parallax"] >= 0))
        mean = model.sample_conditional_linear(
            NL, data, key=jr.key(0), linear_priors=prior.linear_priors, use_mean=True
        )
        assert float(mean["parallax"]) == pytest.approx(
            float(jnp.mean(draws["parallax"])), abs=0.05
        )


class TestTransformations:
    def test_log_prob_jit_vmap_grad(self):
        data = _data(*CASES["strong"])
        model = _model()

        def lp(period, ecc):
            nl = {**NL, "period": Q(period, "day"), "eccentricity": ecc}
            return model.log_prob(nl, data, linear_priors=PRIORS)

        periods = jnp.array([300.0, 400.0, 500.0])
        eccs = jnp.array([0.1, 0.3, 0.5])
        batched = jax.jit(jax.vmap(lp))(periods, eccs)
        eager = jnp.array([lp(p, e) for p, e in zip(periods, eccs, strict=True)])
        assert jnp.allclose(batched, eager, rtol=1e-12)
        g = jax.grad(lp, argnums=(0, 1))(400.0, 0.3)
        assert all(bool(jnp.isfinite(x)) for x in g)

    def test_grad_matches_finite_difference(self):
        data = _data(*CASES["strong"])
        model = _model()

        def lp(ecc):
            return model.log_prob(
                {**NL, "eccentricity": ecc}, data, linear_priors=PRIORS
            )

        g = jax.grad(lp)(0.3)
        h = 1e-5
        fd = (lp(0.3 + h) - lp(0.3 - h)) / (2 * h)
        assert float(g) == pytest.approx(float(fd), rel=1e-3, abs=1e-3)


@pytest.mark.filterwarnings("ignore:Under-resolved rejection run:UserWarning")
def test_rejection_sampler_recovers_orbit():
    data, _ = simulate_gaia_epoch_astrometry(
        seed=5,
        n_obs=60,
        period=Q(300.0, "day"),
        eccentricity=0.2,
        semi_major_axis=Q(2.0, "mas"),
        inclination=Q(50.0, "deg"),
        parallax=Q(10.0, "mas"),
        al_error=Q(0.2, "mas"),
    )
    param = ThieleInnesGaiaAstrometry()
    prior = param.default_prior(
        period_min=Q(20.0, "day"),
        period_max=Q(2000.0, "day"),
        sigma_a0=Q(0.5, "AU"),
        sigma_parallax=Q(20.0, "mas"),
        sigma_pos=Q(100.0, "mas"),
        sigma_vtan=Q(100.0, "km/s"),
        scale_parallax=Q(10.0, "mas"),
    )
    model = AlongScanAstrometryModel(parameterization=param)
    sampler = RejectionSampler(prior, model, batch_size=20_000)
    samples = sampler.run(data, n_prior_samples=200_000, key=jr.key(0))
    conv = samples.thiele_innes_to_campbell()
    period = float(jnp.median(conv["period"].ustrip("day")))
    a0 = float(jnp.median(conv["semi_major_axis"].ustrip("mas")))
    assert period == pytest.approx(300.0, rel=0.02)
    assert a0 == pytest.approx(2.0, rel=0.1)


class TestNeverSilentlyGaussian:
    """Wherever the exact prior cannot apply, harv raises (spec)."""

    @staticmethod
    def _model_data() -> tuple:
        return _model(), _data(*CASES["weak"])

    def test_full_numpyro_model_refuses(self):
        model, data = self._model_data()
        with pytest.raises(ValueError, match="StandardGaiaAstrometry"):
            model.numpyro_model(
                {"period": dist.Uniform(10, 100)}, data, PRIORS, marginalized=False
            )

    def test_full_numpyro_model_allowed_without_correction(self):
        _, data = self._model_data()
        fn = _model(correct=False).numpyro_model(
            {"period": dist.Uniform(10, 100)}, data, PRIORS, marginalized=False
        )
        assert callable(fn)

    def test_joint_full_numpyro_model_refuses(self):
        model, data = self._model_data()
        joint = hm.JointModel(
            components={"a": model, "b": model},
            shared_params=("period", "eccentricity", "phase_peri"),
        )
        priors = {f"{c}.{k}": v for c in "ab" for k, v in PRIORS.items()}
        with pytest.raises(ValueError, match="StandardGaiaAstrometry"):
            joint.numpyro_model(
                {"period": dist.Uniform(10, 100)},
                SourceData(a=data, b=data),
                priors,
                marginalized=False,
            )

    @pytest.mark.parametrize(
        "marg",
        [
            ("ra0", "dec0", "pmra", "pmdec", "parallax", "ti_A", "ti_B", "ti_F"),
            ("ra0", "dec0", "pmra", "pmdec", "parallax"),
        ],
    )
    def test_partial_marginalization_refuses(self, marg):
        model, data = self._model_data()
        explicit = {
            n: jnp.asarray(1.0) for n in model._all_linear_names() if n not in marg
        }
        with pytest.raises(ValueError, match="StandardGaiaAstrometry"):
            model.log_prob(
                NL,
                data,
                linear_priors=PRIORS,
                marginalized_names=marg,
                linear_values=explicit,
            )

    def test_non_gaussian_constant_prior_refuses(self):
        model, data = self._model_data()
        priors = {**PRIORS, "ti_G": dist.Uniform(-10.0, 10.0)}
        with pytest.raises(ValueError, match="StandardGaiaAstrometry"):
            model.log_prob({**NL, "ti_G": 1.0}, data, linear_priors=priors)

    def test_sample_conditional_partial_refuses(self):
        model, data = self._model_data()
        with pytest.raises(ValueError, match="StandardGaiaAstrometry"):
            model.sample_conditional_linear(
                {**NL, "ti_A": jnp.asarray(1.0)},
                data,
                key=jr.key(0),
                linear_priors=PRIORS,
                marginalized_names=("ra0", "dec0", "ti_B", "ti_F", "ti_G"),
            )

    def test_hook_refuses_some_constants(self):
        post = LinearPosterior(
            ("ti_A", "ti_B", "ra0"),
            jnp.zeros(3),
            jnp.eye(3),
            jnp.ones(3),
            jnp.zeros(3),
        )
        with pytest.raises(ValueError, match="StandardGaiaAstrometry"):
            ThieleInnesGaiaAstrometry().linear_log_prior_correction(post)

    @pytest.mark.parametrize(
        "override",
        [
            {"ti_F": dist.Normal(0.0, 2 * SIGMA_A)},  # unequal scales
            {n: dist.Normal(0.5, np.sqrt(2.0) * SIGMA_A) for n in TI},  # nonzero mean
        ],
    )
    def test_reference_prior_must_be_isotropic_and_zero_mean(self, override):
        model, data = self._model_data()
        with pytest.raises(Exception, match="zero-mean"):
            jax.block_until_ready(
                model.log_prob(NL, data, linear_priors={**PRIORS, **override})
            )

    def test_mixture_prior_refuses(self):
        model, data = self._model_data()
        mixture = dist.MixtureSameFamily(
            dist.Categorical(jnp.array([0.3, 0.7])),
            dist.Normal(jnp.array([0.0, 5.0]), jnp.array([30.0, 30.0])),
        )
        with pytest.raises(NotImplementedError, match="mixture"):
            model.log_prob(NL, data, linear_priors={**PRIORS, "ra0": mixture})

    def test_two_truncated_parameters_refuse(self):
        model, data = self._model_data()
        priors = {
            **PRIORS,
            "parallax": dist.HalfNormal(20.0),
            "pmra": dist.HalfNormal(50.0),
        }
        with pytest.raises(NotImplementedError, match="one truncated"):
            model.log_prob(NL, data, linear_priors=priors)

    def test_rejection_sampler_with_sampled_constants_refuses(self):
        _, data = self._model_data()
        # Prior-cache constants would be N(0, 2 sigma_a^2) each: the reference.
        prior = ThieleInnesGaiaAstrometry().default_prior(
            period_min=Q(20.0, "day"),
            period_max=Q(2000.0, "day"),
            sigma_parallax=Q(20.0, "mas"),
            sigma_pos=Q(100.0, "mas"),
            sigma_vtan=Q(100.0, "km/s"),
            scale_parallax=Q(10.0, "mas"),
            **{n: QD(dist.Normal(0.0, 3.0), "mas") for n in TI},
        )
        sampler = RejectionSampler(
            prior, _model(), marginalized_names=("ra0", "dec0", "pmra", "pmdec")
        )
        with pytest.raises(ValueError, match="StandardGaiaAstrometry"):
            sampler.run(data, n_prior_samples=1000, key=jr.key(0))


@pytest.mark.parametrize("marginalized", [False, True])
@pytest.mark.parametrize("fixed", [(), ("ti_A",), TI])
def test_extra_model_refuses(fixed, marginalized):
    """extra_model: refused unless all four constants stay free and marginalized."""
    model = _model()
    data = _data(*CASES["weak"])
    priors = {
        "period": QD(dist.Uniform(300.0, 500.0), "day"),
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
        PRIORS,
    )
    run = numpyro.handlers.seed(fn, jr.key(0))
    if marginalized and not fixed:  # all four marginalized: the exact path
        assert "ln_lik" in numpyro.handlers.trace(run).get_trace()
        return
    with pytest.raises(ValueError, match="StandardGaiaAstrometry"):
        run()


class TestTruncatedUnderflow:
    """A truncated reference whose box mass underflows must not give NaN."""

    @staticmethod
    def _posterior(plx_mean, corr, m_z) -> LinearPosterior:
        """Parallax (truncated at 0, sd 1) correlated with z_+ (sd 0.02 sigma_a)."""
        names = ("parallax", *TI)
        sd = np.array([1.0, *([0.02 * np.sqrt(2.0)] * 4)])
        C = np.eye(5)
        C[0, 1] = C[1, 0] = corr  # parallax with ti_A
        cov = sd[:, None] * C * sd[None, :]
        mean = np.array([plx_mean, m_z, 0.0, 0.0, 0.0])
        prior = ResolvedLinearPrior(
            loc=jnp.zeros((1, 5)),
            scale=jnp.asarray([[10.0, *([np.sqrt(2.0)] * 4)]]),
            ln_weights=jnp.zeros(1),
            low=jnp.array([0.0, *([-jnp.inf] * 4)]),
            high=jnp.full(5, jnp.inf),
            low_finite=(True, False, False, False, False),
            high_finite=(False,) * 5,
            names=names,
        )
        return LinearPosterior(
            names,
            jnp.asarray(mean),
            jnp.asarray(cov),
            prior.scale[0],
            prior.loc[0],
            prior,
        )

    def test_reference_box_underflow_gives_minus_inf(self):
        post = self._posterior(plx_mean=-60.0, corr=0.0, m_z=0.5)
        c = ThieleInnesGaiaAstrometry().linear_log_prior_correction(post)
        assert float(c) == -jnp.inf
        draw = ThieleInnesGaiaAstrometry().sample_linear_posterior(
            post, jr.key(0), post.mean
        )
        assert bool(jnp.all(jnp.isfinite(draw)))

    def test_use_mean_ignores_nodes_with_underflowing_box(self):
        # The reference box mass is fine, but nodes that pin z near 0 shift the
        # parallax tens of sigma below the box.
        post = self._posterior(plx_mean=-3.0, corr=0.95, m_z=2.0)
        p = ThieleInnesGaiaAstrometry()
        assert bool(jnp.isfinite(p.linear_log_prior_correction(post)))
        mean = p.sample_linear_posterior(post, jr.key(0), post.mean, use_mean=True)
        assert bool(jnp.all(jnp.isfinite(mean)))
        draw = p.sample_linear_posterior(post, jr.key(1), post.mean)
        assert bool(jnp.all(jnp.isfinite(draw)))


def test_joint_path_refuses_unmarginalized_constants():
    """Shared parallax forces the joint path; it must check the constants too."""
    data = _data(*CASES["weak"])
    model = hm.JointModel(
        components={
            "a": _model(),
            "b": AlongScanAstrometryModel(parameterization=StandardGaiaAstrometry()),
        },
        shared_params=("period", "eccentricity", "phase_peri"),
        shared_linear_params=("parallax",),
    )
    priors = {
        "parallax": OTHER["parallax"],
        **{f"a.{k}": v for k, v in PRIORS.items() if k != "parallax"},
        **{f"b.{k}": v for k, v in OTHER.items() if k != "parallax"},
        "b.semi_major_axis": dist.Normal(0.0, SIGMA_A),
    }
    values = {
        **NL,
        **{f"a.{n}": jnp.asarray(0.1) for n in TI},
        "b.arg_peri": Q(0.7, "rad"),
        "b.lon_asc_node": Q(2.1, "rad"),
        "b.cos_i": 0.5,
    }
    marg = (
        "parallax",
        *(f"{c}.{n}" for c in "ab" for n in ("ra0", "dec0", "pmra", "pmdec")),
        "b.semi_major_axis",
    )
    with pytest.raises(ValueError, match="StandardGaiaAstrometry"):
        model.log_prob(
            values,
            SourceData(a=data, b=data),
            linear_priors=priors,
            marginalized_names=marg,
        )
