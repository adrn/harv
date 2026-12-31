"""Tests for ThieleInnesAstrometry's exact physical prior.

docs/spec.md §ThieleInnesAstrometry: with the correction on, the prior on the
Thiele-Innes constants is StandardAstrometry's (uniform omega, Omega, cos i and a
half-normal a_0), integrated as a (U, V) Gaussian scale mixture by fixed quadrature.
The oracles here never use that mixture: the evidence is checked against a brute-force
integral over (a_0, omega, Omega, cos i) through harv's own ``thiele_innes_unit`` (and
once through StandardAstrometry itself), the quadrature against adaptive
quadrature of the same integrand, a dense graded rule, and the same expectation
written in z space, and the draws against importance-reweighted reference draws and
that dense rule.
"""

import itertools
import pickle
from typing import ClassVar

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from jax.scipy.special import logsumexp
from scipy import integrate, stats
from unxt import Q

import harv.models as hm
from harv.data import RVData, SourceData
from harv.distributions import QuantityDistribution as QD
from harv.kepler.orbits import thiele_innes_unit
from harv.models.astrometry import AlongScanAstrometryModel
from harv.models.component import _linear_posterior
from harv.models.parameterizations import gaia as gaia_mod
from harv.models.parameterizations.base import LinearPosterior
from harv.models.parameterizations.gaia import (
    _TI_TO_Z,
    StandardAstrometry,
    ThieleInnesAstrometry,
    _ti_ln_box,
    _ti_problem,
)
from harv.models.rv import RVModel
from harv.samplers.numpyro import _build_extra_numpyro_model
from harv.samplers.rejection import RejectionSampler
from harv.simulate.astrometry import simulate_gaia_epoch_astrometry
from harv.stats.marginalized import ResolvedLinearPrior, _ln_correction_bound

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
    orientation = "exact" if correct else "gaussian"
    return AlongScanAstrometryModel(
        parameterization=ThieleInnesAstrometry(orientation_prior=orientation)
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


def _posterior_z(m, S) -> LinearPosterior:
    """The ``ti_*`` posterior whose ``z / sigma_a`` block is ``N(m, S)`` (sigma_a 1)."""
    Ri = np.linalg.inv(_TI_TO_Z)
    return LinearPosterior(
        TI,
        jnp.asarray(Ri @ m),
        jnp.asarray(Ri @ S @ Ri.T),
        jnp.full(4, np.sqrt(2.0)),
        jnp.zeros(4),
    )


@jax.jit
def _correction_z(m, S):
    """The correction for the z-block ``N(m, S)``, jitted: one compile for all."""
    post = LinearPosterior(TI, m, S, jnp.full(4, np.sqrt(2.0)), jnp.zeros(4))
    return ThieleInnesAstrometry().linear_log_prior_correction(post)


_correction_z_grad = jax.jit(jax.grad(_correction_z, argnums=(0, 1)))


def _correction_at(m, S):
    post = _posterior_z(m, S)
    return float(_correction_z(post.mean, post.cov))


def _ln_ratio_z(m, S, n=16):
    """The correction in z space, independent of the (U, V) mixture (spec).

    The physical over reference prior density of ``z / sigma_a`` is
    ``sqrt(2/pi) exp(-r+ r-) / (r+ r- (r+ + r-))``, ``r+- = |z+-|``; its expectation
    under ``N(m, S)`` by tensor Gauss-Hermite in ``S``'s eigenbasis. Only for ``N(m,
    S)`` many widths from ``r+ = 0`` and ``r- = 0``, where that is smooth.
    """
    lam, Q = np.linalg.eigh(S)
    t, w = np.polynomial.hermite_e.hermegauss(n)
    grid = np.stack(np.meshgrid(*([t] * 4), indexing="ij"), -1).reshape(-1, 4)
    ln_w = np.log(w / w.sum())[np.indices((n,) * 4).reshape(4, -1)].sum(0)
    z = m + (grid * np.sqrt(lam)) @ Q.T
    rp, rm = np.hypot(z[:, 0], z[:, 1]), np.hypot(z[:, 2], z[:, 3])
    ln_h = -rp * rm - np.log(rp * rm * (rp + rm))
    return 0.5 * np.log(2 / np.pi) + float(logsumexp(ln_h + ln_w))


def _cross_S(eps, *vs: np.ndarray) -> np.ndarray:
    """Identity squeezed to variance ``eps`` along each (orthonormal) ``v``."""
    return np.eye(4) - (1 - eps) * sum(np.outer(v, v) for v in vs)


_V45 = np.array([1.0, 0.0, 1.0, 0.0]) / np.sqrt(2)  # Re z+ + Re z-: across the pairs
_V45B = np.array([0.0, 1.0, 0.0, -1.0]) / np.sqrt(2)
_V22 = np.array([np.cos(np.pi / 8), 0.0, np.sin(np.pi / 8), 0.0])
_M = np.array([0.3, -0.2, 0.1, 0.4])


def _random_posteriors(n, k, seed=0) -> tuple[np.ndarray, np.ndarray]:
    """``n`` posteriors ``N(m, S)`` of Gaussian data under a ``N(0, I_k)`` prior.

    Along each of ``k`` random directions the data hold 1e-12 to 1e8 times the
    prior's information; the truth is up to 15 prior widths out.
    """
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, k, k)))
    info = 10 ** rng.uniform(-12, 8, (n, k))
    truth = rng.normal(size=(n, k))
    truth *= rng.uniform(0, 15, (n, 1)) / np.linalg.norm(truth, axis=1)[:, None]
    m = (info * truth + np.sqrt(info) * rng.normal(size=(n, k))) / (1 + info)
    S = np.einsum("nij,nj,nkj->nik", q, 1 / (1 + info), q)
    return np.einsum("nij,nj->ni", q, m), S


def _bound_and_exact(hook, post, means, covs) -> tuple[np.ndarray, np.ndarray]:
    """``hook``'s correction bounds and corrections, for ``post`` at each mean, cov."""

    def both(mean, cov) -> tuple:
        p = post._replace(mean=mean, cov=cov)
        return (
            hook.linear_log_prior_correction_bound(p),
            hook.linear_log_prior_correction(p),
        )

    bound, exact = jax.jit(jax.vmap(both))(jnp.asarray(means), jnp.asarray(covs))
    return np.asarray(bound), np.asarray(exact)


@pytest.fixture(scope="module")
def posteriors():
    return {name: _reference_posterior(_data(*case)) for name, case in CASES.items()}


class TestExactEvidence:
    @pytest.mark.parametrize("case", list(CASES))
    def test_matches_brute_force_physical_prior(self, posteriors, case):
        post = posteriors[case]
        got = ThieleInnesAstrometry().linear_log_prior_correction(post)
        want = _ln_ratio_brute(post)
        assert float(got) == pytest.approx(want, abs=1e-4)

    def test_brute_force_is_converged(self, posteriors):
        post = posteriors["strong"]
        assert _ln_ratio_brute(post) == pytest.approx(
            _ln_ratio_brute(post, n_ang=384, n_cos=384), abs=1e-6
        )

    def test_log_prob_equals_standard_averaged_over_orientation(self):
        """End to end: the same evidence as StandardAstrometry (spec)."""
        data = _data(*CASES["weak"])
        got = _model().log_prob(NL, data, linear_priors=PRIORS)

        std = AlongScanAstrometryModel(parameterization=StandardAstrometry())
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
            c = ThieleInnesAstrometry().linear_log_prior_correction(post)
            assert abs(float(c)) > 0.5

    @pytest.mark.parametrize("scale", [0.5, 2.0])
    def test_zero_without_information(self, scale):
        post = LinearPosterior(
            TI, jnp.zeros(4), scale**2 * jnp.eye(4), jnp.full(4, scale), jnp.zeros(4)
        )
        c = ThieleInnesAstrometry().linear_log_prior_correction(post)
        assert abs(float(c)) < 1e-4


class TestQuadrature:
    """The fixed (U, V) rule against adaptive quadrature of the same integrand."""

    @pytest.mark.parametrize("case", ["weak", "strong", "face_on", "sub_orbit"])
    def test_matches_adaptive_quadrature(self, posteriors, case):
        post = posteriors[case]
        m, S = _z_block(post)
        got = ThieleInnesAstrometry().linear_log_prior_correction(post)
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
        got = ThieleInnesAstrometry().linear_log_prior_correction(post)
        assert float(got) == pytest.approx(_ln_integral_adaptive(m, S), abs=1e-4)

    # Reference values: a dense composite Gauss-Legendre rule in (U, x), panels
    # graded geometrically to U = 0, U = 1, x = 0 and x = pi/2 (~7e6 nodes; doubling
    # it changes nothing at 1e-15), which agrees with _ln_ratio_z to 1e-14 where both
    # apply. The rule before the fix used only the 2x2 blocks' widths and missed the
    # narrow cross-pair direction: off by 0.08 nats at eps = 1e-4, 0.7 at 1e-8.
    @pytest.mark.parametrize(
        ("eps", "m", "vs", "want"),
        [
            (1e-2, 0, (_V45,), 1.3258361511210104),
            (1e-4, 0, (_V45,), 1.946363385107152),
            (1e-8, 0, (_V45,), 2.603838463689178),
            (1e-2, 1, (_V45,), 0.38679834589707224),
            (1e-4, 1, (_V45,), 0.3105960572499799),
            (1e-8, 1, (_V45,), 0.3099845203306681),
            (1e-6, 1, (_V22,), 0.18207577821812276),
            (1e-8, 2, (_V45, _V45B), 1.489470978290094),
        ],
    )
    def test_cross_pair_correlation(self, eps, m, vs, want):
        """z+ and z- correlated up to 1 - 1e-8 (Copilot, PR 132)."""
        m = (np.zeros(4), _M, np.array([0.5, 0.1, -0.2, 0.3]))[m]
        assert _correction_at(m, _cross_S(eps, *vs)) == pytest.approx(want, abs=1e-4)

    @pytest.mark.parametrize("a", [4.0, 6.0, 8.0, 10.0, 15.0])
    @pytest.mark.parametrize("direction", ["tilted", "edge_on", "correlated"])
    def test_far_from_origin(self, a, direction):
        """Data putting a_0 many sigma_a out: the integrand is a narrow peak at U -> 1.

        Against the z-space form, which shares nothing with the (U, V) rule. The rule
        before the fix was off by 1e-3 nats at |m| = 4 and 0.3 at 8.
        """
        rng = np.random.default_rng(3)
        Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        S = 1e-3 * np.eye(4)
        d = np.array([1.0, 0.0, 0.3, 0.0])
        if direction == "edge_on":
            d = np.ones(4)
        elif direction == "correlated":
            S = 1e-3 * Q @ np.diag([1e-2, 0.1, 1.0, 3.0]) @ Q.T
            d = np.array([0.6, -0.5, 0.3, 0.4])
        m = a * d / np.linalg.norm(d)
        assert _correction_at(m, S) == pytest.approx(_ln_ratio_z(m, S), abs=1e-4)

    @pytest.mark.parametrize("eps", [1e-15, 1e-16, 0.0])
    @pytest.mark.parametrize("vs", ["v45", "random", "rank2"])
    @pytest.mark.parametrize("m", [0, 1], ids=["m0", "m"])
    def test_pinned_combination_is_finite(self, eps, vs, m):
        """z+ and z- correlated to within rounding of 1, or exactly singular S:
        value and gradient stay finite (review, PR 132: the conditional widths
        rounded <= 0 and gave NaN; an exactly singular S did before the fix too)."""
        rng = np.random.default_rng(7)
        v = rng.normal(size=4)
        v /= np.linalg.norm(v)
        w = rng.normal(size=4)
        w -= (w @ v) * v
        w /= np.linalg.norm(w)
        dirs = {"v45": (_V45,), "random": (v,), "rank2": (v, w)}[vs]
        m = (np.zeros(4), _M)[m]
        post = _posterior_z(m, _cross_S(eps, *dirs))
        val = _correction_z(post.mean, post.cov)
        grads = _correction_z_grad(post.mean, post.cov)
        assert bool(jnp.isfinite(val))
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads)
        if vs == "v45" and m.any():
            # insensitive to how tightly the combination is pinned: as at 1e-8
            assert float(val) == pytest.approx(0.3099845203306681, abs=1e-4)
        if vs == "v45" and not m.any():
            # with m = 0 the exact value grows like ln(1 / eps) without bound;
            # S is floored at 1e-14 of its largest variance (spec), so it is
            # finite and above the eps = 1e-8 value
            assert float(val) > 2.603838463689178  # the eps = 1e-8 value


class TestCorrectionBound:
    """The cheap bound of the correction (spec §`AbstractParameterization`)."""

    @staticmethod
    def _batch(family, posteriors) -> tuple:
        """``(posterior, means, covs)``: one posterior's metadata, a batch of values."""
        if family == "cases":
            posts = list(posteriors.values())
            return posts[0], *(np.stack([p[i] for p in posts]) for i in (1, 2))
        if family == "truncated":
            # scale_parallax's marginalized parallax > 0, from 40 sd inside its
            # box to 40 sd outside, on data that correlate it with the orbit.
            model = _model()
            c = model._build_marginalized_linear(
                NL,
                model._all_linear_names(),
                {},
                _data(*CASES["sub_orbit"]),
                {**PRIORS, "parallax": dist.HalfNormal(20.0)},
            )
            post = _linear_posterior(c.dist, c.dist.conditional(c.obs), c.marg_names)
            assert post.truncation is not None
            i = post.names.index("parallax")
            z = np.linspace(-40, 40, 81)
            means = np.tile(post.mean, (z.size, 1))
            means[:, i] = z * np.sqrt(post.cov[i, i])
            return post, means, np.tile(post.cov, (z.size, 1, 1))
        if family == "random":
            m, S = _random_posteriors(2000, 4)
        else:  # no information, pinned combinations, and far from the origin
            S = [np.eye(4), (1 - 1e-6) * np.eye(4)]
            S += [_cross_S(e, *v) for e in (1e-2, 1e-8) for v in ((_V45,), (_V22,))]
            S += [_cross_S(1e-8, _V45, _V45B), 1e-3 * np.eye(4)]
            m = [np.zeros(4), 1e-3 * _M, _M, 30 * _M]
            m, S = (np.stack(a) for a in zip(*itertools.product(m, S), strict=True))
        Ri = np.linalg.inv(_TI_TO_Z)
        return _posterior_z(m[0], S[0]), m @ Ri.T, Ri @ S @ Ri.T

    @pytest.mark.parametrize("family", ["cases", "random", "hard", "truncated"])
    def test_bound_is_never_below_exact(self, posteriors, family):
        """Under ``jit(vmap)``, over posteriors harv meets and ones it does not."""
        bound, exact = _bound_and_exact(
            ThieleInnesAstrometry(), *self._batch(family, posteriors)
        )
        nan = np.isnan(bound)  # "evaluate exactly", so it must stay rare
        assert nan.mean() < 0.01
        assert np.all(nan | (bound >= exact - 1e-6))

    @pytest.mark.parametrize("box", [False, True])
    def test_bound_is_the_peak_of_the_density_ratio(self, box):
        """``max_x N(x; m, S) / N(x; 0, I)`` over the box mass, for parameters 1 and 2.

        The bound is far above most corrections, so the inequality alone would pass
        with a wrong term.
        """
        loc, scale = np.array([1.0, -2.0, 0.5]), np.array([10.0, 3.0, 0.2])
        m, S = (a[0] for a in _random_posteriors(1, 3, seed=2))
        mean, cov = loc + scale * m, scale[:, None] * S * scale
        low = mean[0] + np.sqrt(cov[0, 0])  # parameter 0 is cut 1 sd above its mean
        prior = ResolvedLinearPrior(
            loc=jnp.asarray(loc[None]),
            scale=jnp.asarray(scale[None]),
            ln_weights=jnp.zeros(1),
            low=jnp.array([low, -jnp.inf, -jnp.inf]),
            high=jnp.full(3, jnp.inf),
            low_finite=(True, False, False),
            high_finite=(False,) * 3,
            names=("a", "b", "c"),
        )
        args = (jnp.asarray(a) for a in (mean, cov, loc, scale))
        got = _ln_correction_bound(*args, (1, 2), prior if box else None)
        m, S = m[1:], S[1:, 1:]
        x = np.linalg.solve(np.eye(2) - S, m)  # where the ratio peaks
        want = stats.multivariate_normal(m, S).logpdf(x)
        want -= stats.multivariate_normal(np.zeros(2)).logpdf(x)
        want -= stats.norm.logsf(1.0) if box else 0.0
        assert float(got) == pytest.approx(want, rel=1e-6)

    @pytest.mark.parametrize("eig", [-0.1, 0.0, 1.1])
    @pytest.mark.parametrize("m", [np.zeros(4), _M], ids=["m0", "m"])
    def test_failed_factorization_gives_nan(self, eig, m):
        """S or I - S not positive definite, also for m = 0, where no solve sees it."""
        bound = _ln_correction_bound(
            jnp.asarray(m),
            jnp.asarray(_cross_S(eig, np.eye(4)[0])),
            jnp.zeros(4),
            jnp.ones(4),
            (0, 1, 2, 3),
            None,
        )
        assert bool(jnp.isnan(bound))

    @pytest.mark.parametrize("orientation", ["exact", "gaussian"])
    def test_bound_is_none_when_all_constants_fixed(self, orientation):
        post = LinearPosterior(("ra0",), jnp.zeros(1), jnp.eye(1), jnp.ones(1))
        p = ThieleInnesAstrometry(orientation_prior=orientation)
        assert p.linear_log_prior_correction_bound(post) is None
        assert p.linear_log_prior_correction(post) is None

    def test_bound_without_a_gaussian_posterior_is_infinite(self):
        post = LinearPosterior(TI, jnp.zeros(4), None, None)
        bound = ThieleInnesAstrometry().linear_log_prior_correction_bound(post)
        assert float(bound) == jnp.inf

    @pytest.mark.parametrize(
        "parallax", [dist.Normal(10.0, 5.0), dist.HalfNormal(20.0)], ids=["", "box"]
    )
    def test_log_prob_bound_is_an_upper_bound(self, parallax):
        """Over the sampled parameters, whichever way the marginalization is asked."""
        model, data = _model(), _data(*CASES["weak"])
        priors = {**PRIORS, "parallax": parallax}
        rng = np.random.default_rng(0)
        nl = {
            "period": Q(10 ** rng.uniform(1, 4, 200), "day"),
            "eccentricity": rng.uniform(0, 0.95, 200),
            "phase_peri": rng.uniform(0, 1, 200),
        }

        def lp(names=None, *, upper_bound) -> np.ndarray:
            def one(v):
                return model.log_prob(
                    v,
                    data,
                    linear_priors=priors,
                    marginalized_names=names,
                    upper_bound=upper_bound,
                )

            return np.asarray(jax.jit(jax.vmap(one))(nl))

        exact, bound = (lp(upper_bound=b) for b in (False, True))
        assert np.all(bound >= exact - 1e-6)
        assert np.max(bound - exact) > 1  # not the exact value again
        manual = lp(model._all_linear_names(), upper_bound=True)
        np.testing.assert_array_equal(manual, bound)

    def test_log_prob_without_a_known_bound_is_infinite(self):
        """A mixture prior: the exact rule must run (and then says it cannot)."""
        mixture = dist.MixtureSameFamily(
            dist.Categorical(jnp.array([0.3, 0.7])),
            dist.Normal(jnp.array([0.0, 5.0]), jnp.array([30.0, 30.0])),
        )
        got = _model().log_prob(
            NL,
            _data(*CASES["weak"]),
            linear_priors={**PRIORS, "ra0": mixture},
            upper_bound=True,
        )
        assert float(got) == jnp.inf

    def test_upper_bound_is_exact_without_a_correction(self):
        """The Gaussian prior, and explicit evaluation."""
        data = _data(*CASES["weak"])
        calls = [
            (_model(correct=False), {"linear_priors": PRIORS}),
            (_model(), {"linear_values": {"ti_A": jnp.asarray(1.0)}}),
        ]
        for model, kwargs in calls:
            want = model.log_prob(NL, data, **kwargs)
            assert model.log_prob(NL, data, **kwargs, upper_bound=True) == want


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
        # lax.map in batches: each draw weights every quadrature node, so one
        # vmap over all N draws held several GB (CI runners share 16 GB).
        draws = jax.jit(
            lambda keys: jax.lax.map(
                lambda k: model.sample_conditional_linear(
                    NL, data, key=k, linear_priors=PRIORS
                ),
                keys,
                batch_size=2_000,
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

    @staticmethod
    def _dense_mixture_moments(m, S) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and covariance of ``z`` from a dense ``(U, x)`` rule.

        Given ``(U, V)`` the posterior is ``N(m - S (S + E)^-1 m, S - S (S + E)^-1
        S)``, ``E = D (I - D)^-1``, weighted by the integrand (spec); here on ~2.6e5
        composite Gauss-Legendre nodes graded to both ends of both axes, an
        independent check of the fixed rule's nodes.
        """
        t, w = np.polynomial.legendre.leggauss(8)

        def nodes(edges):
            a, b = edges[:-1, None], edges[1:, None]
            return ((a + b) / 2 + (b - a) / 2 * t).ravel(), ((b - a) / 2 * w).ravel()

        geo = np.geomspace(1e-6, 1, 25)
        u, wu = nodes(np.unique(np.r_[0, geo, 1 - geo[:-1] / 2]))
        x, wx = nodes(np.unique(np.r_[np.linspace(0, np.pi / 2, 65), geo * np.pi / 4]))
        U, X = (a.ravel() for a in np.meshgrid(u, x, indexing="ij"))
        W = np.outer(wu, wx).ravel()
        d = np.stack([np.sin(X)] * 2 + [np.cos(X)] * 2, -1) ** 2 * U[:, None] ** 2
        c = np.sqrt(1 - d)
        M = c[:, :, None] * S * c[:, None, :] + d[:, :, None] * np.eye(4)
        _, logdet = np.linalg.slogdet(M)
        cm = c * m
        ln_f = -0.5 * logdet - 0.5 * np.einsum(
            "ni,ni->n", cm, np.linalg.solve(M, cm[..., None])[..., 0]
        )
        p = W * np.exp(ln_f - ln_f.max())
        p /= p.sum()
        K = np.linalg.solve(S + np.eye(4) * (d / (1 - d))[:, None, :], S)  # (S+E)^-1 S
        means = m - np.einsum("nij,j->ni", np.swapaxes(K, 1, 2), m)
        covs = S - S @ K
        mu = p @ means
        cov = np.einsum("n,nij->ij", p, covs + means[:, :, None] * means[:, None, :])
        return mu, cov - np.outer(mu, mu)

    @pytest.mark.parametrize(
        ("m", "S"),
        [
            (_M, _cross_S(1e-4, _V45)),  # z+, z- correlated to 1 - 1e-4
            (8 * np.array([1.0, 0.0, 0.3, 0.0]) / np.sqrt(1.09), 1e-3 * np.eye(4)),
        ],
        ids=["cross_pair", "far_from_origin"],
    )
    def test_draws_and_mean_match_dense_rule(self, m, S):
        post = _posterior_z(m, S)
        p = ThieleInnesAstrometry()
        R = jnp.asarray(_TI_TO_Z)
        L = jnp.linalg.cholesky(post.cov)

        def draw_one(key):
            k1, k2 = jr.split(key)
            ref = post.mean + L @ jr.normal(k1, (4,))
            return R @ p.sample_linear_posterior(post, k2, ref)

        # In batches, for memory (see test_draws_match_importance_reweighted_reference).
        draw = jax.jit(lambda keys: jax.lax.map(draw_one, keys, batch_size=2_000))
        n = 40_000
        z = draw(jr.split(jr.key(0), n))
        want_mu, want_cov = self._dense_mixture_moments(m, S)
        mean = R @ p.sample_linear_posterior(post, jr.key(1), post.mean, use_mean=True)
        sd = np.sqrt(np.diag(want_cov))
        # The mean is a sum over the same mixture: exact to the quadrature (the rule
        # before the fix was 1e-4 sd off here, 1e-2 sd far from the origin).
        assert np.allclose(mean, want_mu, atol=1e-6 * sd.max())
        assert np.allclose(z.mean(0), want_mu, atol=5 * sd.max() / np.sqrt(n))
        assert np.allclose(np.cov(z.T), want_cov, atol=0.03 * sd.max() ** 2)
        # ...and the exact prior moved the posterior visibly
        assert not np.allclose(m, want_mu, atol=5 * sd.max() / np.sqrt(n))

    def test_truncated_reference_draws(self):
        """scale_parallax marginalizes parallax under a HalfNormal: a truncated box."""
        data = _data(*CASES["strong"])
        param = ThieleInnesAstrometry()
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
    param = ThieleInnesAstrometry()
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
    sampler = RejectionSampler(prior, model, batch_size=5_000)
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
        with pytest.raises(ValueError, match="StandardAstrometry"):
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
        with pytest.raises(ValueError, match="StandardAstrometry"):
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
        with pytest.raises(ValueError, match="StandardAstrometry"):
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
        with pytest.raises(ValueError, match="StandardAstrometry"):
            model.log_prob({**NL, "ti_G": 1.0}, data, linear_priors=priors)

    def test_sample_conditional_partial_refuses(self):
        model, data = self._model_data()
        with pytest.raises(ValueError, match="StandardAstrometry"):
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
        with pytest.raises(ValueError, match="StandardAstrometry"):
            ThieleInnesAstrometry().linear_log_prior_correction(post)
        with pytest.raises(ValueError, match="StandardAstrometry"):
            ThieleInnesAstrometry().linear_log_prior_correction_bound(post)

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
        prior = ThieleInnesAstrometry().default_prior(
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
        with pytest.raises(ValueError, match="StandardAstrometry"):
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
    with pytest.raises(ValueError, match="StandardAstrometry"):
        run()


@pytest.mark.parametrize("marginalized", [False, True])
@pytest.mark.parametrize("fixed", [(), ("ti_A",), TI])
def test_extra_model_without_linear_priors(fixed, marginalized):
    """Without a linear-prior dict, constants extra_model leaves out are refused.

    They would otherwise sit at 0 in the bare likelihood, with no prior. Setting
    all four is the user's own reparameterization and runs.
    """
    priors = {
        "period": QD(dist.Uniform(300.0, 500.0), "day"),
        "eccentricity": dist.Uniform(0.0, 0.5),
        "phase_peri": dist.Uniform(0.0, 1.0),
    }
    fn = _build_extra_numpyro_model(
        _model(),
        priors,
        lambda _: {n: jnp.asarray(1.0) for n in fixed},
        marginalized,
        None,
        _data(*CASES["weak"]),
        None,
    )
    run = numpyro.handlers.seed(fn, jr.key(0))
    if fixed == TI and not marginalized:
        site = numpyro.handlers.trace(run).get_trace()["ln_lik"]
        assert bool(jnp.isfinite(site["fn"].log_prob(site["value"])))
        return
    # marginalized=True with no priors also refuses the rest (no linear_priors).
    with pytest.raises(ValueError, match=r"StandardAstrometry|linear_priors"):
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

    @staticmethod
    def _correction_and_grad(post) -> tuple[float, jax.Array]:
        def f(mean):
            return ThieleInnesAstrometry().linear_log_prior_correction(
                post._replace(mean=mean)
            )

        return float(f(post.mean)), jax.grad(f)(post.mean)

    def test_reference_box_far_out_is_finite_and_exact(self):
        # Uncorrelated: every node's box mass equals the reference's, so the value
        # is the one with the parallax well inside its box. Its mass is e^-1800,
        # which used to round to 0 and give -inf.
        far = self._posterior(plx_mean=-60.0, corr=0.0, m_z=0.5)
        inside = self._posterior(plx_mean=5.0, corr=0.0, m_z=0.5)
        val, grad = self._correction_and_grad(far)
        assert val == pytest.approx(self._correction_and_grad(inside)[0], abs=1e-10)
        assert bool(jnp.all(jnp.isfinite(grad)))
        draw = ThieleInnesAstrometry().sample_linear_posterior(far, jr.key(0), far.mean)
        assert bool(jnp.all(jnp.isfinite(draw)))

    def test_reference_box_underflow_gives_minus_inf(self):
        # A box mass below e^-1.8e308 does underflow; -inf, not NaN.
        post = self._posterior(plx_mean=-1e160, corr=0.0, m_z=0.5)
        c = ThieleInnesAstrometry().linear_log_prior_correction(post)
        assert float(c) == -jnp.inf

    @staticmethod
    def _z_posterior(corr) -> LinearPosterior:
        """Parallax 30 sd below its box, correlated ``corr`` with Re z+; S_z = 0.8 I."""
        names = ("parallax", *TI)
        cov_z = np.diag([1.0, 0.8, 0.8, 0.8, 0.8])
        cov_z[0, 1] = cov_z[1, 0] = corr * np.sqrt(0.8)
        to_ti = np.eye(5)
        to_ti[1:, 1:] = 2.0 * _TI_TO_Z.T  # (A, B, F, G) from z, sigma_a = 1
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
            jnp.asarray([-30.0, 0.0, 0.0, 0.0, 0.0]),
            jnp.asarray(to_ti @ cov_z @ to_ti.T),
            prior.scale[0],
            prior.loc[0],
            prior,
        )

    @pytest.mark.parametrize(
        ("corr", "ref"),
        [
            (0.99, -9.849409590725358),
            (0.999, -9.876593350591204),
            (0.9999, -9.87929821079506),
        ],
    )
    def test_box_far_out_and_correlated(self, corr, ref):
        """The box sits 30 sd above a parallax correlated with Re z+.

        m_z = 0 and S_z = 0.8 I, so only the box pulls z out: the integrand sits
        in the corner U, V -> 1 where the parallax variance given z returns to
        1, far past where the data alone would put the rule (U = 20/21). The
        box masses underflowed (-inf), and with them fixed the rule missed the
        corner by 0.21 nats (corr 0.99). Reference: a dense graded
        Gauss-Legendre rule of the same integrand (24 nodes on ~1.5e3 panels per
        axis, graded to 1 - U = 1e-14 and to within 1e-8 of x = 0 and pi/2),
        stable to 1e-14 against ~1.9e3 panels per axis.
        """
        post = self._z_posterior(corr)
        val, grad = self._correction_and_grad(post)
        assert val == pytest.approx(ref, abs=1e-5)
        assert bool(jnp.all(jnp.isfinite(grad)))
        # The gradient is the rule's own derivative: check it by central difference.
        h = 1e-4
        e = jnp.zeros(5).at[0].set(h)
        fd = (
            self._correction_and_grad(post._replace(mean=post.mean + e))[0]
            - self._correction_and_grad(post._replace(mean=post.mean - e))[0]
        ) / (2 * h)
        assert float(grad[0]) == pytest.approx(fd, rel=1e-5)

    def test_zero_variance_node_is_a_point_mass(self):
        """A node variance that rounds to 0: 0 inside the box, -inf below, no NaN."""
        prob = _ti_problem(self._z_posterior(0.99))

        def f(mu):
            return _ti_ln_box(prob, mu, jnp.zeros(()))

        assert float(f(jnp.asarray(-1.0))) == -jnp.inf
        assert float(f(jnp.asarray(1.0))) == 0.0
        assert np.isfinite(float(jax.grad(f)(jnp.asarray(-1.0))))

    def test_non_finite_nodes_get_no_weight(self, monkeypatch):
        """NaN node terms are dropped one by one, not made uniform.

        NaN is injected into the box mass of the nodes whose parallax variance
        is below 0.05; those hold ~e^-9000 of the weight (their box sits 130 sd
        out), so dropping them must leave the value and the posterior mean of
        the rule unchanged.
        """
        post = self._z_posterior(0.99)
        p = ThieleInnesAstrometry()
        val = float(p.linear_log_prior_correction(post))
        mean = p.sample_linear_posterior(post, jr.key(0), post.mean, use_mean=True)
        orig = gaia_mod._ti_ln_box

        def bad(prob, mu, var):
            return jnp.where(var < 0.05, jnp.nan, orig(prob, mu, var))

        monkeypatch.setattr(gaia_mod, "_ti_ln_box", bad)
        assert float(p.linear_log_prior_correction(post)) == pytest.approx(
            val, abs=1e-10
        )
        got = p.sample_linear_posterior(post, jr.key(0), post.mean, use_mean=True)
        np.testing.assert_allclose(got, mean, rtol=1e-8, atol=1e-10)
        draws = jax.vmap(lambda k: p.sample_linear_posterior(post, k, post.mean))(
            jr.split(jr.key(1), 64)
        )
        assert bool(jnp.all(jnp.isfinite(draws)))
        assert bool(jnp.all(draws[:, 0] >= 0))  # inside the parallax box

    def test_use_mean_ignores_nodes_with_underflowing_box(self):
        # The reference box mass is fine, but nodes that pin z near 0 shift the
        # parallax tens of sigma below the box.
        post = self._posterior(plx_mean=-3.0, corr=0.95, m_z=2.0)
        p = ThieleInnesAstrometry()
        val, grad = self._correction_and_grad(post)
        assert np.isfinite(val)
        assert bool(jnp.all(jnp.isfinite(grad)))
        mean = p.sample_linear_posterior(post, jr.key(0), post.mean, use_mean=True)
        assert bool(jnp.all(jnp.isfinite(mean)))
        jac = jax.jacobian(
            lambda mu: p.sample_linear_posterior(
                post._replace(mean=mu), jr.key(0), mu, use_mean=True
            )
        )(post.mean)
        assert bool(jnp.all(jnp.isfinite(jac)))
        draw = p.sample_linear_posterior(post, jr.key(1), post.mean)
        assert bool(jnp.all(jnp.isfinite(draw)))


def test_joint_path_refuses_unmarginalized_constants():
    """Shared parallax forces the joint path; it must check the constants too."""
    data = _data(*CASES["weak"])
    model = hm.JointModel(
        components={
            "a": _model(),
            "b": AlongScanAstrometryModel(parameterization=StandardAstrometry()),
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
    with pytest.raises(ValueError, match="StandardAstrometry"):
        model.log_prob(
            values,
            SourceData(a=data, b=data),
            linear_priors=priors,
            marginalized_names=marg,
        )


class TestActualMarginalizedSetIsChecked:
    """Constants requested as marginalized but made explicit later, by a value or a
    ``Delta`` prior, are refused too: the check reads the marginalized set actually
    built, on every path (spec §ThieleInnesAstrometry)."""

    ALL = ("ra0", "dec0", "pmra", "pmdec", "parallax", *TI)
    VALUES: ClassVar = {n: jnp.asarray(0.1) for n in TI}
    DELTA: ClassVar = {n: dist.Delta(0.1) for n in TI}

    def _calls(self, how):
        """``(log_prob, sample_conditional_linear)`` thunks for one bypass route."""
        model, data = _model(), _data(*CASES["weak"])
        if how == "auto_values":  # auto mode: values in the parameter dict
            kw = {"linear_priors": PRIORS}
            nl, extra = {**NL, **self.VALUES}, {}
        elif how == "manual_values":
            kw = {"linear_priors": PRIORS, "marginalized_names": self.ALL}
            nl, extra = NL, dict(self.VALUES)
        else:  # some by value, the rest (or one) by Delta prior
            n_delta = 1 if how == "one_delta" else 3
            delta = dict(list(self.DELTA.items())[-n_delta:])
            priors = {**PRIORS, **delta}
            kw = {"linear_priors": priors, "marginalized_names": self.ALL}
            nl = NL
            extra = {} if how == "one_delta" else {"ti_A": jnp.asarray(0.1)}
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
                for how in ("manual_values", "value_and_deltas", "one_delta")
                for path in (0, 1)
            ),
        ],
    )
    def test_refuses(self, how, path):
        with pytest.raises(ValueError, match="StandardAstrometry"):
            self._calls(how)[path]()

    @pytest.mark.parametrize("wrap", [False, True], ids=["Delta", "QD_Delta"])
    @pytest.mark.parametrize("joint", [False, True], ids=["single", "JointModel"])
    @pytest.mark.parametrize("manual", [False, True], ids=["auto", "manual"])
    def test_all_fixed_by_delta_is_allowed(self, manual, joint, wrap):
        """All four fixed: no prior on them is needed, so no correction, in every
        mode (spec): the likelihood is the uncorrected model's at those values."""
        data = _data(*CASES["weak"])
        delta = {n: QD(dist.Delta(0.1), "mas") if wrap else dist.Delta(0.1) for n in TI}
        priors = {**PRIORS, **delta}
        if joint:
            sd = SourceData(a=data, b=data)

            def make(*, correct: bool) -> hm.JointModel:
                return hm.JointModel(
                    components={
                        "a": _model(correct=correct),
                        "b": _model(correct=False),
                    },
                    shared_params=("period", "eccentricity", "phase_peri"),
                )

            model, plain = make(correct=True), make(correct=False)
            priors = {
                **{f"a.{k}": v for k, v in priors.items()},
                **{f"b.{k}": v for k, v in PRIORS.items()},
            }
            kw = {"linear_priors": priors}
            if manual:
                kw["marginalized_names"] = tuple(priors)
        else:
            sd, model, plain = data, _model(), _model(correct=False)
            kw = {"linear_priors": priors}
            if manual:
                kw["marginalized_names"] = self.ALL
        lp = model.log_prob(NL, sd, **kw)
        out = model.sample_conditional_linear(NL, sd, key=jr.key(0), **kw)
        out = out["a"] if joint else out
        assert float(lp) == pytest.approx(float(plain.log_prob(NL, sd, **kw)))
        assert all(float(out[n]) == pytest.approx(0.1) for n in TI)

    @pytest.mark.parametrize("correct", [True, False], ids=["exact", "gaussian"])
    def test_marginalizing_without_priors_raises(self, correct):
        """Marginalized names without linear_priors raise for the exact prior,
        rather than silently evaluating explicitly without it (review, PR 132);
        with the correction off they are ignored, as for any other
        parameterization; plain explicit evaluation works either way."""
        data = _data(*CASES["weak"])
        given = {n: jnp.asarray(0.1) for n in (*TI, "pmra", "pmdec", "parallax")}
        model = _model(correct=correct)
        joint = hm.JointModel(
            components={"a": _model(correct=correct), "b": _model(correct=correct)},
            shared_params=("period", "eccentricity", "phase_peri"),
        )
        values = {**NL, **{f"{c}.{n}": v for c in "ab" for n, v in given.items()}}
        sd = SourceData(a=data, b=data)
        calls = (
            lambda: model.log_prob(
                NL, data, marginalized_names=self.ALL, linear_values=given
            ),
            lambda: model.log_prob(
                NL, data, marginalized_names=("ra0",), linear_values=given
            ),
            lambda: joint.log_prob(values, sd, marginalized_names=("a.ra0",)),
        )
        for call in calls:
            if correct:
                with pytest.raises(ValueError, match="pass linear_priors"):
                    call()
            else:
                assert bool(jnp.isfinite(call()))
        assert bool(jnp.isfinite(model.log_prob(NL, data, linear_values=given)))

    @pytest.mark.parametrize("all_fixed", [True, False], ids=["all", "one"])
    def test_auto_mode_delta_with_given_values(self, all_fixed):
        """Auto mode with Delta-fixed amplitudes whose values also sit in the values
        dict (a posterior row from a fixed run): all fixed gives the Delta-fixed
        likelihood, as on HEAD; one fixed still raises (review round 8)."""
        model, data, priors = _model(), _data(*CASES["weak"]), dict(PRIORS)
        fixed = TI if all_fixed else TI[:1]
        priors.update({n: dist.Delta(0.1) for n in fixed})
        given = {**NL, **{n: jnp.asarray(0.1) for n in fixed}}
        if all_fixed:
            want = model.log_prob(NL, data, linear_priors=priors)
            got = model.log_prob(given, data, linear_priors=priors)
            assert float(got) == pytest.approx(float(want))
        else:
            with pytest.raises(ValueError, match="StandardAstrometry"):
                model.log_prob(given, data, linear_priors=priors)

    @pytest.mark.parametrize("n_delta", [4, 1])
    def test_delta_with_empty_marginalized_names(self, n_delta):
        """marginalized_names=() with priors raises, even with every amplitude
        Delta-fixed: that call never applies the Delta values (review round 7).
        All-Delta works where they are applied, through marginalization
        (test_all_fixed_by_delta_is_allowed)."""
        model, data = _model(), _data(*CASES["weak"])
        priors = {**PRIORS, **dict(list(self.DELTA.items())[:n_delta])}
        values = {**NL, **{n: jnp.asarray(0.1) for n in model._all_linear_names()}}
        calls = (
            lambda: model.log_prob(
                values, data, linear_priors=priors, marginalized_names=()
            ),
            lambda: model.sample_conditional_linear(
                values, data, key=jr.key(0), linear_priors=priors, marginalized_names=()
            ),
        )
        for call in calls:
            with pytest.raises(ValueError, match="StandardAstrometry"):
                call()

    @pytest.mark.parametrize("shared", [(), ("parallax",)], ids=["per_comp", "joint"])
    @pytest.mark.parametrize("path", [0, 1], ids=["log_prob", "sample"])
    def test_joint_model_one_delta_refuses(self, shared, path):
        """JointModel drops values of marginalized names, so Delta is its route."""
        data = _data(*CASES["weak"])
        model = hm.JointModel(
            # Only one component may correct on the joint path.
            components={"a": _model(), "b": _model(correct=False)},
            shared_params=("period", "eccentricity", "phase_peri"),
            shared_linear_params=shared,
        )
        priors = {
            f"{c}.{k}": v
            for c in "ab"
            for k, v in PRIORS.items()
            if not (shared and k == "parallax")
        }
        priors = {**priors, "a.ti_G": dist.Delta(0.1)}
        if shared:
            priors["parallax"] = OTHER["parallax"]
        marg = tuple(priors)  # a.ti_G requested, then fixed by its Delta prior
        sd = SourceData(a=data, b=data)
        kw = {"linear_priors": priors, "marginalized_names": marg}
        calls = (
            lambda: model.log_prob(NL, sd, **kw),
            lambda: model.sample_conditional_linear(NL, sd, key=jr.key(0), **kw),
        )
        with pytest.raises(ValueError, match="StandardAstrometry"):
            calls[path]()


class TestExplicitWithoutPriors:
    """Without linear_priors, log_prob is the bare likelihood at the given linear
    values: no linear prior, exact or reference (spec §Three log_prob calling
    conventions). Review, PR 132."""

    @staticmethod
    def _rv_data() -> RVData:
        t = Q(jnp.linspace(0.0, 1500.0, 12), "day")
        rv = 3.0 * jnp.sin(2 * jnp.pi * t.ustrip("day") / PERIOD)
        return RVData(time=t, rv=Q(rv, "km/s"), rv_err=Q(jnp.full(12, 0.5), "km/s"))

    def test_empty_marginalized_names_is_explicit_evaluation(self):
        model, data = _model(), _data(*CASES["weak"])
        values = {**NL, **{n: jnp.asarray(0.2) for n in model._all_linear_names()}}
        bare = model.log_prob(values, data)
        assert float(model.log_prob(values, data, marginalized_names=())) == float(bare)
        # with priors in play, marginalizing none of the constants still raises
        with pytest.raises(ValueError, match="StandardAstrometry"):
            model.log_prob(values, data, linear_priors=PRIORS, marginalized_names=())

    @pytest.mark.parametrize("ti", [False, True], ids=["standard", "thiele_innes"])
    def test_joint_uses_given_values(self, ti):
        """JointModel explicit evaluation equals the sum of its components' at the
        same values, shared linear names included (it used 0 for every one)."""
        gaia = _data(*CASES["weak"])
        astro = _model() if ti else AlongScanAstrometryModel(StandardAstrometry())
        comps = {
            "rv": RVModel(),
            "a": astro,
            "b": AlongScanAstrometryModel(StandardAstrometry()),
        }
        joint = hm.JointModel(
            components=comps,
            shared_params=("period", "eccentricity", "phase_peri"),
            shared_linear_params=("parallax",),
        )
        data = SourceData(rv=self._rv_data(), a=gaia, b=gaia)
        rng = np.random.default_rng(4)
        nl = {"arg_peri": Q(0.7, "rad"), "lon_asc_node": Q(2.1, "rad"), "cos_i": 0.5}
        per = {}
        values = dict(NL)
        for name, comp in comps.items():
            extra = {k: v for k, v in nl.items() if k in comp._all_nonlinear_names()}
            lin = {n: jnp.asarray(rng.normal()) for n in comp._all_linear_names()}
            lin["parallax"] = jnp.asarray(10.0) if "parallax" in lin else None
            lin = {k: v for k, v in lin.items() if v is not None}
            per[name] = (extra, lin)
            values.update({f"{name}.{k}": v for k, v in extra.items()})
            values.update({f"{name}.{k}": v for k, v in lin.items() if k != "parallax"})
        values["parallax"] = jnp.asarray(10.0)
        want = sum(
            float(comp.log_prob({**NL, **per[n][0]}, data[n], linear_values=per[n][1]))
            for n, comp in comps.items()
        )
        got = joint.log_prob(values, data, marginalized_names=())
        assert float(got) == pytest.approx(want)
        # No priors is explicit evaluation however marginalized_names is left:
        # the default call too, shared parallax used once per component
        assert float(joint.log_prob(values, data)) == pytest.approx(want)

    @pytest.mark.parametrize("joint", [False, True], ids=["single", "JointModel"])
    def test_marginalized_numpyro_model_needs_priors(self, joint):
        """For the exact prior it would carry no prior at all; refused up front."""
        data = _data(*CASES["weak"])
        model = _model()
        if joint:
            model = hm.JointModel(
                components={"a": model, "b": _model()},
                shared_params=("period", "eccentricity", "phase_peri"),
            )
            data = SourceData(a=data, b=data)
        with pytest.raises(ValueError, match="without linear_priors"):
            model.numpyro_model(
                {"period": dist.Uniform(10, 100)}, data, None, marginalized_names=()
            )


class TestSamplersWithoutLinearPriors:
    """Round 5 of the PR 132 review: samplers pass no linear priors (None) when the
    prior has none. Standard parameterizations run as before (explicit at 0 linear
    values, untouched by this PR); ThieleInnes ones raise, naming the fix."""

    @staticmethod
    def _joint(ti: bool) -> hm.JointModel:
        std = AlongScanAstrometryModel(StandardAstrometry())
        return hm.JointModel(
            components={"a": _model() if ti else std, "b": std},
            shared_params=("period", "eccentricity", "phase_peri"),
        )

    @pytest.mark.filterwarnings("ignore::UserWarning")
    def test_rejection_sampler_standard_runs(self):
        """A JointModel of Standard parameterizations and a prior with no linear
        priors: the sampler passes None, and the run goes through as on HEAD."""
        data = _data(*CASES["weak"])
        angles = {
            "arg_peri": QD(dist.Uniform(0.0, 6.0), "rad"),
            "lon_asc_node": QD(dist.Uniform(0.0, 6.0), "rad"),
            "cos_i": dist.Uniform(-1.0, 1.0),
        }
        prior = hm.HarvPrior(
            nonlinear_priors={
                "period": QD(dist.Uniform(300.0, 500.0), "day"),
                "eccentricity": dist.Uniform(0.0, 0.5),
                "phase_peri": dist.Uniform(0.0, 1.0),
                **{f"{c}.{k}": v for c in "ab" for k, v in angles.items()},
            },
            linear_priors={},
        )
        samples = RejectionSampler(prior, self._joint(ti=False), batch_size=200).run(
            SourceData(a=data, b=data), n_prior_samples=200, key=jr.key(0)
        )
        assert samples.n_samples >= 1

    def test_extra_model_standard_runs(self):
        data = _data(*CASES["weak"])
        model = AlongScanAstrometryModel(StandardAstrometry())
        priors = {
            "period": QD(dist.Uniform(300.0, 500.0), "day"),
            "eccentricity": dist.Uniform(0.0, 0.5),
            "phase_peri": dist.Uniform(0.0, 1.0),
            "arg_peri": QD(dist.Uniform(0.0, 6.0), "rad"),
            "lon_asc_node": QD(dist.Uniform(0.0, 6.0), "rad"),
            "cos_i": dist.Uniform(-1.0, 1.0),
        }
        fn = _build_extra_numpyro_model(
            model,
            priors,
            lambda _: {"ra0": jnp.asarray(0.0)},
            marginalized=True,
            marginalized_names=None,
            data=data,
            effective_linear_prior=None,
        )
        tr = numpyro.handlers.trace(numpyro.handlers.seed(fn, jr.key(0))).get_trace()
        site = tr["ln_lik"]
        assert bool(jnp.all(jnp.isfinite(site["fn"].log_prob(site["value"]))))

    def test_thiele_innes_without_priors_raises(self):
        data = _data(*CASES["weak"])
        joint = self._joint(ti=True)
        sd = SourceData(a=data, b=data)
        values = {
            **NL,
            "b.arg_peri": Q(0.7, "rad"),
            "b.lon_asc_node": Q(2.1, "rad"),
            "b.cos_i": 0.5,
        }
        # The default call is explicit evaluation, the bare likelihood: the sum
        # of the components' at the same values
        comps = joint.components
        nl_b = {k.split(".")[1]: v for k, v in values.items() if k.startswith("b.")}
        want = comps["a"].log_prob(NL, data) + comps["b"].log_prob({**NL, **nl_b}, data)
        assert float(joint.log_prob(values, sd)) == pytest.approx(float(want))
        # Asking to marginalize the constants without priors still raises
        with pytest.raises(ValueError, match="pass linear_priors"):
            joint.log_prob(values, sd, marginalized_names=("a.ti_A",))
        with pytest.raises(ValueError, match="without linear_priors"):
            joint.numpyro_model({"period": dist.Uniform(10, 100)}, sd, None)
        fn = _build_extra_numpyro_model(
            _model(),
            {"period": QD(dist.Uniform(300.0, 500.0), "day")},
            lambda _: {},
            marginalized=True,
            marginalized_names=None,
            data=data,
            effective_linear_prior=None,
        )
        with pytest.raises(ValueError, match="pass linear_priors"):
            numpyro.handlers.seed(fn, jr.key(0))()

    @pytest.mark.parametrize("joint", [False, True], ids=["single", "JointModel"])
    def test_numpyro_model_refuses_unmarginalized_constants_at_build(self, joint):
        """numpyro_model itself raises, not only its trace (review round 5)."""
        data = _data(*CASES["weak"])
        model, priors, marg = _model(), PRIORS, ("ra0", "dec0", "pmra", "pmdec")
        if joint:
            model = hm.JointModel(
                components={"a": model, "b": _model(correct=False)},
                shared_params=("period", "eccentricity", "phase_peri"),
            )
            data = SourceData(a=data, b=data)
            priors = {f"{c}.{k}": v for c in "ab" for k, v in PRIORS.items()}
            marg = tuple(f"{c}.{n}" for c in "ab" for n in marg)
        with pytest.raises(ValueError, match="StandardAstrometry"):
            model.numpyro_model(
                {"period": dist.Uniform(10, 100)}, data, priors, marginalized_names=marg
            )


def test_v020_pickles_keep_their_prior():
    """v0.2.0 had no orientation_prior; its default was the Gaussian prior."""
    old = {
        "a_floor": None,
        "sin2i_floor": None,
        "log_uniform_in_a": None,
        "apply_jacobian_correction": False,
    }
    p = object.__new__(ThieleInnesAstrometry)
    p.__setstate__(old)
    assert p == ThieleInnesAstrometry(orientation_prior="gaussian")

    # The old approximate correction no longer exists.
    p = object.__new__(ThieleInnesAstrometry)
    with pytest.raises(ValueError, match=r"v0\.2\.0"):
        p.__setstate__(old | {"apply_jacobian_correction": True, "a_floor": 0.01})

    for prior in ("exact", "gaussian"):
        p = ThieleInnesAstrometry(orientation_prior=prior)
        assert pickle.loads(pickle.dumps(p)) == p  # noqa: S301

    # Nor did its sampler have skip_negligible_samples, which it gets switched on.
    prior = hm.HarvPrior({"period": dist.Uniform(10.0, 100.0)}, PRIORS)
    sampler = RejectionSampler(prior, _model())
    del sampler.__dict__["skip_negligible_samples"]
    old_sampler = pickle.loads(pickle.dumps(sampler))  # noqa: S301
    assert "skip_negligible_samples" not in vars(old_sampler)
    # tree.map: the sampler is a pytree argument of its own jitted methods.
    for s in (old_sampler, jax.tree.map(lambda x: x, old_sampler)):
        assert s.skip_negligible_samples is True
