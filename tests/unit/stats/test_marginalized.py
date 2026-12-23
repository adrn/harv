"""Tests for support-constrained and mixture linear marginalization.

Every numeric claim here is checked against an *independent* oracle -- scipy
quadrature, ``scipy.stats`` CDFs, or rejection sampling -- never against another
part of :mod:`harv.stats.marginalized`.
"""

import itertools
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from scipy import integrate
from scipy.special import erfcx
from scipy.stats import multivariate_normal as smvn
from scipy.stats import norm, truncnorm

from harv.stats import MarginalizedLinear
from harv.stats import marginalized as m
from harv.stats.marginalized import (
    DiagonalMarginalizedLinear,
    GeneralizedMarginalizedLinear,
    ResolvedLinearPrior,
    _ln_bvn_rect,
    _ln_ndtr_interval,
    _ln_post_normalizer,
    _trunc_normal_var,
    build_marginalized,
)

INF = np.inf

# harv runs in double precision (``conftest.py`` enables x64 for the suite, and
# every tutorial does the same), so these tolerances are set from measured
# float64 behaviour rather than from JAX's float32 default.
LN_PROB_TOL = 1e-9

# ``_ln_bvn_rect`` is trustworthy while the alternating corner sum stays within
# the working precision of its largest term. Beyond that it returns -inf by
# design; this is the region where it is expected to be *accurate*. Measured in
# float64: 7e-14 above -8, 4e-11 above -20, degrading to 2e-5 by -28.
LN_RECT_ACCURATE_ABOVE = -20.0


def _prior(low, high, *, loc=None, scale=None, ln_weights=None, k=2):
    """Build a :class:`ResolvedLinearPrior`, inferring the static bound flags."""
    low, high = np.asarray(low, float), np.asarray(high, float)
    n_comp = 1 if ln_weights is None else len(ln_weights)
    loc = np.zeros((n_comp, k)) if loc is None else np.atleast_2d(loc)
    scale = np.full((n_comp, k), 3.0) if scale is None else np.atleast_2d(scale)
    ln_weights = np.zeros(1) if ln_weights is None else np.asarray(ln_weights, float)
    return ResolvedLinearPrior(
        jnp.asarray(loc),
        jnp.asarray(scale),
        jnp.asarray(ln_weights),
        jnp.asarray(low),
        jnp.asarray(high),
        tuple(bool(v) for v in np.isfinite(low)),
        tuple(bool(v) for v in np.isfinite(high)),
        tuple(f"b{i}" for i in range(k)),
    )


@pytest.fixture
def problem():
    """A small (n_obs=6, k=2) linear problem with heteroscedastic noise."""
    rng = np.random.default_rng(3)
    n, k = 6, 2
    design = rng.normal(size=(n, k))
    err = 0.3 + 0.2 * rng.random(n)
    obs = design @ np.array([1.2, -0.8]) + err * rng.normal(size=n)
    return design, err, obs, dist.Normal(0.0, jnp.asarray(err))


# ---------------------------------------------------------------------------
# Numerics, against scipy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lo", "hi"),
    [(-INF, INF), (-INF, 0.5), (-1.0, INF), (-1.0, 2.0), (2.0, 6.0), (-8.0, -6.0)],
)
def test_ln_ndtr_interval_matches_scipy(lo, hi):
    """The univariate normalizer is exact, including at infinite bounds."""
    got = float(_ln_ndtr_interval(jnp.asarray(lo), jnp.asarray(hi)))
    ref = (
        np.log(norm.cdf(hi) - norm.cdf(lo))
        if hi < 5
        else np.log(norm.sf(lo) - norm.sf(hi))
    )
    assert got == pytest.approx(ref, abs=1e-12)


def _ln_sf(x):
    """``ln(1 - Phi(x))`` via the scaled erfc, accurate far into the upper tail."""
    return np.log(erfcx(x / np.sqrt(2)) / 2) - x * x / 2


@pytest.mark.parametrize(
    ("lo", "hi"), [(40.0, INF), (60.0, INF), (30.0, 30.5), (100.0, 101.0)]
)
def test_ln_ndtr_interval_deep_upper_tail(lo, hi):
    """An upper-tail interval is tiny, not empty, and its gradient is finite.

    Both ``log_ndtr`` values round to 0 there, which used to give ``log(0)``.
    """
    ref = _ln_sf(lo) + (np.log1p(-np.exp(_ln_sf(hi) - _ln_sf(lo))) if hi < INF else 0)
    f = lambda a: _ln_ndtr_interval(a, jnp.asarray(hi))  # noqa: E731
    assert float(f(jnp.asarray(lo))) == pytest.approx(ref, rel=1e-12)
    # d/dlo ln[Phi(hi) - Phi(lo)] = -phi(lo) / (Phi(hi) - Phi(lo))
    dref = -np.exp(-lo * lo / 2 - ref) / np.sqrt(2 * np.pi)
    assert float(jax.grad(f)(jnp.asarray(lo))) == pytest.approx(dref, rel=1e-9)
    assert np.isfinite(float(jax.grad(jax.grad(f))(jnp.asarray(lo))))


@pytest.mark.parametrize(("lo", "hi"), [(INF, INF), (1e200, INF), (1.0, 1.0)])
def test_ln_ndtr_interval_without_mass_is_neg_inf(lo, hi):
    """No mass is -inf with a finite gradient, never NaN.

    ``lo = +inf`` comes from a box bound over a zero sd; past ~1e150 both
    reflected ``log_ndtr`` values are -inf and their difference was NaN.
    """
    f = lambda a: _ln_ndtr_interval(a, jnp.asarray(hi))  # noqa: E731
    assert float(f(jnp.asarray(lo))) == -INF
    if np.isfinite(lo):
        assert np.isfinite(float(jax.grad(f)(jnp.asarray(lo))))


def test_ln_ndtr_interval_zero_width_is_neg_inf():
    """A degenerate interval holds no mass."""
    assert _ln_ndtr_interval(jnp.asarray(1.0), jnp.asarray(1.0)) == -INF


@pytest.mark.parametrize("rho", [-0.999, -0.95, -0.5, 0.0, 0.5, 0.95, 0.999])
def test_ln_bvn_rect_matches_scipy(rho):
    """The bivariate rectangle probability, against scipy, in nats.

    Two separate claims, because they matter for different reasons:

    1. *Accuracy* where the value carries weight (``ln P`` above
       ``LN_RECT_ACCURATE_ABOVE``).
    2. *Safety* everywhere else -- a finite answer is never badly wrong. Below
       the working precision the alternating corner sum cancels, and without the
       dtype-aware guard in ``_ln_bvn_rect`` it returns finite values tens of
       nats too high, which would over-weight a draw the truncation forbids.
       Collapsing to -inf instead is the conservative direction, so this asserts
       the guard is doing its job rather than asserting a magic floor value.
       Note the guard must hold back a margin, because it can only test the
       *computed* total -- the very quantity the cancellation corrupts.
    """
    ref_dist = smvn(mean=[0, 0], cov=[[1, rho], [rho, 1]])
    worst_accurate = 0.0
    worst_finite = 0.0
    for a, b in itertools.product([-3.0, -1.0, 0.0, 1.0, 3.0], repeat=2):
        ref = ref_dist.cdf([a, b])
        if ref <= 0:
            continue
        ln_ref = np.log(ref)
        got = float(
            _ln_bvn_rect(
                jnp.asarray([-INF, -INF]),
                jnp.asarray([a, b]),
                jnp.asarray(rho),
                lo_finite=(False, False),
                hi_finite=(True, True),
            )
        )
        if np.isfinite(got):
            worst_finite = max(worst_finite, abs(got - ln_ref))
        if ln_ref > LN_RECT_ACCURATE_ABOVE:
            assert np.isfinite(got)
            worst_accurate = max(worst_accurate, abs(got - ln_ref))
    assert worst_accurate < 1e-9
    # Pins the guard: measured worst finite error across the sweep is 7e-5 nats.
    assert worst_finite < 1e-3


def test_ln_bvn_rect_upper_orthant_matches_scipy():
    """The orthant form the positivity use case actually hits."""
    for rho in (-0.7, 0.0, 0.7):
        ref = smvn(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf(
            [1e10, 1e10], lower_limit=[0.3, -0.4]
        )
        got = float(
            _ln_bvn_rect(
                jnp.asarray([0.3, -0.4]),
                jnp.asarray([INF, INF]),
                jnp.asarray(rho),
                lo_finite=(True, True),
                hi_finite=(False, False),
            )
        )
        assert got == pytest.approx(np.log(ref), abs=1e-12)


# ---------------------------------------------------------------------------
# log_prob against brute-force integration
# ---------------------------------------------------------------------------


def _brute_ln_prob(design, err, obs, prior):
    """Numerically integrate the marginal likelihood over the linear params."""
    loc = np.asarray(prior.loc)
    scale = np.asarray(prior.scale)
    weights = np.exp(np.asarray(prior.ln_weights))
    low, high = np.asarray(prior.low), np.asarray(prior.high)
    k = loc.shape[-1]

    z_norm = sum(
        weights[c]
        * np.prod(
            [
                norm.cdf((high[i] - loc[c, i]) / scale[c, i])
                - norm.cdf((low[i] - loc[c, i]) / scale[c, i])
                for i in range(k)
            ]
        )
        for c in range(len(weights))
    )

    def integrand(b1, b0):
        beta = np.array([b0, b1])
        if not (np.all(beta >= low) and np.all(beta <= high)):
            return 0.0
        prior_pdf = (
            sum(
                weights[c] * np.prod(norm.pdf(beta, loc[c], scale[c]))
                for c in range(len(weights))
            )
            / z_norm
        )
        resid = obs - design @ beta
        like = np.exp(-0.5 * np.sum((resid / err) ** 2)) / np.prod(
            err * np.sqrt(2 * np.pi)
        )
        return like * prior_pdf

    span = [
        (
            max(low[i], loc[:, i].min() - 12 * scale[:, i].max()),
            min(high[i], loc[:, i].max() + 12 * scale[:, i].max()),
        )
        for i in range(k)
    ]
    # ``dblquad`` reports slow convergence on the truncated integrands (the
    # indicator makes them non-smooth). Suppressed locally rather than added to
    # the project-wide ``filterwarnings``: it is chatter from this file's own
    # oracle, and silencing it globally would hide it everywhere else too.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", integrate.IntegrationWarning)
        val, _ = integrate.dblquad(
            integrand, *span[0], *span[1], epsabs=1e-13, epsrel=1e-11
        )
    return np.log(val)


@pytest.mark.parametrize(
    ("name", "low", "high"),
    [
        ("untruncated", [-INF, -INF], [INF, INF]),
        ("one positive", [0.0, -INF], [INF, INF]),
        ("one negative", [-INF, -INF], [INF, 0.0]),
        ("one interval", [-1.0, -INF], [2.0, INF]),
        ("two: quadrant (+,-)", [0.0, -INF], [INF, 0.0]),
        ("two: both intervals", [-0.5, -2.0], [3.0, 1.0]),
    ],
)
def test_log_prob_matches_quadrature(problem, name, low, high):
    """The truncation correction reproduces a direct numerical integral."""
    design, err, obs, data_dist = problem
    prior = _prior(low, high)
    got = float(
        build_marginalized(jnp.asarray(design), prior, data_dist).log_prob(
            jnp.asarray(obs)
        )
    )
    assert got == pytest.approx(
        _brute_ln_prob(design, err, obs, prior), abs=LN_PROB_TOL
    )


@pytest.mark.parametrize(
    ("low", "high"),
    [([-INF, -INF], [INF, INF]), ([0.0, -INF], [INF, INF]), ([0.0, -INF], [INF, 0.0])],
)
def test_mixture_log_prob_matches_quadrature(problem, low, high):
    """Mixture priors, with and without a shared truncation.

    The truncated cases are what catch getting the mixture normalizer wrong:
    ``Z_mix = sum_c w_c Z_prior_c`` must be subtracted once, not per component.

    Looser than ``LN_PROB_TOL`` because the *oracle* is the limit here, not the
    code: ``dblquad`` converges slowly on a bimodal integrand and reports as
    much. ``test_mixture_log_prob_equals_explicit_logsumexp`` pins the same
    quantity against an exact reference at ``LN_PROB_TOL``.
    """
    design, err, obs, data_dist = problem
    prior = _prior(
        low,
        high,
        loc=[[-2.0, 1.0], [1.5, -1.0]],
        scale=[[1.0, 2.0], [3.0, 1.0]],
        ln_weights=np.log([0.3, 0.7]),
    )
    got = float(
        build_marginalized(jnp.asarray(design), prior, data_dist).log_prob(
            jnp.asarray(obs)
        )
    )
    assert got == pytest.approx(_brute_ln_prob(design, err, obs, prior), abs=1e-7)


def test_mixture_log_prob_equals_explicit_logsumexp(problem):
    """Without truncation a mixture is a weighted logsumexp of its components."""
    design, _, obs, data_dist = problem
    ln_w = np.log([0.3, 0.7])
    loc = np.array([[-2.0, 1.0], [1.5, -1.0]])
    scale = np.array([[1.0, 2.0], [3.0, 1.0]])
    prior = _prior([-INF, -INF], [INF, INF], loc=loc, scale=scale, ln_weights=ln_w)
    got = float(
        build_marginalized(jnp.asarray(design), prior, data_dist).log_prob(
            jnp.asarray(obs)
        )
    )
    per_component = [
        float(
            MarginalizedLinear(
                design_matrix=jnp.asarray(design),
                prior_distribution=dist.MultivariateNormal(
                    loc=jnp.asarray(loc[c]), scale_tril=jnp.diag(jnp.asarray(scale[c]))
                ),
                data_distribution=data_dist,
            ).log_prob(jnp.asarray(obs))
        )
        for c in range(2)
    ]
    expected = float(jax.scipy.special.logsumexp(jnp.asarray(ln_w + per_component)))
    assert got == pytest.approx(expected, abs=LN_PROB_TOL)


def test_three_constrained_params_raises(problem):
    """Three constrained params need an orthant probability we do not compute."""
    _, _, _, data_dist = problem
    rng = np.random.default_rng(0)
    wide = rng.normal(size=(6, 3))
    prior = _prior([0.0, 0.0, 0.0], [INF, INF, INF], k=3)
    with pytest.raises(NotImplementedError, match="orthant probability"):
        build_marginalized(jnp.asarray(wide), prior, data_dist).log_prob(jnp.zeros(6))


def test_error_names_the_offending_params(problem):
    """The message must say *which* params to unconstrain, not just that it failed."""
    prior = _prior([0.0, 0.0, 0.0], [INF, INF, INF], k=3)
    with pytest.raises(NotImplementedError, match=r"b0.*b1.*b2"):
        _ln_post_normalizer(jnp.zeros(3), jnp.eye(3), prior)


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def test_untruncated_single_gaussian_takes_the_diagonal_fast_path(problem):
    """An ordinary Gaussian prior with diagonal noise skips the general path.

    It must agree with the vendored construction it replaces to round-off.
    """
    design, _, obs, data_dist = problem
    prior = _prior([-INF, -INF], [INF, INF])
    built = build_marginalized(jnp.asarray(design), prior, data_dist)
    assert type(built) is DiagonalMarginalizedLinear

    direct = MarginalizedLinear(
        design_matrix=jnp.asarray(design),
        prior_distribution=dist.MultivariateNormal(
            loc=jnp.zeros(2), scale_tril=jnp.diag(jnp.full((2,), 3.0))
        ),
        data_distribution=data_dist,
    )
    assert float(built.log_prob(jnp.asarray(obs))) == pytest.approx(
        float(direct.log_prob(jnp.asarray(obs))), rel=1e-13
    )


def test_full_or_batched_noise_keeps_the_vendored_path(problem):
    """A GP-style dense covariance, or batched Normal noise, stays vendored."""
    design, err, _, _ = problem
    batched = dist.Normal(0.0, jnp.stack([jnp.asarray(err)] * 2))
    plain_prior = _prior([-INF] * 2, [INF] * 2)
    built = build_marginalized(jnp.asarray(design), plain_prior, batched)
    assert type(built) is MarginalizedLinear
    noise = dist.MultivariateNormal(
        jnp.zeros(len(err)), jnp.diag(jnp.asarray(err) ** 2)
    )
    plain = build_marginalized(
        jnp.asarray(design), _prior([-INF] * 2, [INF] * 2), noise
    )
    assert type(plain) is MarginalizedLinear
    wrapped = build_marginalized(
        jnp.asarray(design), _prior([0.0, -INF], [INF, INF]), noise
    )
    assert type(wrapped.inner) is MarginalizedLinear


def test_more_than_eight_columns_keep_the_vendored_path():
    """Above k = 8 the per-pair sums stop beating the vendored matmul under vmap."""
    rng = np.random.default_rng(0)
    data_dist = dist.Normal(0.0, jnp.full(20, 0.3))
    for k, expected in ((8, DiagonalMarginalizedLinear), (9, MarginalizedLinear)):
        prior = _prior([-INF] * k, [INF] * k, k=k)
        built = build_marginalized(
            jnp.asarray(rng.normal(size=(20, k))), prior, data_dist
        )
        assert type(built) is expected


def test_truncated_prior_takes_the_wrapper(problem):
    design, _, _, data_dist = problem
    built = build_marginalized(
        jnp.asarray(design), _prior([0.0, -INF], [INF, INF]), data_dist
    )
    assert isinstance(built, GeneralizedMarginalizedLinear)
    assert type(built.inner) is DiagonalMarginalizedLinear


# ---------------------------------------------------------------------------
# Truncated conditional sampling
# ---------------------------------------------------------------------------


@pytest.fixture
def sampling_problem():
    """An (n_obs=8, k=3) problem: two params constrainable, one always free."""
    rng = np.random.default_rng(11)
    n, k = 8, 3
    design = rng.normal(size=(n, k))
    err = 0.4 + 0.2 * rng.random(n)
    obs = design @ np.array([1.5, -1.0, 0.4]) + err * rng.normal(size=n)
    return design, obs, dist.Normal(0.0, jnp.asarray(err))


# Bounds are chosen so the constraint is *active* -- it has to cut real mass for
# the test to mean anything -- but within a couple of sigma of the conditional
# mean, which is the regime float32 resolves. The conditional mean of this
# fixture is about [1.78, -0.96, 0.23] with sigmas near 0.24. The deep-tail
# regime gets its own test below, asserting the guarantee that still holds
# there.
SAMPLING_CASES = {
    "one active lower bound": ([1.7, -INF, -INF], [INF, INF, INF]),
    "one active interval": ([-INF, -1.0, -INF], [INF, -0.9, INF]),
    "two: lower and upper": ([1.7, -INF, -INF], [INF, -0.9, INF]),
    "two: both lower": ([1.7, -1.0, -INF], [INF, INF, INF]),
}


@pytest.mark.parametrize("case", list(SAMPLING_CASES))
def test_conditional_draws_respect_the_support(sampling_problem, case):
    """Not one draw may fall outside the box -- that is the whole point."""
    design, obs, data_dist = sampling_problem
    low, high = SAMPLING_CASES[case]
    prior = _prior(low, high, k=3)
    cond = build_marginalized(jnp.asarray(design), prior, data_dist).conditional(
        jnp.asarray(obs)
    )
    draws = np.asarray(
        jax.vmap(cond.sample)(jax.random.split(jax.random.key(0), 20_000))
    )
    assert np.all(draws >= np.asarray(low, float) - 1e-6)
    assert np.all(draws <= np.asarray(high, float) + 1e-6)


@pytest.mark.parametrize("case", list(SAMPLING_CASES))
def test_conditional_draws_reproduce_the_analytic_truncated_mean(
    sampling_problem, case
):
    """Ties the sampler to ``.mean``, which is derived independently.

    ``.mean`` comes from differentiating ``ln Z_post``; the draws come from
    inverse-CDF sampling. They share no code, so agreement checks both.
    """
    design, obs, data_dist = sampling_problem
    low, high = SAMPLING_CASES[case]
    prior = _prior(low, high, k=3)
    cond = build_marginalized(jnp.asarray(design), prior, data_dist).conditional(
        jnp.asarray(obs)
    )
    n_draws = 40_000
    draws = np.asarray(
        jax.vmap(cond.sample)(jax.random.split(jax.random.key(0), n_draws))
    )
    mc_err = draws.std(axis=0) / np.sqrt(n_draws)
    assert np.all(np.abs(draws.mean(axis=0) - np.asarray(cond.mean)) < 5 * mc_err)


def test_deep_tail_truncation_still_returns_finite_in_box_draws(sampling_problem):
    """The guarantee that has to hold however little mass the box holds.

    ``b1 >= 0`` sits about 4 sigma above this fixture's conditional mean, and
    the two-dimensional rectangle probability bottoms out at its precision
    floor well before the marginal draws do. Whatever the bisection can or
    cannot resolve, the two properties callers depend on must hold: every draw
    is inside the box, and nothing is NaN -- a single NaN would propagate into
    the returned posterior samples for the whole batch.
    (Distributional accuracy in the tail is pinned separately, by
    ``test_deep_tail_draws_match_the_analytic_truncated_moments``.)
    """
    design, obs, data_dist = sampling_problem
    prior = _prior([0.0, 0.0, -INF], [INF, INF, INF], k=3)
    cond = build_marginalized(jnp.asarray(design), prior, data_dist).conditional(
        jnp.asarray(obs)
    )
    draws = np.asarray(
        jax.vmap(cond.sample)(jax.random.split(jax.random.key(0), 20_000))
    )
    assert not np.any(np.isnan(draws))
    assert np.all(draws[:, :2] >= -1e-6)


def test_exact_sampler_beats_rejection_in_the_forbidden_corner(sampling_problem):
    """The case that rules out a rejection- or Gibbs-based sampler.

    In the ``(+,+)`` quadrant the untruncated conditional puts so little mass
    inside the box that plain rejection sampling is hopeless -- asserted here so
    the reason for the inverse-CDF machinery is recorded rather than assumed.
    The exact sampler still returns a full set of in-box draws.
    """
    design, obs, data_dist = sampling_problem
    prior = _prior([0.0, 0.0, -INF], [INF, INF, INF], k=3)
    cond = build_marginalized(jnp.asarray(design), prior, data_dist).conditional(
        jnp.asarray(obs)
    )
    rng = np.random.default_rng(5)
    naive = rng.multivariate_normal(
        np.asarray(cond.mean_untruncated)[0], np.asarray(cond.cov)[0], size=200_000
    )
    kept = naive[(naive[:, 0] >= 0) & (naive[:, 1] >= 0)]
    assert len(kept) < 200  # < 0.1% acceptance: rejection sampling is unusable

    draws = np.asarray(
        jax.vmap(cond.sample)(jax.random.split(jax.random.key(3), 5_000))
    )
    assert np.all(draws[:, 0] >= -1e-6)
    assert np.all(draws[:, 1] >= -1e-6)


def test_one_constrained_param_matches_closed_form_truncated_moments(
    sampling_problem,
):
    """For a single constrained param the marginal is a plain truncated normal."""
    design, obs, data_dist = sampling_problem
    prior = _prior([0.0, -INF, -INF], [INF, INF, INF], k=3)
    cond = build_marginalized(jnp.asarray(design), prior, data_dist).conditional(
        jnp.asarray(obs)
    )
    mean0 = float(np.asarray(cond.mean_untruncated)[0, 0])
    sd0 = float(np.sqrt(np.asarray(cond.cov)[0, 0, 0]))
    expected = truncnorm.mean(a=(0.0 - mean0) / sd0, b=np.inf, loc=mean0, scale=sd0)
    assert float(np.asarray(cond.mean)[0]) == pytest.approx(expected, rel=1e-8)


def test_untruncated_mean_is_the_ordinary_conditional_mean(sampling_problem):
    """With no truncation the autodiff correction must vanish exactly."""
    design, obs, data_dist = sampling_problem
    prior = _prior([-INF] * 3, [INF] * 3, k=3, ln_weights=np.log([0.5, 0.5]))
    built = build_marginalized(jnp.asarray(design), prior, data_dist)
    cond = built.conditional(jnp.asarray(obs))
    mixed = np.asarray(
        jnp.einsum(
            "c,ci->i",
            jnp.exp(cond.ln_component_weights),
            cond.mean_untruncated,
        )
    )
    assert np.allclose(np.asarray(cond.mean), mixed, atol=1e-10)


# ---------------------------------------------------------------------------
# JAX transformation contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("low", "high"),
    [
        ([-INF, -INF], [INF, INF]),
        ([0.0, -INF], [INF, INF]),
        ([0.0, -INF], [INF, 0.0]),
    ],
)
def test_log_prob_is_jit_vmap_and_grad_safe(problem, low, high):
    """Required of anything on the sampler's hot path (spec Agent Checklist)."""
    design, _, obs, data_dist = problem
    static = _prior(low, high)

    def ln_prob(scale, obs_):
        prior = ResolvedLinearPrior(
            static.loc,
            scale,
            static.ln_weights,
            static.low,
            static.high,
            static.low_finite,
            static.high_finite,
            static.names,
        )
        return build_marginalized(jnp.asarray(design), prior, data_dist).log_prob(obs_)

    scale = jnp.full((1, 2), 3.0)
    assert np.isfinite(float(jax.jit(ln_prob)(scale, jnp.asarray(obs))))

    batched = jax.vmap(ln_prob, in_axes=(0, None))(
        jnp.stack([scale, 2.0 * scale, 5.0 * scale]), jnp.asarray(obs)
    )
    assert batched.shape == (3,)
    assert np.all(np.isfinite(np.asarray(batched)))

    grad = jax.grad(lambda s: ln_prob(s, jnp.asarray(obs)))(scale)
    assert np.all(np.isfinite(np.asarray(grad)))
    # A truncated prior's log-prob must actually respond to the prior width.
    assert np.any(np.abs(np.asarray(grad)) > 1e-8)


def test_log_prob_grad_survives_a_block_diagonal_design():
    """Two constrained columns with no shared support give ``rho`` *exactly* 0.

    This is the joint-model shape -- two components, each with its own
    ``v_sys`` -- so the exact zero in ``X^T C^-1 X`` is ordinary rather than
    contrived, and the whole marginalized path has to differentiate through it.
    """
    n = 8
    design = np.zeros((2 * n, 2))
    design[:n, 0] = 1.0
    design[n:, 1] = 1.0
    err = jnp.full(2 * n, 0.5)
    obs = jnp.asarray(np.concatenate([np.full(n, 2.0), np.full(n, -2.0)]))
    static = _prior([0.0, -INF], [INF, 0.0])

    def ln_prob(scale):
        prior = ResolvedLinearPrior(
            static.loc,
            scale,
            static.ln_weights,
            static.low,
            static.high,
            static.low_finite,
            static.high_finite,
            static.names,
        )
        marg = build_marginalized(jnp.asarray(design), prior, dist.Normal(0.0, err))
        return marg.log_prob(obs)

    scale = jnp.full((1, 2), 3.0)
    assert np.isfinite(float(jax.jit(ln_prob)(scale)))
    grad = np.asarray(jax.grad(ln_prob)(scale))
    assert np.all(np.isfinite(grad)), grad


# ---------------------------------------------------------------------------
# Regressions: the failure modes that were silent
# ---------------------------------------------------------------------------


def test_bisection_bracket_covers_a_far_away_conditional_mean():
    """A bound far *below* the conditional mean must not drag draws into the tail.

    The bracket used to be anchored on the bound (``[z_lo, z_lo + 24]``), which
    excludes the entire posterior bulk whenever the bound lies more than ~12
    sigma below the conditional mean -- the ordinary case for a constraint the
    data do not fight. The oracle is ``scipy.stats.truncnorm`` on the first
    coordinate's own marginal, which the truncation leaves untouched here.
    """
    rng = np.random.default_rng(11)
    n = 24
    design = np.stack([rng.normal(size=n), np.ones(n)], axis=1)
    err = np.full(n, 0.2)
    obs = design @ np.array([30.0, -15.0]) + err * rng.normal(size=n)

    prior = _prior([0.0, -INF], [INF, INF], loc=[[0.0, 0.0]], scale=[[50.0, 50.0]], k=2)
    cond = build_marginalized(
        jnp.asarray(design), prior, dist.Normal(0.0, jnp.asarray(err))
    ).conditional(jnp.asarray(obs))

    mean = np.asarray(cond.mean)
    sd = np.sqrt(np.diag(np.asarray(cond.cov)[0]))
    # The bound is hundreds of sigma away, so the constraint is inactive and
    # the marginal is the untruncated conditional.
    assert mean[0] / sd[0] > 100.0

    n_draws = 20_000
    draws = np.asarray(
        jax.vmap(cond.sample)(jax.random.split(jax.random.key(0), n_draws))
    )
    ref_m, ref_s = truncnorm.stats(
        -mean[0] / sd[0], np.inf, loc=mean[0], scale=sd[0], moments="mv"
    )
    assert draws[:, 0].mean() == pytest.approx(ref_m, abs=5 * np.sqrt(ref_s / n_draws))
    assert draws[:, 0].std() == pytest.approx(np.sqrt(ref_s), rel=0.05)


@pytest.mark.parametrize(
    ("lo", "hi"),
    [([0.0, -0.4], [INF, INF]), ([-1.0, -0.4], [2.0, INF]), ([-INF, 0.2], [1.0, INF])],
)
def test_rect_gradient_is_finite_at_exactly_zero_correlation(lo, hi):
    """``rho`` is *exactly* 0 whenever the constrained columns share no support.

    Two components with their own ``v_sys`` give exact zeros in the
    ``X^T C^-1 X`` cross term, so this is a reachable point, not a measure-zero
    curiosity. The value was always right; the gradient used to be NaN, which
    is what NUTS sees on the marginalized path.
    """

    def f(rho):
        return _ln_bvn_rect(
            jnp.asarray(lo),
            jnp.asarray(hi),
            rho,
            lo_finite=tuple(bool(v) for v in np.isfinite(lo)),
            hi_finite=tuple(bool(v) for v in np.isfinite(hi)),
        )

    got = float(jax.grad(f)(0.0))
    assert np.isfinite(got)
    # Central difference against the value, which was never in doubt.
    h = 1e-5
    ref = (float(f(h)) - float(f(-h))) / (2 * h)
    assert got == pytest.approx(ref, rel=1e-6, abs=1e-9)


def test_conditional_stays_finite_when_every_component_underflows(problem):
    """``ln_w - logsumexp(ln_w)`` is ``-inf - (-inf)`` when ``Z_post`` collapses.

    ``_signed_logsumexp_guarded`` produces that ``-inf`` deliberately, so the
    normalization has to survive it. A NaN here reaches users twice over:
    through ``sample_conditional_linear(use_mean=True)``, and through the
    marginalized log-prob's Jacobian correction, where it turns a would-be
    ``-inf`` into a NaN that poisons the whole batch's evidence.
    """
    design, _, obs, data_dist = problem
    # Both coordinates forced to the sign the data most dislike.
    prior = _prior([6.0, 6.0], [INF, INF], loc=[[0.0, 0.0]], scale=[[0.5, 0.5]])
    marg = build_marginalized(jnp.asarray(design), prior, data_dist)

    cond = marg.conditional(jnp.asarray(obs))
    assert np.all(np.isfinite(np.asarray(cond.ln_component_weights)))
    assert np.all(np.isfinite(np.asarray(cond.mean)))
    assert float(marg.log_prob(jnp.asarray(obs))) == -INF


def test_log_prob_is_neg_inf_when_the_prior_normalizer_underflows(problem):
    """A prior keeping no representable mass in its own box scores ``-inf``.

    It used to score ``+inf`` (or NaN when ``Z_post`` had gone too), and either
    propagates through the rejection sampler's ``logsumexp`` evidence and top-k
    comparison across the entire batch. ``-inf`` is the direction this module
    always errs in. The box mass is taken in the tail away from the mass, so it
    only underflows absurdly far out (``ln Z_prior < -1.8e308``).
    """
    design, _, obs, data_dist = problem
    prior = _prior([0.0, -INF], [INF, INF], loc=[[-1e160, 0.0]], scale=[[1.0, 5.0]])
    got = float(
        build_marginalized(jnp.asarray(design), prior, data_dist).log_prob(
            jnp.asarray(obs)
        )
    )
    assert got == -INF


def test_log_prob_is_finite_for_a_box_far_in_the_prior_tail(problem):
    """A box 100 sigma out holds ``e**-5000`` of the prior: tiny, not empty.

    Both box masses used to underflow to ``-inf``. Reference: the untruncated
    evidence plus the log ratio of the posterior and prior box masses, from
    numpy algebra and scipy's ``logsf``.
    """
    design, err, obs, data_dist = problem
    loc, scale = np.array([-5.0, 0.0]), np.array([0.05, 5.0])

    prior = _prior([0.0, -INF], [INF, INF], loc=[loc], scale=[scale])
    marg = build_marginalized(jnp.asarray(design), prior, data_dist)

    cinv = np.diag(err**-2.0)
    prec = design.T @ cinv @ design + np.diag(scale**-2.0)
    cov = np.linalg.inv(prec)
    mean = cov @ (design.T @ cinv @ obs + loc / scale**2)
    ref = (
        smvn.logpdf(
            obs, design @ loc, np.diag(err**2) + design @ np.diag(scale**2) @ design.T
        )
        + norm.logsf(0.0, mean[0], np.sqrt(cov[0, 0]))
        - norm.logsf(0.0, loc[0], scale[0])
    )
    assert float(marg.log_prob(jnp.asarray(obs))) == pytest.approx(ref, abs=1e-8)
    assert np.all(np.isfinite(jax.grad(marg.log_prob)(jnp.asarray(obs))))


def test_quadrature_constants_are_not_pinned_to_an_import_time_dtype():
    """Kept as numpy so x64 enabled *after* ``import harv`` still applies.

    As JAX arrays these froze at float32 whenever ``import harv`` preceded
    ``jax.config.update("jax_enable_x64", True)``, silently costing eight orders
    of magnitude of accuracy in ``_ln_bvn_rect`` while
    ``_signed_logsumexp_guarded`` still sized its budget from the float64
    operands. See ``docs/spec.md`` -> Double precision.
    """
    for const in (m._GL_NODES, m._GL_WEIGHTS, m._LN_GL_WEIGHTS):
        assert isinstance(const, np.ndarray)
        assert not isinstance(const, jax.Array)
    assert isinstance(m._CANCELLATION_MARGIN, float)


def test_deep_tail_draws_match_the_analytic_truncated_moments():
    """The regime a probability-scale inverse CDF cannot reach.

    With the bound 8 sigma above the mean the old hand-rolled draw saturated
    and piled every sample onto the bound (sd 0.049 against the true 0.12);
    numpyro's truncated normal reflects instead and stays exact.
    """
    n_draws = 20_000
    prior = _prior([8.0], [INF], loc=[[0.0]], scale=[[1.0]], k=1)
    design = jnp.ones((4, 1))
    err = jnp.full(4, 1e6)  # no information: the conditional is the prior
    cond = build_marginalized(design, prior, dist.Normal(0.0, err)).conditional(
        jnp.zeros(4)
    )
    draws = np.asarray(
        jax.vmap(cond.sample)(jax.random.split(jax.random.key(0), n_draws))
    )[:, 0]
    ref_m, ref_v = truncnorm.stats(8.0, np.inf, moments="mv")
    assert draws.min() >= 8.0
    assert draws.mean() == pytest.approx(ref_m, abs=5 * np.sqrt(ref_v / n_draws))
    assert draws.std() == pytest.approx(np.sqrt(ref_v), rel=0.05)


@pytest.mark.parametrize(
    "box",
    [(-0.01, 0.01), (0.3, 5.0), (8.0, 9.0), (50.0, 60.0), (-60.0, -50.0),
     (3.0, np.inf), (-np.inf, -3.0), (-np.inf, np.inf)],
)  # fmt: skip
def test_trunc_normal_var_matches_scipy(box):
    """Both tails and one-sided boxes, where numpyro's variance is wrong or NaN."""
    lo, hi = map(jnp.asarray, box)
    got = float(jax.jit(_trunc_normal_var)(lo, hi))
    assert got == pytest.approx(truncnorm(*box).var(), rel=1e-4)


def test_trunc_normal_var_of_an_empty_box_is_zero():
    assert float(_trunc_normal_var(jnp.asarray(1e200), jnp.asarray(1e201))) == 0.0


# ---------------------------------------------------------------------------
# DiagonalMarginalizedLinear against the dense Gaussian
# ---------------------------------------------------------------------------


def _diag_problem(k: int, mu_scale: float, n: int = 40):
    """A diagonal-noise problem far from the origin: data offset ``m = 250``."""
    rng = np.random.default_rng(k)
    X = rng.normal(size=(n, k))
    mu = mu_scale * rng.normal(size=k)
    s = rng.uniform(0.5, 3.0, size=k)
    v = rng.uniform(0.05, 0.3, size=n) ** 2
    m = 250.0
    y = m + X @ (mu + s * rng.normal(size=k)) + np.sqrt(v) * rng.normal(size=n)
    return X, mu, s, m, v, y


def _vendored(X, mu, s, m, v):
    return MarginalizedLinear(
        jnp.asarray(X),
        dist.MultivariateNormal(jnp.asarray(mu), scale_tril=jnp.diag(jnp.asarray(s))),
        dist.Normal(m, jnp.sqrt(jnp.asarray(v))),
    )


# ``mu_scale = 100`` is the cancellation case: ``X mu`` sits ~1e3 noise sigma
# from zero, so ``yy - 2 mu.b0 + mu.G.mu`` cancels ~1e8 down to O(n). The
# expanded form's round-off is ~eps * mu.G.mu, growing as n (|mu| / sigma)^2
# (a few 1e-8 nats here), against ~1e-11 for the vendored residual form, which
# costs peak memory under vmap.
@pytest.mark.parametrize(("mu_scale", "ln_tol"), [(1.0, LN_PROB_TOL), (100.0, 1e-6)])
@pytest.mark.parametrize("k", [2, 5, 9])
def test_diagonal_matches_dense_gaussian(k: int, mu_scale: float, ln_tol: float):
    X, mu, s, m, v, y = _diag_problem(k, mu_scale)
    marg = DiagonalMarginalizedLinear(
        jnp.asarray(X), jnp.asarray(mu), jnp.asarray(s), m, jnp.asarray(v)
    )
    got = float(marg.log_prob(jnp.asarray(y)))
    expected = smvn(X @ mu + m, np.diag(v) + (X * s**2) @ X.T).logpdf(y)
    assert got == pytest.approx(expected, abs=ln_tol)
    vendored = _vendored(X, mu, s, m, v)
    assert got == pytest.approx(float(vendored.log_prob(jnp.asarray(y))), abs=ln_tol)

    precision = np.diag(1 / s**2) + X.T @ (X / v[:, None])
    mean = np.linalg.solve(precision, mu / s**2 + X.T @ ((y - m) / v))
    cond = marg.conditional(jnp.asarray(y))
    np.testing.assert_allclose(cond.mean, mean, rtol=1e-10)
    np.testing.assert_allclose(cond.precision_matrix, precision, rtol=1e-12)
    np.testing.assert_allclose(
        cond.mean, vendored.conditional(jnp.asarray(y)).mean, rtol=1e-10
    )


def test_diagonal_mixture_axis_matches_per_component():
    """A ``(C, k)`` prior is C independent ``(k,)`` integrals sharing G and b0."""
    X, _, s, m, v, y = _diag_problem(3, 1.0)
    mus = np.array([[-2.0, 1.0, 0.5], [1.5, -1.0, 0.0]])
    scales = np.stack([s, 2.0 * s])
    mix = DiagonalMarginalizedLinear(
        jnp.asarray(X), jnp.asarray(mus), jnp.asarray(scales), m, jnp.asarray(v)
    )
    singles = [
        DiagonalMarginalizedLinear(
            jnp.asarray(X),
            jnp.asarray(mus[c]),
            jnp.asarray(scales[c]),
            m,
            jnp.asarray(v),
        )
        for c in range(2)
    ]
    y = jnp.asarray(y)
    assert mix.log_prob(y).shape == (2,)
    assert mix.conditional_inv_tril.shape == (2, 3, 3)
    np.testing.assert_allclose(
        mix.log_prob(y), [float(d.log_prob(y)) for d in singles], rtol=1e-13
    )
    np.testing.assert_allclose(
        mix.conditional(y).loc, np.stack([d.conditional(y).loc for d in singles])
    )


def test_diagonal_rejects_mismatched_shapes():
    """A wrong-length ``value``, ``noise_var`` or prior must not broadcast silently."""
    mu, s = jnp.zeros(3), jnp.ones(3)
    for bad_s in (jnp.ones(1), jnp.asarray(1.0)):
        with pytest.raises(ValueError, match="prior_loc and prior_scale"):
            DiagonalMarginalizedLinear(jnp.ones((4, 3)), mu, bad_s, 0.0, jnp.ones(4))
    with pytest.raises(ValueError, match=r"Use jax\.vmap"):
        DiagonalMarginalizedLinear(jnp.ones((2, 4, 3)), mu, s, 0.0, jnp.ones(4))
    with pytest.raises(ValueError, match="noise_var"):
        DiagonalMarginalizedLinear(jnp.ones((4, 3)), mu, s, 0.0, jnp.ones(1))
    marg = DiagonalMarginalizedLinear(jnp.ones((4, 3)), mu, s, 0.0, jnp.ones(4))
    for method in (marg.log_prob, marg.conditional):
        with pytest.raises(ValueError, match="trailing shape"):
            method(jnp.ones(1))


WRAPPED_PRIORS = {
    "one positive": {"low": [0.0, -INF], "high": [INF, INF]},
    "quadrant (+,-)": {"low": [0.0, -INF], "high": [INF, 0.0]},
    "mixture": {
        "low": [-INF, -INF],
        "high": [INF, INF],
        "loc": [[-2.0, 1.0], [1.5, -1.0]],
        "scale": [[1.0, 2.0], [3.0, 1.0]],
        "ln_weights": np.log([0.3, 0.7]),
    },
    "truncated mixture": {
        "low": [0.0, -INF],
        "high": [INF, INF],
        "loc": [[-2.0, 1.0], [1.5, -1.0]],
        "scale": [[1.0, 2.0], [3.0, 1.0]],
        "ln_weights": np.log([0.3, 0.7]),
    },
}


@pytest.mark.parametrize("case", list(WRAPPED_PRIORS))
def test_wrapper_agrees_across_inner_classes(problem, case):
    """The wrapper reads the same things from either inner Gaussian integral."""
    design, _, obs, data_dist = problem
    kw = dict(WRAPPED_PRIORS[case])
    prior = _prior(kw.pop("low"), kw.pop("high"), **kw)
    diag = build_marginalized(jnp.asarray(design), prior, data_dist)
    assert type(diag.inner) is DiagonalMarginalizedLinear
    vendored = GeneralizedMarginalizedLinear(
        inner=MarginalizedLinear(
            jnp.asarray(design),
            dist.MultivariateNormal(
                prior.loc, scale_tril=jax.vmap(jnp.diag)(prior.scale)
            ),
            data_dist,
        ),
        prior=prior,
    )
    y = jnp.asarray(obs)
    assert float(diag.log_prob(y)) == pytest.approx(
        float(vendored.log_prob(y)), abs=LN_PROB_TOL
    )
    np.testing.assert_allclose(
        diag.conditional(y).mean, vendored.conditional(y).mean, rtol=1e-10
    )


def test_diagonal_is_jit_vmap_and_grad_safe() -> None:
    """log_prob and conditional mean, and their gradients in every input that a
    sampler differentiates through (X via the nonlinear params, the noise via
    jitter, the prior scale via callable priors), match the vendored class."""
    X, mu, s, _, v, y = (jnp.asarray(a) for a in _diag_problem(4, 1.0))

    def fast(X, v, s, y):
        m = DiagonalMarginalizedLinear(X, mu, s, 250.0, v)
        return m.log_prob(y) + jnp.sum(m.conditional(y).mean)

    def vendored(X, v, s, y):
        m = _vendored(X, mu, s, 250.0, v)
        return m.log_prob(y) + jnp.sum(m.conditional(y).mean)

    ys = jnp.stack([y, y + 0.1])
    batched = jax.jit(jax.vmap(fast, in_axes=(None, None, None, 0)))(X, v, s, ys)
    expected = jax.vmap(vendored, in_axes=(None, None, None, 0))(X, v, s, ys)
    assert batched.shape == (2,)
    np.testing.assert_allclose(batched, expected, rtol=0, atol=LN_PROB_TOL)

    grads = jax.jit(jax.grad(fast, argnums=(0, 1, 2)))(X, v, s, y)
    expected_grads = jax.grad(vendored, argnums=(0, 1, 2))(X, v, s, y)
    for got, want in zip(grads, expected_grads, strict=True):
        assert np.all(np.isfinite(np.asarray(got)))
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(
    ("low", "high"), [([-INF, -INF], [INF, INF]), ([0.0, -INF], [INF, INF])]
)
def test_build_marginalized_vmaps_over_the_design_matrix(problem, low, high):
    """The sampler's shape: one design matrix per vmapped sample, under jit."""
    design, _, obs, data_dist = problem
    prior = _prior(low, high)
    y = jnp.asarray(obs)
    X_batch = jnp.asarray(design) * jnp.array([1.0, 1.3, 0.7])[:, None, None]

    def vendored(X):
        if prior.is_plain_gaussian:
            tril = jnp.diag(prior.scale[0])
            mvn = dist.MultivariateNormal(prior.loc[0], scale_tril=tril)
            return MarginalizedLinear(X, mvn, data_dist).log_prob(y)
        tril = jax.vmap(jnp.diag)(prior.scale)
        inner = MarginalizedLinear(
            X, dist.MultivariateNormal(prior.loc, scale_tril=tril), data_dist
        )
        return GeneralizedMarginalizedLinear(inner=inner, prior=prior).log_prob(y)

    got = jax.jit(
        jax.vmap(lambda X: build_marginalized(X, prior, data_dist).log_prob(y))
    )(X_batch)
    assert got.shape == (3,)
    want = [float(vendored(X)) for X in X_batch]
    np.testing.assert_allclose(got, want, rtol=0, atol=LN_PROB_TOL)


@pytest.mark.parametrize("k", [5, 8])
def test_diagonal_hessian_matches_vendored(k: int) -> None:
    """``jax.hessian`` (forward over reverse, as the NUTS mass matrix takes it)
    through the custom JVP rules, with theta driving both X and the noise."""
    X0, mu, s, m, v, y = (jnp.asarray(a) for a in _diag_problem(k, 1.0))
    t = jnp.linspace(0.0, 10.0, X0.shape[0])
    cols = jnp.arange(k)

    def design_and_var(theta):
        X = X0 + jnp.sin(t[:, None] * theta[cols % 5] * (1 + cols // 5))
        return X, v + theta[5] ** 2  # theta[5] acts as a jitter

    def fast(theta):
        X, var = design_and_var(theta)
        return DiagonalMarginalizedLinear(X, mu, s, m, var).log_prob(y)

    def vendored(theta):
        X, var = design_and_var(theta)
        return _vendored(X, mu, s, m, var).log_prob(y)

    theta = jnp.array([0.7, 1.1, 1.9, 0.4, 1.3, 0.05])
    got = jax.jit(jax.hessian(fast))(theta)
    assert np.all(np.isfinite(np.asarray(got)))
    np.testing.assert_allclose(got, jax.hessian(vendored)(theta), rtol=1e-8, atol=1e-8)


def test_diagonal_accepts_integer_inputs_under_grad() -> None:
    """Integer ``X`` and ``y - m`` carry float0 tangents, which the custom JVP
    rules cannot multiply; they are promoted to float before reaching them."""
    X = jnp.array([[1, 1], [2, 1], [-1, 1]])
    y = jnp.array([3, 5, -1])

    def ln_prob(v, X, y, m):
        marg = DiagonalMarginalizedLinear(X, jnp.zeros(2), jnp.ones(2), m, v)
        return marg.log_prob(y)

    v = jnp.full(3, 0.5)
    for args in ((X, y * 1.0, 0.0), (X * 1.0, y, 0), (X, y, 0)):
        for transform in (jax.grad, jax.hessian):
            got = jax.jit(transform(ln_prob))(v, *args)
            np.testing.assert_allclose(
                got, transform(ln_prob)(v, X * 1.0, y * 1.0, 0.0), rtol=1e-12
            )
