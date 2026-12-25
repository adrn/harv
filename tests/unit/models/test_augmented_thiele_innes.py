"""Tests for AugmentedThieleInnesAstrometry and the orientation_prior switch.

docs/spec.md §AugmentedThieleInnesAstrometry: the exact prior of
ThieleInnesAstrometry with its scale-mixture variables (U, V) sampled. Averaged
over (U, V) its evidence must be ThieleInnesAstrometry's exact one, which is in
turn StandardAstrometry's (tests/unit/models/test_thiele_innes_exact.py).
"""

import dataclasses
from typing import ClassVar

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro.distributions as dist
import pytest
from jax.scipy.special import logsumexp
from scipy import stats
from unxt import Q

import harv.periodogram as hp
from harv.kepler.orbits import campbell_from_thiele_innes
from harv.models import JointModel, RVModel
from harv.models.astrometry import AlongScanAstrometryModel
from harv.models.parameterizations import (
    AugmentedThieleInnesAstrometry,
    StandardAstrometry,
    ThieleInnesAstrometry,
)
from harv.models.parameterizations.gaia import _TI_TO_Z, _Z_NAMES, _ti_from_z
from harv.models.priors.callables import (
    MixtureScaledSemiMajorAxisPrior,
    PeriodDependentSemiMajorAxisPrior,
)
from harv.samplers import RejectionSampler, Samples, convert_parameterization

from .test_thiele_innes_exact import (
    CASES,
    NL,
    OTHER,
    PERIOD,
    PRIORS,
    SIGMA_A,
    TI,
    _data,
    _model,
)

AUG = AugmentedThieleInnesAstrometry()
# sigma_a = sigma_a0 [AU] (P / period_ref)^(2/3) parallax = 0.2 AU * 10 mas = SIGMA_A.
_BASE = PeriodDependentSemiMajorAxisPrior(
    sigma_a0=Q(SIGMA_A / 10.0, "AU"),
    period_ref=Q(PERIOD, "day"),
    scale_parallax=Q(10.0, "mas"),
)
Z_PRIORS = {
    n: MixtureScaledSemiMajorAxisPrior(_BASE, pair="plus" if "plus" in n else "minus")
    for n in _Z_NAMES
}
SCALES = {
    "period_min": Q(10.0, "day"),
    "period_max": Q(1000.0, "day"),
    "sigma_a0": Q(1.0, "AU"),
    "sigma_parallax": Q(20.0, "mas"),
    "sigma_pos": Q(100.0, "mas"),
    "sigma_vtan": Q(50.0, "km/s"),
}


def _aug_model():
    return AlongScanAstrometryModel(parameterization=AUG)


def _aug_nl(u, v):
    """Nonlinear values at ``(U, V)``; the sampled w has ``V = sin^2(pi w / 2)``."""
    w = 2 / jnp.pi * jnp.arcsin(jnp.sqrt(v))
    return {**NL, "ti_u_mixture": u, "ti_w_mixture": w}


def test_z_map_inverts_ti_to_z():
    t = np.array([0.3, -1.2, 0.7, 2.0])
    z = _TI_TO_Z @ t
    back = _ti_from_z(dict(zip(_Z_NAMES, z, strict=True)))
    assert np.allclose([back[n] for n in TI], t, rtol=0, atol=1e-14)


def test_design_matrix_is_ti_columns_through_the_linear_map():
    rng = np.random.default_rng(0)
    n = 30
    f = rng.uniform(0, 2 * np.pi, n)
    psi = rng.uniform(0, 2 * np.pi, n)
    args = (
        jnp.sin(f),
        jnp.cos(f),
        jnp.asarray(rng.uniform(-2, 2, n)),
        jnp.sin(psi),
        jnp.cos(psi),
        jnp.asarray(rng.normal(size=n)),
        {"eccentricity": 0.4},
    )
    X_aug = AUG.design_matrix(*args)
    X_ti = ThieleInnesAstrometry().design_matrix(*args)
    assert X_aug.shape == (n, 9)
    assert np.allclose(X_aug[:, :5], X_ti[:, :5], rtol=0, atol=0)
    # The same orbit through either set of columns.
    z = rng.normal(size=4)
    t = _ti_from_z(dict(zip(_Z_NAMES, z, strict=True)))
    want = X_ti[:, 5:] @ jnp.asarray([t[n] for n in TI])
    assert np.allclose(X_aug[:, 5:] @ z, want, rtol=1e-13, atol=1e-13)


def test_sky_orbit_is_ti_sky_orbit():
    z = dict(zip(_Z_NAMES, jnp.array([0.4, -0.3, 0.1, 0.2]), strict=True))
    times = Q(jnp.linspace(0.0, 500.0, 7), "day")
    got = AUG.sky_orbit(NL, z, times)
    want = ThieleInnesAstrometry().sky_orbit(NL, _ti_from_z(z), times)
    for g, w in zip(got, want, strict=True):
        assert np.allclose(g, w, rtol=0, atol=1e-14)


def test_mixture_scaled_prior_scale_and_requires():
    params = {**_aug_nl(0.6, 0.2), "period": Q(PERIOD, "day")}
    plus = Z_PRIORS["ti_z_plus_real"](params)
    minus = Z_PRIORS["ti_z_minus_real"](params)
    assert float(plus.distribution.scale) == pytest.approx(SIGMA_A * 0.6 * 0.2**0.5)
    assert float(minus.distribution.scale) == pytest.approx(SIGMA_A * 0.6 * 0.8**0.5)
    assert plus.unit == "mas"
    sampled = MixtureScaledSemiMajorAxisPrior(
        PeriodDependentSemiMajorAxisPrior(
            sigma_a0=Q(1.0, "AU"), period_ref=Q(1.0, "yr")
        )
    )
    assert sampled.requires == (
        "period",
        "eccentricity",
        "parallax",
        "ti_u_mixture",
        "ti_w_mixture",
    )
    with pytest.raises((TypeError, ValueError), match="pair"):
        MixtureScaledSemiMajorAxisPrior(_BASE, pair="both")


def test_default_prior():
    prior = AUG.default_prior(**SCALES)
    assert set(prior.nonlinear_priors) == {
        "period",
        "eccentricity",
        "phase_peri",
        "ti_u_mixture",
        "ti_w_mixture",
    }
    assert set(prior.linear_priors) == {
        "ra0",
        "dec0",
        "pmra",
        "pmdec",
        "parallax",
        *_Z_NAMES,
    }
    for n in _Z_NAMES:
        p = prior.linear_priors[n]
        assert isinstance(p, MixtureScaledSemiMajorAxisPrior)
        assert p.pair == ("plus" if "plus" in n else "minus")
        assert p.base.sigma_a0 == SCALES["sigma_a0"]  # sigma_a itself, no sqrt(2)
    with pytest.raises(TypeError, match="sigma_a0"):
        AUG.default_prior(**{**SCALES, "sigma_a0": None})


def test_default_prior_is_the_physical_prior():
    """Draws of (U, V, z) give half-normal a_0, isotropic orientation (spec)."""
    plx = Q(10.0, "mas")
    prior = AUG.default_prior(**SCALES, scale_parallax=plx)
    s = prior.sample(20_000, key=jr.key(3), model=_aug_model())
    keys = jr.split(jr.key(4), len(_Z_NAMES))
    z = {}
    for k, n in zip(keys, _Z_NAMES, strict=True):
        d = prior.linear_priors[n](s.nonlinear)  # elementwise in the draws
        z[n] = Q(d.distribution.sample(k), d.unit)
    ti = _ti_from_z(z)
    conv = campbell_from_thiele_innes(
        A=ti["ti_A"], B=ti["ti_B"], F=ti["ti_F"], G=ti["ti_G"]
    )
    p_ratio = np.asarray(s["period"].ustrip("yr"))  # period_ref = 1 yr
    sigma_a = 1.0 * p_ratio ** (2 / 3) * 10.0  # mas
    a0 = np.asarray(conv["semi_major_axis"].ustrip("mas")) / sigma_a
    cos_i = np.asarray(conv["cos_i"])
    w = np.asarray(conv["arg_peri"].ustrip("rad"))
    om = np.asarray(conv["lon_asc_node"].ustrip("rad"))
    alpha = 1e-3
    assert stats.kstest(a0, stats.halfnorm.cdf).pvalue > alpha
    assert stats.kstest(cos_i, stats.uniform(-1, 2).cdf).pvalue > alpha
    # omega and Omega uniform: Omega +- omega (the phases of z+-, unchanged by the
    # (omega + pi, Omega + pi) mirror the conversion picks from) uniform mod 2 pi.
    for phase in (om + w, om - w):
        u = np.mod(phase, 2 * np.pi)
        assert stats.kstest(u, stats.uniform(0, 2 * np.pi).cdf).pvalue > alpha


def _panels(n, edges):
    t, w = np.polynomial.legendre.leggauss(n)
    e = np.asarray(edges)
    a, b = e[:-1, None], e[1:, None]
    return (a + (b - a) * (t + 1) / 2).ravel(), ((b - a) / 2 * w).ravel()


@pytest.mark.parametrize("case", ["weak", "strong", "face_on", "sub_orbit"])
def test_evidence_averaged_over_mixture_is_ti_exact(case):
    """ln E_{U,V}[Z_aug(U, V)] = ThieleInnesAstrometry's exact ln Z (spec).

    A dense product rule: Gauss-Legendre panels in U graded towards both ends, and
    in x with V = sin^2 x (Beta(1/2, 1/2) is uniform in x). Measured within 5e-7 of
    the exact quadrature and unchanged at twice the nodes.
    """
    data = _data(*CASES[case])
    want = _model().log_prob(NL, data, linear_priors=PRIORS)

    @jax.jit
    @jax.vmap
    def lp(u, v):
        return _aug_model().log_prob(
            _aug_nl(u, v), data, linear_priors={**OTHER, **Z_PRIORS}
        )

    u_edges = np.concatenate(
        [[0.0], np.geomspace(1e-3, 0.5, 6), 1 - np.geomspace(0.5, 1e-4, 6)[1:], [1.0]]
    )
    u, wu = _panels(16, u_edges)
    x, wx = _panels(16, np.linspace(0.0, np.pi / 2, 9))
    U, X = (g.ravel() for g in np.meshgrid(u, x, indexing="ij"))
    ln_w = (np.log(wu)[:, None] + np.log(wx * 2 / np.pi)[None, :]).ravel()
    got = logsumexp(lp(jnp.asarray(U), jnp.asarray(np.sin(X) ** 2)) + ln_w)
    assert float(got) == pytest.approx(float(want), abs=1e-5)


class TestConversion:
    nl: ClassVar = {
        "period": Q(jnp.array([300.0, 280.0]), "day"),
        "eccentricity": jnp.array([0.3, 0.2]),
        "phase_peri": jnp.array([0.2, 0.6]),
        "ti_u_mixture": jnp.array([0.5, 0.9]),
        "ti_w_mixture": jnp.array([0.3, 0.6]),
    }
    shared: ClassVar = {
        "ra0": Q(jnp.array([0.0, 0.1]), "mas"),
        "dec0": Q(jnp.array([0.0, -0.1]), "mas"),
        "pmra": Q(jnp.array([1.0, 2.0]), "mas/yr"),
        "pmdec": Q(jnp.array([-1.0, 0.5]), "mas/yr"),
        "parallax": Q(jnp.array([10.0, 9.0]), "mas"),
    }
    z: ClassVar = {
        "ti_z_plus_real": Q(jnp.array([0.8, -0.2]), "mas"),
        "ti_z_plus_imag": Q(jnp.array([0.3, 0.5]), "mas"),
        "ti_z_minus_real": Q(jnp.array([-0.1, 0.05]), "mas"),
        "ti_z_minus_imag": Q(jnp.array([0.2, -0.3]), "mas"),
    }

    def test_to_ti_is_the_linear_map_and_drops_the_mixture(self):
        nl, lin = convert_parameterization(
            self.nl,
            {**self.shared, **self.z},
            source=AUG,
            target=ThieleInnesAstrometry(),
        )
        assert set(nl) == {"period", "eccentricity", "phase_peri"}
        assert set(lin) == {*self.shared, *TI}
        z = jnp.stack([self.z[n].ustrip("mas") for n in _Z_NAMES])
        t = jnp.stack([lin[n].ustrip("mas") for n in TI])
        assert np.allclose(_TI_TO_Z @ t, z, rtol=0, atol=1e-14)

    def test_round_trip_through_ti(self):
        """Aug -> TI -> z by the inverse map gives back the amplitudes."""
        _, lin = convert_parameterization(
            self.nl,
            {**self.shared, **self.z},
            source=AUG,
            target=ThieleInnesAstrometry(),
        )
        t = jnp.stack([lin[n].ustrip("mas") for n in TI])
        z = _TI_TO_Z @ t
        for i, n in enumerate(_Z_NAMES):
            assert np.allclose(z[i], self.z[n].ustrip("mas"), rtol=0, atol=1e-14)

    def test_to_standard_matches_spec_formulas(self):
        """a0 = |z+| + |z-|, cos i = (|z+| - |z-|) / a0, Omega +- omega = arg z+-."""
        nl, lin = convert_parameterization(
            self.nl,
            {**self.shared, **self.z},
            source=AUG,
            target=StandardAstrometry(),
        )
        zp = self.z["ti_z_plus_real"].ustrip("mas") + 1j * self.z[
            "ti_z_plus_imag"
        ].ustrip("mas")
        zm = self.z["ti_z_minus_real"].ustrip("mas") + 1j * self.z[
            "ti_z_minus_imag"
        ].ustrip("mas")
        a0 = np.abs(zp) + np.abs(zm)
        assert np.allclose(lin["semi_major_axis"].ustrip("mas"), a0, rtol=1e-12)
        assert np.allclose(
            nl["cos_i"], (np.abs(zp) - np.abs(zm)) / a0, rtol=0, atol=1e-12
        )
        w = np.asarray(nl["arg_peri"].ustrip("rad"))
        om = np.asarray(nl["lon_asc_node"].ustrip("rad"))
        # Up to the (omega + pi, Omega + pi) mirror, which leaves both sums fixed mod
        # 2 pi.
        assert np.allclose(np.exp(1j * (om + w)), zp / np.abs(zp), atol=1e-12)
        assert np.allclose(np.exp(1j * (om - w)), zm / np.abs(zm), atol=1e-12)
        # And the same as going through ThieleInnesAstrometry by hand.
        nl_ti, lin_ti = convert_parameterization(
            self.nl,
            {**self.shared, **self.z},
            source=AUG,
            target=ThieleInnesAstrometry(),
        )
        nl2, lin2 = convert_parameterization(
            nl_ti,
            lin_ti,
            source=ThieleInnesAstrometry(),
            target=StandardAstrometry(),
        )
        for d, d2 in ((nl, nl2), (lin, lin2)):
            for k, v in d2.items():
                assert d[k] is v or np.allclose(d[k].value, v.value, atol=1e-12)

    def test_samples_thiele_innes_to_campbell(self):
        s = Samples(
            nonlinear=dict(self.nl),
            linear={**self.shared, **self.z},
            model_type="AlongScanAstrometryModel",
        )
        got = s.thiele_innes_to_campbell()
        want_nl, want_lin = convert_parameterization(
            self.nl,
            {**self.shared, **self.z},
            source=AUG,
            target=StandardAstrometry(),
        )
        assert set(got.nonlinear) == set(want_nl)
        assert set(got.linear) == set(want_lin)
        assert np.allclose(
            got["semi_major_axis"].ustrip("mas"),
            want_lin["semi_major_axis"].ustrip("mas"),
            rtol=0,
            atol=1e-14,
        )

    def test_to_augmented_refuses(self):
        with pytest.raises(NotImplementedError, match="ti_u_mixture"):
            convert_parameterization(
                {k: v for k, v in self.nl.items() if "mixture" not in k},
                {**self.shared, **dict.fromkeys(TI, self.z[_Z_NAMES[0]])},
                source=ThieleInnesAstrometry(),
                target=AUG,
            )


class TestTransformations:
    data = _data(*CASES["strong"])

    def _lp(self, u, v, period=PERIOD):
        nl = {**_aug_nl(u, v), "period": Q(period, "day")}
        return _aug_model().log_prob(nl, self.data, linear_priors={**OTHER, **Z_PRIORS})

    def test_jit_vmap(self):
        u = jnp.array([0.2, 0.5, 0.9])
        v = jnp.array([0.1, 0.5, 0.95])
        p = jnp.array([300.0, 400.0, 500.0])
        batched = jax.jit(jax.vmap(self._lp))(u, v, p)
        eager = jnp.array([self._lp(*a) for a in zip(u, v, p, strict=True)])
        assert jnp.allclose(batched, eager, rtol=1e-12)
        assert bool(jnp.all(jnp.isfinite(batched)))

    def test_grad_matches_finite_difference(self):
        g = jax.jit(jax.grad(self._lp, argnums=(0, 1, 2)))(0.5, 0.3, 400.0)
        h = 1e-6
        fd = [
            (self._lp(0.5 + h, 0.3) - self._lp(0.5 - h, 0.3)) / (2 * h),
            (self._lp(0.5, 0.3 + h) - self._lp(0.5, 0.3 - h)) / (2 * h),
        ]
        assert float(g[0]) == pytest.approx(float(fd[0]), rel=1e-4)
        assert float(g[1]) == pytest.approx(float(fd[1]), rel=1e-4)
        assert bool(jnp.isfinite(g[2]))


class TestUnsupported:
    def test_periodogram_refuses(self):
        data = _data(*CASES["weak"])
        with pytest.raises(TypeError, match="nonlinear"):
            hp.periodogram(
                data,
                prior=AUG.default_prior(**SCALES),
                period_min=Q(20.0, "day"),
                period_max=Q(500.0, "day"),
            )

    def test_for_rv_and_astrometry_refuses(self):
        with pytest.raises(TypeError, match="thiele_innes_to_campbell"):
            JointModel.for_rv_and_astrometry({"rv": RVModel(), "astro": _aug_model()})

    def test_no_prior_correction(self):
        assert AUG.applies_linear_prior_correction is False
        assert AUG._required_marginalized() == ((), "")


class TestOrientationPrior:
    def test_invalid_value_raises(self):
        with pytest.raises(ValueError, match="orientation_prior"):
            ThieleInnesAstrometry(orientation_prior="isotropic")

    def test_old_keyword_raises(self):
        with pytest.raises(TypeError, match="apply_jacobian_correction"):
            ThieleInnesAstrometry(apply_jacobian_correction=False)  # ty: ignore

    def test_gaussian_matches_old_switch_off(self):
        """Pinned at 3297f02 with ``apply_jacobian_correction=False``."""
        priors = {**OTHER, **{n: dist.Normal(0.0, 2.0) for n in TI}}
        model = AlongScanAstrometryModel(
            parameterization=ThieleInnesAstrometry(orientation_prior="gaussian")
        )
        got = model.log_prob(NL, _data(*CASES["weak"]), linear_priors=priors)
        assert float(got) == pytest.approx(-116.23677760063535, rel=0, abs=1e-9)


def test_prior_library_holding_the_old_v_is_refused():
    """``ti_v_mixture`` once held V itself; a library with it must not be reused."""
    prior = AUG.default_prior(**SCALES)
    draws = prior.sample(10, key=jr.key(0), model=_aug_model())
    old = {k.replace("ti_w", "ti_v"): q for k, q in draws.nonlinear.items()}
    draws = dataclasses.replace(draws, nonlinear=old)
    with pytest.raises(ValueError, match=r"Missing: .*ti_w_mixture"):
        RejectionSampler(prior, _aug_model()).run_with_samples(
            _data(*CASES["weak"]), draws, key=jr.key(1)
        )
