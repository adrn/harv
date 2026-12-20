"""PerspectiveAcceleration (spec §`PerspectiveAcceleration`)."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from unxt import Q, ustrip

import harv
from harv.models.extensions import Jitter, PerspectiveAcceleration
from harv.models.parameterizations import FourierGaiaAstrometry

LINEAR = ("ra0", "dec0", "pmra", "pmdec", "parallax")
PRIORS = {name: dist.Normal(0.0, 1e4) for name in LINEAR}


def _data(n=40):
    """A 5-parameter source with 0.1 mas noise (2000 mas/yr, 300 mas parallax)."""
    rng = np.random.default_rng(1)
    day = np.sort(rng.uniform(0.0, 2000.0, n))
    theta, pf = rng.uniform(0, 2 * np.pi, n), rng.uniform(-1, 1, n)
    dt = ustrip("yr", Q(day - 1000.0, "day"))
    y = (5 * np.sin(theta) - 3 * np.cos(theta) + 300 * pf
         + (1500 * np.sin(theta) + 1300 * np.cos(theta)) * dt)  # fmt: skip
    return harv.AlongScanAstrometryData(
        time=Q(day, "day"),
        al_position=Q(y + rng.normal(0.0, 0.1, n), "mas"),
        al_position_err=Q(np.full(n, 0.1), "mas"),
        scan_angle=Q(theta, "rad"),
        parallax_factor=jnp.asarray(pf),
        time_ref=Q(1000.0, "day"),
    )


def _model(*extensions: harv.models.extensions.AbstractExtension):
    return harv.AlongScanAstrometryModel(
        parameterization=FourierGaiaAstrometry(n_terms=0), extensions=extensions
    )


def test_extra_params():
    [p] = PerspectiveAcceleration().extra_params()
    assert (p.name, p.unit, p.linear) == ("mu_r", "1/yr", False)


def test_must_be_the_last_extension():
    _model(Jitter(), PerspectiveAcceleration())
    with pytest.raises(ValueError, match="last extension"):
        _model(PerspectiveAcceleration(), Jitter())


def test_refuses_data_already_corrected():
    data = _data().with_perspective_correction(Q(50.0, "km/s"), Q(100.0, "mas"))
    with pytest.raises(ValueError, match="with_perspective_correction"):
        _model(PerspectiveAcceleration()).log_prob(
            {"mu_r": jnp.asarray(1e-5)}, data, linear_priors=PRIORS
        )


def test_equals_the_fixed_correction_up_to_its_jacobian():
    """Fitting mu_r at a value is the fixed correction at that value: the data map
    y -> s y with s = 1 + mu_r dt, so the densities differ by sum(log s)."""
    data = _data()
    v_r, plx = Q(-80.0, "km/s"), Q(300.0, "mas")
    mu_r = float((v_r * plx.to("rad").value / Q(1.0, "AU")).to("1/yr").value)
    s = 1 + mu_r * np.asarray((data.time - data.time_ref).to("yr").value)

    fitted = _model(PerspectiveAcceleration()).log_prob(
        {"mu_r": jnp.asarray(mu_r)}, data, linear_priors=PRIORS
    )
    fixed = _model().log_prob(
        {}, data.with_perspective_correction(v_r, plx), linear_priors=PRIORS
    )
    # The marginal cancels chi2 terms of ~1.8e10 (one ulp = 2**-18 ~ 4e-6), so
    # platform-dependent summation order moves the result by a few ulps.
    assert float(fitted) == pytest.approx(float(fixed) + np.log(s).sum(), abs=1e-4)


def test_log_prob_under_jit_and_vmap():
    model, data = _model(PerspectiveAcceleration()), _data()

    @jax.jit
    @jax.vmap
    def lp(mu_r):
        return model.log_prob({"mu_r": mu_r}, data, linear_priors=PRIORS)

    out = lp(jnp.array([-1e-5, 0.0, 1e-5]))
    assert out.shape == (3,)
    assert jnp.all(jnp.isfinite(out))
