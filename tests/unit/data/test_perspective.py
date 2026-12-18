"""with_perspective_correction (spec §Tangent-plane coordinates and perspective
acceleration).

The truth is a source in uniform 3-D motion, projected exactly (gnomonic) onto the
tangent plane at the reference point. After the correction, the along-scan data must
be the linear model to rounding error.
"""

import dataclasses

import astropy.units as apu
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.time import Time
from unxt import Q

import harv

MAS = (1 * apu.mas).to_value(apu.rad)
T_REF = Time("J2000").jd  # day


def _fast_star(v_r_kms, plx_mas=548.0):
    """Barnard's-star-like source at dec 70 deg: AL data over +-25 yr, no parallax."""
    a0, d0 = np.radians(30.0), np.radians(70.0)
    p = np.array([np.cos(d0) * np.cos(a0), np.cos(d0) * np.sin(a0), np.sin(d0)])
    e_a = np.array([-np.sin(a0), np.cos(a0), 0.0])
    e_d = np.cross(p, e_a)
    rng = np.random.default_rng(0)
    t_yr = np.sort(rng.uniform(-25, 25, 300))
    # Direction scaled by the parallax, so distance changes enter as v_r * plx.
    mu_r = (v_r_kms * apu.km / apu.s * plx_mas * apu.mas / apu.au).to_value(
        1 / apu.yr, equivalencies=apu.dimensionless_angles()
    )
    start = p + 2000 * MAS * e_a - 1500 * MAS * e_d  # offset from the reference
    # Transverse motion plus a line-of-sight part with r_hat . vel / |start| = mu_r,
    # so v_r is the true radial velocity at time_ref.
    r_hat = start / np.linalg.norm(start)
    vel = 10_000 * MAS * e_a + 5_000 * MAS * e_d
    vel = vel + (mu_r * np.linalg.norm(start) - r_hat @ vel) * r_hat
    r = start[None] + t_yr[:, None] * vel[None]
    xi, eta = (r @ e_a) / (r @ p) / MAS, (r @ e_d) / (r @ p) / MAS
    theta = rng.uniform(0, 2 * np.pi, t_yr.size)
    data = harv.AlongScanAstrometryData(
        time=Q(T_REF + (t_yr * apu.yr).to_value(apu.day), "day"),
        al_position=Q(xi * np.sin(theta) + eta * np.cos(theta), "mas"),
        al_position_err=Q(np.full(t_yr.size, 0.1), "mas"),
        scan_angle=Q(theta, "rad"),
        parallax_factor=jnp.zeros(t_yr.size),
        time_ref=Q(T_REF, "day"),
    )
    # The source's (ra0, dec0) and (pmra, pmdec) at time_ref, in the tangent plane.
    kw = {
        "offset": (Q(start @ e_a / MAS, "mas"), Q(start @ e_d / MAS, "mas")),
        "proper_motion": (Q(vel @ e_a / MAS, "mas/yr"), Q(vel @ e_d / MAS, "mas/yr")),
    }
    return data, t_yr, theta, kw


def _max_linear_residual(data, t_yr, theta):
    """Largest residual (mas) of a least-squares fit of the 4-parameter linear model."""
    s, c = np.sin(theta), np.cos(theta)
    X = np.stack([s, c, s * t_yr, c * t_yr], axis=-1)
    y = np.asarray(data.al_position.value)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(np.abs(y - X @ coef).max())


@pytest.mark.parametrize("v_r", [-110.0, 60.0])
def test_correction_makes_uniform_3d_motion_exactly_linear(v_r):
    data, t_yr, theta, kw = _fast_star(v_r)
    fixed = data.with_perspective_correction(Q(v_r, "km/s"), Q(548.0, "mas"), **kw)
    assert _max_linear_residual(fixed, t_yr, theta) < 1e-6
    assert _max_linear_residual(data, t_yr, theta) > 10.0  # uncorrected


def test_offset_source_needs_its_offset_even_at_zero_radial_velocity():
    """Away from the reference point, transverse motion changes the projection's
    denominator too: without offset and proper_motion a residual remains."""
    data, t_yr, theta, kw = _fast_star(0.0)
    plain = data.with_perspective_correction(Q(0.0, "km/s"), Q(548.0, "mas"))
    exact = data.with_perspective_correction(Q(0.0, "km/s"), Q(548.0, "mas"), **kw)
    assert _max_linear_residual(plain, t_yr, theta) > 1e-3
    assert _max_linear_residual(exact, t_yr, theta) < 1e-6
    with pytest.raises(ValueError, match="proper_motion"):
        data.with_perspective_correction(
            Q(0.0, "km/s"), Q(548.0, "mas"), offset=kw["offset"]
        )


def test_errors_are_scaled_like_the_positions():
    data, _, _, _ = _fast_star(-110.0)
    fixed = data.with_perspective_correction(Q(-110.0, "km/s"), Q(548.0, "mas"))
    ratio = fixed.al_position_err.value / data.al_position_err.value
    assert jnp.allclose(fixed.al_position.value, data.al_position.value * ratio)
    assert not jnp.allclose(ratio, 1.0)
    with pytest.raises(ValueError, match="already corrected"):
        fixed.with_perspective_correction(Q(-110.0, "km/s"), Q(548.0, "mas"))


def test_containers_refuse_different_correction_epochs():
    data, _, _, _ = _fast_star(-110.0)
    a = data.with_perspective_correction(Q(-110.0, "km/s"), Q(548.0, "mas"))
    b = dataclasses.replace(data, time_ref=Q(T_REF + 100.0, "day"))
    b = b.with_perspective_correction(Q(-110.0, "km/s"), Q(548.0, "mas"))
    assert a.perspective_epoch == T_REF
    with pytest.raises(ValueError, match="perspective_epoch"):
        harv.SourceData(a=a, b=b)
    harv.SourceData(a=a, b=a)  # one epoch: fine
