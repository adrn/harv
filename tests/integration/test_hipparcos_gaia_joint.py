"""Joint Hipparcos + Gaia epoch astrometry (spec §Joint Hipparcos + Gaia epoch fits).

Exercises the documented recipe end to end: a Hipparcos dataset measured from its
own catalog position is moved onto the Gaia reference point with
``with_reference``, both go into one ``SourceData``, and a ``JointModel`` that
shares the orbit and every linear parameter recovers the truth.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from astropy.time import Time
from unxt import Q

import harv

ORBIT = ("period", "eccentricity", "phase_peri", "arg_peri", "lon_asc_node", "cos_i")
LINEAR = ("ra0", "dec0", "pmra", "pmdec", "parallax", "semi_major_axis")
GAIA_REF = (150.0, 70.0)  # degrees; high declination makes the frame rotation matter
HIP_REF = (150.004, 70.002)  # Hipparcos catalog position, ~14" away
T_REF = Q(Time("J2000").jd, "day")

TRUTH_NL = {
    "period": Q(4000.0, "day"), "eccentricity": 0.3, "phase_peri": 0.1,
    "arg_peri": Q(1.0, "rad"), "lon_asc_node": Q(2.0, "rad"), "cos_i": 0.4,
}  # fmt: skip
TRUTH_LIN = {"ra0": 3.0, "dec0": -2.0, "pmra": 10.0, "pmdec": -5.0, "parallax": 20.0,
             "semi_major_axis": 5.0}  # fmt: skip


def _noiseless(t_start, t_end, n, seed, err_mas):
    """Along-scan data on GAIA_REF whose values are exactly the model's prediction."""
    rng = np.random.default_rng(seed)
    data = harv.AlongScanAstrometryData(
        time=Q(np.sort(rng.uniform(t_start, t_end, n)), "day"),
        al_position=Q(np.zeros(n), "mas"),
        al_position_err=Q(np.full(n, err_mas), "mas"),
        scan_angle=Q(rng.uniform(0, 2 * np.pi, n), "rad"),
        parallax_factor=jnp.asarray(rng.uniform(-1, 1, n)),
        time_ref=T_REF,
        reference=GAIA_REF,
    )
    linear = {k: jnp.asarray(v) for k, v in TRUTH_LIN.items()}
    y = harv.AlongScanAstrometryModel().predict(TRUTH_NL, linear, data)
    return dataclasses.replace(data, al_position=Q(y, "mas"))


@pytest.fixture(scope="module")
def joint():
    gaia = _noiseless(2456900, 2458800, 60, seed=2, err_mas=1e-5)
    # As read_hipparcos_iad would return it: measured from the Hipparcos position.
    hip_as_read = _noiseless(2447900, 2449050, 40, seed=1, err_mas=1e-4).with_reference(
        *HIP_REF
    )
    data = harv.SourceData(hip=hip_as_read.with_reference(*GAIA_REF), gaia=gaia)
    model = harv.JointModel(
        components={
            "hip": harv.AlongScanAstrometryModel(),
            "gaia": harv.AlongScanAstrometryModel(),
        },
        shared_params=ORBIT,
        shared_linear_params=LINEAR,
    )
    priors = {name: dist.Normal(0.0, 1000.0) for name in LINEAR}
    return model, data, priors


def test_recipe_recovers_shared_linear_parameters(joint):
    model, data, priors = joint
    out = model.sample_conditional_linear(
        TRUTH_NL, data, key=jax.random.key(0), linear_priors=priors
    )
    recovered = {name: float(out[name]) for name in LINEAR}
    # The data are noiseless with tiny errors, so the conditional draw sits on the
    # truth; what remains is the round trip through HIP_REF (spec: ~1e-3 mas).
    for name, value in TRUTH_LIN.items():
        assert recovered[name] == pytest.approx(value, abs=1e-3), name


def test_log_prob_prefers_truth_and_jits(joint):
    model, data, priors = joint

    @jax.jit
    def lp(values):
        return model.log_prob(values, data, linear_priors=priors)

    wrong = {**TRUTH_NL, "period": Q(3000.0, "day")}
    assert jnp.isfinite(lp(TRUTH_NL))
    assert lp(TRUTH_NL) > lp(wrong) + 1e3


def test_source_data_refuses_unaligned_references(joint):
    _, data, _ = joint
    hip_as_read = data["hip"].with_reference(*HIP_REF)
    with pytest.raises(ValueError, match="reference"):
        harv.SourceData(hip=hip_as_read, gaia=data["gaia"])


HIP_FRAME = harv.FrameOffset(epoch=Q(Time("J1991.25").jd, "day"))
FRAME = {"frame_ra": 0.5, "frame_dec": -0.3, "frame_pmra": 0.2, "frame_pmdec": -0.1}


def test_frame_offset_is_recovered_when_motion_is_shared():
    """Hipparcos in a frame offset from Gaia's: FrameOffset on the Hipparcos
    component absorbs it, and the shared parameters stay on the truth."""
    gaia = _noiseless(2456900, 2458800, 60, seed=2, err_mas=1e-5)
    hip = _noiseless(2447900, 2449050, 40, seed=1, err_mas=1e-4)
    cols = HIP_FRAME.modify_design_matrix(jnp.zeros((40, 0)), hip, {})
    offset = cols @ jnp.array(list(FRAME.values()))
    hip = dataclasses.replace(hip, al_position=hip.al_position + Q(offset, "mas"))

    model = harv.JointModel(
        components={
            "hip": harv.AlongScanAstrometryModel(extensions=(HIP_FRAME,)),
            "gaia": harv.AlongScanAstrometryModel(),
        },
        shared_params=ORBIT,
        shared_linear_params=LINEAR,
    )
    priors = {name: dist.Normal(0.0, 1000.0) for name in LINEAR}
    priors |= {f"hip.{name}": dist.Normal(0.0, 1.0) for name in FRAME}
    out = model.sample_conditional_linear(
        TRUTH_NL,
        harv.SourceData(hip=hip, gaia=gaia),
        key=jax.random.key(0),
        linear_priors=priors,
    )
    for name, value in TRUTH_LIN.items():
        assert float(out[name]) == pytest.approx(value, abs=1e-3), name
    for name, value in FRAME.items():
        assert float(out["hip"][name]) == pytest.approx(value, abs=1e-3), name
