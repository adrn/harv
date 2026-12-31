"""Tests for the along-scan reference point (spec §Reference point).

Covers ``AlongScanAstrometryData.reference`` / ``with_reference`` and the
shared-reference rules in ``SourceData`` and ``stack_datasets`` (not ``SystemData``).
"""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from unxt import Q, ustrip

import harv
from harv.data import AlongScanAstrometryData, SystemData, stack_datasets
from harv.data.helpers import _drop_source_metadata

MAS = np.radians(1 / 3.6e6)


def _project(ra, dec, ra0, dec0):
    """Gnomonic projection of (ra, dec) about (ra0, dec0), radians in, mas out."""
    c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    xi = np.cos(dec) * np.sin(ra - ra0) / c
    eta = (
        np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)
    ) / c
    return xi / MAS, eta / MAS


def _exact_al(ra, dec, pa_scan, ref):
    """Exact along-scan value and scan angle of a source, in the plane at ``ref``.

    ``pa_scan`` is the scan direction's position angle at the source itself. Its
    angle in the tangent plane is found by projecting the source and a point a
    tiny step north of it, so it does not rely on any convergence formula.
    """
    x, y = _project(ra, dec, *ref)
    xn, yn = _project(ra, dec + 1e-7, *ref)
    theta = pa_scan + np.arctan2(xn - x, yn - y)
    return x * np.sin(theta) + y * np.cos(theta), theta


def _data(al, theta, reference, n=None):
    n = len(al) if n is None else n
    return harv.AlongScanAstrometryData(
        time=Q(np.linspace(0.0, 1000.0, n), "day"),
        al_position=Q(al, "mas"),
        al_position_err=Q(np.ones(n), "mas"),
        scan_angle=Q(theta, "rad"),
        parallax_factor=np.zeros(n),
        reference=reference,
    )


def _simple(reference=None, n=3):
    return _data(np.zeros(n), np.zeros(n), reference, n)


@pytest.mark.parametrize("dec_deg", [0.0, 45.0, 75.0, -80.0])
def test_with_reference_matches_exact_projection(dec_deg):
    """Re-referencing reproduces exact positions and scan angles in the new plane.

    The two reference points are 20" apart (catalog positions 25 yr apart for a
    0.8"/yr star); sources are within 20" of the first. The spec bounds the error
    at about 1e-3 mas at 30" separation.
    """
    rng = np.random.default_rng(0)
    ref1 = (np.radians(40.0), np.radians(dec_deg))
    sep = ustrip("rad", Q(20.0, "arcsec"))
    ref2 = (ref1[0] + 0.6 * sep / np.cos(ref1[1]), ref1[1] + 0.8 * sep)
    off = ustrip("rad", Q(rng.uniform(-20, 20, (2, 50)), "arcsec"))
    ra, dec = ref1[0] + off[0] / np.cos(ref1[1]), ref1[1] + off[1]
    pa_scan = rng.uniform(0, 2 * np.pi, 50)

    al1, theta1 = _exact_al(ra, dec, pa_scan, ref1)
    al2, theta2 = _exact_al(ra, dec, pa_scan, ref2)
    data1 = _data(al1, theta1, (np.degrees(ref1[0]), np.degrees(ref1[1])))

    data2 = data1.with_reference(
        Q(np.degrees(ref2[0]), "deg"), Q(np.degrees(ref2[1]), "deg")
    )

    assert data2.reference == pytest.approx((np.degrees(ref2[0]), np.degrees(ref2[1])))
    np.testing.assert_allclose(ustrip("mas", data2.al_position), al2, atol=2e-3)
    dtheta = np.angle(np.exp(1j * (ustrip("rad", data2.scan_angle) - theta2)))
    np.testing.assert_allclose(dtheta, 0.0, atol=1e-7)


def test_with_reference_round_trip():
    data = _data(np.array([1.0, -2.0, 3.0]), np.array([0.1, 1.2, 2.3]), (120.0, 65.0))
    back = data.with_reference(120.002, 65.003).with_reference(120.0, 65.0)
    assert back.reference == (120.0, 65.0)
    np.testing.assert_allclose(
        back.al_position.value, data.al_position.value, atol=1e-6
    )
    np.testing.assert_allclose(back.scan_angle.value, data.scan_angle.value, atol=1e-12)


def test_with_reference_to_the_same_point_changes_nothing():
    """Regression: an identical point used to rotate scan angles by 180 degrees."""
    data = _data(np.array([1.0, -2.0, 3.0]), np.array([0.1, 1.2, 2.3]), (120.0, 65.0))
    same = data.with_reference(120.0, 65.0)
    np.testing.assert_array_equal(same.scan_angle.value, data.scan_angle.value)
    np.testing.assert_array_equal(same.al_position.value, data.al_position.value)


def test_with_reference_to_the_same_point_in_radians_changes_nothing():
    """Regression: degrees that differ but give identical radians also flipped."""
    data = _data(np.array([1.0, -2.0, 3.0]), np.array([0.1, 1.2, 2.3]), (120.0, 65.0))
    assert np.radians(119.99999999999999) == np.radians(120.0)
    same = data.with_reference(119.99999999999999, 65.0)
    np.testing.assert_array_equal(same.scan_angle.value, data.scan_angle.value)
    np.testing.assert_array_equal(same.al_position.value, data.al_position.value)
    assert same.reference == (119.99999999999999, 65.0)


def test_with_reference_requires_a_reference():
    with pytest.raises(ValueError, match="reference"):
        _simple(None).with_reference(10.0, 20.0)


def test_reference_accepts_quantities_and_floats():
    a = _simple((Q(0.5, "rad"), Q(-30.0, "deg")))
    b = _simple((np.degrees(0.5), -30.0))
    assert a.reference == pytest.approx(b.reference)
    assert all(type(v) is float for v in a.reference)
    assert _simple().reference is None


def test_reference_survives_slicing():
    assert _simple((1.0, 2.0))[:2].reference == (1.0, 2.0)


def test_source_data_requires_one_reference():
    harv.SourceData(a=_simple((1.0, 2.0)), b=_simple((1.0, 2.0)))
    harv.SourceData(a=_simple(), b=_simple())
    with pytest.raises(ValueError, match="reference"):
        harv.SourceData(a=_simple((1.0, 2.0)), b=_simple((1.0, 2.1)))
    with pytest.raises(ValueError, match="reference"):
        harv.SourceData(a=_simple((1.0, 2.0)), b=_simple(None))


def test_system_data_allows_one_reference_per_body():
    data = SystemData(a=_simple((1.0, 2.0)), b=_simple((1.0, 2.1)))
    assert data["b"].reference == (1.0, 2.1)


def test_source_data_allows_rv_alongside_referenced_astrometry():
    rv = harv.RVData(
        time=Q([0.0, 1.0], "day"),
        rv=Q([0.0, 1.0], "km/s"),
        rv_err=Q([1.0, 1.0], "km/s"),
    )
    harv.SourceData(gaia=_simple((1.0, 2.0)), keck=rv)


def test_stack_datasets_passes_reference_through():
    stacked = stack_datasets({"a": _simple((1.0, 2.0)), "b": _simple((1.0, 2.0))})
    assert stacked.reference == (1.0, 2.0)
    assert stacked.n_obs == 6
    with pytest.raises(ValueError, match="reference"):
        stack_datasets({"a": _simple((1.0, 2.0)), "b": _simple((3.0, 2.0))})


def test_with_reference_refuses_perspective_corrected_data():
    """The shift would miss the correction's scaling (0.8 mas here)."""
    data = AlongScanAstrometryData(
        time=Q([0.0, 9000.0], "day"),
        al_position=Q([10.0, 5000.0], "mas"),
        al_position_err=Q([0.1, 0.1], "mas"),
        scan_angle=Q([0.0, 1.0], "rad"),
        parallax_factor=jnp.zeros(2),
        reference=(10.0, 0.0),
        time_ref=Q(0.0, "day"),
    )
    corrected = data.with_perspective_correction(
        radial_velocity=Q(-110.0, "km/s"), parallax=Q(547.0, "mas")
    )
    with pytest.raises(ValueError, match="before with_perspective_correction"):
        corrected.with_reference(10.0, 1.0 / 3600)


@pytest.mark.parametrize("epoch", [None, 2457000.0])
def test_drop_source_metadata(epoch):
    """Two sources become equal but for their arrays, inside containers too."""

    def data(ra, epoch):
        d = _data(np.full(3, ra), np.zeros(3), (ra, 0.0))
        return dataclasses.replace(d, perspective_epoch=epoch)

    def binary(ra, epoch):
        return SystemData(a=data(ra, epoch), b=data(ra + 1.0, epoch))

    other_epoch = None if epoch is None else epoch + 500.0
    for make in (data, binary):
        one, two = make(10.0, epoch), make(20.0, other_epoch)
        assert jax.tree.structure(one) != jax.tree.structure(two)
        stripped = _drop_source_metadata(one)
        assert type(stripped) is type(one)
        assert jax.tree.structure(stripped) == jax.tree.structure(
            _drop_source_metadata(two)
        )
        # The arrays pass through, traced ones included.
        for got in (stripped, jax.jit(_drop_source_metadata)(one)):
            for x, y in zip(jax.tree.leaves(got), jax.tree.leaves(one), strict=True):
                np.testing.assert_array_equal(x, y)

    d = _drop_source_metadata(data(10.0, epoch))
    assert d.reference is None
    # Whether the data were corrected still shows (PerspectiveAcceleration asks).
    assert (d.perspective_epoch is None) == (epoch is None)


def test_drop_source_metadata_passes_other_data_through(rv_data):
    assert eqx.tree_equal(_drop_source_metadata(rv_data), rv_data)
