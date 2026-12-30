"""Samples of models with extra companions (docs/spec.md §`Samples`)."""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest
from unxt import Q

from harv.kepler.orbits import thiele_innes_from_campbell
from harv.models.parameterizations import (
    StandardRV,
    ThieleInnesRV,
)
from harv.samplers import Samples

N = 5
M1 = Q(1.75, "Msun")
DERIVED = ("log10_period", "time_peri", "inclination", "semi_major_axis_AU")


def _orbit(seed):
    """One orbit's Campbell elements: the truth every other form must reproduce."""
    rng = np.random.default_rng(seed)
    nonlinear = {
        "period": Q(jnp.asarray(rng.uniform(100, 9000, N)), "day"),
        "eccentricity": Q(jnp.asarray(rng.uniform(0, 0.6, N)), ""),
        "phase_peri": Q(jnp.asarray(rng.uniform(0, 1, N)), ""),
        "arg_peri": Q(jnp.asarray(rng.uniform(0, 3, N)), "rad"),
        "lon_asc_node": Q(jnp.asarray(rng.uniform(0, 3, N)), "rad"),
        "cos_i": Q(jnp.asarray(rng.uniform(-0.9, 0.9, N)), ""),
    }
    return nonlinear, Q(jnp.asarray(rng.uniform(0.5, 3, N)), "mas")


def _thiele_innes(nonlinear, size):
    names = ("arg_peri", "lon_asc_node", "cos_i")
    ti = thiele_innes_from_campbell(size, *(nonlinear[n] for n in names))
    linear = dict(zip(("ti_A", "ti_B", "ti_F", "ti_G"), ti, strict=True))
    return {k: v for k, v in nonlinear.items() if k not in names}, linear


def _augmented(nonlinear, size):
    nonlinear, ti = _thiele_innes(nonlinear, size)
    A, B, F, G = ti.values()
    half = Q(jnp.full(N, 0.5), "")
    return {**nonlinear, "ti_u_mixture": half, "ti_w_mixture": half}, {
        "ti_z_plus_real": (A + G) * 0.5,
        "ti_z_plus_imag": (B - F) * 0.5,
        "ti_z_minus_real": (A - G) * 0.5,
        "ti_z_minus_imag": (B + F) * 0.5,
    }


def _campbell(nonlinear, size):
    return nonlinear, {"semi_major_axis": size}


BACKGROUND = {
    **{n: Q(jnp.zeros(N), "mas") for n in ("ra0", "dec0")},
    **{n: Q(jnp.zeros(N), "mas/yr") for n in ("pmra", "pmdec")},
    "parallax": Q(jnp.full(N, 51.4), "mas"),
}
META = {"time_ref": 57000.0}


def _single(form, seed):
    nonlinear, linear = form(*_orbit(seed))
    return Samples(
        nonlinear=nonlinear,
        linear={**BACKGROUND, **linear},
        model_type="AlongScanAstrometryModel",
        metadata=META,
    )


def _multi(form, *names: str):
    """Orbit 0 is the model's own; companion ``names[i]`` is orbit ``i + 1``."""
    nonlinear, linear = form(*_orbit(0))
    nonlinear |= {
        "jitter": Q(jnp.full(N, 0.1), "mas"),
        "ln_interim_period_prior": Q(jnp.zeros(N), ""),
    }
    linear = {**BACKGROUND, **linear}
    ext = []
    for i, name in enumerate(names):
        nl, lin = form(*_orbit(i + 1))
        nonlinear |= {f"{k}_{name}": v for k, v in nl.items()}
        linear |= {f"{k}_{name}": v for k, v in lin.items()}
        ext += [f"{k}_{name}" for k in lin]
    return Samples(
        nonlinear=nonlinear,
        linear=linear,
        model_type="AlongScanAstrometryModel",
        metadata=META,
        linear_extension_names=tuple(ext),
        ln_likelihood=jnp.arange(N, dtype=float),
    )


def _same(a, b):
    a, b = (x.value if isinstance(x, Q) else x for x in (a, b))
    np.testing.assert_allclose(a, b, rtol=1e-9)


@pytest.mark.parametrize("form", [_thiele_innes, _augmented])
def test_companion_view_is_the_single_orbit_samples(form):
    samples = _multi(form, "b", "c2")
    assert samples.companion_names == ("b", "c2")
    for i, name in enumerate(samples.companion_names):
        view, want = samples.companion(name), _single(form, i + 1)
        assert set(view.nonlinear) == {*want.nonlinear, "jitter"}
        assert set(view.linear) == set(want.linear)
        for key in (*want.nonlinear, *want.linear):
            _same(view[key], want[key])
        assert view.companion_names == ()
        assert view.linear_extension_names == ()
        assert view.model_type == f"AlongScanAstrometryModel.{name}"
        _same(view.ln_likelihood, samples.ln_likelihood)
        assert view[:2].n_samples == 2


@pytest.mark.parametrize("form", [_thiele_innes, _augmented])
def test_derived_quantities_match_the_campbell_truth(form):
    """Every orbit, from its own amplitudes, against its Campbell elements."""
    samples = _multi(form, "b", "c2")
    for i, name in enumerate((None, "b", "c2")):
        truth = _single(_campbell, i)
        view = samples if name is None else samples.companion(name)
        suffix = "" if name is None else f"_{name}"
        for key in DERIVED:
            assert key + suffix in samples
            _same(samples[key + suffix], truth[key])
            _same(view[key], truth[key])
        _same(view.companion_mass(M1), truth.companion_mass(M1))
        converted = view.thiele_innes_to_campbell()
        _same(converted["cos_i"], truth["cos_i"])
        _same(converted["semi_major_axis"], truth["semi_major_axis"])
    assert "time_peri_b" in samples.median()


def test_campbell_model_with_a_thiele_innes_companion():
    nonlinear, linear = _thiele_innes(*_orbit(1))
    own = _single(_campbell, 0)
    samples = Samples(
        nonlinear={**own.nonlinear, **{f"{k}_b": v for k, v in nonlinear.items()}},
        linear={**own.linear, **{f"{k}_b": v for k, v in linear.items()}},
        model_type=own.model_type,
        metadata=META,
    )
    view = samples.companion("b")
    assert not {"cos_i", "arg_peri", "semi_major_axis"} & set(view.keys())
    _same(view["inclination"], _single(_campbell, 1)["inclination"])
    _same(samples["inclination"], own["inclination"])


def _rv_samples(prefix=""):
    K = jnp.linspace(4.0, 8.0, N)
    w = jnp.linspace(0.1, 6.0, N)
    orbits = {
        "": (45.0, 2 * K),
        "_c": (900.0, K),
    }
    nonlinear, linear = {}, {f"{prefix}v_sys": Q(jnp.zeros(N), "km/s")}
    for suffix, (period, amp) in orbits.items():
        nonlinear |= {
            f"period{suffix}": Q(jnp.full(N, period), "day"),
            f"eccentricity{suffix}": Q(jnp.full(N, 0.3), ""),
            f"phase_peri{suffix}": Q(jnp.full(N, 0.2), ""),
        }
        linear |= {
            f"{prefix}rv_kcosw{suffix}": Q(amp * jnp.cos(w), "km/s"),
            f"{prefix}rv_ksinw{suffix}": Q(amp * jnp.sin(w), "km/s"),
        }
    return Samples(nonlinear=nonlinear, linear=linear, model_type="RVModel")


def test_rv_companion_masses():
    samples = _rv_samples()
    for name, period, amp in ((None, 45.0, 2.0), ("c", 900.0, 1.0)):
        view = samples if name is None else samples.companion(name)
        standard = Samples(
            nonlinear={
                "period": Q(jnp.full(N, period), "day"),
                "eccentricity": Q(jnp.full(N, 0.3), ""),
            },
            linear={"rv_semiamp": Q(amp * jnp.linspace(4.0, 8.0, N), "km/s")},
            model_type="RVModel",
        )
        _same(view.binary_mass_function(), standard.binary_mass_function())
        _same(view.minimum_companion_mass(M1), standard.minimum_companion_mass(M1))
        converted = view.convert_parameterization(
            source=ThieleInnesRV(), target=StandardRV()
        )
        _same(converted["rv_semiamp"], standard["rv_semiamp"])
    _same(
        samples["binary_mass_function_c"],
        samples.companion("c").binary_mass_function(),
    )


def test_joint_samples_strip_the_suffix_after_the_component():
    """Shared orbit parameters, component-specific amplitudes."""
    joint, single = _rv_samples("rv."), _rv_samples().companion("c")
    assert joint.companion_names == ("c",)
    with pytest.raises(NotImplementedError, match="component"):
        joint.companion("c").binary_mass_function()
    assert "binary_mass_function_c" not in joint
    assert "time_peri_c" in joint
    for view in (
        joint.companion("c").component("rv"),
        joint.component("rv").companion("c"),
    ):
        _same(view.binary_mass_function(), single.binary_mass_function())


def test_unknown_names():
    samples = _multi(_thiele_innes, "b")
    with pytest.raises(KeyError, match="no companion named 'c'"):
        samples.companion("c")
    # Only derived keys take a suffix: the source has one parallax.
    for key in ("parallax_b", "time_peri_c", "weight_b"):
        assert key not in samples
        with pytest.raises(KeyError):
            samples[key]
    assert _single(_thiele_innes, 0).companion_names == ()


def test_stored_column_wins_over_a_derived_key():
    samples = _multi(_thiele_innes, "b")
    stored = Q(jnp.ones(N), "")
    samples = Samples(
        nonlinear={**samples.nonlinear, "time_peri_b": stored},
        linear=samples.linear,
        model_type=samples.model_type,
        metadata=META,
    )
    assert samples.keys().count("time_peri_b") == 1
    _same(samples["time_peri_b"], stored)


@pytest.mark.parametrize("prefix", ["", "astro."])
def test_stored_derived_columns_follow_their_own_orbit(prefix):
    """Stored derived columns are one orbit's: renamed for it, dropped otherwise."""
    stored = {
        f"{prefix}{n}{s}": Q(jnp.full(N, v), "")
        for n in (*DERIVED, "binary_mass_function")
        for s, v in (("", 1.0), ("_b", 2.0), ("_c", 3.0))
    }
    samples = _multi(_campbell, "b", "c")
    samples = dataclasses.replace(samples, nonlinear={**samples.nonlinear, **stored})
    b = samples.companion("b")
    for n in (*DERIVED, "binary_mass_function"):
        np.testing.assert_array_equal(b[prefix + n].value, 2.0)
        assert not {f"{prefix}{n}_b", f"{prefix}{n}_c"} & set(b.keys())
    # Only the model's own orbit has a stored inclination: b's is still derived.
    own = _multi(_campbell, "b")
    want = own["inclination_b"]
    own = dataclasses.replace(
        own, nonlinear={**own.nonlinear, "inclination": Q(jnp.zeros(N), "rad")}
    )
    np.testing.assert_allclose(own.companion("b")["inclination"].value, want.value)


def test_companions_survive_a_file(tmp_path):
    samples = _multi(_augmented, "b")
    samples.to_hdf5(tmp_path / "samples.h5")
    read = Samples.from_hdf5(tmp_path / "samples.h5")
    assert read.companion_names == ("b",)
    _same(read["inclination_b"], samples["inclination_b"])
    _same(read["time_peri_b"], samples["time_peri_b"])
