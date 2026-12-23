"""Tests for the ``harv.io`` data readers (spec §Serialization utilities)."""

from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from astropy.time import Time
from unxt import Q, ustrip

import harv
from harv.io import read_bhumi_astrometry, read_bhumi_rv, read_hipparcos_iad

DATA = Path(__file__).parents[1] / "data" / "hipparcos"
BHUMI = Path(__file__).parents[1] / "data" / "gaia" / "bhumi_1864590305599984768.h5"
J2010_JD, J2017_5_JD = 2455197.5, 2457936.875
J1991_25_JD = Time("J1991.25", scale="tt").jd
DAYS_PER_YR = ustrip("day", Q(1.0, "yr"))  # Julian year
RA_DEG, DEC_DEG = 86.82118050, -51.06671341


def _hip2_error_scale(f2, dof):
    """Michalik et al. (2014) eq. B.4: the Hip2 error scale from F2."""
    return (f2 * np.sqrt(2 / (9 * dof)) + 1 - 2 / (9 * dof)) ** 1.5


def _write_iad(path, records, *, isol_n=5, solution=None):
    """Write a Hip2-format IAD file.

    ``solution`` holds the catalog values (mas, mas/yr, mas/yr**2, mas/yr**3);
    ``records`` rows are ``(IORB, EPOCH, PARF, CPSI, SPSI, RES, SRES)``.
    """
    sol = {
        "Plx": 0.0, "pm_RA": 0.0, "pm_DE": 0.0,
        "dpmRA": 0.0, "dpmDE": 0.0, "ddpmRA": 0.0, "ddpmDE": 0.0,
        **(solution or {}),
    }  # fmt: skip
    cols = [
        "RAdeg",
        "DEdeg",
        "Plx",
        "pm_RA",
        "pm_DE",
        "e_RA",
        "e_DE",
        "e_Plx",
        "e_pmRA",
        "e_pmDE",
        "dpmRA",
        "dpmDE",
        "e_dpmRA",
        "e_dpmDE",
        "ddpmRA",
        "ddpmDE",
        "e_ddpmRA",
        "e_ddpmDE",
        "upsRA",
        "upsDE",
        "e_upsRA",
        "e_upsDE",
        "var",
    ]
    vals = dict.fromkeys(cols, 0.0) | {"RAdeg": RA_DEG, "DEdeg": DEC_DEG} | sol
    lines = [
        "# This file contains residual records, extracted from the Hipparcos 2",
        "# Intermediate Data",
        "# HIP    MCE    NRES NC isol_n SCE  F2     F1",
        f"# 27321  27251  {len(records)}  1  {isol_n}      0    -1.63  0",
        "# Hp      B-V    VarAnn NOB NR",
        f"# 3.9077  0.171  0      {sum(r[6] > 0 for r in records)} 0",
        "# " + "  ".join(cols),
        "# " + "  ".join(f"{vals[c]:.10f}" for c in cols),
        "# IORB  EPOCH    PARF    CPSI    SPSI     RES   SRES",
        *("  ".join(f"{v:.10f}" for v in row) for row in records),
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


def _scans(n=60, seed=0):
    rng = np.random.default_rng(seed)
    epoch = np.sort(rng.uniform(-1.4, 1.9, n))  # years from J1991.25
    psi = rng.uniform(0, 2 * np.pi, n)
    parf = rng.uniform(-1, 1, n)
    return epoch, psi, parf


def _hip_abscissa(epoch, psi, parf, *, plx, pmra, pmdec, ra=0.0, dec=0.0, g=(0, 0)):
    """Hipparcos-convention abscissa: cos(psi) * dalpha* + sin(psi) * ddelta."""
    dra = ra + pmra * epoch + g[0] * epoch**2 / 2
    ddec = dec + pmdec * epoch + g[1] * epoch**2 / 2
    return np.cos(psi) * dra + np.sin(psi) * ddec + plx * parf


def test_recovers_astrometry_with_harv_convention(tmp_path):
    """A 5-parameter fit with harv's model on the loaded data recovers the truth.

    The residuals are computed in Hipparcos' own convention against a catalog
    solution that is deliberately wrong, so this checks both the scan-angle
    conversion (theta = pi/2 - psi) and that the catalog solution is added back.
    """
    epoch, psi, parf = _scans()
    truth = {"plx": 20.0, "pmra": 10.0, "pmdec": -5.0}
    catalog = {"Plx": 19.0, "pm_RA": 11.0, "pm_DE": -4.5}
    res = _hip_abscissa(epoch, psi, parf, **truth) - _hip_abscissa(
        epoch, psi, parf, plx=19.0, pmra=11.0, pmdec=-4.5
    )
    sres = np.full_like(epoch, 0.5)
    rows = np.column_stack([np.arange(epoch.size), epoch, parf, np.cos(psi),
                            np.sin(psi), res, sres])  # fmt: skip
    path = _write_iad(tmp_path / "H027321.d", rows, solution=catalog)

    t_ref = Q(J1991_25_JD + DAYS_PER_YR, "day")  # J1992.25
    data = read_hipparcos_iad(path, time_ref=t_ref)

    theta = ustrip("rad", data.scan_angle)
    dt = ustrip("yr", data.time - data.time_ref)
    design = np.column_stack([np.sin(theta), np.cos(theta), np.sin(theta) * dt,
                              np.cos(theta) * dt, data.parallax_factor])  # fmt: skip
    coeffs, *_ = np.linalg.lstsq(design, ustrip("mas", data.al_position), rcond=None)
    ra0, dec0, pmra, pmdec, plx = coeffs
    # Positions at time_ref (one year after the catalog epoch) are pm * 1 yr.
    np.testing.assert_allclose(
        [ra0, dec0, pmra, pmdec, plx],
        [truth["pmra"], truth["pmdec"], truth["pmra"], truth["pmdec"], truth["plx"]],
        atol=1e-8,
    )


def test_reproduces_hd4747_catalog_solution():
    """Real file: a weighted 5-parameter fit returns the Hip2 catalog solution.

    The Nielsen et al. (2020) check, on HD 4747 (HIP 3850; the file comes from the
    2014 Hipparcos-2 Java tool). One record is marked rejected (``SRES < 0``) while
    the header says ``NOB = 95``, so the reader warns, but the 94 accepted records
    reproduce the catalog solution: the header's count is the one that is off.
    """
    with pytest.warns(UserWarning, match="NOB = 95"):
        data = read_hipparcos_iad(DATA / "H003850.d", time_ref=Q(J1991_25_JD, "day"))
    assert data.reference == (12.36015530, -23.21277398)
    assert data.time.shape == (94,)

    theta = ustrip("rad", data.scan_angle)
    dt = ustrip("yr", data.time - data.time_ref)
    w = 1 / ustrip("mas", data.al_position_err)
    design = np.column_stack([np.sin(theta), np.cos(theta), np.sin(theta) * dt,
                              np.cos(theta) * dt, data.parallax_factor])  # fmt: skip
    design = design * w[:, None]
    y = ustrip("mas", data.al_position) * w
    coeffs, *_ = np.linalg.lstsq(design, y, rcond=None)
    errors = np.sqrt(np.diag(np.linalg.inv(design.T @ design)))

    # Catalog: offsets 0 at J1991.25, pm (516.92, 120.05) mas/yr, plx 53.51 mas,
    # all printed to 0.01 mas; errors (0.39, 0.43, 0.55, 0.45, 0.53) mas.
    np.testing.assert_allclose(coeffs, [0.0, 0.0, 516.92, 120.05, 53.51], atol=0.01)
    # The reader applies the F2 error scale, so the errors match the catalog's.
    np.testing.assert_allclose(errors, [0.39, 0.43, 0.55, 0.45, 0.53], rtol=0.05)


def test_warns_when_records_do_not_match_nob(tmp_path):
    """Unflagged rejected records: more accepted rows than the header's NOB."""
    epoch, psi, parf = _scans(n=12)
    rows = np.column_stack([np.arange(12), epoch, parf, np.cos(psi), np.sin(psi),
                            np.zeros(12), np.full(12, 0.5)])  # fmt: skip
    path = _write_iad(tmp_path / "h.d", rows)
    text = path.read_text().replace("0      12 0", "0      11 0")
    path.write_text(text)
    with pytest.warns(UserWarning, match="NOB = 11"):
        read_hipparcos_iad(path)


def test_fields_units_and_reference(tmp_path):
    epoch, psi, parf = _scans(n=20)
    rows = np.column_stack([np.arange(20), epoch, parf, np.cos(psi), np.sin(psi),
                            np.zeros(20), np.full(20, 0.7)])  # fmt: skip
    data = read_hipparcos_iad(_write_iad(tmp_path / "h.d", rows))

    assert isinstance(data, harv.AlongScanAstrometryData)
    assert data.reference == (RA_DEG, DEC_DEG)
    np.testing.assert_allclose(
        ustrip("day", data.time), J1991_25_JD + epoch * DAYS_PER_YR
    )
    # SRES scaled by the header's F2 (-1.63), 20 records, 5 parameters.
    np.testing.assert_allclose(
        ustrip("mas", data.al_position_err), 0.7 * _hip2_error_scale(-1.63, 15)
    )
    np.testing.assert_allclose(data.parallax_factor, parf)
    theta = ustrip("rad", data.scan_angle)
    np.testing.assert_allclose(np.sin(theta), np.cos(psi), atol=1e-12)
    np.testing.assert_allclose(np.cos(theta), np.sin(psi), atol=1e-12)


def test_rounded_direction_cosines_add_no_residual(tmp_path):
    """Regression: 4-decimal CPSI/SPSI are normalized before adding back motion.

    With RES = 0 the data must equal the model the fit evaluates, which uses the
    normalized sin/cos of the scan angle.
    """
    epoch, psi, parf = _scans(n=30)
    cpsi, spsi = np.round(np.cos(psi), 4), np.round(np.sin(psi), 4)
    rows = np.column_stack([np.arange(30), epoch, parf, cpsi, spsi,
                            np.zeros(30), np.ones(30)])  # fmt: skip
    sol = {"pm_RA": 10_000.0, "pm_DE": -3_000.0}
    data = read_hipparcos_iad(_write_iad(tmp_path / "h.d", rows, solution=sol))

    theta = ustrip("rad", data.scan_angle)
    model = (np.sin(theta) * 10_000.0 - np.cos(theta) * 3_000.0) * epoch
    np.testing.assert_allclose(ustrip("mas", data.al_position), model, atol=1e-9)


@pytest.mark.parametrize("isol_n", [7, 9, 17])
def test_adds_back_acceleration_terms(tmp_path, isol_n):
    """7/9-parameter solutions: the catalog's acceleration (and jerk) are added back.

    ``isol_n`` is read modulo 10, so 17 is a 7-parameter solution.
    """
    epoch, psi, parf = _scans(n=30)
    sol = {"Plx": 5.0, "pm_RA": 3.0, "pm_DE": 2.0, "dpmRA": 4.0, "dpmDE": -6.0,
           "ddpmRA": 1.5, "ddpmDE": -2.5}  # fmt: skip
    rows = np.column_stack([np.arange(30), epoch, parf, np.cos(psi), np.sin(psi),
                            np.zeros(30), np.ones(30)])  # fmt: skip
    data = read_hipparcos_iad(_write_iad(tmp_path / "h.d", rows, isol_n=isol_n,
                                         solution=sol))  # fmt: skip

    jerk = isol_n % 10 == 9
    dra = 3.0 * epoch + 4.0 * epoch**2 / 2 + jerk * 1.5 * epoch**3 / 6
    ddec = 2.0 * epoch - 6.0 * epoch**2 / 2 - jerk * 2.5 * epoch**3 / 6
    expected = np.cos(psi) * dra + np.sin(psi) * ddec + 5.0 * parf
    np.testing.assert_allclose(ustrip("mas", data.al_position), expected, atol=1e-9)


def test_drops_rejected_records(tmp_path):
    epoch, psi, parf = _scans(n=12)
    sres = np.array([0.5, -0.5, 0.5, 0.0] + [0.5] * 8)
    rows = np.column_stack([np.arange(12), epoch, parf, np.cos(psi), np.sin(psi),
                            np.zeros(12), sres])  # fmt: skip
    data = read_hipparcos_iad(_write_iad(tmp_path / "h.d", rows))
    assert data.n_obs == 10
    np.testing.assert_allclose(
        ustrip("day", data.time), J1991_25_JD + epoch[sres > 0] * DAYS_PER_YR
    )


@pytest.mark.parametrize("isol_n", [1, 3, 15])
def test_unsupported_solution_type_raises(tmp_path, isol_n):
    epoch, psi, parf = _scans(n=8)
    rows = np.column_stack([np.arange(8), epoch, parf, np.cos(psi), np.sin(psi),
                            np.zeros(8), np.ones(8)])  # fmt: skip
    path = _write_iad(tmp_path / "h.d", rows, isol_n=isol_n)
    if isol_n % 10 == 5:
        assert read_hipparcos_iad(path).n_obs == 8
    else:
        with pytest.raises(ValueError, match="solution type"):
            read_hipparcos_iad(path)


def test_missing_header_or_records_raises(tmp_path):
    bad = tmp_path / "bad.d"
    bad.write_text("# nothing useful\n1 0.1 0.2 0.3 0.4 0.5 0.6\n")
    with pytest.raises(ValueError, match="isol_n"):
        read_hipparcos_iad(bad)

    epoch, psi, parf = _scans(n=2)
    rows = np.column_stack([np.arange(2), epoch, parf, np.cos(psi), np.sin(psi),
                            np.zeros(2), -np.ones(2)])  # fmt: skip
    with pytest.raises(ValueError, match="need more records"):
        read_hipparcos_iad(_write_iad(tmp_path / "h.d", rows))


def test_loaded_data_work_under_jit_and_vmap(tmp_path):
    """The reader's output is an ordinary dataset: log_prob jits and vmaps."""
    epoch, psi, parf = _scans(n=40)
    rows = np.column_stack([np.arange(40), epoch, parf, np.cos(psi), np.sin(psi),
                            np.zeros(40), np.ones(40)])  # fmt: skip
    data = read_hipparcos_iad(_write_iad(tmp_path / "h.d", rows))
    model = harv.AlongScanAstrometryModel()
    linear_priors = {
        name: dist.Normal(0.0, 1000.0)
        for name in ("ra0", "dec0", "pmra", "pmdec", "parallax", "semi_major_axis")
    }
    values = {
        "period": Q(1000.0, "day"), "eccentricity": 0.1, "phase_peri": 0.2,
        "arg_peri": Q(1.0, "rad"), "lon_asc_node": Q(2.0, "rad"), "cos_i": 0.3,
    }  # fmt: skip

    def f(v):
        return model.log_prob(v, data, linear_priors=linear_priors)

    lp = jax.jit(f)(values)
    assert jnp.isfinite(lp)
    batch = jax.tree.map(lambda x: jnp.stack([x, x]), values)
    lps = jax.vmap(f)(batch)
    np.testing.assert_allclose(lps, lp, rtol=1e-10)


def _bhumi_astrometry_columns(n=3):
    """Epoch astrometry for ``n`` transits, all CCDs used except SM."""
    used = np.ones((n, 10), dtype=bool)
    used[:, 0] = False
    return {
        "centroid_pos_al": np.ones((n, 10)),
        "centroid_pos_error_al": np.full((n, 10), 0.3),
        "scan_pos_angle": np.full((n, 10), 30.0),
        "obs_time_tcb": np.tile(np.arange(1, n + 1)[:, None], 10) * 86400 * 10**9,
        "used_by_agis_al": used,
        "obs_time_bary_corr": np.zeros(n),
        "parallax_factor_al": np.linspace(-0.5, 0.5, n),
        "ra0": np.full(n, 150.0),
        "dec0": np.full(n, -30.0),
    }


def _bhumi_rv_columns():
    return {
        "obs_time_rv": np.array([10.0, 20.0, 30.0]),
        "obs_time_bary_corr": np.full(3, 300 * 10**9),
        "radial_velocity": np.array([5.0, np.nan, 700.0]),
        "radial_velocity_error": np.array([1.0, np.nan, 2.0]),
        "rv_validity_flag": np.array([True, False, False]),
    }


def _write_bhumi(path, *, astrometry=None, rv=None):
    with h5py.File(path, "w") as f:
        f.create_group("gaia_source")
        for name, table in (("epoch_astrometry", astrometry), ("epoch_rv_single", rv)):
            for column, values in (table or {}).items():
                f[f"timeseries/{name}/{column}"] = values
    return path


def test_bhumi_astrometry_reproduces_catalog_solution():
    """Real file: the CCDs used and a 5-parameter fit match the Gaia catalog."""
    data = read_bhumi_astrometry(BHUMI)
    with h5py.File(BHUMI) as f:
        cat = {name: column[0] for name, column in f["gaia_source"].items()}
        table = f["timeseries/epoch_astrometry"]
        noise = table["agis_source_excess_noise"][0]
        err = table["centroid_pos_error_al"][:]
        used = table["used_by_agis_al"][:]
        ra0, dec0 = table["ra0"][0], table["dec0"][0]

    assert data.n_obs == cat["astrometric_matched_transits"] == 170
    assert data.reference == (ra0, dec0)
    # Every CCD that the catalog solution used, and no other, is in the errors.
    assert used.sum() == cat["astrometric_n_good_obs_al"] == 1498
    ivar = 1 / ustrip("mas", data.al_position_err) ** 2
    np.testing.assert_allclose(ivar.sum(), np.sum(1 / err[used] ** 2.0), rtol=1e-6)

    theta = ustrip("rad", data.scan_angle)
    dt = ustrip("yr", data.time - data.time_ref)
    w = 1 / np.hypot(ustrip("mas", data.al_position_err), noise)
    design = np.column_stack([np.sin(theta), np.cos(theta), np.sin(theta) * dt,
                              np.cos(theta) * dt, data.parallax_factor])  # fmt: skip
    design = design * w[:, None]
    y = ustrip("mas", data.al_position) * w
    coeffs, *_ = np.linalg.lstsq(design, y, rcond=None)
    errors = np.sqrt(np.diag(np.linalg.inv(design.T @ design)))
    for i, name in enumerate(("pmra", "pmdec", "parallax"), start=2):
        assert abs(coeffs[i] - cat[name]) < 3 * errors[i], name


def test_bhumi_astrometry_combines_ccds(tmp_path):
    """Inverse-variance means of the used AF CCDs; SM and unused CCDs are ignored."""
    cols = _bhumi_astrometry_columns(n=3)
    pos, err = cols["centroid_pos_al"], cols["centroid_pos_error_al"]
    used, t_ns = cols["used_by_agis_al"], cols["obs_time_tcb"]
    used[0] = False
    used[0, [0, 1, 2]] = True  # SM is flagged as used, but is never read
    pos[0, :4] = [1e6, 1.0, 4.0, 1e6]
    err[0, 1:3] = [0.1, 0.2]  # weights 100 and 25
    t_ns[0, 1:3] = [0, 10 * 86400 * 10**9]
    cols["obs_time_bary_corr"][0] = 86400e9
    used[1] = False  # this transit has no used CCD
    pos[2, 5] = np.nan  # flagged as used but without a position

    data = read_bhumi_astrometry(_write_bhumi(tmp_path / "s.h5", astrometry=cols))

    assert data.n_obs == 2
    np.testing.assert_allclose(ustrip("mas", data.al_position), [1.6, 1.0])
    np.testing.assert_allclose(
        ustrip("mas", data.al_position_err), [125**-0.5, 0.3 / 8**0.5]
    )
    np.testing.assert_allclose(
        ustrip("day", data.time) - J2010_JD, [3.0, 3.0], atol=1e-8
    )
    np.testing.assert_allclose(ustrip("deg", data.scan_angle), 30.0)
    np.testing.assert_allclose(data.parallax_factor, [-0.5, 0.5])
    assert data.reference == (150.0, -30.0)
    assert ustrip("day", data.time_ref) == J2017_5_JD


def test_bhumi_scan_angle_straddles_180_deg(tmp_path):
    cols = _bhumi_astrometry_columns(n=1)
    cols["scan_pos_angle"][0] = np.where(np.arange(10) % 2, 179.999, -179.999)
    data = read_bhumi_astrometry(_write_bhumi(tmp_path / "s.h5", astrometry=cols))
    np.testing.assert_allclose(np.cos(ustrip("rad", data.scan_angle)), -1.0)


def test_bhumi_ragged_column(tmp_path):
    """Bhumi stores a per-CCD column with a null row as ragged rows."""
    cols = _bhumi_astrometry_columns(n=3)
    ragged = np.empty(3, dtype=object)
    ragged[:] = [np.full(10, 2.0), np.array([]), np.full(10, 3.0)]
    path = _write_bhumi(tmp_path / "s.h5", astrometry=cols)
    with h5py.File(path, "a") as f:
        table = f["timeseries/epoch_astrometry"]
        del table["centroid_pos_al"]
        table.create_dataset(
            "centroid_pos_al", data=ragged, dtype=h5py.vlen_dtype(np.float64)
        )
    data = read_bhumi_astrometry(path)
    np.testing.assert_allclose(ustrip("mas", data.al_position), [2.0, 3.0])


@pytest.mark.parametrize("name", ["parallax_factor_al", "obs_time_bary_corr"])
def test_bhumi_drops_transits_with_null_scalars(tmp_path, name):
    cols = _bhumi_astrometry_columns(n=3)
    cols[name][1] = np.nan
    data = read_bhumi_astrometry(_write_bhumi(tmp_path / "s.h5", astrometry=cols))
    np.testing.assert_allclose(ustrip("day", data.time) - J2010_JD, [1, 3], atol=1e-8)


def test_bhumi_astrometry_raises_without_usable_data(tmp_path):
    cols = _bhumi_astrometry_columns()
    moved = cols | {"ra0": np.array([150.0, 150.0, 150.1])}
    with pytest.raises(ValueError, match="reference point"):
        read_bhumi_astrometry(_write_bhumi(tmp_path / "a.h5", astrometry=moved))
    unused = cols | {"used_by_agis_al": np.zeros((3, 10), dtype=bool)}
    with pytest.raises(ValueError, match="none of the 3 transits"):
        read_bhumi_astrometry(_write_bhumi(tmp_path / "b.h5", astrometry=unused))
    with pytest.raises(ValueError, match="no 'timeseries/epoch_astrometry' table"):
        read_bhumi_astrometry(_write_bhumi(tmp_path / "c.h5"))


def test_bhumi_rv_keeps_valid_velocities(tmp_path):
    path = _write_bhumi(tmp_path / "s.h5", rv=_bhumi_rv_columns())

    data = read_bhumi_rv(path)
    assert isinstance(data, harv.RVData)
    np.testing.assert_allclose(ustrip("km/s", data.rv), [5.0])
    np.testing.assert_allclose(ustrip("km/s", data.rv_err), [1.0])
    # obs_time_rv is already barycentric: obs_time_bary_corr is not added.
    np.testing.assert_allclose(
        ustrip("day", data.time) - J2010_JD, [10.0], atol=1e-8, rtol=0
    )
    assert ustrip("day", data.time_ref) == J2017_5_JD

    data = read_bhumi_rv(path, valid_only=False)
    np.testing.assert_allclose(ustrip("km/s", data.rv), [5.0, 700.0])


def test_bhumi_rv_raises_when_none_are_valid(tmp_path):
    """Real file: a faint star with 83 measured velocities, none marked as valid."""
    with pytest.raises(ValueError, match=r"83 have .* valid_only=False"):
        read_bhumi_rv(BHUMI)
    assert read_bhumi_rv(BHUMI, valid_only=False).n_obs == 83
    with pytest.raises(ValueError, match="no 'timeseries/epoch_rv_single' table"):
        read_bhumi_rv(_write_bhumi(tmp_path / "s.h5"))


def test_bhumi_data_share_time_ref_and_work_under_jit_and_vmap():
    astro = read_bhumi_astrometry(BHUMI)
    source = harv.SourceData(rv=read_bhumi_rv(BHUMI, valid_only=False), astro=astro)
    assert ustrip("day", source.time_ref) == J2017_5_JD
    assert read_bhumi_astrometry(BHUMI, time_ref=Q(1.0, "day")).time_ref == Q(1, "day")

    model = harv.AlongScanAstrometryModel()
    linear_priors = {
        name: dist.Normal(0.0, 1000.0)
        for name in ("ra0", "dec0", "pmra", "pmdec", "parallax", "semi_major_axis")
    }
    values = {
        "period": Q(1000.0, "day"), "eccentricity": 0.1, "phase_peri": 0.2,
        "arg_peri": Q(1.0, "rad"), "lon_asc_node": Q(2.0, "rad"), "cos_i": 0.3,
    }  # fmt: skip

    def f(v):
        return model.log_prob(v, astro, linear_priors=linear_priors)

    lp = jax.jit(f)(values)
    assert jnp.isfinite(lp)
    batch = jax.tree.map(lambda x: jnp.stack([x, x]), values)
    np.testing.assert_allclose(jax.vmap(f)(batch), lp, rtol=1e-10)
