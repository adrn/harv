"""Several companions outside the plain fit (docs/spec.md §`KeplerianCompanion`).

Campbell companions, the RV / astrometry tie for each companion, the correlation
warning for joint models, the simulators, and the periodogram with a known orbit held
fixed.
"""

import warnings
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from jax.scipy.stats import multivariate_normal
from unxt import Q, ustrip

import harv
from harv import AlongScanAstrometryModel, JointModel, RVModel
from harv.data import SourceData
from harv.distributions import QuantityDistribution as QD
from harv.kepler.orbits import astrometric_orbit_at_times, rv_at_times
from harv.models import rv_semiamp_per_semi_major_axis
from harv.models.component import BLOCK_CORRELATION_WARNING
from harv.models.extensions import Jitter, KeplerianCompanion, MonomialTrend
from harv.models.parameterizations import (
    FourierRV,
    StandardGaiaAstrometry,
    StandardRV,
    ThieleInnesGaiaAstrometry,
    ThieleInnesRV,
)
from harv.periodogram import periodogram
from harv.samplers.numpyro import _warn_mixed_sign_inits
from harv.samplers.rejection import _warn_block_correlation
from harv.simulate import (
    simulate_gaia_epoch_astrometry,
    simulate_rv_multi_survey_data,
    simulate_rv_sb1_data,
)

PLX = 50.0  # mas
T0 = Q(0.0, "day")
# Two orbits seen by both instruments. Photocenter sizes in mas.
SKY = {
    "": {
        "period": Q(600.0, "day"), "eccentricity": 0.2, "time_peri": Q(120.0, "day"),
        "arg_peri": Q(1.0, "rad"), "lon_asc_node": Q(0.6, "rad"),
        "inclination": Q(1.1, "rad"), "semi_major_axis": Q(2.0, "mas"),
    },
    "b": {
        "period": Q(1700.0, "day"), "eccentricity": 0.1, "time_peri": Q(510.0, "day"),
        "arg_peri": Q(4.0, "rad"), "lon_asc_node": Q(0.5, "rad"),
        "inclination": Q(1.2, "rad"), "semi_major_axis": Q(5.0, "mas"),
    },
}  # fmt: skip


def _semiamp(orbit):
    """K of an unseen companion, straight from Kepler's laws."""
    a = ustrip("mas", orbit["semi_major_axis"]) / PLX  # AU
    speed = ustrip("km/s", 2 * np.pi * Q(1.0, "AU") / orbit["period"])
    sin_i = np.sin(ustrip("rad", orbit["inclination"]))
    return a * speed * sin_i / np.sqrt(1 - orbit["eccentricity"] ** 2)


def _rv_orbit(orbit):
    keys = ("period", "eccentricity", "time_peri", "arg_peri")
    return {k: orbit[k] for k in keys} | {"rv_semiamp": Q(_semiamp(orbit), "km/s")}


@pytest.fixture(scope="module")
def data():
    rv, _ = simulate_rv_sb1_data(
        seed=1, n_obs=25, baseline=Q(2500.0, "day"), v_sys=Q(3.0, "km/s"),
        rv_err=Q(0.05, "km/s"), time_ref=T0, companions={"b": _rv_orbit(SKY["b"])},
        **_rv_orbit(SKY[""]),
    )  # fmt: skip
    astro, _ = simulate_gaia_epoch_astrometry(
        seed=2, n_obs=60, baseline=Q(5.0, "yr"), parallax=Q(PLX, "mas"),
        mu_alpha=Q(4.0, "mas/yr"), mu_delta=Q(80.0, "mas/yr"),
        al_error=Q(0.1, "mas"), time_ref=T0, companions={"b": SKY["b"]}, **SKY[""],
    )  # fmt: skip
    return SourceData(rv=rv, astro=astro, time_ref=T0)


def _values():
    out = {"astro.parallax": jnp.asarray(PLX)}
    for name, o in SKY.items():
        s = f"_{name}" if name else ""
        out |= {
            f"period{s}": o["period"],
            f"eccentricity{s}": o["eccentricity"],
            f"phase_peri{s}": float((o["time_peri"] / o["period"]).value),
            f"arg_peri{s}": o["arg_peri"],
            f"lon_asc_node{s}": o["lon_asc_node"],
            f"cos_i{s}": float(np.cos(o["inclination"].value)),
        }
    return out


VALUES = _values()  # built once: it cannot run under a trace

PRIORS = {
    "astro.ra0": QD(dist.Normal(0.0, 1e3), "mas"),
    "astro.dec0": QD(dist.Normal(0.0, 1e3), "mas"),
    "astro.pmra": QD(dist.Normal(0.0, 1e3), "mas/yr"),
    "astro.pmdec": QD(dist.Normal(0.0, 1e3), "mas/yr"),
    "astro.parallax": QD(dist.Normal(PLX, 1.0), "mas"),
    "astro.semi_major_axis": QD(dist.Normal(0.0, 10.0), "mas"),
    "astro.semi_major_axis_b": QD(dist.Normal(0.0, 10.0), "mas"),
    "rv.v_sys": QD(dist.Normal(0.0, 10.0), "km/s"),
}


def _joint(rv_param=None, astro_param=None):
    rv = KeplerianCompanion(rv_param or StandardRV(), name="b")
    astro = KeplerianCompanion(astro_param or StandardGaiaAstrometry(), name="b")
    return JointModel.for_rv_and_gaia(
        components={
            "rv": RVModel(extensions=(rv,)),
            "astro": AlongScanAstrometryModel(extensions=(astro,)),
        }
    )


MARGINALIZED = (*(n for n in PRIORS if n != "astro.parallax"),)


class TestTies:
    def test_shares_and_ties_each_companion(self):
        model = _joint()
        orbit = ("period", "eccentricity", "phase_peri", "arg_peri")
        assert set(model.shared_params) == {*orbit, *(n + "_b" for n in orbit)}
        tie = model.default_linear_priors["rv.rv_semiamp_b"]
        assert tie.source == "astro.semi_major_axis_b"
        assert tie.requires == (
            "period_b", "eccentricity_b", "cos_i_b", "parallax",
        )  # fmt: skip

    def test_ratio_reads_the_companions_orbit(self):
        tie = _joint().default_linear_priors["rv.rv_semiamp_b"]
        values = VALUES | {"parallax": Q(PLX, "mas")}
        ratio = ustrip("km/(s mas)", tie.ratio(values))
        a_b = ustrip("mas", SKY["b"]["semi_major_axis"])
        assert ratio * a_b == pytest.approx(float(_semiamp(SKY["b"])), rel=1e-8)

    def test_log_prob_matches_an_independent_gaussian(self, data):
        """Columns of the marginal covariance built from the orbit functions."""
        rv, astro = data["rv"], data["astro"]
        n_rv, n_ast = rv.time.shape[0], astro.time.shape[0]
        psi = np.asarray(ustrip("rad", astro.scan_angle))
        t = np.asarray(ustrip("yr", astro.time - astro.time_ref))
        zero = np.zeros(n_rv)
        cols = [
            (zero, np.sin(psi), 1e3), (zero, np.cos(psi), 1e3),
            (zero, t * np.sin(psi), 1e3), (zero, t * np.cos(psi), 1e3),
            (np.ones(n_rv), np.zeros(n_ast), 10.0),
        ]  # fmt: skip
        for orbit in SKY.values():
            unit_orbit = orbit | {"semi_major_axis": Q(1.0, "mas")}
            rv_col = rv_at_times(rv.time, **_rv_orbit(unit_orbit), v_sys=Q(0.0, "km/s"))
            kw = dict(unit_orbit)
            ra, dec = astrometric_orbit_at_times(
                astro.time, cos_i=jnp.cos(kw.pop("inclination").value), **kw
            )
            sky = np.sin(psi) * ustrip("mas", ra) + np.cos(psi) * ustrip("mas", dec)
            cols.append((np.asarray(ustrip("km/s", rv_col)), np.asarray(sky), 10.0))
        X = np.stack([np.concatenate(c[:2]) for c in cols], axis=1)
        s = np.array([c[2] for c in cols])
        err = np.concatenate(
            [ustrip("km/s", rv.rv_err), ustrip("mas", astro.al_position_err)]
        )
        y = np.concatenate(
            [
                ustrip("km/s", rv.rv),
                ustrip("mas", astro.al_position)
                - PLX * np.asarray(astro.parallax_factor),
            ]
        )
        expected = multivariate_normal.logpdf(
            y, np.zeros_like(y), (X * s**2) @ X.T + np.diag(err**2)
        )
        got = _joint().log_prob(
            VALUES, data, linear_priors=PRIORS, marginalized_names=MARGINALIZED
        )
        # The parallax is sampled, so its own prior is not in log_prob.
        assert float(got) == pytest.approx(float(expected), abs=1e-3)

    def test_jit_and_vmap(self, data):
        model = _joint()

        def f(cos_i):
            return model.log_prob(
                VALUES | {"cos_i_b": cos_i}, data, linear_priors=PRIORS,
                marginalized_names=MARGINALIZED,
            )  # fmt: skip

        x = jnp.array([0.1, 0.36, 0.8])
        got = jax.jit(jax.vmap(f))(x)
        np.testing.assert_allclose(got, [f(v) for v in x], rtol=1e-9)
        assert len(set(np.asarray(got).tolist())) == 3

    def test_draws_keep_each_tie(self, data):
        tight = {
            k: QD(dist.Uniform(v.value * 0.9999, v.value * 1.0001), str(v.unit))
            if isinstance(v, Q) else dist.Uniform(v - 1e-4, v + 1e-4)
            for k, v in VALUES.items() if k != "astro.parallax"
        }  # fmt: skip
        nl = {k: v for k, v in tight.items() if not k.endswith("_b")}
        prior = harv.HarvPrior(
            nonlinear_priors=nl,
            linear_priors=PRIORS,
            extension_priors={k: v for k, v in tight.items() if k.endswith("_b")},
        )
        s = harv.RejectionSampler(prior, _joint(), batch_size=512).run(
            data, key=jax.random.key(0), n_prior_samples=2048
        )
        assert s.n_samples > 0
        astro = s.component("astro")
        np.testing.assert_allclose(astro["inclination_b"].value, 1.2, atol=1e-3)
        for sfx in ("", "_b"):
            orbit = {n: astro[n + sfx] for n in ("period", "eccentricity", "cos_i")}
            orbit["parallax"] = s["parallax"]
            c = jax.vmap(rv_semiamp_per_semi_major_axis)(orbit)
            np.testing.assert_allclose(
                ustrip("km/s", s["rv_semiamp" + sfx]),
                ustrip("km/s", c * s["semi_major_axis" + sfx]),
                rtol=1e-6,
            )
        a_b = ustrip("mas", s["semi_major_axis_b"])
        assert np.median(np.abs(a_b)) == pytest.approx(5.0, abs=0.3)

    def test_companion_in_one_kind_only_is_untied(self):
        model = JointModel.for_rv_and_gaia(
            components={
                "rv": RVModel(extensions=(KeplerianCompanion(StandardRV(), "b"),)),
                "astro": AlongScanAstrometryModel(),
            }
        )
        assert "period_b" not in model.shared_params
        assert set(model.default_linear_priors) == {"rv.rv_semiamp"}

    @pytest.mark.parametrize(
        "kw",
        [
            {"rv_param": ThieleInnesRV()},
            {"astro_param": ThieleInnesGaiaAstrometry()},
        ],
    )
    def test_needs_campbell_companions(self, kw):
        with pytest.raises(TypeError, match="must wrap StandardRV"):
            _joint(**kw)

    def test_explicit_shared_params_skip_the_companion_tie(self, data):
        """Thiele-Innes companions with one name: shared orbit, free amplitudes."""
        orbit = ("period", "eccentricity", "phase_peri", "arg_peri")
        rv, astro = ThieleInnesRV(), ThieleInnesGaiaAstrometry()
        model = JointModel.for_rv_and_gaia(
            components={
                "rv": RVModel(extensions=(KeplerianCompanion(rv, "b"),)),
                "astro": AlongScanAstrometryModel(
                    extensions=(KeplerianCompanion(astro, "b"),)
                ),
            },
            shared_params=(*orbit, *(n + "_b" for n in orbit[:3])),
        )
        assert set(model.default_linear_priors) == {"rv.rv_semiamp"}
        # The model's own tie cannot sit next to a corrected RV companion.
        with pytest.raises(NotImplementedError, match="KeplerianCompanion"):
            model.log_prob(VALUES, data, linear_priors=PRIORS)

    def test_user_shared_params_keep_the_tie(self):
        model = _joint()
        again = JointModel.for_rv_and_gaia(
            components=model.components, shared_params=model.shared_params
        )
        assert set(again.default_linear_priors) == set(model.default_linear_priors)


class TestSignTwins:
    """Every Campbell orbit has its own twins (K_b, arg_peri_b, ...)."""

    @staticmethod
    def _samples(k_b, a_b) -> harv.Samples:
        n = len(k_b)
        nl = {k.replace("astro.parallax", "parallax"): v for k, v in VALUES.items()}
        full = {
            k: Q(jnp.full(n, v.value), v.unit) if isinstance(v, Q)
            else Q(jnp.full(n, v), "")
            for k, v in nl.items() if k != "parallax"
        }  # fmt: skip
        return harv.Samples(
            nonlinear=full,
            linear={
                "rv_semiamp": Q(jnp.full(n, 1.0), "km/s"),
                "semi_major_axis": Q(jnp.full(n, 2.0), "mas"),
                "rv_semiamp_b": Q(jnp.asarray(k_b), "km/s"),
                "semi_major_axis_b": Q(jnp.asarray(a_b), "mas"),
            },
            model_type="JointModel",
            metadata={"time_ref": 0.0, "time_ref_unit": "day"},
        )

    @staticmethod
    def _signals(s, i) -> tuple:
        """RV and sky motion of companion b."""
        t = Q(jnp.linspace(0.0, 1700.0, 9), "day")
        o = {n: s[n + "_b"][i] for n in ("period", "eccentricity", "arg_peri")}
        o["time_peri"] = s["phase_peri_b"][i] * o["period"]
        rv = rv_at_times(t, **o, rv_semiamp=s["rv_semiamp_b"][i], v_sys=Q(0.0, "km/s"))
        ra, dec = astrometric_orbit_at_times(
            t, **o, cos_i=s["cos_i_b"][i].value, lon_asc_node=s["lon_asc_node_b"][i],
            semi_major_axis=s["semi_major_axis_b"][i],
        )  # fmt: skip
        return rv.value, ra.value, dec.value

    def test_wrap_angles_wraps_the_companion(self):
        s = self._samples([-3.0, 3.0, -3.0, 3.0], [5.0, -5.0, -5.0, 5.0])
        w = s.wrap_angles()
        assert (w["rv_semiamp_b"].value > 0).all()
        assert (w["semi_major_axis_b"].value > 0).all()
        np.testing.assert_array_equal(w["arg_peri"].value, s["arg_peri"].value)
        for i in range(4):
            np.testing.assert_allclose(
                np.stack(self._signals(w, i)), np.stack(self._signals(s, i)), atol=1e-9
            )

    def test_mirror_tries_every_combination(self):
        s = self._samples([3.0], [5.0])
        m = s.with_astrometric_mirror()
        assert m.n_samples == 4
        signs = {
            (float(a), float(b))
            for a, b in zip(m["rv_semiamp"].value, m["rv_semiamp_b"].value, strict=True)
        }
        assert signs == {(k, kb) for k in (1.0, -1.0) for kb in (3.0, -3.0)}
        sky = [np.stack(self._signals(m, i)[1:]) for i in range(4)]
        for x in sky[1:]:
            np.testing.assert_allclose(x, sky[0], atol=1e-9)

    def test_mixed_sign_inits_warn(self):
        s = self._samples([-3.0, 3.0], [5.0, 5.0])
        with pytest.warns(UserWarning, match="rv_semiamp_b"):
            _warn_mixed_sign_inits(s, [0, 1])


class TestJointCorrelation:
    @staticmethod
    def _model(shared_linear) -> tuple:
        ti = ThieleInnesGaiaAstrometry()

        def comp():
            return AlongScanAstrometryModel(
                parameterization=ti, extensions=(KeplerianCompanion(ti, name="b"),)
            )

        orbit = ("period", "eccentricity", "phase_peri")
        names = ("ti_A", "ti_B", "ti_F", "ti_G")
        return JointModel(
            components={"a": comp(), "c": comp()},
            shared_params=(*orbit, *(n + "_b" for n in orbit)),
            shared_linear_params=(
                "ra0", "dec0", "pmra", "pmdec", "parallax",
                *names, *(n + "_b" for n in names),
            ) if shared_linear else (),
        ), comp()  # fmt: skip

    @staticmethod
    def _split(d) -> SourceData:
        def take(ix):
            return harv.AlongScanAstrometryData(
                time=d.time[ix], al_position=d.al_position[ix],
                al_position_err=d.al_position_err[ix], scan_angle=d.scan_angle[ix],
                parallax_factor=d.parallax_factor[ix], time_ref=d.time_ref,
            )  # fmt: skip

        return SourceData(a=take(slice(0, None, 2)), c=take(slice(1, None, 2)))

    PRIORS: ClassVar = {
        **{n: QD(dist.Normal(0.0, 1e3), "mas") for n in ("ra0", "dec0")},
        **{n: QD(dist.Normal(0.0, 1e3), "mas/yr") for n in ("pmra", "pmdec")},
        "parallax": QD(dist.Normal(PLX, 1.0), "mas"),
        **{
            f"ti_{c}{s}": QD(dist.Normal(0.0, 10.0), "mas")
            for c in "ABFG" for s in ("", "_b")
        },
    }  # fmt: skip

    @pytest.mark.parametrize("period_b", [640.0, 1700.0])
    def test_shared_blocks_match_the_undivided_data(self, data, period_b):
        joint, single = self._model(shared_linear=True)
        values = {
            k: v for k, v in VALUES.items()
            if k.removesuffix("_b") in ("period", "eccentricity", "phase_peri")
        } | {"period_b": Q(period_b, "day")}  # fmt: skip
        rho = joint.corrected_block_correlation(
            values, self._split(data["astro"]), linear_priors=self.PRIORS
        )
        expected = single.corrected_block_correlation(
            values, data["astro"], linear_priors=self.PRIORS
        )
        assert float(rho) == pytest.approx(float(expected), abs=1e-6)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _warn_block_correlation(
                joint, {"period_b": jnp.array([period_b])},
                self._split(data["astro"]),
                lambda s: values | {"period_b": Q(s["period_b"], "day")},
                self.PRIORS, None,
            )  # fmt: skip
        assert bool(caught) == (float(expected) > BLOCK_CORRELATION_WARNING)

    def test_unshared_takes_the_largest_component(self, data):
        ti = ThieleInnesGaiaAstrometry()
        astro = AlongScanAstrometryModel(
            parameterization=ti, extensions=(KeplerianCompanion(ti, name="b"),)
        )
        orbit = ("period", "eccentricity", "phase_peri")
        joint = JointModel(
            components={"rv": RVModel(parameterization=ThieleInnesRV()), "a": astro},
            shared_params=orbit,
            shared_linear_params=(),
        )
        values = {k: v for k, v in VALUES.items() if k.removesuffix("_b") in orbit}
        rv_priors = {
            "rv.rv_kcosw": QD(dist.Normal(0.0, 10.0), "km/s"),
            "rv.rv_ksinw": QD(dist.Normal(0.0, 10.0), "km/s"),
            "rv.v_sys": QD(dist.Normal(0.0, 10.0), "km/s"),
        }
        nl = {k: v for k, v in values.items() if not k.endswith("_b")}
        nl |= {f"a.{k}": v for k, v in values.items() if k.endswith("_b")}
        rho = joint.corrected_block_correlation(
            nl,
            SourceData(rv=data["rv"], a=data["astro"]),
            linear_priors=rv_priors | {f"a.{n}": p for n, p in self.PRIORS.items()},
        )
        expected = astro.corrected_block_correlation(
            values, data["astro"], linear_priors=self.PRIORS
        )
        assert float(rho) == pytest.approx(float(expected), abs=1e-9)
        assert float(rho) > 0


class TestSimulators:
    def test_rv_adds_the_orbits(self):
        kw = {"seed": 3, "time_ref": T0, "v_sys": Q(1.0, "km/s"), **_rv_orbit(SKY[""])}
        b = _rv_orbit(SKY["b"])
        one, _ = simulate_rv_sb1_data(**kw)
        two, truth = simulate_rv_sb1_data(**kw, companions={"b": b})
        extra = rv_at_times(one.time, **b, v_sys=Q(0.0, "km/s"))
        np.testing.assert_allclose(
            ustrip("km/s", two.rv - one.rv), ustrip("km/s", extra), atol=1e-6
        )
        assert truth["period_b"] == b["period"]
        assert truth["rv_semiamp_b"] == b["rv_semiamp"]

    def test_multi_survey_adds_the_orbits_everywhere(self):
        kw = {"seed": 3, "time_ref": T0, "v_sys": Q(1.0, "km/s"), **_rv_orbit(SKY[""])}
        b = _rv_orbit(SKY["b"])
        inst = {"x": Q(0.0, "km/s"), "y": Q(2.0, "km/s")}
        one, _ = simulate_rv_multi_survey_data(inst, **kw)
        two, truth = simulate_rv_multi_survey_data(inst, **kw, companions={"b": b})
        for name in inst:
            extra = rv_at_times(one[name].time, **b, v_sys=Q(0.0, "km/s"))
            np.testing.assert_allclose(
                ustrip("km/s", two[name].rv - one[name].rv),
                ustrip("km/s", extra), atol=1e-6,
            )  # fmt: skip
        assert truth["eccentricity_b"] == b["eccentricity"]

    def test_astrometry_adds_the_orbits(self):
        kw = {"seed": 3, "time_ref": T0, **SKY[""]}
        one, _ = simulate_gaia_epoch_astrometry(**kw)
        two, truth = simulate_gaia_epoch_astrometry(**kw, companions={"b": SKY["b"]})
        orbit = dict(SKY["b"])
        ra, dec = astrometric_orbit_at_times(
            one.time, cos_i=jnp.cos(orbit.pop("inclination").value), **orbit
        )
        psi = one.scan_angle
        extra = jnp.sin(psi.value) * ra.value + jnp.cos(psi.value) * dec.value
        np.testing.assert_allclose(
            ustrip("mas", two.al_position - one.al_position), extra, atol=1e-6
        )
        assert truth["inclination_b"] == SKY["b"]["inclination"]

    def test_every_element_is_required(self):
        b = _rv_orbit(SKY["b"])
        del b["time_peri"]
        with pytest.raises(TypeError, match="time_peri"):
            simulate_rv_sb1_data(companions={"b": b})


class TestPeriodogram:
    B = KeplerianCompanion(StandardRV(), name="b")
    ORBIT_B: ClassVar = {
        "period_b": Q(1700.0, "day"), "eccentricity_b": 0.0,
        "phase_peri_b": 0.3, "arg_peri_b": Q(0.0, "rad"),
    }  # fmt: skip

    @staticmethod
    def _data() -> harv.RVData:
        """A weak 90 day orbit under a strong 1700 day one."""
        circ = {"eccentricity": 0.0, "arg_peri": Q(0.0, "rad")}
        d, _ = simulate_rv_sb1_data(
            seed=5, n_obs=40, baseline=Q(3000.0, "day"), v_sys=Q(0.0, "km/s"),
            rv_err=Q(0.3, "km/s"), time_ref=T0, period=Q(90.0, "day"),
            time_peri=T0, rv_semiamp=Q(1.0, "km/s"), **circ,
            companions={
                "b": {"period": Q(1700.0, "day"), "time_peri": Q(510.0, "day"),
                      "rv_semiamp": Q(20.0, "km/s"), **circ}
            },
        )  # fmt: skip
        # phase_peri_b counts from the data's reference epoch.
        return harv.RVData(time=d.time, rv=d.rv, rv_err=d.rv_err, time_ref=T0)

    @staticmethod
    def _prior(**extension: Any) -> harv.HarvPrior:
        p = FourierRV(n_terms=1).default_prior(
            period_min=Q(30.0, "day"), period_max=Q(3000.0, "day"),
            sigma_amp=Q(20.0, "km/s"), sigma_v0=Q(20.0, "km/s"),
        )  # fmt: skip
        return harv.HarvPrior(p.nonlinear_priors, p.linear_priors, extension)

    def _run(self, **kw: Any):
        return periodogram(
            self._data(),
            period_min=Q(30.0, "day"),
            period_max=Q(3000.0, "day"),
            n_terms=1,
            **kw,
        )

    @staticmethod
    def _best(result) -> float:
        return float(
            ustrip("day", result.period[jnp.argmax(result.delta_ln_likelihood)])
        )

    @pytest.mark.parametrize("profile", [False, True])
    def test_finds_the_next_companion(self, profile):
        k_b = {"rv_semiamp_b": QD(dist.Normal(0.0, 50.0), "km/s")}
        blind = self._run(prior=False if profile else self._prior())
        assert abs(self._best(blind) - 90.0) > 100
        known = self._run(
            prior=False if profile else self._prior(**k_b),
            extensions=(self.B,), fixed_params=self.ORBIT_B,
        )  # fmt: skip
        assert self._best(known) == pytest.approx(90.0, abs=2.0)

    def test_jitter(self):
        """A fixed jitter is the same as adding it to the errors."""
        d = self._data()
        err = jnp.sqrt(d.rv_err.value**2 + 2.0**2)
        inflated = harv.RVData(
            time=d.time, rv=d.rv, rv_err=Q(err, "km/s"), time_ref=d.time_ref
        )
        kw = {"prior": self._prior(), "period_min": Q(30.0, "day"),
              "period_max": Q(3000.0, "day"), "n_terms": 1}  # fmt: skip
        got = periodogram(
            d, extensions=(Jitter("km/s"),),
            fixed_params={"jitter": Q(2000.0, "m/s")}, **kw,
        )  # fmt: skip
        want = periodogram(inflated, **kw)
        np.testing.assert_allclose(
            got.delta_ln_likelihood, want.delta_ln_likelihood, atol=1e-8
        )

    def test_missing_and_unknown_names_raise(self):
        with pytest.raises(TypeError, match="fixed_params"):
            self._run(prior=False, extensions=(self.B,))
        with pytest.raises(TypeError, match="not nonlinear parameters"):
            self._run(
                prior=False, extensions=(MonomialTrend(order=1, obs_unit="km/s"),),
                fixed_params={"period_b": Q(1.0, "day")},
            )  # fmt: skip
