"""KeplerianCompanion end to end (docs/spec.md §`KeplerianCompanion`).

Recovery of two summed RV orbits with the rejection sampler and NUTS; the
block-correlation warning from both samplers; and a companion shared across the
components of a ``JointModel``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from unxt import Q

import harv
from harv.data import AlongScanAstrometryData, RVData, SourceData
from harv.distributions import QuantityDistribution as QD
from harv.kepler.masses import binary_mass_function
from harv.kepler.orbits import rv_at_times
from harv.models.extensions import KeplerianCompanion
from harv.models.parameterizations import (
    AugmentedThieleInnesGaiaAstrometry,
    ThieleInnesRV,
)
from harv.models.parameterizations.gaia import ThieleInnesGaiaAstrometry
from harv.plot import plot_rv
from harv.simulate import simulate_gaia_epoch_astrometry, simulate_rv_sb1_data

TI = ThieleInnesGaiaAstrometry()
TI_NAMES = ("ti_A", "ti_B", "ti_F", "ti_G")
PLX = 51.4  # mas


# --------------------------------------------------------------------------------
# RV recovery


@pytest.fixture(scope="module")
def rv_fit():
    """45 d (K = 12) and 900 d (K = 6) orbits, 40 RVs at 1 km/s over 6 yr."""
    d, _ = simulate_rv_sb1_data(
        seed=4,
        n_obs=40,
        baseline=Q(6.0, "yr"),
        period=Q(45.0, "day"),
        eccentricity=0.15,
        time_peri=Q(10.0, "day"),
        arg_peri=Q(1.0, "rad"),
        rv_semiamp=Q(12.0, "km/s"),
        v_sys=Q(3.0, "km/s"),
        rv_err=Q(1.0, "km/s"),
    )
    rv_c = rv_at_times(
        d.time, Q(900.0, "day"), 0.3, Q(300.0, "day"), Q(2.0, "rad"),
        Q(6.0, "km/s"), Q(0.0, "km/s"),
    )  # fmt: skip
    data = RVData(time=d.time, rv=d.rv + rv_c, rv_err=d.rv_err, time_ref=Q(0.0, "day"))
    param = ThieleInnesRV()
    comp = KeplerianCompanion(param, name="c")
    model = harv.RVModel(parameterization=param, extensions=(comp,))
    base = param.default_prior(
        period_min=Q(40.0, "day"), period_max=Q(50.0, "day"),
        sigma_K0=Q(20.0, "km/s"), sigma_v0=Q(20.0, "km/s"),
    )  # fmt: skip
    # A narrow prior on the companion's period, as from an earlier detection.
    ext_p, lin_p = comp.default_prior(
        period_min=Q(850.0, "day"), period_max=Q(950.0, "day"),
        sigma_K0=Q(20.0, "km/s"),
    )  # fmt: skip
    prior = harv.HarvPrior(
        nonlinear_priors=base.nonlinear_priors,
        linear_priors={**base.linear_priors, **lin_p},
        extension_priors=ext_p,
    )
    rej = harv.RejectionSampler(prior, model, batch_size=2**16).run(
        data, key=jax.random.key(0), n_prior_samples=2**21
    )
    return prior, model, data, rej


def test_rejection_sampler_finds_both_orbits(rv_fit):
    _, _, _, rej = rv_fit
    assert {"period_c", "eccentricity_c", "phase_peri_c"} <= set(rej.nonlinear)
    assert {"rv_kcosw_c", "rv_ksinw_c"} <= set(rej.linear)
    assert rej["period_c"].unit == "d"
    assert float(jnp.median(rej["period"].ustrip("day"))) == pytest.approx(
        45.0, rel=1e-3
    )
    assert 850.0 < float(jnp.median(rej["period_c"].ustrip("day"))) < 950.0


def test_chi2_and_plot_rv_include_the_companion(rv_fit):
    """Both rebuild the model's inputs from samples, ``period_c`` with its unit."""
    pytest.importorskip("matplotlib").use("Agg")
    _, model, data, rej = rv_fit
    chi2 = np.asarray(rej.chi2(data, model))
    # 40 points at the noise level; without the companion chi^2 is ~20x larger.
    assert chi2.min() < 100
    plot_rv(rej, data, model=model)


def test_derived_quantities_of_the_fitted_companion(rv_fit):
    """Both orbits' mass functions, from one fit, match the injected ones."""
    _, _, data, rej = rv_fit
    own = binary_mass_function(Q(45.0, "day"), Q(12.0, "km/s"), 0.15)
    comp = binary_mass_function(Q(900.0, "day"), Q(6.0, "km/s"), 0.3)
    for key, truth in (("", own), ("_c", comp)):
        got = rej["binary_mass_function" + key].ustrip("Msun")
        assert np.median(got) == pytest.approx(float(truth.value), rel=0.3)
    view = rej.companion("c")
    assert np.all(view.periods_spanned(data) < 3)
    assert np.all(rej.periods_spanned(data) > 40)


def test_folded_plot_leaves_the_companion_out_of_the_curve(rv_fit):
    """Folding subtracts the companion from the points, so the curve omits it too."""
    pytest.importorskip("matplotlib").use("Agg")
    _, model, data, rej = rv_fit

    def curve(model):
        ax = plot_rv(rej, data, model=model, n_samples=1, phase_fold_median=True)
        line = max(ax.get_lines(), key=lambda line: len(line.get_xdata()))
        return np.asarray(line.get_ydata())

    own_orbit = curve(harv.RVModel(parameterization=ThieleInnesRV()))
    np.testing.assert_allclose(curve(model), own_orbit, atol=1e-9)


def test_nuts_warm_started_from_rejection_recovers_the_companion(rv_fit):
    prior, model, data, rej = rv_fit
    mcmc = harv.NumpyroSampler(prior, model).run(
        data,
        key=jax.random.key(1),
        init_samples=rej,
        num_chains=2,
        num_warmup=300,
        num_samples=300,
        chain_method="sequential",
        progress_bar=False,
    )
    period_c = np.asarray(mcmc["period_c"].ustrip("day"))
    assert np.median(period_c) == pytest.approx(900.0, abs=3 * np.std(period_c))
    K_c = np.hypot(mcmc["rv_kcosw_c"].ustrip("km/s"), mcmc["rv_ksinw_c"].ustrip("km/s"))
    assert float(np.median(K_c)) == pytest.approx(6.0, rel=0.15)
    period = np.asarray(mcmc["period"].ustrip("day"))
    assert np.median(period) == pytest.approx(45.0, rel=1e-3)


# --------------------------------------------------------------------------------
# Astrometry: the correlation warning


def _astro(pc, pb, *, seed=3, n_obs=70):
    """Along-scan data of two orbits (0.5 mas each) and one background."""
    kw = {"time_ref": Q(0.0, "day")}
    d1, _ = simulate_gaia_epoch_astrometry(
        seed=seed, n_obs=n_obs, baseline=Q(5.0, "yr"), period=Q(pc, "day"),
        eccentricity=0.1, time_peri=Q(0.3 * pc, "day"), arg_peri=Q(1.0, "rad"),
        lon_asc_node=Q(0.55, "rad"), inclination=Q(88.0, "deg"),
        semi_major_axis=Q(0.5, "mas"), parallax=Q(PLX, "mas"),
        mu_alpha=Q(4.0, "mas/yr"), mu_delta=Q(80.0, "mas/yr"),
        al_error=Q(0.1, "mas"), **kw,
    )  # fmt: skip
    d2, _ = simulate_gaia_epoch_astrometry(
        times=d1.time, scan_angle=d1.scan_angle, parallax_factor=d1.parallax_factor,
        period=Q(pb, "day"), eccentricity=0.05, time_peri=Q(0.6 * pb, "day"),
        arg_peri=Q(4.0, "rad"), lon_asc_node=Q(0.55, "rad"),
        inclination=Q(89.0, "deg"), semi_major_axis=Q(0.5, "mas"),
        parallax=Q(0.0, "mas"), mu_alpha=Q(0.0, "mas/yr"),
        mu_delta=Q(0.0, "mas/yr"), al_error=Q(1e-12, "mas"), **kw,
    )  # fmt: skip
    return AlongScanAstrometryData(
        time=d1.time,
        al_position=d1.al_position + d2.al_position,
        al_position_err=d1.al_position_err,
        scan_angle=d1.scan_angle,
        parallax_factor=d1.parallax_factor,
        time_ref=d1.time_ref,
    )


def _astro_model():
    return harv.AlongScanAstrometryModel(
        parameterization=TI, extensions=(KeplerianCompanion(TI, name="b"),)
    )


def _narrow_prior(pc, pb):
    """Default priors with narrow periods around the truth."""
    comp = KeplerianCompanion(TI, name="b")
    base = TI.default_prior(
        period=QD(dist.Uniform(0.99 * pc, 1.01 * pc), "day"),
        sigma_a0=Q(0.01, "AU"), sigma_parallax=Q(100.0, "mas"),
        sigma_pos=Q(100.0, "mas"), sigma_vtan=Q(100.0, "km/s"),
    )  # fmt: skip
    ext_p, lin_p = comp.default_prior(
        period=QD(dist.Uniform(0.99 * pb, 1.01 * pb), "day"), sigma_a0=Q(0.01, "AU")
    )
    return harv.HarvPrior(
        nonlinear_priors=base.nonlinear_priors,
        linear_priors={**base.linear_priors, **lin_p},
        extension_priors=ext_p,
    )


@pytest.mark.parametrize(
    ("pc", "pb", "warns"), [(1205.0, 1300.0, True), (600.0, 2500.0, False)]
)
def test_rejection_sampler_warns_once_on_correlated_blocks(pc, pb, warns, recwarn):
    data = _astro(pc, pb)
    # Small batches: runs are padded to a whole batch, and every row costs two
    # exact-prior quadratures (the default 100k rows would take several GB).
    sampler = harv.RejectionSampler(
        _narrow_prior(pc, pb), _astro_model(), batch_size=2**12
    )
    samples = sampler.run(data, key=jax.random.key(0), n_prior_samples=2**13)
    assert samples.n_samples >= 1
    msgs = [str(w.message) for w in recwarn.list if "factorized" in str(w.message)]
    assert len(msgs) == (1 if warns else 0)


def test_nuts_warns_on_correlated_blocks():
    data = _astro(1205.0, 1300.0)
    prior = _narrow_prior(1205.0, 1300.0)
    model = _astro_model()
    with pytest.warns(UserWarning, match="factorized"):
        rej = harv.RejectionSampler(prior, model, batch_size=2**12).run(
            data, key=jax.random.key(0), n_prior_samples=2**13
        )
    with pytest.warns(UserWarning, match="factorized") as record:
        harv.NumpyroSampler(prior, model).run(
            data, key=jax.random.key(1), init_samples=rej, num_chains=1,
            num_warmup=20, num_samples=20, progress_bar=False,
        )  # fmt: skip
    assert sum("factorized" in str(w.message) for w in record) == 1


def test_two_augmented_orbits_run_and_do_not_warn(recwarn):
    """Close periods with no corrected block: rejection, then NUTS, unmarked."""
    data = _astro(1205.0, 1300.0)
    ati = AugmentedThieleInnesGaiaAstrometry()
    comp = KeplerianCompanion(ati, name="b")
    base = ati.default_prior(
        period=QD(dist.Uniform(1200.0, 1210.0), "day"),
        sigma_a0=Q(0.01, "AU"), sigma_parallax=Q(100.0, "mas"),
        sigma_pos=Q(100.0, "mas"), sigma_vtan=Q(100.0, "km/s"),
    )  # fmt: skip
    ext_p, lin_p = comp.default_prior(
        period=QD(dist.Uniform(3.54, 3.58), "yr"), sigma_a0=Q(0.01, "AU")
    )
    prior = harv.HarvPrior(
        nonlinear_priors=base.nonlinear_priors,
        linear_priors={**base.linear_priors, **lin_p},
        extension_priors=ext_p,
    )
    model = harv.AlongScanAstrometryModel(parameterization=ati, extensions=(comp,))
    rej = harv.RejectionSampler(prior, model, batch_size=2**12).run(
        data, key=jax.random.key(0), n_prior_samples=2**15
    )
    post = harv.NumpyroSampler(prior, model).run(
        data, key=jax.random.key(1), init_samples=rej, num_chains=1,
        num_warmup=100, num_samples=50, progress_bar=False,
    )  # fmt: skip
    assert post["period_b"].unit == "yr"
    chi2 = np.asarray(post.chi2(data, model))
    assert np.median(chi2) < 2 * data.time.shape[0]
    assert not [w for w in recwarn.list if "factorized" in str(w.message)]


# --------------------------------------------------------------------------------
# JointModel


def _split(data):
    """Two datasets (e.g. two missions) from one, with the same time_ref."""
    n = data.time.shape[0] // 2

    def part(sl):
        return AlongScanAstrometryData(
            time=data.time[sl],
            al_position=data.al_position[sl],
            al_position_err=data.al_position_err[sl],
            scan_angle=data.scan_angle[sl],
            parallax_factor=data.parallax_factor[sl],
            time_ref=data.time_ref,
        )

    return part(slice(None, n)), part(slice(n, None))


ORBITS = ("period", "eccentricity", "phase_peri")
VALUES = {
    "period": Q(600.0, "day"), "eccentricity": 0.1, "phase_peri": 0.3,
    "period_b": Q(2500.0, "day"), "eccentricity_b": 0.05, "phase_peri_b": 0.6,
}  # fmt: skip
LINEAR = (
    "ra0", "dec0", "pmra", "pmdec", "parallax",
    *TI_NAMES, *(n + "_b" for n in TI_NAMES),
)  # fmt: skip
PRIORS = {
    **{n: dist.Normal(0.0, 100.0) for n in LINEAR[:4]},
    "parallax": dist.Normal(PLX, 5.0),
    **{n: dist.Normal(0.0, np.sqrt(2)) for n in LINEAR[5:]},
}


def test_shared_companion_equals_one_model_on_all_the_data():
    """Everything shared: the joint path is the single model on stacked data."""
    data = _astro(600.0, 2500.0)
    joint = harv.JointModel(
        components={"a": _astro_model(), "b": _astro_model()},
        shared_params=(*ORBITS, *(n + "_b" for n in ORBITS)),
        shared_linear_params=LINEAR,
    )
    a, b = _split(data)
    got = joint.log_prob(VALUES, SourceData(a=a, b=b), linear_priors=PRIORS)
    want = _astro_model().log_prob(VALUES, data, linear_priors=PRIORS)
    assert float(got) == pytest.approx(float(want), rel=1e-9)
    draw = joint.sample_conditional_linear(
        VALUES, SourceData(a=a, b=b), key=jax.random.key(0), linear_priors=PRIORS
    )
    assert jnp.isfinite(draw["ti_A_b"])
    assert "a" not in draw or "ti_A_b" not in draw["a"]


def test_per_component_path_sums_the_components():
    """No shared linear parameters: each component corrects its own two blocks."""
    data = _astro(600.0, 2500.0)
    a, b = _split(data)
    joint = harv.JointModel(
        components={"a": _astro_model(), "b": _astro_model()},
        shared_params=(*ORBITS, *(n + "_b" for n in ORBITS)),
    )
    priors = {f"{c}.{n}": p for c in "ab" for n, p in PRIORS.items()}
    got = joint.log_prob(VALUES, SourceData(a=a, b=b), linear_priors=priors)
    want = sum(_astro_model().log_prob(VALUES, d, linear_priors=PRIORS) for d in (a, b))
    assert float(got) == pytest.approx(float(want), rel=1e-9)


def test_companion_in_one_component_works_in_any_order():
    """The model's constants are shared; only component b also sees companion b."""
    a, b = _split(_astro(600.0, 2500.0))
    parts = {
        "a": (harv.AlongScanAstrometryModel(parameterization=TI), a),
        "b": (_astro_model(), b),
    }
    values = {k if k in ORBITS else f"b.{k}": v for k, v in VALUES.items()}
    priors = {k if k in LINEAR[:9] else f"b.{k}": v for k, v in PRIORS.items()}
    ln_probs = []
    for order in ("ab", "ba"):
        joint = harv.JointModel(
            components={k: parts[k][0] for k in order},
            shared_params=ORBITS,
            shared_linear_params=LINEAR[:9],
        )
        data = SourceData(**{k: parts[k][1] for k in order})
        ln_probs.append(float(joint.log_prob(values, data, linear_priors=priors)))
    assert ln_probs[0] == pytest.approx(ln_probs[1], abs=1e-6)


def test_shared_companion_amplitudes_keep_their_units():
    """The first component does not have the companion; b and c share it."""
    a, b = _split(_astro(600.0, 2500.0))
    model = harv.JointModel(
        components={
            "a": harv.AlongScanAstrometryModel(parameterization=TI),
            "b": _astro_model(),
            "c": _astro_model(),
        },
        shared_params=(*ORBITS, *(n + "_b" for n in ORBITS)),
        shared_linear_params=LINEAR,
    )
    assert set(ORBITS) | {n + "_b" for n in ORBITS} <= set(
        model.explicit_params(PRIORS)
    )
    prior = harv.HarvPrior(
        nonlinear_priors={
            "period": QD(dist.Uniform(594.0, 606.0), "day"),
            "eccentricity": dist.Uniform(0.0, 0.2),
            "phase_peri": dist.Uniform(0.0, 1.0),
        },
        linear_priors=PRIORS,
        extension_priors={
            "period_b": QD(dist.Uniform(2400.0, 2600.0), "day"),
            "eccentricity_b": dist.Uniform(0.0, 0.2),
            "phase_peri_b": dist.Uniform(0.0, 1.0),
        },
    )
    data = SourceData(a=a, b=b, c=b)
    rej = harv.RejectionSampler(prior, model, batch_size=2**9).run(
        data, key=jax.random.key(0), n_prior_samples=2**10
    )
    post = harv.NumpyroSampler(prior, model).run(
        data, key=jax.random.key(1), init_samples=rej, num_chains=1,
        num_warmup=2, num_samples=2, progress_bar=False,
    )  # fmt: skip
    for samples in (rej, post):
        assert samples["ti_A"].unit == "mas"
        assert samples["ti_A_b"].unit == "mas"


def test_full_joint_mcmc_with_a_companion_the_first_component_lacks():
    """marginalized=False: b and c own the shared companion's amplitude priors."""
    aug = AugmentedThieleInnesGaiaAstrometry()
    companion = KeplerianCompanion(aug, "b")
    prior_a = aug.default_prior(
        period_min=Q(500.0, "day"), period_max=Q(700.0, "day"),
        sigma_a0=Q(0.1, "AU"), sigma_parallax=Q(5.0, "mas"),
        sigma_pos=Q(5.0, "mas"), sigma_vtan=Q(5.0, "km/s"),
        scale_parallax=Q(PLX, "mas"),
    )  # fmt: skip
    nonlinear_b, linear_b = companion.default_prior(
        period_min=Q(2000.0, "day"), period_max=Q(3000.0, "day"),
        sigma_a0=Q(0.1, "AU"), scale_parallax=Q(PLX, "mas"),
    )  # fmt: skip
    two = harv.AlongScanAstrometryModel(parameterization=aug, extensions=(companion,))
    model = harv.JointModel(
        components={
            "a": harv.AlongScanAstrometryModel(parameterization=aug),
            "b": two,
            "c": two,
        },
        shared_params=(*prior_a.nonlinear_priors, *nonlinear_b),
        shared_linear_params=(*prior_a.linear_priors, *linear_b),
    )
    a, b = _split(_astro(600.0, 2500.0))
    data = SourceData(a=a, b=b, c=b)
    fn = model.numpyro_model(
        {**prior_a.nonlinear_priors, **nonlinear_b},
        data,
        linear_priors={**prior_a.linear_priors, **linear_b},
        marginalized=False,
    )
    trace = numpyro.handlers.trace(numpyro.handlers.seed(fn, 0)).get_trace()
    assert jnp.isfinite(trace["ln_lik"]["fn"].log_factor)
    values = {k: site["value"] for k, site in trace.items() if k != "ln_lik"}
    assert set(linear_b) <= set(values)  # one site each, under the shared name
    # The amplitude prior, in mas, is
    # scale_parallax * sigma_a0 * (P/yr)^(2/3) * U sin(pi v / 2).
    width = (
        PLX * 0.1 * (values["period_b"] / 365.25) ** (2 / 3)
        * values["ti_u_mixture_b"] * jnp.sin(jnp.pi / 2 * values["ti_v_mixture_b"])
    )  # fmt: skip
    d = trace["ti_z_plus_real_b"]["fn"]
    assert float(d.variance) ** 0.5 == pytest.approx(float(width), rel=1e-6)


def test_unshared_corrected_blocks_in_two_components_raise():
    data = _astro(600.0, 2500.0)
    a, b = _split(data)
    joint = harv.JointModel(
        components={"a": _astro_model(), "b": _astro_model()},
        shared_params=(*ORBITS, *(n + "_b" for n in ORBITS)),
        shared_linear_params=("parallax",),
    )
    priors = {"parallax": PRIORS["parallax"]} | {
        f"{c}.{n}": p for c in "ab" for n, p in PRIORS.items() if n != "parallax"
    }
    with pytest.raises(NotImplementedError, match="shared_linear_params"):
        joint.log_prob(VALUES, SourceData(a=a, b=b), linear_priors=priors)
