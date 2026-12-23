"""AugmentedThieleInnesGaiaAstrometry against ThieleInnesGaiaAstrometry, end to end.

docs/spec.md §AugmentedThieleInnesGaiaAstrometry: the same prior and evidence as
the exact Thiele-Innes parameterization, with (U, V) sampled. A weak signal keeps
both rejection runs well resolved, so they agree within Monte Carlo scatter.
"""

import jax.random as jr
import numpy as np
import pytest
from unxt import Q

from harv.models.astrometry import AlongScanAstrometryModel
from harv.models.parameterizations import (
    AugmentedThieleInnesGaiaAstrometry,
    StandardGaiaAstrometry,
    ThieleInnesGaiaAstrometry,
)
from harv.samplers.numpyro import NumpyroSampler
from harv.samplers.rejection import RejectionSampler
from harv.simulate.astrometry import simulate_gaia_epoch_astrometry

N_PRIOR = 50_000
QS = (0.16, 0.5, 0.84)
SCALES = {
    "period_min": Q(100.0, "day"),
    "period_max": Q(1000.0, "day"),
    "sigma_a0": Q(0.5, "AU"),
    "sigma_parallax": Q(20.0, "mas"),
    "sigma_pos": Q(100.0, "mas"),
    "sigma_vtan": Q(100.0, "km/s"),
    "scale_parallax": Q(10.0, "mas"),
}


@pytest.fixture(scope="module")
def runs():
    data, _ = simulate_gaia_epoch_astrometry(
        seed=5,
        n_obs=60,
        period=Q(300.0, "day"),
        eccentricity=0.2,
        semi_major_axis=Q(0.3, "mas"),
        inclination=Q(50.0, "deg"),
        parallax=Q(10.0, "mas"),
        al_error=Q(1.0, "mas"),
    )
    out = {}
    for param in (ThieleInnesGaiaAstrometry(), AugmentedThieleInnesGaiaAstrometry()):
        model = AlongScanAstrometryModel(parameterization=param)
        s = RejectionSampler(
            param.default_prior(**SCALES), model, batch_size=10_000
        ).run(
            data,
            n_prior_samples=N_PRIOR,
            max_posterior_samples=N_PRIOR,
            key=jr.key(0),
            return_evidence_stats=True,
        )
        out[type(param)] = (param, model, s)
    return data, out


def test_rejection_matches_thiele_innes(runs):
    _, out = runs
    (_, _, ti), (aug_param, _, aug) = out.values()
    dz = float(aug.metadata["ln_Z_int"] - ti.metadata["ln_Z_int"])
    mcse = float(np.hypot(aug.metadata["ln_Z_int_mcse"], ti.metadata["ln_Z_int_mcse"]))
    assert abs(dz) < 4 * mcse
    assert aug.n_samples > 100

    std = StandardGaiaAstrometry()
    a = aug.convert_parameterization(source=aug_param, target=std)
    t = ti.thiele_innes_to_campbell()
    for name, unit in (("period", "day"), ("semi_major_axis", "mas"), ("cos_i", None)):
        qa, qt = (
            np.quantile(np.asarray(x[name].ustrip(unit) if unit else x[name]), QS)
            for x in (a, t)
        )
        # Within a fraction of the 68% width: a few times the Monte Carlo error of
        # a quantile from a few hundred draws.
        assert np.all(np.abs(qa - qt) < 0.15 * (qt[-1] - qt[0])), (name, qa, qt)


def test_marginalized_nuts_runs(runs):
    data, out = runs
    param, model, init = out[AugmentedThieleInnesGaiaAstrometry]
    post = NumpyroSampler(param.default_prior(**SCALES), model).run(
        data,
        init_samples=init,
        key=jr.key(1),
        num_chains=1,
        num_warmup=50,
        num_samples=20,
        progress_bar=False,
    )
    v = np.asarray(post["ti_v_mixture"])
    assert v.shape == (20,)
    assert np.all((v > 0) & (v < 1))
    for name in ("period", "ti_u_mixture", "ti_z_plus_real", "ti_z_minus_imag"):
        x = post[name]
        assert np.all(np.isfinite(np.asarray(getattr(x, "value", x))))
