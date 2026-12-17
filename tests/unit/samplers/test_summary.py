"""Tests for ``RejectionSampler.summary()``.

``summary()`` returns a plain-ASCII string describing how the configured sampler will
treat each parameter (marginalized / explicitly sampled / Gaussian-but-sampled). These
tests construct samplers and assert on the returned string -- no sampling is performed.
The method must also be side-effect-free: it runs no sampling and emits no warnings.
"""

import warnings
from typing import Any

import jax
import numpy as np
import numpyro.distributions as dist
import pytest
from unxt import Q

import harv.models as hm
from harv.data import AlongScanAstrometryData
from harv.distributions import QD
from harv.models.astrometry import AlongScanAstrometryModel
from harv.models.extensions import Jitter
from harv.models.joint import JointModel
from harv.models.priors import HarvPrior, default_sb2_prior
from harv.models.rv import RVModel
from harv.samplers.rejection import RejectionSampler


def _rv_prior(**kwargs: Any) -> HarvPrior:
    return hm.StandardRV().default_prior(
        period_min=Q(2.0, "day"),
        period_max=Q(1000.0, "day"),
        sigma_K0=Q(30.0, "km/s"),
        sigma_v0=Q(50.0, "km/s"),
        **kwargs,
    )


def _row(text: str, name: str) -> str:
    """Return the (stripped-prefix) table row whose name column is ``name``."""
    return next(ln for ln in text.splitlines() if ln.strip().startswith(name))


def _gaia_prior() -> HarvPrior:
    return hm.StandardGaiaAstrometry().default_prior(
        period_min=Q(100.0, "day"),
        period_max=Q(3000.0, "day"),
        sigma_a0=Q(5.0, "AU"),
        sigma_parallax=Q(10.0, "mas"),
        sigma_pos=Q(100.0, "mas"),
        sigma_vtan=Q(50.0, "km/s"),
    )


class TestRVSummary:
    def test_returns_string_with_core_content(self):
        sampler = RejectionSampler(_rv_prior(), RVModel())
        text = sampler.summary()

        assert isinstance(text, str)
        # Header metadata.
        assert "RejectionSampler" in text
        assert "RVModel" in text
        assert "StandardRV" in text
        # Nonlinear params (always sampled) appear.
        for name in ("period", "eccentricity", "phase_peri", "arg_peri"):
            assert name in text
        # Linear params with default Gaussian priors are marginalized.
        assert "rv_semiamp" in text
        assert "v_sys" in text
        assert "marginalized" in text

    def test_has_section_headings(self):
        text = RejectionSampler(_rv_prior(), RVModel()).summary()
        assert "Nonlinear parameters (sampled)" in text
        assert "Linear parameters" in text

    def test_header_parameter_counts(self):
        """Header reports sampled vs. marginalized counts. Default RV: 4 NL sampled,
        2 linear marginalized (rv_semiamp, v_sys)."""
        text = RejectionSampler(_rv_prior(), RVModel()).summary()
        assert "4 sampled, 2 marginalized" in _row(text, "parameters")

    def test_counts_reflect_override(self):
        """Excluding v_sys leaves rv_semiamp sampled: 5 sampled, 1 marginalized."""
        text = RejectionSampler(
            _rv_prior(), RVModel(), marginalized_names=("v_sys",)
        ).summary()
        assert "5 sampled, 1 marginalized" in _row(text, "parameters")

    def test_jitter_extension_marked(self):
        ext = Jitter(obs_unit="km/s")
        prior = _rv_prior(jitter=QD(dist.HalfNormal(1.0), "km/s"))
        sampler = RejectionSampler(prior, RVModel(extensions=(ext,)))
        text = sampler.summary()

        # Extension appears in header and the jitter param is a marked nonlinear row.
        assert "Jitter(km/s)" in text
        assert "jitter (ext)" in text

    def test_marginalized_names_override_flips_status(self):
        """A Gaussian linear param excluded from marginalization is 'could marg.'."""
        sampler = RejectionSampler(
            _rv_prior(), RVModel(), marginalized_names=("v_sys",)
        )
        text = sampler.summary()

        assert "sampled (could marg.)" in text
        # The excluded rv_semiamp row carries the "could marg." status; v_sys is
        # still marginalized.
        assert "sampled (could marg.)" in _row(text, "rv_semiamp")
        assert "marginalized" in _row(text, "v_sys")


class TestGaiaSummary:
    def test_nongaussian_parallax_is_sampled(self):
        text = RejectionSampler(_gaia_prior(), AlongScanAstrometryModel()).summary()

        parallax_line = _row(text, "parallax")
        # HalfNormal parallax *can* be marginalized; it stays explicit only
        # because the semi-major-axis and proper-motion callables read it.
        assert "sampled (read by prior)" in parallax_line
        assert "could marg." not in parallax_line
        # Other astrometric linear params remain marginalized.
        assert "ra0" in text
        assert "semi_major_axis" in text

    def test_no_warning_emitted(self):
        """Introspection must be side-effect-free even with non-Gaussian priors."""
        sampler = RejectionSampler(_gaia_prior(), AlongScanAstrometryModel())
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            text = sampler.summary()
        assert isinstance(text, str)


class TestJointSummary:
    def test_sb2_components_and_namespaced_params(self):
        prior = default_sb2_prior(
            period_min=Q(2.0, "day"),
            period_max=Q(1000.0, "day"),
            sigma_K0=Q(30.0, "km/s"),
            sigma_v0=Q(50.0, "km/s"),
        )
        joint = JointModel.for_sb2(prior=prior)
        text = RejectionSampler(prior, joint).summary()

        assert "JointModel" in text
        assert "primary" in text
        assert "secondary" in text
        # Namespaced linear param appears for the per-component semi-amplitudes.
        assert "primary.rv_semiamp" in text
        assert "secondary.rv_semiamp" in text
        # Shared systemic velocity is bare (not namespaced).
        assert "v_sys" in text


class TestPinnedVersusUnmarginalizable:
    """The two reasons a linear param stays explicit want different fixes.

    ``summary()`` and the ``verbose=True`` warning are two views of the same
    classification, so they must agree; telling a user that a HalfNormal
    "cannot be analytically marginalized" is simply false (see ``docs/spec.md``
    -> Constructing a prior), and telling them to drop a dependency that is not
    the binding constraint sends them the wrong way.
    """

    def test_pinned_but_unmarginalizable_reads_sampled(self):
        prior = hm.StandardGaiaAstrometry().default_prior(
            period_min=Q(100.0, "day"),
            period_max=Q(3000.0, "day"),
            sigma_a0=Q(5.0, "AU"),
            sigma_pos=Q(100.0, "mas"),
            sigma_vtan=Q(50.0, "km/s"),
            parallax=QD(dist.Gamma(2.0, 1.0), "mas"),
        )
        text = RejectionSampler(prior, AlongScanAstrometryModel()).summary()
        line = _row(text, "parallax")
        # Still pinned by the callables, but dropping that dependency would not
        # make a Gamma marginalizable, so the pinned label would misdirect.
        assert "read by prior" not in line
        assert "sampled" in line

    def test_verbose_warning_distinguishes_the_two(self):
        rng = np.random.default_rng(0)
        n = 30
        data = AlongScanAstrometryData(
            Q(np.sort(rng.uniform(0.0, 1000.0, n)), "day"),
            Q(rng.normal(0.0, 0.1, n), "mas"),
            Q(np.full(n, 0.1), "mas"),
            Q(rng.uniform(0.0, 2 * np.pi, n), "rad"),
            rng.uniform(-1.0, 1.0, n),
        )
        sampler = RejectionSampler(
            _gaia_prior(), AlongScanAstrometryModel(), verbose=True
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sampler.run(data, key=jax.random.key(0), n_prior_samples=64)
        messages = [
            str(w.message) for w in caught if "sampled explicitly" in str(w.message)
        ]
        assert len(messages) == 1
        assert "parallax" in messages[0]
        assert "cannot be analytically marginalized" not in messages[0]
        assert "read by another prior" in messages[0]


class TestPinnedNameInMarginalizedNames:
    """An explicit request to marginalize a pinned name fails early and readably."""

    NAMES = ("ra0", "dec0", "pmra", "pmdec", "semi_major_axis", "parallax")

    def test_raises_before_tracing(self):
        sampler = RejectionSampler(
            _gaia_prior(), AlongScanAstrometryModel(), marginalized_names=self.NAMES
        )
        with pytest.raises(ValueError, match=r"\['parallax'\].*scale_parallax"):
            sampler.summary()

    def test_scale_parallax_allows_it(self):
        prior = hm.StandardGaiaAstrometry().default_prior(
            period_min=Q(100.0, "day"),
            period_max=Q(3000.0, "day"),
            sigma_a0=Q(5.0, "AU"),
            sigma_parallax=Q(10.0, "mas"),
            sigma_pos=Q(100.0, "mas"),
            sigma_vtan=Q(50.0, "km/s"),
            scale_parallax=Q(2.0, "mas"),
        )
        text = RejectionSampler(
            prior, AlongScanAstrometryModel(), marginalized_names=self.NAMES
        ).summary()
        assert "marginalized" in _row(text, "parallax")

    @pytest.mark.parametrize(
        "parallax_prior",
        [QD(dist.Delta(2.0), "mas"), QD(dist.Gamma(2.0, 1.0), "mas")],
        ids=["delta", "gamma"],
    )
    def test_fixed_or_unmarginalizable_pinned_name_still_allowed(self, parallax_prior):
        """A Delta stays fixed and a Gamma stays sampled, so the reader has a value."""
        prior = hm.StandardGaiaAstrometry().default_prior(
            period_min=Q(100.0, "day"),
            period_max=Q(3000.0, "day"),
            sigma_a0=Q(5.0, "AU"),
            sigma_pos=Q(100.0, "mas"),
            sigma_vtan=Q(50.0, "km/s"),
            parallax=parallax_prior,
        )
        text = RejectionSampler(
            prior, AlongScanAstrometryModel(), marginalized_names=self.NAMES
        ).summary()
        assert "parallax" in text
