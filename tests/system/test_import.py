# MIT License
#
# Copyright (c) 2025 adrn
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice (including the next
# paragraph) shall be included in all copies or substantial portions of the
# Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Test that the package can be imported and that ``__all__`` is honest."""

import importlib
import pickle
import types

import numpyro.distributions as dist
import pytest

import harv
import harv.models as hm
from harv.io import load_sampler
from harv.models import parameterizations


def test_import():
    """Test that the package can be imported."""
    assert harv.__version__


@pytest.mark.parametrize("name", harv.__all__)
def test_every_all_entry_resolves(name):
    """Nothing in ``__all__`` may be a name the package does not actually bind."""
    assert hasattr(harv, name), f"harv.__all__ lists {name!r}, which does not exist"


def test_every_public_name_is_declared():
    """The reverse direction: no public name may be exported without declaring it.

    Submodules are exempt -- Python binds a submodule on its parent package as a
    side effect of any ``from harv.x import y``, so their presence in ``vars()``
    is not a curation decision.  ``harv.__all__`` lists the submodules that *are*
    part of the public surface explicitly (``data``, ``periodogram``, ``plot``).
    """
    undeclared = {
        name
        for name, value in vars(harv).items()
        if not name.startswith("_")
        and name not in harv.__all__
        and not isinstance(value, types.ModuleType)
    }
    assert not undeclared, (
        f"public names missing from harv.__all__: {sorted(undeclared)}"
    )


def test_plotting_and_io_are_not_top_level():
    """Plotting and serialization live in their own modules, not on ``harv``.

    ``docs/spec.md`` used to show ``harv.plot_rv`` / ``harv.save_sampler``; the
    supported spellings are ``harv.plot.plot_rv`` and
    ``from harv.io import save_sampler``.
    """
    for name in ("plot_rv", "plot_astrometry", "save_sampler", "load_sampler"):
        assert not hasattr(harv, name), f"harv.{name} should not be top-level"

    assert callable(harv.plot.plot_rv)


# Back-compat (2026-12 rename): drop this test with the GaiaAstrometry* aliases.
def test_former_astrometry_names_are_aliases():
    """The pre-rename Gaia names still resolve to the along-scan classes."""
    assert harv.GaiaAstrometryData is harv.AlongScanAstrometryData
    assert harv.GaiaAstrometryModel is harv.AlongScanAstrometryModel
    assert harv.data.GaiaAstrometryData is harv.AlongScanAstrometryData
    assert harv.models.GaiaAstrometryModel is harv.AlongScanAstrometryModel

    # Pickles look a class up by module and name, so the defining modules count too.
    assert parameterizations.gaia.StandardGaiaAstrometry is hm.StandardAstrometry
    assert parameterizations.gaia.ThieleInnesGaiaAstrometry is hm.ThieleInnesAstrometry
    assert parameterizations.fourier.FourierGaiaAstrometry is hm.FourierAstrometry
    for old, new in (
        ("StandardGaiaAstrometry", hm.StandardAstrometry),
        ("ThieleInnesGaiaAstrometry", hm.ThieleInnesAstrometry),
        ("FourierGaiaAstrometry", hm.FourierAstrometry),
    ):
        assert getattr(parameterizations, old) is new
    assert hm.StandardGaiaAstrometry is hm.StandardAstrometry
    assert hm.FourierGaiaAstrometry is hm.FourierAstrometry
    assert harv.StandardGaiaAstrometry is hm.StandardAstrometry

    assert harv.JointModel.for_rv_and_gaia == harv.JointModel.for_rv_and_astrometry
    assert harv.plot.plot_gaia_astrometry is harv.plot.plot_astrometry
    assert harv.plot.plot_gaia_sky_orbit is harv.plot.plot_sky_orbit


# Back-compat (2026-12 rename): drop this test with the GaiaAstrometry* aliases.
def test_sampler_saved_under_a_former_class_name_loads(tmp_path):
    """A sampler file from before the rename names the old parameterization class."""
    sampler = harv.RejectionSampler(
        prior=harv.HarvPrior({"period": dist.Uniform(1.0, 2.0)}, {}),
        model=hm.AlongScanAstrometryModel(parameterization=hm.StandardAstrometry()),
    )
    # Protocol 2 stores class names as plain text, so the old one can be put back.
    new = pickle.dumps(sampler, protocol=2)
    old = new.replace(b"\nStandardAstrometry\n", b"\nStandardGaiaAstrometry\n")
    assert old != new
    path = tmp_path / "sampler.pkl"
    path.write_bytes(old)
    loaded = load_sampler(path)
    assert type(loaded.model.parameterization) is hm.StandardAstrometry


def test_keplerian_companion_is_exported_at_every_level():
    """Lazily bound in ``harv.models.extensions`` (it wraps parameterizations)."""
    from harv.models.extensions import KeplerianCompanion  # noqa: PLC0415

    assert harv.KeplerianCompanion is KeplerianCompanion
    assert harv.models.KeplerianCompanion is KeplerianCompanion
    assert "KeplerianCompanion" in harv.models.extensions.__all__


@pytest.mark.parametrize(
    "module",
    [
        hm.parameterizations,
        hm.extensions,
        hm.priors,
        importlib.import_module("harv.models.astrometry"),
        importlib.import_module("harv.models.joint"),
        importlib.import_module("harv.models.null"),
        importlib.import_module("harv.models.rv"),
        importlib.import_module("harv.models.ties"),
    ],
    ids=lambda m: m.__name__,
)
def test_harv_models_exports_every_model_name(module):
    """Everything public in a ``harv.models`` submodule is in ``harv.models`` too."""
    missing = set(module.__all__) - set(hm.__all__)
    assert not missing, f"{module.__name__} names not in harv.models: {sorted(missing)}"
    for name in module.__all__:
        assert getattr(hm, name) is getattr(module, name)


def test_every_public_harv_models_name_is_declared():
    """``harv.models.__all__`` matches what the module binds, in both directions."""
    public = {
        name
        for name, value in vars(hm).items()
        if not name.startswith("_") and not isinstance(value, types.ModuleType)
    }
    modules = {"extensions", "parameterizations", "priors"}
    assert public | modules == set(hm.__all__)


def test_harv_exports_every_parameterization():
    """The parameterizations are all top-level; their machinery is not."""
    missing = set(hm.parameterizations.__all__) - set(harv.__all__)
    # LinearPosterior is only for writing parameterizations. The other two are former
    # names that were never top-level.
    assert missing == {
        "FourierGaiaAstrometry",
        "LinearPosterior",
        "ThieleInnesGaiaAstrometry",
    }


def test_harv_kepler_exports_every_orbit_function():
    """``harv.kepler`` re-exports all of ``harv.kepler.orbits``."""
    assert set(harv.kepler.orbits.__all__) <= set(harv.kepler.__all__)
