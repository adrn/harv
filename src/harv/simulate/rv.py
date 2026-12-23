"""Simulate radial velocity data.

This module provides utilities for generating synthetic RV measurements
for single-lined (SB1) and double-lined (SB2) spectroscopic binaries.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import quaxed.numpy as jnp
from unxt import AbstractQuantity, Q, ustrip

from harv.custom_types import ScalarQAngle, ScalarQSpeed, ScalarQTime
from harv.data import RVData, SourceData
from harv.kepler.orbits import rv_at_times

__all__ = ("simulate_rv_multi_survey_data", "simulate_rv_sb1_data")


def _suffixed_params(
    companions: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """Every companion's elements as ``"<element>_<name>"``."""
    return {
        f"{element}_{name}": value
        for name, orbit in (companions or {}).items()
        for element, value in orbit.items()
    }


def simulate_rv_sb1_data(  # noqa: C901
    seed: int = 42,
    n_obs: int = 50,
    baseline: ScalarQTime | None = None,
    # Orbital parameters
    period: ScalarQTime | None = None,
    eccentricity: float | None = None,
    time_peri: ScalarQTime | None = None,
    arg_peri: ScalarQAngle | None = None,
    # RV parameters
    rv_semiamp: ScalarQSpeed | None = None,
    v_sys: ScalarQSpeed | None = None,
    # Uncertainty
    rv_err: ScalarQSpeed | None = None,
    # Reference time
    time_ref: ScalarQTime | None = None,
    # Instrument
    instrument: str = "default",
    # More orbits
    companions: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[RVData, dict[str, Any]]:
    """Simulate radial velocity data for a single-lined binary (SB1).

    This function generates synthetic RV measurements following the model:
        RV(t) = K*[cos(omega + f(t)) + e*cos(omega)] + v_0

    where f(t) is the true anomaly computed via Kepler's equation.

    Parameters
    ----------
    seed
        Random seed for reproducibility. Default: 42.
    n_obs
        Number of observations. Default: 50.
    baseline
        Time baseline for observations. Default: 5 years.
    period
        Orbital period. If None, randomly drawn from [10, 1000] days.
    eccentricity
        Orbital eccentricity. If None, randomly drawn from [0, 0.7].
    time_peri
        Time of periastron passage. If None, randomly drawn from [0, period].
    arg_peri
        Argument of periastron omega. If None, randomly drawn from [0, 2pi].
    rv_semiamp
        RV semi-amplitude. If None, randomly drawn from [1, 50] km/s.
    v_sys
        Systemic velocity. If None, randomly drawn ~ N(0, 20) km/s.
    rv_err
        RV measurement uncertainties (1-sigma). If None, randomly drawn from
        U(0.01, 0.5) km/s for each observation.
    time_ref
        Reference time. If None, randomly chosen.
    instrument
        Instrument name for the observations. Default: "default".
    companions
        More orbits to add, by name: each a dict with every one of ``period``,
        ``eccentricity``, ``time_peri``, ``arg_peri`` and ``rv_semiamp``
        (nothing is drawn at random). ``true_params`` gains them with the
        suffix ``_<name>``.

    Returns
    -------
    data
        Simulated RV data container.
    true_params
        Dictionary of true parameter values used in simulation.

    Examples
    --------
    >>> from unxt import Q
    >>> from harv.simulate import simulate_rv_sb1_data
    >>> data, true_params = simulate_rv_sb1_data(
    ...     seed=42,
    ...     n_obs=30,
    ...     period=Q(100.0, "day"),
    ...     eccentricity=0.3,
    ...     rv_semiamp=Q(10.0, "km/s"),
    ... )
    >>> data.time.shape
    (30,)
    >>> "rv_semiamp" in true_params
    True
    """
    ss = np.random.SeedSequence(seed)
    rngs = [np.random.default_rng(s) for s in ss.spawn(10)]
    rng = rngs[0]

    if baseline is None:
        baseline = Q(5.0, "yr")

    if period is None:
        period = Q(rngs[1].uniform(10, 1000), "day")

    if eccentricity is None:
        eccentricity = rngs[2].uniform(0.0, 0.7)

    if time_peri is None:
        time_peri = Q(rngs[3].uniform(0.0, ustrip(period.unit, period)), period.unit)

    if arg_peri is None:
        arg_peri = Q(rngs[4].uniform(0, 2 * np.pi), "rad")

    if rv_semiamp is None:
        rv_semiamp = Q(rngs[5].uniform(1.0, 50.0), "km/s")

    if v_sys is None:
        v_sys = Q(rngs[6].normal(0, 20), "km/s")

    if rv_err is None:
        rv_err = Q(rngs[7].uniform(0.01, 0.5, n_obs), "km/s")
    else:
        # Broadcast scalar rv_err to per-observation array
        rv_err = Q(jnp.broadcast_to(ustrip(rv_err.unit, rv_err), (n_obs,)), rv_err.unit)

    if time_ref is None:
        time_ref = Q(rng.uniform(0, ustrip(baseline.unit, baseline)), baseline.unit)

    # Observation times over baseline
    dt: AbstractQuantity = Q(
        jnp.sort(rng.uniform(0.0, ustrip(baseline.unit, baseline), n_obs)),
        baseline.unit,
    )
    times = dt + time_ref

    # Compute RV model: RV(t) = K*[cos(omega + f) + e*cos(omega)] + v_0
    rv_true = rv_at_times(
        times, period, eccentricity, time_peri, arg_peri, rv_semiamp, v_sys
    )
    for orbit in (companions or {}).values():
        rv_true = rv_true + rv_at_times(times, **orbit, v_sys=Q(0.0, v_sys.unit))

    # Add noise
    noise: AbstractQuantity = Q.from_(rng.normal(size=n_obs), "")
    rv = rv_true + rv_err * noise

    # Store true parameters
    true_params = {
        "period": period,
        "eccentricity": eccentricity,
        "time_peri": time_peri,
        "arg_peri": arg_peri,
        "rv_semiamp": rv_semiamp,
        "v_sys": v_sys,
        **_suffixed_params(companions),
    }

    data = RVData(
        time=times,
        rv=rv,
        rv_err=rv_err,
    )

    return data, true_params


def simulate_rv_multi_survey_data(  # noqa: C901
    instruments: dict[str, ScalarQSpeed | None],
    seed: int = 42,
    n_obs_per_instrument: int = 30,
    baseline: ScalarQTime | None = None,
    # Shared orbital parameters
    period: ScalarQTime | None = None,
    eccentricity: float | None = None,
    time_peri: ScalarQTime | None = None,
    arg_peri: ScalarQAngle | None = None,
    # Shared RV amplitude and systemic velocity
    rv_semiamp: ScalarQSpeed | None = None,
    v_sys: ScalarQSpeed | None = None,
    rv_err: ScalarQSpeed | None = None,
    time_ref: ScalarQTime | None = None,
    companions: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[SourceData, dict[str, Any]]:
    """Simulate multi-survey RV data with per-instrument zero-point offsets.

    Generates a :class:`~harv.data.SourceData` containing one
    :class:`~harv.data.RVData` per instrument, all sharing the
    same orbital solution but with different per-instrument zero-point offsets.

    Parameters
    ----------
    instruments
        Mapping from instrument name to its zero-point offset.  Pass ``None``
        for the reference instrument (offset = 0).  Example::

            {"keck": None, "espresso": Q(3.5, "km/s")}

    seed
        Random seed. Default: 42.
    n_obs_per_instrument
        Number of observations per instrument. Default: 30.
    baseline
        Total time baseline. Default: 5 years.
    period
        Orbital period. Randomly drawn if None.
    eccentricity
        Orbital eccentricity. Randomly drawn if None.
    time_peri
        Time of periastron passage. Randomly drawn if None.
    arg_peri
        Argument of periastron. Randomly drawn if None.
    rv_semiamp
        RV semi-amplitude. Randomly drawn if None.
    v_sys
        Systemic velocity of the reference instrument. Randomly drawn if None.
    rv_err
        Measurement uncertainty (same for all instruments and observations).
        Randomly drawn if None.
    time_ref
        Reference epoch. Randomly drawn if None.
    companions
        More orbits to add, by name: each a dict with every one of ``period``,
        ``eccentricity``, ``time_peri``, ``arg_peri`` and ``rv_semiamp``
        (nothing is drawn at random). ``true_params`` gains them with the
        suffix ``_<name>``.

    Returns
    -------
    source_data
        Multi-instrument RV data container.
    true_params
        True parameter values: ``period``, ``eccentricity``, ``time_peri``,
        ``arg_peri``, ``rv_semiamp``, ``v_sys``, and one entry per non-reference
        instrument named ``"offset_{name}"``.

    Examples
    --------
    >>> from unxt import Q
    >>> from harv.simulate import simulate_rv_multi_survey_data
    >>> source_data, true_params = simulate_rv_multi_survey_data(
    ...     instruments={"keck": None, "espresso": Q(3.5, "km/s")},
    ...     seed=0,
    ...     n_obs_per_instrument=20,
    ...     period=Q(200.0, "day"),
    ...     rv_semiamp=Q(15.0, "km/s"),
    ... )
    >>> list(source_data.keys())
    ['keck', 'espresso']
    >>> source_data["keck"].time.shape
    (20,)
    """
    ss = np.random.SeedSequence(seed)
    rngs = [np.random.default_rng(s) for s in ss.spawn(10 + len(instruments))]
    rng = rngs[0]

    if baseline is None:
        baseline = Q(5.0, "yr")
    if period is None:
        period = Q(rngs[1].uniform(10, 1000), "day")
    if eccentricity is None:
        eccentricity = rngs[2].uniform(0.0, 0.7)
    if time_peri is None:
        time_peri = Q(rngs[3].uniform(0.0, ustrip(period.unit, period)), period.unit)
    if arg_peri is None:
        arg_peri = Q(rngs[4].uniform(0, 2 * np.pi), "rad")
    if rv_semiamp is None:
        rv_semiamp = Q(rngs[5].uniform(1.0, 50.0), "km/s")
    if v_sys is None:
        v_sys = Q(rngs[6].normal(0, 20), "km/s")
    if rv_err is None:
        rv_err = Q(rngs[7].uniform(0.01, 0.5), "km/s")
    if time_ref is None:
        time_ref = Q(rng.uniform(0, ustrip(baseline.unit, baseline)), baseline.unit)

    datasets: dict[str, RVData] = {}
    true_params: dict[str, Any] = {
        "period": period,
        "eccentricity": eccentricity,
        "time_peri": time_peri,
        "arg_peri": arg_peri,
        "rv_semiamp": rv_semiamp,
        "v_sys": v_sys,
        **_suffixed_params(companions),
    }

    for i, (name, offset) in enumerate(instruments.items()):
        inst_rng = rngs[8 + i]
        eff_offset = offset if offset is not None else Q(0.0, v_sys.unit)
        if offset is not None:
            true_params[f"offset_{name}"] = offset

        dt: AbstractQuantity = Q(
            jnp.sort(
                inst_rng.uniform(
                    0.0, ustrip(baseline.unit, baseline), n_obs_per_instrument
                )
            ),
            baseline.unit,
        )
        times = dt + time_ref

        rv_true = (
            rv_at_times(
                times, period, eccentricity, time_peri, arg_peri, rv_semiamp, v_sys
            )
            + eff_offset
        )
        for orbit in (companions or {}).values():
            rv_true = rv_true + rv_at_times(times, **orbit, v_sys=Q(0.0, v_sys.unit))

        n_obs = n_obs_per_instrument
        noise: AbstractQuantity = Q.from_(inst_rng.normal(size=n_obs), "")
        rv_obs = rv_true + rv_err * noise

        datasets[name] = RVData(
            time=times,
            rv=rv_obs,
            rv_err=Q(jnp.full(n_obs, ustrip(rv_err.unit, rv_err)), rv_err.unit),
        )

    return SourceData(time_ref=None, **datasets), true_params
