"""Rejection sampler for orbital parameter inference."""

import functools
import itertools
import numbers
import os
import warnings
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, NamedTuple, cast, final

import equinox as eqx
import h5py
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax.scipy.special import logsumexp
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from unxt import AbstractQuantity, Q
from unxt.quantity import ustrip

from harv.data.containers import InputData
from harv.data.helpers import _drop_reference
from harv.distributions import JointPrior, QuantityDistribution
from harv.models._helpers import (
    _DRAW_CHUNK,
    _LIKELIHOOD_CHUNK,
    LinearRole,
    _evaluate_nonlinear_log_prior,
    _integrates_correction,
    _nonlinear_unit,
    _padded_size,
    _unwrap_dist,
    _vmap_corrected,
    classify_linear_prior,
    pinned_linear_names,
)
from harv.models.component import BLOCK_CORRELATION_WARNING, AbstractComponentModel
from harv.models.joint import JointModel
from harv.models.priors import HarvPrior
from harv.models.ties import TiedPrior
from harv.samplers._prior_resolution import (
    effective_linear_prior_from_prior as _effective_linear_prior_from_prior,
)
from harv.samplers._prior_resolution import (
    explicit_linear_names as _explicit_linear_names,
)
from harv.samplers._prior_resolution import (
    nonlinear_extension_priors_from_model as _nonlinear_extension_priors_from_model,
)
from harv.samplers._prior_resolution import (
    resolve_effective_marginalized_names as _resolve_effective_marginalized_names,
)
from harv.samplers._prior_resolution import (
    validate_extension_priors as _validate_extension_priors,
)
from harv.samplers.base import AbstractSampler, _validate_data
from harv.samplers.samples import MIN_EVIDENCE_ESS, Samples, _assess_resolution

__all__ = ("RejectionSampler",)

# ``skip_negligible_samples`` (spec §Algorithm): rows per exact evaluation, and how
# many nats below the best likelihood found a prior sample is negligible.
_SCREEN_ROWS = 1024
_SCREEN_MARGIN = 40.0

# Frames skipped so a warning lands on the caller's line rather than inside harv.
# A fixed stacklevel cannot do it: equinox's method wrappers interleave with
# harv's frames, so the depth differs by entry point. The trailing separator
# keeps a sibling package such as ``harv_hq`` from matching the ``harv`` prefix.
_CALLER_FRAME_SKIP = (
    str(Path(__file__).parents[1]) + os.sep,
    str(Path(eqx.__file__).parent) + os.sep,
)


class _PreparedSamplerModel(NamedTuple):
    """Normalized model-preparation bundle shared across sampler entry paths."""

    model: AbstractComponentModel | JointModel
    nonlinear_extension_priors: dict[str, Any]
    effective_linear_prior: dict[str, Any] | None
    effective_marginalized_names: tuple[str, ...] | None
    linear_extension_names: tuple[str, ...]


def _prepare_sampler_model(
    prior: HarvPrior,
    model: AbstractComponentModel | JointModel,
    marginalized_names: tuple[str, ...] | None,
    *,
    verbose: bool = False,
) -> _PreparedSamplerModel:
    """Prepare a normalized model/prior bundle for rejection or MCMC sampling.

    Walks the attached ``model`` to extract nonlinear extension priors and
    computes the effective linear prior at run-time from ``prior.linear_priors``
    plus any linear-extension parameters declared on the model's extensions.
    """
    nonlinear_extension_priors, linear_extension_names = (
        _nonlinear_extension_priors_from_model(prior, model)
    )
    effective_linear_prior = _effective_linear_prior_from_prior(prior, model)
    _validate_extension_priors(prior, model, effective_linear_prior)
    effective_marginalized_names = _resolve_effective_marginalized_names(
        effective_linear_prior,
        marginalized_names,
        verbose=verbose,
    )
    return _PreparedSamplerModel(
        model=model,
        nonlinear_extension_priors=nonlinear_extension_priors,
        effective_linear_prior=effective_linear_prior,
        effective_marginalized_names=effective_marginalized_names,
        linear_extension_names=linear_extension_names,
    )


def _wrap_unit_values(
    values: dict[str, Any],
    nonlinear_priors: dict[str, Any],
    base_names: frozenset[str],
) -> dict[str, Any]:
    """Wrap QuantityDistribution-sampled base params in Q objects.

    Extension params (jitter, etc.) are left as raw scalars, except a
    KeplerianCompanion's orbit parameters, which ``base_names`` includes: pass
    :func:`_unit_priors` so their (extension) priors are seen.
    TODO: why are the extension params left as raw scalars?
    """
    result = dict(values)
    for name, d in nonlinear_priors.items():
        unit = _nonlinear_unit(d, name)
        if unit is not None and name in base_names:
            result[name] = Q(result[name], unit)
    return result


def _unit_priors(
    prior: HarvPrior, model: AbstractComponentModel | JointModel
) -> dict[str, Any]:
    """Nonlinear priors by model key, extensions included, for ``_wrap_unit_values``."""
    extension, _ = _nonlinear_extension_priors_from_model(prior, model)
    return {**extension, **prior.nonlinear_priors}


def _with_linear_units(
    model: AbstractComponentModel | JointModel, result: dict[str, Any], data: Any
) -> dict[str, AbstractQuantity]:
    """Attach units to vmapped ``sample_conditional_linear`` draws, flattened.

    A joint model's per-component sub-dicts are flattened to bare names, except
    names that several components declare (e.g. ``rv_semiamp`` in an SB2), which
    become ``"<component>.<name>"`` so that none overwrites another. Shared
    parameters are already at the top level, under their bare names.
    """
    if not isinstance(model, JointModel):
        units = model._linear_param_units(data)
        return {name: Q(arr, units.get(name, "")) for name, arr in result.items()}
    name_counts = Counter(
        name for comp in model.components.values() for name in comp._all_linear_names()
    )
    shared_units = model._shared_linear_units(data)
    final: dict[str, AbstractQuantity] = {}
    for key, value in result.items():
        if isinstance(value, dict):
            units = model.components[key]._linear_param_units(data[key])
            for name, arr in value.items():
                final_name = f"{key}.{name}" if name_counts[name] > 1 else name
                final[final_name] = Q(arr, units.get(name, ""))
        else:
            final[key] = Q(value, shared_units.get(key, ""))
    return final


# ponytail: checks at most this many posterior samples (one jit + vmap); use all of
# them if a correlated minority ever matters.
_N_CORRELATION_CHECK = 256


def _rows_block_correlation_impl(
    model: AbstractComponentModel | JointModel,
    values: dict[str, Any],
    data: Any,
    linear_priors: dict[str, Any],
    marginalized_names: tuple[str, ...] | None,
) -> jax.Array:
    """Largest ``corrected_block_correlation`` over the rows of ``values``."""
    return jnp.max(
        jax.vmap(
            lambda row: model.corrected_block_correlation(
                row,
                data,
                linear_priors=linear_priors,
                marginalized_names=marginalized_names,
            )
        )(values)
    )


_rows_block_correlation = eqx.filter_jit(_rows_block_correlation_impl)


def _warn_block_correlation(
    model: AbstractComponentModel | JointModel,
    values: dict[str, Any],
    data: Any,
    linear_priors: dict[str, Any] | None,
    marginalized_names: tuple[str, ...] | None,
    *,
    jit_per_call: bool = False,
) -> None:
    """Warn once when corrected linear blocks are correlated in the posterior.

    With several exactly-corrected blocks (e.g. a ``KeplerianCompanion``'s and the
    model's own Thiele-Innes constants) the prior correction is factorized, which is
    approximate when the blocks are correlated (spec §`KeplerianCompanion`).
    ``values`` holds what ``log_prob`` takes, one row per sample. A no-op for fewer
    than two blocks in one component (on the joint path, one component declares all).

    ``jit_per_call`` compiles on every call, for a callable prior that cannot be a jit
    argument: unhashable, or branching in Python on an array field.
    """
    components = (
        tuple(model.components.values()) if isinstance(model, JointModel) else (model,)
    )
    if (
        max(len(c._correction_hooks()) for c in components) < 2
        or not values
        or next(iter(values.values())).shape[0] == 0
    ):
        return
    # Evenly spaced, not the first rows: MCMC chains are concatenated.
    # Always as many rows, repeated if there are fewer, and picked on the host: the
    # sample count differs between datasets, and each new shape would compile.
    n = next(iter(values.values())).shape[0]
    rows = np.linspace(0, n - 1, _N_CORRELATION_CHECK).astype(int)
    subset = jax.tree.map(lambda v: np.asarray(v)[rows], values)
    args = (data, linear_priors or {}, marginalized_names)
    rho_max = float(
        eqx.filter_jit(lambda v: _rows_block_correlation_impl(model, v, *args))(subset)
        if jit_per_call
        else _rows_block_correlation(model, subset, *args)
    )
    if rho_max > BLOCK_CORRELATION_WARNING:
        warnings.warn(
            f"Corrected linear blocks (e.g. a KeplerianCompanion's Thiele-Innes "
            f"constants and the model's) reach a posterior correlation of "
            f"{rho_max:.2f} (> {BLOCK_CORRELATION_WARNING}), so their factorized "
            "exact-prior correction is approximate here. For along-scan "
            "astrometry, AugmentedThieleInnesAstrometry needs no correction and "
            "is exact; see spec §KeplerianCompanion.",
            UserWarning,
            stacklevel=3,
        )


@functools.cache
def _device_mesh(batch_size: int) -> Mesh | None:
    """1-D mesh over the local devices that each likelihood batch is split across.

    Uses the largest device count that divides ``batch_size``, so shapes never
    depend on the device count (and a sharding constraint on a length that does
    not divide evenly would be silently dropped). ``None`` means one device: no
    sharding. Cached, so the warning fires once per process per ``batch_size``
    (spec §``batch_size`` and GPU support).
    """
    n_dev = jax.local_device_count()
    n = max(d for d in range(1, n_dev + 1) if batch_size % d == 0)
    if n < n_dev:
        warnings.warn(
            f"batch_size={batch_size} does not divide evenly over the {n_dev} local "
            f"devices, so the rejection sampler uses {n} of them. Choose a "
            f"batch_size divisible by {n_dev} to use them all.",
            UserWarning,
            stacklevel=2,
        )
    if n == 1:
        return None
    return Mesh(np.array(jax.local_devices()[:n]), ("d",))


def _max_or_nan(x: jax.Array) -> jax.Array:
    """``jnp.max(x)``, or NaN if any value is NaN.

    ``jnp.max`` alone is documented to do this, but on CPU it loses the NaN, and can
    return a value below the maximum, for 4096 or more values (jax 0.11.2).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from harv.samplers.rejection import _max_or_nan
    >>> x = jnp.zeros(5000)
    >>> float(_max_or_nan(x)), float(_max_or_nan(x.at[7].set(jnp.nan)))
    (0.0, nan)
    """
    return jnp.where(jnp.isnan(x).any(), jnp.nan, jnp.max(x))


def _prior_monte_carlo_evidence_stats(
    ln_likelihoods: jax.Array,
) -> dict[str, Any]:
    """Estimate the log-evidence using Monte Carlo integration with the prior.

    Parameters
    ----------
    ln_likelihoods
        The log-likelihood values for each prior sample.

    Returns
    -------
    dict[str, Any]
        A dictionary containing the estimated log-evidence and related statistics.
    """
    return _evidence_stats_from_sums(
        logsumexp(ln_likelihoods),
        logsumexp(2.0 * ln_likelihoods),
        _max_or_nan(ln_likelihoods),
        int(ln_likelihoods.shape[0]),
    )


def _evidence_stats_from_sums(
    ln_s1: jax.Array, ln_s2: jax.Array, max_ln_likelihood: jax.Array, n_prior: int
) -> dict[str, Any]:
    """Evidence statistics from ``logsumexp(L)``, ``logsumexp(2L)`` and ``max L``.

    Split out of :func:`_prior_monte_carlo_evidence_stats` so the disk-streaming
    path can accumulate the three sums batch by batch, without holding every
    log-likelihood at once.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from harv.samplers.rejection import _evidence_stats_from_sums
    >>> stats = _evidence_stats_from_sums(
    ...     jnp.log(4.0), jnp.log(4.0), jnp.asarray(0.0), 4
    ... )
    >>> float(stats["ln_Z_int"]), float(stats["ln_Z_int_ess"])
    (0.0, 4.0)
    """
    ln_z = ln_s1 - jnp.log(n_prior)

    # Evidence effective sample size:
    # ESS_Z = (sum L)^2 / sum L^2
    ln_ess = 2.0 * ln_s1 - ln_s2
    ess = jnp.exp(ln_ess)

    # Delta-method MC standard error for log(mean L):
    # se(log Z) ~ sqrt(1 / ESS_Z - 1 / N)
    ln_z_mcse = jnp.sqrt(jnp.maximum(0.0, jnp.exp(-ln_ess) - 1.0 / n_prior))

    return {
        "ln_Z_int": ln_z,
        "ln_Z_int_mcse": ln_z_mcse,
        "ln_Z_int_ess": ess,
        "max_ln_likelihood": max_ln_likelihood,
        "n_prior_samples": n_prior,
    }


def _read_padded(dataset: Any, start: int, stop: int, size: int) -> jax.Array:
    """Read ``dataset[start:stop]``, padded to ``size`` rows by repeating the last.

    Examples
    --------
    >>> import numpy as np
    >>> from harv.samplers.rejection import _read_padded
    >>> _read_padded(np.arange(5.0), 3, 5, 4).tolist()
    [3.0, 4.0, 4.0, 4.0]
    >>> _read_padded(np.arange(6.0).reshape(3, 2), 2, 3, 2).tolist()
    [[4.0, 5.0], [4.0, 5.0]]
    """
    arr = np.asarray(dataset[start:stop])
    if arr.shape[0] < size:
        pad = np.repeat(arr[-1:], size - arr.shape[0], axis=0)
        arr = np.concatenate([arr, pad])
    return jnp.asarray(arr)


def _top_k_indices_impl(ln_likelihoods: jax.Array, k: int) -> jax.Array:
    """Indices of the ``k`` largest importance weights, at a static ``(k,)`` shape.

    Importance weights are ``exp(ln L - logsumexp(ln L))``, so the normalization
    is a per-run constant and ranking by ``ln L`` is identical to ranking by
    ``ln w``.  Selecting on the un-normalized log-likelihoods therefore needs no
    :func:`~jax.scipy.special.logsumexp`, and there is no intermediate
    normalized array to become ``NaN`` when every likelihood in a run is
    non-finite (``-inf - -inf``).  That degenerate case instead yields the first
    ``k`` indices, all with zero weight.

    Non-finite entries are mapped to ``-inf`` so they sort last regardless of
    the caller's ``ignore_non_finite`` setting.  :func:`jax.lax.top_k` sorts
    descending, so the returned indices are ordered by decreasing weight.

    Parameters
    ----------
    ln_likelihoods : jax.Array
        Marginal log-likelihood for every prior sample, shape ``(M,)``.
    k : int
        Number of samples to select.  Static, so the output shape is static.

    Returns
    -------
    jax.Array
        Integer indices into ``ln_likelihoods``, shape ``(k,)``.
    """
    ll = jnp.where(jnp.isfinite(ln_likelihoods), ln_likelihoods, -jnp.inf)
    return jax.lax.top_k(ll, k)[1]


# Jitted so XLA fuses the ``where`` into the ``top_k`` instead of materializing
# the masked copy -- 4 MB of temporary per call at M = 1e6, on a path that runs
# once per system.  Bound by direct call rather than ``functools.partial`` so
# the static type of the result stays a plain jitted callable.
_top_k_indices = jax.jit(_top_k_indices_impl, static_argnames=("k",))


def _accept_mask_impl(
    uniforms: jax.Array, ln_likelihoods: jax.Array, max_ln_likelihood: jax.Array
) -> jax.Array:
    """The rejection test ``u < exp(ln L - max ln L)``; a non-finite max accepts none.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from harv.samplers.rejection import _accept_mask
    >>> ll = jnp.log(jnp.array([1.0, 0.5, 0.1]))
    >>> _accept_mask(jnp.array([0.9, 0.4, 0.4]), ll, jnp.asarray(0.0)).tolist()
    [True, True, False]
    >>> _accept_mask(jnp.zeros(3), ll, jnp.asarray(jnp.nan)).tolist()
    [False, False, False]
    """
    weights = jnp.where(
        jnp.isfinite(max_ln_likelihood),
        jnp.exp(ln_likelihoods - max_ln_likelihood),
        jnp.zeros_like(ln_likelihoods),
    )
    return uniforms < weights


# Jitted for the streaming paths, which call it eagerly once per chunk: one
# dispatch instead of five. _rejection_step, itself jitted, calls the impl.
_accept_mask = jax.jit(_accept_mask_impl)


def _subsample_indices(
    key: jax.Array, n_accepted: int, max_posterior_samples: int | None
) -> np.ndarray | None:
    """Indices of the ``max_posterior_samples`` subsample, or ``None`` to keep all.

    One definition for both places that trim, so they pick the same rows:
    ``RejectionSampler._select_posterior_samples`` and
    :meth:`_LibraryStream.selected`. Drawn with NumPy, seeded from ``key``:
    ``jax.random.choice`` compiles for every new ``n_accepted``.

    Examples
    --------
    >>> import jax
    >>> from harv.samplers.rejection import _subsample_indices
    >>> _subsample_indices(jax.random.key(0), 5, 10) is None
    True
    >>> _subsample_indices(jax.random.key(0), 50, 3).shape
    (3,)
    """
    if max_posterior_samples is None or n_accepted <= max_posterior_samples:
        return None
    seed = np.asarray(jr.key_data(jr.fold_in(key, 3)))
    return np.random.default_rng(seed).choice(
        n_accepted, max_posterior_samples, replace=False
    )


def _resize_rows(values: jax.Array, n: int) -> jax.Array:
    """The first ``n`` rows of ``values``, which repeat if there are fewer.

    Done on the host, where a new length compiles nothing (nor does ``device_put``,
    unlike ``jnp.asarray``). Padding with real rows keeps every padded row valid
    wherever the real ones are.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from harv.samplers.rejection import _resize_rows
    >>> rows = jnp.array([3.0, 4.0, 5.0])
    >>> _resize_rows(rows, 4).tolist(), _resize_rows(rows, 2).tolist()
    ([3.0, 4.0, 5.0, 3.0], [3.0, 4.0])
    """
    if values.shape[0] == n:
        return values
    return jax.device_put(np.resize(np.asarray(values), (n, *values.shape[1:])))


def _pad_pow2(values: np.ndarray, fill: float) -> jax.Array:
    """``values`` padded with ``fill`` to the next power-of-two length, on device.

    An eager JAX op compiles once per input shape. Padding a length that changes
    every call to a power of two caps the compiles at O(log n).

    Examples
    --------
    >>> import numpy as np
    >>> from harv.samplers.rejection import _pad_pow2
    >>> _pad_pow2(np.arange(5), -1).tolist()
    [0, 1, 2, 3, 4, -1, -1, -1]
    >>> _pad_pow2(np.arange(0), 0).tolist()
    [0]
    """
    n = values.shape[0]
    size = 1 << max(n - 1, 0).bit_length()
    return jnp.asarray(np.pad(values, (0, size - n), constant_values=fill))


def _gather(
    prior_samples: dict[str, jax.Array], ln_likelihoods: jax.Array
) -> tuple[dict[str, jax.Array], jax.Array]:
    """Copy sharded sampler outputs onto one device, uncommitted.

    Sharded evaluation leaves them split across devices. They are gathered for
    the same reasons as in ``NumpyroSampler.run``: the eager ops that follow
    would each be a multi-device dispatch, and committed outputs could not seed
    a later multi-device run. Per value, not ``jax.tree.map``: tree utilities
    sort dict keys, and the key order is the parameters' declaration order in
    the returned ``Samples``. A no-op on one device.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from harv.samplers.rejection import _gather
    >>> rows, ll = {"period": jnp.array([3.0, 4.0])}, jnp.array([-1.0, -2.0])
    >>> _gather(rows, ll)[1] is ll  # one device: nothing to gather
    True
    """
    if jax.local_device_count() == 1:
        return prior_samples, ln_likelihoods
    return (
        {k: jax.device_put(jax.device_get(v)) for k, v in prior_samples.items()},
        jax.device_put(jax.device_get(ln_likelihoods)),
    )


def _fold_sums_impl(
    ln_likelihoods: jax.Array, sums: tuple[jax.Array, ...], ignore_non_finite: bool
) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    """Fold a chunk into ``(ln_s1, ln_s2, max ln L)``; also return its cleaned ln L.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from harv.samplers.rejection import _fold_sums
    >>> empty = (jnp.asarray(-jnp.inf),) * 3
    >>> ll, sums = _fold_sums(jnp.array([0.0, jnp.nan]), empty, True)
    >>> ll.tolist(), [float(v) for v in sums]
    ([0.0, -inf], [0.0, 0.0, 0.0])
    """
    ll = ln_likelihoods
    if ignore_non_finite:
        ll = jnp.where(jnp.isfinite(ll), ll, -jnp.inf)
    ln_s1, ln_s2, max_ll = sums
    return ll, (
        jnp.logaddexp(ln_s1, logsumexp(ll)),
        jnp.logaddexp(ln_s2, logsumexp(2.0 * ll)),
        # jnp.maximum, not max(): a NaN propagates, as over the whole library.
        jnp.maximum(max_ll, _max_or_nan(ll)),
    )


_fold_sums = jax.jit(_fold_sums_impl, static_argnames=("ignore_non_finite",))


def _fold_top_k_impl(
    columns: tuple[jax.Array, ...],
    ln_likelihoods: jax.Array,
    kept: tuple[tuple[jax.Array, ...], jax.Array] | None,
    sums: tuple[jax.Array, ...],
    top_k: int,
    ignore_non_finite: bool,
) -> tuple[tuple[tuple[jax.Array, ...], jax.Array], tuple[jax.Array, ...]]:
    """Fold a chunk into the kept top-k rows and the evidence sums, in one dispatch.

    Op by op this is several dispatches per parameter per chunk, which on a GPU
    took as long as the likelihood itself.
    """
    ll, sums = _fold_sums_impl(ln_likelihoods, sums, ignore_non_finite)

    def cut(cols: tuple[jax.Array, ...], ll: jax.Array) -> Any:
        if ll.shape[0] <= top_k:
            return cols, ll  # nothing can be dropped yet
        idx = _top_k_indices_impl(ll, top_k)
        return tuple(v[idx] for v in cols), ll[idx]

    # Cut the chunk to its own top-k first, so a whole chunk is never copied.
    columns, ll = cut(columns, ll)
    if kept is not None:  # kept rows first: they win ties
        columns = tuple(
            jnp.concatenate([old, new])
            for old, new in zip(kept[0], columns, strict=True)
        )
        columns, ll = cut(columns, jnp.concatenate([kept[1], ll]))
    return (columns, ll), sums


_fold_top_k = jax.jit(_fold_top_k_impl, static_argnames=("top_k", "ignore_non_finite"))


class _LibraryStream(NamedTuple):
    """Running reduction of a prior library that arrives in chunks.

    Used by ``run`` under ``max_samples_in_memory`` and by the HDF5 branch of
    ``run_with_samples``, so neither holds the whole library (spec §``run``).
    It keeps the sums behind :func:`_evidence_stats_from_sums` and the rows the
    selection can still return. With ``top_k`` those are the best ``top_k`` so
    far, earlier rows first on ties, which is what one :func:`_top_k_indices`
    over every row in arrival order picks. For rejection they are the rows that
    pass :func:`_accept_mask` against the running max, with their uniforms: the
    max only rises, so a failed row stays failed, and the row holding the max
    always passes (``u < 1``). After the last chunk the kept rows are exactly
    the rows the test accepts against the overall max, in arrival order.

    ``add`` returns a new stream; nothing is mutated. Its device work is one
    jitted fold (:func:`_fold_top_k` or :func:`_fold_sums`) plus, for rejection,
    the candidate gathers. Each compiles once per input shape, which decides
    where the kept rows live. The top-k rows stay on device, at fixed shapes once
    ``top_k`` rows are in. The rejection candidates change count every chunk,
    so they live on the host as NumPy arrays, one set per chunk in
    ``candidates``. Adding a chunk appends to that tuple, so earlier chunks are
    never copied; they are re-tested only when the max rises, and
    :meth:`selected` joins them once. Device work on them runs at power-of-two
    lengths (:func:`_pad_pow2`), O(log n) compiles per run rather than several
    per chunk.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from harv.samplers.rejection import _LibraryStream
    >>> stream = _LibraryStream(top_k=2, ignore_non_finite=False)
    >>> stream = stream.add({"a": jnp.array([0.0, 1.0])}, jnp.array([-3.0, -1.0]))
    >>> stream = stream.add({"a": jnp.array([2.0, 3.0])}, jnp.array([-2.0, -9.0]))
    >>> stream.selected()[0]["a"].tolist(), stream.n
    ([1.0, 2.0], 4)
    """

    top_k: int | None
    ignore_non_finite: bool
    # top-k: the kept rows, on device.
    rows: dict[str, Any] | None = None
    ln_likelihoods: Any = None
    # Rejection: (rows, ln L, uniforms) host arrays per chunk, in arrival order.
    candidates: tuple[tuple[dict[str, np.ndarray], np.ndarray, np.ndarray], ...] = ()
    ln_s1: Any = -np.inf
    ln_s2: Any = -np.inf
    max_ln_likelihood: Any = -np.inf
    n: int = 0

    def add(
        self,
        rows: dict[str, jax.Array],
        ln_likelihoods: jax.Array,
        uniforms: jax.Array | None = None,
    ) -> "_LibraryStream":
        """Fold in one chunk, with its rejection uniforms (``None`` for top-k)."""
        # Fixing the dtype of the initial Python floats saves a second compile.
        dtype = ln_likelihoods.dtype
        sums = tuple(
            jnp.asarray(v, dtype)
            for v in (self.ln_s1, self.ln_s2, self.max_ln_likelihood)
        )
        if self.top_k is None:
            ll, sums = _fold_sums(ln_likelihoods, sums, self.ignore_non_finite)
            merged = self._merge_candidates(
                rows, ll, cast("jax.Array", uniforms), sums[2]
            )
        else:
            # Tuples, not dicts: jit returns dicts with sorted keys, and the key
            # order is the parameters' declaration order.
            kept = None
            if self.rows is not None:
                kept = (tuple(self.rows[k] for k in rows), self.ln_likelihoods)
            (columns, ll), sums = _fold_top_k(
                tuple(rows.values()),
                ln_likelihoods,
                kept,
                sums,
                self.top_k,
                self.ignore_non_finite,
            )
            merged = self._replace(
                rows=dict(zip(rows, columns, strict=True)), ln_likelihoods=ll
            )
        return merged._replace(
            ln_s1=sums[0],
            ln_s2=sums[1],
            max_ln_likelihood=sums[2],
            n=self.n + int(ln_likelihoods.shape[0]),
        )

    def fold(
        self,
        chunks: Iterable[tuple[int, dict[str, jax.Array], jax.Array]],
        rej_key: jax.Array,
        n_requested_samples: int | None = None,
    ) -> "_LibraryStream":
        """Add ``(index, rows, ln L)`` chunks until enough rows are accepted.

        A chunk's rejection uniforms come from ``fold_in(rej_key, index)``. Pass
        ``chunks`` as a generator expression: it holds no chunk while the next is
        computed, and :meth:`ready` waits for each, so one is live at a time.
        """
        stream = self
        for i, rows, ll in chunks:
            uniforms = None
            if self.top_k is None:
                uniforms = jr.uniform(jr.fold_in(rej_key, i), ll.shape)
            stream = stream.add(rows, ll, uniforms).ready()
            del rows, ll, uniforms
            if (
                n_requested_samples is not None
                and stream.n_accepted >= n_requested_samples
            ):
                break
        return stream

    def _merge_candidates(
        self,
        rows: dict[str, jax.Array],
        ll: jax.Array,
        uniforms: jax.Array,
        max_ll: jax.Array,
    ) -> "_LibraryStream":
        # The chunk's survivors, tested at the chunk's own (fixed) shape and
        # gathered at a power-of-two length.
        idx = np.flatnonzero(_accept_mask(uniforms, ll, max_ll))
        pad = _pad_pow2(idx, 0)
        cols = [np.asarray(v[pad])[: idx.size] for v in (*rows.values(), ll, uniforms)]
        *new_rows, new_ll, new_u = cols
        kept = self.candidates
        # Re-test the kept chunks only when the max moved (a NaN max compares
        # unequal, so it re-tests too, and accepts nothing).
        if kept and float(max_ll) != float(self.max_ln_likelihood):
            kept = self._retest(kept, max_ll)
        # Empty chunks stay: they keep the column names for a run that accepts
        # nothing. ponytail: under a flat likelihood nearly every row passes the
        # test, so the candidates can grow to about the whole library. Reservoir
        # sampling would bound them if that becomes a problem.
        chunk = (dict(zip(rows, new_rows, strict=True)), new_ll, new_u)
        return self._replace(candidates=(*kept, chunk))

    @staticmethod
    def _retest(
        chunks: tuple[tuple[dict[str, np.ndarray], np.ndarray, np.ndarray], ...],
        max_ll: jax.Array,
    ) -> tuple[tuple[dict[str, np.ndarray], np.ndarray, np.ndarray], ...]:
        # One device call over every kept ln L and u (copying two columns, and
        # only when the max rises), then each chunk keeps its slice of the mask.
        # Padding with u = 1 and ln L = -inf adds rows that never pass.
        ll = np.concatenate([c[1] for c in chunks])
        u = np.concatenate([c[2] for c in chunks])
        keep = np.asarray(
            _accept_mask(_pad_pow2(u, 1.0), _pad_pow2(ll, -np.inf), max_ll)
        )[: ll.size]
        splits = np.cumsum([c[1].size for c in chunks])[:-1]
        return tuple(
            chunk  # every row still passes: the chunk is not copied
            if k.all()
            else ({n: v[k] for n, v in chunk[0].items()}, chunk[1][k], chunk[2][k])
            for chunk, k in zip(chunks, np.split(keep, splits), strict=True)
        )

    def selected(
        self, max_posterior_samples: int | None = None, key: jax.Array | None = None
    ) -> tuple[dict[str, jax.Array], jax.Array]:
        """The kept rows and their log-likelihoods, as device arrays.

        With ``max_posterior_samples`` (and the run's ``key``), only its
        subsample is copied to the device (:func:`_subsample_indices`, the rows
        ``_select_posterior_samples`` would pick), so a broad posterior's
        candidates never all land there.
        """
        if self.top_k is not None:  # max_posterior_samples cannot be set
            rows = cast("dict[str, Any]", self.rows)
            return {k: jnp.asarray(v) for k, v in rows.items()}, jnp.asarray(
                self.ln_likelihoods
            )
        chunks = self.candidates
        ll = np.concatenate([c[1] for c in chunks])
        idx = None
        if max_posterior_samples is not None:
            idx = _subsample_indices(
                cast("jax.Array", key), ll.size, max_posterior_samples
            )
        pick = slice(None) if idx is None else idx
        # One column at a time, so only one is ever held twice on the host.
        # device_put, not jnp.asarray, which compiles for each new length.
        rows = {
            k: jax.device_put(np.concatenate([c[0][k] for c in chunks])[pick])
            for k in chunks[0][0]
        }
        return rows, jax.device_put(ll[pick])

    @property
    def n_accepted(self) -> int:
        """Rows that pass the rejection test against the running max so far.

        A host-side count: the candidates are already host arrays.
        """
        return sum(ll.size for _, ll, _ in self.candidates)

    def ready(self) -> "_LibraryStream":
        """Wait for the device work behind this stream, then return it.

        Dispatch is asynchronous and nothing on the top-k path syncs, so a loop
        that does not wait queues the next chunks before this one is reduced,
        and several chunks are live at once. Only the device state is waited on:
        the rejection candidates are already host arrays, and walking them all
        on every chunk would cost O(chunks).
        """
        jax.block_until_ready(
            (
                self.rows,
                self.ln_likelihoods,
                self.ln_s1,
                self.ln_s2,
                self.max_ln_likelihood,
            )
        )
        return self

    def evidence_stats(self) -> dict[str, Any]:
        """Evidence statistics of every row added so far."""
        return _evidence_stats_from_sums(
            self.ln_s1, self.ln_s2, self.max_ln_likelihood, self.n
        )


def _doubling_chunk_sizes(n_total: int, batch_size: int, cap: int | None) -> list[int]:
    """Chunk sizes for ``n_requested_samples`` (spec §Iterative rejection).

    Chunk ``i`` has ``min(batch_size * 2**i, cap, remaining)`` rows. With
    ``cap=None`` the cap is ``2**20`` rounded down to a multiple of
    ``batch_size`` (at least ``batch_size``).

    Examples
    --------
    >>> from harv.samplers.rejection import _doubling_chunk_sizes
    >>> _doubling_chunk_sizes(2000, 100, 400)
    [100, 200, 400, 400, 400, 400, 100]
    >>> _doubling_chunk_sizes(5, 100, None)
    [5]
    >>> _doubling_chunk_sizes(10**7, 100_000, None)[:6]
    [100000, 200000, 400000, 800000, 1000000, 1000000]
    """
    if cap is None:
        cap = max(batch_size, (1 << 20) // batch_size * batch_size)
    sizes: list[int] = []
    size, remaining = batch_size, n_total
    while remaining > 0:
        sizes.append(min(size, cap, remaining))
        remaining -= sizes[-1]
        size *= 2
    return sizes


def _iterative_metadata(
    n_requested_samples: int | None, n_accepted: int, n_prior: int
) -> dict[str, int]:
    """``n_prior_samples`` metadata for an iterative run, warning on a shortfall.

    Empty without ``n_requested_samples`` (spec §Iterative rejection).

    Examples
    --------
    >>> from harv.samplers.rejection import _iterative_metadata
    >>> _iterative_metadata(None, 3, 100), _iterative_metadata(3, 3, 100)
    ({}, {'n_prior_samples': 100})
    """
    if n_requested_samples is None:
        return {}
    if n_accepted < n_requested_samples:
        msg = (
            f"n_requested_samples={n_requested_samples}, but only {n_accepted} of "
            f"{n_prior} prior draws were accepted. Draw a larger prior library "
            "(n_prior_samples), or draw the posterior with "
            "NumpyroSampler(prior, model).run(data, init_samples=samples), using "
            "these as a warm start."
        )
        warnings.warn(msg, UserWarning, skip_file_prefixes=_CALLER_FRAME_SKIP)
    return {"n_prior_samples": n_prior}


def _validate_selection_policy(
    max_posterior_samples: int | None,
    top_k: int | None,
    n_requested_samples: int | None = None,
) -> None:
    """Reject conflicting output-shape policies at the entry point.

    ``max_posterior_samples`` caps a data-dependent rejection result; ``top_k``
    fixes the output length exactly; ``n_requested_samples`` grows the library
    until that many are accepted.  Combining any two is always a mistake, and
    it is worth catching before the likelihood evaluation rather than after.

    Parameters
    ----------
    max_posterior_samples : int | None
        The rejection-path cap.
    top_k : int | None
        The top-K-by-weight output length.
    n_requested_samples : int | None
        The iterative-rejection target.

    Raises
    ------
    ValueError
        If more than one is set, or if ``top_k`` or ``n_requested_samples``
        is not positive.

    Examples
    --------
    >>> from harv.samplers.rejection import _validate_selection_policy
    >>> _validate_selection_policy(None, None, 10)
    >>> _validate_selection_policy(None, None, 0)
    Traceback (most recent call last):
    ...
    ValueError: n_requested_samples must be a positive integer, got 0.
    """
    given = {
        "max_posterior_samples": max_posterior_samples,
        "top_k": top_k,
        "n_requested_samples": n_requested_samples,
    }
    if sum(v is not None for v in given.values()) > 1:
        msg = (
            "max_posterior_samples, top_k and n_requested_samples are mutually "
            "exclusive: the first caps a data-dependent rejection result, the "
            "second fixes the output length exactly, the third grows the "
            "library until that many are accepted. Pass only one; got "
            + ", ".join(f"{k}={v}" for k, v in given.items() if v is not None)
            + "."
        )
        raise ValueError(msg)
    for name, value in (("top_k", top_k), ("n_requested_samples", n_requested_samples)):
        if value is not None and value < 1:
            msg = f"{name} must be a positive integer, got {value}."
            raise ValueError(msg)


def _describe_prior(d: Any) -> tuple[str, str]:
    """Return ``(distribution_name, unit)`` for a prior entry, for :meth:`summary`.

    Handles :class:`~harv.distributions.QuantityDistribution` wrappers (which
    carry a unit), bare numpyro distributions (dimensionless), and
    ``LinearPriorCallable`` entries (callables that produce a ``Normal`` at
    sampling time, e.g. :class:`~harv.models.priors.PeriodDependentKPrior`).
    Only ``QuantityDistribution`` exposes a unit; everything else reports ``"-"``.
    """
    if isinstance(d, QuantityDistribution):
        return type(d.distribution).__name__, (str(d.unit) or "-")
    if isinstance(d, JointPrior):
        name, _ = _describe_prior(d.distribution)
        return f"{name}{d.names}", "-"  # per-name units: see _nonlinear_unit
    # Bare numpyro distribution or a LinearPriorCallable: the class name is the
    # most useful label, and the unit (if any) is only resolved at call time.
    return type(d).__name__, "-"


def _describe_extension(ext: Any) -> str:
    """Short label for an extension, e.g. ``"Jitter(km/s)"``."""
    name = type(ext).__name__
    unit = getattr(ext, "obs_unit", None)
    return f"{name}({unit})" if unit else name


def _fmt_table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> list[str]:
    """Format an aligned, indented ASCII table (header row + data rows)."""
    all_rows = [header, *rows]
    widths = [max(len(r[i]) for r in all_rows) for i in range(len(header))]
    lines: list[str] = []
    for r in all_rows:
        cells = [r[i].ljust(widths[i]) for i in range(len(header))]
        lines.append(("  " + "  ".join(cells)).rstrip())
    return lines


@final
class RejectionSampler(AbstractSampler):
    """Rejection sampler for Keplerian orbital parameters.

    Implements rejection sampling with analytic marginalization over linear
    parameters. Configure once, then call :meth:`run` with each dataset.

    Parameters
    ----------
    prior
        Prior distributions for nonlinear (and optionally linear) parameters.
    model
        Fully constructed model template (no data, no linear_priors).
    marginalized_names
        Linear parameter names to analytically marginalize. If None, all
        Gaussian linear parameters are auto-classified for marginalization.
    batch_size
        Number of samples to process per batch. Smaller values use less memory
        but may be slower. Default: 100_000.
    min_evidence_ess
        Evidence effective sample size (``ln_Z_int_ess``) below which a run is
        reported as under-resolved and :meth:`run` emits a ``UserWarning``.
        Default: :data:`~harv.samplers.samples.MIN_EVIDENCE_ESS` (3.0); see
        that constant for what the number means. Set ``0.0`` to silence the
        check, or raise it to be told about marginal runs.
    max_samples_in_memory
        Most prior draws :meth:`run` holds at once. With more, it draws and
        evaluates the library in chunks of this size and keeps only running
        sums and the rows it may return, so the results are exact for the
        library drawn, though a chunked library is a different draw than an
        unchunked one with the same key. Must be a positive multiple of
        ``batch_size``. Default ``None``: no limit, the whole library at once.
        :meth:`run_with_samples` ignores it. With ``n_requested_samples`` it
        is only the chunk cap. See ``docs/spec.md`` §``run``.
    skip_negligible_samples
        Skip the exact prior calculation for prior samples whose likelihood is
        provably negligible. They still count as prior samples, and the posterior
        samples and evidence don't change in practice. Negligible means at least a
        factor of ``e^-40`` below the best likelihood found, shown by a cheap upper
        bound, and with ``top_k`` also below the ``top_k`` best. Has no effect on a
        model with nothing expensive to skip. With ``ThieleInnesRV``, whose
        calculation is cheap, it makes non-detections about 1.4 times slower.
        Default: ``True``. See ``docs/spec.md`` §Algorithm.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from unxt import Q
    >>> from harv import RejectionSampler, RVData, RVModel, StandardRV
    >>> data = RVData(
    ...     time=Q(jnp.linspace(0, 100, 5), "day"),
    ...     rv=Q(jnp.zeros(5), "km/s"),
    ...     rv_err=Q(jnp.full(5, 1.0), "km/s"),
    ... )
    >>> prior = StandardRV().default_prior(
    ...     period_min=Q(2.0, "day"),
    ...     period_max=Q(1000.0, "day"),
    ...     sigma_K0=Q(30.0, "km/s"),
    ...     sigma_v0=Q(50.0, "km/s"),
    ... )
    >>> sampler = RejectionSampler(prior, RVModel())
    >>> samples = sampler.run(data, key=jax.random.key(0), n_prior_samples=10_000)
    >>> samples.n_samples > 0
    True

    Hold at most 5,000 draws at a time:

    >>> sampler = RejectionSampler(
    ...     prior, RVModel(), batch_size=1000, max_samples_in_memory=5000
    ... )
    >>> samples = sampler.run(
    ...     data, key=jax.random.key(0), n_prior_samples=20_000, top_k=16
    ... )
    >>> samples.n_samples, samples.metadata["n_prior_samples"]
    (16, 20000)
    """

    batch_size: int = eqx.field(static=True, default=100_000)
    min_evidence_ess: float = eqx.field(static=True, default=MIN_EVIDENCE_ESS)
    max_samples_in_memory: int | None = eqx.field(static=True, default=None)
    skip_negligible_samples: bool = eqx.field(static=True, default=True)

    def __check_init__(self) -> None:
        """Require ``max_samples_in_memory`` to be a multiple of ``batch_size``."""
        cap = self.max_samples_in_memory
        if cap is not None and not (
            isinstance(cap, numbers.Integral)
            and not isinstance(cap, bool)
            and cap >= 1
            and cap % self.batch_size == 0
        ):
            msg = (
                "max_samples_in_memory must be a positive integer multiple of "
                f"batch_size ({self.batch_size}), got {cap!r}."
            )
            raise ValueError(msg)

    def summary(self) -> str:
        """Return a plain-ASCII summary of this sampler's model and parameters.

        The summary reports the model and parameterization, the active
        extensions, and -- crucially -- how the rejection sampler will treat each
        parameter:

        - **Nonlinear** parameters (orbital params plus any nonlinear extension
          params such as ``jitter``) are always sampled explicitly.
        - **Linear** parameters are classified as ``marginalized`` (analytically
          integrated out), ``sampled`` (a non-Gaussian linear prior that cannot
          be marginalized, e.g. a ``HalfNormal`` parallax), or
          ``sampled (could marg.)`` (a Gaussian/linear prior that *could* be
          marginalized but is excluded via :attr:`marginalized_names`).

        Each row also shows the prior-distribution type and unit.  This is an
        introspection helper only: it runs no sampling and emits no warnings.

        Returns
        -------
        str
            The formatted summary.  Print it with ``print(sampler.summary())``.

        Examples
        --------
        >>> from unxt import Q
        >>> import harv.models as hm
        >>> from harv import RejectionSampler
        >>> from harv.models.rv import RVModel
        >>> prior = hm.StandardRV().default_prior(
        ...     period_min=Q(2.0, "day"),
        ...     period_max=Q(1000.0, "day"),
        ...     sigma_K0=Q(30.0, "km/s"),
        ...     sigma_v0=Q(50.0, "km/s"),
        ... )
        >>> sampler = RejectionSampler(prior, RVModel())
        >>> text = sampler.summary()
        >>> "RVModel" in text and "marginalized" in text
        True
        >>> "rv_semiamp" in text and "period" in text
        True
        """
        # Resolve the model/prior bundle the same way ``run`` does, but never in
        # verbose mode: introspection must be side-effect-free, and the table
        # below already surfaces the marginalization classification.
        prepared = _prepare_sampler_model(
            self.prior, self.model, self.marginalized_names
        )

        # Nonlinear parameters: always sampled explicitly (base + extension).
        nonlinear_rows: list[tuple[str, ...]] = []
        for name, d in self.prior.nonlinear_priors.items():
            dist_name, _ = _describe_prior(d)
            nonlinear_rows.append((name, dist_name, _nonlinear_unit(d, name) or "-"))
        for name, d in prepared.nonlinear_extension_priors.items():
            dist_name, unit = _describe_prior(d)
            nonlinear_rows.append((f"{name} (ext)", dist_name, unit))

        # Linear parameters: classify marginalized vs explicitly sampled.
        eff_linear = prepared.effective_linear_prior or {}
        explicit = set(
            _explicit_linear_names(eff_linear, prepared.effective_marginalized_names)
        )
        pinned = pinned_linear_names(dict(eff_linear))
        linear_rows: list[tuple[str, ...]] = []
        n_marginalized = 0
        n_tied = 0
        # Each row renders the parameter's role (see `classify_linear_prior`),
        # which owns the precedence between these cases, plus the one thing the
        # role cannot know: whether the *user* excluded a marginalizable name
        # via `marginalized_names`.
        _status = {
            LinearRole.EXPLICIT: "sampled",
            LinearRole.PINNED: "sampled (read by prior)",
            LinearRole.FIXED: "sampled (could marg.)",
            LinearRole.MARGINALIZED: "sampled (could marg.)",
        }
        for name, d in eff_linear.items():
            dist_name, unit = _describe_prior(d)
            if isinstance(d, TiedPrior):
                status = f"tied to {d.source}"
                n_tied += 1
            elif name not in explicit:
                status = "marginalized"
                n_marginalized += 1
            else:
                status = _status[
                    classify_linear_prior(d, name=name, pinned_names=pinned)
                ]
            linear_rows.append((name, status, dist_name, unit))

        # Sampled = all nonlinear params + the linear params neither marginalized
        # nor tied (a tied parameter is derived from its source).
        n_sampled = len(nonlinear_rows) + len(linear_rows) - n_marginalized - n_tied

        bar = "=" * 60
        lines: list[str] = [bar, type(self).__name__, bar]
        lines.extend(self._summary_header_lines())
        lines.append(
            f"{'parameters'.ljust(16)} {n_sampled} sampled, "
            f"{n_marginalized} marginalized" + (f", {n_tied} tied" if n_tied else "")
        )

        if nonlinear_rows:  # a null model without jitter has none
            lines.append("")
            lines.append("Nonlinear parameters (sampled)")
            lines.extend(_fmt_table(("name", "prior", "unit"), nonlinear_rows))

        if linear_rows:
            lines.append("")
            lines.append("Linear parameters")
            lines.extend(_fmt_table(("name", "status", "prior", "unit"), linear_rows))

        lines.append("")
        lines.append("status legend: marginalized = integrated out analytically;")
        lines.append("  sampled = drawn explicitly (prior cannot be marginalized);")
        lines.append(
            "  sampled (read by prior) = marginalizable, but another prior's "
            "callable reads its value"
        )
        lines.append(
            "  sampled (could marg.) = marginalizable but excluded via "
            "marginalized_names"
        )
        return "\n".join(lines)

    def _summary_header_lines(self) -> list[str]:
        """Model / parameterization / extension metadata lines for :meth:`summary`."""

        def _kv(label: str, value: str) -> str:
            return f"{label.ljust(16)} {value}"

        model = self.model
        if isinstance(model, JointModel):
            comp_descs = []
            for comp_name, comp in model.components.items():
                param = getattr(comp, "parameterization", None)
                pname = type(param).__name__ if param is not None else "-"
                comp_descs.append(f"{comp_name}={type(comp).__name__}({pname})")
            ext_map = cast("dict[str, tuple[Any, ...]]", self.get_extensions())
            ext_descs = [
                f"{comp_name}: " + ", ".join(_describe_extension(e) for e in exts)
                for comp_name, exts in ext_map.items()
                if exts
            ]
            return [
                _kv("model", "JointModel"),
                _kv("components", ", ".join(comp_descs)),
                _kv("extensions", "; ".join(ext_descs) if ext_descs else "(none)"),
            ]

        param = getattr(model, "parameterization", None)
        exts = model.extensions
        ext_str = ", ".join(_describe_extension(e) for e in exts) if exts else "(none)"
        return [
            _kv("model", type(model).__name__),
            _kv(
                "parameterization",
                type(param).__name__ if param is not None else "-",
            ),
            _kv("extensions", ext_str),
        ]

    def run(
        self,
        data: InputData,
        *,
        key: jax.Array,
        n_prior_samples: int,
        n_requested_samples: int | None = None,
        max_posterior_samples: int | None = None,
        top_k: int | None = None,
        ignore_non_finite: bool = False,
        return_logprobs: bool = False,
        return_evidence_stats: bool = False,
    ) -> Samples:
        """Run rejection sampling, or top-K-by-weight selection.

        Parameters
        ----------
        data
            Observed data: an :class:`~harv.data.AbstractData` subclass
            (e.g. :class:`~harv.data.RVData`,
            :class:`~harv.data.AlongScanAstrometryData`) for single-component
            models, or an :class:`~harv.data.AbstractDatasetContainer`
            (e.g. :class:`~harv.data.SystemData`,
            :class:`~harv.data.SourceData`) for :class:`~harv.JointModel`.
        n_prior_samples
            Number of samples to draw from the prior; with
            ``n_requested_samples``, the most the run may draw.
        n_requested_samples
            If set, draw the prior library in chunks whose sizes double
            (``batch_size``, ``2 * batch_size``, ..., capped at
            ``max_samples_in_memory`` or about ``2**20``) and stop once this
            many samples are accepted, returning exactly this many. The rows
            are an exact rejection sample of the library drawn, whose size is
            recorded in ``metadata["n_prior_samples"]``. If ``n_prior_samples``
            draws accept fewer, returns them all with a ``UserWarning``.
            Mutually exclusive with ``top_k`` and ``max_posterior_samples``.
            See ``docs/spec.md`` §Iterative rejection.
        max_posterior_samples
            Maximum number of posterior samples to return. If None, returns all
            accepted samples. Mutually exclusive with ``top_k``.
        top_k
            If set, skip rejection entirely and return exactly ``top_k``
            samples: the prior draws with the largest importance weights,
            ordered by decreasing weight. The output length is then independent
            of how constraining the data are, which is what population-scale
            loops need -- rejection returns ~1000 rows for an unconstrained
            system and 1 for a well-constrained one. Raises ``ValueError`` if
            ``top_k`` exceeds the prior library size, since a short return
            would defeat the fixed-shape contract.

            The returned samples are **weighted**, not equal-weight posterior
            draws; read the weights via ``samples["weight"]`` and see
            ``docs/sharp-bits.md``. Setting ``top_k`` implies
            ``return_logprobs=True`` and ``return_evidence_stats=True``,
            because the weight column is reconstructed from them. Default
            ``None`` (ordinary rejection).
        key
            PRNG key, e.g. ``jax.random.key(0)``.  Required: harv never draws
            entropy of its own, so a run is reproducible from its key alone.
        ignore_non_finite
            If ``True``, any ``NaN`` or infinite log-likelihood values are
            treated as rejected samples by replacing them with ``-inf`` before
            the rejection step. If ``False`` (default), non-finite values are
            left unchanged. On the ``top_k`` path non-finite log-likelihoods
            always sort last, so the selected rows are the same either way,
            but without this flag a ``NaN`` makes the evidence statistics
            (``ln_Z_int``, and with it ``Samples["weight"]``) ``NaN``.
        return_logprobs
            If ``True``, store per-sample log-probabilities on the returned
            :class:`~harv.samplers.samples.Samples`: ``ln_likelihood`` (the
            marginal log-likelihood) and ``ln_prior`` (the summed nonlinear
            prior log-density).  These enable :meth:`Samples.map_sample` and
            the :attr:`Samples.ln_posterior` property.  Default ``False``.
        return_evidence_stats
            If ``True``, add prior-Monte-Carlo evidence statistics to the
            returned ``Samples.metadata``: ``ln_Z_int``, ``ln_Z_int_mcse``,
            ``ln_Z_int_ess``, ``max_ln_likelihood`` and ``n_prior_samples``.
            ``ln_Z_int_ess`` is the Kish effective sample size of the
            importance weights over the full prior library -- the diagnostic
            for whether the library resolved this posterior at all. Default
            ``False``.

        Returns
        -------
            Posterior samples container.

        Raises
        ------
        ValueError
            If more than one of ``max_posterior_samples``, ``top_k`` and
            ``n_requested_samples`` is set, if ``top_k`` or
            ``n_requested_samples`` is not positive, or if ``top_k`` exceeds
            ``max_samples_in_memory``.

        Examples
        --------
        Stop once 50 samples are accepted, drawing at most 10**6:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> from unxt import Q
        >>> from harv import RejectionSampler, RVData, RVModel, StandardRV
        >>> data = RVData(
        ...     time=Q(jnp.linspace(0, 100, 5), "day"),
        ...     rv=Q(jnp.zeros(5), "km/s"),
        ...     rv_err=Q(jnp.full(5, 1.0), "km/s"),
        ... )
        >>> prior = StandardRV().default_prior(
        ...     period_min=Q(2.0, "day"),
        ...     period_max=Q(1000.0, "day"),
        ...     sigma_K0=Q(30.0, "km/s"),
        ...     sigma_v0=Q(50.0, "km/s"),
        ... )
        >>> sampler = RejectionSampler(prior, RVModel(), batch_size=1000)
        >>> samples = sampler.run(
        ...     data,
        ...     key=jax.random.key(0),
        ...     n_prior_samples=10**6,
        ...     n_requested_samples=50,
        ... )
        >>> samples.n_samples, samples.metadata["n_prior_samples"] < 10**6
        (50, True)
        """
        _validate_data(data, self.model)
        data = _drop_reference(data)
        _validate_selection_policy(max_posterior_samples, top_k, n_requested_samples)
        cap = self.max_samples_in_memory
        if top_k is not None and cap is not None and top_k > cap:
            msg = (
                f"top_k={top_k} exceeds max_samples_in_memory={cap}: the kept "
                "rows alone would outgrow the memory bound. Raise "
                "max_samples_in_memory or lower top_k."
            )
            raise ValueError(msg)

        prepared = _prepare_sampler_model(
            self.prior,
            self.model,
            self.marginalized_names,
            verbose=self.verbose,
        )

        sample_key, rej_key = jr.split(key)
        # Everything _sample_prior_and_evaluate_batched takes after (model, key, n).
        rest = (
            prepared.nonlinear_extension_priors,
            prepared.effective_linear_prior or {},
            prepared.effective_marginalized_names,
            data,
        )

        def draw(key: jax.Array, n: int) -> tuple[dict[str, jax.Array], jax.Array]:
            evaluate = functools.partial(
                self._sample_prior_and_evaluate_batched, prepared.model, key, n, *rest
            )
            return self._screen(evaluate, n, prepared, data, top_k)

        evidence_stats = None
        if n_requested_samples is None and (cap is None or n_prior_samples <= cap):
            prior_samples, ln_likelihoods = draw(sample_key, n_prior_samples)
        else:
            # Chunked (spec §run), or doubling chunks that stop early (spec
            # §Iterative rejection). The chunk index is folded into sample_key
            # and rej_key, never key: fold_in(key, 2) and (key, 3) are taken
            # below. Equal chunks share one compiled shape. The last is drawn at
            # its own size, which _sample_prior_and_evaluate_batched pads to a
            # multiple of batch_size and slices back (not masks: padded rows set
            # to -inf could tie with real -inf rows in top_k): one more compile,
            # and fewer than batch_size wasted draws. A sharded chunk is not
            # gathered; the stream copies out only the rows it keeps, and
            # _finalize_posterior gathers those.
            if n_requested_samples is None:
                cap = cast("int", cap)
                n_full, rem = divmod(n_prior_samples, cap)
                sizes = [cap] * n_full + ([rem] if rem else [])
            else:
                sizes = _doubling_chunk_sizes(n_prior_samples, self.batch_size, cap)
            stream = _LibraryStream(top_k=top_k, ignore_non_finite=ignore_non_finite)
            stream = stream.fold(
                (
                    (i, *draw(jr.fold_in(sample_key, i), n_i))
                    for i, n_i in enumerate(sizes)
                ),
                rej_key,
                n_requested_samples,
            )
            prior_samples, ln_likelihoods = stream.selected(
                n_requested_samples or max_posterior_samples, key
            )
            evidence_stats = stream.evidence_stats()
            rej_key = None  # the stream has already accepted the rows

        return self._finalize_posterior(
            data=data,
            prepared=prepared,
            prior_samples=prior_samples,
            ln_likelihoods=ln_likelihoods,
            rej_key=rej_key,
            key=key,
            ignore_non_finite=ignore_non_finite,
            max_posterior_samples=max_posterior_samples,
            top_k=top_k,
            return_logprobs=return_logprobs,
            return_evidence_stats=return_evidence_stats,
            evidence_stats=evidence_stats,
            n_requested_samples=n_requested_samples,
        )

    def _finalize_posterior(
        self,
        *,
        data: Any,
        prepared: _PreparedSamplerModel,
        prior_samples: dict[str, jax.Array],
        ln_likelihoods: jax.Array,
        rej_key: jax.Array | None,
        key: jax.Array,
        ignore_non_finite: bool,
        max_posterior_samples: int | None,
        top_k: int | None,
        return_logprobs: bool,
        return_evidence_stats: bool,
        evidence_stats: dict[str, Any] | None = None,
        n_requested_samples: int | None = None,
    ) -> Samples:
        """Shared downstream: select -> linear -> Samples assembly.

        Both :meth:`run` and :meth:`run_with_samples` call this once the
        flat ``prior_samples`` dict and matching ``ln_likelihoods`` array
        have been produced.  ``key`` seeds the linear-sampling and
        max-posterior-samples subsamples (via :func:`jax.random.fold_in`);
        ``rej_key`` seeds the per-sample uniform draws.

        Selection follows one of two mutually exclusive policies: rejection
        (the default, a data-dependent output length) or top-K by importance
        weight when ``top_k`` is set (a static output length).  ``top_k``
        forces ``return_logprobs`` and ``return_evidence_stats`` on, because
        the ``Samples["weight"]`` derived key is reconstructed from
        ``ln_likelihood`` plus the ``ln_Z_int`` / ``n_prior_samples``
        metadata.

        The streaming paths (chunked :meth:`run`, HDF5 :meth:`run_with_samples`)
        pass the rows a :class:`_LibraryStream` kept rather than the library,
        with its ``evidence_stats`` in place of the statistics computed from
        ``ln_likelihoods``. On the rejection path those rows are already the
        accepted set, capped at ``max_posterior_samples``, which ``rej_key=None``
        says.

        With ``n_requested_samples`` the rows are already the final ones; it
        only records ``metadata["n_prior_samples"]`` and warns if fewer than
        requested were accepted (spec §Iterative rejection).
        """
        prior_samples, ln_likelihoods = _gather(prior_samples, ln_likelihoods)
        model = prepared.model
        nonlinear_extension_priors = prepared.nonlinear_extension_priors
        effective_linear_prior = prepared.effective_linear_prior or {}
        effective_marginalized_names = prepared.effective_marginalized_names
        linear_extension_names = prepared.linear_extension_names

        # A stream (which comes with its evidence_stats) has already done this.
        if ignore_non_finite and evidence_stats is None:
            ln_likelihoods = jnp.where(
                jnp.isfinite(ln_likelihoods), ln_likelihoods, -jnp.inf
            )

        accepted_nonlinear, accepted_log_likelihood = self._select_posterior_samples(
            prior_samples=prior_samples,
            ln_likelihoods=ln_likelihoods,
            rej_key=rej_key,
            key=key,
            max_posterior_samples=max_posterior_samples,
            top_k=top_k,
        )

        linear_key = jr.fold_in(key, 2)
        # TODO: support oversampling of linear parameters?
        # Rows are counted from the log-likelihoods: a model with nothing to sample
        # (e.g. the RV null model without jitter) has an empty sample dict.
        n_accepted = int(accepted_log_likelihood.shape[0])
        # The per-row work below runs at a padded length, so that few lengths ever
        # compile. A fixed output size needs no padding past it.
        fixed_sizes = (top_k, max_posterior_samples, n_requested_samples)
        size = min([_padded_size(n_accepted), *(n for n in fixed_sizes if n)])
        linear_samples = self._sample_linear_parameters(
            model,
            linear_key,
            accepted_nonlinear,
            effective_marginalized_names,
            data,
            effective_linear_prior,
            n_samples=n_accepted,
            padded_size=size,
        )

        base_names = model._base_nonlinear_names()
        unit_priors = _unit_priors(self.prior, model)
        _warn_block_correlation(
            model,
            _wrap_unit_values(accepted_nonlinear, unit_priors, base_names),
            data,
            effective_linear_prior,
            effective_marginalized_names,
        )

        # Build nonlinear dict as Quantities with units from the prior.
        # Base orbital params come from prior.nonlinear_priors.
        # Extension nonlinear params (e.g. jitter) come from the prepared model-key map.
        _all_nl_priors: dict[str, Any] = dict(self.prior.nonlinear_priors)
        _all_nl_priors.update(nonlinear_extension_priors)

        nonlinear_q: dict[str, AbstractQuantity] = {}
        for k, v in accepted_nonlinear.items():
            if k not in _all_nl_priors:
                continue
            nonlinear_q[k] = Q(v, _nonlinear_unit(_all_nl_priors[k], k) or "")

        # time_ref is uniformly exposed by both AbstractData and
        # AbstractDatasetContainer; no branching needed.
        time_ref = data.time_ref

        metadata: dict[str, Any] = {}

        if time_ref is not None:
            # Strip to a plain Python float so a JAX-traced array never lands in a
            # static metadata dict (which would trigger an equinox UserWarning).
            _t_unit = str(time_ref.unit)
            metadata["time_ref"] = float(ustrip(_t_unit, time_ref))
            metadata["time_ref_unit"] = _t_unit

        # Always assess resolution (cheap: a few reductions over log-likelihoods
        # already in memory) so the under-resolution warning fires even when the
        # caller did not ask to keep the full evidence statistics.
        # n_prior_samples is already a Python int; the rest are JAX scalars.
        if evidence_stats is None:
            evidence_stats = _prior_monte_carlo_evidence_stats(ln_likelihoods)
        evidence_meta = {
            k: v if isinstance(v, int) else float(v) for k, v in evidence_stats.items()
        }
        well_resolved, resolution_msg = _assess_resolution(
            n_prior=int(evidence_meta["n_prior_samples"]),
            n_accepted=n_accepted,
            evidence_ess=evidence_meta["ln_Z_int_ess"],
            max_ln_likelihood=evidence_meta["max_ln_likelihood"],
            min_evidence_ess=self.min_evidence_ess,
        )
        if not well_resolved:
            # Runs inside _finalize_posterior, under run() or run_with_samples().
            warnings.warn(
                resolution_msg, UserWarning, skip_file_prefixes=_CALLER_FRAME_SKIP
            )
        # ``top_k`` forces both on: ``Samples["weight"]`` is reconstructed from
        # ``ln_likelihood`` plus ``ln_Z_int`` / ``n_prior_samples``, so a
        # top-K result without them would carry samples whose weights cannot be
        # recovered -- and the weights are what make the output usable.
        if return_evidence_stats or top_k is not None:
            metadata.update(evidence_meta)
        metadata.update(
            _iterative_metadata(
                n_requested_samples, n_accepted, int(evidence_meta["n_prior_samples"])
            )
        )

        if top_k is not None:
            # Fraction of total posterior mass the returned top_k capture:
            # sum(w) over the selected rows, where the denominator is the
            # logsumexp over the *full* library (== ln_Z_int + ln M, already
            # computed above).  ~1.0 means top_k was ample; 0.1 means 90% of the
            # mass was truncated away.  Non-finite ln_Z_int (every likelihood in
            # the run non-finite) would give -inf - -inf = NaN, so clamp to 0.0.
            ln_norm = metadata["ln_Z_int"] + np.log(metadata["n_prior_samples"])
            captured = (
                float(jnp.exp(logsumexp(accepted_log_likelihood) - ln_norm))
                if np.isfinite(ln_norm)
                else 0.0
            )
            metadata["weight_captured"] = captured

        ln_likelihood_arr: jax.Array | None = None
        ln_prior_arr: jax.Array | None = None
        if return_logprobs or top_k is not None:
            ln_likelihood_arr = accepted_log_likelihood
            padded = {k: _resize_rows(v, size) for k, v in accepted_nonlinear.items()}
            ln_prior_arr = (
                _resize_rows(
                    _evaluate_nonlinear_log_prior(_all_nl_priors, padded), n_accepted
                )
                if accepted_nonlinear and n_accepted
                else jnp.zeros_like(accepted_log_likelihood)
            )

        return Samples(
            nonlinear=cast("dict[str, Q]", nonlinear_q),
            linear=cast("dict[str, Q]", linear_samples),
            model_type=type(model).__name__,
            metadata=metadata,
            linear_extension_names=linear_extension_names,
            ln_likelihood=ln_likelihood_arr,
            ln_prior=ln_prior_arr,
        )

    def _select_posterior_samples(
        self,
        *,
        prior_samples: dict[str, jax.Array],
        ln_likelihoods: jax.Array,
        rej_key: jax.Array | None,
        key: jax.Array,
        max_posterior_samples: int | None,
        top_k: int | None,
    ) -> tuple[dict[str, jax.Array], jax.Array]:
        """Reduce the full prior library to the samples that will be returned.

        One of two mutually exclusive policies (validated up-front by
        :func:`_validate_selection_policy`):

        * **rejection** -- the accept/reject mask, optionally capped to
          ``max_posterior_samples``.  Output length depends on the data.
        * **top-K by weight** -- the ``top_k`` largest importance weights,
          gathered by index.  Output length is exactly ``top_k``.

        Parameters
        ----------
        prior_samples : dict[str, jax.Array]
            Flat, unit-stripped prior draws, each of leading length ``M``.
        ln_likelihoods : jax.Array
            Marginal log-likelihood per prior draw, shape ``(M,)``.
        rej_key : jax.Array | None
            Seeds the per-sample uniform draws of the rejection step. ``None``
            when ``prior_samples`` are already the accepted rows, capped (the
            streaming paths): they are returned as they are.
        key : jax.Array
            Seeds the ``max_posterior_samples`` subsample.
        max_posterior_samples : int | None
            Rejection-path cap.
        top_k : int | None
            Top-K output length, or ``None`` for rejection.

        Returns
        -------
        tuple[dict[str, jax.Array], jax.Array]
            The selected samples and their log-likelihoods.

        Raises
        ------
        ValueError
            If ``top_k`` exceeds the number of prior samples.
        """
        if top_k is not None:
            # A pure gather by index, so the output length is exactly ``top_k``
            # for every dataset -- no data-dependent shape, no device->host sync
            # on a boolean mask, and no recompile of the conditional Gaussian
            # solve downstream.  Rows come back ordered by decreasing weight.
            n_prior = int(ln_likelihoods.shape[0])
            if top_k > n_prior:
                msg = (
                    f"top_k={top_k} exceeds the number of prior samples "
                    f"({n_prior}). Returning fewer than top_k samples would "
                    "break the fixed-shape contract that top_k exists to "
                    "provide; enlarge the prior library or lower top_k."
                )
                raise ValueError(msg)
            idx = _top_k_indices(ln_likelihoods, top_k)
            return (
                {k: v[idx] for k, v in prior_samples.items()},
                ln_likelihoods[idx],
            )

        if rej_key is None:
            return prior_samples, ln_likelihoods

        idx = np.flatnonzero(self._rejection_step(rej_key, ln_likelihoods))
        keep = _subsample_indices(key, idx.size, max_posterior_samples)
        if keep is not None:
            idx = idx[keep]
        # The accepted count differs between datasets, and an eager gather compiles
        # for each new length. So gather at a padded length, and trim on the host.
        # (With nothing accepted, np.resize pads with zeros: row 0.)
        padded = np.resize(idx, _padded_size(idx.size))
        return (
            {k: _resize_rows(v[padded], idx.size) for k, v in prior_samples.items()},
            _resize_rows(ln_likelihoods[padded], idx.size),
        )

    def run_with_samples(
        self,
        data: InputData,
        prior_samples: "Samples | str | os.PathLike[str]",
        *,
        key: jax.Array,
        n_requested_samples: int | None = None,
        max_posterior_samples: int | None = None,
        top_k: int | None = None,
        ignore_non_finite: bool = False,
        return_logprobs: bool = False,
        return_evidence_stats: bool = False,
        randomize_prior_order: bool = True,
    ) -> Samples:
        """Run rejection (or top-K selection) against pre-computed prior samples.

        Parallel to :meth:`run` but skips the prior-sampling step: the caller
        supplies the prior draws either in memory (a :class:`Samples` returned
        by :meth:`HarvPrior.sample`) or as a path to an HDF5 file produced by
        :func:`~harv.samplers.make_prior_cache`. Useful when the same prior
        library is reused across many datasets — generate once, evaluate many
        times.

        Parameters
        ----------
        data
            Observed data; same conventions as :meth:`run`.
        prior_samples
            Either a :class:`Samples` instance (in-memory cache, e.g. from
            ``prior.sample(...)``) or an ``str`` / ``os.PathLike`` path to an
            HDF5 file. The HDF5 path is streamed batch by batch, so the file
            may be much larger than RAM.
        n_requested_samples
            See :meth:`run`; the library's length is the cap. An in-memory
            library is evaluated in doubling chunks, in library order; an HDF5
            cache checks after every ``batch_size`` batch it reads. Either way
            the rest of the library is never evaluated once this many are
            accepted.
        max_posterior_samples
            See :meth:`run`.
        top_k
            See :meth:`run`. This is the intended entry point for
            population-scale loops: one shared prior library, one call per
            system, exactly ``top_k`` rows out of every call regardless of how
            constraining that system's data are. Selection depends only on
            the log-likelihoods, so it is unaffected by
            ``randomize_prior_order`` (up to ties, which keep read order).
        key
            See :meth:`run`.
        ignore_non_finite
            See :meth:`run`.
        return_logprobs
            See :meth:`run`.
        return_evidence_stats
            See :meth:`run`.
        randomize_prior_order
            Disk-streaming branch only: when ``True`` (default), batches are
            read from the HDF5 file in a random order (derived from ``key``).
            Each batch is still a single contiguous h5py slice, so disk I/O
            is unchanged. Set to ``False`` for strictly sequential reads
            (reproducibility / debugging). Ignored for the in-memory branch.

        Returns
        -------
        Samples
            Posterior samples, equivalent in shape and contents to
            :meth:`run`'s return.

        Raises
        ------
        ValueError
            If more than one of ``max_posterior_samples``, ``top_k`` and
            ``n_requested_samples`` is set, if ``top_k`` or
            ``n_requested_samples`` is not positive, if ``prior_samples`` is
            empty, or if the model has nothing to sample (use :meth:`run`).

        Examples
        --------
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from unxt import Q
        >>> from harv import RejectionSampler, RVData, RVModel, StandardRV
        >>> data = RVData(
        ...     time=Q(jnp.linspace(0, 100, 5), "day"),
        ...     rv=Q(jnp.zeros(5), "km/s"),
        ...     rv_err=Q(jnp.full(5, 1.0), "km/s"),
        ... )
        >>> prior = StandardRV().default_prior(
        ...     period_min=Q(2.0, "day"),
        ...     period_max=Q(1000.0, "day"),
        ...     sigma_K0=Q(30.0, "km/s"),
        ...     sigma_v0=Q(50.0, "km/s"),
        ... )
        >>> library = prior.sample(100_000, key=jax.random.key(1), model=RVModel())
        >>> sampler = RejectionSampler(prior, RVModel(), batch_size=1000)
        >>> samples = sampler.run_with_samples(
        ...     data, library, key=jax.random.key(0), n_requested_samples=50
        ... )
        >>> samples.n_samples, samples.metadata["n_prior_samples"] < 100_000
        (50, True)
        """
        _validate_data(data, self.model)
        data = _drop_reference(data)
        _validate_selection_policy(max_posterior_samples, top_k, n_requested_samples)

        prepared = _prepare_sampler_model(
            self.prior,
            self.model,
            self.marginalized_names,
            verbose=self.verbose,
        )
        if not any(self._expected_prior_keys(prepared)):
            msg = (
                "This model has nothing to sample (e.g. a null model without "
                "jitter), so every prior draw has the same likelihood and a prior "
                "library adds nothing. Use RejectionSampler.run, which evaluates "
                "that likelihood once and returns an exact ln_Z_int."
            )
            raise ValueError(msg)

        rej_key: jax.Array | None = jr.fold_in(key, 1)

        evidence_stats = None
        if isinstance(prior_samples, Samples):
            if prior_samples.n_samples <= 0:
                raise ValueError("prior_samples must contain at least one sample.")
            flat = self._flatten_prior_samples(prior_samples, prepared)

            def evaluate(
                rows: dict[str, jax.Array],
            ) -> tuple[dict[str, jax.Array], jax.Array]:
                flat_rows = functools.partial(self._evaluate_flat, prepared, rows, data)
                n = int(next(iter(rows.values())).shape[0])
                return self._screen(flat_rows, n, prepared, data, top_k)

            if n_requested_samples is None:
                flat_samples, ln_likelihoods = evaluate(flat)
            else:
                # Doubling chunks in library order (spec §Iterative rejection).
                sizes = _doubling_chunk_sizes(
                    prior_samples.n_samples,
                    self.batch_size,
                    self.max_samples_in_memory,
                )
                edges = itertools.pairwise(itertools.accumulate(sizes, initial=0))
                stream = _LibraryStream(top_k=None, ignore_non_finite=ignore_non_finite)
                stream = stream.fold(
                    (
                        (i, *evaluate({k: v[a:b] for k, v in flat.items()}))
                        for i, (a, b) in enumerate(edges)
                    ),
                    rej_key,
                    n_requested_samples,
                )
                flat_samples, ln_likelihoods = stream.selected(n_requested_samples, key)
                evidence_stats = stream.evidence_stats()
                rej_key = None
        else:
            stream = self._evaluate_from_hdf5(
                prepared,
                Path(os.fspath(prior_samples)),
                data,
                # Its own index: 2 and 3 seed the linear draws and the
                # max_posterior_samples subsample in _finalize_posterior.
                key=jr.fold_in(key, 4),
                rej_key=rej_key,
                randomize_prior_order=randomize_prior_order,
                top_k=top_k,
                ignore_non_finite=ignore_non_finite,
                n_requested_samples=n_requested_samples,
            )
            flat_samples, ln_likelihoods = stream.selected(
                n_requested_samples or max_posterior_samples, key
            )
            evidence_stats = stream.evidence_stats()
            rej_key = None  # the stream has already accepted the rows

        return self._finalize_posterior(
            data=data,
            prepared=prepared,
            prior_samples=flat_samples,
            ln_likelihoods=ln_likelihoods,
            rej_key=rej_key,
            key=key,
            ignore_non_finite=ignore_non_finite,
            max_posterior_samples=max_posterior_samples,
            top_k=top_k,
            return_logprobs=return_logprobs,
            return_evidence_stats=return_evidence_stats,
            evidence_stats=evidence_stats,
            n_requested_samples=n_requested_samples,
        )

    def _expected_prior_keys(
        self, prepared: _PreparedSamplerModel
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return ``(expected_nonlinear_keys, expected_explicit_linear_keys)``.

        Both are in declaration order (prior, then extensions), never set
        order: callers build the sample dicts by iterating them, and set order
        varies between processes with ``PYTHONHASHSEED``.

        The flat sample dict the sampler consumes contains base nonlinear +
        extension nonlinear under the first set, plus the linear params sampled
        explicitly under the second set.  The explicit-linear set depends on the
        effective marginalization: when a ``marginalized_names`` override is in
        effect, it is every linear param *not* marginalized (even Gaussian ones);
        otherwise it is only the non-Gaussian linear params (those that cannot be
        analytically marginalized).
        """
        nonlinear_keys = tuple(
            dict.fromkeys(
                [*self.prior.nonlinear_priors, *prepared.nonlinear_extension_priors]
            )
        )
        explicit_linear_keys = _explicit_linear_names(
            prepared.effective_linear_prior or {},
            prepared.effective_marginalized_names,
        )
        return nonlinear_keys, explicit_linear_keys

    def _flatten_prior_samples(
        self,
        prior_samples: Samples,
        prepared: _PreparedSamplerModel,
    ) -> dict[str, jax.Array]:
        """Unit-strip a :class:`Samples` container into the flat sampler dict.

        Validates that every key ``prepared`` expects (base nonlinear + extension
        nonlinear in ``nonlinear``, any explicit-linear params in ``linear``) is
        present, raising ``ValueError`` listing any that are missing.  Extra keys
        are ignored — a superset cache (e.g. a jitter cache fed to a non-jitter
        sampler) is reused safely.  This matches the disk-streaming branch
        (:meth:`_evaluate_from_hdf5`), which also reads only the expected keys.
        """
        expected_nl, expected_lin = self._expected_prior_keys(prepared)
        got_nl = set(prior_samples.nonlinear)
        got_lin = set(prior_samples.linear)

        missing = (set(expected_nl) - got_nl) | (set(expected_lin) - got_lin)
        if missing:
            msg = (
                "Prior samples key mismatch for this (prior, model) setup. "
                f"Missing: {sorted(missing)}."
            )
            raise ValueError(msg)

        flat: dict[str, jax.Array] = {}
        for name in expected_nl:
            qty = prior_samples.nonlinear[name]
            unit = str(qty.unit) or ""
            flat[name] = jnp.asarray(ustrip(unit, qty) if unit else qty.value)
        for name in expected_lin:
            qty = prior_samples.linear[name]
            unit = str(qty.unit) or ""
            flat[name] = jnp.asarray(ustrip(unit, qty) if unit else qty.value)
        return flat

    def _pad_to_batch_multiple(
        self, flat: dict[str, jax.Array], n_prior_samples: int
    ) -> tuple[dict[str, jax.Array], int]:
        """Pad each array in ``flat`` so its length is a multiple of ``batch_size``.

        ``_evaluate_log_likelihoods_batched`` assumes ``n_total = n_batches *
        batch_size``.  Pad with repeats of the last element; the trailing
        evaluations are discarded by the caller.
        """
        n_batches = (n_prior_samples + self.batch_size - 1) // self.batch_size
        n_total = n_batches * self.batch_size
        if n_total == n_prior_samples:
            return flat, n_total
        padded: dict[str, jax.Array] = {}
        pad = n_total - n_prior_samples
        for k, v in flat.items():
            padded[k] = jnp.concatenate([v, jnp.broadcast_to(v[-1:], (pad,))])
        return padded, n_total

    def _evaluate_flat(
        self,
        prepared: _PreparedSamplerModel,
        flat: dict[str, jax.Array],
        data: Any,
        *,
        upper_bound: bool = False,
    ) -> tuple[dict[str, jax.Array], jax.Array]:
        """Evaluate flat in-memory prior rows (the :meth:`run_with_samples` branch).

        ``flat`` is never empty: :meth:`run_with_samples` rejects a model with
        nothing to sample.
        """
        n_prior_samples = int(next(iter(flat.values())).shape[0])
        padded, _ = self._pad_to_batch_multiple(flat, n_prior_samples)

        ln_likelihoods = self._evaluate_log_likelihoods_batched(
            prepared.model,
            padded,
            prepared.effective_linear_prior or {},
            prepared.effective_marginalized_names,
            data,
            upper_bound=upper_bound,
        )
        trimmed = {k: v[:n_prior_samples] for k, v in padded.items()}
        return trimmed, ln_likelihoods[:n_prior_samples]

    @property
    def _screen_rows(self) -> int:
        """``_SCREEN_ROWS``, at most a batch, rounded up to divide over the devices."""
        mesh = _device_mesh(self.batch_size)
        n_dev = 1 if mesh is None else mesh.size
        return -(-min(_SCREEN_ROWS, self.batch_size) // n_dev) * n_dev

    def _screen(
        self,
        evaluate: Callable[..., tuple[dict[str, jax.Array], jax.Array]],
        n: int,
        prepared: _PreparedSamplerModel,
        data: Any,
        top_k: int | None,
    ) -> tuple[dict[str, jax.Array], jax.Array]:
        """``evaluate()``, with ``skip_negligible_samples`` applied where it can help.

        ``evaluate`` returns ``n`` rows and their log-likelihoods, or with
        ``upper_bound=True`` upper bounds on them.
        """
        if not (
            self.skip_negligible_samples
            and _integrates_correction(prepared.model)
            and n > 2 * max(self._screen_rows, top_k or 0)
            # With nothing to sample there is one likelihood, evaluated exactly.
            and any(self._expected_prior_keys(prepared))
        ):
            return evaluate()
        rows, bounds = evaluate(upper_bound=True)
        return rows, self._evaluate_screened(prepared, rows, bounds, data, top_k)

    def _evaluate_screened(
        self,
        prepared: _PreparedSamplerModel,
        rows: dict[str, jax.Array],
        bounds: jax.Array,
        data: Any,
        top_k: int | None,
    ) -> jax.Array:
        """Log-likelihood of each row, or ``-inf`` if ``bounds`` shows it is negligible.

        The rows with the largest bounds are evaluated first. The best of them sets a
        floor, and then every row whose bound reaches it is evaluated (spec
        §Algorithm). Rows are selected on the host and gathered at one fixed length,
        so this compiles once however many rows are kept.
        """
        size = self._screen_rows
        upper = np.asarray(bounds)
        ln_l = np.full_like(upper, -np.inf)

        def evaluate(idx: np.ndarray) -> None:
            padded = np.resize(idx, -(-idx.size // size) * size)
            for chunk in padded.reshape(-1, size):
                ln_l[chunk] = self._evaluate_log_likelihoods_one_batch(
                    prepared.model,
                    {k: v[chunk] for k, v in rows.items()},
                    prepared.effective_linear_prior or {},
                    prepared.effective_marginalized_names,
                    data,
                )

        n_first = -(-max(size, top_k or 0) // size) * size
        first = np.asarray(_top_k_indices(bounds, n_first))
        evaluate(first)
        best = np.sort(np.where(np.isfinite(ln_l[first]), ln_l[first], -np.inf))[::-1]
        # The floor is -inf, which keeps every row, if too few of these are finite.
        floor = min(best[0] - _SCREEN_MARGIN, best[(top_k or 1) - 1])
        # A NaN or infinite bound says nothing about its row. The 1e-3 covers the
        # quadrature error of the exact value, up to 1e-4.
        keep = ~np.isfinite(upper) | (upper + 1e-3 >= floor)
        if 2 * np.count_nonzero(keep) > upper.size:
            return self._evaluate_flat(prepared, rows, data)[1]
        keep[first] = False
        evaluate(np.flatnonzero(keep))
        return jax.device_put(ln_l)

    def _evaluate_from_hdf5(
        self,
        prepared: _PreparedSamplerModel,
        path: Path,
        data: Any,
        *,
        key: jax.Array,
        rej_key: jax.Array,
        randomize_prior_order: bool,
        top_k: int | None,
        ignore_non_finite: bool,
        n_requested_samples: int | None = None,
    ) -> _LibraryStream:
        """Disk-streaming branch of :meth:`run_with_samples`.

        Reads the prior cache in ``batch_size``-row contiguous slices and
        evaluates ``model.log_prob`` per batch via
        :meth:`_evaluate_log_likelihoods_one_batch`.  When
        ``randomize_prior_order`` is true, the batch order is permuted so the
        accumulated samples are not biased toward the start of the file.

        Each batch is folded into a :class:`_LibraryStream`, which is returned,
        so memory does not grow with the library: it holds the running best
        ``top_k`` rows, or the accepted rows for rejection, with the evidence
        statistics of every row read.  The rejection uniforms of the batch at
        file position ``b`` come from ``fold_in(rej_key, b)``, so which rows
        are accepted does not depend on the read order. With
        ``n_requested_samples``, reading stops after the first batch that
        brings the accepted count to it (spec §Iterative rejection).
        """
        expected_nl, expected_lin = self._expected_prior_keys(prepared)
        expected_keys = tuple(dict.fromkeys([*expected_nl, *expected_lin]))

        with h5py.File(path, "r") as f:
            nonlinear_group = f["nonlinear"]
            # ``Samples.to_hdf5`` always writes both groups (linear may be empty);
            # ``make_prior_cache`` matches that layout.
            linear_group = f["linear"]

            available_nl = set(nonlinear_group)
            available_lin = set(linear_group)
            available = available_nl | available_lin
            missing = set(expected_keys) - available
            if missing:
                msg = (
                    f"Prior cache at {path} is missing required keys: "
                    f"{sorted(missing)}. Expected: {sorted(expected_keys)}."
                )
                raise ValueError(msg)

            # All datasets share a common length.
            first_key = next(iter(expected_keys))
            src_group = nonlinear_group if first_key in available_nl else linear_group
            n_prior_samples = int(src_group[first_key].shape[0])
            if n_prior_samples <= 0:
                raise ValueError(f"Prior cache at {path} contains zero samples.")

            n_batches = (n_prior_samples + self.batch_size - 1) // self.batch_size

            if randomize_prior_order:
                batch_order = np.asarray(jr.permutation(key, n_batches))
            else:
                batch_order = np.arange(n_batches)

            def evaluate(i: int) -> tuple[int, dict[str, jax.Array], jax.Array]:
                start = i * self.batch_size
                stop = min(start + self.batch_size, n_prior_samples)
                actual = stop - start
                # Pad the final batch to ``batch_size`` so the JIT cache is
                # reused (single static shape), and drop the padding after.
                batch = {
                    k: _read_padded(
                        (nonlinear_group if k in available_nl else linear_group)[k],
                        start,
                        stop,
                        self.batch_size,
                    )
                    for k in expected_keys
                }

                def evaluate_batch(
                    **kwargs: bool,
                ) -> tuple[dict[str, jax.Array], jax.Array]:
                    ln_lik = self._evaluate_log_likelihoods_one_batch(
                        prepared.model,
                        batch,
                        prepared.effective_linear_prior or {},
                        prepared.effective_marginalized_names,
                        data,
                        **kwargs,
                    )
                    return {k: v[:actual] for k, v in batch.items()}, ln_lik[:actual]

                return i, *self._screen(evaluate_batch, actual, prepared, data, top_k)

            stream = _LibraryStream(top_k=top_k, ignore_non_finite=ignore_non_finite)
            return stream.fold(
                (evaluate(int(i)) for i in batch_order), rej_key, n_requested_samples
            )

    @eqx.filter_jit
    def _sample_prior_and_evaluate_batched(
        self,
        model: AbstractComponentModel | JointModel,
        key: jax.Array,
        n_prior_samples: int,
        ext_nl_priors: dict[str, Any],
        eff_linear: dict[str, Any],
        marginalize_names: "tuple[str, ...] | None",
        # data is correlated with the (polymorphic) model and is dispatched
        # through model.log_prob; the static type cannot be narrowed here.
        data: Any,
        *,
        upper_bound: bool = False,
    ) -> tuple[dict[str, jax.Array], jax.Array]:
        """Sample prior and evaluate likelihoods in batches.

        The model's ``log_prob`` is called either in auto mode or with the
        sampler-resolved ``marginalized_names`` override. ``upper_bound`` is
        ``log_prob``'s.
        """
        prior = self.prior

        n_batches = (n_prior_samples + self.batch_size - 1) // self.batch_size
        n_total = n_batches * self.batch_size

        key, nonlinear_key = jr.split(key)
        prior_samples = prior.sample_nonlinear(n_total, key=nonlinear_key)

        # Sample explicit linear params (those not analytically marginalized).
        # ``_explicit_linear_names`` honors the effective marginalize_names computed
        # by _resolve_extension_priors (which auto-classified non-Gaussian entries
        # at run-time) and matches the set HarvPrior.sample / run_with_samples use.
        if isinstance(eff_linear, dict):
            for name in _explicit_linear_names(eff_linear, marginalize_names):
                key, k = jr.split(key)
                d = eff_linear[name]
                prior_samples[name] = _unwrap_dist(d).sample(k, (n_total,))

        # Sample extension nonlinear parameters (jitter, GP hypers, etc.).
        if ext_nl_priors:
            key, ext_key = jr.split(key)
            ext_keys = jr.split(ext_key, len(ext_nl_priors))
            for (model_key, d), k in zip(ext_nl_priors.items(), ext_keys, strict=True):
                prior_samples[model_key] = _unwrap_dist(d).sample(k, (n_total,))

        if not prior_samples:
            # Nothing is sampled (e.g. the RV null model without jitter), so every
            # row has the same likelihood: evaluate it once. ln_Z_int is then exact.
            ln_l = model.log_prob(
                {},
                data,
                linear_priors=eff_linear or None,
                marginalized_names=marginalize_names,
            )
            return {}, jnp.full(n_prior_samples, ln_l)

        ln_likelihoods = self._evaluate_log_likelihoods_batched(
            model,
            prior_samples,
            eff_linear,
            marginalize_names,
            data,
            upper_bound=upper_bound,
        )

        trimmed = {k: prior_samples[k][:n_prior_samples] for k in prior_samples}
        return trimmed, ln_likelihoods[:n_prior_samples]

    @eqx.filter_jit
    def _evaluate_log_likelihoods_batched(
        self,
        model: AbstractComponentModel | JointModel,
        prior_samples: dict[str, jax.Array],
        eff_linear: dict[str, Any],
        marginalize_names: "tuple[str, ...] | None",
        # data is correlated with the (polymorphic) model and is dispatched
        # through model.log_prob; the static type cannot be narrowed here.
        data: Any,
        *,
        upper_bound: bool = False,
    ) -> jax.Array:
        """Evaluate the marginal log-likelihood for a pre-sampled prior dict.

        Reshapes the flat ``prior_samples`` dict (each value of length
        ``n_total = n_batches * batch_size``) into batches of size ``batch_size``,
        evaluates each batch with :meth:`_evaluate_log_likelihoods_one_batch`
        under ``jax.lax.fori_loop``, and returns the flattened length-``n_total``
        log-likelihood array.

        Used by both :meth:`_sample_prior_and_evaluate_batched` (fresh-draw path)
        and :meth:`run_with_samples` (in-memory cached path).
        """
        mesh = _device_mesh(self.batch_size)
        if mesh is not None:
            # Split the samples across devices. In ``run`` the draws come from this
            # same jit, so this splits the drawing too; without it every device
            # redraws the whole library. This puts whole batches on each device,
            # while the evaluator splits within a batch: XLA reshards the library
            # once, before the loop, not per iteration (checked in the compiled HLO).
            prior_samples = jax.lax.with_sharding_constraint(
                prior_samples, NamedSharding(mesh, P("d"))
            )
        model_keys = tuple(prior_samples.keys())

        n_total = prior_samples[model_keys[0]].shape[0]
        n_batches = n_total // self.batch_size

        batched: dict[str, jax.Array] = {
            k: prior_samples[k].reshape(n_batches, self.batch_size) for k in model_keys
        }

        def body_fn(i: int, acc: jax.Array) -> jax.Array:
            batch = {k: batched[k][i] for k in model_keys}
            return acc.at[i].set(
                self._evaluate_log_likelihoods_one_batch(
                    model,
                    batch,
                    eff_linear,
                    marginalize_names,
                    data,
                    upper_bound=upper_bound,
                )
            )

        ln_liks_batched = jax.lax.fori_loop(
            0, n_batches, body_fn, jnp.zeros((n_batches, self.batch_size))
        )
        return ln_liks_batched.flatten()

    @eqx.filter_jit
    def _evaluate_log_likelihoods_one_batch(
        self,
        model: AbstractComponentModel | JointModel,
        batch: dict[str, jax.Array],
        eff_linear: dict[str, Any],
        marginalize_names: "tuple[str, ...] | None",
        data: Any,
        *,
        upper_bound: bool = False,
    ) -> jax.Array:
        """Evaluate ``model.log_prob`` over a single batch of prior samples.

        The one place the rejection sampler calls ``model.log_prob``: once per
        ``fori_loop`` iteration of :meth:`_evaluate_log_likelihoods_batched`
        (``run`` and in-memory ``run_with_samples``), and once per chunk read
        from disk by the HDF5-streaming branch of :meth:`run_with_samples`.
        ``marginalize_names=None`` is ``log_prob``'s auto mode. With more than
        one local device the batch is split across them (:func:`_device_mesh`).
        """
        prior = self.prior
        base_names = model._base_nonlinear_names()
        unit_priors = _unit_priors(prior, model)

        def evaluate(batch: dict[str, jax.Array], data: Any) -> jax.Array:
            wrapped = _wrap_unit_values(batch, unit_priors, base_names)
            return _vmap_corrected(
                model,
                lambda s: model.log_prob(
                    s,
                    data,
                    linear_priors=eff_linear or None,
                    marginalized_names=marginalize_names,
                    upper_bound=upper_bound,
                ),
                wrapped,
                _LIKELIHOOD_CHUNK,
            )

        mesh = _device_mesh(self.batch_size)
        if mesh is None:
            return evaluate(batch, data)
        # data is a replicated argument, not a closure: shard_map cannot close over
        # unxt Quantities. check_vma=False: Quantity has no rule for jax's pvary.
        return jax.shard_map(
            evaluate,
            mesh=mesh,
            in_specs=(P("d"), P()),
            out_specs=P("d"),
            check_vma=False,
        )(batch, data)

    @staticmethod
    @jax.jit
    def _rejection_step(key: jax.Array, ln_likelihoods: jax.Array) -> jax.Array:
        """Compute rejection mask."""
        return _accept_mask_impl(
            jr.uniform(key, shape=ln_likelihoods.shape),
            ln_likelihoods,
            _max_or_nan(ln_likelihoods),
        )

    @eqx.filter_jit
    def _vmap_conditional_linear(
        self,
        model: AbstractComponentModel | JointModel,
        keys: jax.Array,
        nonlinear_samples: dict[str, jax.Array],
        marginalized_names: tuple[str, ...] | None,
        # data is correlated with the (polymorphic) model and is dispatched
        # through model.sample_conditional_linear; cannot be narrowed here.
        data: Any,
        linear_priors: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Draw conditional linear parameters for a batch of nonlinear samples.

        Split out of :meth:`_sample_linear_parameters` purely so it can carry
        ``@eqx.filter_jit``: a closure defined inside the calling method would
        be rebuilt on every call and so never hit the jit cache.  Without this,
        each call re-runs the quaxed/plum multiple-dispatch stack in Python --
        invisible at a hundred stars, but pure per-system overhead on the
        critical path of a population-scale loop.

        The cache is keyed on the leading-axis length of ``keys``, so the caller
        pads it to one of a few lengths (:func:`_padded_size`).

        Parameters
        ----------
        model : AbstractComponentModel | JointModel
            The model whose ``sample_conditional_linear`` is vmapped.
        keys : jax.Array
            One PRNG key per sample, shape ``(n_samples,)``.
        nonlinear_samples : dict[str, jax.Array]
            Unit-stripped nonlinear (and explicit-linear) values, each of
            leading length ``n_samples``.
        marginalized_names : tuple[str, ...] | None
            Sampler-resolved marginalization override, or ``None`` for the
            model's own auto-classification.
        data : Any
            Observed data, forwarded to ``sample_conditional_linear``.
        linear_priors : dict[str, Any] | None
            Effective linear prior for this (prior, model) bundle.

        Returns
        -------
        dict[str, Any]
            Raw (unit-less) conditional draws, keyed as the model returns
            them -- per-component sub-dicts for a :class:`JointModel`.
        """
        prior = self.prior
        base_names = model._base_nonlinear_names()
        unit_priors = _unit_priors(prior, model)
        model_keys = tuple(nonlinear_samples.keys())

        def _sample_one(key: jax.Array, sample: dict[str, jax.Array]) -> dict[str, Any]:
            raw = {k: sample[k] for k in model_keys}
            wrapped = _wrap_unit_values(raw, unit_priors, base_names)
            return model.sample_conditional_linear(
                wrapped,
                data,
                key=key,
                linear_priors=linear_priors,
                marginalized_names=marginalized_names,
            )

        return _vmap_corrected(
            model, lambda a: _sample_one(*a), (keys, nonlinear_samples), _DRAW_CHUNK
        )

    def _sample_linear_parameters(
        self,
        model: AbstractComponentModel | JointModel,
        key: jax.Array,
        nonlinear_samples: dict[str, jax.Array],
        marginalized_names: tuple[str, ...] | None,
        # data is correlated with the (polymorphic) model and is dispatched
        # through model.sample_conditional_linear; cannot be narrowed here.
        data: Any,
        linear_priors: dict[str, Any] | None,
        *,
        n_samples: int,
        padded_size: int,
    ) -> dict[str, AbstractQuantity]:
        """Sample linear parameters from conditional posterior using vmap.

        The model's ``sample_conditional_linear`` uses the sampler-resolved
        ``marginalized_names`` override when one is provided.  The vmap itself
        lives in :meth:`_vmap_conditional_linear` so it can be jit-compiled;
        this method pads the rows to ``padded_size`` for it, handles the
        empty-input case and re-attaches units.
        ``n_samples`` is the row count, which ``nonlinear_samples`` cannot give
        when there is nothing to sample.
        """
        if n_samples == 0:
            if isinstance(model, JointModel):
                names: list[str] = []
                for comp in model.components.values():
                    names.extend(comp._all_linear_names())
            else:
                names = list(model._all_linear_names())
            return {name: Q(jnp.zeros(0), "") for name in names}

        # A longer split starts with the same keys, so padding changes no draw.
        result = self._vmap_conditional_linear(
            model,
            jr.split(key, padded_size),
            {k: _resize_rows(v, padded_size) for k, v in nonlinear_samples.items()},
            marginalized_names,
            data,
            linear_priors,
        )
        result = jax.tree.map(lambda v: _resize_rows(v, n_samples), result)

        return _with_linear_units(model, result, data)
