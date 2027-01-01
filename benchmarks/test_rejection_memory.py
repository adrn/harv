"""Peak memory of ``RejectionSampler.run`` against the prior library size.

Tracks what ``max_samples_in_memory`` is for (spec §``run``): without it, peak
memory grows with ``n_prior_samples``; with it, it should stay near the cost of
one chunk. Each cell runs in a fresh subprocess that reports its own peak RSS
(``ru_maxrss``), so one cell's allocations cannot raise another's high-water
mark. On a GPU, host RSS is the wrong number, so the probe also records the
device's ``peak_bytes_in_use`` where the backend reports it.

Results are written outside ``benchmarks/results/rejection/``, as for
``test_gaia_likelihood.py``; see ``docs/benchmarks/running-the-benchmarks.md``.
"""

import json
import os
import subprocess
import sys
import textwrap
from typing import Any

import pytest

PROBE = textwrap.dedent("""
    import json
    import resource
    import sys
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from unxt import Q
    import harv
    import harv.models as hm

    n, cap, top_k = (None if a == "none" else int(a) for a in sys.argv[1:4])
    t = jnp.linspace(0.0, 300.0, 20)
    data = harv.RVData(
        time=Q(t, "day"),
        rv=Q(5.0 * jnp.sin(2 * jnp.pi * t / 100.0), "km/s"),
        rv_err=Q(jnp.full(20, 0.5), "km/s"),
    )
    prior = hm.StandardRV().default_prior(
        period_min=Q(2.0, "day"), period_max=Q(1000.0, "day"),
        sigma_K0=Q(30.0, "km/s"), sigma_v0=Q(50.0, "km/s"),
    )
    sampler = harv.RejectionSampler(prior, harv.RVModel(), max_samples_in_memory=cap)

    def peak_rss() -> int:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss if sys.platform == "darwin" else rss * 1024  # Linux reports KiB

    before = peak_rss()
    samples = sampler.run(
        data, key=jax.random.key(0), n_prior_samples=n, top_k=top_k,
        ignore_non_finite=True, return_evidence_stats=True,
    )
    jax.block_until_ready(samples)
    stats = jax.devices()[0].memory_stats() or {}
    print(json.dumps({
        "peak_rss_bytes": peak_rss(),
        "peak_rss_before_run_bytes": before,
        "device_peak_bytes": stats.get("peak_bytes_in_use"),
        "n_prior_samples": samples.metadata["n_prior_samples"],
        "n_samples": samples.n_samples,
    }))
""")

# (n_prior_samples, max_samples_in_memory). The last cell is the first one's
# library ten times over, so its peak should match the first, not the second.
CELLS = [(10**6, None), (10**7, None), (10**7, 10**6)]


@pytest.mark.parametrize("top_k", [16, None], ids=["top_k", "rejection"])
@pytest.mark.parametrize(("n", "cap"), CELLS, ids=["1e6", "1e7", "1e7-cap1e6"])
def test_peak_memory(
    benchmark: Any,
    n: int,
    cap: int | None,
    top_k: int | None,
    device_info: dict[str, Any],
) -> None:
    """Peak memory of one ``run`` over ``n`` prior draws, chunked at ``cap``."""
    argv = [str(v).lower() for v in (n, cap, top_k)]
    result: dict[str, Any] = {}

    def call() -> None:
        proc = subprocess.run(  # noqa: S603  -- argv is this module's own constant
            [sys.executable, "-c", PROBE, *argv],
            capture_output=True,
            text=True,
            env=os.environ.copy(),
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        result.update(json.loads(proc.stdout.strip().splitlines()[-1]))

    benchmark.pedantic(call, rounds=1, iterations=1)
    assert result["n_prior_samples"] == n
    benchmark.extra_info.update(device_info)
    benchmark.extra_info.update(result)
    benchmark.extra_info.update(
        {
            "max_samples_in_memory": cap,
            "top_k": top_k,
            "peak_rss_mb": result["peak_rss_bytes"] / 2**20,
        }
    )
