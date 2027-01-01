"""Root conftest.py: configure float64 and runtime type checking."""

import gc
import logging
import os
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager

import jax
import pytest
from jaxtyping import install_import_hook
from sybil import Sybil
from sybil.parsers.markdown import PythonCodeBlockParser

# x64 before anything imports harv. harv enables it on import anyway, but doing it
# here means the flag is on before any array exists and harv's advisory warning never
# fires during the suite -- so `filterwarnings = ["error"]` needs no exception for
# harv's own warning. The suite must test the precision harv actually runs at, or its
# tolerances measure the wrong thing.
jax.config.update(name="jax_enable_x64", val=True)


@pytest.fixture(autouse=True, scope="module")
def _free_jax_caches() -> Iterator[None]:
    """Drop JAX's compiled functions after each test module.

    An xdist worker runs many modules, and each compiles its own models and
    samplers for its own shapes. Kept for the whole session, they grew every
    worker to 4-6 GB, and four of them exhausted a 16 GB CI runner.
    """
    yield
    jax.clear_caches()
    gc.collect()


class _CompileCounter(logging.Handler):
    """Collects the name JAX logs for each program it compiles with XLA."""

    def __init__(self) -> None:
        super().__init__()
        self.names: list[str] = []

    @property
    def count(self) -> int:
        return len(self.names)

    def emit(self, record: logging.LogRecord) -> None:
        if str(record.msg).startswith("Compiling "):
            self.names.append(record.getMessage().split()[1])


@contextmanager
def _count_compiles() -> Iterator[_CompileCounter]:
    counter = _CompileCounter()
    logger = logging.getLogger("jax")
    logger.addHandler(counter)
    try:
        with jax.log_compiles():
            yield counter
    finally:
        logger.removeHandler(counter)


@pytest.fixture
def count_compiles() -> Callable[[], AbstractContextManager[_CompileCounter]]:
    """Count XLA compiles, those of single eager operations included.

    Use as ``with count_compiles() as compiles: ...``, then ``compiles.count``, or
    ``compiles.names`` for what was compiled.
    """
    # Without this, a JAX that words its log differently would count 0 everywhere
    # and every "does not recompile" test would pass.
    with _count_compiles() as canary:
        jax.jit(lambda x: x + 1)(0.0)
    if canary.count != 1:
        pytest.fail(f"counted {canary.count} compiles for one new jitted function")
    return _count_compiles


pytest_collect_file = Sybil(
    parsers=[PythonCodeBlockParser()],
    patterns=["README.md"],
).pytest()

# Enable runtime shape/dtype checking for modules with complete type annotations.
# When adding a new subpackage or module, add it here once its type hints are
# consistent and use the ScalarQ*/ScalarFloat conventions from harv.custom_types.
#
# HARV_NO_TYPECHECK skips the hooks entirely. It exists for the benchmark harness
# (benchmarks/, see docs/benchmarks/running-the-benchmarks.md): beartype
# decorates Python-level functions, and `model.log_prob` is called inside
# `jax.vmap` under `eqx.filter_jit`, so the checks run once at *trace* time.
# That does not slow down compiled code, but it does inflate the first-call compile
# number the benchmarks report, and adds up to a few milliseconds to each call made
# outside `jax.jit`. Leave it unset everywhere else -- the test suite wants the checks.
#
# TODO: extend to other subpackages as typing is completed:
#   - harv.simulate
#   - harv.samplers
if not os.environ.get("HARV_NO_TYPECHECK"):
    install_import_hook("harv.kepler", "beartype.beartype")
    install_import_hook("harv.models", "beartype.beartype")
    install_import_hook("harv.periodogram", "beartype.beartype")
    install_import_hook("harv.stats.grid_density", "beartype.beartype")
