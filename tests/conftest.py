"""
pytest configuration and shared fixtures.

MLIR-dependent tests are skipped automatically when the MLIR Python bindings
are not importable (e.g. when PYTHONPATH has not been set via env.sh).
"""

import functools
import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "mlir: marks tests that require MLIR Python bindings (skipped if unavailable)",
    )


# ---------------------------------------------------------------------------
# MLIR availability helpers
# ---------------------------------------------------------------------------

def _mlir_available() -> bool:
    try:
        import mlir.ir  # noqa: F401
        return True
    except ImportError:
        return False


def skip_if_no_mlir(fn):
    """Decorator: skip a test function when MLIR bindings are not available."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if not _mlir_available():
            pytest.skip("MLIR Python bindings not available — run `source env.sh` first")
        return fn(*args, **kwargs)
    return wrapper


# ---------------------------------------------------------------------------
# Session-scoped MLIR fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def mlir_ctx():
    """A session-scoped MLIR Context with unregistered dialects allowed."""
    mlir_ir = pytest.importorskip(
        "mlir.ir", reason="MLIR Python bindings not available"
    )
    with mlir_ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        yield ctx


@pytest.fixture(scope="session")
def f32_type(mlir_ctx):
    from mlir.ir import F32Type
    with mlir_ctx:
        return F32Type.get()
