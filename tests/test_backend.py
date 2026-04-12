"""
Tests for the MLIR backend lowering passes.

All tests are gated on MLIR Python bindings being available.

Each test constructs a minimal MLIR module directly (bypassing the FX
frontend) for isolation, then verifies the lowering result.
"""

import pytest

pytest.importorskip("mlir.ir", reason="MLIR Python bindings not available")

from mlir import ir
from mlir.dialects import func


# ---------------------------------------------------------------------------
# Helpers to build small Helion MLIR modules
# ---------------------------------------------------------------------------

def _make_module(op_name: str, shape=(4, 4), attrs=None):
    """Build a minimal module with a single helion.* op."""
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        loc = ir.Location.unknown()
        with loc:
            module = ir.Module.create(loc=loc)
            f32 = ir.F32Type.get()
            t = ir.RankedTensorType.get(list(shape), f32)
            ftype = ir.FunctionType.get([t, t], [t])
            with ir.InsertionPoint(module.body):
                fn = func.FuncOp("test_fn", ftype, loc=loc)
            blk = fn.add_entry_block()
            with ir.InsertionPoint(blk):
                a, b = blk.arguments[0], blk.arguments[1]
                op = ir.Operation.create(
                    op_name,
                    operands=[a, b],
                    results=[t],
                    attributes=attrs or {},
                    loc=loc,
                )
                func.ReturnOp([op.results[0]])
    return module


def _make_unary_module(op_name: str, shape=(4, 4), attrs=None):
    """Build a minimal module with a single unary helion.* op."""
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        loc = ir.Location.unknown()
        with loc:
            module = ir.Module.create(loc=loc)
            f32 = ir.F32Type.get()
            t = ir.RankedTensorType.get(list(shape), f32)
            ftype = ir.FunctionType.get([t], [t])
            with ir.InsertionPoint(module.body):
                fn = func.FuncOp("test_fn", ftype, loc=loc)
            blk = fn.add_entry_block()
            with ir.InsertionPoint(blk):
                a = blk.arguments[0]
                op = ir.Operation.create(
                    op_name,
                    operands=[a],
                    results=[t],
                    attributes=attrs or {},
                    loc=loc,
                )
                func.ReturnOp([op.results[0]])
    return module


def _has_op(module, name: str) -> bool:
    text = str(module)
    return name in text


# ---------------------------------------------------------------------------
# helion.matmul → linalg.matmul
# ---------------------------------------------------------------------------

@pytest.mark.mlir
def test_lower_matmul():
    from mlir_backend.emit_linalg import lower_helion_to_linalg
    module = _make_module("helion.matmul")
    lower_helion_to_linalg(module)
    text = str(module)
    assert "helion.matmul" not in text
    assert "linalg.matmul" in text


# ---------------------------------------------------------------------------
# helion.add → linalg.add
# ---------------------------------------------------------------------------

@pytest.mark.mlir
def test_lower_add():
    from mlir_backend.emit_linalg import lower_helion_to_linalg
    module = _make_module("helion.add")
    lower_helion_to_linalg(module)
    text = str(module)
    assert "helion.add" not in text
    assert "linalg.add" in text


# ---------------------------------------------------------------------------
# helion.relu → linalg.generic
# ---------------------------------------------------------------------------

@pytest.mark.mlir
def test_lower_relu():
    from mlir_backend.emit_linalg import lower_helion_to_linalg
    module = _make_unary_module("helion.relu")
    lower_helion_to_linalg(module)
    text = str(module)
    assert "helion.relu" not in text
    assert "linalg.generic" in text
    assert "arith.maximumf" in text


# ---------------------------------------------------------------------------
# helion.softmax → linalg.softmax
# ---------------------------------------------------------------------------

@pytest.mark.mlir
def test_lower_softmax():
    from mlir_backend.emit_linalg import lower_helion_to_linalg
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        loc = ir.Location.unknown()
        with loc:
            module = ir.Module.create(loc=loc)
            f32 = ir.F32Type.get()
            t = ir.RankedTensorType.get([4, 8], f32)
            ftype = ir.FunctionType.get([t], [t])
            with ir.InsertionPoint(module.body):
                fn = func.FuncOp("test_fn", ftype, loc=loc)
            blk = fn.add_entry_block()
            with ir.InsertionPoint(blk):
                a = blk.arguments[0]
                i64 = ir.IntegerType.get_signless(64)
                dim_attr = ir.IntegerAttr.get(i64, 1)
                op = ir.Operation.create(
                    "helion.softmax",
                    operands=[a],
                    results=[t],
                    attributes={"dim": dim_attr},
                    loc=loc,
                )
                func.ReturnOp([op.results[0]])

    lower_helion_to_linalg(module)
    text = str(module)
    assert "helion.softmax" not in text
    assert "linalg.softmax" in text


# ---------------------------------------------------------------------------
# lower_to_memref: stops before LLVM
# ---------------------------------------------------------------------------

@pytest.mark.mlir
def test_lower_to_memref():
    from mlir_backend.emit_linalg import lower_helion_to_linalg
    from mlir_backend.emit_memref import lower_to_memref
    module = _make_module("helion.matmul")
    lower_helion_to_linalg(module)
    lower_to_memref(module)
    text = str(module)
    assert "linalg.matmul" not in text   # linalg is gone
    assert "llvm.func" not in text        # LLVM not yet emitted
    # scf.for or memref ops should be present
    assert "memref" in text or "scf.for" in text or "cf.br" in text


# ---------------------------------------------------------------------------
# lower_to_llvm: full pipeline
# ---------------------------------------------------------------------------

@pytest.mark.mlir
def test_lower_to_llvm():
    from mlir_backend.emit_linalg import lower_helion_to_linalg
    from mlir_backend.emit_memref import lower_to_llvm
    module = _make_module("helion.matmul")
    lower_helion_to_linalg(module)
    lower_to_llvm(module)
    text = str(module)
    assert "llvm.func" in text


# ---------------------------------------------------------------------------
# Idempotency: running lowering twice on an already-lowered module is safe
# ---------------------------------------------------------------------------

@pytest.mark.mlir
def test_lower_idempotent():
    from mlir_backend.emit_linalg import lower_helion_to_linalg
    module = _make_module("helion.matmul")
    lower_helion_to_linalg(module)
    # Running again should be a no-op (no helion ops remain)
    lower_helion_to_linalg(module)
    assert "helion.matmul" not in str(module)
