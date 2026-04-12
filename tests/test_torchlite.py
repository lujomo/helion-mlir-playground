"""
Tests for the pure-Python helion_ir.torchlite module.

No MLIR required — these validate the IR dataclasses only.
"""

import pytest
from dataclasses import FrozenInstanceError

from helion_ir.torchlite import Add, Matmul, Op, Program, TensorType, Value


# ---------------------------------------------------------------------------
# TensorType
# ---------------------------------------------------------------------------

def test_tensor_type_default_dtype():
    t = TensorType(shape=(4, 4))
    assert t.dtype == "f32"


def test_tensor_type_custom_dtype():
    t = TensorType(shape=(2, 3), dtype="f16")
    assert t.dtype == "f16"
    assert t.shape == (2, 3)


def test_tensor_type_frozen():
    t = TensorType(shape=(4, 4))
    with pytest.raises(FrozenInstanceError):
        t.dtype = "f16"  # type: ignore[misc]


def test_tensor_type_equality():
    assert TensorType((4, 4)) == TensorType((4, 4))
    assert TensorType((4, 4)) != TensorType((4, 4), dtype="f16")


# ---------------------------------------------------------------------------
# Value
# ---------------------------------------------------------------------------

def test_value_fields():
    t = TensorType((3, 5))
    v = Value(name="x", type=t)
    assert v.name == "x"
    assert v.type is t


def test_value_frozen():
    v = Value(name="x", type=TensorType((4, 4)))
    with pytest.raises(FrozenInstanceError):
        v.name = "y"  # type: ignore[misc]


def test_value_equality():
    t = TensorType((4, 4))
    assert Value("x", t) == Value("x", t)
    assert Value("x", t) != Value("y", t)


# ---------------------------------------------------------------------------
# Op subclasses
# ---------------------------------------------------------------------------

def test_op_is_base():
    op = Op()
    assert isinstance(op, Op)


def test_add_is_op():
    t = TensorType((4, 4))
    lhs = Value("a", t)
    rhs = Value("b", t)
    out = Value("c", t)
    add = Add(lhs=lhs, rhs=rhs, out=out)
    assert isinstance(add, Op)
    assert add.lhs is lhs
    assert add.rhs is rhs
    assert add.out is out


def test_matmul_is_op():
    t = TensorType((4, 4))
    lhs = Value("a", t)
    rhs = Value("b", t)
    out = Value("c", t)
    mm = Matmul(lhs=lhs, rhs=rhs, out=out)
    assert isinstance(mm, Op)
    assert mm.lhs is lhs


def test_add_mutable():
    t = TensorType((4, 4))
    v = Value("a", t)
    add = Add(lhs=v, rhs=v, out=v)
    new_v = Value("b", t)
    add.lhs = new_v  # Add is NOT frozen
    assert add.lhs is new_v


# ---------------------------------------------------------------------------
# Program
# ---------------------------------------------------------------------------

def test_program_construction():
    t = TensorType((4, 4))
    inp = Value("x", t)
    out = Value("y", t)
    mm = Matmul(lhs=inp, rhs=inp, out=out)
    prog = Program(inputs=[inp], ops=[mm], outputs=[out])
    assert prog.inputs == [inp]
    assert len(prog.ops) == 1
    assert prog.outputs == [out]


def test_program_ops_mutable():
    t = TensorType((4, 4))
    v = Value("x", t)
    prog = Program(inputs=[v], ops=[], outputs=[v])
    prog.ops.append(Add(lhs=v, rhs=v, out=v))
    assert len(prog.ops) == 1
