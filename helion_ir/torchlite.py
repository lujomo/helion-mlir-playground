from dataclasses import dataclass
from typing import Tuple, List

Shape = Tuple[int, ...]


@dataclass(frozen=True)
class TensorType:
    shape: Shape
    dtype: str = 'f32'


@dataclass(frozen=True)
class Value:
    name: str
    type: TensorType


class Op:
    pass


@dataclass
class Add(Op):
    lhs: Value
    rhs: Value
    out: Value


@dataclass
class Matmul(Op):
    lhs: Value
    rhs: Value
    out: Value


@dataclass
class Program:
    inputs: List[Value]
    ops: List[Op]
    outputs: List[Value]
