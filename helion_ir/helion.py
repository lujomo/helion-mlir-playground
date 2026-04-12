from dataclasses import dataclass
from typing import Tuple
from .torchlite import Value, Op


@dataclass
class TileConfig:
    m: int
    n: int
    k: int


@dataclass
class HelionMatmul(Op):
    lhs: Value
    rhs: Value
    out: Value
    tile: TileConfig


@dataclass
class HelionAdd(Op):
    lhs: Value
    rhs: Value
    out: Value


@dataclass
class HelionRelu(Op):
    inp: Value
    out: Value


@dataclass
class HelionSoftmax(Op):
    inp: Value
    out: Value
    dim: int


@dataclass
class HelionConv2d(Op):
    inp: Value
    weight: Value
    out: Value
    stride: Tuple[int, int] = (1, 1)
    padding: Tuple[int, int] = (0, 0)
    dilation: Tuple[int, int] = (1, 1)
    groups: int = 1

