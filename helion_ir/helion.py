from dataclasses import dataclass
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

