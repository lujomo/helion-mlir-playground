from .torchlite import Add, Matmul, Op
from .helion import (
    HelionAdd,
    HelionConv2d,
    HelionMatmul,
    HelionRelu,
    HelionSoftmax,
    TileConfig,
)

_DEFAULT_TILE = TileConfig(m=16, n=16, k=16)


def lower_to_helion(op: Op) -> Op:
    """Lower a torchlite Op to the corresponding Helion Op.

    Matmul and Add are promoted to Helion variants with tiling metadata.
    Helion ops pass through unchanged (idempotent).
    """
    if isinstance(op, Matmul):
        return HelionMatmul(lhs=op.lhs, rhs=op.rhs, out=op.out, tile=_DEFAULT_TILE)
    if isinstance(op, Add):
        return HelionAdd(lhs=op.lhs, rhs=op.rhs, out=op.out)
    if isinstance(op, (HelionMatmul, HelionAdd, HelionRelu, HelionSoftmax, HelionConv2d)):
        return op
    raise NotImplementedError(f"No Helion lowering for {type(op).__name__}")


def lower_program_to_helion(ops):
    """Lower a list of Ops, returning a new list of Helion Ops."""
    return [lower_to_helion(op) for op in ops]
