"""
Backend: Lower Helion dialect ops to Linalg structured ops on tensors.

Supported lowerings:
  helion.matmul → linalg.matmul
  helion.add    → linalg.add
  helion.relu   → linalg.generic  (arith.maximumf with 0.0)
  helion.softmax→ linalg.softmax
  helion.conv2d → linalg.conv_2d_nchw_fchw
"""

from mlir import ir
from mlir.dialects import arith, linalg, tensor

_HELION_OPS = frozenset(
    ["helion.matmul", "helion.add", "helion.relu", "helion.softmax", "helion.conv2d"]
)


def _elem_type(ranked_tensor_type: ir.RankedTensorType) -> ir.Type:
    return ranked_tensor_type.element_type


def _collect_ops(module: ir.Module) -> list:
    """Collect all helion.* ops in definition order."""
    ops = []
    for top_op in module.body.operations:
        for region in top_op.regions:
            for block in region.blocks:
                for op in block.operations:
                    if op.name in _HELION_OPS:
                        ops.append(op)
    return ops


# ---------------------------------------------------------------------------
# Individual lowering helpers
# ---------------------------------------------------------------------------

def _lower_matmul(op: ir.Operation) -> None:
    result_type: ir.RankedTensorType = op.results[0].type
    lhs, rhs = op.operands[0], op.operands[1]
    elem = _elem_type(result_type)

    with ir.InsertionPoint(op):
        out = tensor.EmptyOp(result_type.shape, elem).result
        result = linalg.matmul(lhs, rhs, outs=[out])
        op.results[0].replace_all_uses_with(result)


def _lower_add(op: ir.Operation) -> None:
    result_type: ir.RankedTensorType = op.results[0].type
    lhs, rhs = op.operands[0], op.operands[1]
    elem = _elem_type(result_type)

    with ir.InsertionPoint(op):
        out = tensor.EmptyOp(result_type.shape, elem).result
        result = linalg.add(lhs, rhs, outs=[out])
        op.results[0].replace_all_uses_with(result)


def _lower_relu(op: ir.Operation) -> None:
    result_type: ir.RankedTensorType = op.results[0].type
    inp = op.operands[0]
    elem = _elem_type(result_type)
    ndim = len(result_type.shape)

    with ir.InsertionPoint(op):
        out = tensor.EmptyOp(result_type.shape, elem).result

        identity = ir.AffineMap.get_identity(ndim)
        parallel = ir.Attribute.parse("#linalg.iterator_type<parallel>")
        iter_types = ir.ArrayAttr.get([parallel] * ndim)

        generic = linalg.GenericOp(
            result_tensors=[result_type],
            inputs=[inp],
            outputs=[out],
            indexing_maps=[identity, identity],
            iterator_types=iter_types,
        )
        blk = generic.regions[0].blocks.append(elem, elem)
        with ir.InsertionPoint(blk):
            x = blk.arguments[0]
            if isinstance(elem, (ir.F32Type, ir.F16Type, ir.F64Type, ir.BF16Type)):
                zero = arith.ConstantOp(elem, ir.FloatAttr.get(elem, 0.0)).result
                res = arith.MaximumFOp(x, zero).result
            else:
                zero = arith.ConstantOp(elem, ir.IntegerAttr.get(elem, 0)).result
                res = arith.MaxSIOp(x, zero).result
            linalg.YieldOp([res])

        op.results[0].replace_all_uses_with(generic.result)


def _lower_softmax(op: ir.Operation) -> None:
    result_type: ir.RankedTensorType = op.results[0].type
    inp = op.operands[0]
    elem = _elem_type(result_type)

    dim_attr = op.attributes["dim"]
    dim = ir.IntegerAttr(dim_attr).value

    with ir.InsertionPoint(op):
        out = tensor.EmptyOp(result_type.shape, elem).result
        softmax_op = linalg.SoftmaxOp(
            [result_type],
            inp,
            out,
            dimension=dim,
        )
        op.results[0].replace_all_uses_with(softmax_op.results[0])


def _lower_conv2d(op: ir.Operation) -> None:
    result_type: ir.RankedTensorType = op.results[0].type
    inp, weight = op.operands[0], op.operands[1]
    elem = _elem_type(result_type)

    stride_attr = ir.DenseI64ArrayAttr(op.attributes["stride"])
    dilation_attr = ir.DenseI64ArrayAttr(op.attributes["dilation"])

    with ir.InsertionPoint(op):
        out = tensor.EmptyOp(result_type.shape, elem).result
        conv_op = linalg.Conv2DNchwFchwOp(
            result_tensors=[result_type],
            inputs=[inp, weight],
            outputs=[out],
            strides=stride_attr,
            dilations=dilation_attr,
        )
        op.results[0].replace_all_uses_with(conv_op.result)


_LOWERING_FNS = {
    "helion.matmul": _lower_matmul,
    "helion.add": _lower_add,
    "helion.relu": _lower_relu,
    "helion.softmax": _lower_softmax,
    "helion.conv2d": _lower_conv2d,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def lower_helion_to_linalg(module: ir.Module) -> None:
    """Lower all Helion dialect ops in *module* to Linalg ops (in-place).

    The module is modified in place.  The function iterates to a fixed point
    so that chained ops (e.g. matmul → relu) are all lowered in a single call.
    """
    with ir.Location.unknown(module.context):
        changed = True
        while changed:
            ops = _collect_ops(module)
            changed = bool(ops)
            for op in ops:
                fn = _LOWERING_FNS.get(op.name)
                if fn is not None:
                    fn(op)
                    op.erase()
