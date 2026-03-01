from mlir import ir
from mlir.dialects import linalg, tensor, func

def lower_helion_to_linalg(module):
    """
    Lower Helion MLIR ops to Linalg ops.
    """
    to_replace = []

    with ir.Location.unknown(module.context) as loc:
        for func_op in module.body.operations:
            for block in func_op.regions[0].blocks:
                for op in block.operations:
                    if op.name == "helion.matmul":
                        to_replace.append(op)

        for op in to_replace:
            result_type = op.results[0].type
            lhs, rhs = op.operands[0], op.operands[1]

            with ir.InsertionPoint(op):
                out = tensor.EmptyOp(result_type.shape, ir.F32Type.get()).result
                matmul = linalg.matmul(lhs, rhs, outs=[out])
                op.results[0].replace_all_uses_with(matmul)

            op.erase()