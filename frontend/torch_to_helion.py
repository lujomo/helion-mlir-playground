from mlir import ir
from mlir.dialects import func
import torch

def translate_fx_to_helion(fx_graph):
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        loc = ir.Location.unknown()

        with loc:
            module = ir.Module.create(loc=loc)

            # All inputs are 4x4 f32 tensors
            arg_types = [
                ir.RankedTensorType.get((4, 4), ir.F32Type.get())
                for node in fx_graph.nodes if node.op == "placeholder"
            ]
            result_type = ir.RankedTensorType.get((4, 4), ir.F32Type.get())

            func_type = ir.FunctionType.get(arg_types, [result_type])

            with ir.InsertionPoint(module.body):
                func_op = func.FuncOp("forward", func_type, loc=loc)

            # add_entry_block() picks up the default loc from `with loc:` context
            entry_block = func_op.add_entry_block()

            arg_map = {
                node.name: entry_block.arguments[i]
                for i, node in enumerate([n for n in fx_graph.nodes if n.op == "placeholder"])
            }

            with ir.InsertionPoint(func_op.regions[0].blocks[0]):
                arg_map = {node.name: bb_arg
                        for node, bb_arg in zip([n for n in fx_graph.nodes if n.op == "placeholder"],
                                                func_op.regions[0].blocks[0].arguments)}

                last_val = None
                for node in fx_graph.nodes:
                    if node.op == "call_function" and node.target is torch.matmul:
                        lhs = arg_map[node.args[0].name]
                        rhs = arg_map[node.args[1].name]

                        matmul_op = ir.Operation.create(
                            "helion.matmul",
                            operands=[lhs, rhs],
                            results=[ir.RankedTensorType.get((4, 4), ir.F32Type.get())],
                            loc=loc
                        )

                        arg_map[node.name] = matmul_op.results[0]
                        last_val = matmul_op.results[0]

                if last_val is None:
                    raise ValueError(f"No matmul found! FX node ops: {[(n.op, n.target) for n in fx_graph.nodes]}")

                func.ReturnOp([last_val])

    return module