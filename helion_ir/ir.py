from mlir import ir
from mlir.dialects import linalg, tensor

def create_matmul_module():
    f32 = ir.F32Type.get()
    tensor_type = ir.RankedTensorType.get((None, None), f32)  # dynamic 2D tensor

    with ir.Context() as ctx, ir.Location.unknown():
        module = ir.Module.create()

        with ir.InsertionPoint(module.body):
            func_type = ir.FunctionType.get([tensor_type, tensor_type], [tensor_type])
            func = ir.Function.create("matmul_example", func_type)
            module.body.append(func)

            # Entry block
            entry = func.add_entry_block()
            with ir.InsertionPoint(entry):
                # Create an empty tensor for the result
                shape = [entry.arguments[0].type.shape[0], entry.arguments[1].type.shape[1]]
                result = tensor.EmptyOp(shape, f32).result

                # Emit linalg.matmul
                linalg.MatmulOp(inputs=[entry.arguments[0], entry.arguments[1]], outputs=[result])

                # Return
                func.return_op([result])

        return module

