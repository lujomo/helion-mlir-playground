"""
Frontend: torch.export ExportedProgram → Helion MLIR module.

Key differences vs the FX frontend:
  - Uses the core ATen opset (aten.mm, aten.add.Tensor, aten.relu, etc.)
  - Shape/dtype are already available on every node via node.meta['val']
    (a FakeTensor) — no separate ShapeProp pass is needed.
  - Model parameters are separated from user inputs via graph_signature.

Supported aten ops:
  aten.mm.default           → helion.matmul
  aten.matmul.default       → helion.matmul
  aten.add.Tensor           → helion.add
  aten.relu.default         → helion.relu
  aten._softmax.default     → helion.softmax
  aten.convolution.default  → helion.conv2d
"""

from typing import Optional

import torch
import torch.export
from mlir import ir
from mlir.dialects import func

# ---------------------------------------------------------------------------
# Dtype helpers (same logic as torch_to_helion)
# ---------------------------------------------------------------------------

_DTYPE_TO_MLIR: dict[str, str] = {
    "float32": "f32",
    "float16": "f16",
    "float64": "f64",
    "bfloat16": "bf16",
    "int32": "i32",
    "int64": "i64",
}


def _torch_dtype_str(dtype) -> str:
    return str(dtype).split(".")[-1]


def _mlir_elem_type(dtype_str: str) -> ir.Type:
    key = _DTYPE_TO_MLIR.get(dtype_str, "f32")
    return {
        "f32": ir.F32Type.get(),
        "f16": ir.F16Type.get(),
        "f64": ir.F64Type.get(),
        "bf16": ir.BF16Type.get(),
        "i32": ir.IntegerType.get_signless(32),
        "i64": ir.IntegerType.get_signless(64),
    }[key]


def _type_from_node(node) -> ir.RankedTensorType:
    """Extract MLIR type from node.meta['val'] (FakeTensor)."""
    val = node.meta.get("val")
    if val is None:
        raise ValueError(f"Node {node.name!r} has no 'val' metadata — was the model exported?")
    dtype_str = _torch_dtype_str(val.dtype)
    elem_type = _mlir_elem_type(dtype_str)
    return ir.RankedTensorType.get(list(val.shape), elem_type)


# ---------------------------------------------------------------------------
# Per-op emitters
# ---------------------------------------------------------------------------

def _emit_matmul(node, arg_map, loc) -> ir.Value:
    lhs = arg_map[node.args[0].name]
    rhs = arg_map[node.args[1].name]
    result_type = _type_from_node(node)
    op = ir.Operation.create(
        "helion.matmul",
        operands=[lhs, rhs],
        results=[result_type],
        loc=loc,
    )
    return op.results[0]


def _emit_add(node, arg_map, loc) -> ir.Value:
    lhs = arg_map[node.args[0].name]
    rhs = arg_map[node.args[1].name]
    result_type = _type_from_node(node)
    op = ir.Operation.create(
        "helion.add",
        operands=[lhs, rhs],
        results=[result_type],
        loc=loc,
    )
    return op.results[0]


def _emit_relu(node, arg_map, loc) -> ir.Value:
    inp = arg_map[node.args[0].name]
    result_type = _type_from_node(node)
    op = ir.Operation.create(
        "helion.relu",
        operands=[inp],
        results=[result_type],
        loc=loc,
    )
    return op.results[0]


def _emit_softmax(node, arg_map, loc) -> ir.Value:
    # aten._softmax.default(input, dim: int, half_to_float: bool)
    inp = arg_map[node.args[0].name]
    dim = int(node.args[1])
    result_type = _type_from_node(node)
    dim_attr = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), dim)
    op = ir.Operation.create(
        "helion.softmax",
        operands=[inp],
        results=[result_type],
        attributes={"dim": dim_attr},
        loc=loc,
    )
    return op.results[0]


def _emit_conv2d(node, arg_map, loc) -> ir.Value:
    # aten.convolution.default(input, weight, bias, stride, padding, dilation,
    #                          transposed, output_padding, groups)
    inp = arg_map[node.args[0].name]
    weight = arg_map[node.args[1].name]
    result_type = _type_from_node(node)

    stride = tuple(node.args[3]) if len(node.args) > 3 else (1, 1)
    padding = tuple(node.args[4]) if len(node.args) > 4 else (0, 0)
    dilation = tuple(node.args[5]) if len(node.args) > 5 else (1, 1)
    groups = int(node.args[8]) if len(node.args) > 8 else 1

    i64 = ir.IntegerType.get_signless(64)
    op = ir.Operation.create(
        "helion.conv2d",
        operands=[inp, weight],
        results=[result_type],
        attributes={
            "stride": ir.DenseI64ArrayAttr.get(list(stride)),
            "padding": ir.DenseI64ArrayAttr.get(list(padding)),
            "dilation": ir.DenseI64ArrayAttr.get(list(dilation)),
            "groups": ir.IntegerAttr.get(i64, groups),
        },
        loc=loc,
    )
    return op.results[0]


# ---------------------------------------------------------------------------
# ATen op → emitter dispatch
# ---------------------------------------------------------------------------

def _build_aten_handlers():
    aten = torch.ops.aten
    return {
        aten.mm.default: _emit_matmul,
        aten.matmul.default: _emit_matmul,
        aten.add.Tensor: _emit_add,
        aten.relu.default: _emit_relu,
        aten._softmax.default: _emit_softmax,
        aten.convolution.default: _emit_conv2d,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def translate_export_to_helion(
    exported_program: "torch.export.ExportedProgram",
    func_name: str = "forward",
) -> ir.Module:
    """Translate a ``torch.export.ExportedProgram`` to a Helion MLIR module.

    All inputs (both model parameters and user-supplied tensors) are emitted
    as function arguments so the resulting module is self-contained.

    Args:
        exported_program: Result of ``torch.export.export(model, example_inputs)``.
        func_name: Name of the emitted MLIR function (default ``"forward"``).

    Returns:
        An ``mlir.ir.Module`` containing the translated function.
    """
    aten_handlers = _build_aten_handlers()

    graph = exported_program.graph
    placeholders = [n for n in graph.nodes if n.op == "placeholder"]

    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        loc = ir.Location.unknown()

        with loc:
            module = ir.Module.create(loc=loc)

            arg_types = [_type_from_node(n) for n in placeholders]

            with ir.InsertionPoint(module.body):
                func_op = func.FuncOp(
                    func_name,
                    ir.FunctionType.get(arg_types, []),
                    loc=loc,
                )

            entry_block = func_op.add_entry_block()

            with ir.InsertionPoint(entry_block):
                arg_map: dict[str, ir.Value] = {
                    node.name: bb_arg
                    for node, bb_arg in zip(placeholders, entry_block.arguments)
                }

                last_val = None
                for node in graph.nodes:
                    if node.op == "call_function":
                        handler = aten_handlers.get(node.target)
                        if handler is not None:
                            result = handler(node, arg_map, loc)
                            arg_map[node.name] = result
                            last_val = result
                    elif node.op == "output":
                        out_args = node.args[0]
                        if isinstance(out_args, (list, tuple)):
                            last_val = arg_map[out_args[-1].name]
                        elif hasattr(out_args, "name"):
                            last_val = arg_map[out_args.name]

                if last_val is None:
                    raise ValueError(
                        f"No supported aten op found in exported graph. "
                        f"Targets: {[n.target for n in graph.nodes if n.op == 'call_function']}"
                    )

                func.ReturnOp([last_val])

            # Patch function type with real result type
            result_type = last_val.type
            new_func_type = ir.FunctionType.get(arg_types, [result_type])
            func_op.attributes["function_type"] = ir.TypeAttr.get(new_func_type)

    return module
