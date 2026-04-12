"""
Frontend: PyTorch FX graph → Helion MLIR module.

Supports:
  - torch.matmul        → helion.matmul
  - torch.add / op.add  → helion.add
  - torch.relu          → helion.relu
  - F.softmax           → helion.softmax
  - F.conv2d            → helion.conv2d

Dynamic shape inference is performed via ShapeProp when `example_inputs` are
provided.  When called without them the function falls back to hardcoded 4×4
f32 shapes so that existing call sites keep working unchanged.
"""

import operator
from typing import Optional

import torch
import torch.fx as fx
import torch.nn.functional as F
from mlir import ir
from mlir.dialects import func

# ---------------------------------------------------------------------------
# Dtype helpers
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


def _mlir_type_for(dtype_str: str, ctx) -> ir.Type:
    key = _DTYPE_TO_MLIR.get(dtype_str, "f32")
    return {
        "f32": ir.F32Type.get(),
        "f16": ir.F16Type.get(),
        "f64": ir.F64Type.get(),
        "bf16": ir.BF16Type.get(),
        "i32": ir.IntegerType.get_signless(32),
        "i64": ir.IntegerType.get_signless(64),
    }[key]


def _ranked_tensor(shape, mlir_elem_type) -> ir.RankedTensorType:
    return ir.RankedTensorType.get(list(shape), mlir_elem_type)


# ---------------------------------------------------------------------------
# Per-op emitters
# ---------------------------------------------------------------------------

def _emit_helion_matmul(node, arg_map, loc, ctx) -> ir.Value:
    lhs = arg_map[node.args[0].name]
    rhs = arg_map[node.args[1].name]
    result_type = _result_type_for(node, lhs.type, ctx)
    op = ir.Operation.create(
        "helion.matmul",
        operands=[lhs, rhs],
        results=[result_type],
        loc=loc,
    )
    return op.results[0]


def _emit_helion_add(node, arg_map, loc, ctx) -> ir.Value:
    lhs = arg_map[node.args[0].name]
    rhs = arg_map[node.args[1].name]
    result_type = _result_type_for(node, lhs.type, ctx)
    op = ir.Operation.create(
        "helion.add",
        operands=[lhs, rhs],
        results=[result_type],
        loc=loc,
    )
    return op.results[0]


def _emit_helion_relu(node, arg_map, loc, ctx) -> ir.Value:
    inp = arg_map[node.args[0].name]
    result_type = _result_type_for(node, inp.type, ctx)
    op = ir.Operation.create(
        "helion.relu",
        operands=[inp],
        results=[result_type],
        loc=loc,
    )
    return op.results[0]


def _emit_helion_softmax(node, arg_map, loc, ctx) -> ir.Value:
    inp = arg_map[node.args[0].name]
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", -1)
    result_type = _result_type_for(node, inp.type, ctx)
    dim_attr = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), int(dim))
    op = ir.Operation.create(
        "helion.softmax",
        operands=[inp],
        results=[result_type],
        attributes={"dim": dim_attr},
        loc=loc,
    )
    return op.results[0]


def _emit_helion_conv2d(node, arg_map, loc, ctx) -> ir.Value:
    inp = arg_map[node.args[0].name]
    weight = arg_map[node.args[1].name]
    result_type = _result_type_for(node, inp.type, ctx)

    stride = node.args[3] if len(node.args) > 3 else (1, 1)
    padding = node.args[4] if len(node.args) > 4 else (0, 0)
    dilation = node.args[5] if len(node.args) > 5 else (1, 1)
    groups = node.args[6] if len(node.args) > 6 else 1

    stride = _to_pair(stride)
    padding = _to_pair(padding)
    dilation = _to_pair(dilation)

    i64 = ir.IntegerType.get_signless(64)
    def _dense(vals):
        return ir.DenseElementsAttr.get(
            memoryview(bytes(v for v in vals)),
            type=ir.RankedTensorType.get([len(vals)], i64),
        )

    op = ir.Operation.create(
        "helion.conv2d",
        operands=[inp, weight],
        results=[result_type],
        attributes={
            "stride": ir.DenseI64ArrayAttr.get(list(stride)),
            "padding": ir.DenseI64ArrayAttr.get(list(padding)),
            "dilation": ir.DenseI64ArrayAttr.get(list(dilation)),
            "groups": ir.IntegerAttr.get(i64, int(groups)),
        },
        loc=loc,
    )
    return op.results[0]


def _to_pair(v):
    if isinstance(v, (list, tuple)):
        return tuple(v)
    return (int(v), int(v))


# ---------------------------------------------------------------------------
# Result type inference
# ---------------------------------------------------------------------------

def _result_type_for(node, fallback_type: ir.Type, ctx) -> ir.RankedTensorType:
    """Infer the MLIR result type from ShapeProp metadata if available."""
    meta = node.meta.get("tensor_meta")
    if meta is not None:
        dtype_str = _torch_dtype_str(meta.dtype)
        elem_type = _mlir_type_for(dtype_str, ctx)
        return _ranked_tensor(list(meta.shape), elem_type)
    # Fallback: re-use the element type from the fallback_type tensor
    if isinstance(fallback_type, ir.RankedTensorType):
        return fallback_type
    return ir.RankedTensorType.get([4, 4], ir.F32Type.get())


# ---------------------------------------------------------------------------
# Op dispatch table
# ---------------------------------------------------------------------------

_OP_HANDLERS = {
    torch.matmul: _emit_helion_matmul,
    torch.add: _emit_helion_add,
    operator.add: _emit_helion_add,
    torch.relu: _emit_helion_relu,
    F.softmax: _emit_helion_softmax,
    F.conv2d: _emit_helion_conv2d,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def translate_fx_to_helion(
    fx_graph_or_module,
    example_inputs: Optional[list] = None,
    func_name: str = "forward",
) -> ir.Module:
    """Translate a PyTorch FX graph (or GraphModule) to a Helion MLIR module.

    Args:
        fx_graph_or_module: Either a ``torch.fx.GraphModule`` (preferred) or a
            bare ``torch.fx.Graph``.  Pass a ``GraphModule`` together with
            ``example_inputs`` to enable dynamic shape inference via ShapeProp.
        example_inputs: Concrete tensors matching the model's inputs.  When
            provided, ShapeProp is run and result types are inferred from
            ``node.meta['tensor_meta']``.  When omitted the function falls back
            to hardcoded 4×4 f32 shapes (backward-compatible behaviour).
        func_name: Name of the emitted MLIR function (default ``"forward"``).

    Returns:
        An ``mlir.ir.Module`` containing the translated function.
    """
    # Normalise input to (graph_module | None, graph)
    if isinstance(fx_graph_or_module, fx.GraphModule):
        gm = fx_graph_or_module
        graph = gm.graph
    else:
        gm = None
        graph = fx_graph_or_module

    # Run ShapeProp when possible
    if gm is not None and example_inputs is not None:
        from torch.fx.passes.shape_prop import ShapeProp
        ShapeProp(gm).propagate(*example_inputs)

    placeholders = [n for n in graph.nodes if n.op == "placeholder"]

    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        loc = ir.Location.unknown()

        with loc:
            module = ir.Module.create(loc=loc)

            # Build arg types from ShapeProp metadata or fall back to 4×4 f32
            def _placeholder_type(node) -> ir.RankedTensorType:
                meta = node.meta.get("tensor_meta")
                if meta is not None:
                    dtype_str = _torch_dtype_str(meta.dtype)
                    elem_type = _mlir_type_for(dtype_str, ctx)
                    return _ranked_tensor(list(meta.shape), elem_type)
                return ir.RankedTensorType.get([4, 4], ir.F32Type.get())

            arg_types = [_placeholder_type(n) for n in placeholders]

            # We don't know the result type yet; determine it after emitting ops.
            # Use a placeholder FunctionType and patch it once we know.
            # For now emit the function with a dummy result type (f32 scalar)
            # then rebuild after we know the real type.

            with ir.InsertionPoint(module.body):
                # Temporary: result type determined after translation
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
                        handler = _OP_HANDLERS.get(node.target)
                        if handler is not None:
                            result = handler(node, arg_map, loc, ctx)
                            arg_map[node.name] = result
                            last_val = result
                    elif node.op == "output":
                        # The output node names the actual return value
                        out_args = node.args[0]
                        if isinstance(out_args, (list, tuple)):
                            last_val = arg_map[out_args[-1].name]
                        elif hasattr(out_args, "name"):
                            last_val = arg_map[out_args.name]

                if last_val is None:
                    raise ValueError(
                        f"No supported op found in graph. "
                        f"Node ops: {[(n.op, getattr(n, 'target', '')) for n in graph.nodes]}"
                    )

                func.ReturnOp([last_val])

            # Patch the function type to include the real result type
            result_type = last_val.type
            new_func_type = ir.FunctionType.get(arg_types, [result_type])
            func_op.attributes["function_type"] = ir.TypeAttr.get(new_func_type)

    return module
