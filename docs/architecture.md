# Architecture

The pipeline is split into three independent layers that can be used and
tested separately.

---

## Pipeline Overview

```
┌─────────────────────────────────────────────────────┐
│                    PyTorch Module                    │
└──────────────────────────┬──────────────────────────┘
                           │
          ┌────────────────┴─────────────────┐
          │ Frontend                          │
          │                                  │
          │  torch.fx.symbolic_trace          │  torch.export.export
          │       +  ShapeProp               │  (shape in node.meta['val'])
          │                                  │
          │  translate_fx_to_helion()         │  translate_export_to_helion()
          └────────────────┬─────────────────┘
                           │
          ┌────────────────▼─────────────────┐
          │          Helion Dialect           │
          │                                  │
          │  helion.matmul  helion.add        │
          │  helion.relu    helion.softmax    │
          │  helion.conv2d                   │
          │                                  │
          │  (custom ops, unregistered MLIR) │
          └────────────────┬─────────────────┘
                           │
          ┌────────────────▼─────────────────┐
          │  emit_linalg.lower_helion_to_linalg │
          └────────────────┬─────────────────┘
                           │
          ┌────────────────▼─────────────────┐
          │       Linalg on Tensors           │
          │                                  │
          │  linalg.matmul                   │
          │  linalg.add                      │
          │  linalg.generic  (relu)          │
          │  linalg.softmax                  │
          │  linalg.conv_2d_nchw_fchw        │
          └────────────────┬─────────────────┘
                           │
          ┌────────────────▼─────────────────┐
          │  emit_memref.lower_to_memref /    │
          │              lower_to_llvm        │
          │  (MLIR PassManager pipeline)      │
          └────────────────┬─────────────────┘
                           │
          ┌────────────────▼─────────────────┐
          │   memref + SCF/CF  (optional)     │
          └────────────────┬─────────────────┘
                           │
          ┌────────────────▼─────────────────┐
          │          LLVM Dialect             │
          │  llvm.func  llvm.ptr  llvm.store  │
          └─────────────────────────────────┘
```

---

## Layer 1 — Frontend

**Files:** `frontend/torch_to_helion.py`, `frontend/export_to_helion.py`

Responsibility: Convert a PyTorch computation into a Helion MLIR module.

### FX frontend (`translate_fx_to_helion`)

1. Accepts either a `torch.fx.GraphModule` or a bare `torch.fx.Graph`.
2. If a `GraphModule` and `example_inputs` are provided, runs
   `torch.fx.passes.shape_prop.ShapeProp` to annotate every node with
   `node.meta['tensor_meta']` (shape + dtype).
3. Walks the graph node by node.  Each `call_function` node is dispatched to
   an op-specific emitter via `_OP_HANDLERS`.
4. Each emitter calls `ir.Operation.create("helion.<op>", ...)` using the
   inferred types.  Unknown op targets are silently skipped (the graph may
   contain bookkeeping nodes like `getitem`).
5. After all nodes are emitted, the function type is patched to include the
   real result type.

### Export frontend (`translate_export_to_helion`)

Uses `torch.export.export()` which produces an `ExportedProgram` with:
- A graph in the **core ATen opset** (e.g. `aten.mm.default`, not
  `torch.matmul`).
- Shape/dtype already available on every node via `node.meta['val']`
  (a `FakeTensor`) — no separate ShapeProp pass needed.
- Model parameters separated from user inputs via `graph_signature`.

All inputs (parameters + user tensors) become function arguments so the
resulting module is self-contained.

---

## Layer 2 — Helion Dialect

**Files:** `helion_ir/`, `mlir_backend/emit_linalg.py`

The Helion dialect is a thin set of **unregistered custom MLIR ops** (MLIR
allows unregistered ops when `ctx.allow_unregistered_dialects = True`).

Each op carries:
- Its operand values (typed `tensor<...>`)
- Its result type (inferred by the frontend from ShapeProp / FakeTensor)
- Op-specific attributes (e.g. `dim` on `helion.softmax`, `stride` on
  `helion.conv2d`)

The `helion_ir/` Python package provides pure-Python dataclasses
(`TensorType`, `Value`, `HelionMatmul`, etc.) that mirror the MLIR ops and
can be used independently of MLIR for analysis/transformation.

`lower_helion_to_linalg` iterates to a fixed point: it collects all
`helion.*` ops, lowers each one in-place, and repeats until none remain.
This handles chains like `matmul → relu` in a single call.

---

## Layer 3 — Deep Lowering (PassManager)

**File:** `mlir_backend/emit_memref.py`

Uses `mlir.passmanager.PassManager` to run a sequence of built-in MLIR
transformation passes.  Two entry points are exposed:

| Function           | Stops at          | Use case                          |
|--------------------|-------------------|-----------------------------------|
| `lower_to_memref`  | SCF/CF dialect    | Inspect loop structure            |
| `lower_to_llvm`    | LLVM dialect      | Ready for LLVM IR translation     |

See [lowering.md](lowering.md) for the exact pass pipeline.

---

## Key Design Decisions

**Why an intermediate Helion dialect?**
It gives a clean separation point between "what the computation is" (Helion)
and "how it is structured" (Linalg).  Future work can add Helion-specific
transformations (tiling, fusion) before lowering to Linalg.

**Why ShapeProp instead of symbolic shapes?**
Concrete shapes are simpler to work with and sufficient for a playground.
The code is structured so that switching to symbolic shapes later only
requires changing `_result_type_for` in `torch_to_helion.py`.

**Why are Helion ops unregistered?**
Registering a dialect requires C++ and a compiled LLVM extension.
Unregistered ops let us prototype the dialect in pure Python and still
produce valid MLIR text that round-trips through the MLIR verifier.
