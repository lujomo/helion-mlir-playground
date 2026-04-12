# Lowering Pass Pipeline

The deep lowering from Linalg-on-tensors to LLVM dialect is performed by
`mlir_backend/emit_memref.py` using `mlir.passmanager.PassManager`.

---

## Two Entry Points

```python
from mlir_backend.emit_memref import lower_to_memref, lower_to_llvm
```

| Function          | Stops at          | Contains after                        |
|-------------------|-------------------|---------------------------------------|
| `lower_to_memref` | SCF/CF dialect    | `memref`, `scf.for`, `cf.br` ops      |
| `lower_to_llvm`   | LLVM dialect      | `llvm.func`, `llvm.ptr`, `llvm.store` |

Both functions modify the module **in-place** and return it.

---

## Full Pipeline (lower_to_llvm)

```
builtin.module(
  one-shot-bufferize{bufferize-function-boundaries=true},
  convert-bufferization-to-memref,
  lower-affine,
  convert-linalg-to-loops,
  convert-scf-to-cf,
  expand-strided-metadata,
  finalize-memref-to-llvm,
  convert-func-to-llvm,
  reconcile-unrealized-casts
)
```

### Pass-by-pass explanation

| Pass                                        | What it does                                                        |
|---------------------------------------------|---------------------------------------------------------------------|
| `one-shot-bufferize{bufferize-function-boundaries=true}` | Converts tensor SSA values to `memref` allocations. The `bufferize-function-boundaries` flag ensures function arguments and return values are also bufferized. |
| `convert-bufferization-to-memref`           | Removes `bufferization.alloc_tensor` ops left behind by bufferization, replacing them with `memref.alloc`. |
| `lower-affine`                              | Lowers `affine.for` / `affine.if` to `scf.for` / `scf.if`.        |
| `convert-linalg-to-loops`                   | Converts structured `linalg.generic` / named ops to explicit `scf.for` loop nests. |
| `convert-scf-to-cf`                         | Converts structured control flow (`scf.for`, `scf.if`) to basic-block style `cf.br` / `cf.cond_br`. |
| `expand-strided-metadata`                   | Lowers `memref.subview` and strided-memref operations to explicit index arithmetic. **Must precede** `finalize-memref-to-llvm`. |
| `finalize-memref-to-llvm`                   | Converts `memref` types to `llvm.ptr` structs. This is the correct pass name for LLVM 17+. |
| `convert-func-to-llvm`                      | Converts `func.func` / `func.call` / `func.return` to `llvm.func` / `llvm.call` / `llvm.return`. |
| `reconcile-unrealized-casts`                | Cleans up any `unrealized_conversion_cast` ops left by previous passes. |

---

## Partial Pipeline (lower_to_memref)

```
builtin.module(
  one-shot-bufferize{bufferize-function-boundaries=true},
  convert-bufferization-to-memref,
  lower-affine,
  convert-linalg-to-loops,
  convert-scf-to-cf
)
```

Stops before the LLVM conversion passes.  Useful for inspecting the loop
structure or experimenting with loop transformations.

---

## Common Mistakes

### Wrong pass names (renamed in LLVM 17+)

These pass names are **not registered** in LLVM 18 builds and will cause a
`PassManager::parse` error:

| Wrong name (old)          | Correct name (LLVM 17+)        |
|---------------------------|--------------------------------|
| `convert-memref-to-llvm`  | `finalize-memref-to-llvm`      |
| `linalg-bufferize`        | `one-shot-bufferize`           |
| `func-bufferize`          | `one-shot-bufferize`           |

### Missing `expand-strided-metadata`

`finalize-memref-to-llvm` requires that all strided-memref operations have
been expanded first.  If you see errors about unhandled `memref.subview` or
similar ops, add `expand-strided-metadata` immediately before
`finalize-memref-to-llvm`.

### Softmax requires `bufferize-function-boundaries=true`

`linalg.softmax` uses a scratch buffer internally.  Without
`bufferize-function-boundaries=true`, the bufferizer will not handle
function boundary tensors and the pass will fail.

---

## Extending the Pipeline

To add a pass between two existing passes, modify the `_LLVM_PIPELINE` or
`_MEMREF_PIPELINE` string in `mlir_backend/emit_memref.py`.  Each pass name
is a comma-separated entry inside the `builtin.module(...)` wrapper.

Example — adding loop unrolling after `convert-linalg-to-loops`:

```python
_LLVM_PIPELINE = (
    "builtin.module("
    "one-shot-bufferize{bufferize-function-boundaries=true},"
    "convert-bufferization-to-memref,"
    "lower-affine,"
    "convert-linalg-to-loops,"
    "loop-unroll{unroll-factor=4},"   # <-- new pass
    "convert-scf-to-cf,"
    "expand-strided-metadata,"
    "finalize-memref-to-llvm,"
    "convert-func-to-llvm,"
    "reconcile-unrealized-casts"
    ")"
)
```
