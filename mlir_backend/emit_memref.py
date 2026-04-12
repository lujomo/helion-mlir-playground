"""
Backend: Lower a Linalg-on-tensors module deeper into the MLIR stack.

Two public functions are provided:

  lower_to_memref(module)
    Bufferizes tensors to memrefs and lowers linalg to scf.for loops.
    Stops before the LLVM conversion, useful for inspection.

  lower_to_llvm(module)
    Full pipeline all the way to LLVM dialect.  The resulting module can
    be translated to LLVM IR and compiled to native code.

Both functions modify the module in-place and return it for convenience.

Pass pipeline verified against the local LLVM 18 build.  Known wrong names
to avoid (renamed in LLVM ≥17):
  - convert-memref-to-llvm   → use finalize-memref-to-llvm
  - linalg-bufferize         → use one-shot-bufferize
  - func-bufferize           → use one-shot-bufferize
"""

from mlir import ir, passmanager

# ---------------------------------------------------------------------------
# Pass pipelines
# ---------------------------------------------------------------------------

# Bufferize + lower linalg to loops, stop before LLVM conversion
_MEMREF_PIPELINE = (
    "builtin.module("
    "one-shot-bufferize{bufferize-function-boundaries=true},"
    "convert-bufferization-to-memref,"
    "lower-affine,"
    "convert-linalg-to-loops,"
    "convert-scf-to-cf"
    ")"
)

# Full pipeline through LLVM dialect
_LLVM_PIPELINE = (
    "builtin.module("
    "one-shot-bufferize{bufferize-function-boundaries=true},"
    "convert-bufferization-to-memref,"
    "lower-affine,"
    "convert-linalg-to-loops,"
    "convert-scf-to-cf,"
    "expand-strided-metadata,"
    "finalize-memref-to-llvm,"
    "convert-func-to-llvm,"
    "reconcile-unrealized-casts"
    ")"
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def lower_to_memref(module: ir.Module) -> ir.Module:
    """Bufferize tensors and lower linalg → scf loops → cf.

    The module must already be fully lowered to Linalg (no helion.* ops).
    Stops before LLVM dialect conversion, leaving memref + scf/cf ops.

    Modifies and returns the module.
    """
    with module.context:
        pm = passmanager.PassManager.parse(_MEMREF_PIPELINE)
        pm.run(module.operation)
    return module


def lower_to_llvm(module: ir.Module) -> ir.Module:
    """Lower a Linalg-on-tensors module all the way to LLVM dialect.

    Pipeline stages:
      1. one-shot-bufferize          tensor → memref
      2. convert-bufferization-to-memref  remove bufferization.alloc_tensor
      3. lower-affine                affine.for/if → scf.for/if
      4. convert-linalg-to-loops     linalg.generic → scf.for nests
      5. convert-scf-to-cf           scf → cf (basic blocks)
      6. expand-strided-metadata     memref strided ops → index arithmetic
      7. finalize-memref-to-llvm     memref → llvm.ptr structs
      8. convert-func-to-llvm        func.func → llvm.func
      9. reconcile-unrealized-casts  clean up cast residues

    Modifies and returns the module.
    """
    with module.context:
        pm = passmanager.PassManager.parse(_LLVM_PIPELINE)
        pm.run(module.operation)
    return module
