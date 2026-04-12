#!/usr/bin/env python3
"""
Helion MLIR Playground CLI

Run one of the built-in examples through the compiler pipeline and print
(or write) the resulting MLIR at any stage.

Usage:
    python cli.py matmul [--shape 4,4] [--dtype float32] [--stage linalg] [--output out.mlir]
    python cli.py mlp    [--shape 4,8]  ...
    python cli.py conv   [--shape 1,3,8,8] ...

Pipeline stages (--stage):
    helion   Stop after translation to Helion dialect
    linalg   (default) Lower to Linalg structured ops on tensors
    memref   Bufferize + lower to SCF loops / CF dialect
    llvm     Full lowering to LLVM dialect

Frontends (--frontend):
    fx       (default) torch.fx.symbolic_trace
    export   torch.export.export
"""

import argparse
import sys

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Shape / dtype helpers
# ---------------------------------------------------------------------------

def _parse_shape(s: str) -> list[int]:
    return [int(x) for x in s.split(",")]


_TORCH_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "float64": torch.float64,
    "bfloat16": torch.bfloat16,
}


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

class _Matmul(torch.nn.Module):
    def forward(self, x, y):
        return torch.matmul(x, y)


class _MLP(torch.nn.Module):
    def forward(self, x, w):
        return torch.relu(torch.matmul(x, w))


class _Conv(torch.nn.Module):
    def forward(self, x, w):
        return F.conv2d(x, w)


_EXAMPLES = {
    "matmul": {
        "model": _Matmul,
        "default_shapes": ["4,4", "4,4"],
    },
    "mlp": {
        "model": _MLP,
        "default_shapes": ["4,8", "8,4"],
    },
    "conv": {
        "model": _Conv,
        "default_shapes": ["1,3,8,8", "16,3,3,3"],
    },
}


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

def run_pipeline(model, inputs, stage: str, frontend: str):
    from mlir import ir  # noqa: F401 — fail early with a clear message

    if frontend == "fx":
        import torch.fx as fx
        from frontend.torch_to_helion import translate_fx_to_helion
        gm = fx.symbolic_trace(model)
        module = translate_fx_to_helion(gm, example_inputs=inputs)
    else:
        import torch.export
        from frontend.export_to_helion import translate_export_to_helion
        ep = torch.export.export(model, tuple(inputs))
        module = translate_export_to_helion(ep)

    if stage == "helion":
        return module

    from mlir_backend.emit_linalg import lower_helion_to_linalg
    lower_helion_to_linalg(module)
    if stage == "linalg":
        return module

    if stage == "memref":
        from mlir_backend.emit_memref import lower_to_memref
        return lower_to_memref(module)

    if stage == "llvm":
        from mlir_backend.emit_memref import lower_to_llvm
        return lower_to_llvm(module)

    return module


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="helion-mlir",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "example",
        choices=list(_EXAMPLES.keys()),
        help="Which example to run",
    )
    p.add_argument(
        "--shape",
        type=str,
        default=None,
        metavar="DIMS",
        help=(
            "Comma-separated shape for the first input tensor "
            "(e.g. '4,4' or '1,3,8,8').  Defaults vary per example."
        ),
    )
    p.add_argument(
        "--shape2",
        type=str,
        default=None,
        metavar="DIMS",
        help="Shape for the second input tensor (when applicable).",
    )
    p.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=list(_TORCH_DTYPES.keys()),
        help="Input tensor dtype (default: float32)",
    )
    p.add_argument(
        "--stage",
        type=str,
        default="linalg",
        choices=["helion", "linalg", "memref", "llvm"],
        help="Stop lowering at this pipeline stage (default: linalg)",
    )
    p.add_argument(
        "--frontend",
        type=str,
        default="fx",
        choices=["fx", "export"],
        help="PyTorch frontend to use (default: fx)",
    )
    p.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        metavar="FILE",
        help="Write MLIR output to FILE instead of stdout",
    )
    return p


def main():
    args = build_parser().parse_args()
    example = _EXAMPLES[args.example]
    defaults = example["default_shapes"]
    dtype = _TORCH_DTYPES[args.dtype]

    shape1 = _parse_shape(args.shape) if args.shape else _parse_shape(defaults[0])
    shape2 = (
        _parse_shape(args.shape2)
        if args.shape2
        else (_parse_shape(defaults[1]) if len(defaults) > 1 else None)
    )

    inputs = [torch.randn(*shape1, dtype=dtype)]
    if shape2 is not None:
        inputs.append(torch.randn(*shape2, dtype=dtype))

    model = example["model"]()

    try:
        module = run_pipeline(model, inputs, stage=args.stage, frontend=args.frontend)
    except ImportError as exc:
        print(
            f"error: {exc}\n"
            "Make sure to run `source env.sh` before using the CLI.",
            file=sys.stderr,
        )
        sys.exit(1)

    mlir_text = str(module)

    if args.output:
        with open(args.output, "w") as fh:
            fh.write(mlir_text)
        print(f"Written to {args.output}")
    else:
        print(mlir_text)


if __name__ == "__main__":
    main()
