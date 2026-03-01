Helion MLIR Playground

Minimal pipeline:

PyTorch FX → Helion dialect → Linalg MLIR

Requirements

Python 3.10+

PyTorch

MLIR with Python bindings installed and available in your environment

MLIR must be built with Python bindings enabled.

Setup

Create and activate a virtual environment:

python -m venv .venv
source .venv/bin/activate

Install dependencies:

pip install -r requirements.txt

From the project root:

python -m examples.torch_example

This will print:

The FX graph

The Helion MLIR

The lowered Linalg MLIR
