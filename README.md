# Helion MLIR Playground

A compiler pipeline that lowers PyTorch models to MLIR, all the way from
high-level `torch.fx` graphs down to LLVM dialect.

```
PyTorch Module
    │  torch.fx.symbolic_trace  (or torch.export.export)
    ▼
FX Graph / ExportedProgram
    │  translate_fx_to_helion   (dynamic shape inference via ShapeProp)
    ▼
Helion Dialect  (helion.matmul, helion.add, helion.relu, …)
    │  lower_helion_to_linalg
    ▼
Linalg on Tensors  (linalg.matmul, linalg.add, linalg.generic, …)
    │  lower_to_memref / lower_to_llvm   (PassManager pipeline)
    ▼
LLVM Dialect  (llvm.func, llvm.ptr, …)
```

---

## Supported Operations

| Helion op        | FX target              | Export (aten) target         | Linalg lowering              |
|------------------|------------------------|------------------------------|------------------------------|
| `helion.matmul`  | `torch.matmul`         | `aten.mm.default`            | `linalg.matmul`              |
| `helion.add`     | `torch.add`, `op.add`  | `aten.add.Tensor`            | `linalg.add`                 |
| `helion.relu`    | `torch.relu`           | `aten.relu.default`          | `linalg.generic` (maximumf)  |
| `helion.softmax` | `F.softmax`            | `aten._softmax.default`      | `linalg.softmax`             |
| `helion.conv2d`  | `F.conv2d`             | `aten.convolution.default`   | `linalg.conv_2d_nchw_fchw`  |

---

## Requirements

- Python 3.11+
- PyTorch 2.2+
- MLIR built from LLVM with Python bindings enabled (see [Building MLIR](#building-mlir))

---

## Setup

### 1. Clone and create a virtual environment

```bash
git clone <repo-url> helion-mlir-playground
cd helion-mlir-playground
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

For development (pytest etc.):

```bash
pip install -e ".[dev]"
```

### 3. Point Python at the MLIR bindings

```bash
source env.sh
```

`env.sh` sets `PYTHONPATH` to your local MLIR build.  Edit it if your LLVM
build lives somewhere other than
`~/Documents/Projects/llvm-project/build`.

---

## Running Examples

```bash
# Basic matmul (4x4)
python -m examples.torch_example

# MLP: matmul + relu
python -m examples.mlp_example

# Convolution
python -m examples.conv_example
```

Each script prints the FX graph, the Helion MLIR, and the lowered Linalg MLIR.

---

## CLI

The CLI lets you run any built-in example at any pipeline stage:

```bash
python cli.py <example> [options]
```

### Examples

```bash
# Default: matmul 4x4, linalg stage
python cli.py matmul

# Custom shape, stop at Helion dialect
python cli.py matmul --shape 8,8 --stage helion

# Lower all the way to LLVM dialect
python cli.py matmul --shape 16,16 --stage llvm

# MLP with float16
python cli.py mlp --dtype float16

# Convolution, write output to file
python cli.py conv --output conv.mlir

# Use torch.export frontend instead of FX
python cli.py matmul --frontend export
```

### Options

| Flag            | Default     | Description                                       |
|-----------------|-------------|---------------------------------------------------|
| `--shape DIMS`  | per-example | Comma-separated shape for first input (e.g. `4,4`) |
| `--shape2 DIMS` | per-example | Shape for second input                            |
| `--dtype`       | `float32`   | `float32`, `float16`, `float64`, `bfloat16`       |
| `--stage`       | `linalg`    | `helion`, `linalg`, `memref`, `llvm`              |
| `--frontend`    | `fx`        | `fx` or `export`                                  |
| `--output FILE` | stdout      | Write MLIR to a file                              |

---

## Running Tests

```bash
source .venv/bin/activate
source env.sh
pytest
```

Tests that require MLIR bindings are marked `@pytest.mark.mlir` and are
skipped automatically if `source env.sh` has not been run.

Run only the pure-Python tests (no MLIR needed):

```bash
pytest tests/test_torchlite.py
```

Run only MLIR-dependent tests:

```bash
pytest -m mlir
```

---

## Project Structure

```
helion-mlir-playground/
├── cli.py                    Command-line interface
├── Dockerfile                Reproducible container build
├── pyproject.toml            Project metadata and dev dependencies
├── requirements.txt          Pinned runtime dependencies
├── env.sh                    Sets PYTHONPATH for MLIR bindings
│
├── helion_ir/
│   ├── torchlite.py          Core IR dataclasses (TensorType, Value, Op, ...)
│   ├── helion.py             Helion-specific ops (HelionMatmul, HelionRelu, ...)
│   └── lowering.py           lower_to_helion() dispatch
│
├── frontend/
│   ├── torch_to_helion.py    FX graph → Helion MLIR  (ShapeProp-aware)
│   └── export_to_helion.py   torch.export → Helion MLIR
│
├── mlir_backend/
│   ├── emit_linalg.py        Helion ops → Linalg ops
│   └── emit_memref.py        Linalg → memref / LLVM dialect (PassManager)
│
├── examples/
│   ├── torch_example.py      Basic matmul
│   ├── mlp_example.py        matmul + relu
│   └── conv_example.py       conv2d
│
├── tests/
│   ├── conftest.py           Fixtures and MLIR skip helpers
│   ├── test_torchlite.py     IR dataclass tests (no MLIR)
│   ├── test_frontend.py      Frontend translation tests
│   ├── test_backend.py       Per-op lowering tests
│   └── test_pipeline.py      End-to-end tests
│
└── docs/
    ├── architecture.md       Pipeline architecture overview
    ├── ops.md                Supported operations reference
    └── lowering.md           PassManager pipeline details
```

---

## Building MLIR

MLIR must be compiled from the LLVM monorepo with Python bindings enabled.

```bash
git clone --depth=1 --branch llvmorg-18.1.8 \
    https://github.com/llvm/llvm-project.git
cd llvm-project
cmake -S llvm -B build \
    -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_ENABLE_PROJECTS="mlir" \
    -DLLVM_TARGETS_TO_BUILD="X86" \
    -DMLIR_ENABLE_BINDINGS_PYTHON=ON \
    -DCMAKE_C_COMPILER=clang \
    -DCMAKE_CXX_COMPILER=clang++
ninja -C build mlir-python-sources
```

Then update `env.sh` to point at your build directory and `source env.sh`.

---

## Docker

Build the image (includes the LLVM compile step — allow 30-60 minutes):

```bash
docker build -t helion-mlir-playground .
```

Run the default example:

```bash
docker run --rm helion-mlir-playground
```

Run the CLI inside Docker:

```bash
docker run --rm helion-mlir-playground python cli.py matmul --stage llvm
```

---

## Documentation

- [Architecture](docs/architecture.md) — pipeline stages in detail
- [Supported Operations](docs/ops.md) — op mapping reference
- [Lowering Pass Pipeline](docs/lowering.md) — PassManager pipeline details
