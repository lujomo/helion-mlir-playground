# Helion MLIR Playground — Dockerfile
#
# Two-stage build:
#   Stage 1 (llvm-builder): Compiles LLVM/MLIR from source with Python bindings.
#   Stage 2 (app):          Installs the playground and runs examples.
#
# ⚠  The LLVM build stage takes 30–60 minutes depending on your machine.
#    On CI, push the llvm-builder image to a registry and pull it as a cache
#    source to avoid rebuilding on every commit.
#
# Quick start (without Docker):
#   Build LLVM locally and run `source env.sh` — see README for details.
#
# Build:
#   docker build -t helion-mlir-playground .
#
# Run the default matmul example:
#   docker run --rm helion-mlir-playground
#
# Run the CLI:
#   docker run --rm helion-mlir-playground python cli.py matmul --stage llvm

# ─────────────────────────────────────────────
# Stage 1: Build MLIR with Python bindings
# ─────────────────────────────────────────────
FROM python:3.11-slim AS llvm-builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake \
    ninja-build \
    clang \
    lld \
    git \
    ccache \
    && rm -rf /var/lib/apt/lists/*

ARG LLVM_TAG=llvmorg-18.1.8
RUN git clone --depth=1 --branch ${LLVM_TAG} \
    https://github.com/llvm/llvm-project.git /llvm-project

RUN cmake -S /llvm-project/llvm -B /llvm-project/build \
    -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_ENABLE_PROJECTS="mlir" \
    -DLLVM_TARGETS_TO_BUILD="X86" \
    -DMLIR_ENABLE_BINDINGS_PYTHON=ON \
    -DLLVM_ENABLE_LLD=ON \
    -DCMAKE_C_COMPILER=clang \
    -DCMAKE_CXX_COMPILER=clang++ \
    -DPython3_EXECUTABLE=$(which python3)

RUN ninja -C /llvm-project/build mlir-python-sources

# ─────────────────────────────────────────────
# Stage 2: Application image
# ─────────────────────────────────────────────
FROM python:3.11-slim

# Copy the built MLIR Python packages from Stage 1
COPY --from=llvm-builder \
    /llvm-project/build/tools/mlir/python_packages/mlir_core \
    /opt/mlir_core

ENV PYTHONPATH=/opt/mlir_core

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt pytest pytest-timeout

# Copy project source
COPY . .

# Default command: run the matmul example
CMD ["python", "-m", "examples.torch_example"]
