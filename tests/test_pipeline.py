"""
End-to-end pipeline tests.

Each test runs the full path: PyTorch module → FX → Helion MLIR → Linalg
(and optionally deeper lowering stages).

All tests are gated on MLIR Python bindings.
"""

import pytest
import torch
import torch.fx as fx
import torch.nn.functional as F

pytest.importorskip("mlir.ir", reason="MLIR Python bindings not available")

from frontend.torch_to_helion import translate_fx_to_helion
from mlir_backend.emit_linalg import lower_helion_to_linalg


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pipeline(model, *inputs, stage="linalg"):
    gm = fx.symbolic_trace(model)
    module = translate_fx_to_helion(gm, example_inputs=list(inputs))
    if stage == "helion":
        return module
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
# Backward compatibility: existing 4×4 matmul example still works
# ---------------------------------------------------------------------------

@pytest.mark.mlir
def test_e2e_matmul_4x4():
    class M(torch.nn.Module):
        def forward(self, x, y):
            return torch.matmul(x, y)
    x, y = torch.randn(4, 4), torch.randn(4, 4)
    module = _pipeline(M(), x, y)
    text = str(module)
    assert "linalg.matmul" in text
    assert "4x4xf32" in text


# ---------------------------------------------------------------------------
# Dynamic shapes
# ---------------------------------------------------------------------------

@pytest.mark.mlir
def test_e2e_matmul_dynamic_shapes():
    class M(torch.nn.Module):
        def forward(self, x, y):
            return torch.matmul(x, y)
    x, y = torch.randn(3, 5), torch.randn(5, 7)
    module = _pipeline(M(), x, y)
    text = str(module)
    assert "3x5xf32" in text
    assert "tensor<3x7xf32>" in text


# ---------------------------------------------------------------------------
# MLP: matmul + relu
# ---------------------------------------------------------------------------

@pytest.mark.mlir
def test_e2e_mlp():
    class MLP(torch.nn.Module):
        def forward(self, x, w):
            return torch.relu(torch.matmul(x, w))
    x, w = torch.randn(4, 8), torch.randn(8, 4)
    module = _pipeline(MLP(), x, w)
    text = str(module)
    assert "linalg.matmul" in text
    assert "linalg.generic" in text  # relu becomes linalg.generic
    assert "helion." not in text


# ---------------------------------------------------------------------------
# Add
# ---------------------------------------------------------------------------

@pytest.mark.mlir
def test_e2e_add():
    class M(torch.nn.Module):
        def forward(self, x, y):
            return torch.add(x, y)
    x, y = torch.randn(4, 4), torch.randn(4, 4)
    module = _pipeline(M(), x, y)
    text = str(module)
    assert "linalg.add" in text
    assert "helion." not in text


# ---------------------------------------------------------------------------
# Softmax
# ---------------------------------------------------------------------------

@pytest.mark.mlir
def test_e2e_softmax():
    class M(torch.nn.Module):
        def forward(self, x):
            return F.softmax(x, dim=1)
    x = torch.randn(4, 8)
    module = _pipeline(M(), x)
    text = str(module)
    assert "linalg.softmax" in text
    assert "helion." not in text


# ---------------------------------------------------------------------------
# Conv2d
# ---------------------------------------------------------------------------

@pytest.mark.mlir
def test_e2e_conv2d():
    class M(torch.nn.Module):
        def forward(self, x, w):
            return F.conv2d(x, w)
    x, w = torch.randn(1, 3, 8, 8), torch.randn(16, 3, 3, 3)
    module = _pipeline(M(), x, w)
    text = str(module)
    assert "linalg.conv_2d_nchw_fchw" in text
    assert "helion." not in text


# ---------------------------------------------------------------------------
# Full LLVM lowering
# ---------------------------------------------------------------------------

@pytest.mark.mlir
def test_e2e_full_llvm_matmul():
    class M(torch.nn.Module):
        def forward(self, x, y):
            return torch.matmul(x, y)
    x, y = torch.randn(4, 4), torch.randn(4, 4)
    module = _pipeline(M(), x, y, stage="llvm")
    assert "llvm.func" in str(module)


# ---------------------------------------------------------------------------
# Helion stage output (before lowering)
# ---------------------------------------------------------------------------

@pytest.mark.mlir
def test_e2e_helion_stage():
    class M(torch.nn.Module):
        def forward(self, x, y):
            return torch.matmul(x, y)
    x, y = torch.randn(4, 4), torch.randn(4, 4)
    module = _pipeline(M(), x, y, stage="helion")
    assert "helion.matmul" in str(module)
    assert "linalg." not in str(module)
