"""
Tests for the frontend translation modules.

ShapeProp and MLIR-dependent tests are gated with pytest.importorskip / skip
so the suite can run even without MLIR bindings.
"""

import operator
import pytest
import torch
import torch.fx as fx
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# ShapeProp helpers (torch-only, no MLIR)
# ---------------------------------------------------------------------------

def _run_shape_prop(model, *example_inputs):
    from torch.fx.passes.shape_prop import ShapeProp
    gm = fx.symbolic_trace(model)
    ShapeProp(gm).propagate(*example_inputs)
    return gm


def _node_shape(gm, name):
    for node in gm.graph.nodes:
        if node.name == name:
            meta = node.meta.get("tensor_meta")
            if meta is not None:
                return tuple(meta.shape)
    return None


# ---------------------------------------------------------------------------
# ShapeProp shape verification
# ---------------------------------------------------------------------------

def test_shape_prop_matmul():
    class M(torch.nn.Module):
        def forward(self, x, y):
            return torch.matmul(x, y)
    gm = _run_shape_prop(M(), torch.randn(3, 5), torch.randn(5, 7))
    # The output node's shape should be (3, 7)
    output_shape = None
    for node in gm.graph.nodes:
        if node.op == "output":
            arg = node.args[0]
            if hasattr(arg, "meta"):
                meta = arg.meta.get("tensor_meta")
                if meta is not None:
                    output_shape = tuple(meta.shape)
    # ShapeProp stores result on call_function nodes, not output
    for node in gm.graph.nodes:
        if node.op == "call_function" and node.target is torch.matmul:
            meta = node.meta.get("tensor_meta")
            if meta is not None:
                assert tuple(meta.shape) == (3, 7)
            break


def test_shape_prop_relu():
    class M(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x)
    gm = _run_shape_prop(M(), torch.randn(4, 8))
    for node in gm.graph.nodes:
        if node.op == "call_function" and node.target is torch.relu:
            meta = node.meta.get("tensor_meta")
            assert tuple(meta.shape) == (4, 8)
            break


# ---------------------------------------------------------------------------
# translate_fx_to_helion — MLIR-gated tests
# ---------------------------------------------------------------------------

@pytest.mark.mlir
def test_translate_matmul_dynamic_shapes():
    pytest.importorskip("mlir.ir")
    from frontend.torch_to_helion import translate_fx_to_helion

    class M(torch.nn.Module):
        def forward(self, x, y):
            return torch.matmul(x, y)

    x, y = torch.randn(3, 5), torch.randn(5, 7)
    gm = fx.symbolic_trace(M())
    module = translate_fx_to_helion(gm, example_inputs=[x, y])
    mlir_str = str(module)
    assert "helion.matmul" in mlir_str
    assert "3x5xf32" in mlir_str or "tensor<3x5xf32>" in mlir_str
    assert "tensor<3x7xf32>" in mlir_str


@pytest.mark.mlir
def test_translate_add():
    pytest.importorskip("mlir.ir")
    from frontend.torch_to_helion import translate_fx_to_helion

    class M(torch.nn.Module):
        def forward(self, x, y):
            return torch.add(x, y)

    x, y = torch.randn(4, 4), torch.randn(4, 4)
    gm = fx.symbolic_trace(M())
    module = translate_fx_to_helion(gm, example_inputs=[x, y])
    assert "helion.add" in str(module)


@pytest.mark.mlir
def test_translate_relu():
    pytest.importorskip("mlir.ir")
    from frontend.torch_to_helion import translate_fx_to_helion

    class M(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x)

    x = torch.randn(4, 8)
    gm = fx.symbolic_trace(M())
    module = translate_fx_to_helion(gm, example_inputs=[x])
    assert "helion.relu" in str(module)


@pytest.mark.mlir
def test_translate_softmax():
    pytest.importorskip("mlir.ir")
    from frontend.torch_to_helion import translate_fx_to_helion

    class M(torch.nn.Module):
        def forward(self, x):
            return F.softmax(x, dim=1)

    x = torch.randn(4, 8)
    gm = fx.symbolic_trace(M())
    module = translate_fx_to_helion(gm, example_inputs=[x])
    mlir_str = str(module)
    assert "helion.softmax" in mlir_str
    # dim attribute should be present
    assert "dim" in mlir_str


@pytest.mark.mlir
def test_translate_conv2d():
    pytest.importorskip("mlir.ir")
    from frontend.torch_to_helion import translate_fx_to_helion

    class M(torch.nn.Module):
        def forward(self, x, w):
            return F.conv2d(x, w)

    x, w = torch.randn(1, 3, 8, 8), torch.randn(16, 3, 3, 3)
    gm = fx.symbolic_trace(M())
    module = translate_fx_to_helion(gm, example_inputs=[x, w])
    assert "helion.conv2d" in str(module)


@pytest.mark.mlir
def test_translate_no_example_inputs_backward_compat():
    """Calling without example_inputs still works (falls back to 4×4 shapes)."""
    pytest.importorskip("mlir.ir")
    from frontend.torch_to_helion import translate_fx_to_helion

    class M(torch.nn.Module):
        def forward(self, x, y):
            return torch.matmul(x, y)

    gm = fx.symbolic_trace(M())
    module = translate_fx_to_helion(gm.graph)  # bare Graph, no example_inputs
    assert "helion.matmul" in str(module)


# ---------------------------------------------------------------------------
# export frontend
# ---------------------------------------------------------------------------

@pytest.mark.mlir
def test_export_frontend_matmul():
    pytest.importorskip("mlir.ir")
    from frontend.export_to_helion import translate_export_to_helion

    class M(torch.nn.Module):
        def forward(self, x, y):
            return torch.matmul(x, y)

    x, y = torch.randn(4, 4), torch.randn(4, 4)
    ep = torch.export.export(M(), (x, y))
    module = translate_export_to_helion(ep)
    assert "helion.matmul" in str(module)


@pytest.mark.mlir
def test_export_frontend_relu():
    pytest.importorskip("mlir.ir")
    from frontend.export_to_helion import translate_export_to_helion

    class M(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x)

    x = torch.randn(4, 8)
    ep = torch.export.export(M(), (x,))
    module = translate_export_to_helion(ep)
    assert "helion.relu" in str(module)
