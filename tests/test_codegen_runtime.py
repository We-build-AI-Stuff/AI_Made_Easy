"""Generated code is executed, not just compiled: for every model-flow block
(and the risky parameter variants), the real PyTorch / Keras output shape must
equal the shape the designer inferred."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("KERAS_BACKEND", "torch")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from verify_codegen import VARIANTS, block_cases, known_keras_gap, run_keras, run_torch  # noqa: E402

from ai_made_easy.core.registry import get_registry  # noqa: E402
from ai_made_easy.core.spec import missing_requirements  # noqa: E402

CASES = list(block_cases(VARIANTS))
IDS = [f"{t}-{'x'.join(map(str, s))}-{i}" for i, (t, s, _p, _g) in enumerate(CASES)]


def test_every_model_block_is_exercised():
    covered = {t for t, *_ in CASES}
    nn_blocks = {b.type_id for b in get_registry().all()
                 if b.shape_fn is not None and b.builder is None
                 and b.type_id not in ("core.input", "core.output")
                 and not missing_requirements(b)}  # optional extras: their CI job runs them
    assert nn_blocks - covered == set(), "blocks without a runnable test case"


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_pytorch_runtime_shape(case):
    pytest.importorskip("torch")
    _type_id, _shape, _params, graph = case
    assert run_torch(graph) == tuple(graph.infer_shapes()["out"])


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_keras_runtime_shape(case):
    pytest.importorskip("torch")
    pytest.importorskip("keras")
    type_id, _shape, params, graph = case
    if not get_registry().get(type_id).supports("keras"):
        pytest.skip("PyTorch-only block")
    from ai_made_easy.core.codegen import CodegenError

    try:
        got, want = run_keras(graph)
    except CodegenError as exc:
        if known_keras_gap(type_id, params, exc):
            pytest.skip(str(exc))
        raise
    assert got == want


@pytest.mark.parametrize("block,shape,params", [
    ("core.upsample1d", [2, 5], {"mode": "linear", "scale_factor": 3}),
    ("core.upsample1d", [3, 1], {"mode": "linear", "scale_factor": 2}),
    ("core.upsample3d", [2, 3, 4, 5], {"mode": "trilinear", "scale_factor": 2}),
    ("core.upsample3d", [1, 2, 1, 3], {"mode": "trilinear", "scale_factor": 3}),
    ("core.adaptive_avgpool1d", [2, 7], {"output_size": 3}),
    ("core.adaptive_maxpool1d", [2, 7], {"output_size": 3}),
    ("core.adaptive_avgpool2d", [4, 15, 15], {"output_size": 2}),
    ("core.adaptive_avgpool2d", [2, 16, 12], {"output_size": 3}),
    ("core.adaptive_maxpool2d", [3, 9, 10], {"output_size": 3}),
    ("core.adaptive_avgpool3d", [2, 4, 5, 7], {"output_size": 2}),
    ("core.adaptive_maxpool3d", [2, 4, 5, 7], {"output_size": 2}),
])
def test_keras_spatial_values_match_pytorch(block, shape, params, tmp_path):
    """Check interpolation and overlapping pool boundaries on distinct channels."""
    import numpy as np
    from verify_codegen import _graph_for

    from ai_made_easy.core.codegen import class_name_for, generate

    torch = pytest.importorskip("torch")
    keras = pytest.importorskip("keras")
    graph = _graph_for(block, shape, params)
    data = np.random.default_rng(7).normal(size=(2, *shape)).astype("float32")
    pt = {"__name__": "generated_pt"}
    kt = {"__name__": "generated_keras"}
    exec(generate(graph, "pytorch"), pt)
    exec(generate(graph, "keras"), kt)
    with torch.no_grad():
        expected = pt[class_name_for(graph.name)]()(torch.from_numpy(data)).numpy()
        model = kt["build_model"]()
        x = np.moveaxis(data, 1, -1)
        expected = np.moveaxis(expected, 1, -1)
        path = tmp_path / "spatial.keras"
        model.save(path)
        for candidate in (model, keras.models.load_model(path)):
            got = keras.ops.convert_to_numpy(candidate(x))
            np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("type_id,params,reason,expected", [
    ("core.lstm", {"proj_size": 16}, "LSTM with a projection (proj_size)", 0),
    ("core.pretrained_backbone", {}, "resnet18 is not in keras.applications", 0),
    ("core.upsample1d", {"mode": "linear"}, "linear interpolation in 1-D", 1),
    ("core.lstm", {}, "LSTM with a projection (proj_size)", 1),
    ("core.lstm", {"proj_size": 16}, "unrelated error", 1),
])
def test_verifier_distinguishes_known_keras_gaps(monkeypatch, capsys, type_id, params, reason,
                                                 expected):
    import verify_codegen as verifier

    from ai_made_easy.core.codegen import CodegenError

    graph = verifier._graph_for(type_id, [3, 64, 64] if "backbone" in type_id else [8, 16], params)

    def unsupported(g):
        raise CodegenError(f"1 block(s) have no Keras equivalent: {reason}")

    monkeypatch.setattr(sys, "argv", ["verify_codegen.py", "--keras", "-v"])
    monkeypatch.setattr(verifier, "block_cases", lambda _: [(type_id, [], params, graph)])
    monkeypatch.setattr(verifier, "run_torch", lambda g: tuple(g.infer_shapes()["out"]))
    monkeypatch.setattr(verifier, "run_keras", unsupported)
    assert verifier.main() == expected
    result = capsys.readouterr().out
    assert ("FAIL keras" if expected else "SKIP keras") in result
