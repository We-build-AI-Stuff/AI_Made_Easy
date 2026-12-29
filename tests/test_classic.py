"""Classic ML pipelines: generated scikit-learn scripts run, and rules hold."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from verify_classic import SCENARIOS, pipeline, run_graph, sweep_graph  # noqa: E402

from ai_made_easy.core.classic import catalog as ml  # noqa: E402
from ai_made_easy.core.codegen import CodegenError, generate  # noqa: E402
from ai_made_easy.core.targets import RENDERERS  # noqa: E402

pytest.importorskip("sklearn")
pytest.importorskip("pandas")


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_classic_scenarios_run(name, tmp_path):
    if name == "xgboost":
        pytest.importorskip("xgboost")
    if name == "images":
        pytest.importorskip("PIL")
    build, expect = SCENARIOS[name]
    run_graph(build(tmp_path), tmp_path, expect)


@pytest.mark.parametrize("est", ml.ESTIMATORS, ids=lambda e: e.type_id)
def test_every_estimator_fits(est, tmp_path):
    if est.package != "scikit-learn":
        pytest.importorskip(est.package)
    run_graph(sweep_graph(est), tmp_path)


def _errors(blocks):
    return [i.message for i in pipeline("x", blocks).validate() if i.severity == "error"]


@pytest.mark.parametrize("blocks, fragment", [
    ([("data.sklearn", {}), ("ml.svc", {}), ("core.dense", {})], "neural-network block"),
    ([("data.sklearn", {}), ("ml.svc", {}), ("ml.ridge", {})], "only one estimator"),
    ([("data.text_csv", {}), ("prep.normalize", {}), ("ml.multinomial_nb", {})],
     "non-negative features"),
    ([("data.sklearn", {}), ("ml.svc", {}), ("ml.hyperparameter_search", {"param_grid": "C 1"})],
     "param_grid"),
    ([("data.sklearn", {"dataset": "diabetes"}), ("ml.select_k_best", {}), ("ml.ridge", {})],
     "does not match the regression"),
    ([("data.sklearn", {}), ("ml.tfidf", {}), ("ml.svc", {})], "needs a text dataset"),
    ([("data.audio_folder", {}), ("ml.svc", {})], "not supported by classic ML"),
    ([("data.sklearn", {}), ("ml.logistic_regression", {"penalty": "l1"})], "does not support"),
])
def test_classic_rules(blocks, fragment):
    assert any(fragment in m for m in _errors(blocks)), _errors(blocks)


def test_valid_classic_pipeline_has_no_errors_and_no_input_requirement():
    assert _errors([("data.sklearn", {}), ("prep.normalize", {}),
                    ("ml.random_forest_classifier", {})]) == []


def test_classic_pipeline_exports_only_as_sklearn():
    g = pipeline("p", [("data.sklearn", {}), ("ml.random_forest_classifier", {})])
    ast.parse(RENDERERS["sklearn_train"](g))
    with pytest.raises(CodegenError, match="scikit-learn pipeline"):
        generate(g, "pytorch")


@pytest.mark.parametrize(("penalty", "ratio"), [("l2", 0.0), ("l1", 1.0),
                                                ("elasticnet", 0.25), ("None", 0.0)])
def test_logistic_penalties_in_generated_scripts(penalty, ratio):
    from ai_made_easy.core.codegen.training_gen import generate_training

    graph = pipeline("linear", [("data.sklearn", {}), ("ml.logistic_regression", {
        "penalty": penalty, "solver": "saga", "l1_ratio": 0.25, "C": 4.0})])
    namespace = {"__name__": "generated"}
    exec(generate_training(graph, "sklearn"), namespace)
    model = namespace["build_pipeline"]().named_steps["model"]
    params = model.get_params()
    if "penalty" in params:
        assert params["penalty"] == (None if penalty == "None" else penalty)
        assert params["C"] == 4.0
    else:
        assert params["l1_ratio"] == ratio
        if "alpha" in params:
            assert params["alpha"] == (0.0 if penalty == "None" else 0.25)
        else:
            assert params["C"] == (float("inf") if penalty == "None" else 4.0)


@pytest.mark.parametrize("kind", ["classifier", "regressor"])
def test_passive_aggressive_preserves_strength_and_grid(kind):
    from ai_made_easy.core.codegen.training_gen import generate_training

    graph = pipeline("online", [
        ("data.sklearn", {"dataset": "wine" if kind == "classifier" else "diabetes"}),
        ("ml.passive_aggressive_" + kind, {"C": 2.0}),
        ("ml.hyperparameter_search", {"param_grid": "C: 0.1, 1.0"})])
    namespace = {"__name__": "generated"}
    exec(generate_training(graph, "sklearn"), namespace)
    model = namespace["build_pipeline"]().named_steps["model"]
    key = "C" if hasattr(model, "C") else "eta0"
    assert getattr(model, key) == 2.0
    assert namespace["PARAM_GRID"] == {"model__" + key: [0.1, 1.0]}
    if key == "eta0":
        assert model.learning_rate == "pa1" and model.penalty is None


@pytest.mark.parametrize(("kind", "loss"), [("classifier", "squared_hinge"),
                                            ("regressor", "squared_epsilon_insensitive")])
def test_squared_passive_aggressive_search(kind, loss):
    from sklearn.model_selection import GridSearchCV

    from ai_made_easy.core.codegen.training_gen import generate_training

    graph = pipeline("online", [
        ("data.sklearn", {"dataset": "wine" if kind == "classifier" else "diabetes"}),
        ("ml.passive_aggressive_" + kind, {}),
        ("ml.hyperparameter_search", {"param_grid": f"C: 0.1, 1.0; loss: {loss}"})])
    namespace = {"__name__": "generated"}
    exec(generate_training(graph, "sklearn"), namespace)
    search = GridSearchCV(namespace["build_pipeline"](), namespace["PARAM_GRID"],
                          cv=2, error_score="raise")
    search.fit([[0.0], [1.0]] * 10, [0, 1] * 10)
    model = search.best_estimator_.named_steps["model"]
    if hasattr(model, "C"):
        assert model.loss == loss
    else:
        assert model.learning_rate == "pa2"
