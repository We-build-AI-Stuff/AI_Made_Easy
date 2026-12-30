"""Run history, headless run manager and the core API run surface."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest
from conftest import tiny_classifier_dict

from ai_made_easy.core import api
from ai_made_easy.core.graph import Graph
from ai_made_easy.core.runner.manager import RunManager, resolve_framework
from ai_made_easy.core.runs.history import RunHistory, compare, graph_params


def test_history_create_update_list_delete(tmp_path):
    h = RunHistory(tmp_path)
    a = h.create(tiny_classifier_dict(), project="p1")
    b = h.create(tiny_classifier_dict(lr=0.1), project="p2", tags=["x"])
    assert {r.run_id for r in h.list()} == {a.run_id, b.run_id}
    assert [r.run_id for r in h.list(project="p2")] == [b.run_id]
    h.append_epoch(a.run_id, {"type": "epoch", "epoch": 1, "total": 2,
                              "metrics": {"val_loss": 0.9, "accuracy": 0.5, "lr": 0.1}})
    h.append_epoch(a.run_id, {"type": "epoch", "epoch": 2, "total": 2,
                              "metrics": {"val_loss": 1.2, "accuracy": 0.7}})
    rec = h.get(a.run_id)
    assert rec.epochs_done == 2
    assert rec.best_metrics == {"val_loss": 0.9, "accuracy": 0.7}  # lr is not a metric
    (h.path(a.run_id) / "metrics.json").write_text(json.dumps({"accuracy": 0.66, "cm": [[1]]}), encoding="utf-8")
    rec = h.finalize(a.run_id, "finished", 0)
    assert rec.final_metrics == {"accuracy": 0.66} and rec.duration is not None
    assert len(h.epochs(a.run_id)) == 2
    h.delete(b.run_id)
    assert not h.exists(b.run_id)
    with pytest.raises(KeyError):
        h.get("../etc")


def test_graph_params_and_compare(tmp_path):
    h = RunHistory(tmp_path)
    a = h.create(tiny_classifier_dict(lr=0.05))
    b = h.create(tiny_classifier_dict(lr=0.2, units=16))
    assert graph_params(tiny_classifier_dict())["opt.lr"] == 0.05
    result = compare([a, b])
    assert result["params"] == {"d1.units": [8, 16], "opt.lr": [0.05, 0.2]}


def test_mark_interrupted_only_touches_dead_processes(tmp_path):
    import os

    h = RunHistory(tmp_path)
    dead = h.create(tiny_classifier_dict())
    h.update(dead.run_id, status="running", pid=999_999)
    alive = h.create(tiny_classifier_dict())
    h.update(alive.run_id, status="running", pid=os.getpid())
    assert h.mark_interrupted() == 1
    assert h.get(dead.run_id).status == "failed"
    assert h.get(alive.run_id).status == "running"


def test_resolve_framework():
    nn = Graph.from_dict(tiny_classifier_dict())
    assert resolve_framework(nn) == "pytorch"
    assert resolve_framework(nn, "keras") == "keras"
    with pytest.raises(ValueError):
        resolve_framework(nn, "sklearn")
    classic = Graph.from_dict(api.read_sample("classic_random_forest.json"))
    assert resolve_framework(classic) == "sklearn"


def test_manager_records_a_real_pytorch_run(tmp_path):
    pytest.importorskip("torch")
    mgr = RunManager(RunHistory(tmp_path))
    seen = []
    mgr.subscribe(lambda run_id, ev: seen.append(ev["type"]))
    run_id = mgr.start(Graph.from_dict(tiny_classifier_dict()), project="demo")
    status = mgr.wait(run_id, timeout=300)
    assert status["state"] == "finished", status
    rec = mgr.history.get(run_id)
    assert rec.status == "finished" and rec.returncode == 0
    assert rec.epochs_done == 2 and len(mgr.history.epochs(run_id)) == 2
    assert "accuracy" in rec.final_metrics
    assert "torch" in rec.env["packages"]
    assert (mgr.history.path(run_id) / "metrics.json").exists()
    assert {"env", "epoch", "done"} <= set(seen)


def test_manager_records_a_classic_run(tmp_path):
    pytest.importorskip("sklearn")
    data = api.read_sample("classic_random_forest.json")
    for node in data["nodes"]:
        if node["type"] == "ml.random_forest_classifier":
            node["params"]["n_estimators"] = 10
    mgr = RunManager(RunHistory(tmp_path))
    run_id = mgr.start(Graph.from_dict(data))
    assert mgr.wait(run_id, timeout=300)["state"] == "finished"
    rec = mgr.history.get(run_id)
    assert rec.framework == "sklearn" and rec.final_metrics


def test_manager_marks_crashed_worker_failed(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import ai_made_easy.core.runner.manager as m

    monkeypatch.setattr(m, "export_training", lambda g, fw, out: _crash_script(out))
    mgr = RunManager(RunHistory(tmp_path))
    run_id = mgr.start(Graph.from_dict(tiny_classifier_dict()))
    assert mgr.wait(run_id, timeout=60)["state"] == "failed"
    rec = mgr.history.get(run_id)
    assert rec.status == "failed" and "boom" in rec.error


def _crash_script(out):
    from pathlib import Path

    path = Path(out) / "crash.py"
    path.write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    return path


def test_api_run_surface(tmp_path):
    pytest.importorskip("torch")
    api.set_manager(RunManager(RunHistory(tmp_path)))
    try:
        with pytest.raises(api.ApiError):
            bad = tiny_classifier_dict()
            bad["edges"] = []
            api.start_training(bad)
        a = api.start_training(tiny_classifier_dict(epochs=1), project="p")["run_id"]
        b = api.start_training(tiny_classifier_dict(epochs=1, lr=0.1), project="p")["run_id"]
        api.manager().wait(a, 300)
        api.manager().wait(b, 300)
        listing = api.list_runs("p")
        assert listing["count"] == 2 and "graph" not in listing["runs"][0]
        detail = api.get_run(a)
        assert detail["epochs"] and "metrics.json" in detail["artifacts"]
        cmp = api.compare_runs([a, b])
        assert cmp["params"]["opt.lr"] == [0.05, 0.1]
        assert api.update_run(a, tags=["best"], note="ok")["tags"] == ["best"]
        api.delete_run(b)
        assert api.list_runs("p")["count"] == 1
    finally:
        api.set_manager(None)


def test_api_validate_reports_fixes_and_shapes():
    data = tiny_classifier_dict()
    result = api.validate(data)
    assert result["valid"] and result["shapes"]["d2"] == [3]
    with pytest.raises(api.ApiError):
        api.generate(data, "nope")
    assert "class" in api.generate(data, "pytorch_model")
    assert {t["id"] for t in api.targets()["targets"]} >= {"pytorch_model", "sklearn_train"}


def test_cli_runs_lists_history(isolated_home):
    import os

    env = {**os.environ, "AIME_HOME": str(isolated_home)}
    h = RunHistory(isolated_home / "runs")
    rec = h.create(tiny_classifier_dict(), project="cli")
    out = subprocess.run([sys.executable, "-m", "ai_made_easy.cli", "runs"],
                         capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0 and rec.run_id in out.stdout
    out = subprocess.run([sys.executable, "-m", "ai_made_easy.cli", "runs", "show", rec.run_id],
                         capture_output=True, text=True, env=env, timeout=120)
    assert json.loads(out.stdout)["project"] == "cli"


@pytest.mark.parametrize("framework", ["pytorch", "keras"])
def test_deterministic_runs_reproduce_exactly(tmp_path, framework):
    pytest.importorskip("torch")
    if framework == "keras":
        pytest.importorskip("keras")
    data = tiny_classifier_dict(epochs=2)
    next(n for n in data["nodes"] if n["id"] == "trainer")["params"]["deterministic"] = True
    mgr = RunManager(RunHistory(tmp_path))
    a = mgr.start(Graph.from_dict(data), framework)
    mgr.wait(a, 300)
    b = mgr.start(Graph.from_dict(data), framework)
    mgr.wait(b, 300)
    ra, rb = mgr.history.get(a), mgr.history.get(b)
    assert ra.status == rb.status == "finished", (ra.error, rb.error)
    assert [e["metrics"] for e in mgr.history.epochs(a)] == \
        [e["metrics"] for e in mgr.history.epochs(b)]


@pytest.mark.parametrize("code, failures, expected", [(5, 2, 3), (32, 1, 2), (5, 99, 6), (None, 1, 1)])
def test_run_record_replacement_retries_only_windows_locks(tmp_path, monkeypatch, code,
                                                            failures, expected):
    from pathlib import Path

    history = RunHistory(tmp_path)
    record = history.create(tiny_classifier_dict())
    folder = history.path(record.run_id)
    neighbor = folder / "run.tmp"
    neighbor.write_bytes(b"unrelated")
    replace = Path.replace
    calls = []

    def locked(path, target):
        calls.append(path)
        if len(calls) <= failures:
            error = PermissionError("locked")
            error.winerror = code
            raise error
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", locked)
    if expected <= failures:
        with pytest.raises(PermissionError, match="locked"):
            history.update(record.run_id, name="updated")
        assert history.get(record.run_id).name == record.name
    else:
        history.update(record.run_id, name="updated")
        assert history.get(record.run_id).name == "updated"
    assert len(calls) == expected
    assert neighbor.read_bytes() == b"unrelated"
    assert set(folder.iterdir()) == {neighbor, folder / "run.json"}


@pytest.mark.parametrize("method", ["update", "append_epoch", "finalize"])
def test_history_write_error_does_not_strand_event_reader(tmp_path, monkeypatch, method):
    from ai_made_easy.core.runner.manager import TrainingRun

    history = RunHistory(tmp_path)
    record = history.create(tiny_classifier_dict())
    run = TrainingRun(record.run_id, tmp_path / "script.py", tmp_path, history)
    events = []
    run.listeners.append(lambda rid, event: events.append(event))

    def denied(*args, **kwargs):
        raise PermissionError("record is locked")

    monkeypatch.setattr(history, method, denied)
    run.record({"type": "env", "python": "3.12"})
    run.record({"type": "epoch", "epoch": 1, "total": 1, "metrics": {"loss": 0.1}})
    run.record({"type": "done", "returncode": 0})
    assert run.state == "failed" and "record is locked" in run.error
    assert events[-1]["type"] == "done" and events[-1]["returncode"] != 0
    assert any(event["type"] == "error" for event in events)
    if method != "finalize":
        assert history.get(record.run_id).status == "failed"


def test_worker_completes_after_environment_write_failure(tmp_path, monkeypatch):
    history = RunHistory(tmp_path)
    manager = RunManager(history)
    update = history.update

    def block_env(run_id, **fields):
        if "env" in fields:
            raise PermissionError("locked run.json")
        return update(run_id, **fields)

    def write(folder):
        script = folder / "stage.py"
        script.write_text("print('still draining')", encoding="utf-8")
        return script

    monkeypatch.setattr(history, "update", block_env)
    run_id = manager.start_stage(Graph.from_dict(tiny_classifier_dict()), write)
    status = manager.wait(run_id, timeout=30)
    assert status["state"] == "failed" and "locked run.json" in status["error"]
    assert "still draining" in status["log_tail"]
    assert history.get(run_id).status == "failed"


def test_failed_final_save_keeps_resume_checkpoint(tmp_path, monkeypatch):
    history = RunHistory(tmp_path)
    record = history.create(tiny_classifier_dict())
    checkpoint = history.path(record.run_id) / "resume.pt"
    checkpoint.write_bytes(b"checkpoint")

    def fail(record):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(history, "save", fail)
        with pytest.raises(OSError, match="disk full"):
            history.finalize(record.run_id, "finished", 0)
    assert checkpoint.read_bytes() == b"checkpoint"
    history.finalize(record.run_id, "finished", 0)
    assert not checkpoint.exists()
