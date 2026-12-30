"""Exercise both history menu actions through the real desktop worker."""
from __future__ import annotations

import csv
import threading

import pytest

pytest.importorskip("PySide6")

from PySide6 import QtCore, QtWidgets  # noqa: E402

from ai_made_easy.core import api  # noqa: E402
from ai_made_easy.ui.context_exports import ExportActions  # noqa: E402


class Context(ExportActions, QtCore.QObject):
    status_message = QtCore.Signal(str)

    def _last_dir(self):
        return "."


@pytest.fixture()
def ctx(qtbot):
    context = Context()
    context.window = QtWidgets.QWidget()
    qtbot.addWidget(context.window)
    return context


@pytest.mark.parametrize("epochs", [False, True])
def test_history_worker_keeps_ui_responsive(ctx, monkeypatch, tmp_path, qtbot, epochs):
    from ai_made_easy.core.runs.export import export_runs
    from ai_made_easy.core.runs.history import RunHistory

    history = RunHistory(tmp_path / "runs")
    run = history.create({"name": "example"}, data_fingerprint="")
    history.append_epoch(run.run_id, {"epoch": 1, "metrics": {"loss": 0.25}})
    path = tmp_path / ("epochs.csv" if epochs else "runs.csv")
    calls, messages = [], []
    started, release = threading.Event(), threading.Event()
    main = threading.get_ident()

    def choose(parent, title, suggested, filters):
        assert suggested.endswith(path.name)
        return str(path), "CSV (*.csv)"

    def write(out, **kwargs):
        calls.append(threading.get_ident())
        started.set()
        assert release.wait(5)
        return export_runs(history, out, **kwargs)

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", choose)
    monkeypatch.setattr(api, "export_runs", write)
    ctx.status_message.connect(messages.append)
    try:
        (ctx.act_export_epochs if epochs else ctx.act_export_runs)(False)
        qtbot.waitUntil(started.is_set)
        assert calls[0] != main
        ctx.act_export_runs()
        assert "already in progress" in messages[-1]
    finally:
        release.set()
    qtbot.waitUntil(lambda: not ctx._writing_history)
    assert len(calls) == 1
    assert messages[-1] == f"Wrote 1 {'epoch' if epochs else 'run'} to {path}"
    with path.open(encoding="utf-8", newline="") as stream:
        row, = csv.DictReader(stream)
    assert row["run_id"] == run.run_id
    assert ("loss" in row) is epochs


def test_cancel_error_and_retry_history_export(ctx, qtbot, monkeypatch, tmp_path):
    paths = iter(["", str(tmp_path / "report"), str(tmp_path / "report.csv")])
    calls, warnings = [], []
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *args: (next(paths), "Parquet (*.parquet)"))
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda parent, title, error: warnings.append((title, error, threading.get_ident())))

    def write(path, *, fmt, epochs):
        calls.append((fmt, epochs))
        if len(calls) == 1:
            raise PermissionError("read-only file")
        return {"rows": 2, "path": path}

    monkeypatch.setattr(api, "export_runs", write)
    ctx.act_export_runs()
    assert not ctx._writing_history and not calls
    ctx.act_export_epochs()
    qtbot.waitUntil(lambda: bool(warnings))
    assert warnings == [("Export Epoch History", "read-only file", threading.get_ident())]
    ctx.act_export_runs()
    qtbot.waitUntil(lambda: not ctx._writing_history)
    assert calls == [("parquet", True), ("", False)]


def test_closed_window_discards_late_result(qtbot, monkeypatch):
    from types import SimpleNamespace

    from shiboken6 import delete

    from ai_made_easy.ui.features import tools

    queued = []
    monkeypatch.setattr(tools, "threading", SimpleNamespace(
        Thread=lambda target, daemon: SimpleNamespace(start=lambda: queued.append(target))))
    window = QtWidgets.QWidget()
    worker = tools.Background(window)
    results = []
    worker.done.connect(lambda result, error: results.append(result))
    worker.start(lambda: 42)
    delete(window)
    queued.pop()()
    assert results == []
