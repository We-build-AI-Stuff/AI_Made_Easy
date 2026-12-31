"""Resume must not destroy a saved history when the disk fills up."""
import tempfile
from pathlib import Path

import pytest

from ai_made_easy.core.runs.history import RunHistory


@pytest.mark.parametrize("filename", ["epochs.jsonl", "run.json"])
def test_resume_write_failure_preserves_log_and_summary(tmp_path, monkeypatch, filename):
    history = RunHistory(tmp_path)
    run = history.create({}, data_fingerprint="")
    folder = history.path(run.run_id)
    for epoch in range(1, 4):
        history.append_epoch(run.run_id, {"epoch": epoch, "metrics": {"loss": 1 / epoch}})
    original = {file.name: file.read_bytes() for file in folder.iterdir()}
    real_open = Path.open

    def interrupt(path, mode="r", *args, **kwargs):
        if "w" in mode and (path.name == filename or
                            (filename == "run.json" and path.name == "run.tmp")):
            with real_open(path, "wb") as stream:
                stream.write(b"partial")
            raise OSError("disk full")
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", interrupt)
    with pytest.raises(OSError, match="disk full"):
        history.keep_epochs(run.run_id, 2)
    assert {file.name: file.read_bytes() for file in folder.iterdir()} == original


@pytest.mark.parametrize("filename", ["epochs.jsonl", "run.json"])
def test_resume_replacement_failure_restores_history(tmp_path, monkeypatch, filename):
    from ai_made_easy.core.runs import export

    history = RunHistory(tmp_path)
    run = history.create({}, data_fingerprint="")
    history.append_epoch(run.run_id, {"epoch": 1, "metrics": {"score": 0.75}})
    folder = history.path(run.run_id)
    original = {file.name: file.read_bytes() for file in folder.iterdir()}
    replace = export._replace_export

    def fail(staged, target):
        if target.name == filename:
            raise PermissionError("destination busy")
        replace(staged, target)

    monkeypatch.setattr(export, "_replace_export", fail)
    with pytest.raises(PermissionError, match="destination busy"):
        history.keep_epochs(run.run_id, 0)
    assert {file.name: file.read_bytes() for file in folder.iterdir()} == original


def test_resume_replays_metrics_in_one_pass(tmp_path, monkeypatch):
    history = RunHistory(tmp_path)
    run = history.create({}, data_fingerprint="")
    folder = history.path(run.run_id)
    log = folder / "epochs.jsonl"
    log.write_bytes(b'{"epoch":1,"metrics":{"score":0.2,"loss":0.7,"lr":0.01}}\n'
                    b'{"epoch":bad}\n'
                    b'{"epoch":2,"metrics":{"score":0.5,"loss":0.9}}\n'
                    b'{"epoch":3,"metrics":{"score":0.8,"loss":0.1}}\n')
    original = history.iter_epochs
    calls = []

    def events(run_id):
        calls.append(run_id)
        yield from original(run_id)

    monkeypatch.setattr(history, "iter_epochs", events)
    history.keep_epochs(run.run_id, 2)
    assert calls == [run.run_id]
    assert not list(folder.glob(".recovery-*"))
    record = history.get(run.run_id)
    assert record.epochs_done == 2
    assert record.best_metrics == {"score": 0.5, "loss": 0.7}
    assert [row["epoch"] for row in original(run.run_id)] == [1, 2]


def test_resume_needs_space_for_backup_before_replacing_files(tmp_path, monkeypatch):
    history = RunHistory(tmp_path)
    run = history.create({}, data_fingerprint="")
    history.append_epoch(run.run_id, {"epoch": 1})
    folder = history.path(run.run_id)
    original = {file.name: file.read_bytes() for file in folder.iterdir()}
    mkdir = tempfile.mkdtemp

    def no_space(*args, **kwargs):
        if kwargs.get("prefix") == ".recovery-":
            raise OSError("disk full")
        return mkdir(*args, **kwargs)

    monkeypatch.setattr(tempfile, "mkdtemp", no_space)
    with pytest.raises(OSError, match="disk full"):
        history.keep_epochs(run.run_id, 0)
    assert {file.name: file.read_bytes() for file in folder.iterdir()} == original


def test_resume_keeps_a_recovery_copy_when_rollback_fails(tmp_path, monkeypatch):
    from ai_made_easy.core.runs import export

    history = RunHistory(tmp_path)
    run = history.create({}, data_fingerprint="")
    history.append_epoch(run.run_id, {"epoch": 1})
    folder = history.path(run.run_id)
    summary = (folder / "run.json").read_bytes()
    log = (folder / "epochs.jsonl").read_bytes()
    replace = export._replace_export

    def no_space(*args, **kwargs):
        raise OSError("disk full")

    def fail(staged, target):
        if target.name == "epochs.jsonl" or target.read_bytes() != summary:
            raise PermissionError("destination busy")
        replace(staged, target)
        # No directory entries can be allocated once the summary changes.
        monkeypatch.setattr(tempfile, "mkdtemp", no_space)

    monkeypatch.setattr(export, "_replace_export", fail)
    with pytest.raises(OSError, match="Previous record saved at") as error:
        history.keep_epochs(run.run_id, 0)
    recovery, = folder.glob(".recovery-*/run.json")
    assert str(recovery) in str(error.value)
    assert recovery.read_bytes() == summary
    assert (folder / "epochs.jsonl").read_bytes() == log


def test_resume_respects_read_only_log(tmp_path):
    history = RunHistory(tmp_path)
    run = history.create({}, data_fingerprint="")
    history.append_epoch(run.run_id, {"epoch": 1})
    log = history.path(run.run_id) / "epochs.jsonl"
    log.chmod(0o444)
    try:
        with pytest.raises(PermissionError):
            history.keep_epochs(run.run_id, 0)
        assert history.get(run.run_id).epochs_done == 1
        assert history.epochs(run.run_id) == [{"epoch": 1}]
    finally:
        log.chmod(0o600)


@pytest.mark.parametrize("metadata", ["null", "[]", '{"epoch":null}', '{"epoch":true}',
                                      '{"epoch":-1}', '{"epoch":0}', '{"epoch":1.5}',
                                      '{"epoch":"oops"}'])
def test_invalid_checkpoint_metadata_cannot_trim_history(tmp_path, metadata):
    from types import SimpleNamespace

    from ai_made_easy.core import resume

    history = RunHistory(tmp_path)
    run = history.create({}, data_fingerprint="")
    history.update(run.run_id, status="stopped")
    history.append_epoch(run.run_id, {"epoch": 1})
    folder = history.path(run.run_id)
    (folder / "model_train_pytorch.py").touch()
    (folder / "resume.pt").write_bytes(b"state")
    (folder / "resume.json").write_text(metadata, encoding="utf-8")
    manager = SimpleNamespace(history=history, is_live=lambda run_id: False)
    with pytest.raises(resume.ResumeError, match="no epoch"):
        resume.start(manager, run.run_id)
    assert history.epochs(run.run_id) == [{"epoch": 1}]
    assert not (folder / resume.SCRIPT).exists()


def test_resume_reports_history_failure_before_relaunch(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ai_made_easy.core import resume

    history = RunHistory(tmp_path)
    run = history.create({}, data_fingerprint="")
    history.update(run.run_id, status="stopped")
    folder = history.path(run.run_id)
    (folder / "model_train_pytorch.py").touch()
    (folder / "resume.pt").write_bytes(b"state")
    (folder / "resume.json").write_text('{"epoch":"2"}', encoding="utf-8")

    def fail(run_id, epoch):
        assert epoch == 2
        raise OSError("disk full")

    monkeypatch.setattr(history, "keep_epochs", fail)
    manager = SimpleNamespace(history=history, is_live=lambda run_id: False)
    with pytest.raises(resume.ResumeError, match="prepare history.*disk full"):
        resume.start(manager, run.run_id)


@pytest.mark.parametrize(("tail", "epochs"), [
    (b'{"epoch":2}', [1, 2, 3]),
    (b'{"epoch":2}\r', [1, 2, 3]),
    (b'{"epoch":2,"note":"\xe2', [1, 3]),
])
def test_append_after_interruption_starts_a_fresh_line(tmp_path, tail, epochs):
    history = RunHistory(tmp_path)
    run = history.create({}, data_fingerprint="")
    log = history.path(run.run_id) / "epochs.jsonl"
    previous = b'{"epoch":1}\n' + tail
    log.write_bytes(previous)
    history.append_epoch(run.run_id, {"epoch": 3, "metrics": {"loss": 1.0}})
    assert log.read_bytes().startswith(previous)
    assert [e["epoch"] for e in history.epochs(run.run_id)] == epochs
    assert history.get(run.run_id).epochs_done == len(epochs)
    assert history.get(run.run_id).best_metrics == {"loss": 1.0}


@pytest.mark.parametrize("invalid", ["null", "true", "false", "-1", "1.5", "{}", "[]",
                                    '"oops"', '"1.5"', "NaN", "Infinity"])
def test_resume_ignores_invalid_epoch_numbers(tmp_path, invalid):
    from ai_made_easy.core.runs.export import epoch_rows

    history = RunHistory(tmp_path / "runs")
    run = history.create({}, data_fingerprint="")
    log = history.path(run.run_id) / "epochs.jsonl"
    log.write_text(
        '{"epoch":0}\n{"epoch":"1","metrics":{"loss":0.5}}\n'
        '{"metrics":{"loss":0.01}}\n'
        f'{{"epoch":{invalid},"metrics":{{"loss":0.02}}}}\n'
        '{"epoch":2.0,"metrics":{"loss":0.4}}\n{"epoch":3,"metrics":{"loss":0.1}}\n',
        encoding="utf-8",
    )
    original = log.read_bytes()
    assert [row["epoch"] for row in epoch_rows(history)] == [0, 1, 2, 3]
    assert log.read_bytes() == original
    history.keep_epochs(run.run_id, 2)
    assert [row["epoch"] for row in history.epochs(run.run_id)] == [0, 1, 2]
    record = history.get(run.run_id)
    assert record.epochs_done == 3
    assert record.best_metrics == {"loss": 0.4}


def test_append_and_recount_agree_on_damaged_events(tmp_path):
    history = RunHistory(tmp_path)
    run = history.create({}, data_fingerprint="")
    for event in [{"epoch": 1, "metrics": {"loss": 0.8}},
                  {"epoch": True, "metrics": {"loss": 0.01}},
                  {"epoch": 2, "metrics": []},
                  {"epoch": "3", "metrics": {"loss": 0.6}}]:
        history.append_epoch(run.run_id, event)
    assert history.get(run.run_id).epochs_done == 2
    assert history.get(run.run_id).best_metrics == {"loss": 0.6}
    log = history.path(run.run_id) / "epochs.jsonl"
    with log.open("ab") as stream:
        stream.write(b'{"epoch":-1,"metrics":{"loss":0.001}}')
    history.append_epoch(run.run_id, {"epoch": 4})
    assert [row["epoch"] for row in history.epochs(run.run_id)] == [1, 3, 4]
    assert history.get(run.run_id).epochs_done == 3
    assert history.get(run.run_id).best_metrics == {"loss": 0.6}


def _remote_run(tmp_path, monkeypatch, reattach):
    from ai_made_easy.core.runner import manager

    history = RunHistory(tmp_path / "runs")
    record = history.create({}, data_fingerprint="")
    history.update(record.run_id, status="running", backend="ssh:box", remote={"dir": "/r"})
    for i in (1, 2):
        history.append_epoch(record.run_id, {"type": "epoch", "epoch": i, "metrics": {"loss": 9 - i}})

    class Remote(manager.backends.RemoteBackend):
        def reattach(self, run):
            reattach(run)

    monkeypatch.setattr(manager.backends, "resolve", lambda spec: Remote())
    return manager.RunManager(history), record.run_id


def test_remote_reattach_failure_can_retry_without_losing_epochs(tmp_path, monkeypatch):
    def offline(run):
        raise OSError("offline")

    manager, run_id = _remote_run(tmp_path, monkeypatch, offline)
    for _ in range(2):
        with pytest.raises(OSError, match="offline"):
            manager.attach(run_id)
        assert not manager.is_live(run_id)
        assert len(manager.history.epochs(run_id)) == 2
        assert manager.history.get(run_id).best_metrics == {"loss": 7}


def test_remote_partial_replay_preserves_saved_history_until_caught_up(tmp_path, monkeypatch):
    manager, run_id = _remote_run(tmp_path, monkeypatch, lambda run: None)
    history = manager.history
    saved = history.epochs(run_id)
    manager.attach(run_id)
    run = manager.get(run_id)
    assert history.epochs(run_id) == saved
    run.record({"type": "epoch", "epoch": 1, "metrics": {"loss": 4}})
    run.record({"type": "epoch", "epoch": "broken"})
    assert history.epochs(run_id) == saved
    assert history.get(run_id).best_metrics == {"loss": 7}
    for i in (2, 3):
        run.record({"type": "epoch", "epoch": i, "metrics": {"loss": 5 - i}})
        assert [event["epoch"] for event in history.epochs(run_id)] == list(range(1, i + 1))
        assert history.get(run_id).best_metrics == {"loss": 5 - i}


def test_remote_replay_failed_commit_preserves_original(tmp_path, monkeypatch):
    from ai_made_easy.core.runs import export

    manager, run_id = _remote_run(tmp_path, monkeypatch, lambda run: None)
    history = manager.history
    saved = history.epochs(run_id)
    replace = export._replace_export

    def busy(staged, target):
        if target.name == "epochs.jsonl":
            raise PermissionError("locked log")
        replace(staged, target)

    monkeypatch.setattr(export, "_replace_export", busy)
    manager.attach(run_id)
    run = manager.get(run_id)
    for i in (1, 2, 3):
        run.record({"type": "epoch", "epoch": i, "metrics": {"loss": i}})
    run.record({"type": "done", "returncode": 0})
    assert run.state == "failed"
    assert "locked log" in run.error
    assert history.epochs(run_id) == saved
    assert history.get(run_id).best_metrics == {"loss": 7}


@pytest.mark.parametrize("empty", [False, True])
def test_results_import_rejects_missing_events_before_merging(tmp_path, monkeypatch, empty):
    import json
    import zipfile

    manager, run_id = _remote_run(tmp_path, monkeypatch, lambda run: None)
    folder = manager.history.path(run_id)
    saved = manager.history.epochs(run_id)
    (folder / "events.jsonl").write_text('{"type":"done","returncode":0}\n', encoding="utf-8")
    (folder / "model.pt").write_bytes(b"original")
    path = tmp_path / "partial.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("bundle.json", json.dumps({"run_id": run_id}))
        archive.writestr("model.pt", b"incomplete")
        if empty:
            archive.writestr("events.jsonl", b"")
    with pytest.raises(ValueError, match="events.jsonl"):
        manager.import_results(path)
    assert not manager.is_live(run_id)
    assert manager.history.epochs(run_id) == saved
    assert (folder / "model.pt").read_bytes() == b"original"


def test_results_import_streams_physical_lines(tmp_path, monkeypatch):
    import json
    import zipfile

    manager, run_id = _remote_run(tmp_path, monkeypatch, lambda run: None)
    path = tmp_path / "results.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("bundle.json", json.dumps({"run_id": run_id}))
        archive.writestr("events.jsonl", (
            b'{"type":"epoch","epoch":1,"metrics":{"loss":2}}\n'
            b'broken \xff\n'
            + '{"type":"epoch","epoch":2,"metrics":{"loss":1},"note":"a\u2028b"}\n'.encode()
            + b'{"type":"done","returncode":0}\n'))
        archive.writestr("exit_code", "0")
    read_text = Path.read_text

    def bounded(path, *args, **kwargs):
        assert path.name != "events.jsonl"
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", bounded)
    assert manager.import_results(path)["state"] == "finished"
    epochs = manager.history.epochs(run_id)
    assert [event["epoch"] for event in epochs] == [1, 2]
    assert epochs[-1]["note"] == "a\u2028b"
    assert manager.history.get(run_id).best_metrics == {"loss": 1}


def test_remote_replay_recomputes_stale_summary_without_log(tmp_path, monkeypatch):
    manager, run_id = _remote_run(tmp_path, monkeypatch, lambda run: None)
    (manager.history.path(run_id) / "epochs.jsonl").unlink()
    manager.attach(run_id)
    manager.get(run_id).record({"type": "epoch", "epoch": 1, "metrics": {"loss": 10}})
    record = manager.history.get(run_id)
    assert record.epochs_done == 1
    assert record.best_metrics == {"loss": 10}
