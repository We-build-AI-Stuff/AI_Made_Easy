"""Remote result transfers must preserve local history and previous outputs."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_made_easy.core.runner.backends import bundle
from ai_made_easy.core.runner.backends.kaggle import KaggleBackend
from ai_made_easy.core.runner.manager import TrainingRun


def _outputs(folder, data):
    folder.mkdir()
    (folder / "model.pt").write_bytes(data)
    (folder / "saved").mkdir()
    (folder / "saved" / "weights").write_bytes(data)
    for name in ("run.json", "epochs.jsonl"):
        (folder / name).write_bytes(data)


@pytest.mark.parametrize("failure", ["transfer", "install", "none"])
def test_results_replace_files_and_directories_together(tmp_path, monkeypatch, failure):
    src, dst = tmp_path / "new", tmp_path / "run"
    _outputs(src, b"new")
    _outputs(dst, b"old")
    (dst / "notes").write_bytes(b"keep")
    move, rename = bundle.shutil.move, Path.rename
    calls = []

    def transfer(source, target):
        calls.append(source)
        if len(calls) == 2:
            raise OSError("transfer failed")
        return move(source, target)

    def install(path, target):
        if Path(target).parent == dst and path.parent.name == "incoming":
            calls.append(target)
            if len(calls) == 2:
                raise OSError("install failed")
        return rename(path, target)

    if failure == "none":
        bundle.merge_folder(src, dst)
    else:
        if failure == "transfer":
            monkeypatch.setattr(bundle.shutil, "move", transfer)
        else:
            monkeypatch.setattr(Path, "rename", install)
        with pytest.raises(OSError, match=f"{failure} failed"):
            bundle.merge_folder(src, dst)
    expected = b"new" if failure == "none" else b"old"
    assert (dst / "model.pt").read_bytes() == expected
    assert (dst / "saved" / "weights").read_bytes() == expected
    assert (dst / "notes").read_bytes() == b"keep"
    for name in ("run.json", "epochs.jsonl"):
        assert (dst / name).read_bytes() == b"old"
    assert {f.name for f in dst.iterdir()} == {"model.pt", "saved", "notes", "run.json", "epochs.jsonl"}


@pytest.mark.parametrize("failure", ["download", "missing", "empty", "merge"])
def test_kaggle_collection_never_replays_stale_success(tmp_path, monkeypatch, failure):
    run = TrainingRun("test", tmp_path / "script.py", tmp_path)
    run.state = "running"
    (tmp_path / "events.jsonl").write_text('{"type":"done","returncode":0}\n', encoding="utf-8")
    (tmp_path / "exit_code").write_text("0", encoding="utf-8")

    def output(slug, dest):
        if failure == "download":
            raise OSError("network unavailable")
        if failure == "missing":
            return
        folder = Path(dest) / "aime_run"
        folder.mkdir()
        if failure == "merge":
            (folder / "events.jsonl").write_text('{"type":"done","returncode":0}\n', encoding="utf-8")

    def no_space(*args):
        raise OSError("disk full")

    if failure == "merge":
        monkeypatch.setattr("ai_made_easy.core.runner.backends.kaggle.merge_folder", no_space)
    KaggleBackend()._collect(run, SimpleNamespace(output=output), 0)
    assert run.state == "failed"
    assert run.error
    assert run.remote_offset == 0


def test_failed_rollback_preserves_backups_and_restores_other_outputs(tmp_path, monkeypatch):
    src, dst = tmp_path / "new", tmp_path / "run"
    _outputs(src, b"new")
    _outputs(dst, b"old")
    rename = Path.rename

    def locked(path, target):
        if path.parent.name == "incoming" and path.name == "saved":
            raise PermissionError("install blocked")
        if path.parent.name == "previous" and path.name == "model.pt":
            raise PermissionError("restore blocked")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", locked)
    with pytest.raises(OSError, match="Recovery files") as error:
        bundle.merge_folder(src, dst)
    backup, = dst.glob(".results-*")
    assert str(backup) in str(error.value)
    assert (backup / "previous" / "model.pt").read_bytes() == b"old"
    assert (dst / "saved" / "weights").read_bytes() == b"old"


def test_kaggle_reads_downloaded_events_line_by_line(tmp_path):
    run = TrainingRun("test", tmp_path / "script.py", tmp_path)
    run.state = "running"

    def output(slug, dest):
        folder = Path(dest) / "aime_run"
        folder.mkdir()
        (folder / "events.jsonl").write_bytes(
            b'broken \xff\n{"type":"epoch","epoch":1}\n{"type":"done","returncode":0}\n')
        (folder / "exit_code").write_text("0", encoding="utf-8")

    KaggleBackend()._collect(run, SimpleNamespace(output=output), 0)
    assert run.state == "finished"
    assert run.epochs == [{"type": "epoch", "epoch": 1}]
    assert run.remote_offset == 3


@pytest.mark.parametrize("events,exit_code", [
    ('{"type":"epoch","epoch":1}\n', None),
    ('{"type":"epoch","epoch":1}\n{"type":"done"', "0"),
    ('{"type":"done","returncode":null}', "0"),
    ('{"type":"done","returncode":false}', "0"),
    ('{"type":"done","returncode":"bad"}', None),
    ('{"type":"done","returncode":0}', "1"),
    ('{"type":"done","returncode":0}', "garbage"),
    ('{"type":"done","returncode":1}\n{"type":"done","returncode":0}', None),
])
def test_incomplete_results_do_not_replace_local_model(tmp_path, events, exit_code):
    import json
    import zipfile

    from ai_made_easy.core.runner.manager import RunManager
    from ai_made_easy.core.runs.history import RunHistory

    manager = RunManager(RunHistory(tmp_path / "runs"))
    record = manager.history.create({}, data_fingerprint="")
    folder = manager.history.path(record.run_id)
    model = folder / "model.pt"
    model.write_bytes(b"original")
    summary = (folder / "run.json").read_bytes()
    archive = tmp_path / "partial.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("bundle.json", json.dumps({"run_id": record.run_id}))
        z.writestr("events.jsonl", events)
        z.writestr("model.pt", b"partial")
        if exit_code is not None:
            z.writestr("exit_code", exit_code)
    with pytest.raises(ValueError, match="events.jsonl|exit_code"):
        manager.import_results(archive)
    assert not manager.is_live(record.run_id)
    assert model.read_bytes() == b"original"
    assert (folder / "run.json").read_bytes() == summary


def test_failed_kaggle_kernel_cannot_publish_successful_model(tmp_path):
    run = TrainingRun("test", tmp_path / "script.py", tmp_path)
    run.state = "running"
    (tmp_path / "model.pt").write_bytes(b"original")

    def output(slug, dest):
        folder = Path(dest) / "aime_run"
        folder.mkdir()
        (folder / "events.jsonl").write_text('{"type":"done","returncode":0}', encoding="utf-8")
        (folder / "model.pt").write_bytes(b"partial")

    KaggleBackend()._collect(run, SimpleNamespace(output=output), 1)
    assert run.state == "failed"
    assert (tmp_path / "model.pt").read_bytes() == b"original"


@pytest.mark.parametrize("events,exit_code,expected", [
    ('{"type":"done","returncode":"0"}', None, 0),
    ('{"type":"error","traceback":"worker crashed"}', "-9", -9),
    ('{"type":"done","returncode":-9}', "247", -9),
    ('{"type":"done","returncode":0}\n{"type":"log","line":"closed"}', "0", 0),
])
def test_downloaded_result_codes_support_legacy_and_crashed_workers(tmp_path, events, exit_code, expected):
    (tmp_path / "events.jsonl").write_text(events, encoding="utf-8")
    if exit_code is not None:
        (tmp_path / "exit_code").write_text(exit_code, encoding="utf-8")
    assert bundle.validate_results(tmp_path) == expected
