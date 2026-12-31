"""Recovery and export of saved run histories without a training backend."""
import csv

import pytest

from ai_made_easy.core.runs.export import export_runs
from ai_made_easy.core.runs.history import RunHistory


def test_damaged_history_preserves_readable_epochs(tmp_path):
    history = RunHistory(tmp_path)
    run = history.create({"name": "demo"}, data_fingerprint="")
    assert history.epochs(run.run_id) == []
    bad = tmp_path / "broken"
    bad.mkdir()
    (bad / "run.json").write_bytes(b"[]")
    log = history.path(run.run_id) / "epochs.jsonl"
    log.write_bytes(
        b'{"epoch":1}\r\nnull\n{"metrics":42}\n\xff\n'
        + '{"epoch":2,"note":"a\u2028b"}\n'.encode()
        + b'{"epoch":3,"note":"\xe2'
    )
    assert [e["epoch"] for e in history.epochs(run.run_id)] == [1, 2]
    out = tmp_path / "epochs.csv"
    export_runs(history, out, epochs=True)
    with out.open(encoding="utf-8", newline="") as stream:
        assert [row["epoch"] for row in csv.DictReader(stream)] == ["1", "2"]


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_failed_export_keeps_previous_file(tmp_path, monkeypatch, fmt):
    from ai_made_easy.core.runs import export

    history = RunHistory(tmp_path / "runs")
    out = tmp_path / f"saved.{fmt}"
    out.write_bytes(b"previous")

    def fail(path, *args):
        path.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(export, "_write_table", fail)
    with pytest.raises(OSError, match="disk full"):
        export_runs(history, out)
    assert out.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".aime-*"))


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_replace_filtered_export(tmp_path, fmt):
    pd = pytest.importorskip("pandas")
    if fmt == "parquet":
        pytest.importorskip("pyarrow")
    history = RunHistory(tmp_path / "runs")
    for project in ("first", "second"):
        history.create({"name": "模型"}, project=project, data_fingerprint="")
    out = tmp_path / f"saved.{fmt}"
    out.write_bytes(b"previous")
    result = export_runs(history, out, project="second")
    frame = pd.read_csv(out) if fmt == "csv" else pd.read_parquet(out)
    assert result["rows"] == 1
    assert frame["name"].tolist() == ["模型"]
    assert frame["project"].tolist() == ["second"]


def test_export_respects_read_only_file(tmp_path):
    out = tmp_path / "saved.csv"
    out.write_bytes(b"previous")
    out.chmod(0o444)
    try:
        with pytest.raises(PermissionError):
            export_runs(RunHistory(tmp_path / "runs"), out)
        assert out.read_bytes() == b"previous"
    finally:
        out.chmod(0o600)


def test_export_preserves_linux_acl(tmp_path, monkeypatch):
    import os
    import sys

    if not sys.platform.startswith("linux"):
        pytest.skip("Linux POSIX ACL")
    out = tmp_path / "saved.csv"
    out.write_bytes(b"previous")
    key = "system.posix_acl_access"
    # Version 2, owner rw, named user denied, group r, mask r, other r.
    import struct

    acl = struct.pack("<I", 2) + b"".join(struct.pack("<HHI", tag, perm, uid) for tag, perm, uid in (
        (1, 6, 0xffffffff), (2, 0, 65534), (4, 4, 0xffffffff), (16, 4, 0xffffffff), (32, 4, 0xffffffff)))
    os.setxattr(out, key, acl)
    history = RunHistory(tmp_path / "runs")
    export_runs(history, out)
    assert os.getxattr(out, key) == acl

    def deny(*args):
        raise PermissionError("ACL denied")

    out.write_bytes(b"previous")
    monkeypatch.setattr(os, "setxattr", deny)
    with pytest.raises(PermissionError, match="ACL denied"):
        export_runs(history, out)
    assert out.read_bytes() == b"previous"


def test_epoch_csv_reads_each_log_once_and_keeps_late_metrics(tmp_path, monkeypatch):
    history = RunHistory(tmp_path / "runs")
    keep = history.create({"name": 'model, "β"\nsecond line'}, project="one", data_fingerprint="")
    history.create({}, project="other", data_fingerprint="")
    calls = []

    def events(run_id):
        calls.append(run_id)
        yield {"epoch": 1, "metrics": {"accuracy": 0.75}}
        for epoch in range(2, 16001):
            yield {"epoch": epoch, "metrics": {"loss": 1.25}}
        yield {"epoch": 16001, "metrics": {"last": 0, "note": "skip"}}

    monkeypatch.setattr(history, "iter_epochs", events)
    out = tmp_path / "epochs.csv"
    result = export_runs(history, out, epochs=True, project="one")
    assert calls == [keep.run_id]
    assert (result["rows"], result["columns"]) == (16001, 6)
    with out.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        assert next(rows) == ["run_id", "name", "epoch", "accuracy", "loss", "last"]
        assert next(rows) == [keep.run_id, keep.name, "1", "0.75", "", ""]
        for epoch in range(2, 16001):
            assert next(rows)[2:] == [str(epoch), "", "1.25", ""]
        assert next(rows)[2:] == ["16001", "", "", "0"]
        assert next(rows, None) is None
    assert not list(tmp_path.glob(".aime-*"))


def test_epoch_csv_read_failure_leaves_destination_intact(tmp_path, monkeypatch):
    history = RunHistory(tmp_path / "runs")
    history.create({}, data_fingerprint="")
    out = tmp_path / "epochs.csv"
    out.write_bytes(b"previous")

    def interrupted(run_id):
        yield {"epoch": 1}
        raise OSError("log unavailable")

    monkeypatch.setattr(history, "iter_epochs", interrupted)
    with pytest.raises(OSError, match="log unavailable"):
        export_runs(history, out, epochs=True)
    assert out.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".aime-*"))


@pytest.mark.parametrize("error", [0, 1176, 1177])
def test_windows_export_protects_original_on_move_failure(tmp_path, monkeypatch, error):
    import ctypes
    from types import SimpleNamespace

    from ai_made_easy.core.runs.export import _windows_replace

    out, staged = tmp_path / "saved.csv", tmp_path / "staged"
    out.write_bytes(b"previous")
    staged.write_bytes(b"new")

    def replace(target, source, backup, *args):
        assert backup and target == str(out) and source == str(staged)
        if error != 1176:
            out.rename(backup)
        if not error:
            staged.rename(out)
        return not error

    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **kw: SimpleNamespace(ReplaceFileW=replace),
                        raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: error, raising=False)
    monkeypatch.setattr(ctypes, "WinError", lambda code: OSError(str(code)), raising=False)
    if error:
        with pytest.raises(OSError, match=str(error)):
            _windows_replace(staged, out)
    else:
        _windows_replace(staged, out)
    assert out.read_bytes() == (b"previous" if error else b"new")
    assert not list(tmp_path.glob(".aime-backup-*"))


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_epoch_metrics_cannot_replace_row_identity(tmp_path, fmt):
    if fmt == "parquet":
        pd = pytest.importorskip("pandas")
        pytest.importorskip("pyarrow")
    history = RunHistory(tmp_path / "runs")
    run = history.create({"name": "demo"}, data_fingerprint="")
    log = history.path(run.run_id) / "epochs.jsonl"
    log.write_text(
        '{"epoch":7,"metrics":{"metric.epoch":12,"metric.loss":2}}\n'
        '{"epoch":8,"metrics":{"epoch":13,"run_id":4,"name":5,"metric.epoch":14}}\n',
        encoding="utf-8",
    )
    out = tmp_path / f"epochs.{fmt}"
    result = export_runs(history, out, epochs=True)
    assert result["columns"] == 8
    if fmt == "csv":
        with out.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    else:
        rows = pd.read_parquet(out).to_dict("records")
    assert [row["run_id"] for row in rows] == [run.run_id] * 2
    assert [row["name"] for row in rows] == [run.name] * 2
    assert [int(row["epoch"]) for row in rows] == [7, 8]
    assert [float(row["metric.metric.epoch"]) for row in rows] == [12, 14]
    assert float(rows[0]["metric.loss"]) == 2
    assert [float(rows[1][f"metric.{k}"]) for k in ("epoch", "run_id", "name")] == [13, 4, 5]


def test_parquet_batches_match_single_table_with_late_columns(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    pq = pytest.importorskip("pyarrow.parquet")
    from ai_made_easy.core.runs import export

    history = RunHistory(tmp_path / "runs")
    keep = history.create({"name": "模型 β"}, project="one", data_fingerprint="")
    history.create({}, project="other", data_fingerprint="")
    calls = []

    def events(run_id):
        calls.append(run_id)
        for i in range(9000):
            metrics = {"i": i, "mixed": i if i < 8500 else i + 0.25,
                       "flag": i % 2 == 0, "both": True if i == 8999 else i}
            metrics["wide"] = 2**63 + i
            metrics["nonfinite"] = float("nan") if i % 2 else float("inf")
            if i == 8999:
                metrics.update(late=5, big=2**55, sparse_flag=True)
            if i < 8100:
                metrics.update(early=4)
            yield {"epoch": i, "metrics": metrics}

    monkeypatch.setattr(history, "iter_epochs", events)
    expected = tmp_path / "reference.parquet"
    rows = export.epoch_rows(history, "one")
    export._write_table(expected, "parquet", rows, list(dict.fromkeys(k for row in rows for k in row)))
    calls.clear()
    out = tmp_path / "epochs.parquet"
    report = export_runs(history, out, epochs=True, project="one")
    assert calls == [keep.run_id]
    assert report["rows"] == 9000
    pd.testing.assert_frame_equal(pd.read_parquet(out), pd.read_parquet(expected))
    with pq.ParquetFile(out) as parquet:
        assert [parquet.metadata.row_group(i).num_rows for i in range(parquet.num_row_groups)] == [
            4096, 4096, 808,
        ]


@pytest.mark.parametrize("epochs", [False, True])
def test_parquet_late_write_failure_keeps_previous_file(tmp_path, monkeypatch, epochs):
    pytest.importorskip("pandas")
    pq = pytest.importorskip("pyarrow.parquet")
    from ai_made_easy.core.runs import export

    history = RunHistory(tmp_path / "runs")
    for _ in range(1 if epochs else 5):
        history.create({"name": "test"}, data_fingerprint="")
    monkeypatch.setattr(export, "_PARQUET_BATCH", 2)
    monkeypatch.setattr(history, "iter_epochs", lambda _: ({"epoch": i} for i in range(5)))
    out = tmp_path / "epochs.parquet"
    out.write_bytes(b"previous")
    original = pq.ParquetWriter.write_table
    sizes = []

    def write(writer, table, *args, **kwargs):
        sizes.append(len(table))
        if len(sizes) == 2:
            raise OSError("disk full")
        return original(writer, table, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetWriter, "write_table", write)
    with pytest.raises(OSError, match="disk full"):
        export_runs(history, out, epochs=epochs)
    assert sizes == [2, 2]
    assert out.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".aime-*"))


def test_record_iterator_reads_in_order_and_only_on_demand(tmp_path, monkeypatch):
    from pathlib import Path

    history = RunHistory(tmp_path)
    runs = [history.create({}, project="kept", data_fingerprint="") for _ in range(3)]
    ids = sorted(rec.run_id for rec in runs)
    reads = []
    read_text = Path.read_text

    def track(path, **kwargs):
        if path.name == "run.json":
            reads.append(path.parent.name)
        return read_text(path, **kwargs)

    monkeypatch.setattr(Path, "read_text", track)
    records = history.iter_records(oldest_first=True)
    assert not reads
    assert next(records).run_id == ids[0]
    assert reads == ids[:1]
    assert [rec.run_id for rec in records] == ids[1:]
    assert [rec.run_id for rec in history.list()] == ids[::-1]


def test_summary_csv_streams_records_and_matches_table(tmp_path, monkeypatch):
    from ai_made_easy.core.runs import export

    history = RunHistory(tmp_path / "runs")
    runs = [history.create({"name": "模型,\nβ"}, project="kept", data_fingerprint="")
            for _ in range(3)]
    history.create({}, project="ignored", data_fingerprint="")
    last = max(run.run_id for run in runs)
    history.update(last, params={"late": ["one", "two"]}, final_metrics={"score": 0.7},
                   best_metrics={"loss": 0.0}, tags=["demo", "test"])
    rows = export.run_rows(history, "kept")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    expected = tmp_path / "table.csv"
    export._write_table(expected, "csv", rows, columns)

    def no_list(*args, **kwargs):
        pytest.fail("CSV export should not collect all records or rows")

    monkeypatch.setattr(history, "list", no_list)
    monkeypatch.setattr(export, "run_rows", no_list)
    actual = tmp_path / "streamed.csv"
    report = export_runs(history, actual, project="kept")
    assert (report["rows"], report["columns"]) == (3, len(columns))
    assert actual.read_bytes() == expected.read_bytes()
    export_runs(history, actual, project="kept", epochs=True)


def test_copied_run_record_cannot_redirect_project_history(tmp_path):
    import json

    history = RunHistory(tmp_path / "runs")
    source = history.create({"name": "source"}, project="one", data_fingerprint="")
    history.append_epoch(source.run_id, {"epoch": 1, "metrics": {"loss": 0.5}})
    copy = history.path("copied")
    copy.mkdir()
    data = source.to_dict()
    data.update(project="two", name="copy", status="running", pid=None)
    (copy / "run.json").write_text(json.dumps(data), encoding="utf-8")

    out = tmp_path / "epochs.csv"
    assert export_runs(history, out, project="two", epochs=True)["rows"] == 0
    assert export_runs(history, out, project="one", epochs=True)["rows"] == 1
    assert history.list(project="two") == []
    with pytest.raises(KeyError, match="copied"):
        history.update("copied", note="do not overwrite the source")
    with pytest.raises(KeyError, match="copied"):
        history.append_epoch("copied", {"epoch": 1})
    with pytest.raises(KeyError, match="copied"):
        history.keep_epochs("copied", 0)
    assert not (copy / "epochs.jsonl").exists()
    log = copy / "epochs.jsonl"
    log.write_bytes(b'{"epoch":1}\n')
    with pytest.raises(KeyError, match="copied"):
        history.reset_epochs("copied")
    assert log.read_bytes() == b'{"epoch":1}\n'
    assert history.get(source.run_id).note == ""
    assert (copy / "run.json").read_text(encoding="utf-8") == json.dumps(data)


def test_summary_parquet_batches_match_single_table(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    pq = pytest.importorskip("pyarrow.parquet")
    from ai_made_easy.core.runs import export
    from ai_made_easy.core.runs.history import RunRecord

    history = RunHistory(tmp_path / "runs")
    calls = []

    def records(*, project, oldest_first):
        calls.append((project, oldest_first))
        for i in range(9):
            params = {"layers": [i, 2], "width": i if i < 7 else "auto", "unset": None,
                      "flag": bool(i % 2), "optional": None if i < 5 else "text"}
            if i > 5:
                params.update(late="模型", enabled=True, count=i)
            yield RunRecord(run_id=str(i), name="Δ", project=project, params=params,
                            created_at=1.0, finished_at=2.5 if i > 6 else None,
                            final_metrics={"value": i if i < 8 else 0.75})

    monkeypatch.setattr(history, "iter_records", records)
    reference = tmp_path / "reference.parquet"
    rows = export.run_rows(history, "demo")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    export._write_table(reference, "parquet", rows, columns)
    calls.clear()
    monkeypatch.setattr(export, "_PARQUET_BATCH", 4)
    out = tmp_path / "summary.parquet"
    report = export_runs(history, out, project="demo")
    assert calls == [("demo", True)]
    assert (report["rows"], report["columns"]) == (9, len(columns))
    pd.testing.assert_frame_equal(pd.read_parquet(out), pd.read_parquet(reference))
    with pq.ParquetFile(out) as file:
        assert [file.metadata.row_group(i).num_rows for i in range(file.num_row_groups)] == [4, 4, 1]


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("limit,groups", [(24, [3, 3, 3, 1]), (4, [1] * 10)])
def test_wide_parquet_limits_row_groups_by_final_width(tmp_path, monkeypatch, late, limit, groups):
    pd = pytest.importorskip("pandas")
    pq = pytest.importorskip("pyarrow.parquet")
    from ai_made_easy.core.runs import export

    monkeypatch.setattr(export, "_PARQUET_CELLS", limit)
    rows = [{"epoch": i, "name": "模型"} for i in range(10)]
    for row in rows[9 if late else 0:]:
        row.update({f"score_{j}": row["epoch"] + j / 10 for j in range(6)})
    reference = tmp_path / "expected.parquet"
    export._write_table(reference, "parquet", rows, list(rows[-1]))
    path = tmp_path / "wide.parquet"
    assert export._write_parquet(path, iter(rows)) == (10, 8)
    pd.testing.assert_frame_equal(pd.read_parquet(path), pd.read_parquet(reference))
    with pq.ParquetFile(path) as f:
        assert [f.metadata.row_group(i).num_rows for i in range(f.num_row_groups)] == groups


def test_parquet_mixed_column_coverage_across_row_groups(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow.parquet")
    from ai_made_easy.core.runs import export

    monkeypatch.setattr(export, "_PARQUET_BATCH", 2)
    # Key order varies. A missing score in the middle must stay missing.
    rows = [
        {"epoch": 1, "loss": 0.8, "score": 0.1},
        {"loss": 0.7, "epoch": 2, "score": 0.2},
        {"loss": 0.6, "epoch": 3},
        {"score": 0.4, "epoch": 4, "loss": 0.5},
        {"epoch": 5, "loss": 0.4, "score": 0.5, "late": 0.0},
    ]
    path = tmp_path / "mixed.parquet"
    assert export._write_parquet(path, iter(rows)) == (5, 4)
    pd.testing.assert_frame_equal(pd.read_parquet(path), pd.DataFrame(rows))
