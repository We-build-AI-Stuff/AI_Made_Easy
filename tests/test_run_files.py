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
