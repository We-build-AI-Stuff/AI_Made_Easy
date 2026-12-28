"""Recovery and export of saved run histories without a training backend."""
import csv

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
