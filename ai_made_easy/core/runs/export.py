"""``aime runs export``: run records as a table for notebooks (CSV or Parquet).

One row per run: identity, status, timing, where it trained, then ``param.<node.key>``,
``final.<metric>`` and ``best.<metric>`` columns. ``epochs=True`` writes one row per
epoch instead (``run_id``, ``name``, ``epoch``, then every numeric metric).
Metrics sharing these names gain a ``metric.`` prefix. An existing ``metric.epoch``
becomes ``metric.metric.epoch``, even if the conflict only appears in a later row.
"""
from __future__ import annotations

import csv
import json
import os
import re
import stat
import sys
import tempfile
import uuid
from collections.abc import Iterable, Iterator
from pathlib import Path

from ai_made_easy.core.runs.history import RunHistory

FORMATS = ("csv", "parquet")
_RESERVED_METRIC = re.compile(r"(?:metric\.)*(?:run_id|name|epoch)")


def _cell(value):  # noqa: ANN001, ANN202
    if isinstance(value, (dict, list)):
        return json.dumps(value, default=str)
    return value


def run_rows(history: RunHistory, project: str | None = None) -> list[dict]:
    rows = []
    for rec in reversed(history.list(project=project)):
        row = {"run_id": rec.run_id, "name": rec.name, "project": rec.project,
               "kind": rec.kind, "framework": rec.framework, "status": rec.status,
               "created_at": rec.created_at, "finished_at": rec.finished_at,
               "duration_s": rec.duration, "epochs": rec.epochs_done,
               "backend": rec.backend or "local", "parent": rec.parent,
               "data_fingerprint": rec.data_fingerprint, "tags": ",".join(rec.tags)}
        row.update({f"param.{k}": _cell(v) for k, v in rec.params.items()})
        row.update({f"final.{k}": v for k, v in rec.final_metrics.items()})
        row.update({f"best.{k}": v for k, v in rec.best_metrics.items()})
        rows.append(row)
    return rows


def epoch_rows(history: RunHistory, project: str | None = None) -> list[dict]:
    return list(_iter_epoch_rows(history, project))


def _iter_epoch_rows(history: RunHistory, project: str | None) -> Iterator[dict]:
    for rec in reversed(history.list(project=project)):
        for event in history.iter_epochs(rec.run_id):
            row = {"run_id": rec.run_id, "name": rec.name, "epoch": event.get("epoch")}
            for key, value in (event.get("metrics") or {}).items():
                if isinstance(value, (int, float)):
                    column = f"metric.{key}" if _RESERVED_METRIC.fullmatch(key) else key
                    row[column] = value
            yield row


def _write_epoch_csv(out: Path, rows: Iterable[dict]) -> tuple[int, int]:
    """Discover late metrics without rereading a live log or retaining every epoch."""
    columns: dict[str, None] = {}
    count = 0
    with tempfile.SpooledTemporaryFile(max_size=1024 * 1024, dir=out.parent) as spool:
        for row in rows:
            columns.update(dict.fromkeys(row))
            spool.write(json.dumps(row, separators=(",", ":")).encode() + b"\n")
            count += 1
        spool.seek(0)
        _write_table(out, "csv", (json.loads(line) for line in spool), list(columns))
    return count, len(columns)


def _windows_replace(staged: Path, target: Path) -> None:
    import ctypes

    # A backup protects the old file on errors 1176 and 1177. Keep it outside
    # the staging directory so cleanup cannot remove it if recovery fails.
    backup = target.with_name(f".aime-backup-{uuid.uuid4().hex}")
    replace = ctypes.WinDLL("kernel32", use_last_error=True).ReplaceFileW
    if replace(str(target), str(staged), str(backup), 0, None, None):
        backup.unlink(missing_ok=True)
        return
    error = ctypes.WinError(ctypes.get_last_error())
    if backup.exists():
        try:
            backup.rename(target)  # Windows refuses to overwrite a concurrent writer.
        except OSError as exc:
            raise OSError(f"Could not restore {target}. Previous export saved at {backup}") from exc
    raise error


def _replace_export(staged: Path, target: Path) -> None:
    """Keep existing access rules. Abort the replacement if copying them fails."""
    if not target.exists():
        staged.replace(target)
        return
    if sys.platform == "win32":
        _windows_replace(staged, target)
        return
    info = target.stat()
    if (info.st_uid, info.st_gid) != (staged.stat().st_uid, staged.stat().st_gid):
        os.chown(staged, info.st_uid, info.st_gid)
    staged.chmod(stat.S_IMODE(info.st_mode))
    if sys.platform.startswith("linux"):
        key = "system.posix_acl_access"
        if key in os.listxattr(target):
            os.setxattr(staged, key, os.getxattr(target, key))
        elif key in os.listxattr(staged):
            os.removexattr(staged, key)
    elif sys.platform == "darwin":
        import ctypes

        copyfile = ctypes.CDLL(None, use_errno=True).copyfile
        if copyfile(os.fsencode(target), os.fsencode(staged), None, 1):  # COPYFILE_ACL
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
    staged.replace(target)


def export_runs(history: RunHistory, out: str | Path, *, project: str | None = None,
                fmt: str = "", epochs: bool = False) -> dict:
    out = Path(out).expanduser()
    fmt = (fmt or out.suffix.lstrip(".") or "csv").lower()
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; one of {', '.join(FORMATS)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Stage beside the destination so replacement stays on one filesystem.
    target = out.resolve() if out.is_symlink() else out
    if target.exists() and not target.is_file():
        raise ValueError(f"expected a regular output file: {out}")
    if target.exists():
        # A rename checks the directory, so also check the file without truncating it.
        if not target.stat().st_mode & 0o222:
            raise PermissionError(f"read-only export destination: {target}")
        os.close(os.open(target, os.O_WRONLY))
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".aime-") as work:
        staged = Path(work) / target.name
        if epochs and fmt == "csv":
            count, width = _write_epoch_csv(staged, _iter_epoch_rows(history, project))
        else:
            rows = epoch_rows(history, project) if epochs else run_rows(history, project)
            columns = list(dict.fromkeys(k for row in rows for k in row))
            _write_table(staged, fmt, rows, columns)
            count, width = len(rows), len(columns)
        _replace_export(staged, target)
    return {"path": str(out), "format": fmt, "rows": count, "columns": width}


def _write_table(out: Path, fmt: str, rows: Iterable[dict], columns: list[str]) -> None:
    if fmt == "parquet":
        try:
            import pandas as pd
        except ImportError as exc:
            raise ValueError("Parquet needs pandas and pyarrow; write .csv instead") from exc
        frame = pd.DataFrame(rows, columns=columns)
        for col in frame.columns:  # mixed-type parameter columns become text
            if frame[col].dtype == object:
                frame[col] = frame[col].map(lambda v: None if v is None else str(v))
        try:
            frame.to_parquet(out, index=False)
        except ImportError as exc:
            raise ValueError("Parquet needs pyarrow; write .csv instead") from exc
    else:
        with open(out, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
