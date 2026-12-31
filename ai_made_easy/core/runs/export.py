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
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from itertools import chain, islice
from operator import itemgetter
from pathlib import Path

from ai_made_easy.core.runs.history import RunHistory

FORMATS = ("csv", "parquet")
_RESERVED_METRIC = re.compile(r"(?:metric\.)*(?:run_id|name|epoch)")


def _cell(value):  # noqa: ANN001, ANN202
    if isinstance(value, (dict, list)):
        return json.dumps(value, default=str)
    return value


def run_rows(history: RunHistory, project: str | None = None) -> list[dict]:
    return list(_iter_run_rows(history, project))


def _iter_run_rows(history: RunHistory, project: str | None) -> Iterator[dict]:
    for rec in history.iter_records(project=project, oldest_first=True):
        row = {"run_id": rec.run_id, "name": rec.name, "project": rec.project,
               "kind": rec.kind, "framework": rec.framework, "status": rec.status,
               "created_at": rec.created_at, "finished_at": rec.finished_at,
               "duration_s": rec.duration, "epochs": rec.epochs_done,
               "backend": rec.backend or "local", "parent": rec.parent,
               "data_fingerprint": rec.data_fingerprint, "tags": ",".join(rec.tags)}
        row.update({f"param.{k}": _cell(v) for k, v in rec.params.items()})
        row.update({f"final.{k}": v for k, v in rec.final_metrics.items()})
        row.update({f"best.{k}": v for k, v in rec.best_metrics.items()})
        yield row


def epoch_rows(history: RunHistory, project: str | None = None) -> list[dict]:
    return list(_iter_epoch_rows(history, project))


def _iter_epoch_rows(history: RunHistory, project: str | None) -> Iterator[dict]:
    for rec in history.iter_records(project=project, oldest_first=True):
        for event in history.iter_epochs(rec.run_id):
            row = {"run_id": rec.run_id, "name": rec.name, "epoch": event.get("epoch")}
            for key, value in (event.get("metrics") or {}).items():
                if isinstance(value, (int, float)):
                    column = f"metric.{key}" if _RESERVED_METRIC.fullmatch(key) else key
                    row[column] = value
            yield row


def _write_csv(out: Path, rows: Iterable[dict]) -> tuple[int, int]:
    """Discover late columns without rereading live records or retaining every row."""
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


_PARQUET_BATCH = 4096
_PARQUET_CELLS = 131072  # 4096 rows at 32 columns. Individual values can vary in size.


def _parquet_batch_size(width: int) -> int:
    return max(1, min(_PARQUET_BATCH, _PARQUET_CELLS // max(1, width)))


def _sample_kind(value: object) -> str:
    """Keep examples of values that affect pandas' numeric type promotion."""
    if type(value) is int:
        if value < -(2**63) or value >= 2**64:
            return "oversized"
        if value >= 2**63:
            return "unsigned"
        if value < 0:
            return "negative"
    return type(value).__name__


def _write_parquet(out: Path, rows: Iterator[dict]) -> tuple[int, int]:
    """Fix the schema before opening the writer, even for late or sparse columns."""
    first = []
    columns: dict[str, None] = {}
    for row in rows:
        first.append(row)
        columns.update(dict.fromkeys(row))
        if len(first) > _parquet_batch_size(len(columns)):
            break
    else:
        _write_table(out, "parquet", first, list(columns))
        return len(first), len(columns)

    try:
        import pandas as pd
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("Parquet needs pandas and pyarrow; write .csv instead") from exc

    examples: dict[str, dict[str, object]] = defaultdict(dict)
    present: Counter[str] = Counter()
    count = 0
    with tempfile.TemporaryFile(dir=out.parent) as spool:
        source = chain(first, rows)
        block_size = min(256, _parquet_batch_size(len(columns)))
        while block := list(islice(source, block_size)):
            for row in block:
                present.update(row.keys())
                for key, value in row.items():
                    # Float metrics have a single promotion class regardless of magnitude.
                    kind = "float" if type(value) is float else _sample_kind(value)
                    examples[key].setdefault(kind, value)
            spool.write(json.dumps(block, separators=(",", ":")).encode() + b"\n")
            count += len(block)
            block_size = min(256, _parquet_batch_size(len(examples)))
            if first and count >= len(first):
                first.clear()
        missing = float("nan")
        dtypes = {}
        fields = []
        for key, sample in examples.items():
            values = list(sample.values())
            if present[key] < count:
                values.append(missing)
            series = pd.Series(values)
            dtypes[key] = series.dtype
            if series.dtype == object:
                series = series.map(_parquet_text)
            fields.append(pa.field(key, pa.Array.from_pandas(series).type))

        spool.seek(0)
        schema = pa.schema(fields)
        with pq.ParquetWriter(out, schema) as writer:
            buffered = chain.from_iterable(map(json.loads, spool))
            # A metric first seen on the last row still widens every row group.
            batch_size = _parquet_batch_size(len(fields))
            while batch := list(islice(buffered, batch_size)):
                arrays = []
                for field in schema:
                    dtype = dtypes[field.name]
                    if present[field.name] == count:
                        values = list(map(itemgetter(field.name), batch))
                    else:
                        values = [row.get(field.name, missing) for row in batch]
                    series = pd.Series(values, dtype=dtype)
                    if series.dtype == object:
                        series = series.map(_parquet_text)
                    arrays.append(pa.Array.from_pandas(series, type=field.type))
                writer.write_table(pa.Table.from_arrays(arrays, schema=schema))
                del batch
    return count, len(fields)


def _parquet_text(value: object) -> str | None:
    return None if value is None else str(value)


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
        source = _iter_epoch_rows if epochs else _iter_run_rows
        rows = source(history, project)
        if fmt == "csv":
            count, width = _write_csv(staged, rows)
        else:
            count, width = _write_parquet(staged, rows)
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
                frame[col] = frame[col].map(_parquet_text)
        try:
            frame.to_parquet(out, index=False)
        except ImportError as exc:
            raise ValueError("Parquet needs pyarrow; write .csv instead") from exc
    else:
        with open(out, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
