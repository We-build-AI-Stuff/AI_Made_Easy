"""Persistent run history: every training run gets a folder and a record.

Layout (``$AIME_HOME/runs/<run_id>/``)::

    run.json        RunRecord — graph snapshot, parameters, status, metrics
    epochs.jsonl    one epoch event per line, appended live
    <script>.py     the generated training script (also the run's cwd, so
                    checkpoints, metrics.json, predictions.json … land here)

Run ids sort chronologically (``20261007-142501-a1b2``). Pure Python.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ai_made_easy.core.paths import subdir

FINAL_STATES = ("finished", "failed", "stopped")
# what a training script saves after each epoch to resume from (PyTorch, Keras)
RESUME_FILES = ("resume.pt", "resume.weights.h5", "resume.extra.pkl", "resume.json")


@dataclass
class RunRecord:
    run_id: str
    name: str
    project: str = ""
    framework: str = "pytorch"
    kind: str = "train"
    status: str = "created"  # created | running | finished | failed | stopped
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    returncode: int | None = None
    graph: dict = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    final_metrics: dict[str, Any] = field(default_factory=dict)
    best_metrics: dict[str, float] = field(default_factory=dict)
    epochs_done: int = 0
    env: dict[str, Any] = field(default_factory=dict)
    # measured on the first epoch: peak_memory_mb, step_ms, batch_size, device
    resources: dict[str, Any] = field(default_factory=dict)
    data_fingerprint: str = ""
    tags: list[str] = field(default_factory=list)
    note: str = ""
    parent: str = ""  # sweep id for trials
    trial: dict[str, Any] = field(default_factory=dict)  # sampled sweep values
    error: str = ""
    pid: int | None = None
    backend: str = ""  # where it trained: "" / local, ssh:<host>, kaggle, … (see backends)
    remote: dict[str, Any] = field(default_factory=dict)  # what following it again needs
    tracking: list[dict] = field(default_factory=list)  # [{tracker, id, url}] (core.tracking)

    @property
    def duration(self) -> float | None:
        return None if self.finished_at is None else self.finished_at - self.created_at

    def to_dict(self) -> dict:
        data = asdict(self)
        data["duration"] = self.duration
        return data

    @classmethod
    def from_dict(cls, data: dict) -> RunRecord:
        if not isinstance(data, dict):
            raise ValueError("expected a run record object")
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


def graph_params(graph_dict: dict) -> dict[str, Any]:
    """Flat ``node_id.param -> value`` view of every block parameter.

    This is what run comparison diffs and sweeps address.
    """
    out: dict[str, Any] = {}
    for node in graph_dict.get("nodes", []):
        for key, value in (node.get("params") or {}).items():
            out[f"{node['id']}.{key}"] = value
    return out


def epoch_number(value: object) -> int | None:
    """Accept whole epoch numbers, including zero-based logs and legacy numeric strings."""
    if isinstance(value, str) and value.isdecimal():
        try:
            value = int(value)
        except ValueError:
            return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return value if type(value) is int and value >= 0 else None


def _event_epoch(event: object) -> int | None:
    if not isinstance(event, dict):
        return None
    if event.get("metrics") is not None and not isinstance(event["metrics"], dict):
        return None
    return epoch_number(event.get("epoch"))


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]


# Keys where smaller is better when picking an epoch's "best" value.
def lower_is_better(metric: str) -> bool:
    m = metric.lower()
    return any(t in m for t in ("loss", "error", "mae", "mse", "rmse", "mape", "mase", "wape",
                                "crps", "pinball", "nll", "perplexity", "wer", "cer", "fid", "kid",
                                "bits_per_byte", "bits_per_dim", "nlpd", "davies_bouldin", "brier",
                                "hamming", "msle"))



def remove_tree(path: Path, attempts: int = 10) -> None:
    """``shutil.rmtree`` that waits out Windows' "file in use": a worker that has just
    finished may still be closing its log or leaving its working folder."""
    for attempt in range(attempts):
        try:
            shutil.rmtree(path)
            return
        except PermissionError:
            if os.name != "nt" or attempt == attempts - 1:
                raise
            time.sleep(0.3)


class RunHistory:
    """File-backed run records; safe to use from several threads."""

    def __init__(self, root: Path | str | None = None):
        self.root = Path(root) if root else subdir("runs")
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    # ------------------------------------------------------------ create
    def create(self, graph_dict: dict, *, framework: str = "pytorch",
               project: str = "", kind: str = "train", parent: str = "",
               trial: dict | None = None, tags: list[str] | None = None,
               data_fingerprint: str | None = None) -> RunRecord:
        if data_fingerprint is None:
            from ai_made_easy.core.data.fingerprint import graph_fingerprint

            try:
                data_fingerprint = graph_fingerprint(graph_dict)
            except Exception:  # noqa: BLE001 — a fingerprint must never block a run
                data_fingerprint = ""
        record = RunRecord(
            run_id=new_run_id(), name=str(graph_dict.get("name") or "model"),
            project=project, framework=framework, kind=kind, graph=graph_dict,
            params=graph_params(graph_dict), parent=parent, trial=dict(trial or {}),
            tags=list(tags or []), data_fingerprint=data_fingerprint)
        self.path(record.run_id).mkdir(parents=True, exist_ok=False)
        self.save(record)
        return record

    # ------------------------------------------------------------- paths
    def path(self, run_id: str) -> Path:
        if (not run_id or run_id.startswith(".")
                or any(ch in run_id for ch in ("/", "\\", ":", "\0"))):
            raise KeyError(f"invalid run id {run_id!r}")
        return self.root / run_id

    def exists(self, run_id: str) -> bool:
        try:
            return (self.path(run_id) / "run.json").exists()
        except KeyError:
            return False

    # -------------------------------------------------------------- read
    @staticmethod
    def _read_record(file: Path) -> RunRecord:
        record = RunRecord.from_dict(json.loads(file.read_text(encoding="utf-8")))
        # An update saves by record ID, and epoch lookup uses the same ID.
        # A copied or damaged record must never redirect either to another run.
        if record.run_id != file.parent.name:
            raise KeyError(f"run ID does not match folder {file.parent.name!r}")
        return record

    def get(self, run_id: str) -> RunRecord:
        file = self.path(run_id) / "run.json"
        if not file.exists():
            raise KeyError(f"unknown run {run_id!r}")
        with self._lock:
            return self._read_record(file)

    def list(self, *, project: str | None = None, parent: str | None = None,
             kind: str | None = None) -> list[RunRecord]:
        return list(self.iter_records(project=project, parent=parent, kind=kind))

    def iter_records(self, *, project: str | None = None, parent: str | None = None,
                     kind: str | None = None, oldest_first: bool = False) -> Iterator[RunRecord]:
        """Sort paths first, then load each graph snapshot only when needed."""
        for file in sorted(self.root.glob("*/run.json"), reverse=not oldest_first):
            try:
                with self._lock:
                    rec = self._read_record(file)
            except (OSError, ValueError, TypeError, KeyError):
                continue
            if project is not None and rec.project != project:
                continue
            if parent is not None and rec.parent != parent:
                continue
            if kind is not None and rec.kind != kind:
                continue
            yield rec

    def epochs(self, run_id: str) -> list[dict]:
        return list(self.iter_epochs(run_id))

    def iter_epochs(self, run_id: str) -> Iterator[dict]:
        """Read one physical line at a time so a torn write affects only that event."""
        try:
            stream = (self.path(run_id) / "epochs.jsonl").open("rb")
        except FileNotFoundError:
            return
        with stream:
            for line in stream:
                try:
                    event = json.loads(line.decode("utf-8"))
                except ValueError:
                    continue
                epoch = _event_epoch(event)
                if epoch is not None:
                    event["epoch"] = epoch
                    yield event

    # ------------------------------------------------------------- write
    def save(self, record: RunRecord) -> None:
        with self._lock:
            file = self.path(record.run_id) / "run.json"
            tmp = file.with_name(f".run-{uuid.uuid4().hex}.tmp")
            try:
                tmp.write_text(json.dumps(asdict(record), indent=1, default=str), encoding="utf-8")
                # A Windows reader can briefly deny replacement. Retry the staged
                # file only, never replay an epoch append or remove the old record.
                for attempt in range(6):
                    try:
                        tmp.replace(file)
                        return
                    except PermissionError as exc:
                        if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 5:
                            raise
                        time.sleep(0.01 * 2**attempt)
            except OSError:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass  # Keep the original write error if the temporary file is locked.
                raise

    def update(self, run_id: str, **fields: Any) -> RunRecord:
        with self._lock:
            record = self.get(run_id)
            for key, value in fields.items():
                if key not in RunRecord.__dataclass_fields__:
                    raise AttributeError(f"RunRecord has no field {key!r}")
                setattr(record, key, value)
            self.save(record)
            return record

    def append_epoch(self, run_id: str, event: dict) -> None:
        with self._lock:
            record = self.get(run_id)
            line = (json.dumps(event) + os.linesep).encode("utf-8")
            with (self.path(run_id) / "epochs.jsonl").open("a+b") as fh:
                # A crash can leave a complete or torn event without a newline.
                # Inspect only the last byte on the normal append path.
                repair = False
                if fh.seek(0, os.SEEK_END):
                    fh.seek(-1, os.SEEK_END)
                    repair = fh.read(1) != b"\n"
                fh.write(b"\n" + line if repair else line)
            if repair:
                record.epochs_done, record.best_metrics = 0, {}
                for saved in self.iter_epochs(run_id):
                    self._count_epoch(record, saved)
            elif _event_epoch(event) is not None:
                self._count_epoch(record, event)
            self.save(record)

    @staticmethod
    def _count_epoch(record: RunRecord, event: dict) -> None:
        record.epochs_done += 1
        for key, value in (event.get("metrics") or {}).items():
            if not isinstance(value, (int, float)) or key == "lr":
                continue
            best = record.best_metrics.get(key)
            if best is None or (value < best if lower_is_better(key) else value > best):
                record.best_metrics[key] = float(value)

    def finalize(self, run_id: str, status: str, returncode: int | None = None,
                 error: str = "") -> RunRecord:
        """Mark a run finished and pull ``metrics.json`` into the record."""
        with self._lock:
            record = self.get(run_id)
            record.status = status
            record.returncode = returncode
            record.finished_at = time.time()
            if error:
                record.error = error[-4000:]
            metrics_file = self.path(run_id) / "metrics.json"
            if metrics_file.exists():
                try:
                    data = json.loads(metrics_file.read_text(encoding="utf-8"))
                    record.final_metrics = {k: v for k, v in data.items()
                                            if isinstance(v, (int, float))}
                except ValueError:
                    pass
            self.save(record)
            if status == "finished":
                for name in RESUME_FILES:
                    try:
                        (self.path(run_id) / name).unlink(missing_ok=True)
                    except OSError:
                        pass  # A locked checkpoint does not invalidate a saved result.
            return record

    def delete(self, run_id: str) -> None:
        with self._lock:
            path = self.path(run_id)
            if not (path / "run.json").exists():
                raise KeyError(f"unknown run {run_id!r}")
            remove_tree(path)

    def keep_epochs(self, run_id: str, last: int) -> None:
        """Keep the epochs up to ``last`` (a resumed run continues after it): later ones
        are forgotten, and the epoch count and best metrics recomputed."""
        self.replace_epochs(run_id, (event for event in self.iter_epochs(run_id)
                                     if event["epoch"] <= last))

    def replace_epochs(self, run_id: str, events: Iterable[dict]) -> None:
        """Stage a replay and its recomputed summary before replacing local history."""
        from ai_made_easy.core.runs.export import _replace_export

        with self._lock:
            record = self.get(run_id)
            folder = self.path(run_id)
            log = (folder / "epochs.jsonl").resolve()
            summary = (folder / "run.json").resolve()
            if log == summary:
                raise ValueError("the epoch log and run record must be separate files")
            for target in (log, summary):
                if target.exists():
                    if not target.stat().st_mode & 0o222:
                        raise PermissionError(f"read-only run history: {target}")
                    os.close(os.open(target, os.O_WRONLY))
            record.epochs_done, record.best_metrics = 0, {}
            with tempfile.TemporaryDirectory(dir=folder, prefix=".resume-") as scratch:
                staged_log = Path(scratch) / "epochs.jsonl"
                staged_summary = Path(scratch) / "run.json"
                with staged_log.open("w", encoding="utf-8") as stream:
                    for event in events:
                        if _event_epoch(event) is not None:
                            stream.write(json.dumps(event) + "\n")
                            self._count_epoch(record, event)
                # Finish both writes before replacing either history file.
                staged_summary.write_text(json.dumps(asdict(record), indent=1, default=str),
                                          encoding="utf-8")
                # Back up the small record instead of duplicating the full log.
                # Reserve the recovery path before touching either live file. A full
                # disk can prevent creating a directory or moving a backup later.
                backup = Path(tempfile.mkdtemp(dir=folder, prefix=".recovery-"))
                original = backup / "run.json"
                keep_backup = False
                try:
                    shutil.copyfile(summary, original)
                    _replace_export(staged_summary, summary)
                    keep_backup = True
                    try:
                        _replace_export(staged_log, log)
                    except OSError:
                        try:
                            _replace_export(original, summary)
                        except OSError as exc:
                            raise OSError(f"Could not restore {summary}. Previous record saved at "
                                          f"{original}") from exc
                        keep_backup = False
                        raise
                    keep_backup = False
                finally:
                    if not keep_backup:
                        remove_tree(backup)

    def reset_epochs(self, run_id: str) -> None:
        """Clear recorded epochs and their summary together."""
        self.replace_epochs(run_id, ())

    def mark_interrupted(self) -> int:
        """Runs left 'running' by a process that no longer exists become 'failed'.
        Remote runs keep going without the app: they stay 'running' to be followed
        again (``RunManager.attach``)."""
        count = 0
        for rec in self.list():
            if rec.backend not in ("", "local"):
                continue
            if rec.status in ("created", "running") and not _alive(rec.pid, rec.created_at):
                self.finalize(rec.run_id, "failed", error="interrupted (the app exited)")
                count += 1
        return count


_REUSE_SLACK = 600.0  # seconds


def _alive(pid: int | None, since: float | None = None) -> bool:
    """Is ``pid`` still the process that started the run at ``since``?

    Never signals the process: on Windows ``os.kill(pid, 0)`` terminates it. The worker
    starts right after its record is created, so a process that started well after
    that (``_REUSE_SLACK``) is a reused PID, not the run.
    """
    if not pid:
        return False
    try:
        import psutil
    except ImportError:
        psutil = None
    if psutil is not None:
        try:
            started = psutil.Process(pid).create_time()
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            return False
        except psutil.Error:  # access denied: it exists
            return True
        return since is None or started <= since + _REUSE_SLACK
    if os.name == "nt":
        return _alive_windows(pid)
    try:
        os.kill(pid, 0)  # POSIX: signal 0 only checks
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _alive_windows(pid: int) -> bool:
    import ctypes

    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ctypes.get_last_error() == 5  # access denied: it exists
    try:
        code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == 259  # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def compare(records: list[RunRecord]) -> dict[str, Any]:
    """Side-by-side view: metrics of every run + only the params that differ."""
    keys = sorted({k for r in records for k in r.params})
    differing = [k for k in keys
                 if len({json.dumps(r.params.get(k), sort_keys=True, default=str)
                         for r in records}) > 1]
    metric_keys = sorted({k for r in records for k in (*r.final_metrics, *r.best_metrics)})
    return {
        "runs": [r.run_id for r in records],
        "params": {k: [r.params.get(k) for r in records] for k in differing},
        "final_metrics": {k: [r.final_metrics.get(k) for r in records] for k in metric_keys},
        "best_metrics": {k: [r.best_metrics.get(k) for r in records] for k in metric_keys},
        "status": [r.status for r in records],
        "duration": [r.duration for r in records],
        "data": [r.data_fingerprint for r in records],
        "same_data": len({r.data_fingerprint for r in records}) <= 1,
        "design": _design_changes(records),
    }


def _design_changes(records: list[RunRecord]) -> list[dict | None]:
    """Each run's design compared with the first run's (3.6): None for the first, and for
    runs without a saved design."""
    from ai_made_easy.core.diff import diff

    first = records[0].graph if records else {}
    out: list[dict | None] = [None]
    for r in records[1:]:
        out.append(diff(first, r.graph) if first and r.graph else None)
    return out
