#!/usr/bin/env python3
"""Training worker: run a generated AI Made Easy script and stream
line-delimited JSON events on stdout.

Usage: python train_worker.py <training_script.py> [--keras]

Emitted events (one JSON object per line, flushed immediately):
  {"type": "log",   "line": "..."}
  {"type": "epoch", "epoch": 3, "total": 10, "metrics": {"train_loss": ...}}
  {"type": "error", "traceback": "..."}
  {"type": "done",  "returncode": 0}
  {"type": "env",   "python": "3.12.4", "platform": "...", "packages": {...}}
  {"type": "samples", "path": "...", "epoch": 3, "data_url": "data:image/png;base64,..."}
      (or "text": "..." for .txt samples) from "samples: <file>" lines

The generated scripts stay clean and standalone — this wrapper owns all
IPC. Stderr passes through untouched (library warnings, tqdm, etc.).
"""
from __future__ import annotations

import io
import json
import os
import re
import runpy
import sys
import traceback

_EPOCH_RE = re.compile(r"^epoch (\d+)/(\d+)\s+(.*)$")
_RESOURCES_RE = re.compile(r"^resources:\s+(.*)$")
_SAMPLES_RE = re.compile(r"^samples:\s+(\S+)$")
_SAMPLE_EPOCH_RE = re.compile(r"epoch_(\d+)")
MAX_SAMPLE_BYTES = 2_000_000
_KV_RE = re.compile(r"([A-Za-z_]\w*)=(-?[\d.]+(?:[eE][+-]?\d+)?)")


def _emit(obj: dict, sink) -> None:
    print(json.dumps(obj), file=sink, flush=True)


class LineTap(io.TextIOBase):
    """Parses the training script's stdout line by line, re-emitting JSON."""

    def __init__(self, sink) -> None:
        self._sink = sink
        self._buf = ""

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._handle(line)
        return len(s)

    def flush(self) -> None:  # tolerate flushes mid-line
        pass

    def _handle(self, line: str) -> None:
        line = line.rstrip()
        if not line:
            return
        m = _EPOCH_RE.match(line)
        if m:
            metrics = {k: float(v) for k, v in _KV_RE.findall(m.group(3))}
            _emit(
                {
                    "type": "epoch",
                    "epoch": int(m.group(1)),
                    "total": int(m.group(2)),
                    "metrics": metrics,
                },
                self._sink,
            )
        elif _RESOURCES_RE.match(line):
            fields = dict(re.findall(r"(\w+)=(\S+)", _RESOURCES_RE.match(line).group(1)))
            event = {"type": "resources"}
            for key, value in fields.items():
                try:
                    event[key] = float(value)
                except ValueError:
                    event[key] = value
            _emit(event, self._sink)
        elif _SAMPLES_RE.match(line):
            event = _samples_event(_SAMPLES_RE.match(line).group(1))
            _emit(event or {"type": "log", "line": line}, self._sink)
        else:
            _emit({"type": "log", "line": line}, self._sink)


def _samples_event(raw: str) -> dict | None:
    """A sample grid (PNG) or generated text written by the script, inlined for the UI."""
    import base64
    from pathlib import Path

    path = Path(raw).resolve()
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) > MAX_SAMPLE_BYTES:
        return None
    m = _SAMPLE_EPOCH_RE.search(path.stem)
    event = {"type": "samples", "path": str(path), "epoch": int(m.group(1)) if m else None}
    if path.suffix.lower() == ".png":
        event["data_url"] = "data:image/png;base64," + base64.b64encode(data).decode()
    else:
        event["text"] = data.decode("utf-8", errors="replace")
    return event


_PACKAGES = ("torch", "torchvision", "torchaudio", "keras", "tensorflow", "jax",
             "scikit-learn", "xgboost", "lightgbm", "catboost", "numpy", "pandas",
             "transformers")


def _environment() -> dict:
    """Interpreter + library versions, recorded with the run for reproducibility."""
    import platform
    from importlib import metadata

    packages = {}
    for name in _PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return {"type": "env", "python": platform.python_version(),
            "platform": platform.platform(), "executable": sys.executable,
            "keras_backend": os.environ.get("KERAS_BACKEND", ""),
            "packages": packages}


def _configure_keras() -> None:
    """Select the backend in the worker interpreter, which can differ from the app."""
    from importlib.util import find_spec
    from pathlib import Path

    if os.environ.get("KERAS_BACKEND"):
        return
    home = Path(os.environ.get("KERAS_HOME") or "~/.keras").expanduser()
    try:
        config = json.loads((home / "keras.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        config = {}
    except (OSError, ValueError):
        return  # Let Keras handle an unreadable configuration.
    if not isinstance(config, dict):
        return
    backend = config.get("backend", "tensorflow")
    if backend == "tensorflow" and find_spec("tensorflow") is None and find_spec("torch"):
        backend = "torch"
    if isinstance(backend, str) and backend:
        os.environ["KERAS_BACKEND"] = backend


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[2] == "--keras":
        sys.argv.pop()
        _configure_keras()
    if len(sys.argv) != 2:
        _emit({"type": "error", "traceback": "usage: train_worker.py <script> [--keras]"}, sys.stdout)
        _emit({"type": "done", "returncode": 2}, sys.stdout)
        return 2
    script = sys.argv[1]
    real_stdout = sys.stdout
    sys.stdout = LineTap(real_stdout)
    try:
        _emit(_environment(), real_stdout)
    except Exception:  # noqa: BLE001 — never block a run on metadata
        pass
    try:
        runpy.run_path(script, run_name="__main__")
        _emit({"type": "done", "returncode": 0}, real_stdout)
        return 0
    except SystemExit as exc:
        # Python's rule: None -> 0, an int -> itself, anything else (a message) -> 1
        code = 0 if exc.code is None else exc.code if isinstance(exc.code, int) else 1
        if not isinstance(exc.code, (int, type(None))):
            _emit({"type": "error", "traceback": str(exc.code)}, real_stdout)
        _emit({"type": "done", "returncode": code}, real_stdout)
        return code
    except BaseException:
        _emit({"type": "error", "traceback": traceback.format_exc()}, real_stdout)
        _emit({"type": "done", "returncode": 1}, real_stdout)
        return 1
    finally:
        sys.stdout = real_stdout


if __name__ == "__main__":
    sys.exit(main())
