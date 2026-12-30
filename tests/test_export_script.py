"""Run the packaged export script with a lightweight stand-in for Keras."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import pytest

from ai_made_easy.core import _export_files
from ai_made_easy.core.deploy.templates import EXPORT_SCRIPT


@pytest.mark.parametrize("exit_code", [0, 7, "missing", None])
def test_tensorflow_retry_reports_current_result(tmp_path, exit_code):
    shutil.copy2(_export_files.__file__, tmp_path / "_export_files.py")
    (tmp_path / "export_formats.py").write_text(
        EXPORT_SCRIPT.format(framework="keras", kind="tensor", formats=()), encoding="utf-8")
    (tmp_path / "keras.py").write_text(
        "import os\n"
        "def _backend(): return os.environ['KERAS_BACKEND']\n"
        "backend = type('Backend', (), {'backend': staticmethod(_backend)})\n", encoding="utf-8")
    (tmp_path / "tensorflow.py").touch()
    (tmp_path / "model_def.py").write_text(
        "import os, sys\n"
        "def load_predictor(folder):\n"
        f"    code = {exit_code!r}\n"
        "    if os.environ['KERAS_BACKEND'] == 'tensorflow' and code is not None:\n"
        "        if code == 'missing':\n"
        "            print('EXPORT-DONE')\n"
        "            sys.exit(0)\n"
        "        print('conversion interrupted', file=sys.stderr)\n"
        "        sys.exit(code)\n"
        "    return type('Model', (), {'input_shape': (None, 4)})()\n", encoding="utf-8")
    (tmp_path / "exporters.py").write_text(
        "ALIASES = {}\n"
        "def load_samples(*args, **kwargs):\n"
        "    return type('Samples', (), {'cases': [], 'source': 'random'})()\n"
        "def export_all(*args, **kwargs):\n"
        "    return {'litert_int8': {'ok': True, 'note': 'new'}}\n", encoding="utf-8")
    report = tmp_path / "export_report.json"
    old = {"ok": True, "note": "old"}
    report.write_text(json.dumps({"formats": {"onnx": old, "litert_int8": old}}), encoding="utf-8")
    proc = subprocess.run([sys.executable, "export_formats.py", "litert_int8"],
                          env={**os.environ, "KERAS_BACKEND": "torch"}, cwd=tmp_path,
                          capture_output=True, text=True, timeout=30, check=True)
    assert proc.stdout.count("EXPORT-DONE") == 1
    formats = json.loads(report.read_text(encoding="utf-8"))["formats"]
    assert formats["onnx"] == old
    if exit_code is None:
        assert formats["litert_int8"] == {"ok": True, "note": "new"}
    else:
        assert not formats["litert_int8"]["ok"]
        expected = "did not report" if exit_code == "missing" else "conversion interrupted"
        assert expected in formats["litert_int8"]["error"]
