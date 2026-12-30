"""The CI probe only retries a Windows illegal instruction and preserves user settings."""
import runpy
import subprocess
from pathlib import Path

import pytest

check = runpy.run_path(str(Path(__file__).parents[1] / "scripts/check_windows_int8.py"))["check"]


@pytest.mark.parametrize("code,setting,retry", [
    (0, None, False), (1, None, False), (0xC000001D, None, True),
    (-1073741795, None, True), (0xC000001D, "ONEDNN_MAX_CPU_ISA", False),
    (0xC000001D, "DNNL_MAX_CPU_ISA", False),
])
def test_check(tmp_path, monkeypatch, code, setting, retry):
    path = tmp_path / "env"
    monkeypatch.setenv("GITHUB_ENV", str(path))
    for key in ("ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA"):
        monkeypatch.delenv(key, raising=False)
    if setting:
        monkeypatch.setenv(setting, "AVX")
    calls = []

    def run(cmd, *, env, timeout, check=False, stdout=None):
        calls.append(env)
        if check:
            assert env["ONEDNN_MAX_CPU_ISA"] == "AVX2"
        return subprocess.CompletedProcess(cmd, 0 if check else code, b"Checking oneDNN int8")

    monkeypatch.setattr(subprocess, "run", run)
    if code and not retry:
        with pytest.raises(SystemExit):
            check()
    else:
        check()
    assert len(calls) == 1 + retry
    if retry:
        assert path.read_text(encoding="utf-8") == "ONEDNN_MAX_CPU_ISA=AVX2\n"
    else:
        assert not path.exists()


def test_failed_fallback_stops_ci(tmp_path, monkeypatch):
    path = tmp_path / "env"
    monkeypatch.setenv("GITHUB_ENV", str(path))
    monkeypatch.delenv("ONEDNN_MAX_CPU_ISA", raising=False)
    monkeypatch.delenv("DNNL_MAX_CPU_ISA", raising=False)

    def fail(cmd, *, check=False, **kwargs):
        if check:
            raise subprocess.CalledProcessError(1, cmd)
        return subprocess.CompletedProcess(cmd, 0xC000001D, b"Checking oneDNN int8")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        check()
    assert not path.exists()


def test_failure_before_onednn_never_triggers_fallback(monkeypatch):
    def fail(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0xC000001D, b"")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(SystemExit):
        check()
