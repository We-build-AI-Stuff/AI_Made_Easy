"""File replacement shared by run exports and standalone serving packages."""
from __future__ import annotations

import logging
import os
import stat
import sys
import time
import uuid
from pathlib import Path


def writable_target(out: Path) -> Path:
    target = out.resolve() if out.is_symlink() else out
    if target.exists() and not target.is_file():
        raise ValueError(f"expected a regular output file: {out}")
    if target.exists():
        # A rename checks the directory, so also check the file without truncating it.
        if not target.stat().st_mode & 0o222:
            raise PermissionError(f"read-only export destination: {target}")
        os.close(os.open(target, os.O_WRONLY))
    return target


def _windows_replace(staged: Path, target: Path) -> None:
    import ctypes

    # A backup protects the old file on errors 1176 and 1177. Keep it outside
    # the staging directory so cleanup cannot remove it if recovery fails.
    backup = target.with_name(f".aime-backup-{uuid.uuid4().hex}")
    replace = ctypes.WinDLL("kernel32", use_last_error=True).ReplaceFileW
    if replace(str(target), str(staged), str(backup), 0, None, None):
        # Replacement has committed. Reporting a cleanup error as a failed move
        # can make callers roll back other files that belong to the same save.
        for delay in (0, 0.05, 0.15):
            if delay:
                time.sleep(delay)
            try:
                backup.unlink(missing_ok=True)
                return
            except OSError as exc:
                error = exc
        logging.getLogger(__name__).warning(
            "Saved %s but could not remove the previous copy at %s: %s", target, backup, error)
        return
    error = ctypes.WinError(ctypes.get_last_error())
    if backup.exists():
        try:
            backup.rename(target)  # Windows refuses to overwrite a concurrent writer.
        except OSError as exc:
            raise OSError(f"Could not restore {target}. Previous export saved at {backup}") from exc
    raise error


def replace_export(staged: Path, target: Path) -> None:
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
