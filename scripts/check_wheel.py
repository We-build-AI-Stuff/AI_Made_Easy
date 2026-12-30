"""Verify a built wheel against the checkout without installing it."""
from __future__ import annotations

import argparse
import subprocess
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def check(wheel: Path, root: Path = ROOT) -> int:
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "ai_made_easy"], cwd=root,
    ).decode("utf-8").split("\0")
    files = [path for path in tracked if path]
    if not files:
        raise ValueError("no tracked package files found")
    with ZipFile(wheel) as package:
        names = set(package.namelist())
        metadata, = [name for name in names if name.endswith(".dist-info/METADATA")]
        headers = BytesParser().parsebytes(package.read(metadata), headersonly=True)
        if headers["License-Expression"] != "MIT":
            raise ValueError("expected an MIT license expression in the wheel metadata")
        license_path = metadata.removesuffix("METADATA") + "licenses/LICENSE"
        if package.read(license_path) != (root / "LICENSE").read_bytes():
            raise ValueError("wheel license differs from LICENSE")
        for path in files:
            if path not in names:
                raise ValueError(f"missing from wheel: {path}")
            if package.read(path) != (root / path).read_bytes():
                raise ValueError(f"wheel differs from checkout: {path}")
    return len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    print(f"Verified the MIT license and {check(args.wheel)} package files.")
