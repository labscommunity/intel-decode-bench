"""Verify a checkout, then reproduce every generated file in temporary storage."""

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_manifest(root):
    items = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, relative = line.split("  ", 1)
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or relative in items:
            raise ValueError("invalid manifest entry")
        path = root / relative
        if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError("missing or invalid path " + relative)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("checksum mismatch for " + relative)
        items[relative] = digest
    if not items:
        raise ValueError("empty manifest")
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file-schema", type=Path)
    parser.add_argument("--openapi", type=Path)
    args = parser.parse_args()
    if bool(args.file_schema) != bool(args.openapi):
        parser.error("specify both site schemas")
    expected = read_manifest(ROOT)
    print("Verified", len(expected), "checksums in this checkout.", flush=True)
    with tempfile.TemporaryDirectory(prefix="verify-decode-") as temp:
        folder = Path(temp).resolve()
        for name in ("raw", "workloads", "config", "scripts", "tests", "docs", "report/fonts"):
            shutil.copytree(
                ROOT / name, folder / name, ignore=shutil.ignore_patterns(".*", "__pycache__", "*.pyc")
            )
        for name in ("intelinside/catalog.patch", "intelinside/README.md", "README.md"):
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        cmd = [sys.executable, "-B", "scripts/build.py"]
        if args.file_schema:
            cmd.extend(
                [
                    "--file-schema",
                    str(args.file_schema.resolve()),
                    "--openapi",
                    str(args.openapi.resolve()),
                ]
            )
        subprocess.run(cmd, cwd=folder, check=True)
        subprocess.run([sys.executable, "-B", "scripts/audit.py"], cwd=folder, check=True)
        subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-q"],
            cwd=folder,
            check=True,
        )
        actual = read_manifest(folder)
        if actual != expected:
            changed = [
                f for f in sorted(actual.keys() | expected.keys()) if expected.get(f) != actual.get(f)
            ]
            raise ValueError("rebuild mismatch for " + ", ".join(changed))
    print("Rebuild matches the checkout byte for byte. No original files changed.")


if __name__ == "__main__":
    main()
