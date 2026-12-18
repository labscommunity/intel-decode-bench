"""Download or check Intel's pinned IR bundles. Never overwrite an existing model."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = json.loads((ROOT / "config/models.json").read_text())
ENGINE = json.loads((ROOT / "config/engine.json").read_text())
WIN = os.name == "nt"


def verify(path, spec):
    n = path.stat().st_size
    if n != spec.get("bytes", n):
        raise ValueError(f"{path.name}: size mismatch ({n})")
    git = "git" in spec
    h = hashlib.sha1(f"blob {n}\0".encode()) if git else hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(chunk)
    if h.hexdigest() != spec["git" if git else "sha256"]:
        raise ValueError(f"{path.name}: checksum mismatch")
    return h.hexdigest()


def fetch(path, url, spec):
    if path.exists():
        return verify(path, spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    if shutil.disk_usage(path.parent).free < spec.get("bytes", 0) + 3 * 1024**3:
        raise OSError("low disk space")
    if not part.exists() or part.stat().st_size != spec.get("bytes"):
        subprocess.run(
            [
                "curl.exe" if WIN else "curl",
                "-fLsS",
                "--retry",
                "4",
                "--connect-timeout",
                "30",
                "--speed-time",
                "90",
                "--speed-limit",
                "1024",
                "-C",
                "-",
                "-o",
                str(part),
                url,
            ],
            check=True,
        )
    digest = verify(part, spec)
    part.rename(path)
    return digest


def runtime():
    cfg = ENGINE["releases"]["windows" if WIN else "linux"]
    path = ROOT / ("cascadia.zip" if WIN else "cascadia.tgz")
    fetch(path, cfg["url"], cfg)
    rt = ROOT / "rt"
    rt.mkdir(exist_ok=True)
    if WIN:
        with zipfile.ZipFile(path) as z:
            z.extractall(rt)
    else:
        subprocess.run(["tar", "-xzf", str(path), "-C", str(rt), "--strip-components=1"], check=True)
    print("Verified", ENGINE["tag"], cfg["sha256"], flush=True)


def directory(key):
    name = MODELS[key]["repo"].split("/")[1]
    paths = [ROOT / "models" / name, (Path("C:/models") if WIN else Path.home() / "models") / name]
    return next((p for p in paths if p.exists()), paths[0])


def stage(key, download=False):
    m = MODELS[key]
    folder = directory(key)
    hashes = {}
    for f, spec in m["files"].items():
        dest = folder / f
        if download and folder.parent == ROOT / "models":
            url = "https://huggingface.co/{repo}/resolve/{revision}/".format(**m) + f
            hashes[f] = fetch(dest, url, spec)
        else:
            hashes[f] = verify(dest, spec)
    print("Verified", key, len(hashes), "files", m["revision"], flush=True)
    return folder, hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("targets", nargs="+", choices=["runtime", *MODELS])
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    for key in args.targets:
        if key == "runtime":
            runtime()
        else:
            stage(key, not args.check_only)
