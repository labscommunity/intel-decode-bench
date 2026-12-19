"""Import complete trials from a pair or a one-PC control. Keep token times and diagnostic lines, remove host details."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile

from analyze import ROOT
from import_run import scrub_log
from shard_manifest import verify

KEEP = (
    "BENCH_STAGE ",
    "BENCH_LINK ",
    "BENCH_STOP",
    "cascadia worker starting",
    "load progress compiling",
    "runner ready",
    "pipeline handshake ok",
    "accepted connection",
    "prompt_tokens=",
    "task done ",
    "decode wire histogram",
)


def excerpt(path):
    lines = []
    for raw in scrub_log(path.read_text(errors="replace")).splitlines():
        if not any(part in raw for part in KEEP):
            continue
        line = re.sub(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)", "[address]", raw)
        if re.search(r"(?i)(/home/|users\\|[a-z]:\\|@|node_id=)", line):
            raise ValueError("check log redaction")
        lines.append(line.rstrip())
    return "\n".join(lines) + "\n"


def lookup(file, tree):
    (item,) = [r for r in map(json.loads, file.read_text().splitlines()) if r["tree"] == tree]
    return item


def ingest(source, head, tail):
    from shard_results import validate

    meta = json.loads((source / "run.json").read_bytes())
    name = meta["key"]
    if not re.fullmatch("[a-z0-9]+", name):
        raise ValueError("invalid key")
    if meta.get("chat"):
        name += "-chat"
    if meta.setdefault("transport", "controller") == "controller":
        name += "-relay"
    local = meta["transport"] == "local"
    if local:
        name += "-local"
    if local != (tail is None):
        raise ValueError("tail receipt required only for two-PC runs")
    ranks = range(1 if local else 2)
    final = ROOT / "raw/sharding" / name
    if final.exists():
        raise FileExistsError(final)
    receipt = dict(source=lookup(head, meta["model"]))
    if not local:
        receipt["copy"] = lookup(tail, meta["model"])
    verify(receipt, local=local)
    meta["log_sha256"] = {
        f"rank{n}": sha256((source / f"rank{n}.log").read_bytes()).hexdigest() for n in ranks
    }
    with tempfile.TemporaryDirectory(dir=final.parent) as tmp:
        folder = Path(tmp) / name
        folder.mkdir()
        (folder / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
        (folder / "stages.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        (folder / "events.jsonl").write_bytes((source / "trace.jsonl").read_bytes())
        for n in ranks:
            (folder / f"rank{n}.log").write_text(excerpt(source / f"rank{n}.log"))
        row, _ = validate(folder)
        folder.rename(final)
    print(name, row["decode_tps"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--head", type=Path, required=True)
    p.add_argument("--tail", type=Path)
    args = p.parse_args()
    for source in args.sources:
        ingest(source, args.head, args.tail)
