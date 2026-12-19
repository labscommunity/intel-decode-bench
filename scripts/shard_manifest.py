"""Record the stage boundaries and exact artifacts on each side of a split."""

import argparse
import hashlib
import json
from pathlib import Path


def describe(tree, tail_only=False):
    hybrid = (tree / "manifest.json").exists()
    source = tree / ("manifest.json" if hybrid else "pipeline_config.json")
    config = json.loads(source.read_bytes())
    stages = []
    files = {}
    for rank, stage in enumerate(config["stages"]):
        start = stage["layer_start"]
        end = stage["layer_end"] + int(hybrid)
        if not (
            stage["stage"] == rank
            and stage["has_embed"] == (rank == 0)
            and stage["has_head"] == (rank == len(config["stages"]) - 1)
            and start == sum(stages)
            and end > start
        ):
            raise ValueError("inconsistent stage boundaries")
        stages.append(end - start)
    if len(stages) not in (1, 2) or sum(stages) != config["num_layers"]:
        raise ValueError("expected one or two complete layer groups")
    for path in sorted(tree.rglob("*"), key=lambda f: f.as_posix()):
        if not path.is_file() or path.suffix not in {".json", ".bin", ".xml"}:
            continue
        relative = path.relative_to(tree).as_posix()
        if tail_only and relative.startswith(("stage0/", "stage_0/")):
            continue
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 * 1024**2), b""):
                digest.update(block)
        files[relative] = dict(bytes=path.stat().st_size, sha256=digest.hexdigest())
    return dict(tree=tree.name, layers=stages, files=files)


def verify(receipt, *, local=False):
    head = receipt["source"]
    if not local:
        tail = receipt["copy"]
        if head["tree"] != tail["tree"] or head["layers"] != tail["layers"]:
            raise ValueError("split mismatch")
        expected = {k: v for k, v in head["files"].items() if not k.startswith(("stage0/", "stage_0/"))}
        if expected != tail["files"]:
            raise ValueError("the second PC does not match the source")
    elif "copy" in receipt:
        raise ValueError("unexpected second PC")
    require_stages = len(head["layers"])
    if require_stages != 2 and not (local and require_stages == 1):
        raise ValueError("stage count mismatch")
    for rank in range(require_stages):
        for ext in ("bin", "xml"):
            paths = (f"stage_{rank}/openvino_model.{ext}", f"stage{rank}/stage.{ext}")
            records = [head["files"][p] for p in paths if p in head["files"]]
            if len(records) != 1 or records[0]["bytes"] <= 0:
                raise ValueError("missing stage artifact")
    if any(len(v["sha256"]) != 64 or len(bytes.fromhex(v["sha256"])) != 32 for v in head["files"].values()):
        raise ValueError("invalid artifact digest")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trees", type=Path, nargs="+")
    p.add_argument("--tail-only", action="store_true")
    args = p.parse_args()
    for tree in args.trees:
        print(json.dumps(describe(tree, args.tail_only)), flush=True)
