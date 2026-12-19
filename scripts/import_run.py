"""Validate a completed host directory before copying raw evidence to the private corpus."""

import argparse
import re
import tempfile
from functools import partial
from pathlib import Path

from analyze import ROOT, check_run


def scrub_log(data):
    data = re.sub(r"\x1b\[[0-9;]*m", "", data)
    data = re.sub(r"(?i)C:\\Users\\[^\\\r\n]+\\intel-decode-bench", r"$ROOT", data)
    data = re.sub(r"/home/[^/\s]+/intel-decode-bench", r"$ROOT", data)
    data = re.sub(r"(?i)C:\\models\\", r"$MODEL_STORE/", data)
    data = re.sub(r"/home/[^/\s]+/models/", r"$MODEL_STORE/", data)
    data = re.sub(r"node_id=\S+", r"node_id=[redacted]", data)
    if re.search(r"(?i)(authorization:|Bearer |api[_-]?key=|credential=)", data):
        raise ValueError("review sensitive worker metadata")
    return data


def ingest(
    source,
    guard_log=None,
    reference=False,
    load_study=False,
    chat=False,
    pc_load=False,
    engine=False,
    memory=False,
):
    folder = ROOT / "raw"
    validator = check_run
    if memory:
        from memory_control import BEFORE, CHECK

        if any((reference, load_study, chat, pc_load, engine, guard_log)) or source.name not in {
            BEFORE,
            CHECK,
        }:
            raise ValueError("unexpected Windows memory control")
        folder = folder / "memory-control"
    if reference or load_study:
        from score_reference import RAW, validate

        validator = partial(validate, load_study=load_study)
        folder = ROOT / "raw/load-study" if load_study else RAW
    if engine:
        if reference or load_study or chat or pc_load:
            raise ValueError("mixed controls")
        folder = ROOT / "raw/engine-control"
        validator = partial(check_run, engine=True)
    if pc_load:
        if reference or load_study or chat:
            raise ValueError("mixed controls")
        folder = ROOT / "raw/pc-load"
        validator = partial(check_run, pc_load=True)
    if chat:
        if load_study:
            raise ValueError("cannot mix load and prompt studies")
        folder = ROOT / "raw/chat-control"
        validator = partial(validate if reference else check_run, chat=True)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / source.name
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp) / source.name
        stage.mkdir()
        for name in ["worker.log", "prompts.json", "trace.jsonl", "run.json"]:
            data = (source / name).read_text(encoding="utf-8-sig")
            if name == "worker.log":
                data = scrub_log(data)
            (stage / name).write_text(data, encoding="utf-8", newline="\n")
        if guard_log:
            from guard_log import extract

            (stage / "guard.log").write_text(
                extract(guard_log, source.name), encoding="utf-8", newline="\n"
            )
        pts, _ = validator(stage)
        print(source.name, [round(p["decode_tps"], 3) for p in pts])
        stage.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--guard-log", type=Path, help="required Lunar Lake controller output")
    parser.add_argument("--reference", action="store_true", help="validate as a CUDA capture")
    parser.add_argument(
        "--load-study", action="store_true", help="validate separate 8 to 64 stream CUDA captures"
    )
    parser.add_argument("--chat-control", action="store_true", help="Qwen3 14B prompt sensitivity")
    parser.add_argument(
        "--pc-load",
        action="store_true",
        help="Panther Lake Machine 1 (Ubuntu) at 8 to 64 concurrent requests",
    )
    parser.add_argument("--engine-control", action="store_true", help="streamed versus direct OpenVINO")
    parser.add_argument("--memory-control", action="store_true", help="supplementary Windows sweep")
    args = parser.parse_args()
    if sum([bool(args.guard_log), args.reference, args.load_study, args.pc_load, args.engine_control]) > 1:
        parser.error("use one measurement track")
    for source in args.sources:
        ingest(
            source,
            args.guard_log,
            args.reference,
            args.load_study,
            args.chat_control,
            args.pc_load,
            args.engine_control,
            args.memory_control,
        )
