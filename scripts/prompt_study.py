"""Measure the sensitivity of Qwen3 14B to the one-turn chat template."""

import json
import re
import statistics

from analyze import HW, ROOT, check_run, csv_write, machine_name, require
from score_reference import matched, validate


def check_output(path):
    texts = [
        s["output"]
        for row in map(json.loads, path.read_text().splitlines())
        if row["rep"] >= 0
        for s in row["streams"]
    ]
    distinct = [len(set(re.findall("[a-z]+", s.lower()))) for s in texts]
    return dict(
        run=path.parent.name,
        requests=len(texts),
        distinct_outputs=len(set(texts)),
        no_latin_words=distinct.count(0),
        median_distinct_latin_words=statistics.median(distinct),
        median_characters=statistics.median(len(s) for s in texts),
    )


def study(pcs, refs):
    profile = []
    for folder in ("", "reference", "chat-control", "load-study", "pc-load", "engine-control", "pairs"):
        for trace in sorted((ROOT / "raw" / folder).glob("*/trace.jsonl")):
            device = (
                "alpha+beta"
                if folder == "pairs"
                else json.loads(trace.with_name("run.json").read_text())["device"]
            )
            profile.append(
                dict(machine=machine_name(device), track=folder or "intel", **check_output(trace))
            )
    csv_write(ROOT / "derived/output-checks.csv", profile)
    samples = []
    cohorts = []
    normalized = []
    seen = set()
    for path in sorted((ROOT / "raw/chat-control").glob("*/run.json")):
        dev = json.loads(path.read_text())["device"]
        require(dev not in seen, "duplicate prompt control")
        seen.add(dev)
        if dev in HW:
            group, trials = check_run(path.parent, chat=True)
        else:
            group, trials = validate(path.parent, chat=True)
        for point in group:
            (base,) = [
                p
                for p in pcs + refs
                if p["device"] == dev and p["key"] == "qwen14" and p["concurrency"] == point["concurrency"]
            ]
            require(
                base["revision"] == point["revision"]
                and base["runtime"] == point["runtime"]
                and base["input_ids_sha256"] != point["input_ids_sha256"],
                "control identity",
            )
            point["chat_control"] = True
            normalized.append(
                dict(
                    device=dev,
                    concurrency=point["concurrency"],
                    run=point["run"],
                    base_run=base["run"],
                    base_decode_tps=base["decode_tps"],
                    chat_decode_tps=point["decode_tps"],
                    chat_min_tps=point["min_tps"],
                    chat_max_tps=point["max_tps"],
                    change_pct=100 * (point["decode_tps"] / base["decode_tps"] - 1),
                    chat_input_ids_sha256=point["input_ids_sha256"],
                    input_tokens=point["input_tokens"],
                    output_tokens=point["output_tokens"],
                    repeats=point["repeats"],
                    requests=point["requests"],
                    generated_tokens=point["generated_tokens"],
                )
            )
        samples += group
        cohorts.extend(
            {
                k: r[k]
                for k in (
                    "device",
                    "run",
                    "utc",
                    "concurrency",
                    "repeat",
                    "warmup",
                    "decode_tps",
                    "wall_tps",
                    "ttft_median_ms",
                    "shared_tokens",
                    "shared_seconds",
                )
            }
            for r in trials
        )
    pairs = matched(
        [x for x in samples if x["device"] in HW], [x for x in samples if x["device"] not in HW], cohorts
    )
    for name, rows in [("chat-control", normalized), ("chat-cohorts", cohorts), ("chat-capacity", pairs)]:
        file = ROOT / "derived" / (name + ".csv")
        if rows:
            csv_write(file, rows)
        else:
            require(not file.exists(), "stale prompt controls")
    return samples, normalized, pairs
