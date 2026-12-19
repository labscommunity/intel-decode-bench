"""Assemble the primary matrix and the separate follow-up experiments from evidence."""

from dataclasses import dataclass
import json
import statistics
from itertools import pairwise
from collections import defaultdict

import analyze
import engine_control
import load_study
import memory_control
import pair
import prompt_study
import score_reference


@dataclass
class Results:
    pcs: list
    references: list
    estimates: list
    paired: list
    large_gpu: list
    fixed_eight: list
    large_pc: list
    large_counts: list
    chat: list
    chat_changes: list
    chat_counts: list
    direct: list
    direct_changes: list
    direct_counts: list
    windows_controls: list
    memory_changes: list

    @property
    def primary(self):
        return self.pcs + self.references

    @property
    def single_device(self):
        return self.primary + self.large_gpu + self.large_pc + self.chat + self.direct


def volume(study):
    runs = defaultdict(list)
    for track, collection in [
        ("primary_pc", study.pcs),
        ("primary_gpu", study.references),
        ("higher_load_gpu", study.large_gpu),
        ("higher_load_pc", study.large_pc),
        ("chat_control", study.chat),
        ("direct_control", study.direct),
        ("memory_control_57", [p for p in study.windows_controls if p["key"] == "qwen35"]),
        ("memory_control_85", [p for p in study.windows_controls if p["key"] == "qwen30"]),
        ("two_pcs", study.paired),
    ]:
        for point in collection:
            run = point.get("run", "pairs/" + point["key"])
            runs[(track, run)].append(point)
    table = []
    for (track, run), rows in sorted(runs.items()):
        requests = sum(p["requests"] for p in rows)
        generated = sum(p["generated_tokens"] for p in rows)
        analyze.require(generated == requests * analyze.OUTPUT, "wrong output count")
        analyze.require(len(rows) == 4 and all(p["repeats"] == 5 for p in rows), "wrong sweep size")
        table.append(
            dict(
                track=track,
                run=run,
                key=rows[0]["key"],
                device=rows[0].get("device", "alpha+beta"),
                timed_cohorts=sum(p["repeats"] for p in rows),
                timed_requests=requests,
                input_tokens=analyze.PREFILL * requests,
                generated_tokens=generated,
            )
        )
    analyze.csv_write(analyze.ROOT / "derived/volume.csv", table)


def token_gaps(points):
    """Describe every consecutive pair in a primary response, including staggered edges."""
    rows = []
    for anchor in points:
        if anchor["concurrency"] != 1:
            continue
        base = analyze.ROOT / "raw"
        if anchor["runtime"] == "vllm":
            base = base / "reference"
        trace = base / anchor["run"] / "trace.jsonl"
        groups = defaultdict(list)
        for row in map(json.loads, trace.read_text(encoding="utf-8").splitlines()):
            if row["rep"] < 0:
                continue
            for stream in row["streams"]:
                groups[row["c"]].extend((b - a) / 1000 for a, b in pairwise(stream["token_us"]))
        for count in analyze.GRID:
            gaps = groups[count]
            analyze.require(
                len(gaps) == count * (analyze.OUTPUT - 1) * analyze.REPEATS and min(gaps) > 0, "gap count"
            )
            p = statistics.quantiles(gaps, n=100, method="inclusive")
            rows.append(
                dict(
                    device=anchor["device"],
                    key=anchor["key"],
                    run=anchor["run"],
                    runtime=anchor["runtime"],
                    concurrency=count,
                    intervals=len(gaps),
                    min_ms=min(gaps),
                    p05_ms=p[4],
                    median_ms=statistics.median(gaps),
                    p95_ms=p[94],
                    p99_ms=p[98],
                    max_ms=max(gaps),
                )
            )
    analyze.csv_write(analyze.ROOT / "derived/token-gaps.csv", rows)


def collect_study():
    pcs, trials = analyze.collect()
    analyze.save(pcs, trials)
    refs, ref_trials, estimates = score_reference.score(pcs)
    paired = pair.scores(pcs)
    large_gpu, fixed_eight = load_study.score_load(pcs, refs)
    large_pc, large_counts = load_study.score_pc_load(pcs, large_gpu)
    direct, direct_changes, direct_counts = engine_control.engine_study(pcs, refs, ref_trials)
    chat, chat_changes, chat_counts = prompt_study.study(pcs, refs)
    original, memory_changes = memory_control.compare(pcs)
    study = Results(
        pcs=pcs,
        references=refs,
        estimates=estimates,
        paired=paired,
        large_gpu=large_gpu,
        fixed_eight=fixed_eight,
        large_pc=large_pc,
        large_counts=large_counts,
        chat=chat,
        chat_changes=chat_changes,
        chat_counts=chat_counts,
        direct=direct,
        direct_changes=direct_changes,
        direct_counts=direct_counts,
        windows_controls=original,
        memory_changes=memory_changes,
    )
    volume(study)
    token_gaps(study.primary)
    return study
