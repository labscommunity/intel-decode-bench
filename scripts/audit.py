"""Audit every reported rate and count with exact arithmetic, without importing benchmark code."""

import csv
import json
import math
from bisect import bisect_right
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "derived"


def check(ok, label):
    if not ok:
        raise ValueError(label)


def rows(name):
    with (DERIVED / (name + ".csv")).open(newline="", encoding="utf-8") as src:
        yield from csv.DictReader(src)


def agree(score, value):
    check(math.isclose(float(score), float(value), rel_tol=1e-12), f"{score} disagrees with {value}")


def audit_fixed(row, scores, target):
    """Independent check via ordered allocations that use exactly the available demand."""
    n = int(row["streams"])
    speed = {c: scores[row["pc_run"], c][2] for c in (1, 2, 4, 8)}
    available = {0: Fraction(0)}
    candidates = {}
    for size in range(1, n + 1):
        updated = {}
        for previous, value in available.items():
            for c, rate in speed.items():
                used = previous + c
                if used <= n:
                    updated[used] = max(updated.get(used, 0), value + rate)
        available = updated
        if n in available:
            candidates[size] = available[n]
    feasible = next((count for count, total in candidates.items() if total >= target), None)
    check(row["fixed_demand_pcs"] == ("" if feasible is None else str(feasible)), "fixed request count")
    expected = candidates[feasible] if feasible is not None else max(candidates.values())
    allocation = list(map(int, row["fixed_allocation"].split("+")))
    check(sum(allocation) == n and sum(speed[c] for c in allocation) == expected, "fixed allocation")
    check(not feasible or len(allocation) == feasible, "fixed allocation length")
    agree(expected, row["fixed_demand_tps"])


def audit_wide(scores):
    """Recompute GPU queues vs eight-stream PCs and all possible fixed-demand splits."""
    if not (DERIVED / "load-scenarios.csv").exists():
        return 0
    physical = {(p["device"], p["key"]): p["run"] for p in rows("summary")}
    accelerator = {(r["gpu"], r["key"]): r["run"] for r in rows("load-study")}
    seen = set()
    for row in rows("load-scenarios"):
        n = int(row["gpu_streams"])
        check(n in (8, 16, 32, 64) and row["streams_per_pc"] == "8", "higher-load request levels")
        model = row["key"]
        host = physical[row["pc"], model]
        ref = accelerator[row["gpu"], model]
        key = host, ref, n
        check(key not in seen, "duplicated higher-load projection")
        seen.add(key)
        pc = scores[host, 8]
        gpu = scores[ref, n]
        agree(pc[2], row["pc_tps"])
        agree(gpu[2], row["gpu_tps"])
        for col, i in (("low", 0), ("hypothetical_pcs", 2), ("high", 4)):
            check(math.ceil(gpu[i] / pc[4 - i]) == int(row[col]), "higher-load estimate")
        check(int(row["total_pc_requests"]) == 8 * int(row["hypothetical_pcs"]), "higher-load demand")
        # Each new replica may carry any one of the measured loads.
        best = [Fraction(0)]
        for requests in range(1, n + 1):
            best.append(max(best[requests - c] + scores[host, c][2] for c in (1, 2, 4, 8) if c <= requests))
        agree(best[n], row["fixed_best_tps"])
        check(str(best[n] >= gpu[2]) == row["fixed_can_match"], "fixed reachability")
        replicas = int(row["fixed_best_pcs"])
        per_pc = int(row["fixed_best_streams_per_pc"])
        check(replicas * per_pc == n == int(row["fixed_total_requests"]), "fixed demand")
        check(scores[host, per_pc][2] * replicas == best[n], "fixed split")
    expected = {
        (pc, ref, n)
        for (_, p), pc in physical.items()
        for (_, g), ref in accelerator.items()
        if p == g
        for n in (8, 16, 32, 64)
    }
    check(seen == expected, "missing higher-load projections")
    return len(seen)


def audit():
    scores = defaultdict(list)
    captured = {}
    for trace in (ROOT / "raw").rglob("trace.jsonl"):
        if {"excluded", "pilots"} & set(trace.relative_to(ROOT / "raw").parts):
            continue
        paired = trace.parent.parent.name == "pairs"
        name = ("pairs/" if paired else "") + trace.parent.name
        check(name not in captured, "duplicate run " + name)
        requests = 0
        for line in trace.read_text(encoding="utf-8").splitlines():
            trial = json.loads(line)
            times = [s["token_us"] for s in trial["streams"]]
            left = max(t[0] for t in times)
            right = min(t[-1] for t in times)
            check(left < right, name + " empty overlap")
            counts = [bisect_right(t, right) - bisect_right(t, left) for t in times]
            check(counts == trial["counts"], name + " token intersection")
            rate = Fraction(1_000_000 * sum(counts), right - left)
            agree(rate, trial["decode_tps"])
            if trial["rep"] < 0:
                continue
            check(all(len(t) == 256 for t in times) and min(counts) >= 179, name + " invalid stream")
            scores[name, len(times)].append(rate)
            requests += len(times)
        captured[name] = requests
    inventory = {r["run"]: int(r["timed_requests"]) for r in rows("volume")}
    check(captured == inventory, "timed inventory mismatch")
    for values in scores.values():
        check(len(values) == 5, "incomplete sweep")
        values.sort()
    seen = set()
    for source in [
        "summary",
        "reference",
        "load-study",
        "load-pcs",
        "paired",
        "engine-control",
        "chat-control",
    ]:
        if not (DERIVED / (source + ".csv")).exists():
            continue
        for row in rows(source):
            if source == "paired":
                k = ("pairs/" + row["key"], int(row["total_concurrency"]))
                val = row["paired_tps"]
                n = int(row["per_pc"])
                check(2 * n == k[1], "paired load")
                expected = Fraction(0)
                for device in ("alpha", "beta"):
                    alone = scores[device + "-" + row["key"], n][2]
                    agree(alone, row["isolated_" + device])
                    expected += alone
                agree(expected, row["projected"])
                agree(scores[k][2] / expected, row["ratio"])
            else:
                k = (row.get("run") or row["direct_run"], int(row["concurrency"]))
                val = row.get("decode_tps") or row.get("direct_tps") or row["chat_decode_tps"]
            check(k not in seen, "duplicate exported median")
            seen.add(k)
            agree(scores[k][2], val)
            if "max_tps" in row:
                agree(scores[k][0], row["min_tps"])
                agree(scores[k][4], row["max_tps"])
    if (DERIVED / "memory-control.csv").exists():
        for row in rows("memory-control"):
            c = int(row["concurrency"])
            old, new = ((row["run_" + suffix], c) for suffix in ("57", "85"))
            control, primary = (old, new) if row["key"] == "qwen35" else (new, old)
            check(control not in seen and primary in seen, "memory control entered primary matrix")
            seen.add(control)
            for suffix, key in (("57", old), ("85", new)):
                for i, field in ((0, "min_tps_"), (2, "tps_"), (4, "max_tps_")):
                    agree(scores[key][i], row[field + suffix])
            agree(scores[new][2] / scores[old][2], row["speedup"])
    check(set(scores) == seen, "missing rate in exported tables")
    comparisons = 0
    for source in ["capacity", "load-matched", "engine-capacity", "chat-capacity"]:
        if not (DERIVED / (source + ".csv")).exists():
            continue
        for row in rows(source):
            n = int(row["streams"])
            gpu = scores[row["reference_run"], n]
            pc = scores[row["pc_run"], n]
            agree(gpu[2], row["reference_tps"])
            agree(pc[2], row["pc_tps"])
            agree(gpu[2] / pc[2], row["raw_ratio"])
            ideal = int(row["replicas"]) * pc[2]
            agree(ideal, row["ideal_fleet_tps"])
            agree(gpu[2] / ideal, row["required_fraction"])
            for column, i in [("low", 0), ("replicas", 2), ("high", 4)]:
                check(math.ceil(gpu[i] / pc[4 - i]) == int(row[column]), source + " " + column)
            check(int(row["total_requests"]) == n * int(row["replicas"]), source + " demand")
            if "fixed_demand_pcs" in row:
                audit_fixed(row, scores, gpu[2])
            comparisons += 1
    wide = audit_wide(scores)
    print(f"Checked {wide} larger GPU queue scenarios against every measured load split.")
    print(
        f"Exact arithmetic verified {len(seen)} medians, {comparisons} comparisons and {sum(captured.values()):,} timed requests."
    )


if __name__ == "__main__":
    audit()
