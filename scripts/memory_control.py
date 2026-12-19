"""Compare the two Windows memory settings on the 35B workload and a smaller Cascadia control."""

import hashlib
import json
from collections import Counter, defaultdict
from itertools import pairwise
from datetime import datetime
from statistics import median

from analyze import GRID, OUTPUT, REPEATS, ROOT, check_run, csv_write, require

REFERENCE = "beta-qwen30"
CHECK = "beta-qwen30-commit85"
BEFORE = "beta-qwen35-ov"
AFTER = "beta-qwen35-ov-commit85"


def validate_settings(before, after):
    permitted = {"utc", "memory_before_mib"}
    if before["model_key"] == "qwen30":
        # The earlier launcher captured the long OS label and used forward slashes.
        def normalize(info):
            require("Windows" in info["os"] and "26300" in info["os"], "unexpected Windows build")
            return {
                **info,
                "os": "Windows 11 build 26300",
                "flags": [flag.replace(chr(92), "/") for flag in info["flags"]],
            }

        permitted.add("remarks")
        before, after = normalize(before), normalize(after)
    require(
        {k: v for k, v in before.items() if k not in permitted}
        == {k: v for k, v in after.items() if k not in permitted},
        "changed model, runtime, host or scheduler in memory study",
    )
    require(before["utc"] < after["utc"], "memory study time order")


def intervals(path):
    elapsed = defaultdict(list)
    outputs = {}
    for row in map(json.loads, (path / "trace.jsonl").read_text().splitlines()):
        if row["rep"] < 0:
            continue
        for s in row["streams"]:
            elapsed[row["c"]].extend((b - a) / 1000 for a, b in pairwise(s["token_us"]))
            outputs[row["c"], row["rep"], s["i"]] = (s["output_sha256"], s.get("token_ids"))
    return elapsed, outputs


def compare(pcs):
    base = ROOT / "raw"
    old = base / "memory-control" / BEFORE
    new = base / AFTER
    if not (old.is_dir() or new.is_dir()):
        return [], []
    require(old.is_dir() and new.is_dir(), "missing Windows memory condition")
    prior, _ = check_run(old)
    following = [p for p in pcs if p["run"] == AFTER]
    require([p["concurrency"] for p in following] == list(GRID), "incomplete 85% sweep")
    meta = [json.loads((p / "run.json").read_text()) for p in (old, new)]
    validate_settings(*meta)
    prompts = (new / "prompts.json").read_bytes()
    require((old / "prompts.json").read_bytes() == prompts, "memory control prompts")
    expected = hashlib.sha256(json.dumps(json.loads(prompts)).encode()).hexdigest()
    probes = [json.loads((base / "telemetry" / f"beta-commit{pct}.json").read_text()) for pct in (57, 85)]
    change = json.loads((base / "telemetry/beta-commit-change.json").read_text())
    require(change["before"] == 57 and change["after"] == 85, "memory change record")
    require(probes[0]["driver"] == probes[1]["driver"] == change["driver"], "driver changed between probes")
    require(
        datetime.fromisoformat(change["boot_before_utc"])
        < datetime.fromisoformat(meta[0]["utc"])
        < datetime.fromisoformat(probes[0]["samples"][0]["utc"])
        < datetime.fromisoformat(probes[0]["samples"][-1]["utc"])
        < datetime.fromisoformat(change["boot_after_utc"])
        < datetime.fromisoformat(probes[1]["samples"][0]["utc"])
        < datetime.fromisoformat(probes[1]["samples"][-1]["utc"])
        < datetime.fromisoformat(meta[1]["utc"]),
        "Windows run and reboot chronology",
    )
    for pct, item, run in zip((57, 85), probes, meta):
        require(
            item["setting_percent"] == pct and item["prompts_sha256"] == expected,
            "wrong Windows setting or probe prompts",
        )
        for x, y in [
            ("openvino", "core"),
            ("genai", "version"),
            ("revision", "revision"),
            ("device", "gpu"),
            ("os", "os"),
        ]:
            require(item[x] == run[y], "probe does not match sweep " + x)
        stages = item["samples"]
        require(
            [x["phase"] for x in stages] == ["idle", "loaded", "after_1", "after_8"],
            "incomplete budget probe",
        )
        require(
            all(x["budget_bytes"] > 0 and x["usage_bytes"] >= 0 for x in stages),
            "invalid GPU sample",
        )
    for pair in zip(probes[0]["samples"][2:], probes[1]["samples"][2:]):
        require(pair[0]["output_sha256"] == pair[1]["output_sha256"], "diagnostic output changed")
    rows = matched(old, new, prior, following)
    control = base / "memory-control" / CHECK
    extra = []
    if control.is_dir():
        original = base / REFERENCE
        first = [p for p in pcs if p["run"] == REFERENCE]
        extra, _ = check_run(control)
        validate_settings(*(json.loads((p / "run.json").read_text()) for p in (original, control)))
        require(
            datetime.fromisoformat(change["boot_before_utc"])
            < datetime.fromisoformat(json.loads((original / "run.json").read_text())["utc"])
            < datetime.fromisoformat(change["boot_after_utc"])
            < datetime.fromisoformat(json.loads((control / "run.json").read_text())["utc"]),
            "Cascadia sweep and reboot chronology",
        )
        rows.extend(matched(original, control, first, extra))
    csv_write(ROOT / "derived/memory-control.csv", rows)
    return prior + extra, rows


def matched(old, new, prior, following):
    require(
        [p["concurrency"] for p in prior] == [p["concurrency"] for p in following] == list(GRID),
        "missing paired memory conditions",
    )
    a, before = intervals(old)
    b, after = intervals(new)
    require(before.keys() == after.keys(), "paired memory control requests")
    same = Counter(c for (c, r, i), ids in before.items() if ids == after[c, r, i])
    rows = []
    for p, q in zip(prior, following):
        c = p["concurrency"]
        require(p["input_ids_sha256"] == q["input_ids_sha256"], "input ID change")
        require(len(a[c]) == len(b[c]) == (OUTPUT - 1) * REPEATS * c, "missing intervals")
        rows.append(
            dict(
                device="beta",
                key=p["key"],
                concurrency=c,
                run_57=old.name,
                run_85=new.name,
                requests_per_setting=p["requests"],
                identical_completions=same[c],
                tps_57=p["decode_tps"],
                tps_85=q["decode_tps"],
                speedup=q["decode_tps"] / p["decode_tps"],
                min_tps_57=p["min_tps"],
                max_tps_57=p["max_tps"],
                min_tps_85=q["min_tps"],
                max_tps_85=q["max_tps"],
                ttft_ms_57=p["median_ttft_ms"],
                ttft_ms_85=q["median_ttft_ms"],
                gap_count_per_setting=len(a[c]),
                min_gap_ms_57=min(a[c]),
                median_gap_ms_57=median(a[c]),
                max_gap_ms_57=max(a[c]),
                min_gap_ms_85=min(b[c]),
                median_gap_ms_85=median(b[c]),
                max_gap_ms_85=max(b[c]),
            )
        )
    return rows
