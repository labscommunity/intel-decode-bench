"""Recompute every cohort and publication point from original events, fail closed on mismatches."""

import csv
import hashlib
import json
import math
import re
import statistics as stats
from collections import defaultdict
from datetime import datetime, timedelta

from guard_log import check as check_guard
from measure import LOAD_CACHE, LOAD_GRID, LOAD_WARM, OUTPUT, PREFILL, metrics, text
from stage import ENGINE, MODELS, ROOT

from workloads import read as workload

HW = json.loads((ROOT / "config/hardware.json").read_text())
GPU_LABELS = {
    key: hw["gpu"] for key, hw in json.loads((ROOT / "config/reference-hardware.json").read_text()).items()
}
GRID = (1, 2, 4, 8)
REPEATS = 5


def machine_name(device):
    """Keep raw recording keys stable and give readers a machine name and OS."""
    if device in GPU_LABELS:
        return GPU_LABELS[device]
    return " + ".join(f"{HW[k]['label']} ({HW[k]['os_label']})" for k in device.split("+"))


def require(test, what):
    if not test:
        raise ValueError(what)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate_cohort(row, model, grid=GRID, warm=32, assignment=None):
    c = row["c"]
    rep = row["rep"]
    n = warm if rep == -1 else OUTPUT
    require(c in grid and -1 <= rep < REPEATS and row["cap"] == n, "unexpected cohort")
    require(not row.get("error") and row["model"] == model, "error or unexpected server")
    streams = row["streams"]
    if assignment is None:
        assignment = [(j + max(0, rep)) % max(grid) for j in range(c)]
    require(
        type(c) is int
        and type(rep) is int
        and len(streams) == c
        and [s["i"] for s in streams] == assignment,
        "request assignment",
    )
    for s in streams:
        times = s["token_us"]
        u = s["usage"]
        require(
            len(times) == u["completion_tokens"] == n
            and u["prompt_tokens"] == PREFILL
            and u["total_tokens"] == PREFILL + n,
            "token count or input length",
        )
        require(s["finish"] == "length" and s["output"].strip(), "completion termination")
        require(digest(s["output"].encode()) == s["output_sha256"], "completion hash")
        require(all(type(t) is int for t in times), "integer token timestamps")
        require(
            0 <= s["start_us"] < times[0] < times[-1] <= s["end_us"]
            and all(a < b for a, b in zip(times, times[1:])),
            "nonmonotonic time",
        )
    m = metrics(streams)
    require(m["counts"] == row["counts"] and min(m["counts"]) >= 0.7 * (n - 1), "insufficient overlap")
    for k in ["decode_tps", "wall_tps", "start_us", "end_us"]:
        require(math.isclose(m[k], row[k], rel_tol=1e-8) and m[k] > 0, "metric " + k)
    require(m["ttft_ms"] == row["ttft_ms"], "TTFT")
    return m


def check_run(path, chat=False, pc_load=False, engine=False):
    info = json.loads((path / "run.json").read_text())
    key = info["model_key"]
    require(info.get("chat_control", False) == chat and (not chat or key == "qwen14"), "wrong prompt study")
    model = MODELS[key]
    dev = info["device"]
    require(dev in HW, "unknown hardware")
    expected_platform = {"alpha": "Linux", "beta": "Windows", "lunar": "Windows"}[dev]
    require(expected_platform in info["os"], "PC operating system")
    require(path.name.startswith(dev + "-" + key), "run identifier mismatch")
    require(info.get("load_study", False) == pc_load, "wrong PC load track")
    if engine:
        require(
            dev in ("alpha", "beta")
            and not chat
            and not pc_load
            and key == "qwen30"
            and info["engine"] == "OpenVINO GenAI"
            and path.name.endswith("-engine"),
            "unexpected engine control",
        )
    if pc_load:
        require(
            dev == "alpha"
            and key in LOAD_CACHE
            and not chat
            and info["engine"].startswith("cascadia ")
            and info["api_max_concurrent"] == 64,
            "unexpected PC load conditions",
        )
    grid = LOAD_GRID if pc_load else GRID
    warm = LOAD_WARM if pc_load else 32
    window = None
    if dev == "lunar":
        window = check_guard((path / "guard.log").read_text(), path.name)
        require(window[1] <= datetime.fromisoformat(info["utc"]) <= window[2], "worker outside idle window")
    require(
        info["revision"] == model["revision"]
        and info["files"] == {k: s.get("sha256", s.get("git")) for k, s in model["files"].items()},
        "IR identity",
    )
    if info["engine"] == "OpenVINO GenAI":
        runtime = "openvino-genai"
        require(engine or key in ("qwen27", "qwen35", "gemma12"), "unexpected direct model")
        require(info["gpu"] == HW[dev]["openvino_device_name"], "native GPU identity")
        require(
            info["device_type"] == "GPU"
            and info["version"] == "2026.4.1.0-3408-ab01d1771e4"
            and info["core"].startswith("2026.4.1-"),
            "native runtime version",
        )
        cache = 0 if key in ("qwen27", "gemma12") else 1
        if key == "gemma12" and dev in ("lunar", "beta"):
            cache = 3
        require(
            info["settings"]
            == dict(
                cache_size=cache,
                max_num_batched_tokens=1024,
                max_num_seqs=16,
                enable_prefix_caching=False,
                do_sample=False,
                apply_chat_template=False,
            ),
            "native settings",
        )
        log = (path / "worker.log").read_text(errors="replace")
        require(
            "ContinuousBatchingPipeline on GPU" in log and "complete " + path.name in log,
            "native run incomplete",
        )
    else:
        runtime = "cascadia"
        require(key in ("qwen30", "qwen14", "oss20"), "unexpected Cascadia model")
        require(info["engine"] == "cascadia " + ENGINE["tag"][1:], "engine version")
        release = ENGINE["releases"]["linux" if "Ubuntu" in HW[dev]["os"] else "windows"]
        require(
            info["archive_sha256"] == release["sha256"] and info["exe_sha256"] == release["exe_sha256"],
            "release checksum",
        )
        flags = info["flags"]
        for name, value in {
            "--engine": "ov-genai",
            "--device": "GPU",
            "--cb-max-num-seqs": "64" if pc_load else "16",
            "--cb-max-batched-tokens": "4096" if pc_load else "1024",
            "--cb-prefix-caching": "false",
            "--cb-cache-size": str(LOAD_CACHE[key]) if pc_load else "1",
            "--total": "1",
            "--rank": "0",
        }.items():
            require(flags.count(name) == 1 and flags[flags.index(name) + 1] == value, name)
        require(
            "--cb" in flags and "--prompt-lookup" not in flags and "--draft-model" not in flags,
            "engine flags",
        )
        log = (path / "worker.log").read_text(errors="replace")
        require(
            "ContinuousBatchingPipeline on GPU" in log and "continuous-batching warmup ok" in log,
            "no GPU start record",
        )
        complete = [int(x) for x in re.findall(r"cb task done [^\n]+?\btokens=(\d+)\b", log)]
        require(
            complete.count(OUTPUT) == REPEATS * sum(grid) and complete.count(warm) == sum(grid),
            "worker task count",
        )
    return summarize(
        path, info, runtime, model["repo"].split("/")[1], window, grid=grid, warm=warm, chat=chat
    )


def validate_timeline(rows, info, window=None):
    """UTC labels are for ordering. Only the same clock may define a decode duration."""
    stamps = [datetime.fromisoformat(r["utc"]) for r in rows]
    require(
        stamps == sorted(stamps) and stamps[0] >= datetime.fromisoformat(info["utc"]), "cohort chronology"
    )
    # UTC stamps are stored with 1 s resolution. Token timing uses monotonic microseconds.
    for i, row in enumerate(rows):
        finish = stamps[i] + timedelta(microseconds=max(st["end_us"] for st in row["streams"]))
        if i + 1 < len(rows):
            require(
                finish <= stamps[i + 1] + timedelta(seconds=1),
                "cohort duration inconsistent with next start",
            )
        elif window is not None:
            require(finish <= window[2] + timedelta(seconds=1), "cohort outside idle window")


def summarize(path, info, runtime, model_id, window=None, grid=GRID, warm=32, chat=False):
    key = info["model_key"]
    dev = info["device"]
    model = MODELS[key]
    prompts = json.loads((path / "prompts.json").read_text(encoding="utf-8"))
    require(len(set(prompts)) == len(prompts) == max(GRID), "prompts")
    for j, prompt in enumerate(prompts):
        require(
            any(text(j, n, "qwen14-chat" if chat else key) == prompt for n in range(361)),
            "unexpected prompt",
        )
    packet = workload(key, chat)
    require(prompts == packet["prompts"], "prompt replay mismatch")
    rows = [json.loads(line) for line in (path / "trace.jsonl").read_text().splitlines()]
    expected = [(r, c) for r in range(-1, REPEATS) for c in (grid if r == -1 or r % 2 == 0 else grid[::-1])]
    require([(r["rep"], r["c"]) for r in rows] == expected, "incomplete or duplicate cohort")
    validate_timeline(rows, info, window)
    series = defaultdict(list)
    cohorts = []
    base = dict(
        device=dev,
        machine=machine_name(dev),
        key=key,
        runtime=runtime,
        model=model["name"],
        source=model["source"],
        source_revision=packet["source_revision"],
        artifact_repo=info["source"] if runtime == "vllm" else model["repo"],
        revision=info["revision"],
        weights=info["weights"] if runtime == "vllm" else "OpenVINO INT4",
        prompt_sha256=packet["prompt_sha256"],
        input_ids_sha256=packet["input_ids_sha256"],
        run=path.name,
    )
    for row in rows:
        assignment = [(j + max(0, row["rep"])) % len(prompts) for j in range(row["c"])]
        m = validate_cohort(row, model_id, grid=grid, warm=warm, assignment=assignment)
        if runtime in ("openvino-genai", "vllm"):
            for st in row["streams"]:
                if runtime == "vllm":
                    require(
                        st["prompt_token_ids"] == packet["input_ids"][st["i"]], "reference token replay"
                    )
                    require(row.get("post_cohort", {}).get("memory.used"), "reference GPU telemetry")
                require(
                    len(st["token_ids"]) == row["cap"]
                    and all(isinstance(i, int) and i >= 0 for i in st["token_ids"]),
                    "native IDs",
                )
        cohorts.append(
            dict(
                **base,
                utc=row["utc"],
                concurrency=row["c"],
                repeat=row["rep"],
                warmup=row["rep"] == -1,
                decode_tps=m["decode_tps"],
                wall_tps=m["wall_tps"],
                ttft_median_ms=stats.median(m["ttft_ms"]),
                shared_tokens=sum(m["counts"]),
                shared_seconds=(m["end_us"] - m["start_us"]) / 1e6,
            )
        )
        if row["rep"] >= 0:
            series[row["c"]].append(m)
    points = []
    for c, group in series.items():
        rates = [m["decode_tps"] for m in group]
        ttfts = [t for m in group for t in m["ttft_ms"]]
        points.append(
            dict(
                **base,
                date=rows[len(grid)]["utc"][:10],
                concurrency=c,
                repeats=len(rates),
                input_tokens=PREFILL,
                output_tokens=OUTPUT,
                decode_tps=stats.median(rates),
                min_tps=min(rates),
                max_tps=max(rates),
                cv_pct=100 * stats.stdev(rates) / stats.mean(rates),
                per_stream_share=stats.median(rates) / c,
                wall_tps=stats.median(m["wall_tps"] for m in group),
                median_ttft_ms=stats.median(ttfts),
                p95_ttft_ms=sorted(ttfts)[math.ceil(0.95 * len(ttfts)) - 1],
                requests=len(rates) * c,
                generated_tokens=len(rates) * c * OUTPUT,
            )
        )
    return points, cohorts


def csv_write(file, rows, *, device=None):
    # Add a readable first column to exports without changing any join keys.
    if device or "device" in rows[0] or "pc" in rows[0]:
        rows = [{"machine": machine_name(device or row.get("device") or row["pc"]), **row} for row in rows]
    with file.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def collect():
    points = []
    cohorts = []
    seen = set()
    prompts = {}
    for path in sorted((ROOT / "raw").glob("*/run.json")):
        p, c = check_run(path.parent)
        print(
            "verified", path.parent.name, " ".join(f"{x['concurrency']}={x['decode_tps']:.2f}" for x in p)
        )
        for pt in p:
            ident = (pt["device"], pt["key"], pt["concurrency"])
            require(ident not in seen, "multiple primary runs for point")
            seen.add(ident)
            require(
                prompts.setdefault(pt["key"], pt["prompt_sha256"]) == pt["prompt_sha256"],
                "prompt mismatch across hosts",
            )
        points += p
        cohorts += c
    require(points, "no complete runs")
    return points, cohorts


def save(points, cohorts):
    directory = ROOT / "derived"
    directory.mkdir(exist_ok=True)
    csv_write(directory / "cohorts.csv", cohorts)
    csv_write(directory / "summary.csv", points)
    (directory / "summary.json").write_text(
        json.dumps(points, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        sum(x["requests"] for x in points),
        "timed requests,",
        sum(x["generated_tokens"] for x in points),
        "generated tokens",
    )


if __name__ == "__main__":
    save(*collect())
