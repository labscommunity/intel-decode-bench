"""Validate the two-PC trial evidence and summarize separate historical series."""

from datetime import datetime
from hashlib import sha256
import json
import re
from statistics import mean, median

from analyze import ROOT, csv_write, machine_name, require
from measure import metrics
from pricing import PRICES
from shard_archive import ECG, INK, RUNS
from shard_extra import extra, read_packet
import shard_manifest
from stage import ENGINE, MODELS
from workloads import read

FOLDER = ROOT / "raw/sharding"
LAYERS = dict(gemma12=48, qwen14=40, oss20=24, qwen27=64, qwen30=48, qwen35=40, llama70=80)
MAIN = list(LAYERS)
CONTROLS = [k + "-local" for k in MAIN if k != "llama70"]
CHAT = ["qwen14-chat", "qwen14-chat-local"]
RUN_NAMES = MAIN + ["gemma12-relay"] + CONTROLS + CHAT
MACHINE = machine_name("alpha+beta")
REPEATS = 5
ECG_URL = f"https://github.com/labscommunity/cascadia-ecg-bench/tree/{ECG}"
INK_URL = f"https://github.com/labscommunity/cascadia-inkling-panther-lake-paper/tree/{INK}"


def check_sources():
    evidence = (FOLDER / "exports/verification.log").read_text().splitlines()
    original = [f"Verified {key} {len(m['files'])} files {m['revision']}" for key, m in MODELS.items()]
    additional = [f"{name} verified" for name in extra()["files"]]
    exporters = [
        "b88351ea5799ae42b4e5d5f9005a50b3023005b7256532dfd9ee553e2f5ade33  tools/qwen36_surgery/export_qwen36_moe.py",
        "7f756905f728a8a14eea60ffbb30aa1382de0068ec7d77081745583de7efab06  tools/gemma4_surgery/export_gemma4_text.py",
        "7b084bd7ca2cffb2492275e413ca221d6a658cd9f7ea283a958881446f0abeae  tools/gemma4_surgery/gemma12.py",
    ]
    require(sorted(evidence) == sorted(original + additional + exporters), "staging verification")
    require(extra()["files"]["openvino_model.bin"]["bytes"] > 32 * 1024**3, "70B weights fit test")
    sink = json.loads((FOLDER / "exports/oss-attention.json").read_bytes())
    require(
        sink["openvino"].split("-")[0] == ENGINE["openvino"]
        and sink["reference"] == "CPU FP32 original six-input SDPA"
        and sink["seed"] == 20261219
        and [(s["query"], s["keys"], s["window"]) for s in sink["checks"]]
        == [(8, 8, 8), (39, 150, 128), (1, 513, 513), (1, 768, 128)]
        and all(0 <= s["cpu_max_abs"] <= 2e-5 and 0 <= s["gpu_max_abs"] <= 0.01 for s in sink["checks"]),
        "GPT-OSS attention check",
    )


def check_rank(folder, rank, meta, expected, caps):
    log = (folder / f"rank{rank}.log").read_text()
    (marker,) = re.findall(r"^BENCH_STAGE (.+)$", log, re.M)
    stage = json.loads(marker)
    flags = stage["flags"]
    command = dict(zip(flags[1::2], flags[2::2], strict=True))
    version = ENGINE["releases"][["linux", "windows"][rank]]
    require(
        stage["rank"] == rank
        and stage["exe_sha256"] == version["exe_sha256"]
        and re.fullmatch("[0-9a-f]{64}", meta["log_sha256"][f"rank{rank}"])
        and flags[0] == "worker"
        and command["--device"] == "GPU"
        and command["--engine"] == meta["engine"]
        and command["--rank"] == str(rank)
        and command["--total"] == str(meta["stages"])
        and ("--next" in command) == (meta["stages"] == 2 and rank == 0)
        and (meta["stages"] != 1 or meta["engine"] != "qwen35" or command["--prefix-cache-gb"] == "0")
        and command["--model"] == meta["model"],
        "wrong stage configuration",
    )
    require(
        log.count("runner ready") == log.count("device=GPU") == log.count("BENCH_STOP") == 1
        and (f"BENCH_LINK {rank}" in log) == (meta["transport"] == "peer"),
        "stage not ready or link mismatch",
    )
    if rank == 0:
        require(
            [int(n) for n in re.findall(r"\bprompt_tokens=(\d+)", log)] == [expected] * len(caps)
            and log.count("warm_prefix=0") == len(caps)
            and [int(n) for n in re.findall(r"task done.*? tokens=(\d+)", log)] == caps,
            "invalid engine counts",
        )


def validate(folder):
    meta = json.loads((folder / "run.json").read_text())
    key = meta["key"]
    chat = folder.name in CHAT
    require(meta.get("chat", False) is chat and (not chat or key == "qwen14"), "chat workload")
    packet = read_packet() if key == "llama70" else read(key, chat=chat)
    hybrid = key in ("qwen27", "qwen35")
    engine = "qwen35" if hybrid else "ov-runtime"
    is_relay = folder.name == "gemma12-relay"
    local = folder.name in CONTROLS or folder.name == "qwen14-chat-local"
    machine = machine_name("alpha") if local else MACHINE
    nodes = 1 if local else 2
    tree = key if hybrid else key + "-one" if local else "gemma12-r2" if key == "gemma12" else key
    require(
        key in MAIN
        and folder.name
        == key + ("-chat" if chat else "") + ("-local" if local else "-relay" if is_relay else "")
        and meta["engine"] == engine
        and meta["transport"] == ("local" if local else "controller" if is_relay else "peer")
        and meta["stages"] == nodes
        and meta["model"] == tree
        and all(
            packet[k] == meta[k]
            for k in ("source_revision", "ir_revision", "input_ids_sha256", "prompt_sha256")
        ),
        "wrong split or source",
    )
    receipt = json.loads((folder / "stages.json").read_text())
    shard_manifest.verify(receipt, local=local)
    layers = receipt["source"]["layers"]
    groups = 2 if hybrid else nodes
    require(
        layers == [LAYERS[key] // groups] * groups and receipt["source"]["tree"] == meta["model"],
        "wrong shard size",
    )
    expected = 517 if hybrid else 512
    caps = [32] + [256] * REPEATS
    for rank in range(nodes):
        check_rank(folder, rank, meta, expected, caps)
    trials = []
    last = datetime.fromisoformat(meta["utc"])
    lines = (folder / "events.jsonl").read_text().splitlines()
    for rep, (line, cap) in enumerate(zip(lines, caps, strict=True), start=-1):
        r = json.loads(line)
        (s,) = r["streams"]
        finish = datetime.fromisoformat(r["utc"])
        usage = s["usage"]
        t = s["token_us"]
        require(
            finish > last
            and r["rep"] == rep
            and r["c"] == 1
            and s["i"] == max(rep, 0)
            and usage["prompt_tokens"] in (0, expected)
            and r["engine_prompt_tokens"] == expected
            and r["cap"] == len(t) == usage["completion_tokens"] == cap
            and usage["total_tokens"] == usage["prompt_tokens"] + cap
            and t == sorted(t)
            and all(type(ts) is int for ts in t)
            and 0 <= s["start_us"] < t[0] < t[-1] <= s["end_us"]
            and s["finish"] in ("length", "stop")
            and s["output"].strip()
            and s["output_sha256"] == sha256(s["output"].encode()).hexdigest()
            and all(r[k] == v for k, v in metrics([s]).items())
            and r["counts"] == [cap - 1],
            "invalid pipeline event",
        )
        last = finish
        if rep >= 0:
            trials.append(
                dict(
                    machine=machine,
                    run=folder.name,
                    key=key,
                    rep=rep,
                    utc=r["utc"],
                    transport=meta["transport"],
                    submitted_tokens=512,
                    engine_tokens=expected,
                    api_prompt_tokens=usage["prompt_tokens"],
                    output_tokens=cap,
                    first_us=t[0],
                    last_us=t[-1],
                    decode_tps=r["decode_tps"],
                    wall_tps=r["wall_tps"],
                    ttft_ms=r["ttft_ms"][0],
                )
            )
    name = extra()["name"] if key == "llama70" else MODELS[key]["name"]
    rates = [x["decode_tps"] for x in trials]
    summary = dict(
        machine=machine,
        run=folder.name,
        key=key,
        model=name,
        series="One PC" if local else "Relay control" if is_relay else "Lab",
        pcs=nodes,
        gb_per_pc=32,
        layer_split="+".join(map(str, layers)) if local else "/".join(map(str, layers)),
        streams=1,
        repeats=REPEATS,
        engine_prompt_tokens=str(expected),
        output_tokens=256,
        statistic="median",
        decode_tps=median(rates),
        min_tps=min(rates),
        max_tps=max(rates),
        layout_usd=nodes * PRICES["ptl_32gb_usd"],
        engine=engine,
        link="Local" if local else "Controller SSH relay" if is_relay else "Tailscale peer",
    )
    if chat:
        summary["series"] = "Chat control"
    return summary, trials


def previous():
    historical = []
    data = json.loads((FOLDER / "archive/ecg.json").read_text())
    require(data["commit"] == ECG and set(data["records"]) == set(RUNS), "ECG source version")
    for run, (folder, n, model, repeats) in RUNS.items():
        cfg = data["records"][run]
        large = model == "q35-122b"
        require(
            cfg["model"] == model
            and cfg["pcs"] == n
            and len(cfg["trials"]) == repeats
            and len(cfg["layers"]) == n
            and sum(cfg["layers"]) == (48 if large else 40)
            and cfg["path"] == f"results/{folder}/bench.jsonl",
            "ECG coverage",
        )
        rates = []
        for r in cfg["trials"]:
            estimated = 255 / (r["wall_s"] - r["ttft_s"])
            require(
                abs(estimated - r["decode_tok_s"]) < 0.001
                and r["prompt_tokens"] == 975
                and r["completion_tokens"] == 256,
                "ECG timing",
            )
            rates.append(r["decode_tok_s"])
        historical.append(
            dict(
                machine="Panther Lake · Windows",
                run=run,
                key="qwen122" if large else "qwen35",
                model="Qwen3.5 122B-A10B" if large else MODELS["qwen35"]["name"],
                series="ECG",
                pcs=n,
                gb_per_pc=32,
                layer_split="/".join(map(str, cfg["layers"])),
                streams=1,
                repeats=len(rates),
                engine_prompt_tokens="975",
                output_tokens=256,
                statistic="median via TTFT probe",
                decode_tps=median(rates),
                min_tps=min(rates),
                max_tps=max(rates),
                layout_usd=n * PRICES["ptl_32gb_usd"],
                engine={"three122": "2 ms keep-alive", "without122": "keep-alive off"}.get(run, "Qwen3.6"),
                link="2.5 GbE" if n > 1 else "Local",
            )
        )
    recorded = json.loads((FOLDER / "archive/inkling.json").read_text())
    require(
        recorded["commit"] == INK
        and recorded["pcs"] == 11
        and recorded["nominal_gb"] == 64
        and recorded["generated_per_request"] == 128
        and len(recorded["phases"]) == 6,
        "Inkling source version",
    )
    for c in [1, 8, 88]:
        phases = [p for p in recorded["phases"] if p["streams"] == c]
        require(len(phases) == 2, "Inkling phases")
        rates = []
        for phase in phases:
            cohorts = phase["cohorts"]
            require(
                len(cohorts) * c == phase["requests"]
                and all(m["elapsed_s"] > 0 and 0 < m["tokens"] <= c * 127 for m in cohorts),
                "Inkling timing",
            )
            rates.append(sum(m["tokens"] for m in cohorts) / sum(m["elapsed_s"] for m in cohorts))
        prompts = (
            str(min(p["min_prompt"] for p in phases)) + "–" + str(max(p["max_prompt"] for p in phases))
        )
        historical.append(
            dict(
                machine="Panther Lake · Inkling",
                run=f"inkling-{c}",
                key="inkling975",
                model="Inkling 975B-A41B",
                series="Inkling",
                pcs=11,
                gb_per_pc=64,
                layer_split="6 per PC",
                streams=c,
                repeats=len(rates),
                engine_prompt_tokens=prompts,
                output_tokens=128,
                statistic="mean of two phase rates",
                decode_tps=mean(rates),
                min_tps=min(rates),
                max_tps=max(rates),
                layout_usd=11 * PRICES["ptl_64gb_usd"],
                engine="Cascadia resident MoE",
                link="1 GbE",
            )
        )
    return historical


def collect():
    check_sources()
    rows, trials = [], []
    for name in RUN_NAMES:
        row, sample = validate(FOLDER / name)
        rows.append(row)
        trials.extend(sample)
    by_run = {r["run"]: r for r in rows}
    for name in CONTROLS:
        control = by_run[name]
        key = control["key"]
        peer = by_run[key]
        require(
            all(
                peer[k] == control[k]
                for k in ("engine", "repeats", "engine_prompt_tokens", "output_tokens", "streams")
            ),
            "unmatched local run",
        )
        if key in ("qwen27", "qwen35"):
            require(
                json.loads((FOLDER / name / "stages.json").read_text())["source"]
                == json.loads((FOLDER / key / "stages.json").read_text())["source"],
                "local chain differs",
            )
    for name in CHAT:
        baseline = name.replace("-chat", "")
        require(
            (FOLDER / name / "stages.json").read_bytes()
            == (FOLDER / baseline / "stages.json").read_bytes(),
            "chat control changes the model",
        )
    rows.extend(previous())
    return rows, trials


def same_text(key):
    """Sensitivity only. The main comparison always retains all timed responses."""
    missing = dict(
        paired_prompts=None,
        identical_responses=None,
        same_text_single_pc_tps=None,
        same_text_split_tps=None,
        same_text_change_pct=None,
    )
    if key == "llama70":
        return missing
    runs = []
    for folder in (FOLDER / (key + "-local"), FOLDER / key):
        indexed = {
            event["rep"]: (event["streams"][0]["output_sha256"], event["decode_tps"])
            for event in map(json.loads, (folder / "events.jsonl").read_bytes().splitlines())
            if event["rep"] >= 0
        }
        require(set(indexed) == set(range(REPEATS)), "missing response")
        runs.append(indexed)
    shared = [i for i in range(REPEATS) if runs[0][i][0] == runs[1][i][0]]
    matched = dict(missing, paired_prompts=REPEATS, identical_responses=len(shared))
    if shared:
        solo, pair = (median(run[i][1] for i in shared) for run in runs)
        matched.update(
            same_text_single_pc_tps=solo,
            same_text_split_tps=pair,
            same_text_change_pct=100 * (pair / solo - 1),
        )
    return matched


def placements(rows):
    """Pair the same controller/engine on one or two PCs and keep the 70B baseline blank."""
    runs = {row["run"]: row for row in rows}
    for k in MAIN:
        split = runs[k]
        control = runs.get(k + "-local")
        rate = control["decode_tps"] if control else None
        yield dict(
            machine=MACHINE,
            model=split["model"],
            engine=split["engine"],
            prompt_tokens=split["engine_prompt_tokens"],
            output_tokens=split["output_tokens"],
            single_response=True,
            min_32gb_pcs=1 if control else 2,
            tested_pcs=split["pcs"],
            layers=split["layer_split"],
            single_pc_tps=rate,
            single_pc_min_tps=control["min_tps"] if control else None,
            single_pc_max_tps=control["max_tps"] if control else None,
            split_tps=split["decode_tps"],
            split_min_tps=split["min_tps"],
            split_max_tps=split["max_tps"],
            change_pct=100 * (split["decode_tps"] / rate - 1) if control else None,
            split_cost_usd=split["layout_usd"],
            **same_text(k),
        )


def save():
    from prompt_study import check_output

    rows, trials = collect()
    csv_write(ROOT / "derived/sharding.csv", rows)
    csv_write(ROOT / "derived/placement-comparison.csv", list(placements(rows)))
    csv_write(ROOT / "derived/sharding-trials.csv", trials)
    checks = []
    for row in rows:
        if row["run"] in RUN_NAMES:
            checks.append(
                dict(machine=row["machine"], **check_output(FOLDER / row["run"] / "events.jsonl"))
            )
    csv_write(ROOT / "derived/sharding-output-checks.csv", checks)
    print(
        "Checked",
        len(trials),
        "timed placement and control requests and",
        len(previous()),
        "historical configurations.",
    )
