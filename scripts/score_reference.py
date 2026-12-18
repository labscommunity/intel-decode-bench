"""Validate CUDA measurements and compare only matched rows to the Intel PC corpus."""

import json

from analyze import GRID, ROOT, collect, csv_write, require, summarize
from compare import compare, fixed_demand
from reference import GPU, LOAD_GRID, LOAD_SETTINGS, SETTINGS, SPLIT, release

from workloads import read

RAW = ROOT / "raw/reference"
PINS = dict(
    line.split("==", 1)
    for line in (ROOT / "config/cuda-requirements.txt").read_text().splitlines()
    if "==" in line and not line.startswith("#")
)


def validate(path, load_study=False, chat=False):
    info = json.loads((path / "run.json").read_text())
    dev = info["device"]
    key = info["model_key"]
    meta = release(dev, key)
    require(info.get("chat_control", False) == chat and not (chat and load_study), "wrong prompt study")
    packet = read(key, chat)
    require(info.get("load_study", False) == load_study, "wrong reference track")
    settings = dict(SETTINGS, language_model_only=key in SPLIT)
    if dev == "rtx6000":
        settings.update(dtype="half")
    if load_study:
        require(key in ("qwen14", "qwen30"), "unexpected load study checkpoint")
        settings.update(LOAD_SETTINGS)
    require(path.name.startswith(dev + "-" + key), "reference run identity")
    require(info["gpu"] == GPU[dev] and info["gpu_count"] == 1, "reference GPU identity")
    name = info["name"].upper()
    if dev == "h100":
        require(
            "H100" in name
            and ("SXM" in name or "HBM3" in name)
            and "PCIE" not in name
            and 78000 < info["memory_mib"] < 85000,
            "wrong H100 variant",
        )
    if dev == "rtx6000":
        require(
            name in ("QUADRO RTX 6000", "NVIDIA QUADRO RTX 6000") and 22000 < info["memory_mib"] < 25000,
            "wrong Quadro variant",
        )
    if dev == "gh200":
        require("GH200" in name.split() and 95000 < info["memory_mib"] < 100000, "wrong GH200 variant")
        require("aarch64" in info["os"], "expected Grace host")
    if dev == "b200":
        require(
            "B200" in name.split() and 170000 < info["memory_mib"] < 194000, "wrong Blackwell variant"
        )
    require(info["mig"].lower() in ("disabled", "[n/a]", "n/a", "[not supported]"), "partitioned GPU")
    require(info["baseline_used_mib"] <= 1024 and info["baseline_busy_pct"] <= 5, "GPU baseline busy")
    require(
        info["revision"] == meta["revision"]
        and info["weights"] == meta["weights"]
        and info["source"] == meta["repo"],
        "source checkpoint mismatch",
    )
    require(
        info["files"] == {k: f.get("sha256", f.get("git")) for k, f in meta["files"].items()},
        "source files",
    )
    require(info["engine"] == "vllm" and info["driver"] and info["cuda"] == "13.0", "CUDA runtime")
    require(
        info["versions"]
        == {p: PINS[p] for p in ("torch", "transformers", "vllm", "triton", "tokenizers")},
        "CUDA dependency lock",
    )
    require("Linux" in info["os"] and info["python"].startswith("3.12."), "CUDA environment")
    require(
        info["temperature"] == 0 and info["method"] == "shared_decode" and info["settings"] == settings,
        "reference settings",
    )
    require(all(info[k] == packet[k] for k in ["input_ids_sha256", "prompt_sha256"]), "prompt identity")
    resolved = info["resolved"]
    for k in ["max_num_seqs", "max_num_batched_tokens", "max_model_len"]:
        require(resolved[k] == settings[k], k)
    require(resolved["world_size"] == 1 and not resolved["max_prefix"], "multi-rank or prefix reuse")
    require(resolved["gpu_memory_utilization"] == settings["gpu_memory_utilization"], "GPU budget")
    require(
        resolved["dtype"] == ("torch.float16" if dev == "rtx6000" else "torch.bfloat16"),
        "unexpected activation dtype",
    )
    if dev == "rtx6000":
        require(key == "qwen14" and resolved["quantization"] == "auto_awq", "missing Qwen3 AWQ weights")
    elif key == "oss20":
        require("mxfp4" in str(resolved["quantization"]).lower(), "missing MXFP4 expert weights")
    else:
        require(resolved["quantization"] is None, "unexpected quantization")
    text = (path / "worker.log").read_text()
    require("engine ready" in text and "complete " + path.name in text, "incomplete reference")
    rows, cohorts = summarize(
        path,
        info,
        "vllm",
        meta["repo"],
        grid=LOAD_GRID if load_study else GRID,
        warm=64 if load_study else 32,
        chat=chat,
    )
    for row in rows + cohorts:
        row.update(
            gpu=info["gpu"],
            gpu_count=1,
            activation_dtype=resolved["dtype"].removeprefix("torch."),
            method=info["method"],
            version=info["versions"]["vllm"],
            cuda=info["cuda"],
            driver=info["driver"],
        )
    return rows, cohorts


def matched(pcs, refs, cohorts):
    pairs = []
    for ref in refs:
        rates = [
            c["decode_tps"]
            for c in cohorts
            if c["run"] == ref["run"] and c["concurrency"] == ref["concurrency"] and not c["warmup"]
        ]
        for pc in pcs:
            if (pc["key"], pc["concurrency"]) != (ref["key"], ref["concurrency"]):
                continue
            pair = compare(pc, dict(ref, rates=rates))
            allocation = fixed_demand(
                [p for p in pcs if p["run"] == pc["run"]], ref["concurrency"], pair["reference_tps"]
            )
            pair.update(
                pc_run=pc["run"],
                reference_run=ref["run"],
                key=ref["key"],
                pc_runtime=pc["runtime"],
                pc_format="OpenVINO INT4",
                reference_runtime=ref["runtime"],
                reference_min_tps=ref["min_tps"],
                reference_max_tps=ref["max_tps"],
                pc_min_tps=pc["min_tps"],
                pc_max_tps=pc["max_tps"],
                fixed_demand_pcs=allocation["pcs"],
                fixed_demand_tps=allocation["capacity"],
                fixed_allocation="+".join(str(x) for x in allocation["streams"]),
            )
            pairs.append(pair)
    return pairs


def score(pcs):
    rows = []
    cohorts = []
    seen = set()
    for p in sorted(RAW.glob("*/run.json")):
        points, trials = validate(p.parent)
        for pt in points:
            marker = pt["gpu"], pt["key"], pt["concurrency"]
            require(marker not in seen, "duplicate reference point")
            seen.add(marker)
        rows += points
        cohorts += trials
        print(
            "verified",
            p.parent.name,
            " ".join(f"{x['concurrency']}={x['decode_tps']:.2f}" for x in points),
        )
    pairs = matched(pcs, rows, cohorts)
    for fname, results in [("reference", rows), ("reference-cohorts", cohorts), ("capacity", pairs)]:
        file = ROOT / "derived" / (fname + ".csv")
        if results:
            csv_write(file, results)
        else:
            require(not file.exists(), "orphaned comparison file " + file.name)
    return rows, cohorts, pairs


if __name__ == "__main__":
    references, trials, pairs = score(collect()[0])
    print(len(references), "reference points and", len(pairs), "matched comparisons")
