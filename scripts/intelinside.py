"""Export reviewed curves and opt in to a single intelinside.ai submission at a time."""

import argparse
import hashlib
import http.client
import json
import os
import re
from collections import defaultdict
from urllib.parse import urlencode
from pathlib import Path

from analyze import ENGINE, MODELS, ROOT, require
from analyze import HW as INTEL
from corpus import collect_study

from sharing import UNITS, assert_private_details_absent, write_archive
from reference import release

NVIDIA = json.loads((ROOT / "config/reference-hardware.json").read_text())
HW = dict(INTEL, **NVIDIA)

OUT = ROOT / "intelinside"
HOST = "www.intelinside.ai"
ALLOWED = {"alpha", "beta", "lunar", "h100", "b200", "gh200", "rtx6000"} & set(HW)
SCHEMA = "https://raw.githubusercontent.com/labscommunity/intelinside/main/results/schema.json"


def proposal(dev):
    require(dev in ALLOWED, "device cannot be shared")
    hw = HW[dev]
    if dev in NVIDIA:
        return dict(
            name=f"{hw['platform']} / NVIDIA {hw['gpu']} / {hw['os']}",
            os=hw["os"],
            notes=f"{hw['notes']} {hw['processor']}. {hw['ram']}. GPU driver {hw['driver']}.",
            components=[dict(hardwareId=hw["gpuId"], quantity=1)],
        )
    name = f"{hw['platform']} {hw['processor']} / {hw['os'].split()[0]} / {hw['ram']}"
    return dict(
        name=name,
        os=hw["os"],
        notes=f"{hw['ram']}. Graphics driver {hw['driver']}.",
        components=[dict(hardwareId=hw[k], quantity=1) for k in ["cpuId", "gpuId"]],
    )


def to_file(points):
    p = points[0]
    key = p["key"]
    device = p["device"]
    rig = proposal(device)
    require(
        all(q["run"] == p["run"] and q["device"] == device and q["key"] == key for q in points),
        "inconsistent group",
    )
    m = MODELS[key]
    primary = max(m["files"], key=lambda k: m["files"][k]["bytes"])
    obj = {
        "$schema": SCHEMA,
        "rig": rig["name"],
        "component": HW[device]["gpuId"],
        "componentQuantity": 1,
        "model": m["catalog"],
        "quant": "int4",
        "runtime": "cascadia",
        "runtimeVersion": ENGINE["tag"] + " (OpenVINO GenAI " + ENGINE["openvino"] + ")",
        "runtimeFlags": "--engine ov-genai --device GPU --cb --cb-cache-size 1 --cb-max-num-seqs 16 --cb-max-batched-tokens 1024 --cb-prefix-caching false, temperature 0",
        "revision": ENGINE["commit"],
        "outputTokens": p["output_tokens"],
        "decodeMethod": "streamed",
        "repeats": p["repeats"],
        "promptCache": False,
        "speculative": "none",
        "runDate": p["date"],
        "modelRepo": m["repo"],
        "modelFile": primary,
        "modelSha256": m["files"][primary]["sha256"],
        "notes": f"One {HW[device]['processor']} system, {HW[device]['ram']}, {HW[device]['os']}, GPU driver {HW[device]['driver']}. "
        "Text completion with 512 input and 256 generated tokens per stream. Each point is the median of five cohorts after a 32-token warm-up. "
        "The numerator counts new tokens after the latest first token through the earliest last token. The denominator is this common decode interval. "
        "All concurrent rates are totals across active requests. TTFT is the median across requests. "
        f"OpenVINO IR revision {m['revision']}. The file digest identifies the primary weights.",
        "points": [],
    }
    if p["runtime"] == "openvino-genai":
        obj.update(
            runtime="openvino-genai",
            runtimeVersion="2026.4.1.0",
            revision="2026.4.1.0-3408-ab01d1771e4",
            runtimeFlags="ContinuousBatchingPipeline on GPU, 1 GB KV cache, max_num_seqs 16, max_num_batched_tokens 1024, prefix caching off, greedy, text only",
            decodeMethod="engine",
        )
        obj["notes"] += " Timed per scheduler step with the OpenVINO GenAI API. No HTTP transport."
        if key == "gemma12" and device in ("lunar", "beta"):
            obj["runtimeFlags"] = obj["runtimeFlags"].replace("1 GB KV cache", "3 GB KV cache")
        elif key in ("gemma12", "qwen27"):
            obj["runtimeFlags"] = obj["runtimeFlags"].replace("1 GB KV cache", "on-demand cache")
    if device == "beta" and key == "qwen35":
        obj["notes"] += (
            " Unusually slow on this 32 GB Windows unit. OpenVINO reported 17.68 GB of GPU memory. This is configuration specific and the cause is unresolved."
        )
    if key == "gemma12":
        obj["thinking"] = False
        obj["notes"] += " Gemma one-turn template with thinking disabled."
    if device in NVIDIA:
        src = release(device, key)
        primary = max(
            (f for f in src["files"] if f.endswith(".safetensors")),
            key=lambda f: src["files"][f]["bytes"],
        )
        require(HW[device]["gpu"] == p["gpu"] and HW[device]["driver"] == p["driver"], "GPU rig identity")
        obj.update(
            runtime="vllm",
            runtimeVersion=p["version"],
            revision="v" + p["version"],
            decodeMethod="engine",
            quant="awq-4bit" if device == "rtx6000" else "mxfp4" if key == "oss20" else "bf16",
            modelRepo=src["repo"],
            modelFile=primary,
            modelSha256=src["files"][primary]["sha256"],
            runtimeFlags=f"CUDA {p['cuda']}, TP=1, max_model_len 1024, max_num_seqs 16, max_num_batched_tokens 1024, gpu_memory_utilization 0.94, no prefix caching, greedy",
            notes=obj["notes"]
            .replace("One " + HW[device]["processor"] + " system", "One NVIDIA " + p["gpu"] + " GPU")
            .replace("OpenVINO IR revision", "Source checkpoint revision")
            .replace(m["revision"], src["revision"])
            .replace("the primary weights.", "one verified weight shard.")
            + " Every input ID was replayed. Per-token timings use local engine steps. Weights use "
            + p["weights"]
            + ".",
        )
    if device == "rtx6000":
        obj["notes"] += " Official Qwen3 14B AWQ release with FP16 activations on the 24 GB Turing model."
    if p.get("engine_control"):
        obj["notes"] += (
            " Separate Qwen3 30B control using the same IR and scheduler limits as the Cascadia streaming test."
        )
    if p.get("chat_control"):
        require(key == "qwen14" and all(q.get("chat_control") for q in points), "mixed prompt conditions")
        obj["thinking"] = False
        obj["notes"] += (
            " Separate prompt sensitivity check with the Qwen3 single-turn template and thinking disabled."
        )
    elif key == "qwen14":
        obj["notes"] += " Synthetic raw continuation. Some outputs contain repetitive numeric lists."
    loads = sorted(q["concurrency"] for q in points)
    if loads == [8, 16, 32, 64]:
        require(
            (device in NVIDIA or device == "alpha")
            and key in ("qwen14", "qwen30")
            and all("vs_matched_eight" in q for q in points),
            "unverified scheduler",
        )
        obj["runtimeFlags"] = (
            obj["runtimeFlags"]
            .replace("max_num_seqs 16", "max_num_seqs 64")
            .replace("max_num_batched_tokens 1024", "max_num_batched_tokens 4096")
        )
        if device == "alpha":
            require(p["kv_cache_gb"] in (6, 9), "unverified cache")
            obj["runtimeFlags"] = (
                f"GPU, --cb --cb-cache-size {p['kv_cache_gb']} --cb-max-num-seqs 64 --cb-max-batched-tokens 4096 "
                "--cb-prefix-caching false, CASCADIA_API_MAX_CONCURRENT=64, greedy"
            )
        obj["notes"] = obj["notes"].replace("32-token warm-up", "64-token warm-up") + (
            " Separate load study at 8, 16, 32 and 64 requests. The bank of eight exact inputs repeats without prefix reuse."
        )
    else:
        require(
            loads == [1, 2, 4, 8] and all("vs_matched_eight" not in q for q in points),
            "incomplete or mixed sweep",
        )
    for q in sorted(points, key=lambda x: x["concurrency"]):
        v = dict(
            inputTokens=q["input_tokens"],
            concurrency=q["concurrency"],
            decodeTps=q["decode_tps"],
            decodeTpsMin=q["min_tps"],
            decodeTpsMax=q["max_tps"],
            ttftMs=q["median_ttft_ms"],
        )
        if q["concurrency"] > 1:
            v["decodeScope"] = "total"
        obj["points"].append(v)
    assert_private_details_absent(json.dumps(obj))
    return obj


def batch(curve, rig_id):
    require(re.fullmatch(r"[1-9][0-9]{0,17}", rig_id), "numeric rig ID required")
    general = {
        k: v
        for k, v in curve.items()
        if k not in ("$schema", "points", "rig", "model", "runtime", "component")
    }
    general.update(
        rigId=rig_id, componentId=curve["component"], modelId=curve["model"], runtimeId=curve["runtime"]
    )
    return dict(sameRun=True, items=[dict(**general, **v) for v in curve["points"]])


def key_for(path, body):
    content = path + "\n" + json.dumps(body, sort_keys=True, separators=(",", ":"))
    return "intel-decode-" + hashlib.sha256(content.encode()).hexdigest()


def api(path, body=None, public=False):
    # A fixed origin, no redirects and no key on anonymous catalog lookups.
    headers = {"Accept": "application/json"}
    if not public:
        key = os.getenv("INTELINSIDE_API_KEY")
        require(key, "INTELINSIDE_API_KEY is required")
        headers["Authorization"] = "Bearer " + key
    if body is not None:
        idem = key_for(path, body)
        headers.update({"Idempotency-Key": idem, "Content-Type": "application/json"})
        print("Idempotency key", idem, flush=True)
    conn = http.client.HTTPSConnection(HOST, timeout=45)
    try:
        conn.request(
            "GET" if body is None else "POST",
            "/api/v1" + path,
            body=None
            if body is None
            else json.dumps(body, sort_keys=True, separators=(",", ":")).encode(),
            headers=headers,
        )
        r = conn.getresponse()
        if r.status not in ((200,) if body is None else (200, 201)):
            raise RuntimeError(
                f"HTTP {r.status} from {path}. Check account, scopes, rig and catalog before retrying."
            )
        return json.loads(r.read())
    finally:
        conn.close()


def owned():
    api("/me")
    cursor = None
    while True:
        params = dict(owner="me", limit=100)
        if cursor:
            params["cursor"] = cursor
        page = api("/rigs?" + urlencode(params))
        yield from page["items"]
        cursor = page.get("nextCursor")
        if not cursor:
            return


def verify_rig(rig, device):
    desired = proposal(device)
    parts = {x["hardwareId"]: x["quantity"] for x in rig["components"]}
    require(
        all(parts.get(x["hardwareId"]) == 1 for x in desired["components"]),
        "wrong CPU/GPU or more than one device",
    )
    require(desired["os"].split()[0].lower() in rig["os"].lower(), "OS mismatch")
    require(
        rig["name"] == desired["name"]
        or HW[device]["ram"].lower() in (str(rig.get("notes", "")) + " " + rig["name"]).lower(),
        "verify the recorded memory configuration",
    )


def catalog_gaps(catalog, dev, curve=None):
    hw = HW[dev]
    wanted = {"hardware": [part["hardwareId"] for part in proposal(dev)["components"]]}
    if curve is not None:
        wanted.update(models=[curve["model"]], quants=[curve["quant"]], runtimes=[curve["runtime"]])
    missing = [
        entry
        for category, ids in wanted.items()
        for entry in ids
        if entry not in {x["id"] for x in catalog[category]}
    ]
    cpu = next((x for x in catalog["hardware"] if x["id"] == hw.get("cpuId")), None)
    if cpu and hw["gpuId"] not in cpu.get("integrated", []):
        missing.append("CPU/GPU association")
    return missing


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def export(points):
    groups = defaultdict(list)
    for p in points:
        if p["device"] in ALLOWED:
            groups[p["run"]].append(p)
    curves = {}
    for run, rows in sorted(groups.items()):
        p = rows[0]
        curve = to_file(rows)
        write_json(OUT / "rigs" / (p["device"] + ".json"), proposal(p["device"]))
        write_json(OUT / "results" / "t8" / (p["date"] + "-" + run + "-cb.json"), curve)
        curves[run] = (p["device"], curve)
    return curves


def review_files(curves, chosen):
    planned = {}
    for name in sorted(chosen):
        device, curve = curves[name]
        require(device in ALLOWED and name.startswith(device + "-"), "unexpected curve identifier")
        label = UNITS[device] + name[len(device) :]
        filename = curve["runDate"] + "-" + label + "-cb.json"
        require(
            re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+[.]json", filename), "invalid filename"
        )
        require(filename not in planned, "duplicate filename")
        assert_private_details_absent(filename + json.dumps(curve))
        planned[filename] = curve
    return planned


def primary_archive(study, curves):
    """All primary results for review with the catalog patch, independent of current availability."""
    selected = {p["run"] for p in study.primary}
    planned = review_files(curves, selected)
    require(len(planned) == len(selected), "incomplete primary package")
    entries = {
        "results/t8/" + filename: (json.dumps(curve, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        for filename, curve in planned.items()
    }
    write_archive(OUT / "primary-results.zip", entries)
    print(f"Verified {len(entries)} primary curves for review with the catalog patch.")


def stage_available(destination, curves, catalog, chosen):
    """Write only explicitly eligible leaderboard files into a new local review folder."""
    eligible = {
        name
        for name, (dev, curve) in curves.items()
        if name in chosen and not catalog_gaps(catalog, dev, curve)
    }
    planned = review_files(curves, eligible)
    require(planned, "no selected curves match the current catalog")
    destination.mkdir(exist_ok=False, parents=True)
    for filename, curve in planned.items():
        write_json(destination / "results" / "t8" / filename, curve)
    return len(planned)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", action="store_true", help="public read-only catalog check")
    parser.add_argument(
        "--stage-ready",
        type=Path,
        metavar="NEW_FOLDER",
        help="with --catalog, copy eligible primary curves to a new local PR folder",
    )
    parser.add_argument(
        "--include-controls", action="store_true", help="include the separate control runs when staging"
    )
    parser.add_argument("--run", help="one run such as beta-qwen30")
    parser.add_argument("--rig", help="registered rig ID to check and use for this submission")
    parser.add_argument("--check", action="store_true", help="authenticated read-only rig check")
    parser.add_argument(
        "--publish", action="store_true", help="publish this one curve to the public site"
    )
    parser.add_argument(
        "--register", choices=sorted(ALLOWED), help="explicitly register a missing rig on the public site"
    )
    a = parser.parse_args()
    require(not (a.catalog and (a.check or a.publish)), "catalog preview must be a separate step")
    require(
        not ((a.run or a.rig) and not (a.check or a.publish)),
        "use --run and --rig with --check or --publish",
    )
    require(not a.stage_ready or a.catalog, "local staging requires --catalog")
    require(not a.include_controls or a.stage_ready, "controls option requires --stage-ready")
    study = collect_study()
    curves = export(study.single_device)
    print(f"Prepared {len(curves)} curves in intelinside/results/t8")
    if a.register:
        require(
            not (a.run or a.rig or a.check or a.publish or a.catalog),
            "rig creation must be a separate step",
        )
        require(any(d == a.register for d, c in curves.values()), "no measurements on that rig")
        rig = proposal(a.register)
        gaps = catalog_gaps(api("/catalog", public=True), a.register)
        require(not gaps, "rig hardware missing from the live catalog: " + ", ".join(gaps))
        require(not any(x["name"] == rig["name"] for x in owned()), "rig already registered")
        print("Registered rig", api("/rigs", rig)["id"])
        return
    if a.catalog or a.publish or a.check:
        cat = api("/catalog", public=True)
        for run, (dev, curve) in curves.items():
            gaps = catalog_gaps(cat, dev, curve)
            print(run, "catalog OK" if not gaps else "catalog change needed for " + ", ".join(gaps))
    if a.stage_ready:
        chosen = {p["run"] for p in (study.single_device if a.include_controls else study.primary)}
        count = stage_available(a.stage_ready, curves, cat, chosen)
        print(f"Staged {count} eligible result files locally under {a.stage_ready}/results/t8")
    if a.publish or a.check:
        require(not (a.publish and a.check), "choose check or publish")
        require(a.run in curves and a.rig, "select a single run and registered rig")
        device, curve = curves[a.run]
        require(not catalog_gaps(cat, device, curve), "missing catalog item, see catalog.patch")
        matched = [r for r in owned() if str(r["id"]) == a.rig]
        require(len(matched) == 1, "rig not found among owned rigs")
        rig = api("/rigs/" + a.rig)
        verify_rig(rig, device)
        body = batch(curve, a.rig)
        print("Target", rig["name"], a.rig, "operation", key_for("/results/batch", body))
        if a.publish:
            result = api("/results/batch", body)
            require(
                len(result["items"]) == len(body["items"]),
                "unexpected result count, inspect account before retry",
            )
            for item in result["items"]:
                print(item["id"], item["url"])
            return
    print("No records published.")


if __name__ == "__main__":
    main()
