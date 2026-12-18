"""Single-GPU CUDA comparison. Run only inside a dedicated, idle Linux GPU instance.

Only synthetic inputs and unmodified public Hugging Face checkpoints go to the GPU.
The host name, network addresses, account identifiers and credentials stay out of captures.
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata

from measure import NS, OUTPUT, PREFILL, metrics, stamp
from stage import ROOT, fetch, verify

from workloads import REFERENCE, read

GRID = (1, 2, 4, 8)
LOAD_GRID = (8, 16, 32, 64)
LOAD_SETTINGS = dict(max_num_seqs=64, max_num_batched_tokens=4096)
SPLIT = {"gemma12", "qwen27", "qwen35"}
GPU = {
    "h100": "H100 SXM 80GB",
    "b200": "B200 SXM 180GB",
    "gh200": "GH200 96GB",
    "rtx6000": "Quadro RTX 6000 24GB",
}
SETTINGS = dict(
    tensor_parallel_size=1,
    pipeline_parallel_size=1,
    max_model_len=1024,
    max_num_seqs=16,
    max_num_batched_tokens=1024,
    enable_prefix_caching=False,
    enable_chunked_prefill=True,
    stream_interval=1,
    seed=0,
    dtype="bfloat16",
    gpu_memory_utilization=0.94,
    disable_log_stats=True,
    trust_remote_code=False,
    generation_config="vllm",
    speculative_config=None,
)


def smi(fields, section="gpu"):
    return (
        subprocess.check_output(
            [
                "nvidia-smi",
                "--query-" + section + "=" + ",".join(fields),
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        .strip()
        .splitlines()
    )


def device_check(label):
    cols = [
        "name",
        "memory.total",
        "driver_version",
        "mig.mode.current",
        "memory.used",
        "utilization.gpu",
    ]
    lines = smi(cols)
    if len(lines) != 1:
        raise RuntimeError("expected exactly one visible physical GPU")
    name, mem, driver, mig, used, busy = [s.strip() for s in lines[0].split(",")]
    if label == "h100":
        if (
            "H100" not in name
            or not any(v in name.upper() for v in ("HBM3", "SXM"))
            or "PCIE" in name.upper()
            or not 78000 < int(mem) < 85000
        ):
            raise ValueError("expected H100 SXM 80GB, found " + name + " " + mem)
    elif label == "rtx6000":
        if (
            name.upper() not in ("QUADRO RTX 6000", "NVIDIA QUADRO RTX 6000")
            or not 22000 < int(mem) < 25000
        ):
            raise ValueError("expected Quadro RTX 6000 24GB")
    elif label == "gh200":
        if "GH200" not in name.upper().split() or not 95000 < int(mem) < 100000:
            raise ValueError("expected GH200 96GB")
    elif label == "b200":
        if "B200" not in name.upper().split() or not 170000 < int(mem) < 194000:
            raise ValueError("expected B200 180GB")
    else:
        raise ValueError(label)
    if mig.lower() not in ["disabled", "[n/a]", "n/a", "[not supported]"]:
        raise RuntimeError("MIG is active or unknown")
    if smi(["pid"], "compute-apps") or int(used) > 1024 or int(busy) > 5:
        raise RuntimeError("GPU is in use")
    return dict(
        gpu=GPU[label],
        name=name,
        memory_mib=int(mem),
        driver=driver,
        mig=mig,
        gpu_count=1,
        baseline_used_mib=int(used),
        baseline_busy_pct=int(busy),
    )


def telemetry():
    keys = ["temperature.gpu", "power.draw", "clocks.sm", "clocks.mem", "memory.used", "utilization.gpu"]
    lines = smi(keys)
    if len(lines) != 1:
        raise RuntimeError("GPU count changed")
    return dict(zip(keys, map(str.strip, lines[0].split(","))))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def release(label, key):
    if label == "rtx6000":
        alt = json.loads((ROOT / "config/rtx-reference-models.json").read_text())[key]
        if alt["files"]["tokenizer.json"] != REFERENCE[key]["files"]["tokenizer.json"]:
            raise ValueError("alternate tokenizer mismatch")
        return alt
    return REFERENCE[key]


def stage_reference(key, download=False, label=None):
    meta = release(label, key)
    folder = ROOT / "models" / key
    folder.mkdir(parents=True, exist_ok=True)
    needs = sum(f["bytes"] for name, f in meta["files"].items() if not (folder / name).is_file())
    if needs + 8 * 1024**3 > shutil.disk_usage(folder).free:
        raise OSError("insufficient scratch space")

    def stage(name):
        dest = folder / name
        spec = meta["files"][name]
        if download:
            uri = "https://huggingface.co/{repo}/resolve/{revision}/".format(**meta) + name
            return name, fetch(dest, uri, spec)
        return name, verify(dest, spec)

    names = sorted(meta["files"], key=lambda k: -meta["files"][k]["bytes"])
    with ThreadPoolExecutor(5 if download else 3) as pool:
        ids = dict(pool.map(stage, names))
    if any(f.name not in ids for f in folder.iterdir() if f.is_file()):
        raise ValueError("unexpected file in dedicated model directory")
    print(stamp(), "source verified", key, len(ids), meta["revision"], flush=True)
    return folder, ids


def batch(engine, sampling, packet, indices, n, serial):
    keys = [f"q{serial}-{j}" for j in range(len(indices))]
    prompt_ids = dict(zip(keys, [packet["input_ids"][i] for i in indices]))
    times = {k: [] for k in keys}
    results = {}
    done = {}
    started = NS()
    for k in keys:
        engine.add_request(k, {"prompt_token_ids": prompt_ids[k]}, sampling)
    while engine.has_unfinished_requests():
        responses = engine.step()
        t = (NS() - started) // 1000
        if t > 600 * 10**6:
            raise TimeoutError("cohort timeout")
        for r in responses:
            k = r.request_id
            if k not in times or k in done or len(r.outputs) != 1:
                raise ValueError("bad engine response")
            out = r.outputs[0]
            count = len(out.token_ids)
            if count == len(times[k]) + 1:
                times[k].append(t)
            elif count != len(times[k]) or (not r.finished and count):
                raise ValueError("expected one new token per step")
            if r.finished:
                if list(r.prompt_token_ids) != prompt_ids[k] or len(r.prompt_token_ids) != PREFILL:
                    raise ValueError("input token IDs changed inside the engine")
                if out.finish_reason != "length" or count != n or not out.text.strip():
                    raise ValueError(f"invalid completion at {count}, reason {out.finish_reason}")
                if getattr(r, "num_cached_tokens", 0) not in (None, 0):
                    raise ValueError("unexpected cached prefix")
                results[k] = out
                done[k] = t
    streams = []
    for k, index in zip(keys, indices):
        out = results[k]
        streams.append(
            dict(
                i=index,
                start_us=0,
                end_us=done[k],
                token_us=times[k],
                token_ids=list(out.token_ids),
                prompt_token_ids=prompt_ids[k],
                usage=dict(prompt_tokens=PREFILL, completion_tokens=n, total_tokens=PREFILL + n),
                finish=out.finish_reason,
                output=out.text,
                output_sha256=hashlib.sha256(out.text.encode()).hexdigest(),
            )
        )
    return streams


def run(label, key, download=False, suffix="", load_study=False, chat_control=False):
    if chat_control:
        if load_study or key != "qwen14":
            raise ValueError("unexpected chat control")
        suffix = "-chat" + suffix
    grid = LOAD_GRID if load_study else GRID
    if load_study:
        if key not in ("qwen14", "qwen30"):
            raise ValueError("only the two Qwen3 controls")
        suffix = "-load" + suffix
    if (ROOT / "PAUSE").exists():
        raise RuntimeError("PAUSE flag")
    device_check(label)
    folder, files = stage_reference(key, download, label)
    packet = read(key, chat_control)
    spec = release(label, key)
    dest = ROOT / "captures" / (label + "-" + key + suffix)
    dest.mkdir(parents=True, exist_ok=False)
    # Disable downloads, usage reporting and persistent telemetry in the worker.
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
        CUDA_VISIBLE_DEVICES="0",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        TOKENIZERS_PARALLELISM="false",
    )
    import torch
    from vllm import EngineArgs, LLMEngine, SamplingParams

    settings = dict(SETTINGS, language_model_only=key in SPLIT)
    if label == "rtx6000":
        settings.update(dtype="half")
    if load_study:
        settings.update(LOAD_SETTINGS)
    gpu = device_check(label)
    versions = {
        pkg: metadata.version(pkg) for pkg in ["torch", "transformers", "vllm", "tokenizers", "triton"]
    }
    info = dict(
        utc=stamp(),
        device=label,
        **gpu,
        os=platform.platform(),
        python=platform.python_version(),
        model_key=key,
        source=spec["repo"],
        revision=spec["revision"],
        weights=spec["weights"],
        files=files,
        engine="vllm",
        versions=versions,
        cuda=torch.version.cuda,
        settings=settings,
        temperature=0,
        method="shared_decode",
        prompt_sha256=packet["prompt_sha256"],
        input_ids_sha256=packet["input_ids_sha256"],
    )
    if load_study:
        info["load_study"] = True
    if chat_control:
        info["chat_control"] = True
    save(dest / "run.json", info)
    save(dest / "prompts.json", packet["prompts"])
    with (dest / "worker.log").open("x") as log:

        def record(*items):
            line = " ".join([stamp(), *map(str, items)])
            print(line, file=log, flush=True)
            print(line, flush=True)

        record("vllm", versions["vllm"], "CUDA", torch.version.cuda, gpu["name"], "loading", spec["repo"])
        engine = LLMEngine.from_engine_args(EngineArgs(model=str(folder), **settings))
        cfg = engine.vllm_config
        if cfg.cache_config.enable_prefix_caching or cfg.speculative_config is not None:
            raise ValueError("unexpected cache or speculative configuration")
        if cfg.parallel_config.world_size != 1:
            raise ValueError("expected one rank")
        info["resolved"] = dict(
            dtype=str(cfg.model_config.dtype),
            quantization=cfg.model_config.quantization,
            max_model_len=cfg.model_config.max_model_len,
            max_num_seqs=cfg.scheduler_config.max_num_seqs,
            max_num_batched_tokens=cfg.scheduler_config.max_num_batched_tokens,
            max_prefix=bool(cfg.cache_config.enable_prefix_caching),
            world_size=cfg.parallel_config.world_size,
            async_scheduling=cfg.scheduler_config.async_scheduling,
            gpu_memory_utilization=cfg.cache_config.gpu_memory_utilization,
        )
        save(dest / "run.json", info)
        record("engine ready", json.dumps(info["resolved"]))
        serial = 0
        with (dest / "trace.jsonl").open("x", encoding="utf-8") as trace:
            for rep in range(-1, 5):
                n = (64 if load_study else 32) if rep < 0 else OUTPUT
                for c in grid if rep < 0 or rep % 2 == 0 else grid[::-1]:
                    if (ROOT / "PAUSE").exists():
                        raise RuntimeError("PAUSE flag")
                    row = dict(utc=stamp(), model=spec["repo"], c=c, rep=rep, cap=n)
                    params = SamplingParams(n=1, temperature=0, max_tokens=n, skip_special_tokens=False)
                    indices = [(j + max(0, rep)) % 8 for j in range(c)]
                    streams = batch(engine, params, packet, indices, n, serial)
                    row.update(streams=streams, **metrics(streams), post_cohort=telemetry())
                    print(json.dumps(row, separators=(",", ":")), file=trace, flush=True)
                    if min(row["counts"]) < 0.7 * (n - 1):
                        raise ValueError("insufficient overlap")
                    record(key, "rep", rep, "C", c, round(row["decode_tps"], 2), "tok/s", row["counts"])
                    serial += 1
        record("complete", dest.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gpu", choices=GPU)
    p.add_argument("key", choices=REFERENCE)
    p.add_argument("--download", action="store_true")
    p.add_argument("--stage-only", action="store_true")
    p.add_argument("--suffix", default="")
    p.add_argument(
        "--load-study", action="store_true", help="separate 8/16/32/64-request sensitivity run"
    )
    p.add_argument("--chat-control", action="store_true", help="Qwen3 14B prompt sensitivity check")
    args = p.parse_args()
    if args.stage_only:
        stage_reference(args.key, True, args.gpu)
    else:
        run(args.gpu, args.key, args.download, args.suffix, args.load_study, args.chat_control)
