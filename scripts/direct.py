"""Use the OpenVINO GenAI handle API directly for split language/embeddings IRs."""

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure import NS, OUTPUT, PREFILL, metrics, stamp, text
from run import check_idle, guard, memory_mb
from stage import MODELS, ROOT, stage

sys.path.insert(0, str(ROOT / "winov"))
import openvino as ov
import openvino_genai as gen


def info(filename, **data):
    filename.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def fit(tokenizer, index, delta, key=None):
    size = 60
    for attempt in range(8):
        prompt = text(index, size, key)
        n = int(tokenizer.encode(prompt, add_special_tokens=True).input_ids.get_size()) + delta
        if n == PREFILL:
            return prompt
        size += PREFILL - n
        if not 0 <= size <= 360:
            break
    raise ValueError(f"prompt {index} cannot be calibrated")


class Driver:
    def __init__(self, folder, cache_size=1):
        cfg = gen.SchedulerConfig()
        cfg.max_num_seqs = 16
        cfg.cache_size = cache_size
        cfg.max_num_batched_tokens = 1024
        cfg.enable_prefix_caching = False
        self.pipe = gen.ContinuousBatchingPipeline(folder, cfg, "GPU", {"CACHE_DIR": str(ROOT / "cache")})
        self.tok = self.pipe.get_tokenizer()
        self.number = 0
        self.vlm = (folder / "openvino_language_model.xml").is_file()

    def batch(self, prompts, indices, n):
        cfg = gen.GenerationConfig()
        cfg.max_new_tokens = n
        cfg.do_sample = False
        cfg.apply_chat_template = False
        handles = []
        ids = [[] for i in indices]
        tokens = [[] for i in indices]
        start = NS()
        for i in indices:
            self.number += 1
            args = [self.number, prompts[i]]
            if self.vlm:
                args.append([])
            handles.append(self.pipe.add_request(*args, cfg))
        steps = 0
        while self.pipe.has_non_finished_requests():
            self.pipe.step()
            steps += 1
            t = (NS() - start) // 1000
            for j, h in enumerate(handles):
                if not h.can_read():
                    continue
                for out in h.read().values():
                    new = list(out.generated_ids)
                    if len(new) > 1:
                        raise ValueError("multi-token step")
                    if new:
                        ids[j].extend(new)
                        tokens[j].append(t)
            if steps > n + 128 or t > 600 * 10**6:
                raise TimeoutError("incomplete cohort")
        end = (NS() - start) // 1000
        result = []
        for j, (i, h) in enumerate(zip(indices, handles)):
            if not str(h.get_status()).endswith("FINISHED"):
                raise ValueError(str(h.get_status()))
            stats = h.get_perf_metrics()
            count = int(stats.get_num_input_tokens())
            out_count = int(stats.get_num_generated_tokens())
            if len(ids[j]) != out_count or len(ids[j]) != n:
                raise ValueError(f"output length {out_count} vs {len(ids[j])} vs {n}")
            decoded = self.tok.decode(ids[j])
            if not decoded.strip():
                raise ValueError(f"empty completion from prompt {i} with first IDs {ids[j][:12]}")
            result.append(
                dict(
                    i=i,
                    start_us=0,
                    token_us=tokens[j],
                    end_us=end,
                    token_ids=ids[j],
                    usage=dict(prompt_tokens=count, completion_tokens=n, total_tokens=n + count),
                    finish="length",
                    output_sha256=hashlib.sha256(decoded.encode()).hexdigest(),
                    output=decoded,
                )
            )
        return result


def main(a, supervisor=None):
    os.chdir(ROOT)
    check_idle(supervisor)
    folder, files = stage(a.key, a.download)
    cfg = MODELS[a.key]
    check_idle(supervisor)
    if (
        sum(v["bytes"] for k, v in cfg["files"].items() if k.endswith(".bin")) / 2**20 + 2824
        > memory_mb()
    ):
        raise RuntimeError("insufficient available memory for model, cache and headroom")
    dst = ROOT / "raw" / (a.device + "-" + a.key + "-ov" + a.suffix)
    dst.mkdir(parents=True, exist_ok=False)
    gpu = ov.Core().get_property("GPU", "FULL_DEVICE_NAME")
    meta = dict(
        utc=stamp(),
        device=a.device,
        os=platform.platform(),
        model_key=a.key,
        revision=cfg["revision"],
        files=files,
        engine="OpenVINO GenAI",
        version=gen.__version__,
        core=ov.__version__,
        gpu=gpu,
        device_type="GPU",
        memory_before_mib=memory_mb(),
        settings=dict(
            cache_size=a.cache,
            max_num_batched_tokens=1024,
            max_num_seqs=16,
            enable_prefix_caching=False,
            do_sample=False,
            apply_chat_template=False,
        ),
    )
    info(dst / "run.json", **meta)
    with (dst / "worker.log").open("w") as log:

        def record(*args):
            print(stamp(), *args, flush=True)
            print(stamp(), *args, file=log, flush=True)

        record("OpenVINO", gen.__version__, "ContinuousBatchingPipeline on GPU", gpu)
        driver = Driver(folder, a.cache)
        record("ready", memory_mb(), "MiB free")
        p = fit(driver.tok, 0, 0, a.key)
        calibration = driver.batch([p], [0], 8)[0]
        delta = calibration["usage"]["prompt_tokens"] - PREFILL
        if abs(delta) > 4:
            raise ValueError(f"unexpected special token count {delta}")
        record("prompt special token adjustment", delta)
        prompts = [fit(driver.tok, i, delta, a.key) for i in range(8)]
        (dst / "prompts.json").write_text(json.dumps(prompts, indent=2) + "\n")
        with (dst / "trace.jsonl").open("x", encoding="utf-8") as trace:
            for rep in range(-1, 5):
                for c in [1, 2, 4, 8] if rep < 0 or rep % 2 == 0 else [8, 4, 2, 1]:
                    guard()
                    n = 32 if rep < 0 else OUTPUT
                    indices = [(i + max(0, rep)) % 8 for i in range(c)]
                    row = dict(utc=stamp(), model=folder.name, c=c, rep=rep, cap=n)
                    streams = driver.batch(prompts, indices, n)
                    row.update(streams=streams, **metrics(streams))
                    print(json.dumps(row, separators=(",", ":")), file=trace, flush=True)
                    if any(s["usage"]["prompt_tokens"] != PREFILL for s in streams):
                        raise ValueError("prompt length")
                    if min(row["counts"]) < 0.7 * (n - 1):
                        raise ValueError("insufficient overlap")
                    record(a.key, "rep", rep, "C", c, round(row["decode_tps"], 2), "tok/s", row["counts"])
        record("complete", dst.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("device", choices=["alpha", "beta"])
    p.add_argument("key", choices=MODELS)
    p.add_argument("--suffix", default="")
    p.add_argument(
        "--cache",
        type=int,
        choices=[0, 1, 3],
        default=None,
        help="1 or 3 GB, or 0 for OpenVINO on-demand block allocation",
    )
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    if args.cache is None:
        args.cache = 0 if args.key in ("gemma12", "qwen27") else 1
        if args.key == "gemma12" and args.device == "beta":
            args.cache = 3
    main(args)
