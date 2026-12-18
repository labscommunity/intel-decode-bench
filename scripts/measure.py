"""Synchronized streaming decode client. Data and timings stay on the host being timed."""

import argparse
import concurrent.futures
import datetime
import hashlib
import http.client
import json
import os
import threading
import time
from pathlib import Path

NS = time.perf_counter_ns
PREFILL = 512
OUTPUT = 256
LOAD_GRID = (8, 16, 32, 64)
LOAD_CACHE = {"qwen14": 9, "qwen30": 6}
LOAD_WARM = 64
TOPICS = [
    "public gardens",
    "bike lanes",
    "outdoor markets",
    "nature trails",
    "school libraries",
    "street lighting",
    "summer festivals",
    "pet shelters",
    "music lessons",
    "community kitchens",
    "swim classes",
    "youth clubs",
    "historic buildings",
    "wildlife corridors",
    "art studios",
    "playgrounds",
]
CONTEXT = """Local volunteers interviewed residents, walked the site, measured distances and asked the city for prior budgets. The council is deciding how to spend a modest grant. It wants to know which proposals can be done with tools on hand, which ones need outside help, and how people with limited mobility can take part. There is no funding for permanent staff. Neighbors are available on weekends, with fewer volunteers during the winter. The public works team can answer technical questions on the first Monday of each month. Every project should have a plan for maintenance, a way to share progress and a simple measure of whether it is working.

At the first workshop the group agreed to test changes in one location before making a long term commitment. The local school offered to host a meeting and provide space for maps. The library can print forms, collect written comments and share the schedule with families. A community college offered to review the data. A local business offered to donate supplies if the team can make an itemized list. The group needs realistic estimates of effort, a named role for each task and a clear sequence for the work. No one has agreed to donate money. New signs and materials should use plain language. Provide a wide range of ideas, from work that one volunteer can do in an hour to larger projects that need a team. Include a way to test each suggestion and describe a practical next step. Do not quote these notes. Avoid repeating an idea with a different name.

Several residents asked about weekend hours, rain, parking, safety, lighting, transit and cost. For any plan that depends on a permit, list the approvals that need to be checked. For low cost projects, suggest materials that can be used again. Address both short term needs and future upkeep. Include ways to gather feedback from people who could not come to the meeting.\x20
"""
TERMS = " access water time work people health land plans care space light life safe road skills public daily use small tools cost open team home local help hours learn east north green clean site"


def text(i, pad, key=None):
    brief = (
        f"Planning brief {i + 1}. Topic: {TOPICS[i]}.\n"
        + CONTEXT
        + "Additional themes:"
        + " ".join((TERMS * 12).split(" ")[: pad + 1])
        + f"\n\nWrite 100 numbered proposals for {TOPICS[i]}. Use at least three sentences per proposal. Begin the full list now.\n\n1. "
    )
    if key == "qwen14-chat":
        user = brief.removesuffix("\n\n1. ").strip()
        return "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if key == "gemma12":
        # Non-thinking, one user turn from the pinned Gemma 4 template.
        user = brief.removesuffix("\n\n1. ").strip()
        return "<bos><|turn>user\n" + user + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    return brief


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def request(port, path, body=None, timeout=300):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {
        "Authorization": "Bearer " + os.environ.get("BENCH_LOCAL_TOKEN", "dev-token"),
        "Content-Type": "application/json",
    }
    c.request(
        "GET" if body is None else "POST",
        path,
        None if body is None else json.dumps(body).encode(),
        headers,
    )
    r = c.getresponse()
    if r.status != 200:
        raise ValueError(f"{r.status} " + r.read(500).decode(errors="replace"))
    return r


def query(port, model, prompt, count, stream):
    body = dict(model=model, prompt=prompt, max_tokens=count, temperature=0, stream=stream)
    if stream:
        body["stream_options"] = {"include_usage": True}
    return request(port, "/v1/completions", body)


def calibrate(port, model, i, variant=None):
    # Fit via the runtime tokenizer, without relying on a chat template or estimated token counts.
    pad = 60
    for _ in range(6):
        p = text(i, pad, variant)
        n = json.load(query(port, model, p, 1, False))["usage"]["prompt_tokens"]
        if n == PREFILL:
            return p
        pad += PREFILL - n
        if not 0 <= pad <= 360:
            break
    raise ValueError(f"cannot calibrate {model} stream {i}, last count {n}")


def stream_one(port, model, prompt, i, count, start_gate, origin):
    start_gate.wait(timeout=30)
    t0 = NS()
    events = []
    chunks = []
    usage = None
    finish = None
    done = False
    with query(port, model, prompt, count, True) as r:
        while True:
            line = r.readline()
            at = NS()
            if not line:
                break
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            msg = json.loads(data)
            if "error" in msg:
                raise ValueError(msg["error"])
            if msg.get("usage"):
                usage = msg["usage"]
            if not msg.get("choices"):
                continue
            ch = msg["choices"][0]
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            chunks.append(ch.get("text", ""))
            # Cascadia's n_tokens is the per-event increment. Never equate arbitrary SSE frames to tokens.
            n = msg["n_tokens"]
            if n == 1:
                events.append((at - origin) // 1000)
            elif n != 0:
                raise ValueError(f"non-unit token increment {n}")
    if not done or not usage or usage["completion_tokens"] != len(events):
        raise ValueError("SSE/usage mismatch")
    out = "".join(chunks)
    return dict(
        i=i,
        start_us=(t0 - origin) // 1000,
        token_us=events,
        end_us=(NS() - origin) // 1000,
        usage=usage,
        finish=finish,
        output_sha256=hashlib.sha256(out.encode()).hexdigest(),
        output=out,
    )


def metrics(streams):
    start = max(s["token_us"][0] for s in streams)
    end = min(s["token_us"][-1] for s in streams)
    if end <= start:
        raise ValueError("no shared decode window")
    counts = [sum(start < t <= end for t in s["token_us"]) for s in streams]
    if min(counts) < 1:
        raise ValueError("empty stream intersection")
    ms = [(s["token_us"][0] - s["start_us"]) / 1000 for s in streams]
    e2e = (
        sum(len(s["token_us"]) for s in streams)
        * 1e6
        / (max(s["end_us"] for s in streams) - min(s["start_us"] for s in streams))
    )
    return dict(
        decode_tps=sum(counts) * 1e6 / (end - start),
        start_us=start,
        end_us=end,
        counts=counts,
        wall_tps=e2e,
        ttft_ms=ms,
    )


def cohort(port, model, prompts, indices, count):
    gate = threading.Barrier(len(indices))
    origin = NS()
    with concurrent.futures.ThreadPoolExecutor(len(indices)) as pool:
        fs = [pool.submit(stream_one, port, model, prompts[i], i, count, gate, origin) for i in indices]
        return [f.result() for f in fs]


def run(port, folder, grid, repeats, expected_model=None, guard=lambda: None, variant=None, wide=False):
    folder.mkdir(parents=True, exist_ok=True)
    model = json.load(request(port, "/v1/models", timeout=5))["data"][0]["id"]
    if expected_model and expected_model != model:
        raise ValueError(f"unexpected server {model}")
    print(stamp(), model, "calibrating", flush=True)
    if wide and tuple(grid) != LOAD_GRID:
        raise ValueError("wrong load grid")
    prompts = [calibrate(port, model, i, variant) for i in range(8 if wide else max(grid))]
    (folder / "prompts.json").write_text(json.dumps(prompts, indent=2) + "\n", encoding="utf-8")
    with (folder / "trace.jsonl").open("x", encoding="utf-8") as out:
        for rep in range(-1, repeats):
            for c in grid if rep % 2 == 0 or rep < 0 else grid[::-1]:
                guard()
                indices = [(i + max(0, rep)) % len(prompts) for i in range(c)]
                count = (LOAD_WARM if wide else 32) if rep < 0 else OUTPUT
                row = dict(utc=stamp(), model=model, c=c, rep=rep, cap=count)
                try:
                    streams = cohort(port, model, prompts, indices, count)
                    row["streams"] = streams
                    row.update(metrics(streams))
                    if any(
                        s["usage"]["prompt_tokens"] != PREFILL
                        or len(s["token_us"]) != count
                        or not s["output"].strip()
                        for s in streams
                    ):
                        raise ValueError("short output, empty text or prompt length mismatch")
                    if min(row["counts"]) < (count - 1) * 0.70:
                        raise ValueError("insufficient shared decode time")
                except Exception as exc:
                    row["error"] = str(exc)
                    print(json.dumps(row), file=out, flush=True)
                    raise
                print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
                print(
                    row["utc"],
                    model,
                    "rep",
                    rep,
                    "C",
                    c,
                    round(row["decode_tps"], 2),
                    "tok/s",
                    row["counts"],
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--port", type=int, default=18835)
    p.add_argument("--grid", default="1,2,4,8")
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    run(a.port, a.folder, list(map(int, a.grid.split(","))), a.repeats)
