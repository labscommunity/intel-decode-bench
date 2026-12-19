"""Measure Panther Lake Machines 1 and 2 concurrently through two private, loopback-only SSH forwards."""

import argparse
import base64
import json
import re
import secrets
import socket
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

from analyze import (
    ENGINE,
    GRID,
    MODELS,
    OUTPUT,
    REPEATS,
    ROOT,
    csv_write,
    require,
    validate_cohort,
    validate_timeline,
)
from measure import NS, metrics, request, stamp, stream_one, text

from workloads import PAIR_KEYS, read

HOSTS = ["alpha", "beta"]
SSH = [
    "-o",
    "BatchMode=yes",
    "-o",
    "StrictHostKeyChecking=yes",
    "-o",
    "ConnectTimeout=15",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=3",
]


# Longer gpt-oss setup absorbs the observed difference in time to first token.
# The overlap requirement and all timed cohorts remain identical across models.
def warm_tokens(model):
    return 192 if model == MODELS["oss20"]["repo"].split("/")[1] else 64


FOLDER = ROOT / "raw/pairs"


def command(device, key, session):
    script = f"scripts/pair_worker.py {device} {key} {session}"
    if device == "alpha":
        return "cd intel-decode-bench && exec python3 -u " + script
    ps = (
        'Set-Location "$HOME/intel-decode-bench" -ErrorAction Stop; & .\\py\\python.exe -u '
        + script
        + "; exit $LASTEXITCODE"
    )
    return (
        "powershell.exe -NoProfile -NonInteractive -EncodedCommand "
        + base64.b64encode(ps.encode("utf-16le")).decode()
    )


@contextmanager
def serve(alias, dev, key, session, local, logfile):
    require(re.fullmatch("[A-Za-z0-9_][A-Za-z0-9_.-]*", alias), "SSH alias required")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", local))
    forward = f"127.0.0.1:{local}:127.0.0.1:18835"
    with logfile.open("wb") as log:
        child = subprocess.Popen(
            [
                "ssh",
                *SSH,
                "-T",
                "-o",
                "ExitOnForwardFailure=yes",
                "-L",
                forward,
                alias,
                command(dev, key, session),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.PIPE,
        )
        try:
            yield child
        finally:
            if child.poll() is None:
                try:
                    child.stdin.write(b"X\n")
                    child.stdin.close()
                except BrokenPipeError:
                    pass
                try:
                    child.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    child.wait(10)


def indices(count, rep):
    return [(j + max(0, rep)) % max(8, count) for j in range(count)]


def measure(ports, model, prompts, rep, c):
    tasks = indices(2 * c, rep)
    n = warm_tokens(model) if rep < 0 else OUTPUT
    gate = threading.Barrier(len(tasks))
    row = dict(utc=stamp(), model=model, rep=rep, c=len(tasks), per_pc=c, cap=n)
    with ThreadPoolExecutor(max_workers=len(tasks)) as clients:
        start = NS()
        results = [
            clients.submit(stream_one, ports[j // c], model, prompts[i], i, n, gate, start)
            for j, i in enumerate(tasks)
        ]
        streams = [dict(f.result(), device=HOSTS[j // c]) for j, f in enumerate(results)]
    row.update(streams=streams, **metrics(streams))
    return row


def check_row(row, model):
    per_pc = row["per_pc"]
    c = row["c"]
    require(per_pc in GRID and c == 2 * per_pc, "paired stream counts")
    require(
        [s["device"] for s in row["streams"]] == [d for d in HOSTS for _ in range(per_pc)],
        "paired assignments",
    )
    return validate_cohort(
        row, model, grid=[2 * x for x in GRID], warm=warm_tokens(model), assignment=indices(c, row["rep"])
    )


def verify_worker(folder, dev, key):
    info = json.loads((folder / dev / "run.json").read_text())
    log = (folder / dev / "worker.log").read_text()
    release = ENGINE["releases"]["linux" if dev == "alpha" else "windows"]
    cfg = MODELS[key]
    require(("Linux" if dev == "alpha" else "Windows") in info["os"], "paired worker platform")
    require(
        info["model_key"] == key and info["device"] == dev and info["revision"] == cfg["revision"],
        "worker identity",
    )
    require(
        info["engine"] == "cascadia " + ENGINE["tag"][1:]
        and info["archive_sha256"] == release["sha256"]
        and info["exe_sha256"] == release["exe_sha256"],
        "worker release",
    )
    require(
        info["files"] == {k: f.get("sha256", f.get("git")) for k, f in cfg["files"].items()},
        "paired IR mismatch",
    )
    require(
        "ContinuousBatchingPipeline on GPU" in log and "continuous-batching warmup ok" in log,
        "GPU not ready",
    )
    flags = info["flags"]
    for name, value in {
        "--api": "127.0.0.1:18835",
        "--listen": "127.0.0.1:18836",
        "--engine": "ov-genai",
        "--device": "GPU",
        "--cb-cache-size": "1",
        "--cb-max-num-seqs": "16",
        "--cb-max-batched-tokens": "1024",
        "--cb-prefix-caching": "false",
        "--total": "1",
        "--rank": "0",
    }.items():
        require(flags.count(name) == 1 and flags[flags.index(name) + 1] == value, "worker " + name)
    require(
        "--cb" in flags and "--draft-model" not in flags and "--prompt-lookup" not in flags,
        "worker flags",
    )
    count = [int(x) for x in re.findall(r"cb task done [^\n]+?\btokens=(\d+)\b", log)]
    require(
        count.count(OUTPUT) == sum(GRID) * REPEATS
        and count.count(warm_tokens(cfg["repo"].split("/")[1])) == sum(GRID),
        "server completions",
    )


def verify(folder, points):
    key = folder.name
    packet = read(key, paired=True)
    setup = json.loads((folder / "run.json").read_text())
    require(
        setup["key"] == key
        and setup["devices"] == HOSTS
        and setup["transport"] == "SSH local forwards to Cascadia loopback"
        and setup["clock"] == "controller_perf_counter_ns"
        and setup["warmup"] == warm_tokens(MODELS[key]["repo"].split("/")[1])
        and setup["repeats"] == REPEATS
        and setup["prompt_sha256"] == packet["prompt_sha256"]
        and setup["input_ids_sha256"] == packet["input_ids_sha256"],
        "paired measurement setup",
    )
    for dev in HOSTS:
        verify_worker(folder, dev, key)
    prompts = json.loads((folder / "prompts.json").read_text())
    require(
        prompts == packet["prompts"],
        "paired prompt suite",
    )
    for i, p in enumerate(prompts):
        require(any(text(i, pad) == p for pad in range(361)), "unexpected additional prompt")
    rows = [json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()]
    expected = [(r, c) for r in range(-1, REPEATS) for c in (GRID if r < 0 or r % 2 == 0 else GRID[::-1])]
    require([(r["rep"], r["per_pc"]) for r in rows] == expected, "incomplete paired run")
    validate_timeline(rows, setup)
    trials = []
    for row in rows:
        m = check_row(row, MODELS[key]["repo"].split("/")[1])
        n = row["per_pc"]
        seconds = (m["end_us"] - m["start_us"]) / 1e6
        trials.append(
            dict(
                key=key,
                per_pc=n,
                requests=n * 2,
                repeat=row["rep"],
                utc=row["utc"],
                alpha_tps=sum(m["counts"][:n]) / seconds,
                beta_tps=sum(m["counts"][n:]) / seconds,
                total_tps=m["decode_tps"],
                wall_tps=m["wall_tps"],
                common_seconds=seconds,
                shared_tokens=sum(m["counts"]),
                first_token_skew_ms=(m["start_us"] - min(s["token_us"][0] for s in row["streams"])) / 1000,
                min_overlap=min(m["counts"]) / (row["cap"] - 1),
            )
        )
    summary = []
    for n in GRID:
        base = {
            p["device"]: p["decode_tps"]
            for p in points
            if p["device"] in HOSTS and p["key"] == key and p["concurrency"] == n
        }
        require(set(base) == set(HOSTS), "no isolated comparison")
        rates = [r["total_tps"] for r in trials if r["per_pc"] == n and r["repeat"] >= 0]
        require(len(rates) == REPEATS, "wrong paired repeat count")
        median = statistics.median(rates)
        summary.append(
            dict(
                key=key,
                per_pc=n,
                total_concurrency=2 * n,
                repeats=len(rates),
                requests=2 * n * len(rates),
                generated_tokens=2 * n * len(rates) * OUTPUT,
                paired_tps=median,
                min_tps=min(rates),
                max_tps=max(rates),
                isolated_alpha=base["alpha"],
                isolated_beta=base["beta"],
                projected=sum(base.values()),
                ratio=median / sum(base.values()),
            )
        )
    return summary, trials


def scores(points):
    summaries = []
    trials = []
    for path in sorted(FOLDER.glob("*/run.json")):
        s, t = verify(path.parent, points)
        summaries += s
        trials += t
    if summaries:
        csv_write(ROOT / "derived/paired.csv", summaries, device="+".join(HOSTS))
        csv_write(ROOT / "derived/paired-cohorts.csv", trials, device="+".join(HOSTS))
    else:
        require(
            not any((ROOT / "derived" / f).exists() for f in ("paired.csv", "paired-cohorts.csv")),
            "stale paired data",
        )
    return summaries


def acquire(a):
    # No shell interpolation of aliases. Two complete model replicas receive disjoint work.
    from analyze import collect

    points, _ = collect()
    key = a.key
    session = secrets.token_hex(6)
    dest = FOLDER / key
    require(not dest.exists(), "paired run already present")
    aliases = dict(alpha=a.alpha, beta=a.beta)
    require(a.alpha != a.beta, "need distinct machines")
    folder = ROOT / ".work/pair" / session / key
    folder.mkdir(parents=True)
    ports = [18945, 18946]
    packet = read(key, paired=True)
    setup = dict(
        utc=stamp(),
        prompt_sha256=packet["prompt_sha256"],
        input_ids_sha256=packet["input_ids_sha256"],
        key=key,
        devices=HOSTS,
        transport="SSH local forwards to Cascadia loopback",
        clock="controller_perf_counter_ns",
        warmup=warm_tokens(MODELS[key]["repo"].split("/")[1]),
        repeats=REPEATS,
    )
    (folder / "run.json").write_text(json.dumps(setup, indent=2) + "\n", encoding="utf-8", newline="\n")
    model = MODELS[key]["repo"].split("/")[1]
    logs = [folder.parent / (d + ".log") for d in HOSTS]
    print("Paired capture", session, folder.name, flush=True)
    with ExitStack() as workers:
        children = [
            workers.enter_context(serve(aliases[d], d, key, session, ports[i], logs[i]))
            for i, d in enumerate(HOSTS)
        ]
        deadline = time.monotonic() + 940
        while not all("PAIR_READY" in f.read_text(errors="replace") for f in logs):
            if any(p.poll() is not None for p in children):
                raise RuntimeError("worker did not start, review logs")
            if time.monotonic() > deadline:
                raise TimeoutError("paired startup")
            time.sleep(1)
        for port in ports:
            with request(port, "/v1/models", timeout=15) as r:
                require(json.load(r)["data"][0]["id"] == model, "unexpected forwarded server")
        prompts = packet["prompts"]
        (folder / "prompts.json").write_text(
            json.dumps(prompts, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        with (folder / "trace.jsonl").open("x", encoding="utf-8", newline="\n") as trace:
            for rep in range(-1, REPEATS):
                for n in GRID if rep < 0 or rep % 2 == 0 else GRID[::-1]:
                    require(
                        not (ROOT / "PAUSE").exists() and all(p.poll() is None for p in children),
                        "paired stop",
                    )
                    row = measure(ports, model, prompts, rep, n)
                    print(json.dumps(row, separators=(",", ":")), file=trace, flush=True)
                    check_row(row, model)
                    print(
                        stamp(),
                        key,
                        "rep",
                        rep,
                        "per PC",
                        n,
                        round(row["decode_tps"], 2),
                        row["counts"],
                        flush=True,
                    )
    require(all(p.returncode == 0 for p in children), "verify remote worker shutdown")
    for dev in HOSTS:
        target = folder / dev
        target.mkdir()
        remote = aliases[dev] + ":intel-decode-bench/raw/" + dev + "-" + key + "-pair-" + session + "/"
        subprocess.run(
            ["scp", "-q", *SSH, remote + "worker.log", remote + "run.json", str(target) + "/"], check=True
        )
        for file in target.iterdir():
            data = file.read_text(encoding="utf-8-sig")
            from import_run import scrub_log

            data = scrub_log(data)
            file.write_text(data, encoding="utf-8", newline="\n")
    stats, _ = verify(folder, points)
    dest.parent.mkdir(parents=True, exist_ok=True)
    folder.rename(dest)
    print("Verified paired run", key, [round(x["paired_tps"], 2) for x in stats])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=PAIR_KEYS)
    p.add_argument("--alpha", required=True, help="SSH alias for Panther Lake Machine 1 (Ubuntu)")
    p.add_argument("--beta", required=True, help="SSH alias for Panther Lake Machine 2 (Windows 11)")
    acquire(p.parse_args())
