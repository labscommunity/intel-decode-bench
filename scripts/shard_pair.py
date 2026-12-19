"""Measure Cascadia on idle PTL 1 or on PTL 1 and PTL 2. Use SSH for control."""

import argparse
import base64
import ipaddress
import json
from contextlib import contextmanager, nullcontext
import re
import subprocess
import time
import uuid

from measure import request, cohort, metrics, stamp, OUTPUT, PREFILL
from workloads import read
from shard_extra import read_packet
from stage import MODELS, ROOT

API = 19273
TAIL = 19275
REPEATS = 5


def quote_ps(command):
    return (
        "powershell.exe -NoLogo -NonInteractive -NoProfile -EncodedCommand "
        + base64.b64encode(command.encode("utf-16le")).decode()
    )


@contextmanager
def worker(alias, rank, engine, session, tree, log, mesh, single=False):
    if not all(re.fullmatch("[A-Za-z0-9_][A-Za-z0-9_.-]*", s) for s in [alias, tree, session]):
        raise ValueError("use plain SSH aliases and directory names")
    script = f"{session}/shard_worker.py {rank} {engine} {session} {tree}"
    if single:
        script += " --single"
    if mesh:
        script += f" --mesh {mesh[rank]} {mesh[1 - rank]}"
    args = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=12",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=8",
        "-o",
        "ServerAliveCountMax=3",
    ]
    tail = f"127.0.0.1:{TAIL}:127.0.0.1:{TAIL}"
    if rank == 1:
        cmd = quote_ps(
            'Set-Location "$HOME/intel-decode-bench" -ErrorAction Stop; & .\\py\\python.exe -u '
            + script
            + "; exit $LASTEXITCODE"
        )
        if not mesh:
            args += ["-L", tail]
    else:
        cmd = "cd intel-decode-bench && exec python3 -u " + script
        args += ["-L", f"127.0.0.1:{API}:127.0.0.1:{API}"]
        if not mesh and not single:
            args += ["-R", tail]
    with log.open("xb") as out:
        p = subprocess.Popen(
            args + [alias, cmd], stdin=subprocess.PIPE, stdout=out, stderr=subprocess.STDOUT
        )
        try:
            yield p
        finally:
            if p.poll() is None:
                try:
                    p.stdin.write(b"X\n")
                    p.stdin.close()
                except BrokenPipeError:
                    pass
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    p.terminate()
                    p.wait(timeout=20)


def guard(*procs):
    if (ROOT / "PAUSE").exists():
        raise RuntimeError("controller PAUSE")
    if any(p.poll() is not None for p in procs if p is not None):
        raise RuntimeError("a rank exited, see the per-rank logs")


def wait_for_api(tail, head):
    for _ in range(600):
        guard(tail, head)
        try:
            with request(API, "/v1/models", timeout=3) as result:
                return json.load(result)["data"][0]["id"]
        except OSError:
            time.sleep(1)
    raise TimeoutError("API not ready")


def engine_counts(logfile):
    plain = re.sub(r"\x1b\[[0-9;]*m", "", logfile.read_text(errors="replace"))
    return [int(n) for n in re.findall(r"\bprompt_tokens=(\d+)", plain)]


def mesh_address(alias):
    if not re.fullmatch("[A-Za-z0-9_][A-Za-z0-9_.-]*", alias):
        raise ValueError("SSH alias required")
    cfg = subprocess.check_output(["ssh", "-G", alias], stderr=subprocess.DEVNULL, text=True)
    return ipaddress.IPv4Address(next(r.split()[1] for r in cfg.splitlines() if r.startswith("hostname ")))


def capture(a):
    if a.single and (a.ptl2 or a.direct or a.key == "llama70"):
        raise ValueError("single PC controls require just PTL 1 and a fitting model")
    if not a.single and not a.ptl2:
        raise ValueError("second PC required for pairs")
    if a.ptl1 == a.ptl2:
        raise ValueError("two different physical PCs required")
    if a.chat and (a.key != "qwen14" or not (a.single or a.direct)):
        raise ValueError("chat control requires Qwen3 14B on PTL 1 or the peer pair")
    packet = read_packet() if a.key == "llama70" else read(a.key, chat=a.chat)
    engine = "qwen35" if a.key in ("qwen27", "qwen35") else "ov-runtime"
    folder = (
        ROOT
        / ".work"
        / "sharded"
        / (a.key + ("-chat" if a.chat else "") + ("-local-" if a.single else "-") + uuid.uuid4().hex[:10])
    )
    folder.mkdir(parents=True)
    print("Staging", folder.name, flush=True)
    tlog = folder / "rank1.log"
    mesh = [mesh_address(d) for d in (a.ptl1, a.ptl2)] if a.direct else None
    second = nullcontext() if a.single else worker(a.ptl2, 1, engine, a.session, a.tree, tlog, mesh)
    with second as tail:
        if tail:
            for _ in range(240):
                guard(tail)
                if b"BENCH_STAGE" in tlog.read_bytes():
                    break
                time.sleep(0.5)
            else:
                raise TimeoutError("tail did not pass preflight")
        with worker(a.ptl1, 0, engine, a.session, a.tree, folder / "rank0.log", mesh, a.single) as head:
            model = wait_for_api(tail, head)
            meta = dict(
                key=a.key,
                engine=engine,
                model=model,
                utc=stamp(),
                stages=1 if a.single else 2,
                transport="local" if a.single else "peer" if mesh else "controller",
                ir_revision=packet["ir_revision"],
                input_ids_sha256=packet["input_ids_sha256"],
                prompt_sha256=packet["prompt_sha256"],
                source_revision=packet["source_revision"],
            )
            if a.chat:
                meta["chat"] = True
            print("Ready", stamp(), model, flush=True)
            (folder / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
            with (folder / "trace.jsonl").open("x", encoding="utf-8") as f:
                for rep in range(-1, REPEATS):
                    guard(tail, head)
                    count = 32 if rep < 0 else OUTPUT
                    streams = cohort(API, model, packet["prompts"], [max(0, rep)], count)
                    # The v0.2.7 multi-rank API can return 0 for prompt_tokens.
                    # Preserve the literal API response and reconcile each request to its worker log.
                    counts = engine_counts(folder / "rank0.log")
                    r = dict(
                        rep=rep,
                        utc=stamp(),
                        cap=count,
                        c=1,
                        streams=streams,
                        **metrics(streams),
                        engine_prompt_tokens=counts[-1] if counts else None,
                    )
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                    s = streams[0]
                    print(
                        stamp(),
                        rep,
                        s["usage"],
                        round(r["decode_tps"], 3),
                        repr(s["output"][:45]),
                        flush=True,
                    )
                    expected = PREFILL + (5 if engine == "qwen35" else 0)
                    if (
                        s["usage"]["prompt_tokens"] not in (0, expected)
                        or counts != [expected] * (rep + 2)
                        or len(s["token_us"]) != count
                        or not s["output"].strip()
                    ):
                        raise RuntimeError("invalid token counts or output")
                    guard(tail, head)
    print("Finished", folder.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=[*MODELS, "llama70"])
    p.add_argument("--ptl1", required=True)
    p.add_argument("--ptl2")
    p.add_argument("--chat", action="store_true", help="Use the pinned Qwen3 14B one-turn chat packet")
    p.add_argument("--single", action="store_true", help="Control on PTL 1 with the same API and engine")
    p.add_argument("--tree", required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--direct", action="store_true", help="Send activations between the two Tailscale peers")
    capture(p.parse_args())
