"""One worker process at a time. Serve on loopback and tear down only our child."""

import argparse
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure import LOAD_CACHE, LOAD_GRID, request, run, stamp
from stage import ENGINE, MODELS, ROOT, WIN, stage, verify


def memory_mb():
    if WIN:
        import ctypes

        data = (ctypes.c_uint64 * 8)()
        data[0] = ctypes.sizeof(data)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(data):
            raise OSError("memory status")
        return data[2] // (1 << 20)
    return (
        int(
            next(
                x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:")
            ).split()[1]
        )
        // 1024
    )


def guard():
    if (ROOT / "PAUSE").exists():
        raise RuntimeError("PAUSE flag")
    if memory_mb() < 1800:
        raise RuntimeError("available system memory below 1800 MiB")


_watch = None


def check_idle(supervisor=None):
    if WIN:
        data = subprocess.check_output(["tasklist.exe", "/fo", "csv", "/nh"], text=True, errors="replace")
        procs = {row.split(",")[0].strip('"').lower().removesuffix(".exe") for row in data.splitlines()}
    else:
        procs = set(subprocess.check_output(["ps", "-e", "-o", "comm="], text=True).splitlines())
    busy = procs & {
        "cascadia",
        "ovms",
        "llama-server",
        "ollama",
        "vllm",
        "runner.worker",
        "rustc",
        "cascadia-node",
        "cascadia-node-acrow",
    }
    if supervisor is not None:
        import multiprocessing

        if supervisor is not multiprocessing.parent_process() or not supervisor.is_alive():
            raise RuntimeError("idle supervisor unavailable")
    if supervisor is not None or (_watch is not None and _watch.thread.is_alive()):
        busy -= {"cascadia-node", "ovms"}
    if busy:
        raise RuntimeError("workload present: " + str(busy))
    guard()


def execute(a, client=run):
    os.chdir(ROOT)
    check_idle()
    model, files = stage(a.key, download=a.download)
    cfg = MODELS[a.key]
    dst = ROOT / "raw" / (a.device + "-" + a.key + a.suffix)
    dst.mkdir(parents=True, exist_ok=False)
    exe = next((ROOT / "rt").rglob("cascadia.exe" if WIN else "cascadia"))
    env = os.environ.copy()
    wide = getattr(a, "load_study", False)
    if wide:
        env["CASCADIA_API_MAX_CONCURRENT"] = "64"
    if not WIN:
        env["LD_LIBRARY_PATH"] = str(ROOT / "rt/lib")
    release = ENGINE["releases"]["windows" if WIN else "linux"]
    archive = ROOT / ("cascadia.zip" if WIN else "cascadia.tgz")
    verify(archive, release)
    exe_hash = hashlib.sha256(exe.read_bytes()).hexdigest()
    if exe_hash != release["exe_sha256"]:
        raise ValueError("unexpected worker executable")
    ver = subprocess.check_output([str(exe), "--version"], text=True, env=env).strip()
    if ver != "cascadia " + ENGINE["tag"][1:]:
        raise ValueError(ver)
    flags = [
        "worker",
        "--rank",
        "0",
        "--total",
        "1",
        "--model",
        str(model),
        "--engine",
        "ov-genai",
        "--device",
        "GPU",
        "--api",
        f"127.0.0.1:{a.port}",
        "--listen",
        f"127.0.0.1:{a.port + 1}",
        "--ov-cache-dir",
        str(ROOT / "cache"),
        "--cb",
        "--cb-max-num-seqs",
        "64" if wide else "16",
        "--cb-prefix-caching",
        "false",
        "--cb-max-batched-tokens",
        "4096" if wide else "1024",
        "--cb-cache-size",
        str(a.cache),
    ]
    for port in [a.port, a.port + 1]:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    check_idle()
    mem = memory_mb()
    if (
        sum(v["bytes"] for k, v in cfg["files"].items() if k.endswith(".bin")) / 2**20
        + 1800
        + 1024 * a.cache
        > mem
    ):
        raise RuntimeError(f"not enough free memory ({mem} MiB)")
    info = dict(
        utc=stamp(),
        device=a.device,
        os=platform.platform(),
        model_key=a.key,
        revision=cfg["revision"],
        files=files,
        engine=ver,
        archive_sha256=release["sha256"],
        exe_sha256=exe_hash,
        flags=[s.replace(str(ROOT), "$ROOT").replace(str(model), "$MODEL") for s in flags],
        memory_before_mib=mem,
    )
    if wide:
        info.update(load_study=True, api_max_concurrent=int(env["CASCADIA_API_MAX_CONCURRENT"]))
    if getattr(a, "chat_control", False):
        info["chat_control"] = True
    (dst / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    with (dst / "worker.log").open("wb") as log:
        p = subprocess.Popen([str(exe), *flags], env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            print(stamp(), a.key, "worker started", flush=True)
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline:
                if p.poll() is not None:
                    raise RuntimeError("worker exit " + str(p.returncode))
                guard()
                try:
                    with request(a.port, "/v1/models", timeout=4) as response:
                        if json.load(response)["data"]:
                            break
                except (OSError, ValueError):
                    pass
                time.sleep(2)
            else:
                raise TimeoutError("Cascadia startup timeout")
            print(stamp(), "ready", memory_mb(), "MiB free", flush=True)
            extra = dict(variant="qwen14-chat") if getattr(a, "chat_control", False) else {}
            if wide:
                extra["wide"] = True
            client(a.port, dst, list(map(int, a.grid.split(","))), a.repeats, model.name, guard, **extra)
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
    print(stamp(), "complete", dst.name, flush=True)


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("device", choices=["alpha", "beta", "charlie", "lunar"])
    pa.add_argument("key", choices=MODELS)
    pa.add_argument("--download", action="store_true")
    pa.add_argument("--grid", default="1,2,4,8")
    pa.add_argument("--cache", type=int, default=1)
    pa.add_argument("--repeats", type=int, default=5)
    pa.add_argument("--port", type=int, default=18835)
    pa.add_argument("--suffix", default="")
    pa.add_argument("--chat-control", action="store_true", help="Qwen3 14B prompt sensitivity check")
    pa.add_argument(
        "--load-study", action="store_true", help="8 to 64 requests on Panther Lake Machine 1 (Ubuntu)"
    )
    args = pa.parse_args()
    if args.load_study:
        if args.device != "alpha" or args.key not in LOAD_CACHE or args.chat_control:
            pa.error("larger queues require a Qwen3 control on Panther Lake Machine 1 (Ubuntu)")
        args.suffix = "-load" + args.suffix
        args.grid = ",".join(str(c) for c in LOAD_GRID)
        args.cache = LOAD_CACHE[args.key]
        args.repeats = 5
    if args.chat_control:
        if args.key != "qwen14":
            pa.error("only qwen14 supports the separate chat control")
        args.suffix = "-chat" + args.suffix
    if args.device == "lunar":
        from idle import IdleOnly

        _watch = IdleOnly().start()
    try:
        execute(args)
    finally:
        if _watch is not None:
            _watch.finish()
