"""Guard a single Cascadia worker, either standalone or in a two-PC pipeline."""

import argparse
import contextlib
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import select
import socket
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run import guard
from stage import ENGINE, ROOT, WIN

BUSY = {
    "ovms",
    "ollama",
    "cascadia",
    "cascadia-node",
    "cascadia-node-acrow",
    "llama-server",
    "vllm",
    "runner.worker",
    "rustc",
    "llama-cli",
    "llama-bench",
}


def check(child=None):
    guard()
    if WIN:
        if subprocess.run(["quser.exe"], capture_output=True).returncode == 0:
            raise RuntimeError("interactive user")
        rows = subprocess.check_output(["tasklist.exe", "/fo", "csv", "/nh"], text=True, errors="ignore")
        tasks = [
            (r.split('","')[0].lstrip('"').lower().removesuffix(".exe"), int(r.split('","')[1]))
            for r in rows.splitlines()
            if '","' in r
        ]
    else:
        rows = subprocess.check_output(["ps", "-e", "-o", "pid=,comm="], text=True)
        tasks = [(r.split(None, 1)[1], int(r.split()[0])) for r in rows.splitlines() if r.strip()]
        # This lab has an old console session. Stop on new interactive terminal activity.
        if any(
            x.split()[1].startswith("pts/")
            for x in subprocess.check_output(["who"], text=True).splitlines()
            if x.split()
        ):
            raise RuntimeError("interactive terminal")
        usage = subprocess.run(["fuser", "/dev/dri/renderD128"], capture_output=True, text=True)
        if set(usage.stdout.split()) - {str(child)}:
            raise RuntimeError("another render client")
    for name, pid in tasks:
        if pid not in (os.getpid(), child) and name in BUSY:
            raise RuntimeError("other workload present")


def interstage(rank, endpoints, ready, stop):
    """One activation stream between exactly these two tailnet identities.

    PTL 2 initiates the connection. Both Cascadia workers stay on loopback.
    The head accepts one connection, then closes the listening socket.
    """
    local, peer = [ipaddress.IPv4Address(v) for v in endpoints]
    if local == peer or any(v not in ipaddress.ip_network("100.64.0.0/10") for v in (local, peer)):
        raise ValueError("two distinct Tailscale IPv4 addresses required")
    local, peer = str(local), str(peer)

    def connect(address):
        limit = time.monotonic() + 55
        while not stop.is_set():
            try:
                return socket.create_connection(address, timeout=5)
            except (ConnectionRefusedError, TimeoutError):
                if time.monotonic() >= limit:
                    raise
                stop.wait(0.25)
        raise ConnectionAbortedError("capture closed")

    try:
        with contextlib.ExitStack() as stack:
            if rank == 0:
                with socket.create_server((local, 19276), backlog=1) as listener:
                    listener.settimeout(65)
                    conn, addr = listener.accept()
                    mesh = stack.enter_context(conn)
                    if addr[0] != peer:
                        raise ConnectionRefusedError("unexpected peer")
                with socket.create_server(("127.0.0.1", 19275), backlog=1) as head:
                    head.settimeout(90)
                    ready.set()
                    inner = stack.enter_context(head.accept()[0])
            else:
                ready.set()
                mesh = stack.enter_context(connect((peer, 19276)))
                if mesh.getsockname()[0] != local:
                    raise ConnectionError("unexpected interface")
                inner = stack.enter_context(connect(("127.0.0.1", 19275)))
            for sock in [mesh, inner]:
                sock.settimeout(120)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print("BENCH_LINK", rank, flush=True)
            while not stop.is_set():
                for sock in select.select([mesh, inner], [], [], 1)[0]:
                    data = sock.recv(262144)
                    if not data:
                        print("BENCH_LINK_END", "peer" if sock is mesh else "worker", flush=True)
                        return
                    (mesh if sock is inner else inner).sendall(data)
    finally:
        stop.set()


def serve(a):
    if not all(re.fullmatch("[a-zA-Z0-9_-]+", s) for s in [a.session, a.tree]):
        raise ValueError("invalid path component")
    if a.single and (a.rank or a.mesh):
        raise ValueError("single PC control requires local rank zero")
    directory = ROOT / a.session
    if not (directory / a.tree).is_dir():
        raise ValueError("missing stage data")
    os.chdir(directory)
    stop = threading.Event()

    def disconnect():
        try:
            os.read(0, 1)
        finally:
            stop.set()

    threading.Thread(target=disconnect, daemon=True).start()
    check()
    exe = next((ROOT / "rt").rglob("cascadia.exe" if WIN else "cascadia"))
    expected = ENGINE["releases"]["windows" if WIN else "linux"]["exe_sha256"]
    if hashlib.sha256(exe.read_bytes()).hexdigest() != expected:
        raise ValueError("worker digest mismatch")
    for port in [19275] if a.rank else [19273, 19274]:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    flags = [
        "worker",
        "--rank",
        str(a.rank),
        "--total",
        "1" if a.single else "2",
        "--model",
        a.tree,
        "--engine",
        a.engine,
        "--device",
        "GPU",
        "--listen",
        f"127.0.0.1:{19274 + a.rank}",
    ]
    if not a.rank:
        if not a.single:
            flags += ["--next", "127.0.0.1:19275"]
        elif a.engine == "qwen35":
            flags += ["--prefix-cache-gb", "0"]
        flags += ["--api", "127.0.0.1:19273"]
    env = os.environ.copy()
    if not WIN:
        env["LD_LIBRARY_PATH"] = str(ROOT / "rt/lib")
    print("BENCH_STAGE", json.dumps(dict(rank=a.rank, exe_sha256=expected, flags=flags)), flush=True)
    if a.mesh:
        ready = threading.Event()
        threading.Thread(target=interstage, args=(a.rank, a.mesh, ready, stop), daemon=True).start()
        while not ready.wait(0.2):
            if stop.is_set():
                raise RuntimeError("activation link unavailable")
    with subprocess.Popen(
        [str(exe), *flags], env=env, stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT
    ) as proc:
        try:
            end = time.monotonic() + 1800
            while not stop.wait(2):
                if proc.poll() is not None:
                    raise RuntimeError(f"worker exited {proc.returncode}")
                if time.monotonic() > end:
                    raise TimeoutError("benchmark deadline")
                check(proc.pid)
        finally:
            # With a loader failure, the worker may close its socket before stderr flushes.
            # Give the process a moment to finish reporting the original problem.
            if proc.poll() is None and stop.is_set() and a.mesh:
                try:
                    proc.wait(timeout=0.6)
                except subprocess.TimeoutExpired:
                    pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            else:
                print("BENCH_EXIT", proc.returncode, flush=True)
            print("BENCH_STOP", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rank", type=int, choices=[0, 1])
    p.add_argument("engine", choices=["qwen35", "ov-runtime"])
    p.add_argument("session")
    p.add_argument("tree")
    p.add_argument("--single", action="store_true")
    p.add_argument("--mesh", nargs=2)
    serve(p.parse_args())
