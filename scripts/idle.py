"""Local guard for the pre-inspected Lunar Lake node that already serves a small NPU model."""

import datetime
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "watch"))
import psutil


class IdleOnly:
    def __init__(self):
        self.self = psutil.Process()
        (self.ovms,) = [p for p in psutil.process_iter(["name"]) if p.info["name"].lower() == "ovms.exe"]
        (self.node,) = [
            p for p in psutil.process_iter(["name"]) if p.info["name"].lower() == "cascadia-node.exe"
        ]
        cmd = " ".join(self.ovms.cmdline()).replace("=", " ")
        if "--target_device NPU" not in cmd:
            raise RuntimeError("unexpected server, inspect manually")
        self.io = self.counters()
        self.base = {
            p.pid
            for p in psutil.process_iter(["name"])
            if p.info["name"].lower() in ("python.exe", "pythonw.exe")
        }
        self.last = time.monotonic()
        self.cpu = self.ovms.cpu_times()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def counters(self):
        s = self.ovms.io_counters()
        return s.read_bytes, s.write_bytes

    def busy(self):
        if not self.ovms.is_running() or not self.node.is_running():
            return "service changed"
        if self.counters() != self.io:
            return "OVMS I/O changed"
        if any(c.status != psutil.CONN_LISTEN for c in self.ovms.net_connections(kind="tcp")):
            return "inference connection"
        if psutil.users():
            return "interactive login"
        if psutil.virtual_memory().available < 4 * 1024**3:
            return "low available memory"
        if Path("PAUSE").is_file():
            return "pause requested"
        own = {p.pid for p in self.self.children(recursive=True)}
        for p in psutil.process_iter(["name"]):
            if p.pid in own:
                continue
            name = (p.info["name"] or "").lower()
            if name in ("python.exe", "pythonw.exe") and p.pid not in self.base:
                return "new Python job"
            if name in (
                "runner.worker.exe",
                "rustc.exe",
                "llama-server.exe",
                "ollama.exe",
                "cascadia.exe",
                "vllm.exe",
                "cl.exe",
                "ffmpeg.exe",
            ):
                return "other workload"
        if self.last + 1 <= time.monotonic():
            now = self.ovms.cpu_times()
            if now.user + now.system - self.cpu.user - self.cpu.system > 0.12:
                return "model server CPU activity"
            self.cpu = now
            self.last = time.monotonic()

    def watch(self):
        while not self.done.wait(0.25):
            try:
                issue = self.busy()
            except Exception as e:
                issue = "monitor unavailable: " + type(e).__name__
            if not issue:
                continue
            print(
                datetime.datetime.now(datetime.timezone.utc).isoformat(), "guard stop", issue, flush=True
            )
            # This process starts only our model downloader or our worker. Never touch pre-existing services.
            for proc in self.self.children(recursive=True):
                try:
                    proc.kill()
                except psutil.NoSuchProcess:
                    pass
            os._exit(82)

    def start(self):
        issue = self.busy()
        if issue:
            raise RuntimeError(issue)
        print(
            datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "guard monitoring idle NPU server",
            self.io,
            flush=True,
        )
        self.thread.start()
        for _ in range(12):
            if psutil.cpu_percent(interval=5) > 25:
                raise RuntimeError("busy host")
            if not self.thread.is_alive():
                raise RuntimeError("monitor stopped")
        print(
            datetime.datetime.now(datetime.timezone.utc).isoformat(), "60 s idle check passed", flush=True
        )
        return self

    def finish(self):
        self.done.set()
        self.thread.join()
        print(
            datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "guard finished",
            self.counters(),
            flush=True,
        )
