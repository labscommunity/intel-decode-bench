"""Run direct OpenVINO in a child, with a separate idle-only supervisor on Lunar Lake."""

import argparse
import multiprocessing as mp
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def measure_child(a):
    parent = mp.parent_process()
    if parent is None or not parent.is_alive():
        raise RuntimeError("no supervisor")

    def check_supervisor():
        while True:
            if not parent.is_alive():
                os._exit(82)
            time.sleep(0.25)

    threading.Thread(target=check_supervisor, daemon=True).start()
    import direct

    direct.main(a, supervisor=parent)


def supervise(a):
    os.chdir(ROOT)
    from idle import IdleOnly
    from run import memory_mb
    from stage import MODELS

    # Require space for the IR and generous headroom on the shared machine.
    weight_bytes = sum(f["bytes"] for f in MODELS[a.key]["files"].values())
    if weight_bytes > 16 * 2**30 or memory_mb() * 2**20 < weight_bytes + 9 * 2**30:
        raise RuntimeError("insufficient headroom on shared system")
    guard = IdleOnly().start()
    child = mp.get_context("spawn").Process(target=measure_child, args=(a,))
    try:
        child.start()
        child.join(3600)
        if child.is_alive():
            child.terminate()
            child.join()
            raise TimeoutError("shared node time limit")
        if child.exitcode != 0:
            raise RuntimeError("OpenVINO exited with status " + str(child.exitcode))
        issue = guard.busy()
        if issue:
            raise RuntimeError("guard stop " + issue)
        guard.finish()
    finally:
        if child.is_alive():
            child.terminate()
            child.join()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=["gemma12", "qwen27"])
    p.add_argument("--download", action="store_true")
    p.add_argument("--cache", type=int, choices=[0, 3])
    a = p.parse_args()
    a.device = "lunar"
    if a.cache is None:
        a.cache = 3 if a.key == "gemma12" else 0
    if a.key != "gemma12" and a.cache != 0:
        p.error("unexpected KV budget")
    a.suffix = "-fixed3" if a.cache == 3 else "-dynamic"
    supervise(a)
