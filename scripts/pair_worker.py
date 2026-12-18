"""One end of a controlled two-PC experiment, launched only by the controller."""

import argparse
import os
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import execute


def hold(port, dst, grid, repeats, model, guard):
    end = threading.Event()

    def read_command():
        try:
            os.read(0, 1)
        finally:
            end.set()

    threading.Thread(target=read_command, daemon=True).start()
    print("PAIR_READY", flush=True)
    deadline = time.monotonic() + 2100
    while not end.wait(0.5):
        guard()
        if time.monotonic() >= deadline:
            raise TimeoutError("paired worker time limit")


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("device", choices=["alpha", "beta"])
    pa.add_argument("key", choices=["qwen14", "qwen30", "oss20"])
    pa.add_argument("pair")
    args = pa.parse_args()
    if not re.fullmatch("[a-f0-9]{12}", args.pair):
        raise ValueError("invalid pair identifier")
    args.port = 18835
    args.download = False
    args.cache = 1
    args.grid = "1,2,4,8"
    args.repeats = 5
    args.suffix = "-pair-" + args.pair
    execute(args, hold)
