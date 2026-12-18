"""Run a bounded CUDA suite, with optional concurrent read-only public weight staging.

No instance, account or API operations. The operator must manage billed time separately.
"""

import argparse
import os
import subprocess
import sys
import time

from reference import GPU, ROOT, device_check, stamp

PRIMARY = ("qwen14", "qwen30", "oss20", "qwen35", "qwen27", "gemma12")
EXTRAS = ("qwen14-load", "qwen30-load", "qwen14-chat")
LOGS = ROOT / "logs"


def parts(slug):
    key, _, track = slug.partition("-")
    if slug not in PRIMARY + EXTRAS:
        raise ValueError("unsupported run")
    extra = {"load": ["--load-study"], "chat": ["--chat-control"], "": []}
    return key, extra[track]


def remaining(until):
    if (ROOT / "PAUSE").exists():
        raise RuntimeError("PAUSE flag")
    seconds = int(until - time.time())
    if seconds < 40:
        raise TimeoutError("end of test window")
    return seconds


def runner(gpu, key, flags, seconds, logfile):
    cmd = [
        "timeout",
        "-k",
        "20s",
        f"{seconds}s",
        sys.executable,
        "-u",
        str(ROOT / "scripts/reference.py"),
        gpu,
        key,
        *flags,
    ]
    with logfile.open("xb") as output:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT).returncode
    if rc:
        print(stamp(), "exit", rc, logfile.name, flush=True)
        return False
    return True


def stage(label, until, models):
    device_check(label)
    for key in models:
        if key not in PRIMARY:
            raise ValueError("stage primary model keys only")
        print(stamp(), "staging", key, flush=True)
        ok = runner(label, key, ["--stage-only"], min(900, remaining(until)), LOGS / (key + "-stage.log"))
        (LOGS / (key + (".ready" if ok else ".failed"))).touch(exist_ok=False)
        print(stamp(), "verified" if ok else "failed", key, flush=True)


def capture(label, until, models, wait_for_stage):
    missing = []
    for slug in models:
        key, flags = parts(slug)
        if wait_for_stage:
            while not (LOGS / (key + ".ready")).exists() and not (LOGS / (key + ".failed")).exists():
                remaining(until)
                time.sleep(3)
            if (LOGS / (key + ".failed")).exists():
                missing.append(slug)
                continue
        seconds = remaining(until)
        if seconds < 150:
            raise TimeoutError("insufficient time for new model")
        print(stamp(), "loading", label, slug, flush=True)
        device_check(label)
        ok = runner(label, key, flags, min(seconds, 1000), LOGS / (slug + ".log"))
        if ok:
            print(stamp(), "verified completion", label + "-" + slug, flush=True)
        else:
            missing.append(slug)
    print(stamp(), "finished", label, "missing", missing, flush=True)
    if missing:
        raise RuntimeError("one or more missing results, see local logs")


def main():
    ps = argparse.ArgumentParser(description=__doc__)
    ps.add_argument("mode", choices=["stage", "capture"])
    ps.add_argument("device", choices=sorted(GPU))
    ps.add_argument("--deadline", type=int, required=True, help="latest UTC Unix timestamp for this job")
    ps.add_argument("--wait-for-stage", action="store_true")
    ps.add_argument("--runs", nargs="+", choices=PRIMARY + EXTRAS)
    a = ps.parse_args()
    os.umask(0o077)
    os.chdir(ROOT)
    LOGS.mkdir(exist_ok=True)
    remaining(a.deadline)
    if a.device == "rtx6000":
        supported = ("qwen14",) if a.mode == "stage" else ("qwen14", "qwen14-chat")
        if a.runs and not set(a.runs) <= set(supported):
            ps.error("the 24 GB Quadro run uses the official Qwen3 14B AWQ release only")
        a.runs = a.runs or supported
    if a.mode == "stage":
        stage(a.device, a.deadline, a.runs or PRIMARY)
    else:
        os.environ.update(
            VLLM_NO_USAGE_STATS="1",
            DO_NOT_TRACK="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            VLLM_WORKER_MULTIPROC_METHOD="spawn",
            OMP_NUM_THREADS="4",
        )
        for variable, folder in [
            ("HF_HOME", "hf"),
            ("VLLM_CACHE_ROOT", "vllm"),
            ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
            ("XDG_CACHE_HOME", "xdg"),
            ("TRITON_CACHE_DIR", "triton"),
        ]:
            p = ROOT / "cache" / folder
            p.mkdir(parents=True, exist_ok=True)
            os.environ[variable] = str(p)
        capture(a.device, a.deadline, a.runs or PRIMARY + EXTRAS, a.wait_for_stage)


if __name__ == "__main__":
    main()
