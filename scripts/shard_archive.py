"""Extract timing-only evidence from the two earlier Cascadia studies.

Run this only to refresh the checked-in records. Normal report builds are offline.
"""

import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import statistics
import subprocess

from analyze import ROOT, require

FOLDER = ROOT / "raw/sharding/archive"
ECG = "b1a610596b2a57aa3e58982e64b789169e054f7f"
INK = "6493ed8d917d195b36589811d7322855ddf17bdb"
RUNS = {
    "one35": ("B5-alpha-whole-gpu-commit85", 1, "q36-35b", 6),
    "two35": ("C1-2nuc-2shard", 2, "q36-35b", 3),
    "three35": ("C2-3nuc-3shard", 3, "q36-35b", 3),
    "three122": ("D4k-122b-3stage-3nuc-clean-keepalive2", 3, "q35-122b", 3),
    "without122": ("K9-122b-3nuc-clean-nokeepalive", 3, "q35-122b", 2),
}


def original(repo, commit, name):
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{commit}:{name}"])


def layer_counts(repo, run, n, model):
    num_layers = 40 if model == "q36-35b" else 48
    if n == 1:
        return [num_layers]
    counts = []
    hosts = ("alpha", "charlie") if n == 2 else ("alpha", "beta", "charlie")
    for rank, host in enumerate(hosts):
        source = f"results/{run}/rank{rank}-{host}/rank{rank}.log"
        log = original(repo, ECG, source)
        found = re.search(rb"compiling stage(\d+) \(layers (\d+)\.\.(\d+)\) on GPU", log)
        require(found, "ECG missing stage")
        stage, start, last = map(int, found.groups())
        require(stage == rank and start == sum(counts) and start <= last, "ECG stage order")
        counts.append(last - start + 1)
    require(sum(counts) == num_layers, "ECG model coverage")
    return counts


def previous_ecg(repo):
    rows = {}
    for name, (run, n, model, repeats) in RUNS.items():
        path = f"results/{run}/bench.jsonl"
        raw = original(repo, ECG, path)
        trials = []
        for r in map(json.loads, raw.splitlines()):
            if r["kind"] != "bench" or r["prompt_id"] != "medium":
                continue
            require(
                r["status"] == 200
                and not r["error"]
                and r["thinking"] == "off"
                and int(r.get("stages") or 1) == n
                and r["model"] == model
                and r["finish"] == "length"
                and r["completion_tokens"] == r["max_tokens"] == 256
                and r["prompt_tokens"] == 975,
                "ECG record",
            )
            trials.append(
                {
                    k: r[k]
                    for k in (
                        "ts",
                        "wall_s",
                        "ttft_s",
                        "prompt_tokens",
                        "completion_tokens",
                        "decode_tok_s",
                    )
                }
            )
        require(len(trials) == repeats, "ECG trial count")
        rows[name] = dict(
            path=path,
            source_sha256=sha256(raw).hexdigest(),
            pcs=n,
            model=model,
            trials=trials,
            layers=layer_counts(repo, run, n, model),
        )
    return dict(commit=ECG, records=rows)


def survey(repo):
    # Retain the token counts and overlapping intervals for each cohort.
    phases = []
    expected = original(repo, INK, "reproduction/results/concurrency.csv")
    curve = {int(r["concurrency"]): r for r in csv.DictReader(io.StringIO(expected.decode()))}
    for streams in (1, 8, 88):
        rates = []
        for variant in "ab":
            phase = f"mixed_{variant}_c{streams:03d}"
            path = f"reproduction/evidence/requests/046_final_performance/{phase}.jsonl.gz"
            raw = original(repo, INK, path)
            req = list(map(json.loads, gzip.decompress(raw).splitlines()))
            require(len(req) % streams == 0 and len(req) > 0, "cohort alignment")
            for r in req:
                require(
                    r["finish_reason"] == "length"
                    and r["usage"]["prompt_tokens"] == r["prompt_tokens"]
                    and sum(n for _, n in r["events"]) == r["usage"]["completion_tokens"] == 128,
                    "Inkling request",
                )
            cohorts = []
            for i in range(0, len(req), streams):
                group = req[i : i + streams]
                first = max(r["events"][0][0] for r in group)
                last = min(r["events"][-1][0] for r in group)
                count = sum(n for r in group for t, n in r["events"] if first < t <= last)
                cohorts.append(dict(elapsed_s=last - first, tokens=count))
            rates.append(sum(x["tokens"] for x in cohorts) / sum(x["elapsed_s"] for x in cohorts))
            phases.append(
                dict(
                    path=path,
                    source_sha256=sha256(raw).hexdigest(),
                    streams=streams,
                    requests=len(req),
                    min_prompt=min(r["prompt_tokens"] for r in req),
                    max_prompt=max(r["prompt_tokens"] for r in req),
                    cohorts=cohorts,
                )
            )
        require(
            abs(statistics.mean(rates) - float(curve[streams]["mean_decode_tok_s"])) < 1e-9,
            "Inkling survey rate",
        )
    return dict(commit=INK, pcs=11, nominal_gb=64, generated_per_request=128, phases=phases)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repos", type=Path, default=ROOT.parent)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    tables = {
        "ecg": previous_ecg(args.repos / "cascadia-ecg-bench"),
        "inkling": survey(args.repos / "cascadia-inkling-panther-lake-paper"),
    }
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, record in tables.items():
        path = FOLDER / (name + ".json")
        payload = json.dumps(record, indent=2) + "\n"
        if args.check:
            require(path.read_text() == payload, "archive differs from source")
        else:
            path.write_text(payload)
        print(name, record["commit"][:10], sha256(payload.encode()).hexdigest())


if __name__ == "__main__":
    main()
