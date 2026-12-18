"""Extract one completed idle check from the console without copying SSH metadata."""

import re
from datetime import datetime
from pathlib import Path


def extract(source, run):
    # Store only the four expected lines. Reject an incomplete run or a changed monitor.
    text = Path(source).read_text(encoding="utf-8", errors="replace")
    lines = [s.strip() for s in text.splitlines()]
    matches = [i for i, s in enumerate(lines) if s.endswith(" complete " + run)]
    if len(matches) != 1:
        raise ValueError("need exactly one completed guarded run for " + run)
    i = matches[0]
    start = max((j for j in range(i) if " guard monitoring " in lines[j]), default=-1)
    if (
        start < 0
        or i + 1 >= len(lines)
        or any("guard stop" in s or "guard finished" in s for s in lines[start:i])
    ):
        raise ValueError("no continuous idle guard for " + run)
    record = "\n".join(lines[j] for j in (start, start + 1, i, i + 1)) + "\n"
    check(record, run)
    return record


def check(record, run):
    lines = record.splitlines()
    if len(lines) != 4:
        raise ValueError("incomplete guard record")
    times, events = zip(*(s.split(" ", 1) for s in lines))
    t = [datetime.fromisoformat(s) for s in times]
    counters = re.fullmatch(r"guard monitoring idle NPU server (\(\d+, \d+\))", events[0])
    if not (
        counters
        and events[1] == "60 s idle check passed"
        and events[2] == "complete " + run
        and events[3] == "guard finished " + counters[1]
        and (t[1] - t[0]).total_seconds() >= 59.99
        and t == sorted(t)
    ):
        raise ValueError("incomplete guard or OVMS activity during the benchmark")
    return t
