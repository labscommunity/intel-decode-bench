"""Independent capacity projections. A fixed-size queue is evaluated separately."""

import math
import statistics
from itertools import combinations_with_replacement

from analyze import GRID, require


def positive(rate):
    require(
        type(rate) in (int, float) and math.isfinite(rate) and rate > 0,
        "rates must be finite and positive",
    )
    return rate


def replicas(reference, device):
    return math.ceil(positive(reference) / positive(device))


def fixed_curve(points, requests):
    """Minimize the number of PCs under a fixed request total on the observed grid.

    For each fleet size try every partition into measured stream counts, keeping the
    highest summed median among ties. The small panel has at most eight requests.
    """
    frontier = []
    require(requests in GRID and type(requests) is int, "off-grid request total")
    require(
        len(points) == len(GRID) and len({p["run"] for p in points}) == 1,
        "need one complete device curve",
    )
    rates = {p["concurrency"]: positive(p["decode_tps"]) for p in points}
    require(set(rates) == set(GRID), "incomplete concurrency grid")
    best = 0
    allocation = None
    for size in range(1, requests + 1):
        for counts in combinations_with_replacement(GRID, size):
            if sum(counts) != requests:
                continue
            rate = math.fsum(rates[c] for c in counts)
            if rate > best:
                best, allocation = rate, counts
        if not frontier or best > frontier[-1]["capacity"]:
            frontier.append(dict(pcs=size, streams=allocation, capacity=best))
    return frontier


def fixed_demand(points, requests, target):
    positive(target)
    frontier = fixed_curve(points, requests)
    for choice in frontier:
        if choice["capacity"] >= target:
            return choice
    return dict(frontier[-1], pcs=None)


def compare(pc, reference):
    for k in (
        "source",
        "prompt_sha256",
        "input_ids_sha256",
        "input_tokens",
        "output_tokens",
        "concurrency",
    ):
        require(pc[k] == reference[k], f"unmatched {k}")
    require(reference.get("gpu_count") == 1 and reference.get("gpu"), "need a single identified GPU")
    require(reference.get("method") == "shared_decode", "incompatible timing")
    require(
        reference.get("runtime") and reference.get("weights") and reference.get("revision"),
        "missing reference provenance",
    )
    rates = reference["rates"]
    require(len(rates) == pc["repeats"] == 5, "need five repeats on both devices")
    median = statistics.median(positive(r) for r in rates)
    count = replicas(median, pc["decode_tps"])
    return dict(
        gpu=reference["gpu"],
        model=pc["model"],
        device=pc["device"],
        streams=pc["concurrency"],
        reference_tps=median,
        pc_tps=pc["decode_tps"],
        raw_ratio=median / pc["decode_tps"],
        replicas=count,
        total_requests=count * pc["concurrency"],
        ideal_fleet_tps=count * pc["decode_tps"],
        required_fraction=median / (count * pc["decode_tps"]),
        low=replicas(min(rates), pc["max_tps"]),
        high=replicas(max(rates), pc["min_tps"]),
        reference_format=reference["weights"],
    )
