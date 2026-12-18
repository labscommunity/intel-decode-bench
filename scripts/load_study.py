"""Sensitivity to higher CUDA concurrency. Never fold these runs into the matched table."""

from analyze import ROOT, csv_write, require
from compare import replicas
from score_reference import validate


def best_at_fixed_total(points, total):
    """Each tested group size divides the total, so the best rate per request is attainable by tiling."""
    require(isinstance(total, int) and total in (8, 16, 32, 64), "unexpected request total")
    require(
        len({p["run"] for p in points}) == 1
        and len(points) == 4
        and {p["concurrency"] for p in points} == {1, 2, 4, 8},
        "need the primary curve",
    )
    fastest = max(points, key=lambda p: (p["decode_tps"] / p["concurrency"], p["concurrency"]))
    c = fastest["concurrency"]
    return dict(
        fixed_total_requests=total,
        fixed_best_streams_per_pc=c,
        fixed_best_pcs=total // c,
        fixed_best_tps=(total // c) * fastest["decode_tps"],
    )


def score_load(pcs, refs):
    higher = []
    cohorts = []
    capacity = []
    seen = set()
    for file in sorted((ROOT / "raw/load-study").glob("*/run.json")):
        group, trials = validate(file.parent, load_study=True)
        g = group[0]
        key = g["key"]
        gpu = g["device"]
        require((gpu, key) not in seen, "duplicate higher-load capture")
        seen.add((gpu, key))
        (anchor,) = [r for r in refs if r["device"] == gpu and r["key"] == key and r["concurrency"] == 8]
        for row in group:
            require(
                row["input_ids_sha256"] == anchor["input_ids_sha256"]
                and row["weights"] == anchor["weights"],
                "higher-load prompt or source changed",
            )
            row["vs_matched_eight"] = row["decode_tps"] / anchor["decode_tps"]
            row["vs_internal_eight"] = row["decode_tps"] / g["decode_tps"]
            for pc in pcs:
                if pc["key"] != key or pc["concurrency"] != 8:
                    continue
                require(pc["input_ids_sha256"] == row["input_ids_sha256"], "inconsistent prompt bank")
                count = replicas(row["decode_tps"], pc["decode_tps"])
                curve = [p for p in pcs if p["run"] == pc["run"]]
                fixed = best_at_fixed_total(curve, row["concurrency"])
                capacity.append(
                    dict(
                        model=row["model"],
                        key=key,
                        gpu=row["gpu"],
                        gpu_streams=row["concurrency"],
                        gpu_tps=row["decode_tps"],
                        pc=pc["device"],
                        streams_per_pc=8,
                        pc_tps=pc["decode_tps"],
                        hypothetical_pcs=count,
                        total_pc_requests=8 * count,
                        **fixed,
                        fixed_can_match=fixed["fixed_best_tps"] >= row["decode_tps"],
                        low=replicas(row["min_tps"], pc["max_tps"]),
                        high=replicas(row["max_tps"], pc["min_tps"]),
                    )
                )
        print(
            "verified separate load study",
            file.parent.name,
            [round(row["decode_tps"], 2) for row in group],
        )
        higher += group
        cohorts += trials
    for name, rows in [("load-study", higher), ("load-cohorts", cohorts), ("load-scenarios", capacity)]:
        path = ROOT / "derived" / (name + ".csv")
        if rows:
            csv_write(path, rows)
        else:
            require(not path.exists(), "stale higher-load results")
    for pt in higher:
        pt["measured_rates"] = [
            r["decode_tps"]
            for r in cohorts
            if r["run"] == pt["run"] and r["concurrency"] == pt["concurrency"] and not r["warmup"]
        ]
    return higher, capacity


def score_pc_load(pcs, higher):
    """Cross-check at the same larger load, independently of the fixed-eight scenarios."""
    from analyze import check_run
    from compare import compare
    from measure import LOAD_CACHE

    rows = []
    trials = []
    counts = []
    seen = set()
    for file in sorted((ROOT / "raw/pc-load").glob("*/run.json")):
        group, cohorts = check_run(file.parent, pc_load=True)
        anchor = group[0]
        key = anchor["key"]
        dev = anchor["device"]
        require((dev, key) not in seen, "duplicate wide PC control")
        seen.add((dev, key))
        (base,) = [p for p in pcs if p["key"] == key and p["device"] == dev and p["concurrency"] == 8]
        require(
            anchor["input_ids_sha256"] == base["input_ids_sha256"]
            and anchor["revision"] == base["revision"],
            "PC load control does not match primary",
        )
        for point in group:
            point["vs_matched_eight"] = point["decode_tps"] / base["decode_tps"]
            point["vs_internal_eight"] = point["decode_tps"] / anchor["decode_tps"]
            point["kv_cache_gb"] = LOAD_CACHE[key]
            matches = [r for r in higher if r["key"] == key and r["concurrency"] == point["concurrency"]]
            require(matches, "missing matched high-load GPU point")
            for ref in matches:
                rates = ref["measured_rates"]
                pair = compare(point, dict(ref, rates=rates))
                pair.update(key=key, pc_run=point["run"], reference_run=ref["run"])
                counts.append(pair)
        rows += group
        trials += cohorts
        print(
            "verified separate PC load study",
            file.parent.name,
            [round(r["decode_tps"], 2) for r in group],
        )
    for name, data in [("load-pcs", rows), ("load-pc-cohorts", trials), ("load-matched", counts)]:
        path = ROOT / "derived" / (name + ".csv")
        if data:
            csv_write(path, data)
        else:
            require(not path.exists(), "stale PC control")
    return rows, counts
