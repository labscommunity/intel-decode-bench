"""Use the same Qwen3 30B IR to compare Cascadia streaming and direct engine timing."""

from analyze import ROOT, check_run, csv_write, require
from score_reference import matched


def engine_study(pcs, refs, ref_cohorts):
    data = []
    trials = []
    comparison = []
    seen = set()
    for file in sorted((ROOT / "raw/engine-control").glob("*/run.json")):
        group, cohorts = check_run(file.parent, engine=True)
        dev = group[0]["device"]
        require(dev not in seen, "duplicate engine control")
        seen.add(dev)
        for item in group:
            c = item["concurrency"]
            (base,) = [
                p for p in pcs if p["device"] == dev and p["key"] == item["key"] and p["concurrency"] == c
            ]
            require(
                base["runtime"] == "cascadia" and item["runtime"] == "openvino-genai", "control runtime"
            )
            for k in [
                "input_ids_sha256",
                "prompt_sha256",
                "revision",
                "input_tokens",
                "output_tokens",
                "repeats",
            ]:
                require(base[k] == item[k], "engine control mismatch " + k)
            item["engine_control"] = True
            comparison.append(
                dict(
                    device=dev,
                    key=item["key"],
                    concurrency=c,
                    streamed_tps=base["decode_tps"],
                    direct_tps=item["decode_tps"],
                    change_pct=100 * (item["decode_tps"] / base["decode_tps"] - 1),
                    direct_min_tps=item["min_tps"],
                    direct_max_tps=item["max_tps"],
                    streamed_run=base["run"],
                    direct_run=item["run"],
                )
            )
        data.extend(group)
        trials.extend(cohorts)
    counts = matched(data, refs, ref_cohorts)
    for name, rows in [
        ("engine-control", comparison),
        ("engine-cohorts", trials),
        ("engine-capacity", counts),
    ]:
        file = ROOT / "derived" / (name + ".csv")
        if rows:
            csv_write(file, rows)
        else:
            require(not file.exists(), "stale direct timing results")
    return data, comparison, counts
