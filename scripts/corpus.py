"""Assemble the primary matrix and the separate follow-up experiments from evidence."""

from dataclasses import dataclass
from collections import defaultdict

import analyze
import engine_control
import load_study
import pair
import prompt_study
import score_reference


@dataclass
class Results:
    pcs: list
    references: list
    estimates: list
    paired: list
    large_gpu: list
    fixed_eight: list
    large_pc: list
    large_counts: list
    chat: list
    chat_changes: list
    chat_counts: list
    direct: list
    direct_changes: list
    direct_counts: list

    @property
    def primary(self):
        return self.pcs + self.references

    @property
    def single_device(self):
        return self.primary + self.large_gpu + self.large_pc + self.chat + self.direct


def volume(study):
    runs = defaultdict(list)
    for track, collection in [
        ("primary_pc", study.pcs),
        ("primary_gpu", study.references),
        ("higher_load_gpu", study.large_gpu),
        ("higher_load_pc", study.large_pc),
        ("chat_control", study.chat),
        ("direct_control", study.direct),
        ("two_pcs", study.paired),
    ]:
        for point in collection:
            run = point.get("run", "pairs/" + point["key"])
            runs[(track, run)].append(point)
    table = []
    for (track, run), rows in sorted(runs.items()):
        requests = sum(p["requests"] for p in rows)
        generated = sum(p["generated_tokens"] for p in rows)
        analyze.require(generated == requests * analyze.OUTPUT, "wrong output count")
        analyze.require(len(rows) == 4 and all(p["repeats"] == 5 for p in rows), "wrong sweep size")
        table.append(
            dict(
                track=track,
                run=run,
                key=rows[0]["key"],
                device=rows[0].get("device", "alpha+beta"),
                timed_cohorts=sum(p["repeats"] for p in rows),
                timed_requests=requests,
                input_tokens=analyze.PREFILL * requests,
                generated_tokens=generated,
            )
        )
    analyze.csv_write(analyze.ROOT / "derived/volume.csv", table)


def collect_study():
    pcs, trials = analyze.collect()
    analyze.save(pcs, trials)
    refs, ref_trials, estimates = score_reference.score(pcs)
    paired = pair.scores(pcs)
    large_gpu, fixed_eight = load_study.score_load(pcs, refs)
    large_pc, large_counts = load_study.score_pc_load(pcs, large_gpu)
    direct, direct_changes, direct_counts = engine_control.engine_study(pcs, refs, ref_trials)
    chat, chat_changes, chat_counts = prompt_study.study(pcs, refs)
    study = Results(
        pcs=pcs,
        references=refs,
        estimates=estimates,
        paired=paired,
        large_gpu=large_gpu,
        fixed_eight=fixed_eight,
        large_pc=large_pc,
        large_counts=large_counts,
        chat=chat,
        chat_changes=chat_changes,
        chat_counts=chat_counts,
        direct=direct,
        direct_changes=direct_changes,
        direct_counts=direct_counts,
    )
    volume(study)
    return study
