"""Assemble the primary matrix and the separate follow-up experiments from evidence."""

from dataclasses import dataclass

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


def collect_study():
    pcs, trials = analyze.collect()
    analyze.save(pcs, trials)
    refs, ref_trials, estimates = score_reference.score(pcs)
    paired = pair.scores(pcs)
    large_gpu, fixed_eight = load_study.score_load(pcs, refs)
    large_pc, large_counts = load_study.score_pc_load(pcs, large_gpu)
    direct, direct_changes, direct_counts = engine_control.engine_study(pcs, refs, ref_trials)
    chat, chat_changes, chat_counts = prompt_study.study(pcs, refs)
    return Results(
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
