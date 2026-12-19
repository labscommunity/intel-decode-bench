"""Build a self-contained calculator. No external fonts, network calls or persistence."""

import json

from analyze import HW, MODELS, ROOT
from compare import fixed_curve
from pricing import PRICES
import shard_results


def build(study):
    points, refs = study.pcs, study.references
    higher, paired, chat = study.large_gpu, study.paired, study.chat_changes
    wide, counts = study.large_pc, study.large_counts
    cases = {}
    for p in points:
        group = [q for q in points if q["run"] == p["run"]]
        cases.setdefault(p["run"], {})[p["concurrency"]] = fixed_curve(group, p["concurrency"])
    dataset = dict(
        prices=PRICES,
        splits=shard_results.collect()[0],
        fixed=cases,
        references=refs,
        loadStudy=higher,
        paired=paired,
        chatControl=chat,
        widePc=wide,
        wideCounts=counts,
        directChanges=study.direct_changes,
        memoryChanges=study.memory_changes,
        hardware={d: HW[d] for d in HW if any(p["device"] == d for p in points)},
        models={k: v["name"] for k, v in MODELS.items() if any(p["key"] == k for p in points)},
        rows=points,
    )
    template = (ROOT / "scripts/dashboard.template.html").read_text()
    html = template.replace(
        "/*MEASUREMENTS*/",
        json.dumps(dataset, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"),
    )
    (ROOT / "report/capacity.html").write_text(html, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    from corpus import collect_study

    build(collect_study())
