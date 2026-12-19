"""Offline report build and end-to-end checks. No cloud or leaderboard writes."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import dashboard
import brief
import figure
import jsonschema
import pricing
import pymupdf
import shard_results
import site_preview
import slides
from analyze import ROOT, require
from corpus import collect_study

import intelinside
import report


def check_formats(curves, fileschema, openapi):
    """Use exact JSON Schemas from a local site checkout and downloaded OpenAPI document."""
    spec = json.loads(openapi.read_text())["paths"]

    def schema(path):
        return spec[path]["post"]["requestBody"]["content"]["application/json"]["schema"]

    data = json.loads(fileschema.read_text())
    for device, curve in curves.values():
        jsonschema.validate(curve, data)
        jsonschema.validate(intelinside.proposal(device), schema("/rigs"))
        # This is a fixture ID for JSON Schema validation only. No HTTP is performed.
        jsonschema.validate(intelinside.batch(curve, "1"), schema("/results/batch"))
    print("Validated", len(curves), "curves, rig proposals and API batches against site schemas")


def check_files(study, curves):
    points, refs, pairs = study.pcs, study.references, study.estimates
    load, paired, normalized = study.large_gpu, study.paired, study.chat_changes
    wide, wide_counts = study.large_pc, study.large_counts
    for file in ["summary", "cohorts"]:
        path = ROOT / f"derived/{file}.csv"
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        require(len(rows) == len(points) * (1 if file == "summary" else 6), "CSV row count")
    require(json.loads((ROOT / "derived/summary.json").read_text()) == points, "summary round trip")
    html = (ROOT / "report/capacity.html").read_text()
    data = html.split("const data=", 1)[1].split(";\nconst $=", 1)[0]
    packet = json.loads(data)
    for name, rows in dict(
        prices=pricing.PRICES,
        splits=shard_results.collect()[0],
        rows=points,
        references=refs,
        loadStudy=load,
        paired=paired,
        chatControl=normalized,
        widePc=wide,
        wideCounts=wide_counts,
        directChanges=study.direct_changes,
        memoryChanges=study.memory_changes,
    ).items():
        require(packet[name] == rows, "dashboard data mismatch for " + name)
    require("/*MEASUREMENTS*/" not in html and "default-src" in html, "dashboard template issue")
    actual = sorted(intelinside.OUT.glob("results/t8/*.json"))
    expected = []
    for key, (device, curve) in curves.items():
        path = intelinside.OUT / "results/t8" / (curve["runDate"] + "-" + key + "-cb.json")
        require(json.loads(path.read_text()) == curve, "site file mismatch")
        expected.append(path)
        for marker in (
            "/Users/",
            "/home/",
            "127.0.0.1",
            "output_sha256",
            "token_us",
            "Planning brief",
            "Bearer ",
        ):
            require(marker not in path.read_text(), "unexpected detail in site file")
    require(actual == sorted(expected), "stale leaderboard file, inspect results/t8")
    with pymupdf.open(ROOT / "report/device-matrix.pdf") as pdf:
        require(len(pdf) == 1, "expected a single PDF page")
        page = pdf[0]
        site_preview.check_pdf_layout(page)
        tokens = Counter(page.get_text().split())
        require(len(page.get_links()) >= 4, "missing source links")
        for word in page.get_text("words"):
            require(page.rect.contains(pymupdf.Rect(word[:4])), "clipped PDF text")
        expected = Counter(f"{p['decode_tps']:.2f}" for p in points + refs if p["concurrency"] in [1, 8])
        require(not expected - tokens, "missing one- or eight-stream median on page")
        published = Counter()
        for p in pairs:
            if p["streams"] != 1:
                continue
            (b,) = [
                q
                for q in pairs
                if q["pc_run"] == p["pc_run"]
                and q["reference_run"] == p["reference_run"]
                and q["streams"] == 8
            ]
            published[str(p["replicas"]) + " / " + str(b["replicas"])] += 1
        text = Counter(" ".join(line.split()) for line in page.get_text().splitlines())
        require(not published - text, "missing one- or eight-stream PC count in PDF")
        print("Verified", sum(published.values()), "replica count pairs")
        print(
            "One page,",
            len(page.get_links()),
            "links and",
            sum(expected.values()),
            "headline medians checked",
        )


def evidence():
    files = [
        f
        for folder in [
            "raw",
            "workloads",
            "config",
            "scripts",
            "tests",
            "docs",
            "derived",
            "intelinside/results",
            "intelinside/rigs",
            "report",
        ]
        for f in (ROOT / folder).rglob("*")
        if f.is_file()
        and not any(x.startswith(".") or x == "__pycache__" for x in f.relative_to(ROOT).parts)
    ]
    files += [
        ROOT / "intelinside" / name
        for name in (
            "website.zip",
            "primary-results.zip",
            "pending-results.zip",
            "website.json",
            "catalog.patch",
        )
    ]
    files += [ROOT / "README.md", ROOT / "intelinside/README.md"]
    for f in files:
        if f.suffix.lower() not in (".ttf", ".pdf", ".pptx", ".zip"):
            require(b"\r\n" not in f.read_bytes(), "use LF for Git evidence before hashing " + str(f))
    lines = [
        hashlib.sha256(f.read_bytes()).hexdigest() + "  " + f.relative_to(ROOT).as_posix()
        for f in sorted(files)
    ]
    (ROOT / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file-schema", type=Path)
    parser.add_argument("--openapi", type=Path)
    a = parser.parse_args()
    if bool(a.file_schema) != bool(a.openapi):
        parser.error("supply both local schema files")
    study = collect_study()
    pricing.save(study)
    shard_results.save()
    curves = intelinside.export(study.single_device)
    dashboard.build(study)
    report.build(study)
    brief.build(study)
    slides.build(study)
    figure.build(study)
    check_files(study, curves)
    brief.check(study)
    if a.file_schema:
        check_formats(curves, a.file_schema, a.openapi)
    intelinside.primary_archive(study, curves)
    site_preview.package(study)
    evidence()
    print("Local files ready. Nothing published.")


if __name__ == "__main__":
    main()
