"""Prepare a read-only static bundle for review. No network or checkout writes."""

import csv
import html
import io
import json
import tempfile
from hashlib import sha256
from pathlib import Path

import pymupdf
from analyze import HW, MODELS, ROOT, machine_name, require

import report
import pricing
import shard_results
from sharing import UNITS, assert_private_details_absent, write_archive

OUT = ROOT / "intelinside"
BASE = "https://www.intelinside.ai/docs/"
METRICS = "device key runtime model source source_revision artifact_repo revision activation_dtype date concurrency repeats input_tokens output_tokens decode_tps min_tps max_tps per_stream_share wall_tps median_ttft_ms p95_ttft_ms requests generated_tokens gpu weights version vs_internal_eight kv_cache_gb"
COUNTS = "gpu model device streams reference_tps pc_tps raw_ratio replicas total_requests ideal_fleet_tps required_fraction low high reference_format pc_format reference_runtime pc_runtime fixed_demand_pcs fixed_demand_tps fixed_allocation"
PAIR = "key per_pc total_concurrency repeats requests generated_tokens paired_tps min_tps max_tps projected ratio"
CONTROL = "device concurrency base_decode_tps chat_decode_tps change_pct"


def subset(row, fields):
    obj = {k: row[k] for k in fields.split() if k in row}
    if "device" in obj:
        obj["device"] = UNITS[obj["device"]]
    return obj


def csv_bytes(rows, *, device=None):
    original = {slug: key for key, slug in UNITS.items()}
    rows = [
        row
        if "machine" in row
        else {"machine": machine_name(device or original[row.get("device") or row["pc"]]), **row}
        for row in rows
    ]
    keys = list(dict.fromkeys(k for row in rows for k in row))
    buffer = io.StringIO(newline="")
    w = csv.DictWriter(buffer, fieldnames=keys, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buffer.getvalue().encode()


def check_pdf_layout(page):
    """Check both versions of the brief for text outside the page and collisions."""
    spans = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                box = pymupdf.Rect(span["bbox"])
                require(page.rect.contains(box), "PDF content outside the page")
                for previous in spans:
                    overlap = previous & box
                    require(overlap.width <= 0.25 or overlap.height <= 1.7, "PDF text collision")
                spans.append(box)


def public_html(study):
    points, refs, load = study.pcs, study.references, study.large_gpu
    wide_counts, paired, chat = study.large_counts, study.paired, study.chat_changes
    template = (ROOT / "scripts/dashboard.template.html").read_text()
    from compare import fixed_curve

    content = dict(
        prices=pricing.PRICES,
        splits=shard_results.collect()[0],
        models={k: MODELS[k]["name"] for k in MODELS if any(p["key"] == k for p in points)},
        hardware={},
        rows=[],
        fixed={},
        references=[subset(r, METRICS) for r in refs],
        loadStudy=[subset(r, METRICS) for r in load],
        wideCounts=[subset(r, COUNTS) for r in wide_counts],
        memoryChanges=[
            subset(r, "device key concurrency tps_57 tps_85 speedup") for r in study.memory_changes
        ],
        directChanges=[
            subset(r, "device key concurrency streamed_tps direct_tps change_pct")
            for r in study.direct_changes
        ],
        paired=[subset(r, PAIR) for r in paired],
        chatControl=[subset(r, CONTROL) for r in chat],
    )
    for row in points:
        item = subset(row, METRICS)
        dev = row["device"]
        item["run"] = item["device"] + "-" + row["key"]
        if item["device"] not in content["hardware"]:
            settings = subset(
                HW[dev], "label full_label short_label os_label platform processor ram os gpu driver"
            )
            content["hardware"][item["device"]] = settings
        content["rows"].append(item)
        group = [r for r in points if r["run"] == row["run"]]
        content["fixed"].setdefault(item["run"], {})[item["concurrency"]] = fixed_curve(
            group, item["concurrency"]
        )
    nav = (
        '<nav aria-label="Study files"><a href="one-page.pdf">One-page PDF</a> &nbsp; · &nbsp; '
        '<a href="method.html">Method and sources</a> &nbsp; · &nbsp; '
        '<a href="device-matrix.pdf">Device matrix</a> &nbsp; · &nbsp; '
        '<a href="hardware-costs.csv">Costs</a> &nbsp; · &nbsp; <a href="sharding.csv">Sharding</a> &nbsp; · &nbsp; '
        '<a href="measurements.csv">Measurements</a> &nbsp; · &nbsp; <a href="capacity.csv">PC counts</a></nav>'
    )
    template = template.replace("Private study  /  ", "Updated  /  ").replace(
        "Private • Offline • No data leaves this file", "Calculations run in your browser"
    )
    template = template.replace("</header>", "</header>" + nav)
    return template.replace(
        "/*MEASUREMENTS*/",
        json.dumps(content, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"),
    ).encode()


def method(points, refs, files, pairs):
    method_text = (ROOT / "scripts/method.template.html").read_text()
    shortfall = sum(r["fixed_demand_pcs"] is None for r in pairs)
    text = (
        f" Of {len(pairs)} primary comparisons, {shortfall} fell short with the same total number of active requests."
        if pairs
        else ""
    )
    method_text = method_text.replace("<!--FIXED-->", text)
    links = []
    for key, m in MODELS.items():
        if not any(p["key"] == key for p in points):
            continue
        from reference import release

        src = release(None, key)
        links.append(
            f'<li><a href="https://huggingface.co/{src["repo"]}/tree/{src["revision"]}">{html.escape(m["name"])}</a> · '
            f'<a href="https://huggingface.co/{m["repo"]}/tree/{m["revision"]}">Intel INT4 export</a></li>'
        )
        if any(p["device"] == "rtx6000" and p["key"] == key for p in refs):
            awq = release("rtx6000", key)
            links[-1] = (
                links[-1].removesuffix("</li>")
                + f' · <a href="https://huggingface.co/{awq["repo"]}/tree/{awq["revision"]}">Quadro AWQ release</a></li>'
            )
    links = "\n".join(links)
    tables = "".join(
        f'<li><a href="{name}">{name}</a></li>' for name in sorted(files) if name.endswith(".csv")
    )
    platforms = []
    gpu_meta = json.loads((ROOT / "config/reference-hardware.json").read_text())
    for d, hw in {**HW, **gpu_meta}.items():
        if not any(p["device"] == d for p in points + refs):
            continue
        label = hw.get("full_label", hw["platform"])
        platforms.append(
            "<li>"
            + html.escape(
                " · ".join(
                    [label, hw["processor"], hw["gpu"], hw["ram"], hw["os"], "Driver " + hw["driver"]]
                )
            )
            + "</li>"
        )
    parts = "".join(
        f'<li><a href="{html.escape(p["url"])}">{html.escape(p["part"])}</a> · '
        f"${p['price_cents'] / 100:,.2f}</li>"
        for p in pricing.PRICES["components"]
    )
    return (
        method_text.replace("<!--MODELS-->", links)
        .replace("<!--PARTS-->", parts)
        .replace("<!--RAM64-->", html.escape(pricing.PRICES["ram_64gb"]["url"]))
        .replace("<!--ECG-->", shard_results.ECG_URL)
        .replace("<!--INKLING-->", shard_results.INK_URL)
        .replace("<!--DEVICES-->", "".join(platforms))
        .replace("<!--FILES-->", tables)
        .encode()
    )


def package(study):
    points, refs, pairs = study.pcs, study.references, study.estimates
    load, scenarios, wide, wide_counts = (
        study.large_gpu,
        study.fixed_eight,
        study.large_pc,
        study.large_counts,
    )
    paired, chat, normalized = study.paired, study.chat, study.chat_changes
    for row in study.single_device:
        require(row["device"] in UNITS and row["key"] in MODELS, "unapproved system or model")
    files = {
        "index.html": public_html(study),
        "hardware-costs.csv": csv_bytes(pricing.safe_rows(study)),
        "sharding.csv": csv_bytes(shard_results.collect()[0]),
        "placement-comparison.csv": csv_bytes(shard_results.placements(shard_results.collect()[0])),
        "measurements.csv": csv_bytes(
            [
                dict(track=track, **subset(r, METRICS))
                for track, rows in [
                    ("primary", points + refs),
                    ("higher_load", load + wide),
                    ("chat_control", chat),
                    ("direct_control", study.direct),
                ]
                for r in rows
            ]
        ),
        "capacity.csv": csv_bytes(
            [
                dict(track=track, **subset(r, COUNTS))
                for track, rows in [
                    ("primary", pairs),
                    ("higher_load", wide_counts),
                    ("direct_control", study.direct_counts),
                    ("chat_control", study.chat_counts),
                ]
                for r in rows
            ]
        ),
    }
    if paired:
        files["two-pcs.csv"] = csv_bytes([subset(r, PAIR) for r in paired], device="alpha+beta")
    if study.memory_changes:
        files["memory-check.csv"] = csv_bytes(
            [
                subset(
                    r,
                    "device key concurrency requests_per_setting tps_57 min_tps_57 max_tps_57 tps_85 min_tps_85 max_tps_85 speedup median_gap_ms_57 median_gap_ms_85",
                )
                for r in study.memory_changes
            ]
        )
    if normalized:
        files["prompt-check.csv"] = csv_bytes([subset(r, CONTROL) for r in normalized])
    if scenarios:
        files["higher-load.csv"] = csv_bytes(
            [
                dict(
                    subset(
                        r,
                        "model key gpu gpu_streams gpu_tps streams_per_pc pc_tps hypothetical_pcs total_pc_requests low high fixed_total_requests fixed_best_streams_per_pc fixed_best_pcs fixed_best_tps fixed_can_match",
                    ),
                    pc=UNITS[r["pc"]],
                )
                for r in scenarios
            ]
        )
    files["method.html"] = method(points, refs, files, pairs)
    digest = sha256()
    for name, blob in sorted(files.items()):
        assert_private_details_absent(blob.decode())
        digest.update(name.encode() + b"\0" + blob + b"\0")
    digest.update((ROOT / "scripts/report.py").read_bytes())
    digest.update((ROOT / "scripts/brief.py").read_bytes())
    files["one-page.pdf"] = (ROOT / "report/intel-decode.pdf").read_bytes()
    digest.update(files["one-page.pdf"])
    slug = "decode-" + pricing.PRICES["as_of"] + "-" + digest.hexdigest()[:12]
    url = BASE + slug + "/"
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "device-matrix.pdf"
        report.build(study, site_url="./", destination=target)
        with pymupdf.open(target) as doc:
            check_pdf_layout(doc[0])
            assert_private_details_absent(doc[0].get_text() + str(doc.metadata))
        # This version has only local cross-links. The proposed site URL stays out of the handout.
        deliver = {
            **files,
            target.name: target.read_bytes(),
            **{
                n: (ROOT / "report" / n).read_bytes()
                for n in [
                    "panther-lake-slides.pptx",
                    "panther-lake-slides.pdf",
                    "pcs-per-h100.svg",
                    "sharding.svg",
                ]
            },
        }
        write_archive(ROOT / "report/cascadia-brief.zip", deliver)
        report.build(study, site_url=url, destination=target)
        files[target.name] = target.read_bytes()
        with pymupdf.open(target) as doc:
            require(len(doc) == 1, "site page count")
            check_pdf_layout(doc[0])
            assert_private_details_absent(doc[0].get_text() + str(doc.metadata))
            links = doc[0].get_links()
            require(
                len(links) == 5
                and all(
                    x["uri"].startswith(url) and x["uri"][len(url) :].split("#")[0] in files for x in links
                ),
                "site PDF links",
            )
    # Repeatable archive metadata. No deployment action.
    write_archive(
        OUT / "website.zip",
        {"frontend/public/docs/" + slug + "/" + name: blob for name, blob in files.items()},
    )
    meta = {
        "status": "Local preview only. No deployment performed.",
        "directory": slug,
        "proposed_url": url + "index.html",
        "files": {k: sha256(v).hexdigest() for k, v in sorted(files.items())},
    }
    (OUT / "website.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Verified a private site preview with", len(files), "files.")
