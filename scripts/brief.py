"""Build the single-page handout from measured rates, validated splits and purchase scenarios."""

from datetime import date

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas

from analyze import require
from pricing import PRICES, scenarios
from report import BLUE, GREEN, INK, LABEL, MUTED, OUT, RULE, TINT
from shard_results import ECG_URL, INK_URL, MAIN, collect
from shard_extra import extra
from stage import ENGINE

AMBER = "#973813"
LIGHT = "#eaf7f3"
WHITE = "#ffffff"
PAPER = "#f3f6f8"
TURQUOISE = "#87e5ca"
SHORT = {**LABEL, "qwen30": "Qwen3 30B-A3B", "llama70": "Llama 3.3 70B Instruct"}
BASE = "https://github.com/labscommunity/cascadia/tree/" + ENGINE["commit"]


def primary_label(key):
    return SHORT[key] + (" *" if key in ("gemma12", "qwen27", "qwen35") else "")


def usd(n):
    return f"${n:,}"


def brief_data(study):
    costs = {
        (r["track"], r["key"], r["streams_per_device"], r["throughput_retained_pct"]): r
        for r in scenarios(study)
        if r["device"] == "alpha"
    }
    (focus,) = [
        r
        for r in study.estimates
        if r["device"] == "alpha"
        and r["key"] == "qwen30"
        and r["streams"] == 8
        and r["reference_run"].startswith("h100-")
    ]
    rows = {row["run"]: row for row in collect()[0]}
    return costs, focus, rows


def build(study, destination=None):
    costs, focus, rows = brief_data(study)
    page = canvas.Canvas(
        str(destination or OUT / "intel-decode.pdf"), pagesize=(612, 792), invariant=1, pageCompression=1
    )
    page.setTitle("Panther Lake vs. one H100 | Throughput, hardware cost and sharding")
    page.setAuthor("Cascadia")
    page.setSubject("Measured decode rates, projected equipment prices and model partitions")

    def box(x, y, w, h, color):
        page.setFillColor(HexColor(color))
        page.rect(x, 792 - y - h, w, h, stroke=0, fill=1)

    def line(y, left=32, right=580):
        box(left, y, right - left, 0.55, RULE)

    def t(x, y, text, size=9.2, font="R", color=INK, align="left", width=548):
        text = str(text)
        length = pdfmetrics.stringWidth(text, font, size)
        require(length <= width + 0.04, f"overrun {length:.2f}/{width} pt: {text}")
        page.setFillColor(HexColor(color))
        page.setFont(font, size)
        {"left": page.drawString, "right": page.drawRightString, "center": page.drawCentredString}[align](
            x, 792 - y, text
        )
        return length

    def r(x, y, v, w=60, sz=9.3, font="R", color=INK):
        return t(x, y, v, sz, font, color, "right", w)

    def left(x, y, v, w, sz=9.3, font="R", color=INK):
        return t(x, y, v, sz, font, color, "left", w)

    def section(y, n, title, unit):
        t(32, y, n, 11.2, "B", BLUE)
        t(56, y, title, 14.7, "B")
        r(580, y, unit, 243, 8.9, "S", MUTED)

    def head(x, y, v, w=80):
        r(x, y, v, w, 8.1, "S", MUTED)

    def link(x, y, label, target):
        width = t(x, y, label, 8.45, "S", BLUE)
        page.linkURL(target, (x, 792 - y - 2, x + width, 792 - y + 9), relative=0, thickness=0)
        box(x, y + 1.4, width, 0.35, BLUE)
        return x + width + 13

    def pc(k, n=8):
        return costs["primary", k, n, 100]

    (pair,) = [r for r in study.paired if r["key"] == "qwen30" and r["per_pc"] == 8]
    hero = pc("qwen30")
    reduced = costs["primary", "qwen30", 8, 90]
    peak = costs["higher_load", "qwen30", 64, 100]
    same = focus["fixed_demand_tps"]
    today = date.fromisoformat(PRICES["as_of"]).strftime("%d %b %Y").upper()
    box(0, 0, 612, 4, BLUE)
    t(32, 25, "CASCADIA    /    DECODE BENCHMARK", 9.0, "B", BLUE)
    r(580, 25, today, 106, 9, "S", MUTED)
    t(32, 55, "Panther Lake vs. one H100", 25.3, "B")
    r(
        580,
        54,
        f"{usd(PRICES['ptl_32gb_usd'])} per 32 GB PC   /   {usd(PRICES['h100_usd'])} per H100",
        236,
        10.2,
        "S",
        MUTED,
    )
    box(32, 69, 548, 69, INK)
    t(
        44,
        85,
        "QWEN3 30B-A3B  INSTRUCT 2507     /     8 STREAMS PER DEVICE   ·   PROJECTED",
        8.7,
        "S",
        "#d0e1f2",
    )
    t(44, 109, f"{hero['pc_count']} PCs", 19.8, "B", WHITE)
    t(147, 109, usd(hero["fleet_usd"]), 19.8, "B", WHITE)
    t(281, 109, usd(hero["savings_usd"]) + " less", 19.8, "B", TURQUOISE)
    r(568, 108, f"{hero['savings_pct']:.0f}% savings", 125, 13.2, "B", TURQUOISE)
    left(
        44,
        127,
        f"{hero['fleet_requests']} independent requests on the PCs vs. 8 on the H100. With only 8 total, the PCs project to {same:.2f} vs. {hero['reference_tps']:.2f} tok/s.",
        524,
        9.25,
        "R",
        WHITE,
    )

    section(
        162,
        "01",
        "Matching throughput with independent copies",
        "Measured tok/s   ·   Projected fleet cost",
    )
    box(32, 172, 548, 31, TINT)
    left(38, 192, "Model", 102, 8.5, "S", MUTED)
    for x, txt in [(192, "1 stream"), (291, "8 streams"), (389, "Fleet"), (504, "Upfront hardware")]:
        t(x, 183, txt, 8.35, "B", BLUE, "center")
    for x, txt in [
        (183, "PTL 1"),
        (234, "H100"),
        (286, "PTL 1"),
        (344, "H100"),
        (374, "PCs"),
        (416, "Reqs."),
        (473, "Cost"),
        (574, "vs. $25,000"),
    ]:
        head(x, 197, txt)
    for j, key in enumerate(MAIN[:-1]):
        one = pc(key, 1)
        eight = pc(key)
        y = 216 + j * 18.6
        highlight = key == "qwen30"
        if highlight or j % 2:
            box(32, y - 12.6, 548, 18.6, LIGHT if highlight else "#f7f9fa")
        label = primary_label(key)
        left(38, y, label, 103, 9.05, "B" if highlight else "S")
        for x, w, q in [
            (183, 37, one["pc_tps"]),
            (234, 45, one["reference_tps"]),
            (286, 45, eight["pc_tps"]),
            (344, 52, eight["reference_tps"]),
        ]:
            r(x, y, f"{q:,.2f}", w, 9.3, "S" if highlight else "R")
        r(374, y, eight["pc_count"], 24, 9.8, "B", BLUE)
        r(416, y, eight["fleet_requests"], 36)
        r(473, y, usd(eight["fleet_usd"]), 51, 9.25, "S")
        delta = eight["savings_usd"]
        diff = usd(abs(delta)) + (" less" if delta > 0 else " more")
        r(574, y, diff + f" ({abs(eight['savings_pct']):g}%)", 97, 9.1, "S", GREEN if delta > 0 else AMBER)
    line(315)
    left(
        32,
        330,
        "PCs = H100 rate ÷ PTL 1 rate at 8 streams, rounded up. Each PC serves 8 requests. More copies do not speed up one reply.",
        548,
        8.9,
    )
    left(
        32,
        344,
        f"30B at 90% of standalone throughput needs {reduced['pc_count']} PCs ({usd(reduced['fleet_usd'])}, {usd(reduced['savings_usd'])} less). Only two PCs were tested together as independent copies.",
        548,
        8.9,
    )
    left(
        32,
        358,
        f"At 64 streams per device, the separate 30B load test projects to {peak['pc_count']} PCs ({usd(peak['fleet_usd'])}, {usd(-peak['savings_usd'])} more).",
        548,
        9.2,
        "S",
        AMBER,
    )

    section(385, "02", "Running one model across multiple PCs", "Measured tok/s   ·   One response")
    left(
        32,
        401,
        "All six 12B–35B models ran faster on one PC. The 70B weights alone exceed 32 GB, so we split them across two PCs.",
        548,
        9.25,
    )
    box(32, 411, 548, 19, TINT)
    left(38, 424, "Cascadia / OpenVINO", 114, 8.2, "S", MUTED)
    for x, label in [
        (203, "Fits on"),
        (261, "Split test"),
        (319, "Layers"),
        (394, "PTL 1 alone"),
        (466, "Split rate"),
        (574, "Five-run range"),
    ]:
        head(x, 424, label)
    for j, key in enumerate(MAIN):
        q = rows[key]
        y = 443 + j * 17.45
        if j % 2 or key == "llama70":
            box(32, y - 12.4, 548, 17.45, LIGHT if key == "llama70" else "#f7f9fa")
        left(38, y, SHORT[key], 120, 9.15, "S")
        r(203, y, "1 PC" if key in MAIN[:-1] else "2 PCs", 43)
        r(261, y, f"{q['pcs']} PCs", 50)
        r(319, y, q["layer_split"], 49)
        r(
            394,
            y,
            f"{rows[key + '-local']['decode_tps']:.2f}" if key in MAIN[:-1] else "Doesn’t fit",
            66,
            9.05,
        )
        r(466, y, f"{q['decode_tps']:.2f}", 60, 9.75, "B", BLUE)
        digits = 3 if round(q["min_tps"], 2) == round(q["max_tps"], 2) else 2
        r(574, y, f"{q['min_tps']:.{digits}f} – {q['max_tps']:.{digits}f}", 96)
    line(554)
    left(
        32,
        568,
        f"Two PCs cost {usd(rows['llama70']['layout_usd'])}. On 30B, one split reply ran at {rows['qwen30']['decode_tps']:.2f} tok/s. With a copy per PC, 16 replies totaled {pair['paired_tps']:.2f} tok/s.",
        548,
        8.6,
        "R",
        MUTED,
    )
    box(32, 580, 548, 72, PAPER)
    t(42, 594, "EARLIER CASCADIA TESTS   /   DIFFERENT WORKLOADS", 8.5, "B", BLUE)
    r(570, 594, "No H100 comparison for 70B, 122B or 975B", 219, 8.45, "S", MUTED)
    a, b, c, d, u, v = (
        rows[k] for k in ["one35", "two35", "three35", "three122", "inkling-1", "inkling-88"]
    )
    left(42, 610, "Qwen3.6 35B-A3B", 110, 9.4, "S")
    left(
        156,
        610,
        f"1 PC ran at {a['decode_tps']:.2f} tok/s, 2 at {b['decode_tps']:.2f} and 3 at {c['decode_tps']:.2f}. Each had 32 GB.",
        414,
        9.35,
    )
    left(42, 626, "Qwen3.5 122B-A10B", 110, 9.4, "S")
    left(
        156,
        626,
        f"3 × 32 GB PCs ({usd(d['layout_usd'])}) delivered {d['decode_tps']:.2f} tok/s with a 2 ms GPU keep-alive.",
        414,
        9.35,
    )
    left(42, 642, "Inkling 975B", 110, 9.4, "S")
    left(
        156,
        642,
        f"11 × 64 GB PCs ({usd(u['layout_usd'])}) delivered {u['decode_tps']:.2f} tok/s at 1 stream and {v['decode_tps']:.2f} total at 88.",
        414,
        9.35,
    )

    left(
        32,
        668,
        "Panther Lake Machine 1 (PTL 1) · Ubuntu     /     Panther Lake Machine 2 (PTL 2) · Windows 11",
        548,
        9.05,
        "S",
    )
    info = [
        "Each PC uses a Core Ultra X7 358H, Arc B390 and 32 GB DDR5. Tables 1 and 2 show five-run medians after warm-up. Each request",
        "uses 512 input and 256 output tokens. Both Qwen3.6 setups in Table 2 add five control tokens. Qwen3 14B often returned numbers.",
        "Table 1 uses OpenVINO INT4 through Cascadia or direct OpenVINO GenAI (*). The H100 runs vLLM with BF16 or MXFP4 experts",
        "for gpt-oss. Quality may differ. Table 2 matches the engine and client across layouts. Fit depends on format, RAM and context.",
        "Earlier Qwen runs used 975 in / 256 out and a first-token probe. Inkling used a custom engine, 23–48 in / 128 out and two phases.",
        "The PC price covers the barebone, RAM and SSD. The H100 SXM 80 GB price excludes its server. Both exclude networking, software,",
        "tax, energy and support. Fleet costs assume linear scaling unless stated. These are estimates for equipment purchases only.",
    ]
    for i, s in enumerate(info):
        left(32, 682 + i * 11.3, s, 548, 8.55, "R", MUTED)
    line(759)
    t(32, 774, "Sources", 8.5, "B")
    x = 75
    for label, url in [
        ("PC", PRICES["components"][0]["url"]),
        ("32 GB", PRICES["components"][1]["url"]),
        ("64 GB", PRICES["ram_64gb"]["url"]),
        ("SSD", PRICES["components"][2]["url"]),
        ("Cascadia v0.2.7", BASE),
        ("70B conversion", "https://huggingface.co/{repo}/tree/{revision}".format(**extra())),
        ("35B / 122B study", ECG_URL),
        ("975B study", INK_URL),
    ]:
        x = link(x, 774, label, url)
    require(x <= 590, "source links overflow")
    page.showPage()
    page.save()


def check(study):
    """Reject clips, collisions, private metadata, lost figures and nonpublic sources."""
    from collections import Counter
    from pathlib import Path
    from zipfile import ZipFile

    import pymupdf
    from pptx import Presentation

    from sharing import assert_private_details_absent
    from site_preview import check_pdf_layout

    costs, _, splits = brief_data(study)
    with pymupdf.open(OUT / "intel-decode.pdf") as doc:
        require(len(doc) == 1, "one page required")
        page = doc[0]
        check_pdf_layout(page)
        content = page.get_text()
        links = [r["uri"] for r in page.get_links()]
        require(
            len(links) == len(set(links)) == 8
            and all(x.startswith("https://") for x in links)
            and {p["url"] for p in PRICES["components"] + [PRICES["ram_64gb"]]}.issubset(links)
            and {BASE, ECG_URL, INK_URL}.issubset(links),
            "brief sources",
        )
        assert_private_details_absent(content + str(doc.metadata) + str(links))
        tokens = Counter(content.split())
        expected = Counter()
        for k in MAIN[:-1]:
            for n in (1, 8):
                row = costs["primary", k, n, 100]
                expected.update([f"{row['pc_tps']:,.2f}", f"{row['reference_tps']:,.2f}"])
            expected[usd(row["fleet_usd"])] += 1
            expected[usd(abs(row["savings_usd"]))] += 1
        for k in MAIN + [j + "-local" for j in MAIN[:-1]] + ["three122", "inkling-1", "inkling-88"]:
            expected[f"{splits[k]['decode_tps']:.2f}"] += 1
        require(not expected - tokens, "missing figures in handout " + str(expected - tokens))
    with pymupdf.open(OUT / "panther-lake-slides.pdf") as deck:
        require(len(deck) == 2, "slide count")
        for page in deck:
            check_pdf_layout(page)
            assert_private_details_absent(page.get_text() + str(deck.metadata))
    path = OUT / "panther-lake-slides.pptx"
    with ZipFile(path) as src:
        for name in src.namelist():
            require(not Path(name).is_absolute() and ".." not in Path(name).parts, "invalid slide path")
            if name.startswith(("ppt/slides/", "ppt/notesSlides/")) and name.endswith(".xml"):
                assert_private_details_absent(src.read(name).decode())
            if name.endswith(".rels"):
                require(b'TargetMode="External"' not in src.read(name), "linked resource")
    slides = Presentation(path).slides
    require(
        all(s.has_notes_slide and len(s.notes_slide.notes_text_frame.text) > 300 for s in slides),
        "missing speaker notes",
    )
    text = [" ".join(s.text for s in slide.shapes if s.has_text_frame) for slide in slides]
    require(len(slides) == 2 and "$8,000" in text[0] and "$15,800" in text[0], "slide prices")
    for k in MAIN + [j + "-local" for j in MAIN[:-1]] + ["three122", "inkling-1", "inkling-88"]:
        require(f"{splits[k]['decode_tps']:.2f}" in text[1], "missing slide sharding rate")
    for key in MAIN[:-1]:
        baseline = splits[key + "-local"]["decode_tps"]
        pct = (splits[key]["decode_tps"] - baseline) * 100 / baseline
        require(f"{pct:+.1f}%".replace("-", "−") in text[1], "missing placement change")
        price = costs["primary", key, 8, 100]
        require(
            usd(price["fleet_usd"]) in text[0] and usd(abs(price["savings_usd"])) in text[0],
            "incomplete price slide",
        )
    for svg in ["sharding", "pcs-per-h100"]:
        assert_private_details_absent((OUT / (svg + ".svg")).read_text())
    print("Verified handout,", len(links), "source links and native slides")
