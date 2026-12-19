"""Render the private letter-size brief. Does not contact a network service."""

from datetime import date

from analyze import HW, MODELS, ROOT
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

OUT = ROOT / "report"
URL = "https://github.com/labscommunity/intel-decode-bench"
INK = "#102a3b"
MUTED = "#415c6a"
BLUE = "#064dc0"
GREEN = "#007262"
RULE = "#cad7df"
TINT = "#eff5fc"
LABEL = {
    "qwen30": "Qwen3 30B-A3B Instruct 2507",
    "gemma12": "Gemma 4 12B IT",
    "qwen14": "Qwen3 14B",
    "oss20": "gpt-oss-20b",
    "qwen27": "Qwen3.6 27B",
    "qwen35": "Qwen3.6 35B-A3B",
}
for k, style in [("R", "Regular"), ("B", "Bold"), ("S", "SemiBold")]:
    pdfmetrics.registerFont(TTFont(k, str(OUT / "fonts" / ("IBMPlexSans-" + style + ".ttf"))))


def build(study, site_url=None, destination=None):
    points, refs, pairs = study.pcs, study.references, study.estimates
    paired, scenarios, wide_counts = study.paired, study.fixed_eight, study.large_counts
    c = canvas.Canvas(
        str(destination or OUT / "device-matrix.pdf"), pagesize=(612, 792), invariant=1, pageCompression=1
    )
    c.setTitle("Intel PC decode throughput per NVIDIA GPU")
    c.setAuthor("Cascadia")
    c.setSubject(
        "Device measurements at one to 64 streams"
        if site_url
        else "Private device measurements at one to 64 streams"
    )

    def line(x1, y, x2, color=RULE, width=0.6):
        c.setLineWidth(width)
        c.setStrokeColor(HexColor(color))
        c.line(x1, 792 - y, x2, 792 - y)

    def rect(x, y, w, h, col):
        c.setFillColor(HexColor(col))
        c.rect(x, 792 - y - h, w, h, fill=1, stroke=0)

    def tx(x, y, s, size=10, font="R", col=INK, align="left", maxw=None):
        if maxw and pdfmetrics.stringWidth(s, font, size) > maxw + 0.1:
            raise ValueError((s, pdfmetrics.stringWidth(s, font, size), maxw))
        c.setFillColor(HexColor(col))
        c.setFont(font, size)
        {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}[align](
            x, 792 - y, s
        )

    def para(x, y, w, s, sz=9.5, lh=12.2, col=MUTED):
        row = ""
        for word in s.split():
            trial = (row + " " + word).strip()
            if pdfmetrics.stringWidth(trial, "R", sz) > w:
                tx(x, y, row, sz, "R", col)
                y += lh
                row = word
            else:
                row = trial
        if row:
            tx(x, y, row, sz, "R", col)
        return y

    def link(x, y, label, target):
        tx(x, y, label, 8.5, "S", BLUE)
        w = pdfmetrics.stringWidth(label, "S", 8.5)
        c.linkURL(target, (x, 792 - y - 3, x + w, 792 - y + 9), relative=0, thickness=0)

    allpoints = points + refs
    groups = {(p["device"], p["key"], p["concurrency"]): p for p in allpoints}
    ratios = {(p["reference_run"].split("-")[0], p["device"], p["key"], p["streams"]): p for p in pairs}
    order = [key for key in MODELS if any(p["key"] == key for p in allpoints)]
    refs_order = [d for d in ("h100", "gh200", "b200", "rtx6000") if any(p["device"] == d for p in refs)]
    hosts = ["alpha", "beta", "lunar"]
    names = {
        **{d: HW[d]["short_label"] for d in hosts},
        "h100": "H100 SXM",
        "b200": "B200 SXM",
        "gh200": "GH200",
        "rtx6000": "RTX 6000",
    }
    devices = hosts + refs_order
    days = sorted({date.fromisoformat(p["date"]) for p in allpoints})
    stamp = days[-1].strftime("%d %b %Y").upper()
    if len(days) > 1:
        stamp = days[0].strftime("%d %b").upper() + " – " + stamp
    gpu = refs_order[0]
    focus = next(
        k
        for k in ["qwen30", "qwen14", "oss20", "qwen35", "gemma12", "qwen27"]
        if (gpu, "alpha", k, 8) in ratios
    )
    one = ratios[gpu, "alpha", focus, 1]
    eight = ratios[gpu, "alpha", focus, 8]
    rect(0, 0, 612, 5, BLUE)
    tx(36, 27, "CASCADIA    /    DECODE THROUGHPUT", 9.1, "B", BLUE)
    tx(
        576,
        27,
        ("STUDY     •     " if site_url else "PRIVATE     •     ") + stamp,
        8.9,
        "S",
        MUTED,
        "right",
    )
    line(36, 37, 576)
    title = "How many Intel PCs match one " + ("H100?" if refs_order == ["h100"] else "NVIDIA GPU?")
    tx(35, 69, title, 26.5 if len(refs_order) == 1 else 24, "B", INK, maxw=542)
    first_pc, second_pc = names["alpha"], names["beta"]
    for x, dev in [(36, "alpha"), (307, "beta")]:
        hw = HW[dev]
        heading = f"{hw['full_label']} ({hw['short_label']})  ·  {hw['os_label']}"
        tx(x, 89, heading, 10.4, "S", MUTED, maxw=269)
    rect(36, 101, 540, 71, INK)
    tx(51, 116, LABEL[focus] + "   /   Eight requests per device", 9.65, "S", "#d3e6f1", maxw=510)
    for x, val, desc, col in [
        (51, f"{eight['reference_tps']:.2f}", "tok/s on one " + names[gpu], "#ffffff"),
        (226, f"{eight['pc_tps']:.2f}", "tok/s on " + HW["alpha"]["label"], "#ffffff"),
        (398, f"{eight['replicas']} PCs", f"projected at {eight['total_requests']} requests", "#78f1d1"),
    ]:
        tx(x, 144, val, 25.2, "B", col, maxw=153)
        tx(x, 161, desc, 9.3, "S", "#d3e6f1", maxw=164)
    for x in [209, 381]:
        rect(x, 125, 0.6, 37, "#496271")
    tx(
        36,
        188,
        f"One {names[gpu]} decoded a single response {one['raw_ratio']:.2f}× as fast as {first_pc}. Extra PCs serve separate requests.",
        9.7,
        "S",
        INK,
        maxw=540,
    )
    if eight["fixed_demand_pcs"] is None:
        fixed_summary = (
            f"At the same request count, all {len(pairs)} PC projections fell short."
            if all(p["fixed_demand_pcs"] is None for p in pairs)
            else f"At eight requests each, the GPU was {eight['raw_ratio']:.2f}× as fast."
        )
        tx(
            36,
            201,
            fixed_summary
            + f" With eight requests total, {first_pc} replicas reach at most {eight['fixed_demand_tps']:.2f} tok/s.",
            9.0,
            "R",
            MUTED,
            maxw=540,
        )
    tx(36, 222, "Measured decode rates", 14.4, "B")
    tx(576, 221, "MEDIAN TOKENS / SECOND", 8.4, "S", MUTED, "right")
    first = 155 if len(devices) >= 6 else 173
    width = (576 - first) / len(devices)

    def model_label(key):
        return {"qwen30": "Qwen3 30B-A3B 2507"}.get(key, LABEL[key])

    def pair_columns(x0, span, top):
        for n, lab in enumerate(["1 stream", "8 total"]):
            tx(
                x0 + span * (n + 0.5) / 2,
                top,
                lab,
                7.8,
                "S",
                MUTED if not n else BLUE,
                "center",
                span / 2 - 1,
            )

    rect(36, 230, 540, 32, TINT)
    tx(43, 243, "Model", 9.1, "B", INK)
    tx(43, 255, "* OpenVINO direct", 7.9, "S", MUTED)
    for j, d in enumerate(devices):
        x = first + width * j
        rect(x, 235, 0.5, 22, RULE)
        heading = {"alpha": f"{first_pc} / Ubuntu", "beta": f"{second_pc} / Win 11"}.get(d, names[d])
        tx(x + width / 2, 243, heading, 8.5 if len(devices) >= 6 else 9.1, "B", INK, "center", width - 4)
        pair_columns(x, width, 255)
    y = 262
    h = 19.5
    for i, k in enumerate(order):
        if i:
            line(36, y, 576)
        mid = y + h / 2 + 3
        asterisk = " *" if k in ["qwen27", "qwen35", "gemma12"] else ""
        tx(43, mid, model_label(k) + asterisk, 9.25, "S", INK, maxw=128)
        for j, d in enumerate(devices):
            x = first + j * width
            for n, count in enumerate([1, 8]):
                pt = groups.get((d, k, count))
                txt = f"{pt['decode_tps']:.2f}" if pt else "—"
                tx(
                    x + width * (n + 1) / 2 - 4,
                    mid,
                    txt,
                    (7.85 if len(devices) >= 6 else 8.8) if len(devices) >= 5 else 9.15,
                    "S" if n else "R",
                    (BLUE if n else INK) if pt else "#7f98a5",
                    "right",
                    width / 2 - (3.5 if len(devices) >= 6 else 5),
                )
        y += h
    line(36, y, 576)
    note = "Blue shows 8-stream totals. A dash means no result."
    for chat in study.chat_counts:
        if chat["device"] != "alpha" or chat["streams"] != 8:
            continue
        ref = chat["reference_run"].split("-", 1)[0]
        base = ratios[ref, "alpha", "qwen14", 8]
        if base["replicas"] != chat["replicas"]:
            note += f" 14B often listed numbers. Chat moved the {first_pc} count for {names[ref]} from {base['replicas']} to {chat['replicas']}."
            break
    else:
        note += " Qwen3 14B often produced numeric lists. See the separate chat check."
    tx(
        36,
        y + 13,
        note,
        8.8,
        "R",
        MUTED,
        maxw=540,
    )
    ty = max(y + 39, 385)
    tx(36, ty, "Estimated PCs to match one GPU", 14, "B")
    tx(576, ty - 1, "1   /   8  INDEPENDENT REQUESTS PER DEVICE", 8, "S", GREEN, "right")
    top = ty + 10
    left = 173
    span = (576 - left) / len(refs_order)
    rect(36, top, 540, 34, "#eaf6f2")
    tx(43, top + 15, "Model", 9, "B", INK)
    tx(43, top + 27, "Linear scaling, rounded up", 7.9, "R", MUTED)
    for j, d in enumerate(refs_order):
        x = left + span * j
        rect(x, top + 5, 0.55, 24, "#b4d6ce")
        tx(
            x + span / 2,
            top + 13.2,
            ("Quadro RTX 6000" if d == "rtx6000" else names[d])
            + "  /  "
            + {"h100": "80 GB", "b200": "180 GB", "gh200": "96 GB", "rtx6000": "24 GB"}[d],
            9.25,
            "B",
            GREEN,
            "center",
        )
        for m, system in enumerate(hosts):
            tx(x + (m + 0.5) * span / 3, top + 26.4, names[system], 8.3, "S", MUTED, "center")
    y = top + 34
    for i, k in enumerate(order):
        if k == focus:
            rect(36, y, 540, 18, "#f2faf7")
        if i:
            line(36, y, 576)
        tx(43, y + 12, model_label(k), 9.1, "S", INK, maxw=128)
        for j, d in enumerate(refs_order):
            x = left + span * j
            for m, system in enumerate(hosts):
                a, b = [ratios.get((d, system, k, cnt)) for cnt in [1, 8]]
                val = f"{a['replicas']} / {b['replicas']}" if a and b else "—"
                tx(
                    x + (m + 0.5) * span / 3,
                    y + 12,
                    val,
                    8.9 if len(refs_order) >= 3 else 9.7,
                    "S",
                    GREEN if a else "#7f98a5",
                    "center",
                    span / 3 - 4,
                )
        y += 18
    line(36, y, 576)
    focus_name = "Qwen3 30B" if focus == "qwen30" else model_label(focus)
    counts = (
        f"For {first_pc} vs {names[gpu]} on {focus_name} at 8 streams, {eight['raw_ratio']:.2f}× "
        f"rounds up to {eight['replicas']} PCs ({eight['low']}–{eight['high']} across runs)."
    )
    if study.memory_changes:
        m = {r["concurrency"]: r for r in study.memory_changes if r["key"] == "qwen35"}
        counts += (
            f" Raising {second_pc}’s GPU memory limit to 85% and restarting lifted 35B "
            f"from {m[1]['tps_57']:.2f} to {m[1]['tps_85']:.2f} tok/s at 1 stream and {m[8]['tps_57']:.2f} to {m[8]['tps_85']:.2f} at 8. "
            f"Other {second_pc} rows use 57%."
        )
    t = para(36, y + 14, 540, counts, 9.15, 11.6, INK)
    y = max(583, t + 20)
    tx(36, y, "How to read the comparison", 11.8, "B")
    t = para(
        36,
        y + 14,
        540,
        "Both Panther Lake PCs use a Core Ultra X7 358H, Arc B390 and 32 GB DDR5-4800. Lunar Lake uses Ultra 7 258V, Arc 140V and 32 GB LPDDR5X-8533 on Windows 11. B200 and GB300 were unavailable.",
        9.1,
        11.5,
    )
    backend = "vLLM " + refs[0]["version"]
    t = para(
        36,
        t + 15,
        540,
        "Input IDs match. Intel uses INT4 via Cascadia 0.2.7 and OpenVINO GenAI 2026.4.1 or direct OpenVINO (*). NVIDIA uses "
        + backend
        + " on CUDA. H100 and GH200 use BF16 or MXFP4 experts for gpt-oss. Quadro uses Qwen’s AWQ INT4.",
        9.1,
        11.5,
    )
    t = para(
        36,
        t + 15,
        540,
        "Five warm greedy runs per load, 512 input and 256 output tokens per request. Decode spans the latest first token to the earliest last token. We timed Cascadia streams and OpenVINO or vLLM engine steps.",
        9.1,
        11.5,
    )
    if t > 703:
        raise ValueError(("footer overlap", t))
    wide = next(
        (
            s
            for s in scenarios
            if s["key"] == focus
            and s["pc"] == "alpha"
            and s["gpu_streams"] == 64
            and s["gpu"].startswith(gpu.upper())
        ),
        None,
    )
    dual = next((p for p in paired if p["key"] == focus and p["per_pc"] == 8), None)
    equal = next(
        (
            r
            for r in wide_counts
            if r["key"] == focus
            and r["device"] == "alpha"
            and r["streams"] == 64
            and r["gpu"].startswith(gpu.upper())
        ),
        None,
    )
    if wide:
        rect(36, 711, 540, 35, TINT)
        # Include both measured Hopper targets when the high-load control is available.
        if equal:
            headline = f"{focus_name}, 64 streams each · {first_pc} at {equal['pc_tps']:.2f} tok/s"
            for d in ("h100", "gh200"):
                other = next(
                    (
                        r
                        for r in wide_counts
                        if r["key"] == focus
                        and r["device"] == "alpha"
                        and r["streams"] == 64
                        and r["gpu"].startswith(d.upper())
                    ),
                    None,
                )
                if other:
                    headline += f" · {d.upper()} {other['reference_tps']:,.2f} ({other['replicas']} PCs)"
        else:
            headline = f"{focus_name}, 64 GPU streams · {names[gpu]} {wide['gpu_tps']:,.2f} tok/s. That projects to {wide['hypothetical_pcs']} replicas of {first_pc} at eight streams each."
        tx(43, 724, headline, 8.85, "S", BLUE, maxw=526)
        if dual:
            detail = f"{focus_name}, eight streams each · {first_pc} and {second_pc} delivered {dual['paired_tps']:.2f} tok/s together, {dual['ratio'] * 100:.1f}% of their standalone sum."
        else:
            detail = "The 64-stream test used a larger scheduler and repeated the eight prompts with prefix reuse off. Peak capacity is unknown."
        tx(43, 738, detail, 8.65, "R", INK, maxw=526)
    line(36, 754, 576)
    if site_url:
        link(36, 771, "Calculator", site_url + "index.html")
        link(102, 771, "Counts", site_url + "capacity.csv")
        link(152, 771, "Rates", site_url + "measurements.csv")
        link(193, 771, "Method", site_url + "method.html")
        link(247, 771, "Sources", site_url + "method.html#sources")
    else:
        link(36, 771, "Counts and ranges", URL + "/blob/main/derived/capacity.csv")
        link(134, 771, "Raw data", URL + "/tree/main/raw")
        link(190, 771, "Protocol", URL + "/blob/main/docs/PROTOCOL.md")
        link(244, 771, "Sources", URL + "/blob/main/docs/RESEARCH.md")
    tx(
        576,
        771,
        f"{sum(x['requests'] for x in allpoints):,} primary requests   /   {sum(x['generated_tokens'] for x in allpoints):,} output tokens",
        8.5,
        "S",
        MUTED,
        "right",
    )
    c.showPage()
    c.save()


if __name__ == "__main__":
    from corpus import collect_study

    build(collect_study())
