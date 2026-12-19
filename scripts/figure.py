"""Render a static, accessible comparison in the private repository overview."""

from xml.etree import ElementTree as et

from analyze import HW, ROOT, require
from pricing import PRICES, primary
from report import BLUE, GREEN, INK, LABEL, MUTED, RULE


def build(study):
    costs = {r["key"]: r for r in primary(study)}
    points = {
        (r["key"], r["streams"]): r
        for r in study.estimates
        if r["device"] == "alpha" and r["reference_run"].startswith("h100-")
    }
    selected = sorted(
        (r for (_, n), r in points.items() if n == 8),
        key=lambda r: (r["replicas"], r["key"]),
    )
    require(selected, "chart requires a measured eight-stream comparison")
    height = 204 + 48 * len(selected)
    chart = et.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "width": "960",
            "height": str(height),
            "viewBox": f"0 0 960 {height}",
            "role": "img",
            "aria-labelledby": "title description",
            "font-family": "Arial, Helvetica, sans-serif",
        },
    )
    et.SubElement(chart, "title", id="title").text = "Panther Lake PCs to match one H100 SXM"
    desc = et.SubElement(chart, "desc", id="description")
    host = HW["alpha"]
    machine = f"{host['full_label']} ({host['short_label']})"
    descriptions = []

    def text(group, x, y, message, size=16, color=INK, weight=400, anchor="start"):
        node = et.SubElement(group, "text", x=str(x), y=str(y), fill=color)
        node.attrib.update({"font-size": str(size), "font-weight": str(weight), "text-anchor": anchor})
        node.text = str(message)

    def rect(group, x, y, w, h, color, radius=0):
        et.SubElement(
            group, "rect", x=str(x), y=str(y), width=str(w), height=str(h), rx=str(radius), fill=color
        )

    rect(chart, 0, 0, 960, height, "#ffffff", 12)
    rect(chart, 0, 0, 960, 5, BLUE)
    text(chart, 24, 42, "Panther Lake PCs to match one H100 SXM", 27, INK, 700)
    text(
        chart,
        24,
        70,
        f"{machine} · {host['os_label']} · 32 GB   /   One block per PC, eight requests per device",
        17,
        MUTED,
    )
    rect(chart, 18, 89, 924, 38, "#edf4fa", 5)
    text(chart, 28, 114, "Model", 16, INK, 700)
    text(chart, 233, 114, "Projected PCs", 16, INK, 700)
    text(chart, 525, 114, "Requests", 15, INK, 700, "end")
    text(chart, 653, 114, "Fleet cost", 15, INK, 700, "end")
    text(chart, 820, 114, "vs. H100", 15, INK, 700, "end")
    text(chart, 932, 114, "H100 speed¹", 15, INK, 700, "end")
    maximum = max(p["replicas"] for p in selected)
    step = min(10.0, 179 / (maximum + (maximum - 1) // 5 * 0.35))
    for i, p in enumerate(selected):
        y = 127 + i * 48
        key = p["key"]
        solo = points[key, 1]["raw_ratio"]
        count = p["replicas"]
        group = et.SubElement(chart, "g", id=key)
        label = LABEL[key]
        budget = costs[key]
        delta = budget["savings_usd"]
        comparison = f"${abs(delta):,} " + ("less" if delta > 0 else "more" if delta < 0 else "difference")
        descriptions.append(
            f"{label} needs {count} PCs serving {p['total_requests']} independent requests. "
            f"Budget ${budget['fleet_usd']:,}, {comparison} than an H100. One reply on the H100 is {solo:.2f} times as fast."
        )
        if i:
            rect(group, 24, y, 910, 1, RULE)
        if key == "qwen30":
            text(group, 28, y + 20, "Qwen3 30B-A3B", 17, INK, 700)
            text(group, 28, y + 38, "Instruct 2507", 14, MUTED)
        else:
            text(group, 28, y + 30, label, 17, INK, 600)
        for j in range(count):
            unit = et.SubElement(group, "g", {"class": "pc"})
            x = round(233 + step * (j + (j // 5) * 0.35), 2)
            w = round(step * 0.79, 2)
            rect(unit, x, y + 14, w, 20, GREEN, 2)
            rect(unit, x + w / 2 - 1.2, y + 28, 2.4, 2.4, "#ffffff", 1.2)
        text(group, 653, y + 30, f"${budget['fleet_usd']:,}", 17, INK, 600, "end")
        text(group, 820, y + 30, comparison, 17, GREEN if delta >= 0 else "#a44612", 700, "end")
        text(group, 449, y + 31, count, 21, GREEN, 700, "end")
        text(group, 525, y + 30, p["total_requests"], 18, INK, 500, "end")
        text(group, 932, y + 30, f"{solo:.2f}×", 18, BLUE, 700, "end")
    desc.text = f"{machine} runs {host['os_label']}. " + " ".join(descriptions)
    rect(chart, 24, height - 77, 910, 1, RULE)
    text(
        chart,
        26,
        height - 49,
        f"Hardware only · ${PRICES['ptl_32gb_usd']:,} per PC vs. ${PRICES['h100_usd']:,} for one H100. All PCs run separate copies. Fleet rates assume linear scaling.",
        15,
        MUTED,
    )
    text(
        chart,
        26,
        height - 22,
        "¹ H100 speed relative to one PC for a single response. Adding copies increases capacity for independent requests.",
        15,
        MUTED,
    )
    et.indent(chart)
    (ROOT / "report/pcs-per-h100.svg").write_text(
        et.tostring(chart, encoding="unicode") + "\n", encoding="utf-8"
    )
