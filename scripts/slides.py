"""Export native PowerPoint shapes and vector PDF pages from one point-based layout."""

from datetime import datetime
from io import BytesIO
from xml.etree import ElementTree as et
from zipfile import ZipFile

from lxml import etree as xml
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Pt
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas

from analyze import require
from brief import AMBER, BLUE, GREEN, INK, LIGHT, MAIN, MUTED, PAPER, RULE, SHORT, TINT, TURQUOISE, WHITE
from brief import brief_data, primary_label, usd
from pricing import PRICES
from report import OUT
from sharing import assert_private_details_absent, write_archive

SIZE = (960, 540)
TITLE = "Cascadia on Panther Lake | Throughput, cost and sharding"


class Deck:
    """Every visible label and mark is editable. Canvas coordinates count down from the top."""

    def __init__(self, folder):
        self.folder = folder
        self.pdf = canvas.Canvas(
            str(folder / "panther-lake-slides.pdf"), pagesize=SIZE, invariant=1, pageCompression=1
        )
        self.pdf.setTitle(TITLE)
        self.pdf.setAuthor("Cascadia")
        self.ppt = Presentation()
        self.ppt.slide_width = Pt(SIZE[0])
        self.ppt.slide_height = Pt(SIZE[1])
        props = self.ppt.core_properties
        props.title = TITLE
        props.author = props.last_modified_by = "Cascadia"
        props.created = props.modified = datetime.fromisoformat(PRICES["as_of"])
        props.comments = "Equipment scenarios and measured decode throughput."
        self.slide = None
        self.svg = None

    def page(self, number, title, topic, description):
        if self.slide is not None:
            self.pdf.showPage()
        self.slide = self.ppt.slides.add_slide(self.ppt.slide_layouts[6])
        self.svg = et.Element(
            "svg",
            {
                "xmlns": "http://www.w3.org/2000/svg",
                "width": "960",
                "height": "540",
                "viewBox": "0 0 960 540",
                "role": "img",
                "aria-labelledby": "title description",
                "font-family": "Arial, Helvetica, sans-serif",
            },
        )
        et.SubElement(self.svg, "title", id="title").text = title
        et.SubElement(self.svg, "desc", id="description").text = description
        self.box(0, 0, 960, 540, WHITE)
        self.box(0, 0, 960, 5, BLUE)
        self.label(32, 31, 650, "CASCADIA     /     " + topic, 12, True, BLUE)
        self.label(
            680, 31, 248, "19 DEC 2026      /      " + number + "  OF  02", 11.5, True, MUTED, right=True
        )
        self.label(32, 69, 898, title, 29, True)

    def box(self, x, y, w, h, color):
        require(0 <= x < x + w <= 960.01 and 0 <= y < y + h <= 540.01, "shape bounds")
        self.pdf.setFillColor(HexColor(color))
        self.pdf.rect(x, 540 - y - h, w, h, stroke=0, fill=1)
        et.SubElement(self.svg, "rect", x=str(x), y=str(y), width=str(w), height=str(h), fill=color)
        shape = self.slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(x), Pt(y), Pt(w), Pt(h))
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(color[1:])
        shape.line.fill.background()
        shape.shadow.inherit = False

    def notes(self, *paragraphs):
        content = "\n\n".join(paragraphs)
        assert_private_details_absent(content)
        self.slide.notes_slide.notes_text_frame.text = content

    def label(self, x, y, w, value, size=14, bold=False, color=INK, right=False):
        value = str(value)
        font = "Helvetica-Bold" if bold else "Helvetica"
        width = max(pdfmetrics.stringWidth(value, f, size) for f in (font, "B" if bold else "R"))
        require(
            width <= w - 1 and x >= 0 and x + w <= 960 and y - size > 0 and y + size * 0.3 <= 540,
            f"slide bounds {width:.1f}/{w}: {value}",
        )
        assert_private_details_absent(value)
        self.pdf.setFont("B" if bold else "R", size)
        self.pdf.setFillColor(HexColor(color))
        origin = x + w if right else x
        (self.pdf.drawRightString if right else self.pdf.drawString)(origin, 540 - y, value)
        et.SubElement(
            self.svg,
            "text",
            x=str(origin),
            y=str(y),
            fill=color,
            **{
                "font-size": str(size),
                "font-weight": ("700" if bold else "400"),
                "text-anchor": ("end" if right else "start"),
            },
        ).text = value
        shape = self.slide.shapes.add_textbox(Pt(x), Pt(y - size * 0.94), Pt(w), Pt(size * 1.24))
        shape.name = value[:80]
        tf = shape.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(0)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.word_wrap = False
        p = tf.paragraphs[0]
        p.space_after = p.space_before = Pt(0)
        p.alignment = PP_ALIGN.RIGHT if right else PP_ALIGN.LEFT
        run = p.add_run()
        run.text = value
        run.font.name = "Arial"
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = RGBColor.from_string(color[1:])

    def save(self):
        self.pdf.showPage()
        self.pdf.save()
        et.indent(self.svg)
        (self.folder / "sharding.svg").write_text(et.tostring(self.svg, encoding="unicode") + "\n")
        # python-pptx 1.0.2 adds the notes master relationship but omits the
        # corresponding presentation entry. Quick Look needs both to open it.
        root = self.ppt.element
        root.find(qn("p:sldSz")).set("type", "screen16x9")
        (master,) = [rel.rId for rel in self.ppt.part.rels.values() if rel.reltype == RT.NOTES_MASTER]
        master_list = root.find(qn("p:notesMasterIdLst"))
        if master_list is None:
            master_list = xml.Element(qn("p:notesMasterIdLst"))
            root.find(qn("p:sldMasterIdLst")).addnext(master_list)
            xml.SubElement(master_list, qn("p:notesMasterId"), {qn("r:id"): master})
        require(master_list[0].get(qn("r:id")) == master, "incorrect notes master reference")
        buf = BytesIO()
        self.ppt.save(buf)
        with ZipFile(buf) as z:
            entries = {name: z.read(name) for name in z.namelist()}
        path = self.folder / "panther-lake-slides.pptx"
        write_archive(path, entries)
        require(len(Presentation(path).slides) == 2, "slide count")


def replicas(d, costs, focus):
    d.page(
        "01",
        "What would it cost to match one H100?",
        "PANTHER LAKE   /   INDEPENDENT COPIES",
        "Aggregate decode at eight streams per device. Costs assume linear scaling with independent requests.",
    )
    tx = d.label
    tx(
        32,
        95,
        897,
        "Panther Lake Machine 1 (PTL 1) · Ubuntu · 32 GB · Arc B390     /     H100 SXM 80 GB     /     8 streams per device",
        15,
        False,
        MUTED,
    )
    d.box(32, 111, 896, 33, TINT)
    headers = [
        (40, 182, "Model"),
        (229, 75, "PC tok/s"),
        (313, 93, "H100 tok/s"),
        (420, 56, "PCs"),
        (478, 98, "PC requests"),
        (590, 110, "Fleet cost"),
        (721, 198, "vs. $25,000 H100"),
    ]
    for i, (x, w, s) in enumerate(headers):
        tx(x, 133, w, s, 13, True, MUTED, i > 0)
    full = costs["primary", "qwen30", 8, 100]
    lower = costs["primary", "qwen30", 8, 90]
    d.notes(
        "How much hardware would serve a queue of independent requests?",
        f"On Qwen3 30B, one H100 SXM served eight requests at {full['reference_tps']:.2f} tokens/s. "
        f"One 32 GB Panther Lake PC served eight at {full['pc_tps']:.2f}. Divide the unrounded rates "
        f"and round up to {full['pc_count']} PCs. This assumes {full['fleet_requests']} independent "
        "requests across the fleet. We tested two physical PCs together.",
        f"With eight total requests, the best projection at the tested loads is {focus['fixed_demand_tps']:.2f} "
        "tokens/s. The H100 also leads on a single reply. More demand can change the economics, as shown "
        "by the 64-stream test.",
        f"At 90% of the summed standalone throughput, {lower['pc_count']} PCs cost {usd(lower['fleet_usd'])}, "
        f"or {usd(lower['savings_usd'])} less than the assumed accelerator price. The calculator accepts "
        "purchase quotes. These estimates exclude the host server and operating expenses.",
        "The starred rows use direct OpenVINO GenAI. Other Intel rows use Cascadia. Intel and NVIDIA "
        "ran different weight formats from the same source models. We measured speed without grading answer quality.",
    )
    for i, k in enumerate(MAIN[:-1]):
        r = costs["primary", k, 8, 100]
        y = 144 + i * 38.5
        active = k == "qwen30"
        if active:
            d.box(32, y, 896, 38.5, LIGHT)
            d.box(32, y, 3, 38.5, GREEN)
        d.box(32, y + 38, 896, 0.5, RULE)
        delta = r["savings_usd"]
        saving = usd(abs(delta)) + (" less" if delta > 0 else " more") + f" ({abs(r['savings_pct']):g}%)"
        cells = [
            primary_label(k),
            f"{r['pc_tps']:,.2f}",
            f"{r['reference_tps']:,.2f}",
            r["pc_count"],
            r["fleet_requests"],
            usd(r["fleet_usd"]),
            saving,
        ]
        for j, ((x, w, _), s) in enumerate(zip(headers, cells, strict=True)):
            shade = (GREEN if delta > 0 else AMBER) if j == 6 else (BLUE if j == 3 else INK)
            tx(x, y + 25, w, s, 16 if j == 3 else 15, active or j in (0, 3, 5, 6), shade, j > 0)
    d.box(32, 388, 896, 69, INK)
    tx(
        45,
        411,
        868,
        f"Qwen3 30B-A3B Instruct 2507  /  {full['pc_count']} PCs at {usd(full['pc_usd'])} each cost {usd(full['fleet_usd'])}. Projected savings are {usd(full['savings_usd'])}.",
        16,
        True,
        TURQUOISE,
    )
    tx(
        45,
        431,
        868,
        f"This assumes {full['fleet_requests']} active requests across the PCs. With eight total, the PCs reach at most {focus['fixed_demand_tps']:.2f} projected tok/s vs. {full['reference_tps']:.2f} on the H100.",
        13,
        False,
        WHITE,
    )
    peak = costs["higher_load", "qwen30", 64, 100]
    tx(
        45,
        448,
        868,
        f"At 64 streams per device, the separate high-load test projects to {peak['pc_count']} PCs, or {usd(peak['fleet_usd'])} ({usd(-peak['savings_usd'])} more).",
        13,
        False,
        WHITE,
    )
    tx(
        32,
        479,
        896,
        "Counts round the H100 / PC rate up to whole PCs and assume linear scaling. Extra copies do not speed up one reply.",
        12.5,
        False,
        MUTED,
    )
    tx(
        32,
        498,
        896,
        "Five-run medians · 512 in / 256 out · Cascadia with OpenVINO INT4 or direct OpenVINO (*) vs. vLLM BF16 or mixed MXFP4.",
        12.5,
        False,
        MUTED,
    )
    tx(
        32,
        517,
        896,
        "Prices exclude the H100 host, networking, software, tax, power and support. Qwen3 14B often produced lists of numbers.",
        12.5,
        False,
        MUTED,
    )


def sharding(d, rows):
    d.page(
        "02",
        "How many PCs run one model?",
        "PANTHER LAKE   /   SHARDING",
        "One response on a single PC and split over two 32 GB PCs. Earlier studies used other workloads.",
    )
    d.notes(
        "When does splitting one model make sense?",
        "Each token passes through consecutive groups of layers. Use independent copies to serve more people "
        "when the model fits. Use sharding to fit a larger model across available memory.",
        f"On Qwen3 30B, the same Cascadia staging engine produced {rows['qwen30-local']['decode_tps']:.2f} "
        f"tokens/s on one PC and {rows['qwen30']['decode_tps']:.2f} across two. Each figure is the median of "
        "five one-response trials. These use a separate serving configuration from slide one.",
        "The Llama 3.3 70B INT4 weights alone take 37.7 GB, so the two 32 GB PCs split 80 layers evenly. "
        "Different formats, contexts and cache budgets can change memory requirements. For gpt-oss-20b, "
        "both layouts use explicit OpenVINO attention operations to preserve the learned attention sinks. Three of five 20B replies matched exactly. "
        "Restricting the check to these three replies leaves the rounded percentage change unchanged.",
        "The earlier 122B and 975B studies used different engines and prompts. Their machine counts describe "
        "working configurations. We have no matching H100 measurement for these larger models. "
        "The handout links to both studies and the example parts prices.",
    )
    tx = d.label
    tx(
        32,
        95,
        896,
        "All six 12B–35B models ran faster on one 32 GB PC. The 70B weights alone took 37.7 GB and required two PCs.",
        14.6,
        False,
        MUTED,
    )
    d.box(32, 111, 896, 33, TINT)
    tx(40, 133, 168, "Model", 13, True, MUTED)
    tx(217, 133, 73, "Layers", 13, True, MUTED, True)
    tx(299, 133, 80, "One PC", 13, True, MUTED, True)
    tx(389, 133, 84, "Two PCs", 13, True, BLUE, True)
    d.box(505, 122, 15, 8, "#7f98a8")
    tx(527, 132, 90, "One PC", 12, True, MUTED)
    d.box(606, 122, 15, 8, BLUE)
    tx(628, 132, 84, "Two PCs", 12, True, BLUE)
    tx(701, 132, 118, "tok/s · 1 stream", 12, True, MUTED, True)
    tx(834, 133, 83, "Rate change", 12.5, True, MUTED, True)
    ceiling = max(
        35,
        max(
            (int(r["decode_tps"] // 5) + 1) * 5
            for r in rows.values()
            if r["series"] in ("Lab", "One PC") and r["decode_tps"]
        ),
    )
    for i, k in enumerate(MAIN):
        r = rows[k]
        y = 144 + i * 34
        if k == "llama70":
            d.box(32, y, 896, 34, LIGHT)
        d.box(32, y + 33.5, 896, 0.5, RULE)
        solo = rows[k + "-local"]["decode_tps"] if k in MAIN[:-1] else None
        tx(40, y + 22, 171, SHORT[k], 14.4, True)
        tx(222, y + 22, 68, r["layer_split"], 14, False, INK, True)
        tx(295, y + 22, 84, f"{solo:.2f}" if solo else "No fit", 14, False, MUTED, True)
        tx(390, y + 22, 83, f"{r['decode_tps']:.2f}", 15, True, BLUE, True)
        change = f"{100 * (r['decode_tps'] / solo - 1):+.1f}%" if solo else "—"
        tx(834, y + 22, 83, change.replace("-", "−"), 14, True, INK, True)
        for value, dy, color in [(solo, 8, "#7f98a8"), (r["decode_tps"], 18, BLUE)]:
            if value:
                require(value < ceiling, "increase chart domain")
                d.box(505, y + dy, round(value * 314 / ceiling, 3), 8, color)
    tx(32, 404, 896, "EARLIER STUDIES    /    DIFFERENT WORKLOADS AND ENGINES", 11.6, True, BLUE)
    q, i, j = [rows[name] for name in ("three122", "inkling-1", "inkling-88")]
    for x, w, title, amounts in [
        (
            32,
            424,
            f"Qwen3.5 122B-A10B   /   3 × 32 GB   /   ${q['layout_usd']:,}",
            f"{q['decode_tps']:.2f} tok/s · 1 stream · 2 ms GPU keep-alive",
        ),
        (
            464,
            464,
            f"Inkling 975B   /   11 × 64 GB   /   ${i['layout_usd']:,}",
            f"{i['decode_tps']:.2f} tok/s at 1 stream · {j['decode_tps']:.2f} total at 88 streams",
        ),
    ]:
        d.box(x, 414, w, 54, PAPER)
        tx(x + 11, 436, w - 22, title, 15, True)
        tx(x + 11, 456, w - 22, amounts, 13.5, False, MUTED)
    tx(
        32,
        488,
        896,
        "Panther Lake Machine 1 (Ubuntu) alone and with Machine 2 (Windows 11). Five-run medians · 512 in (517 for Qwen3.6) / 256 out.",
        12,
        False,
        MUTED,
    )
    tx(
        32,
        506,
        896,
        "Two 32 GB PCs cost $3,400. The 64 GB budget is $2,300 per PC. Estimated layout costs depend on model format, context and RAM.",
        12,
        False,
        MUTED,
    )
    tx(
        32,
        524,
        896,
        "Earlier studies used 975 in / 256 out for Qwen and 23–48 in / 128 out for Inkling. No matching H100 run for 70B, 122B or 975B.",
        12,
        False,
        MUTED,
    )


def build(study, folder=OUT):
    costs, focus, rows = brief_data(study)
    d = Deck(folder)
    replicas(d, costs, focus)
    sharding(d, rows)
    d.save()
