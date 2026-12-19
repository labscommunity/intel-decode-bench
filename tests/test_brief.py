"""Reader-facing cost claims and validation of the two-machine evidence."""

from collections import Counter
import csv
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from xml.etree import ElementTree
from zipfile import ZipFile

import pymupdf
from pptx import Presentation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import pricing
import shard_results as splits
from sharing import assert_private_details_absent

ROOT = Path(__file__).resolve().parents[1]


def csv_rows(name):
    with (ROOT / "derived" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


class Costs(unittest.TestCase):
    def test_upfront_budget(self):
        prices = json.loads((ROOT / "config/prices.json").read_text())
        self.assertEqual(sum(item["price_cents"] for item in prices["components"]), 167557)
        self.assertEqual(prices["h100_usd"], 25000)
        pricing.validate(prices)
        self.assertEqual(prices["ptl_64gb_usd"], 2300)
        self.assertEqual(prices["ram_64gb"]["price_cents"], 109900)
        with self.assertRaises(ValueError):
            pricing.validate(dict(prices, ptl_64gb_usd=prices["ptl_32gb_usd"]))
        prices["ptl_32gb_usd"] = 1600
        with self.assertRaisesRegex(ValueError, "parts"):
            pricing.validate(prices)

    def test_round_up_before_pricing(self):
        sample = dict(
            device="alpha",
            key="example",
            model="Example",
            gpu="H100",
            streams=8,
            reference_tps=80.000001,
            pc_tps=8,
        )
        row = pricing.cost_row(sample, 100, 1700, 25000)
        self.assertEqual((row["pc_count"], row["fleet_requests"]), (11, 88))
        self.assertEqual(row["savings_usd"], 6300)
        self.assertEqual(row["break_even_per_pc_usd"], 2272)
        sample["reference_tps"] = 80
        self.assertEqual(pricing.cost_row(sample, 100, 2500, 25000)["savings_usd"], 0)
        self.assertLess(pricing.cost_row(sample, 90, 2500, 25000)["savings_usd"], 0)
        for args in [(0, 1, 2), (110, 1, 2), (1, -1, 1), (1, 1, 0)]:
            with self.assertRaises(ValueError):
                pricing.cost_row(sample, *args)

    def test_all_scenarios_and_load_reversal(self):
        rows = csv_rows("hardware-costs")
        self.assertEqual(Counter(r["track"] for r in rows), {"primary": 96, "higher_load": 16})
        self.assertTrue(all("H100" in r["gpu"] and r["device"] in ("alpha", "beta") for r in rows))
        by_key = {
            (r["track"], r["key"], int(r["streams_per_device"]), int(r["throughput_retained_pct"])): r
            for r in rows
            if r["device"] == "alpha"
        }
        for case, n, delta in [
            (("primary", "qwen30", 8, 100), 10, 8000),
            (("primary", "qwen30", 8, 90), 11, 6300),
            (("higher_load", "qwen30", 64, 100), 18, -5600),
            (("primary", "oss20", 8, 100), 24, -15800),
            (("primary", "qwen14", 8, 90), 15, -500),
        ]:
            rec = by_key[case]
            self.assertEqual((int(rec["pc_count"]), int(rec["savings_usd"])), (n, delta))
        fixed = [r for r in by_key.values() if r["track"] == "primary" and r["streams_per_device"] == "8"]
        for pct, num in [("100", 5), ("90", 4)]:
            self.assertEqual(
                sum(int(r["savings_usd"]) > 0 for r in fixed if r["throughput_retained_pct"] == pct), num
            )


class Sharding(unittest.TestCase):
    def test_lab_and_earlier_results(self):
        rows, trials = splits.collect()
        self.assertEqual(len(trials), 80)
        self.assertEqual(
            Counter(r["series"] for r in rows),
            {"Lab": 7, "One PC": 6, "Relay control": 1, "Chat control": 2, "ECG": 5, "Inkling": 3},
        )
        lookup = {r["run"]: r for r in rows}
        for r in rows:
            self.assertTrue(r["min_tps"] <= r["decode_tps"] <= r["max_tps"])
            self.assertEqual(r["layout_usd"], r["pcs"] * (1700 if r["gb_per_pc"] == 32 else 2300))
            if r["series"] == "Lab":
                self.assertEqual((r["pcs"], r["streams"], r["repeats"]), (2, 1, 5))
                self.assertEqual(
                    r["engine_prompt_tokens"], "517" if r["key"] in ("qwen27", "qwen35") else "512"
                )
        self.assertEqual(lookup["llama70"]["layer_split"], "40/40")
        self.assertEqual(lookup["three122"]["layer_split"], "16/16/16")
        self.assertAlmostEqual(lookup["three122"]["decode_tps"], 10.541, 3)
        self.assertAlmostEqual(lookup["without122"]["decode_tps"], 2.639, 3)
        self.assertAlmostEqual(lookup["inkling-88"]["decode_tps"], 60.29, 2)
        self.assertAlmostEqual(lookup["gemma12"]["decode_tps"], 7.63, 2)
        self.assertEqual(sum(r["output_tokens"] for r in trials), 20480)
        self.assertEqual([r["run"] for r in rows if r["series"] == "Lab"], splits.MAIN)

    def change(self, name, mutator, message):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "gemma12"
            shutil.copytree(splits.FOLDER / "gemma12", folder)
            path = folder / name
            path.write_text(mutator(path.read_text()))
            with self.assertRaisesRegex(ValueError, message):
                splits.validate(folder)

    def test_modified_shard_is_rejected(self):
        def modified(payload):
            m = json.loads(payload)
            m["copy"]["files"]["stage_1/openvino_model.bin"]["sha256"] = "a" * 64
            return json.dumps(m)

        self.change("stages.json", modified, "match")

    def test_invalid_engine_counts(self):
        self.change(
            "rank0.log", lambda s: s.replace("prompt_tokens=512", "prompt_tokens=0", 1), "engine counts"
        )

    def test_transport_control(self):
        def hashes(folder):
            return [
                r["streams"][0]["output_sha256"]
                for r in map(
                    json.loads, (splits.FOLDER / folder / "events.jsonl").read_bytes().splitlines()
                )
                if r["rep"] >= 0
            ]

        self.assertEqual(hashes("gemma12"), hashes("gemma12-relay"))
        self.assertEqual(splits.same_text("qwen35")["identical_responses"], 5)
        oss = splits.same_text("oss20")
        self.assertEqual(oss["identical_responses"], 3)
        self.assertAlmostEqual(oss["same_text_change_pct"], -30.6, 1)
        for row in csv_rows("placement-comparison"):
            if row["single_pc_tps"]:
                self.assertEqual(row["paired_prompts"], "5")
                self.assertIn(int(row["identical_responses"]), range(6))
            else:
                self.assertEqual((row["paired_prompts"], row["identical_responses"]), ("", ""))
        profile = csv_rows("sharding-output-checks")
        self.assertEqual(len(profile), 16)
        self.assertEqual(sum(int(r["requests"]) for r in profile), 80)

    def test_truncated_and_swapped_trial(self):
        def error(payload):
            rows = list(map(json.loads, payload.splitlines()))
            rows[2]["streams"][0]["token_us"].pop()
            return "\n".join(map(json.dumps, rows))

        self.change("events.jsonl", error, "pipeline event")
        self.change("events.jsonl", lambda s: s.replace('"i": 1', '"i": 3', 1), "pipeline event")


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.targets.append(dict(attrs)["href"])


class Handout(unittest.TestCase):
    def test_widescreen_and_notes_master(self):
        """Verify the notes relationship and list used by desktop previewers."""
        with ZipFile(ROOT / "report/panther-lake-slides.pptx") as deck:
            root = ElementTree.fromstring(deck.read("ppt/presentation.xml"))
            size = root.find("{*}sldSz")
            self.assertEqual(size.get("type"), "screen16x9")
            self.assertEqual(int(size.get("cx")) * 9, int(size.get("cy")) * 16)
            refs = ElementTree.fromstring(deck.read("ppt/_rels/presentation.xml.rels"))
            (master,) = [r for r in refs if r.get("Type").endswith("/notesMaster")]
            (entry,) = root.findall("{*}notesMasterIdLst/{*}notesMasterId")
            ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
            self.assertEqual(entry.get("{" + ns + "}id"), master.get("Id"))
            self.assertIn("ppt/" + master.get("Target"), deck.namelist())

    def test_local_delivery(self):
        with ZipFile(ROOT / "report/cascadia-brief.zip") as z:
            files = set(z.namelist())
            self.assertTrue(
                {
                    "index.html",
                    "one-page.pdf",
                    "device-matrix.pdf",
                    "hardware-costs.csv",
                    "sharding.csv",
                    "panther-lake-slides.pptx",
                    "panther-lake-slides.pdf",
                    "sharding.svg",
                }
                <= files
            )
            self.assertEqual(z.read("one-page.pdf"), (ROOT / "report/intel-decode.pdf").read_bytes())
            self.assertEqual(len(Presentation(io.BytesIO(z.read("panther-lake-slides.pptx"))).slides), 2)
            for path in files:
                self.assertTrue("/" not in path and ".." not in path)
                blob = z.read(path)
                suffix = Path(path).suffix
                self.assertIn(suffix, (".html", ".pdf", ".csv", ".svg", ".pptx"))
                if suffix == ".pdf":
                    with pymupdf.open(stream=blob, filetype="pdf") as pdf:
                        self.assertEqual(len(pdf), 2 if "slides" in path else 1)
                        for page in pdf:
                            assert_private_details_absent(page.get_text() + str(pdf.metadata))
                            for a in page.get_links():
                                href = a.get("uri", a.get("file", ""))
                                self.assertTrue(
                                    href.startswith("https://")
                                    or href.removeprefix("./").split("#")[0] in files,
                                    href,
                                )
                                self.assertNotIn("intelinside.ai/docs/decode-", href)
                    continue
                if suffix == ".pptx":
                    continue
                doc = blob.decode()
                assert_private_details_absent(doc)
                self.assertNotIn("NaN", doc)
                self.assertNotIn("intelinside.ai/docs/decode-", doc)
                if suffix == ".html":
                    links = Links()
                    links.feed(doc)
                    for url in links.targets:
                        self.assertTrue(
                            url.startswith(("https://", "#")) or url.split("#")[0] in files, url
                        )
            for name in ["hardware-costs", "sharding", "placement-comparison"]:
                data = list(csv.DictReader(io.StringIO(z.read(name + ".csv").decode())))
                self.assertEqual(len(data), len(csv_rows(name)))
                self.assertTrue(all(x["machine"] for x in data))
                self.assertNotIn("device", data[0])

    def test_slide_and_pdf_pricing(self):
        with pymupdf.open(ROOT / "report/intel-decode.pdf") as doc:
            text = " ".join(doc[0].get_text().split())
            self.assertEqual(len(doc), 1)
            for expected in (
                "$8,000 less",
                "$15,800 more",
                "$30,600",
                "$5,600 more",
                "10.54 tok/s",
                "$3,400",
                "$5,100",
                "$25,300",
                "Doesn’t fit",
                "$25,000",
                "$1,700",
                "80 independent requests",
            ):
                self.assertIn(expected, text)
            self.assertNotIn("nan", text.lower())
            self.assertNotIn("beta", text.lower())
            self.assertNotIn("alpha", text.lower())


if __name__ == "__main__":
    unittest.main()
