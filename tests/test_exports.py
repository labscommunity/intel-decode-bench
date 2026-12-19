"""Check the private evidence boundaries, file workflow and no-write defaults."""

import csv
import io
import json
import sys
import unittest
import tempfile
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile
from xml.etree import ElementTree

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze
import score_reference
from import_run import scrub_log

import intelinside

ROOT = Path(__file__).resolve().parents[1]


class PublicFormats(unittest.TestCase):
    def test_machine_labels_in_both_briefs(self):
        with ZipFile(ROOT / "intelinside/website.zip") as z:
            (preview,) = [z.read(path) for path in z.namelist() if path.endswith("/one-page.pdf")]
        for pdf in ((ROOT / "report/intel-decode.pdf").read_bytes(), preview):
            with pymupdf.open(stream=pdf, filetype="pdf") as doc:
                self.assertEqual(len(doc), 1)
                text = " ".join(doc[0].get_text().split())
                self.assertIn("Panther Lake Machine 1 (PTL 1) · Ubuntu", text)
                self.assertIn("Panther Lake Machine 2 (PTL 2) · Windows 11", text)
                self.assertNotRegex(text, r"\b(Alpha|Beta|PC A|PC B)\b")

    def test_machine_labels_keep_device_keys(self):
        names = {"alpha": "Panther Lake 1 (Ubuntu)", "beta": "Panther Lake 2 (Windows 11)"}
        names["alpha+beta"] = names["alpha"] + " + " + names["beta"]
        for path in (ROOT / "derived").glob("*.csv"):
            with path.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    self.assertTrue(row["machine"], path)
                    device = row.get("device") or row.get("pc")
                    if device in names:
                        self.assertEqual(row["machine"], names[device], path)
        for row in json.loads((ROOT / "derived/summary.json").read_text()):
            if row["device"] in names:
                self.assertEqual(row["machine"], names[row["device"]])

    def test_name_and_path_redaction(self):
        sample = (
            "node_id=12345 /home/example/models/IR /home/example/intel-decode-bench/t "
            "C:\\Users\\tester\\intel-decode-bench\\rt C:\\models\\sample"
        )
        result = scrub_log(sample)
        for fragment in ("example", "tester", "12345", "C:\\"):
            self.assertNotIn(fragment, result)
        self.assertEqual(scrub_log(result), result)
        for token in ("Bearer test", "Authorization: value", "api_key=fixture"):
            with self.assertRaises(ValueError):
                scrub_log(token)

    def test_website_is_a_static_snapshot(self):
        manifest = json.loads((ROOT / "intelinside/website.json").read_text())
        prefix = "frontend/public/docs/" + manifest["directory"] + "/"
        self.assertEqual(
            manifest["proposed_url"],
            "https://www.intelinside.ai/docs/" + manifest["directory"] + "/index.html",
        )
        with ZipFile(ROOT / "intelinside/website.zip") as z:
            self.assertEqual(set(z.namelist()), {prefix + k for k in manifest["files"]})
            for name, digest in manifest["files"].items():
                self.assertRegex(name, r"^[a-z0-9-]+\.(?:html|csv|pdf)$")
                blob = z.read(prefix + name)
                self.assertEqual(sha256(blob).hexdigest(), digest)
                if name.endswith(".pdf"):
                    continue
                for fragment in (
                    "private",
                    "nova lake",
                    "alpha",
                    "beta",
                    "/home/",
                    "intel-decode-bench",
                    "output_sha256",
                    "token_ids",
                    "raw/",
                ):
                    self.assertNotIn(fragment, blob.decode().lower(), name)
            page = z.read(prefix + "index.html").decode()
            self.assertIn("default-src", page)
            for dangerous in ("fetch(", "XMLHttpRequest", "<script src", "sendBeacon(", "<iframe"):
                self.assertNotIn(dangerous, page)
            cap = list(csv.DictReader(io.StringIO(z.read(prefix + "capacity.csv").decode())))
            with (ROOT / "derived/capacity.csv").open() as f:
                data = list(csv.DictReader(f))
            self.assertEqual(len(data), len([c for c in cap if c["track"] == "primary"]))
            for a, b in zip(data, cap):
                for k in (
                    "machine",
                    "gpu",
                    "model",
                    "streams",
                    "reference_tps",
                    "pc_tps",
                    "replicas",
                    "total_requests",
                    "low",
                    "high",
                ):
                    self.assertEqual(a[k], b[k])
                self.assertIn(b["device"], ("panther-lake-1", "panther-lake-2", "lunar"))

    def test_repository_figure(self):
        svg = ElementTree.parse(ROOT / "report/pcs-per-h100.svg").getroot()
        self.assertIn("Panther Lake Machine 1 (PTL 1) · Ubuntu", "".join(svg.itertext()))
        with (ROOT / "derived/capacity.csv").open() as f:
            comparisons = {
                (r["key"], r["streams"]): r
                for r in csv.DictReader(f)
                if r["device"] == "alpha" and r["reference_run"].startswith("h100-")
            }
        self.assertEqual(len(svg.findall("./{*}g")), len(comparisons) // 4)
        for row in svg.findall("./{*}g"):
            key = row.get("id")
            eight = comparisons[key, "8"]
            text = [e.text for e in row.findall("./{*}text")]
            self.assertEqual(len(row.findall("./{*}g[@class='pc']")), int(eight["replicas"]))
            ratio = float(comparisons[key, "1"]["raw_ratio"])
            self.assertEqual(text[-3:], [eight["replicas"], eight["total_requests"], f"{ratio:.2f}×"])

    def test_primary_review_bundle(self):
        snapshots = {}
        for src in ("summary", "reference"):
            with (ROOT / f"derived/{src}.csv").open() as f:
                for row in csv.DictReader(f):
                    device = row["device"]
                    run = row["run"]
                    label = intelinside.UNITS[device] + run[len(device) :]
                    name = "results/t8/" + row["date"] + "-" + label + "-cb.json"
                    file = ROOT / "intelinside/results/t8" / (row["date"] + "-" + run + "-cb.json")
                    snapshots[name] = file.read_bytes()
        with ZipFile(ROOT / "intelinside/primary-results.zip") as z:
            self.assertEqual(z.namelist(), sorted(snapshots))
            for name, data in snapshots.items():
                self.assertEqual(data, z.read(name))
                intelinside.assert_private_details_absent(name + data.decode())
                curve = json.loads(data)
                self.assertEqual([p["concurrency"] for p in curve["points"]], [1, 2, 4, 8])

    def test_local_staging_filters_missing_models_and_avoids_aliases(self):
        data, _ = analyze.check_run(ROOT / "raw/alpha-oss20")
        base = intelinside.to_file(data)
        curves = {
            "alpha-oss20": ("alpha", base),
            "alpha-qwen14": ("alpha", dict(base, model="qwen3-14b")),
        }
        gpu = base["component"]
        cpu = intelinside.HW["alpha"]["cpuId"]
        catalog = {
            "hardware": [{"id": cpu, "integrated": [gpu]}, {"id": gpu}, {"id": "ddr5-4800-16gb-sodimm"}],
            "models": [{"id": base["model"]}],
            "quants": [{"id": base["quant"]}],
            "runtimes": [{"id": base["runtime"]}],
        }
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(intelinside, "api", side_effect=AssertionError("network")),
        ):
            dst = Path(temp) / "draft"
            self.assertEqual(intelinside.stage_available(dst, curves, catalog, set(curves)), 1)
            (file,) = list(dst.rglob("*.json"))
            self.assertIn("panther-lake-1-oss20", file.name)
            self.assertNotIn("alpha", file.name + file.read_text().lower())
            self.assertEqual(json.loads(file.read_text()), base)
            with self.assertRaises(FileExistsError):
                intelinside.stage_available(dst, curves, catalog, set(curves))
            with self.assertRaisesRegex(ValueError, "no selected curves"):
                intelinside.stage_available(Path(temp) / "empty", curves, catalog, {"alpha-qwen14"})
            self.assertFalse((Path(temp) / "empty").exists())
            unsafe = {"alpha-oss20": ("alpha", dict(base, notes="Nova Lake"))}
            with self.assertRaises(ValueError):
                intelinside.stage_available(Path(temp) / "unsafe", unsafe, catalog, set(curves))
            self.assertFalse((Path(temp) / "unsafe").exists())

    def test_staging_cannot_publish(self):
        for flags in [["--publish"], ["--register", "alpha"], ["--check"]]:
            with (
                patch.object(intelinside, "api", side_effect=AssertionError("network")),
                patch.object(intelinside, "collect_study"),
                patch.object(intelinside, "export", return_value={}),
                patch("sys.stdout", new=io.StringIO()),
                patch("sys.argv", ["intelinside.py", "--catalog", "--stage-ready", "unused", *flags]),
            ):
                with self.assertRaises(ValueError):
                    intelinside.main()

    def test_missing_gpu_blocks_registration_before_account_access(self):
        with (
            patch.object(intelinside, "api", return_value={"hardware": []}) as api,
            patch.object(intelinside, "collect_study"),
            patch.object(intelinside, "export", return_value={"gh200-qwen14": ("gh200", {})}),
            patch("sys.stdout", new=io.StringIO()),
            patch("sys.argv", ["intelinside.py", "--register", "gh200"]),
        ):
            with self.assertRaisesRegex(ValueError, "nvidia-gh200-96gb"):
                intelinside.main()
            api.assert_called_once_with("/catalog", public=True)

    def test_exact_match_before_upload(self):
        rig = intelinside.proposal("beta")
        intelinside.verify_rig(rig, "beta")
        with self.assertRaises(ValueError):
            intelinside.verify_rig(rig, "alpha")
        with self.assertRaises(ValueError):
            intelinside.verify_rig(rig, "lunar")
        bad = {**rig, "components": [dict(x, quantity=2) for x in rig["components"]]}
        with self.assertRaises(ValueError):
            intelinside.verify_rig(bad, "beta")

    def test_registration_aliases_and_existing_runs(self):
        windows = dict(intelinside.proposal("beta"), id="20")
        renamed = dict(windows, name="Workstation NUC 32GB", id="alias")
        other = dict(intelinside.proposal("alpha"), name="64 GB dev box", id="64")
        cluster = dict(
            other, name="Many NUCs", components=[dict(p, quantity=11) for p in other["components"]]
        )
        rigs = [windows, renamed, other, cluster]
        self.assertEqual(intelinside.possible_rigs(rigs, "beta"), ["20", "alias"])
        self.assertEqual(intelinside.possible_rigs(rigs, "alpha"), [])
        self.assertEqual(intelinside.possible_rigs(rigs, "lunar"), [])
        gpu = dict(intelinside.proposal("h100"), name="Hopper", id="gpu")
        self.assertEqual(intelinside.possible_rigs([gpu], "h100"), ["gpu"])
        data, _ = analyze.check_run(ROOT / "raw/alpha-oss20")
        request = intelinside.batch(intelinside.to_file(data), "90")
        old = dict(request["items"][2], id="226")
        self.assertEqual(intelinside.overlapping([old], request), ["226"])
        self.assertEqual(intelinside.overlapping([dict(old, runDate="2026-11-01")], request), [])
        self.assertEqual(intelinside.overlapping([dict(old, rigId="91")], request), [])

    def test_read_only_preflight(self):
        data, _ = analyze.check_run(ROOT / "raw/alpha-oss20")
        curve = intelinside.to_file(data)
        response = []

        def fake(path, body=None, public=False):
            response.append((path, body, public))
            if path == "/catalog":
                return {}
            if path == "/me":
                return {"id": "owner"}
            if path.startswith("/rigs?"):
                return {"items": [{"id": "11"}]}
            if path == "/rigs/11":
                return intelinside.proposal("alpha")
            if path.startswith("/results?"):
                return {"items": []}
            raise AssertionError("unexpected request")

        with (
            patch.object(intelinside, "api", side_effect=fake),
            patch.object(intelinside, "collect_study"),
            patch.object(intelinside, "export", return_value={"alpha-oss20": ("alpha", curve)}),
            patch.object(intelinside, "catalog_gaps", return_value=[]),
            patch("sys.argv", ["intelinside.py", "--check", "--run", "alpha-oss20", "--rig", "11"]),
            patch("sys.stdout", new=io.StringIO()),
        ):
            intelinside.main()
        self.assertEqual(len(response), 5)
        self.assertTrue(all(r[1] is None for r in response))
        self.assertEqual(response[0], ("/catalog", None, True))


class PrimaryEvidence(unittest.TestCase):
    def test_complete_alpha_and_h100_panel(self):
        folders = list((ROOT / "raw").glob("alpha-*/run.json"))
        pcs = [p for f in folders for p in analyze.check_run(f.parent)[0]]
        self.assertEqual({p["key"] for p in pcs}, set(analyze.MODELS))
        self.assertEqual(len(pcs), 24)
        for k in analyze.MODELS:
            gpu, cohorts = score_reference.validate(ROOT / "raw/reference" / ("h100-" + k))
            self.assertEqual(len(gpu), 4)
            pairs = score_reference.matched(pcs, gpu, cohorts)
            self.assertEqual(len(pairs), 4)
            for pair in pairs:
                self.assertLessEqual(pair["low"], pair["replicas"])
                self.assertGreaterEqual(pair["high"], pair["replicas"])
                self.assertGreaterEqual(pair["replicas"] * pair["pc_tps"], pair["reference_tps"])
                self.assertLess((pair["replicas"] - 1) * pair["pc_tps"], pair["reference_tps"])
                self.assertIsNone(pair["fixed_demand_pcs"])

    def test_chat_reference_cannot_replace_plain(self):
        d = ROOT / "raw/chat-control/h100-qwen14-chat"
        with self.assertRaisesRegex(ValueError, "wrong prompt"):
            score_reference.validate(d)
        gpu, cohorts = score_reference.validate(d, chat=True)
        pcs, _ = analyze.check_run(ROOT / "raw/alpha-qwen14")
        with self.assertRaisesRegex(ValueError, "unmatched prompt"):
            score_reference.matched(pcs, gpu, cohorts)


if __name__ == "__main__":
    unittest.main()
