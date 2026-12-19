"""Test separation of timing evidence, device settings, confirmed and unposted runs."""

import csv
import hashlib
import json
import sys
import unittest
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze
import intelinside
import memory_control as mem

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class WindowsStudy(unittest.TestCase):
    def test_fixed_settings_required(self):
        before = json.loads((ROOT / "raw/memory-control" / mem.BEFORE / "run.json").read_text())
        after = json.loads((ROOT / "raw" / mem.AFTER / "run.json").read_text())
        mem.validate_settings(before, after)
        for field in ["os", "device", "version", "files", "settings", "core", "gpu"]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "changed model"):
                mem.validate_settings(before, dict(after, **{field: "changed"}))

    def test_only_one_primary_per_device_and_model(self):
        matrix = rows("derived/summary.csv")
        keys = {(p["device"], p["key"], p["concurrency"]) for p in matrix}
        self.assertEqual(len(keys), len(matrix))
        primary = {p["run"] for p in matrix}
        self.assertTrue({mem.REFERENCE, mem.AFTER} <= primary)
        self.assertFalse(primary.intersection({mem.CHECK, mem.BEFORE}))
        prior, _ = analyze.check_run(ROOT / "raw/memory-control" / mem.BEFORE)
        with self.assertRaisesRegex(ValueError, "unverified Windows"):
            intelinside.to_file(prior)
        control = rows("derived/memory-control.csv")
        old = [r for r in control if r["key"] == "qwen35"]
        self.assertEqual([int(r["concurrency"]) for r in old], list(analyze.GRID))
        self.assertEqual(sum(int(r["requests_per_setting"]) for r in old), 75)
        for r in control:
            n = int(r["requests_per_setting"])
            self.assertLessEqual(int(r["identical_completions"]), n)
            self.assertEqual(int(r["gap_count_per_setting"]), 255 * n)
            self.assertAlmostEqual(float(r["speedup"]), float(r["tps_85"]) / float(r["tps_57"]))
        p = rows("derived/volume.csv")
        self.assertEqual(
            sum(int(x["timed_requests"]) for x in p if x["track"].startswith("memory_control")),
            sum(int(r["requests_per_setting"]) for r in control),
        )

    def test_probes_and_primary_traces(self):
        probes = [
            json.loads((ROOT / "raw/telemetry" / f"beta-commit{pct}.json").read_text()) for pct in (57, 85)
        ]
        before, after = probes
        for k in (
            "openvino_memory_bytes",
            "driver",
            "device",
            "revision",
            "openvino",
            "genai",
            "prompts_sha256",
        ):
            self.assertEqual(before[k], after[k])
        a, b = (p["samples"][-1] for p in probes)
        self.assertLess(a["budget_bytes"], b["usage_bytes"])
        self.assertLess(b["usage_bytes"], b["budget_bytes"])
        self.assertEqual([round(p["budget_bytes"] / 2**30, 2) for p in [a, b]], [17.23, 26.06])

    def test_site_receipts_and_remaining_files(self):
        with (
            ZipFile(ROOT / "intelinside/primary-results.zip") as all_runs,
            ZipFile(ROOT / "intelinside/pending-results.zip") as todo,
        ):
            expected = {name: all_runs.read(name) for name in all_runs.namelist()}
            for r in rows("docs/publications.csv"):
                dev, suffix = r["run"].split("-", 1)
                name = (
                    "results/t8/" + r["run_date"] + "-" + intelinside.UNITS[dev] + "-" + suffix + "-cb.json"
                )
                self.assertEqual(hashlib.sha256(expected.pop(name)).hexdigest(), r["sha256"])
            self.assertEqual(set(todo.namelist()), set(expected))
            for name, data in expected.items():
                self.assertEqual(todo.read(name), data)
            for name in all_runs.namelist():
                self.assertNotIn("panther-lake-2-qwen35-ov-cb", name)
                self.assertNotIn("panther-lake-2-qwen30-commit85", name)


if __name__ == "__main__":
    unittest.main()
