"""Offline correctness and disclosure checks. These tests never create API records."""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze
import compare
import guard_log
import measure

import intelinside

ROOT = Path(__file__).resolve().parents[1]


class Clocks(unittest.TestCase):
    def test_one_stream_excludes_first(self):
        row = dict(start_us=10, token_us=[15, 25, 35, 45], end_us=60)
        v = measure.metrics([row])
        self.assertEqual(v["counts"], [3])
        self.assertEqual(v["decode_tps"], 100000)
        self.assertEqual(v["wall_tps"], 80000)
        self.assertEqual(v["ttft_ms"], [0.005])

    def test_shared_interval_is_open_left_closed_right(self):
        v = measure.metrics(
            [
                dict(start_us=0, token_us=[10, 20, 30, 40, 50], end_us=51),
                dict(start_us=7, token_us=[20, 39, 45, 55, 70], end_us=80),
            ]
        )
        self.assertEqual((v["start_us"], v["end_us"]), (20, 50))
        self.assertEqual(v["counts"], [3, 2])
        self.assertAlmostEqual(v["decode_tps"], 5e6 / 30)
        self.assertEqual(v["wall_tps"], 10e6 / 80)

    def test_disjoint_streams(self):
        with self.assertRaisesRegex(ValueError, "no shared decode window"):
            measure.metrics([dict(token_us=[1, 2]), dict(token_us=[5, 6])])

    def test_no_token_in_window(self):
        with self.assertRaisesRegex(ValueError, "empty stream"):
            measure.metrics([dict(token_us=[1, 10]), dict(token_us=[5, 6])])


class Corpus(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name) / "beta-qwen30"
        shutil.copytree(ROOT / "raw" / self.dir.name, self.dir)
        self.trace = self.dir / "trace.jsonl"
        self.rows = [json.loads(s) for s in self.trace.read_text().splitlines()]

    def edit(self):
        self.trace.write_text("".join(json.dumps(x) + "\n" for x in self.rows))

    def test_primary_point_and_totals(self):
        points, cohorts = analyze.check_run(self.dir)
        self.assertEqual([round(p["decode_tps"], 2) for p in points], [31.49, 45.29, 65.91, 97.11])
        self.assertEqual([p["repeats"] for p in points], [5] * 4)
        self.assertEqual(sum(p["requests"] for p in points), 75)
        self.assertEqual(sum(p["generated_tokens"] for p in points), 19200)
        self.assertEqual(len(cohorts), 24)
        self.assertEqual(sum(x["warmup"] for x in cohorts), 4)
        # Independently verify every single-request result from original timestamps.
        for r in self.rows:
            if r["c"] == 1 and r["rep"] >= 0:
                t = r["streams"][0]["token_us"]
                self.assertAlmostEqual(r["decode_tps"], 255e6 / (t[-1] - t[0]))

    def test_output_integrity(self):
        self.rows[5]["streams"][0]["output"] += "edited"
        self.edit()
        with self.assertRaisesRegex(ValueError, "completion hash"):
            analyze.check_run(self.dir)

    def test_reject_nonmonotonic_token(self):
        tokens = self.rows[4]["streams"][0]["token_us"]
        tokens[1] = tokens[0]
        self.edit()
        with self.assertRaisesRegex(ValueError, "nonmonotonic"):
            analyze.check_run(self.dir)

    def test_reject_missing_and_duplicate(self):
        for last in [None, self.rows[-2]]:
            if last is None:
                self.rows.pop()
            else:
                self.rows.append(last)
            self.edit()
            with self.assertRaisesRegex(ValueError, "incomplete or duplicate"):
                analyze.check_run(self.dir)

    def test_invalid_prompt(self):
        f = self.dir / "prompts.json"
        prompts = json.loads(f.read_text())
        prompts[0] += "inserted text"
        f.write_text(json.dumps(prompts))
        with self.assertRaisesRegex(ValueError, "unexpected prompt"):
            analyze.check_run(self.dir)

    def test_short_generation(self):
        self.rows[7]["streams"][4]["token_us"].pop()
        self.edit()
        with self.assertRaisesRegex(ValueError, "token count"):
            analyze.check_run(self.dir)

    def test_executable_identity(self):
        f = self.dir / "run.json"
        info = json.loads(f.read_text())
        info["exe_sha256"] = "0" * 64
        f.write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError, "release checksum"):
            analyze.check_run(self.dir)

    def test_no_reported_score_overrides(self):
        self.rows[9]["decode_tps"] *= 2
        self.edit()
        with self.assertRaisesRegex(ValueError, "metric decode_tps"):
            analyze.check_run(self.dir)


class Capacity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.curve, _ = analyze.check_run(ROOT / "raw/beta-qwen30")
        pc = cls.curve[-1]
        cls.ref = {
            k: pc[k]
            for k in [
                "source",
                "prompt_sha256",
                "input_ids_sha256",
                "input_tokens",
                "output_tokens",
                "concurrency",
            ]
        }
        cls.ref.update(
            gpu_count=1,
            gpu="fixture",
            runtime="test",
            weights="test",
            revision="test",
            rates=[193, 193, 194, 194, 195],
            method="shared_decode",
        )

    def test_rounding(self):
        self.assertEqual(compare.replicas(100, 50), 2)
        self.assertEqual(compare.replicas(100.001, 50), 3)
        for x in [True, -5, 0, float("nan"), float("inf"), None]:
            with self.assertRaises(ValueError):
                compare.replicas(100, x)

    def test_reject_unmatched(self):
        for k, alt in dict(
            source="x",
            prompt_sha256="x",
            input_ids_sha256="x",
            output_tokens=255,
            input_tokens=511,
            gpu_count=2,
            concurrency=4,
            method="wall",
            runtime=None,
            rates=[1] * 4,
        ).items():
            with self.subTest(k=k), self.assertRaises(ValueError):
                compare.compare(self.curve[-1], dict(self.ref, **{k: alt}))

    def test_capacity_and_observed_envelope(self):
        result = compare.compare(self.curve[-1], self.ref)
        self.assertEqual((result["replicas"], result["total_requests"]), (2, 16))
        self.assertEqual((result["low"], result["high"]), (2, 3))

    def test_fixed_demand_is_constrained_by_streams(self):
        self.assertIsNone(compare.fixed_demand(self.curve, 1, 32)["pcs"])
        self.assertIsNone(compare.fixed_demand(self.curve, 8, 300)["pcs"])
        goal = compare.fixed_demand(self.curve, 8, 194)
        self.assertEqual(goal["pcs"], 5)
        self.assertEqual(sum(goal["streams"]), 8)
        self.assertEqual(goal["streams"], (1, 1, 2, 2, 2))


class Safety(unittest.TestCase):
    def test_monitor_rejects_activity(self):
        s = "\n".join(
            [
                "2026-01-01T00:00:00+00:00 guard monitoring idle NPU server (111, 222)",
                "2026-01-01T00:01:00+00:00 60 s idle check passed",
                "2026-01-01T00:03:50+00:00 complete lunar-model",
                "2026-01-01T00:03:51+00:00 guard finished (111, 222)",
            ]
        )
        guard_log.check(s, "lunar-model")
        with self.assertRaises(ValueError):
            guard_log.check(s[:-2] + "3)", "lunar-model")
        with self.assertRaises(ValueError):
            guard_log.check(s.replace("00:01:00", "00:00:31"), "lunar-model")
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "controller.log"
            f.write_text(
                s.replace("2026-01-01T00:03:50", "guard stop OVMS I/O changed\n2026-01-01T00:03:50")
            )
            with self.assertRaises(ValueError):
                guard_log.extract(f, "lunar-model")

    def test_no_network_during_export_and_no_raw_prompts(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(intelinside, "OUT", Path(d)),
            patch.object(intelinside, "api", side_effect=AssertionError("online")),
        ):
            points, _ = analyze.check_run(ROOT / "raw/beta-qwen30")
            curves = intelinside.export(points + [dict(points[0], device="nova")])
            self.assertEqual(list(curves), ["beta-qwen30"])
            curve = curves["beta-qwen30"][1]
            body = intelinside.batch(curve, "123")
            self.assertTrue(body["sameRun"])
            self.assertEqual(len(body["items"]), 4)
            self.assertNotIn("decodeScope", body["items"][0])
            self.assertTrue(all(p["decodeScope"] == "total" for p in body["items"][1:]))
            for forbidden in (
                "Planning brief",
                "output_sha256",
                "token_us",
                "127.0.0.1",
                "C:\\",
                "/Users/",
                "/home/",
            ):
                self.assertNotIn(forbidden, json.dumps(body))
            with self.assertRaises(ValueError):
                intelinside.batch(curve, "01")
            with self.assertRaises(ValueError):
                intelinside.proposal("nova")

    def test_idempotency_keys(self):
        first = intelinside.key_for("/results/batch", dict(b=1, a=2))
        self.assertEqual(first, intelinside.key_for("/results/batch", dict(a=2, b=1)))
        self.assertNotEqual(first, intelinside.key_for("/results/batch", dict(a=2, b=2)))
        self.assertNotEqual(first, intelinside.key_for("/rigs", dict(a=2, b=1)))

    def test_catalog_requests_have_no_credentials(self):
        with (
            patch.dict("os.environ", INTELINSIDE_API_KEY="fixture"),
            patch("http.client.HTTPSConnection") as mock,
        ):
            conn = mock.return_value
            conn.getresponse.return_value.status = 200
            conn.getresponse.return_value.read.return_value = b"{}"
            intelinside.api("/catalog", public=True)
            self.assertEqual(conn.request.call_args.args[:2], ("GET", "/api/v1/catalog"))
            self.assertNotIn("Authorization", conn.request.call_args.kwargs["headers"])
            conn.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
