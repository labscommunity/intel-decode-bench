"""Checks for the wider scheduler and prompt sensitivity tracks."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze import check_run
from prompt_study import check_output
from score_reference import validate

from intelinside import to_file
from workloads import PAIR_KEYS, read
from pair import indices, check_row, verify, warm_tokens
from compare import compare
from load_study import best_at_fixed_total

ROOT = Path(__file__).resolve().parents[1]


class LoadControls(unittest.TestCase):
    raw = ROOT / "raw/load-study/h100-qwen14-load"

    def test_wide_scheduler_is_separate(self):
        with self.assertRaisesRegex(ValueError, "wrong reference track"):
            validate(self.raw)
        points, trials = validate(self.raw, load_study=True)
        self.assertEqual(len(trials), 24)
        self.assertEqual(sum(p["requests"] for p in points), 600)
        self.assertEqual([p["concurrency"] for p in points], [8, 16, 32, 64])
        self.assertEqual(round(points[-1]["decode_tps"], 2), 4533.38)
        with self.assertRaisesRegex(ValueError, "unverified scheduler"):
            to_file(points)
        curve = to_file([dict(r, vs_matched_eight=1.0) for r in points])
        self.assertIn("max_num_seqs 64", curve["runtimeFlags"])
        self.assertIn("max_num_batched_tokens 4096", curve["runtimeFlags"])
        self.assertIn("64-token warm-up", curve["notes"])
        self.assertTrue(all(q["decodeScope"] == "total" for q in curve["points"]))

    def test_hopper_comparisons_at_64_streams(self):
        for key, h, g in [("qwen14", 18, 21), ("qwen30", 18, 20)]:
            points, _ = check_run(ROOT / ("raw/pc-load/alpha-" + key + "-load"), pc_load=True)
            for gpu, n in [("h100", h), ("gh200", g)]:
                with self.subTest(key=key, gpu=gpu):
                    ref, cohorts = validate(
                        ROOT / ("raw/load-study/" + gpu + "-" + key + "-load"), load_study=True
                    )
                    rates = [
                        r["decode_tps"] for r in cohorts if r["concurrency"] == 64 and not r["warmup"]
                    ]
                    match = compare(points[-1], dict(ref[-1], rates=rates))
                    self.assertEqual((match["replicas"], match["total_requests"]), (n, n * 64))
                    self.assertEqual(points[-1]["input_ids_sha256"], ref[-1]["input_ids_sha256"])
                    self.assertEqual(ref[-1]["requests"], 320)

    def test_high_pc_load(self):
        path = ROOT / "raw/pc-load/alpha-qwen30-load"
        with self.assertRaisesRegex(ValueError, "wrong PC load"):
            check_run(path)
        points, trials = check_run(path, pc_load=True)
        self.assertEqual([p["concurrency"] for p in points], [8, 16, 32, 64])
        self.assertEqual(sum(x["requests"] for x in points), 600)
        self.assertEqual(len(trials), 24)
        h, history = validate(ROOT / "raw/load-study/h100-qwen30-load", load_study=True)
        rates = [x["decode_tps"] for x in history if x["concurrency"] == 64 and not x["warmup"]]
        e = compare(points[-1], dict(h[-1], rates=rates))
        self.assertEqual(round(e["pc_tps"], 2), 259.47)
        self.assertEqual((e["replicas"], e["total_requests"]), (18, 1152))
        ready = to_file([dict(p, kv_cache_gb=6, vs_matched_eight=1.0) for p in points])
        self.assertIn("cb-cache-size 6", ready["runtimeFlags"])
        self.assertIn("CASCADIA_API_MAX_CONCURRENT=64", ready["runtimeFlags"])
        self.assertTrue(all(x["decodeScope"] == "total" for x in ready["points"]))

    def test_64_requests_total_is_a_different_workload(self):
        points, _ = check_run(ROOT / "raw/alpha-qwen30")
        best = best_at_fixed_total(points, 64)
        self.assertEqual(best["fixed_best_pcs"], 64)
        self.assertEqual(round(best["fixed_best_tps"], 2), 2115.71)
        alternative = [
            dict(x, decode_tps=1000.0 if x["concurrency"] == 4 else x["decode_tps"]) for x in points
        ]
        self.assertEqual(best_at_fixed_total(alternative, 64)["fixed_best_pcs"], 16)
        with self.assertRaises(ValueError):
            best_at_fixed_total(points, 31)

    def test_engine_comparison_is_secondary(self):
        path = ROOT / "raw/engine-control/alpha-qwen30-ov-engine"
        with self.assertRaisesRegex(ValueError, "unexpected direct"):
            check_run(path)
        pc, _ = check_run(path, engine=True)
        primary, _ = check_run(ROOT / "raw/alpha-qwen30")
        gpu, refs = validate(ROOT / "raw/reference/h100-qwen30")
        rates = [r["decode_tps"] for r in refs if r["concurrency"] == 8 and not r["warmup"]]
        a = compare(pc[-1], dict(gpu[-1], rates=rates))
        b = compare(primary[-1], dict(gpu[-1], rates=rates))
        self.assertEqual((a["replicas"], b["replicas"]), (9, 10))
        self.assertEqual((a["low"], a["high"]), (9, 10))
        self.assertEqual(round(100 * (a["pc_tps"] / b["pc_tps"] - 1), 2), 0.76)
        curve = to_file([dict(row, engine_control=True) for row in pc])
        self.assertEqual(curve["decodeMethod"], "engine")
        self.assertIn("same IR", curve["notes"])

    def test_pair_result_uses_only_two_physical_hosts(self):
        a, _ = check_run(ROOT / "raw/alpha-qwen30")
        b, _ = check_run(ROOT / "raw/beta-qwen30")
        folder = ROOT / "raw/pairs/qwen30"
        with self.assertRaisesRegex(ValueError, "no isolated comparison"):
            verify(folder, a)
        rows, cohorts = verify(folder, a + b)
        self.assertEqual(len(cohorts), 24)
        self.assertEqual([round(r["paired_tps"], 2) for r in rows], [64.36, 93.49, 135.69, 197.89])
        self.assertEqual(sum(r["requests"] for r in rows), 150)
        self.assertEqual(rows[-1]["projected"], a[-1]["decode_tps"] + b[-1]["decode_tps"])
        self.assertAlmostEqual(rows[-1]["ratio"], 0.990845245635, places=9)

    def test_dense_pair_and_prespecified_confirmation(self):
        for key, rates, percent in [
            ("qwen14", [14.55, 28.62, 55.88, 108.04], 100.7),
            ("oss20", [46.19, 67.61, 89.01, 139.61], 101.0),
        ]:
            sources = []
            for pc in ("alpha", "beta"):
                sources.extend(check_run(ROOT / f"raw/{pc}-{key}")[0])
            rows, cohorts = verify(ROOT / "raw/pairs" / key, sources)
            self.assertEqual([round(row["paired_tps"], 2) for row in rows], rates)
            self.assertEqual(round(100 * rows[-1]["ratio"], 1), percent)
            self.assertEqual(sum(row["requests"] for row in rows), 150)
            timed = [c for c in cohorts if c["repeat"] >= 0]
            self.assertEqual(len(timed), 20)
            if key == "oss20":
                self.assertAlmostEqual(min(c["min_overlap"] for c in timed), 187 / 255)

    def test_failed_paired_warmups_retain_original_checks(self):
        from analyze import validate_cohort

        for run, count in [(1, 27), (2, 39)]:
            path = ROOT / f"raw/excluded/pair-oss20-{run}"
            failed = json.loads((path / "trace.jsonl").read_text())
            self.assertEqual((failed["rep"], failed["cap"], min(failed["counts"])), (-1, 64, count))
            self.assertEqual(warm_tokens(failed["model"]), 192)
            with self.assertRaisesRegex(ValueError, "insufficient overlap"):
                validate_cohort(failed, failed["model"], grid=[2, 4, 8, 16], warm=64, assignment=[0, 1])

    def test_late_overlap_failure_excludes_an_entire_sweep(self):
        path = ROOT / "raw/excluded/pair-oss20-3/trace.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len(rows), 21)
        for r in rows[:-1]:
            check_row(r, r["model"])
        last = rows[-1]
        self.assertEqual((last["rep"], last["per_pc"], last["cap"]), (4, 1, 256))
        self.assertEqual(last["streams"][1]["device"], "beta")
        self.assertEqual(last["counts"][1], 178)
        with self.assertRaisesRegex(ValueError, "insufficient overlap"):
            check_row(last, last["model"])
        times = last["streams"][1]["token_us"]
        longest = consecutive = 0
        for left, right in zip(times, times[1:]):
            consecutive = consecutive + 1 if right - left > 100_000 else 0
            longest = max(longest, consecutive)
        self.assertEqual(longest, 13)

    def test_paired_prompt_set_and_rotation(self):
        for key in PAIR_KEYS:
            packet = read(key, paired=True)
            self.assertEqual(len(set(packet["prompts"])), 16)
            self.assertEqual(packet["input_ids"][:8], read(key)["input_ids"])
            for count in [2, 4, 8, 16]:
                for rep in range(-1, 5):
                    assigned = indices(count, rep)
                    self.assertEqual(len(set(assigned)), count)
                    self.assertLess(max(assigned), max(8, count))
                    self.assertTrue(all(len(packet["input_ids"][i]) == 512 for i in assigned))
        with self.assertRaisesRegex(ValueError, "unexpected paired"):
            read("qwen14", chat=True, paired=True)
        with self.assertRaisesRegex(ValueError, "unexpected paired"):
            read("gemma12", paired=True)

    def test_unexpected_configuration(self):
        with tempfile.TemporaryDirectory() as d:
            sample = Path(d) / self.raw.name
            sample.mkdir()
            data = json.loads((self.raw / "run.json").read_text())
            data["settings"]["max_num_seqs"] = 16
            (sample / "run.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "reference settings"):
                validate(sample, load_study=True)

    def test_pair_rejects_shared_or_misassigned_streams(self):
        path = ROOT / "raw/alpha-qwen30/trace.jsonl"
        trial = json.loads(path.read_text().splitlines()[5])
        self.assertEqual(trial["c"], 2)
        trial["per_pc"] = 1
        for s in trial["streams"]:
            s["device"] = "alpha"
        with self.assertRaisesRegex(ValueError, "paired assignments"):
            check_row(trial, trial["model"])
        trial["streams"][1]["device"] = "beta"
        check_row(trial, trial["model"])
        trial["streams"][1]["i"] = trial["streams"][0]["i"]
        with self.assertRaisesRegex(ValueError, "request assignment"):
            check_row(trial, trial["model"])

    def test_chat_outputs_include_text_and_retain_estimate(self):
        chat_pc, _ = check_run(ROOT / "raw/chat-control/alpha-qwen14-chat", chat=True)
        chat_gpu, trials = validate(ROOT / "raw/chat-control/h100-qwen14-chat", chat=True)
        rates = [x["decode_tps"] for x in trials if x["concurrency"] == 8 and not x["warmup"]]
        paired = compare(chat_pc[3], dict(chat_gpu[3], rates=rates))
        self.assertEqual(paired["replicas"], 13)
        for run in ("alpha-qwen14-chat", "h100-qwen14-chat"):
            self.assertEqual(
                check_output(ROOT / "raw/chat-control" / run / "trace.jsonl")["no_latin_words"], 0
            )

    def test_chat_prompt_is_distinct_but_same_length(self):
        base = read("qwen14")
        chat = read("qwen14", chat=True)
        self.assertEqual(base["source_revision"], chat["source_revision"])
        self.assertNotEqual(base["input_ids_sha256"], chat["input_ids_sha256"])
        self.assertTrue(all(len(x) == 512 for x in chat["input_ids"]))
        self.assertTrue(all(p.endswith("<think>\n\n</think>\n\n") for p in chat["prompts"]))
        with self.assertRaises(ValueError):
            read("qwen30", chat=True)

    def test_single_curve_only(self):
        pts, _ = check_run(ROOT / "raw/alpha-qwen14")
        with self.assertRaisesRegex(ValueError, "mixed sweep"):
            to_file(pts[:2])
        profile = check_output(ROOT / "raw/alpha-qwen14/trace.jsonl")
        self.assertEqual(profile["requests"], 75)
        self.assertGreater(profile["no_latin_words"], 0)
        self.assertIn("numeric lists", to_file(pts)["notes"])


if __name__ == "__main__":
    unittest.main()
