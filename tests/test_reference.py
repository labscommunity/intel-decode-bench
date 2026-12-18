"""Reference-side validation. All fixtures come from the committed evidence."""

import json
import shutil
import sys
import tempfile
import unittest
from itertools import combinations_with_replacement
from math import fsum
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import reference
import score_reference
import reference_suite
from analyze import check_run

import intelinside

ROOT = Path(__file__).resolve().parents[1]


class Reference(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.path = Path(t.name) / "h100-qwen14"
        shutil.copytree(ROOT / "raw/reference" / self.path.name, self.path)

    def test_deployment(self):
        ref, cohorts = score_reference.validate(self.path)
        self.assertEqual([x["concurrency"] for x in ref], [1, 2, 4, 8])
        self.assertEqual([round(x["decode_tps"], 2) for x in ref], [89.21, 178.81, 350.59, 689.97])
        pcs, _ = check_run(ROOT / "raw/alpha-qwen14")
        pairs = score_reference.matched(pcs, ref, cohorts)
        self.assertEqual(len(pairs), 4)
        self.assertEqual(pairs[-1]["replicas"], 13)
        self.assertEqual(pairs[-1]["total_requests"], 104)
        self.assertIsNone(pairs[-1]["fixed_demand_pcs"])
        self.assertEqual(pairs[-1]["reference_format"], "BF16")
        self.assertEqual(pairs[-1]["pc_format"], "OpenVINO INT4")
        curve = intelinside.to_file(ref)
        self.assertEqual(
            (curve["component"], curve["quant"], curve["runtime"]),
            ("nvidia-h100-sxm-80gb", "bf16", "vllm"),
        )
        self.assertNotIn("OpenVINO IR", curve["notes"])

    def test_qwen30_mixed_load_examples(self):
        pcs, _ = check_run(ROOT / "raw/alpha-qwen30")
        rates = {p["concurrency"]: p["decode_tps"] for p in pcs}
        for name, count, expected, best, below in [
            ("h100", 10, (2, 4) + (8,) * 8, 938.79, 927.96),
            ("gh200", 11, (4, 4) + (8,) * 9, 1063.27, 1041.40),
        ]:
            ref, cohorts = score_reference.validate(ROOT / "raw/reference" / f"{name}-qwen30")
            target = score_reference.matched(pcs, ref, cohorts)[-1]
            self.assertEqual(target["replicas"], count)
            allocations = [
                (sum(load), fsum(rates[n] for n in load), load)
                for load in combinations_with_replacement(sorted(rates), count)
            ]
            fewest = min(n for n, total, _ in allocations if total >= target["reference_tps"])
            rate, loads = max((r, c) for n, r, c in allocations if n == fewest)
            self.assertEqual(loads, expected)
            self.assertEqual(round(rate, 2), best)
            self.assertEqual(round(max(r for n, r, c in allocations if n < fewest), 2), below)
            if name == "h100":
                self.assertLess(rate * 0.99, target["reference_tps"])

    def test_reject_different_token_id(self):
        trace = self.path / "trace.jsonl"
        data = trace.read_text().splitlines()
        item = json.loads(data[5])
        item["streams"][0]["prompt_token_ids"][100] += 1
        data[5] = json.dumps(item)
        trace.write_text("\n".join(data) + "\n")
        with self.assertRaisesRegex(ValueError, "token replay"):
            score_reference.validate(self.path)

    def test_reject_hardware_or_checkpoint_changes(self):
        f = self.path / "run.json"
        setup = json.loads(f.read_text())
        for k, v in dict(
            mig="Enabled",
            gpu_count=8,
            name="H100 PCIe",
            weights="int8",
            temperature=1,
            revision="not the same revision",
            baseline_busy_pct=80,
        ).items():
            f.write_text(json.dumps(dict(setup, **{k: v})))
            with self.subTest(k=k), self.assertRaises(ValueError):
                score_reference.validate(self.path)

    def test_capacity_never_mixes_models(self):
        ref, cohorts = score_reference.validate(self.path)
        pcs, _ = check_run(ROOT / "raw/beta-qwen30")
        self.assertFalse(score_reference.matched(pcs, ref, cohorts))

    def test_distinct_grace_and_quadro_deployments(self):
        pcs, _ = check_run(ROOT / "raw/alpha-qwen14")
        for dev, repo, quant, weights, one, eight, counts in [
            ("gh200", "Qwen/Qwen3-14B", "bf16", "BF16", 105.31, 814.76, (15, 16)),
            ("rtx6000", "Qwen/Qwen3-14B-AWQ", "awq-4bit", "AWQ INT4", 50.19, 284.02, (8, 6)),
        ]:
            with self.subTest(dev=dev):
                ref, cohorts = score_reference.validate(ROOT / "raw/reference" / (dev + "-qwen14"))
                self.assertEqual([round(ref[i]["decode_tps"], 2) for i in (0, 3)], [one, eight])
                pairs = score_reference.matched(pcs, ref, cohorts)
                self.assertEqual(tuple(pairs[i]["replicas"] for i in (0, 3)), counts)
                self.assertEqual(pairs[-1]["reference_format"], weights)
                self.assertEqual(pcs[0]["source"], ref[0]["source"])
                self.assertEqual(pcs[0]["source_revision"], ref[0]["source_revision"])
                self.assertEqual(pcs[0]["artifact_repo"], "OpenVINO/Qwen3-14B-int4-ov")
                self.assertEqual(ref[0]["artifact_repo"], repo)
                self.assertEqual(ref[0]["revision"], reference.release(dev, "qwen14")["revision"])
                self.assertEqual(
                    ref[0]["activation_dtype"], "float16" if dev == "rtx6000" else "bfloat16"
                )
                curve = intelinside.to_file(ref)
                self.assertEqual((curve["quant"], curve["modelRepo"]), (quant, repo))
                self.assertIn(
                    curve["modelSha256"],
                    [p.get("sha256") for p in reference.release(dev, "qwen14")["files"].values()],
                )
                self.assertEqual(ref[0]["input_ids_sha256"], pcs[0]["input_ids_sha256"])

    def test_reject_gpu_mislabel(self):
        for dev, name, mem in [
            ("gh200", "NVIDIA H100 80GB HBM3", 97871),
            ("gh200", "NVIDIA GH200 480GB", 144000),
            ("rtx6000", "NVIDIA RTX 6000 Ada Generation", 23040),
            ("rtx6000", "Quadro RTX 6000", 49152),
        ]:
            output = [f"{name}, {mem}, 580.105.08, Disabled, 0, 0"]
            with (
                self.subTest(dev=dev, name=name),
                patch.object(reference, "smi", side_effect=[output]),
                self.assertRaises(ValueError),
            ):
                reference.device_check(dev)

    def test_quadro_requires_the_published_awq_release(self):
        p = self.path.parent / "rtx6000-qwen14"
        shutil.copytree(ROOT / "raw/reference" / p.name, p)
        f = p / "run.json"
        obj = json.loads(f.read_text())
        for field, val in (
            ("source", "Qwen/Qwen3-14B"),
            ("resolved", dict(obj["resolved"], quantization=None)),
            ("resolved", dict(obj["resolved"], dtype="torch.bfloat16")),
        ):
            f.write_text(json.dumps(dict(obj, **{field: val})))
            with self.subTest(field=field), self.assertRaises(ValueError):
                score_reference.validate(p)

    def test_blackwell_identity(self):
        for name in ["NVIDIA GB200", "NVIDIA B300", "NVIDIA H100 80GB HBM3"]:
            gpu = [name + ", 180000, 580.105.08, Disabled, 0, 0"]
            with patch.object(reference, "smi", side_effect=[gpu]), self.assertRaises(ValueError):
                reference.device_check("b200")

    def test_bounded_suite(self):
        keys = reference_suite.PRIMARY
        self.assertEqual(set(keys), set(reference.REFERENCE))
        self.assertEqual(reference_suite.parts("qwen14-chat"), ("qwen14", ["--chat-control"]))
        self.assertEqual(reference_suite.parts("qwen30-load"), ("qwen30", ["--load-study"]))
        with self.assertRaises(ValueError):
            reference_suite.parts("qwen35-load")
        with self.assertRaises(TimeoutError):
            reference_suite.remaining(1)
        with tempfile.TemporaryDirectory() as d, patch.object(reference_suite, "ROOT", Path(d)):
            (Path(d) / "PAUSE").touch()
            with self.assertRaisesRegex(RuntimeError, "PAUSE"):
                reference_suite.remaining(9999999999)

    def test_no_existing_clients(self):
        gpu = ["NVIDIA H100 80GB HBM3, 81559, 580.105.08, Disabled, 0, 0"]
        with (
            patch.object(reference, "smi", side_effect=[gpu, ["13"]]),
            self.assertRaisesRegex(RuntimeError, "in use"),
        ):
            reference.device_check("h100")
        with (
            patch.object(reference, "smi", side_effect=[gpu * 2]),
            self.assertRaisesRegex(RuntimeError, "one visible"),
        ):
            reference.device_check("h100")


if __name__ == "__main__":
    unittest.main()
