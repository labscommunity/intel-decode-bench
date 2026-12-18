"""Checks for the wider scheduler and prompt sensitivity tracks."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))

from analyze import check_run
from score_reference import validate, matched
from intelinside import to_file
from workloads import read
from prompt_study import check_output


class LoadControls(unittest.TestCase):
    raw=ROOT/'raw/load-study/h100-qwen14-load'

    def test_wide_scheduler_is_separate(self):
        with self.assertRaisesRegex(ValueError,'wrong reference track'): validate(self.raw)
        points,trials=validate(self.raw,load_study=True)
        self.assertEqual(len(trials),24)
        self.assertEqual(sum(p['requests'] for p in points),600)
        self.assertEqual([p['concurrency'] for p in points],[8,16,32,64])
        self.assertEqual(round(points[-1]['decode_tps'],2),4533.38)
        with self.assertRaisesRegex(ValueError,'unverified scheduler'): to_file(points)
        curve=to_file([dict(r,vs_matched_eight=1.0) for r in points])
        self.assertIn('max_num_seqs 64',curve['runtimeFlags'])
        self.assertIn('max_num_batched_tokens 4096',curve['runtimeFlags'])
        self.assertIn('64-token warm-up',curve['notes'])
        self.assertTrue(all(q['decodeScope']=='total' for q in curve['points']))

    def test_unexpected_configuration(self):
        with tempfile.TemporaryDirectory() as d:
            sample=Path(d)/self.raw.name
            sample.mkdir()
            data=json.loads((self.raw/'run.json').read_text())
            data['settings']['max_num_seqs']=16
            (sample/'run.json').write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'reference settings'):
                validate(sample,load_study=True)

    def test_chat_prompt_is_distinct_but_same_length(self):
        base=read('qwen14')
        chat=read('qwen14',chat=True)
        self.assertEqual(base['source_revision'],chat['source_revision'])
        self.assertNotEqual(base['input_ids_sha256'],chat['input_ids_sha256'])
        self.assertTrue(all(len(x)==512 for x in chat['input_ids']))
        self.assertTrue(all(p.endswith('<think>\n\n</think>\n\n') for p in chat['prompts']))
        with self.assertRaises(ValueError):read('qwen30',chat=True)

    def test_single_curve_only(self):
        pts,_=check_run(ROOT/'raw/alpha-qwen14')
        with self.assertRaisesRegex(ValueError,'mixed sweep'): to_file(pts[:2])
        profile=check_output(ROOT/'raw/alpha-qwen14/trace.jsonl')
        self.assertEqual(profile['requests'],75)
        self.assertGreater(profile['no_latin_words'],0)
        self.assertIn('numeric lists',to_file(pts)['notes'])


if __name__=='__main__':
    unittest.main()
