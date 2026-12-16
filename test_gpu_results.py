"""Consistency checks on the reported, rounded evaluation aggregates."""
import json
import unittest
from pathlib import Path


class Results(unittest.TestCase):
    def test_counts(self):
        results = json.loads(Path(__file__).with_name("gpu_metrics.json").read_text())
        self.assertIn("14B-base", results)
        for name, run in results.items():
            self.assertRegex(run['revision'], '^[0-9a-f]{40}$')
            self.assertLess(run['peak_bytes'], 24 * 2**30)
            if name.endswith('-distilled'):
                self.assertEqual(run['revision'], results[name.replace('distilled', 'base')]['revision'])
            for split in ('test', 'novel'):
                row = run[split]
                for field, n in [('accuracy', 224), ('reversal_recall', 32), ('mismatch_recall', 32)]:
                    count = n * row[field]
                    self.assertAlmostEqual(count, round(count), delta=.002)
                self.assertAlmostEqual(row['estimated_usd_per_1k'],
                    .347 * 1000 / (3600 * row['cases_per_second']), delta=.000001)
