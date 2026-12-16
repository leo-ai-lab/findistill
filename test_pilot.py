import unittest
from benchmark import cases, PHRASES, LABELS
from qwen_pilot import subset


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(cases())

    def test_ids(self):
        self.assertEqual(len({r['id'] for r in self.rows}), 100000)

    def test_wording(self):
        self.assertFalse({s for p in PHRASES for s in p[:2]} &
                         {s for p in PHRASES for s in p[2:]})

    def test_pilot(self):
        ids = set()
        for split, count in [('train',100),('test',32),('novel',32)]:
            rows = subset(self.rows, split, count)
            self.assertEqual(len(rows), 7*count)
            self.assertEqual(set(r['label'] for r in rows),set(LABELS))
            self.assertFalse(ids & {r['id'] for r in rows})
            ids.update(r['id'] for r in rows)

    def test_threshold(self):
        for row in self.rows:
            if row['label'] in ('pending','overdue'):
                age = int(row['note'].split('Age ')[1].split()[0])
                self.assertEqual(age >= 60, row['label']=='overdue')
