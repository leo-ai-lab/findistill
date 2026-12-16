import unittest
from research import market, sample, label


class ResearchTests(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(label(59, 0, 0, 0), 'pending')
        self.assertEqual(label(60, 0, 0, 0), 'overdue')

    def test_priority(self):
        self.assertEqual(label(90, 2, 1, 1), 'reversed')
        self.assertEqual(label(90, 2, 1, 0), 'duplicate')

    def test_coverage(self):
        self.assertEqual(len(set(sample(2000, 43, True)[1])), 6)

    def test_units(self):
        self.assertEqual(round(market()[2025]['mean_usd']/1e6, 2), 5.28)
