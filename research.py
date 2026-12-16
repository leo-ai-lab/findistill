"""Rebuild both studies offline. Only the first uses observed payment data."""
import csv
import json
import random
from pathlib import Path

from sklearn.metrics import classification_report
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent


def market():
    with (ROOT / 'fedwire.csv').open() as src:
        rows = [list(map(int, row)) for row in list(csv.reader(src))[1:]]
    result = {}
    for year, n, value in rows:
        result[year] = dict(volume=n, value_millions=value,
                            mean_usd=round(value * 1_000_000 / n, 2))
    for (prev, m, total), (year, n, value) in zip(rows, rows[1:]):
        assert year == prev + 1
        result[year]['growth_pct'] = {
            key: round(100 * (ratio - 1), 3) for key, ratio in
            [('volume', n/m), ('value', value/total), ('mean', value*m/(total*n))]
        }
    return result


def label(minutes, posts, mismatch, reversed_payment):
    if reversed_payment:
        return 'reversed'
    if posts > 1:
        return 'duplicate'
    if posts == 0:
        return 'overdue' if minutes >= 60 else 'pending'
    return 'amount_mismatch' if mismatch else 'matched'


def sample(n, seed, shift=False):
    rng = random.Random(seed)
    features, labels = [], []
    for _ in range(n):
        minutes = rng.randrange(181)
        count = rng.choices([0, 1, 2], [30 if shift else 15, 80, 5])[0]
        mismatch = int(count > 0 and rng.random() < .06)
        reversal = int(rng.random() < .04)
        row = [minutes, count, mismatch, reversal]
        features.append(row)
        labels.append(label(*row))
    return features, labels


def experiment():
    x, y = sample(8000, 42)
    test, truth = sample(2000, 43, True)
    reports = {}
    for depth in (2, 3, 4, 6):
        model = DecisionTreeClassifier(max_depth=depth, random_state=1).fit(x, y)
        reports[depth] = classification_report(
            truth, model.predict(test), output_dict=True, zero_division=0)
    return reports


if __name__ == '__main__':
    results = dict(fedwire=market(), synthetic=experiment())
    (ROOT / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(results['fedwire'][2025])
    for depth, scores in results['synthetic'].items():
        print(depth, scores['accuracy'], scores['macro avg']['f1-score'],
              scores['overdue']['recall'])
