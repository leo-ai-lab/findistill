"""Repeat the CPU baselines on precisely the Qwen pilot evaluation IDs."""
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from benchmark import cases, LABELS, ROOT
from qwen_pilot import subset


def run():
    rows = list(cases())
    train = [r for r in rows if r['split'] == 'train']
    report = {}
    for name, analyzer, grams in [('word', 'word', (1, 2)), ('character', 'char_wb', (3, 4))]:
        model = make_pipeline(
            TfidfVectorizer(analyzer=analyzer, ngram_range=grams, min_df=10, sublinear_tf=True),
            SGDClassifier(loss='log_loss', random_state=42, alpha=1e-5))
        model.fit([r['note'] for r in train], [r['label'] for r in train])
        report[name] = {}
        for split in ('test', 'novel'):
            sample = subset(rows, split, 32)
            pred = model.predict([r['note'] for r in sample])
            metrics = classification_report([r['label'] for r in sample], pred,
                                            labels=LABELS, output_dict=True, zero_division=0)
            report[name][split] = metrics
            print(name, split, metrics['accuracy'], metrics['macro avg']['f1-score'])
    (ROOT / 'matched_cpu.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
