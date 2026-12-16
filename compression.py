"""Distill the fitted word classifier into bounded-memory text classifiers."""
import json
import pickle
import time
from statistics import median

from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from benchmark import ROOT, LABELS, cases


def fit(vectorizer, notes, y):
    model = make_pipeline(vectorizer, SGDClassifier(
        loss="log_loss", random_state=42, alpha=1e-5))
    return model.fit(notes, y)


def evaluate(model, held):
    result = {"pickle_bytes": len(pickle.dumps(model, protocol=5))}
    for split in ("test", "novel"):
        rows = [r for r in held if r["split"] == split]
        texts = [r["note"] for r in rows]
        expected = [r["label"] for r in rows]
        predicted = model.predict(texts)
        result[split] = classification_report(expected, predicted, labels=LABELS,
                                               output_dict=True, zero_division=0)
    samples = []
    for _ in range(7):
        start = time.perf_counter()
        model.predict(texts[:512])
        samples.append((time.perf_counter() - start) * 1000)
    result["median_ms_per_512"] = median(samples)
    return result


def run():
    data = list(cases())
    train, held = data[:70000], data[80000:]
    notes = [x["note"] for x in train]
    gold = [x["label"] for x in train]
    teacher = fit(TfidfVectorizer(ngram_range=(1, 2), min_df=10, sublinear_tf=True),
                  notes, gold)
    targets = teacher.predict(notes)
    results = {"teacher_training_disagreements": sum(int(a != b) for a,b in zip(gold,targets)),
               "teacher": evaluate(teacher, held)}
    for size in (256, 1024, 4096):
        student = fit(HashingVectorizer(n_features=size, ngram_range=(1, 2)),
                      notes, targets)
        results[str(size)] = evaluate(student, held)
    (ROOT / "compression.json").write_text(json.dumps(results, indent=2)+"\n")
    print(results["teacher_training_disagreements"])
    for key, r in list(results.items())[1:]:
        print(key, r["pickle_bytes"], r["median_ms_per_512"],
              r["test"]["macro avg"]["f1-score"], r["novel"]["macro avg"]["f1-score"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
