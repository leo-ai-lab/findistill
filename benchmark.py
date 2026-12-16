"""Synthetic payment notes. Generate, split, then fit only on training notes."""
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = ('matched','pending','overdue','duplicate','amount_mismatch','reversed','unknown')
# Index 0/1 train wording, 2/3 held-out wording.
PHRASES = [
    ['one posting for the expected amount','ledger agrees with request',
     'single booking agrees with invoice','one entry, amount as expected'],
    ['no posting yet','ledger empty','still awaiting a credit','no entry found'],
    ['posted twice','two ledger entries','a second booking appeared','same reference posted again'],
    ['amounts differ','posted sum differs from request','single booking short by a dollar','entry exceeds expected amount'],
    ['payment undone','posting rolled back','prior credit was cancelled','entry subsequently unwound'],
    ['ledger unavailable','missing status report','unable to inspect bookings','no access to posting history']
]


def cases():
    r = random.Random(251216)
    for i in range(100000):
        split = 'train' if i < 70000 else 'dev' if i < 80000 else 'test'
        novel = split == 'test' and i % 2
        kind = r.choices(range(6), weights=[60,20,5,5,5,5])[0]
        minutes = r.randrange(121)
        label = (0, 1 if minutes < 60 else 2, 3, 4, 5, 6)[kind]
        phrase = PHRASES[kind][r.randrange(2) + 2 * novel]
        note = f'Wire for USD {r.randrange(10,999999)}. Age {minutes} minutes. {phrase}.'
        yield dict(id=f'p{i:06}', split='novel' if novel else split, note=note,
                   label=LABELS[label])


def familiar(note):
    for family in PHRASES:
        for i in (2, 3):
            if note.endswith(family[i]+'.'):
                return note[:-len(family[i])-1]+family[i-2]+'.'
    raise ValueError('Expected held-out wording')


def run():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import SGDClassifier
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.pipeline import make_pipeline
    from threadpoolctl import threadpool_limits
    data = list(cases())
    out = ROOT / 'generated'
    out.mkdir(exist_ok=True)
    report = {}
    for split in ('train','dev','test','novel'):
        rows = [x for x in data if x['split']==split]
        path = out / (split+'.jsonl')
        path.write_text(''.join(json.dumps(x)+'\n' for x in rows))
        report[split] = dict(n=len(rows),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    for name, analyzer, grams in [('word','word',(1,2)),('character','char_wb',(3,4))]:
        model = make_pipeline(TfidfVectorizer(analyzer=analyzer,ngram_range=grams,
                              min_df=10,sublinear_tf=True),
                              SGDClassifier(loss='log_loss',random_state=42,alpha=1e-5))
        train = data[:70000]
        with threadpool_limits(limits=1):
            model.fit([x['note'] for x in train],[x['label'] for x in train])
            for split in ('dev','test','novel'):
                rows=[x for x in data if x['split']==split]
                truth=[x['label'] for x in rows]
                notes=[x['note'] for x in rows]
                pred=model.predict(notes)
                scores=classification_report(truth,pred,labels=LABELS,output_dict=True,zero_division=0)
                report[split][name]=dict(scores=scores,order=LABELS,
                    confusion=confusion_matrix(truth,pred,labels=LABELS).tolist())
                if split == 'novel':
                    control=model.predict([familiar(t) for t in notes])
                    report[split][name]['paired'] = dict(
                        both_correct=int(((control==truth)&(pred==truth)).sum()),
                        lost=int(((control==truth)&(pred!=truth)).sum()),
                        gained=int(((control!=truth)&(pred==truth)).sum()),
                        both_wrong=int(((control!=truth)&(pred!=truth)).sum()))
                    print(report[split][name]['paired'])
                print(name,split,round(scores['accuracy'],4),round(scores['macro avg']['f1-score'],4),
                      [round(scores[k]['recall'],3) for k in LABELS],flush=True)
    (ROOT/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    run()
