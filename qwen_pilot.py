"""Single-GPU, forced-choice Qwen benchmark and hard-label QLoRA pilot."""
import argparse
import hashlib
import json
import random
import time
from benchmark import cases, LABELS, ROOT

LETTERS = 'ABCDEFG'
PROMPT = """Choose one payment status. Reply with only its letter.
A one correct posting
B no posting, age below 60 minutes
C no posting, age 60 minutes or more
D more than one posting
E incorrect amount
F cancelled or undone
G insufficient evidence to know posting status
"""


def subset(rows, split, per_class):
    rng = random.Random(101)
    chosen = []
    for label in LABELS:
        bucket = [r for r in rows if r['split']==split and r['label']==label]
        chosen.extend(rng.sample(bucket, per_class))
    rng.shuffle(chosen)
    return chosen


def run(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from sklearn.metrics import classification_report
    from numpy import percentile
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requires CUDA with bfloat16 support")
    torch.manual_seed(42)
    rows = list(cases())
    train = subset(rows, 'train', args.train)
    fingerprint = hashlib.sha256(json.dumps(train,sort_keys=True).encode()).hexdigest()
    out = ROOT / 'generated'
    out.mkdir(exist_ok=True)
    targets = out / f'teacher-{args.train}.json'
    if args.size != '14' and not targets.exists():
        raise RuntimeError("Run the 14B teacher first with matching --train")
    name = f'Qwen/Qwen3-{args.size}B'
    metrics = json.loads((ROOT / 'gpu_metrics.json').read_text())
    revision = metrics[f'{args.size}B-base']['revision']
    tok = AutoTokenizer.from_pretrained(name, revision=revision, padding_side='left')
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, device_map={'':0},
        torch_dtype=torch.bfloat16, quantization_config=config)
    ids = [tok.encode(c,add_special_tokens=False) for c in LETTERS]
    assert all(len(x)==1 for x in ids)
    choices = torch.tensor([x[0] for x in ids],device='cuda')

    def encode(batch):
        chats = [tok.apply_chat_template([dict(role='user',content=PROMPT+r['note'])],
                 tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in batch]
        return tok(chats, padding=True, return_tensors='pt', add_special_tokens=False).to('cuda')

    @torch.inference_mode()
    def predict(batch):
        model.eval()
        tokens = encode(batch)
        logits = model(**tokens, use_cache=False, logits_to_keep=1).logits[:, -1, :]
        return logits.index_select(1, choices).argmax(1).tolist()

    def evaluate(tag):
        report = dict(name=name, revision=model.config._commit_hash,
                      gpu=torch.cuda.get_device_name(), batch=args.batch, train_per_label=args.train)
        predict(train[:args.batch])
        torch.cuda.reset_peak_memory_stats()
        for split in ['test','novel']:
            test = subset(rows, split, args.test)
            predictions, times = [], []
            for i in range(0,len(test),args.batch):
                start = time.perf_counter()
                predictions.extend(predict(test[i:i+args.batch]))
                times.append(time.perf_counter()-start)
            report[split] = dict(scores=classification_report([r['label'] for r in test],
                [LABELS[p] for p in predictions],labels=LABELS,output_dict=True,zero_division=0),
                p95_batch_ms=float(percentile(times,95)*1000),cases_per_second=len(test)/sum(times),
                predictions={r['id']:LABELS[p] for r,p in zip(test,predictions)})
        report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        (out/f'{args.size}B-{tag}.json').write_text(json.dumps(report,indent=2))
        print(name,tag,report['novel']['scores']['macro avg'],flush=True)

    evaluate('base')
    if args.size == '14':
        labels = []
        for i in range(0,len(train),args.batch):
            labels.extend(predict(train[i:i+args.batch]))
        targets.write_text(json.dumps(dict(fingerprint=fingerprint,labels=labels,
                                            revision=model.config._commit_hash)))
        return
    teacher = json.loads(targets.read_text())
    assert teacher['fingerprint']==fingerprint and len(teacher['labels'])==len(train)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model,LoraConfig(r=8,lora_alpha=16,target_modules='all-linear',
                           task_type='CAUSAL_LM'))
    model.train()
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-4)
    for i in range(0,len(train),args.batch):
        opt.zero_grad()
        x = encode(train[i:i+args.batch])
        y = torch.tensor(teacher['labels'][i:i+args.batch],device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            scores = model(**x, use_cache=False, logits_to_keep=1).logits[:, -1, :]
            loss = torch.nn.functional.cross_entropy(scores.index_select(1, choices).float(),y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    model.save_pretrained(out/f'{args.size}B-adapter')
    evaluate('distilled')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('size',choices=['14','4','1.7'])
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--train',type=int,default=100)
    parser.add_argument('--test',type=int,default=32)
    args = parser.parse_args()
    if min(args.batch,args.train,args.test)<1:
        parser.error('Counts must be positive')
    run(args)
