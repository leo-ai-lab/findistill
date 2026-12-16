# How much does wording change payment classification?

**CPU experiment, December 16, 2026.** Replacing the status phrase alone turned 1,715 of 10,000 correct word-model predictions into errors. Under unfamiliar wording, all 467 amount discrepancies and 473 reversals were missed. The model classified every reversal as either pending or overdue.

For example, the same reversal can be written as “payment undone” or “prior credit was cancelled”. Both convey the same synthetic outcome. Neither the amount nor the age changes in the paired evaluation.

## Design

Generate 100,000 synthetic wire notes with seed 251216. Split by ID into 70,000 training, 10,000 development, 10,000 familiar test and 10,000 unseen-wording cases. Training samples draw from two phrases per event family. Two other phrases per family appear only in the unseen split. A missing posting is overdue at 60 minutes under this fictional rule. No access to the ledger means unknown. All seven classes have equal weight in macro F1.

For a paired control, rewrite each unseen note with the corresponding familiar phrase. Preserve all other fields. The character classifier lost 2,319 correct predictions, gained none and got eight pairs wrong both ways. See [metrics.json](metrics.json) for counts, hashes, confusion matrices and class scores.

| TF-IDF + linear classifier | Familiar test accuracy | Familiar macro F1 | Unseen accuracy | Unseen macro F1 |
|---|---:|---:|---:|---:|
| Word unigrams and bigrams | 100% | 1.000 | 82.85% | 0.443 |
| Character 3–4 grams | 99.94% | 0.999 | 76.73% | 0.431 |

The familiar test column uses a separate sample. Paired comparisons above use the same 10,000 cases twice. Independent IDs can share text, and the small number of phrase templates limits generalization. These are synthetic stress tests. Public Fedwire totals played no role in label generation.

## CPU hard-label distillation

Train hashed linear students on the word teacher's decisions. The teacher made **zero training errors**, so these targets reproduce supervised labels. This experiment measures compression and represents no evidence of a benefit from teacher supervision.

| Features | Serialized bytes | Familiar macro F1 | Unseen macro F1 | Median ms per 512 notes |
|---|---:|---:|---:|---:|
| Word teacher | 32,787 | 1.000 | 0.443 | 7.60 |
| 256 buckets | 16,208 | 0.974 | 0.310 | 5.98 |
| 1,024 buckets | 59,216 | 0.998 | 0.482 | 6.16 |
| 4,096 buckets | 231,257 | 1.000 | 0.459 | 6.78 |

The smallest student saved about 51% of serialized bytes and lost 0.133 unseen macro F1. The 1,024-bucket model performed best on unseen text but exceeded the teacher's size. Prefer the teacher over the smallest student for further analysis. None qualifies for autonomous payment handling. Seven warm CPU batches per model, one thread, Python 3.12. Timings depend on the machine. Serialized bytes exclude dependencies. [Full results](compression.json).

## Reproduce locally

Run from the repository root in a fresh Python 3.12 environment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py
python compression.py
```

Generated JSONL stays in generated/. The scripts overwrite their corresponding reports. The original tree experiment in research.py is separate.

## Original GPU protocol

The [completed GPU pilot](GPU_PILOT.md) documents the tested environment, results and reproduction steps. The original plan below predates the run.

Use a fresh CUDA PyTorch environment with BF16 support. The following proposed dependency ranges still need GPU validation.

```sh
python -m pip install -r requirements.txt 'transformers>=4.53,<5' 'peft>=0.16,<0.19' 'bitsandbytes>=0.46,<0.50' 'accelerate>=1.7,<2'
python qwen_pilot.py 14 --train 2 --test 2
python qwen_pilot.py 4 --train 2 --test 2
```

Check memory, time and the remaining budget after the smoke test. Copy generated outputs before repeating a run. For the main pilot run each command separately, checking charges between stages.

```sh
python qwen_pilot.py 14
python qwen_pilot.py 4
python qwen_pilot.py 1.7
```

Use the same GPU and batch size. Each process loads one NF4 model. Score only the next-token logits for A–G with thinking disabled. The 14B teacher generates hard decisions for 700 training notes. Student baselines and one-epoch rank-8 QLoRA students share the same 224 familiar and 224 unseen notes, 32 per class per split. These balanced results need separate CPU comparisons before drawing cross-model conclusions. Report macro F1, reversal and mismatch recall, peak allocated memory, p95 batch latency and throughput. Forced choice omits invalid free-form outputs and does not measure vLLM service latency.

Record actual compute, disk and transfer costs separately from training and inference timings. Cost per 1,000 classifications equals 1,000 times inference charges divided by scored cases. No rental or automatic spending occurs in these scripts. Export artifacts before destroying the pilot instance. A larger study should use independent human-authored cases, additional phrase families, repeated seeds and a gold-label student control.

[Qwen3-14B model card](https://huggingface.co/Qwen/Qwen3-14B) · [PEFT quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization)
