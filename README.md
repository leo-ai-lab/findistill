# FinDistill

[GPU pilot results](GPU_PILOT.md) • On 224 unfamiliar synthetic notes, Qwen3-4B improved from 0.204 to 0.696 macro F1 after hard-label distillation. The 1.7B student was faster but scored 0.503.

[Payment note pilot](PILOT.md) • 100,000 synthetic cases, paired wording tests and CPU compression results.

How much can a payments classifier shrink before it misses rare exceptions?

## First result

A depth-two decision tree scored 92% accuracy and missed all 75 amount mismatches and all 85 reversals. Always check recall by class before choosing a cheaper model.

| Maximum depth | Accuracy | Macro F1 |
|---|---:|---:|
| 2 | 92% | 0.646 |
| 3 | 97% | 0.904 |
| 4 | 100% | 1.000 |
| 6 | 100% | 1.000 |

These scores measure imitation of a deterministic rule on synthetic inputs. The tree sees every field used by the rule. Perfect replication is possible and provides no estimate of performance on live payments. For these structured inputs, use the rule directly.

## Reproduce on CPU

Use Python 3.11 or 3.12 in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
python research.py
python -m unittest -v
```

The script rebuilds [results.json](results.json) with annual statistics and per-class metrics. No API keys or hosted GPUs are required.

## Observed payment activity

[Federal Reserve Financial Services annual statistics](https://www.frbservices.org/resources/financial-services/wires/volume-value-stats/fedwire-funds-service-annual-statistics/) supplied the annual counts and nominal USD millions in fedwire.csv, transcribed for 2020–2025. Divide annual value in dollars by volume before rounding.

From 2024 to 2025, volume rose 3.516% and total value rose 1.310%. Mean transfer size fell 2.131% to approximately $5.28 million. Aggregates cannot identify exception rates, median transfers or the causes of this change. No Fedwire data enters the classifier.

## Synthetic benchmark design

Generate 8,000 training cases with seed 42 and 2,000 independent draws with seed 43. Inputs are minutes elapsed, posting count, amount disagreement and reversal flag. The rule checks reversal first, then multiple postings, then missing postings with a fictional 60-minute deadline, then amount agreement. Increase the relative sampling weight of zero postings from 15 to 30 while holding the other weights at 80 and 5. All four depths share one evaluation set. Repeated patterns are expected. Treat this as exploratory.

## Next experiment

1. Create synthetic analyst notes with ambiguous wording and an explicit insufficient-evidence class. Hold out whole wording families and payment IDs. Have reviewers label a frozen test set independently.
2. Compare a text-based linear baseline, Qwen3-14B teacher, unmodified Qwen3-4B and a 4B student trained on teacher outputs. Generate labels only on training cases. Track invalid responses and abstentions.
3. Run inference on the same GPU at fixed concurrency. Log model revisions, prompt, quantization, warm-up, p95 latency, class recall and total billed cost per 1,000 valid responses. Report training cost separately.
4. Evaluate public [CFPB consumer complaints](https://www.consumerfinance.gov/data-research/consumer-complaints/) separately for issue routing. Consumer accounts cannot establish settlement ground truth. Keep raw narratives and credentials out of Git.

No LLM training, external inference or GPU rental has been performed.
