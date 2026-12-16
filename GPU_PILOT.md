# FinDistill GPU pilot • 16 December 2026

Can a small student preserve payment exception recall when the wording changes?

**Advance the distilled 4B model to independent testing.** It classified 167 of 224 unfamiliar notes correctly, up from 72 before training. The teacher got 113 correct. The distilled 1.7B model got 125 correct at 1.87 times the 4B student's throughput. On familiar wording the smaller student led by seven correct decisions. The ranking depends on the evaluation set.

The 4B student processed 2.12 times as many unfamiliar notes per second as the teacher on one RTX 3090. At the same hourly rate that implies roughly 53% lower warm compute cost per classification, short of the proposed 70–90% reduction. The 1.7B student reached about 75% lower cost, with weaker performance on unfamiliar wording.

Both trained students caught every reversal and amount mismatch in this small unfamiliar split. That says nothing about false positives. The 4B student still missed eight amount mismatches on familiar wording. The next experiment should compare teacher targets with direct supervision on the same 700 notes, repeat across seeds, and measure precision and recall on independently authored notes before considering deployment.

## Balanced evaluation

Every model saw the same 224 familiar and 224 unfamiliar examples, with 32 cases per class in each split. The last three columns refer to unfamiliar wording. Counts use the original synthetic labels.

| Model | Familiar macro F1 | Unfamiliar macro F1 | Correct / 224 | Reversals / 32 | Amount mismatches / 32 |
|---|---:|---:|---:|---:|---:|
| CPU word | 1.000 | 0.386 | 115 | 0 | 0 |
| CPU character | 1.000 | 0.365 | 100 | 0 | 0 |
| 14B-base | 0.635 | 0.426 | 113 | 19 | 1 |
| 4B-base | 0.178 | 0.204 | 72 | 0 | 0 |
| 4B-distilled | 0.635 | 0.696 | 167 | 32 | 32 |
| 1.7B-base | 0.055 | 0.060 | 34 | 0 | 0 |
| 1.7B-distilled | 0.668 | 0.503 | 125 | 32 | 32 |

## Inference measurements

Unfamiliar split, batch size four, one warm-up batch before evaluating both splits. Peak PyTorch allocation covers both evaluation splits and excludes training.

| Model | Cases/s | Batch p95 ms | Peak GiB | Estimated USD/1,000 |
|---|---:|---:|---:|---:|
| 14B-base | 13.42 | 306.2 | 9.49 | 0.007181 |
| 4B-base | 42.24 | 96.3 | 2.56 | 0.002282 |
| 4B-distilled | 28.44 | 142.7 | 3.56 | 0.003389 |
| 1.7B-base | 84.21 | 49.0 | 1.30 | 0.001145 |
| 1.7B-distilled | 53.20 | 78.3 | 2.04 | 0.001812 |

The estimate divides the observed $0.347 hourly rate by sustained cases per hour and multiplies by 1,000. It excludes cold starts, training, transfer, idle time and serving overhead. A single warm batch experiment does not establish production cost or an SLA.

## Protocol and limits

The CPU baselines fit 70,000 gold labels. The GPU students trained on 700 hard decisions by Qwen3-14B, 100 cases sampled per gold class, one epoch of rank-8 QLoRA at 0.0001. All Qwen models used NF4 weights with BF16 compute and a forced choice among seven letters. This measures next-token ranking. It cannot measure free-form invalid output, refusal or chat quality. The teacher and students use the same prompt. The two splits contain different cases, so the GPU comparison is unpaired.

Synthetic phrases repeat. Only two held-out expressions per event family and a single training seed were tested. One additional correct prediction moves class recall by 3.125 percentage points. No transaction-level Fedwire data or real customer records were used. Compare students with their own baselines. The CPU and GPU training budgets differ.

## Reproduction

Use a fresh Python 3.12 environment on a CUDA-capable Linux host. The original source was [0743094](https://github.com/leo-ai-lab/findistill/tree/0743094b779facc58140ec40b0f1ced193ab6f31). The provided shell script repeats the sequence and also saves smoke outputs and dependency versions. The model revisions are recorded in [gpu_metrics.json](gpu_metrics.json). The updated pilot pins those revisions for future runs. This reproduction wrapper and revision pin were checked locally after the original GPU run.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt 'transformers>=4.53,<5' 'peft>=0.16,<0.19' bitsandbytes==0.49.0 'accelerate>=1.7,<2'
python matched_cpu.py
bash gpu_run.sh
```

The [matched CPU report](matched_cpu.json) uses the same deterministic sampler. GPU aggregates are transcribed programmatically from the run log with five decimal places of precision. The original smoke samples may overlap the main experiment and are excluded from all reported totals.

## Artifact availability

The notebook gateway returned HTTP 504. The exported aggregates come from the run log. Adapter weights and individual predictions were not exported before the rental was destroyed. Rerun the script to create new adapters. No operational logs, credentials or customer records are included.
