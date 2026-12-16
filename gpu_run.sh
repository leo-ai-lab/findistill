#!/usr/bin/env bash
# Run from the repository root inside an isolated CUDA 12.8 / PyTorch 2.8 environment.
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1
unset BNB_CUDA_VERSION
python -c 'import torch,bitsandbytes as b; print(torch.__version__,torch.version.cuda,b.__version__); b.functional.quantize_4bit(torch.ones(128,device="cuda",dtype=torch.bfloat16),quant_type="nf4")'
python -m unittest
if [[ -e generated/teacher-2.json || -e generated/teacher-100.json ]]; then
    echo "Use a fresh checkout to preserve prior runs." >&2
    exit 1
fi
mkdir -p generated/smoke
python -m pip freeze > generated/packages.txt
for size in 14 4 1.7; do
    date -u
    python qwen_pilot.py "$size" --train 2 --test 2
    mv generated/"${size}B-"* generated/smoke/
    python qwen_pilot.py "$size"
done
date -u
