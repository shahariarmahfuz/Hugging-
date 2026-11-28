#!/usr/bin/env bash
set -euo pipefail

echo "=== System & GPU Check ==="
nvidia-smi || true
free -h
df -h .

echo ""
echo "=== Installing Unsloth, bitsandbytes, and TRL (keeping preinstalled torch & transformers) ==="
python3 -m pip install -q --no-cache-dir unsloth bitsandbytes trl

echo ""
echo "=== Verifying CUDA, Unsloth & Qwen3.5 Readiness ==="
python3 -c '
import torch, unsloth, transformers, trl, bitsandbytes
from unsloth import FastLanguageModel, is_bfloat16_supported
print("PyTorch:", torch.__version__, "CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print(
        "GPU:", torch.cuda.get_device_name(0),
        "VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        "Compute Cap:", torch.cuda.get_device_capability(0),
    )
print(
    "Unsloth:", getattr(unsloth, "__version__", "ok"),
    "Transformers:", transformers.__version__,
    "TRL:", trl.__version__,
    "bitsandbytes:", bitsandbytes.__version__,
    "BF16 supported:", is_bfloat16_supported(),
)
'
echo "=== Colab setup complete ==="
