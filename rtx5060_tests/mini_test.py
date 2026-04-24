"""
ShadowKV minimal test on RTX 5060 Laptop (8GB VRAM, Blackwell sm_120).

Goal: exercise both attn_mode='full' and attn_mode='shadowkv' on a tiny model
      with ~4.5K context, no dataset dependency.

Prereqs (see /home/roys/.claude/plans/transient-chasing-dream.md):
  - TORCH_CUDA_ARCH_LIST=12.0 set when building the shadowkv CUDA extension
  - models/tensor_op.py RMSNorm patched to pure PyTorch
  - models/base.py flash_attn_with_kvcache shimmed to SDPA
"""

import os
import sys
import gc

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root (parent of rtx5060_tests/)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from models.qwen import Qwen2  # noqa: E402


MODEL = "Qwen/Qwen1.5-0.5B-Chat"
CTX_LEN = 4608            # must be > 4096 so layer_compute takes the ShadowKV prefill path
GEN_LEN = 32
SPARSE_BUDGET = 256       # 256/8 = 32 chunks; well under 'chunks - outlier_chunk'
RANK = 160
CHUNK = 8


def make_prompt(tokenizer, n_tokens: int) -> torch.Tensor:
    base = (
        "The quick brown fox jumps over the lazy dog. "
        "In a hole in the ground there lived a hobbit. "
        "It is a truth universally acknowledged that a single man "
        "in possession of a good fortune must be in want of a wife. "
    ) * 4096
    ids = tokenizer(base, return_tensors="pt").input_ids
    assert ids.size(1) >= n_tokens, f"prompt too short: got {ids.size(1)} tokens"
    return ids[:, :n_tokens].contiguous()


def run(attn_mode: str) -> str:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    llm = Qwen2(
        model_name=MODEL,
        batch_size=1,
        max_length=CTX_LEN + GEN_LEN + 16,
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_mode=attn_mode,
        sparse_budget=SPARSE_BUDGET,
        rank=RANK,
        chunk_size=CHUNK,
    )

    print(llm)
    input_ids = make_prompt(llm.tokenizer, CTX_LEN).to(llm.device)
    print(f"[{attn_mode}] input_ids shape = {tuple(input_ids.shape)}")

    out = llm.generate(input_ids, gen_len=GEN_LEN, temperature=0.0, verbose=False)

    peak_gib = torch.cuda.max_memory_allocated() / 1024 ** 3
    print(f"[{attn_mode}] peak VRAM = {peak_gib:.2f} GiB")
    print(f"[{attn_mode}] output (first 240 chars):\n    {out[0][:240]!r}")
    llm.kv_cache.print_stats()

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return out[0]


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA device not visible to PyTorch"
    print(f"Device: {torch.cuda.get_device_name(0)}  CC={torch.cuda.get_device_capability(0)}")
    print(f"Torch: {torch.__version__}  CUDA: {torch.version.cuda}")
    print("=" * 72)

    full_out = run("full")
    print("=" * 72)
    shadow_out = run("shadowkv")
    print("=" * 72)

    print("\nFirst 120 chars side-by-side:")
    print(f"  [full    ] {full_out[:120]!r}")
    print(f"  [shadowkv] {shadow_out[:120]!r}")
