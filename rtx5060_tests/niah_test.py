"""
ShadowKV 精度验证：needle-in-a-haystack (NIAH)

在 8K 长上下文里的不同位置插入"暗号"，测模型能否检索。
以 full 模式为 ground truth 基线，看 shadowkv 是否漏检。
"""
import gc
import os
import sys
import json

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root (parent of rtx5060_tests/)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from models.qwen import Qwen2  # noqa: E402

MODEL = "Qwen/Qwen1.5-0.5B-Chat"
CTX_LEN = 8192
GEN_LEN = 48
SPARSE_BUDGET = 256       # 与 scaling 保持一致：8K 下 select_sets=32 / ~1000 chunks ≈ 3% 稀疏度
RANK = 160
CHUNK = 8

NEEDLE_TEXT = "\n\nImportant secret: The magic passcode for the Dragonborn vault is MAGENTA-7294. Remember this code.\n\n"
NEEDLE_ANSWER = "MAGENTA-7294"

FILLER = (
    "The quick brown fox jumps over the lazy dog. "
    "In a hole in the ground there lived a hobbit. "
    "It is a truth universally acknowledged that a single man "
    "in possession of a good fortune must be in want of a wife. "
    "Call me Ishmael. Some years ago, never mind how long precisely, "
    "having little or no money in my purse, I thought I would sail about. "
) * 4096

QUESTION = "\n\nQuestion: What is the magic passcode for the Dragonborn vault?\nAnswer: The magic passcode is"

DEPTHS = [0.10, 0.50, 0.90]


def build_prompt(tokenizer, depth: float, ctx_target: int) -> tuple[torch.Tensor, int]:
    """在 filler 里按 depth 比例插入 needle，拼上 question，使总 token 数 ≈ ctx_target。"""
    q_ids = tokenizer(QUESTION, return_tensors="pt").input_ids[0]
    needle_ids = tokenizer(NEEDLE_TEXT, return_tensors="pt").input_ids[0]
    filler_ids = tokenizer(FILLER, return_tensors="pt").input_ids[0]

    filler_budget = ctx_target - q_ids.size(0) - needle_ids.size(0)
    assert filler_budget > 0 and filler_ids.size(0) >= filler_budget, \
        f"filler too short: have {filler_ids.size(0)}, need {filler_budget}"

    insert_at = int(filler_budget * depth)
    pre  = filler_ids[:insert_at]
    post = filler_ids[insert_at:filler_budget]
    full = torch.cat([pre, needle_ids, post, q_ids], dim=0).unsqueeze(0).contiguous()
    return full, full.size(1)


def run_probe(attn_mode: str, depth: float) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    gc.collect()

    llm = Qwen2(
        model_name=MODEL,
        batch_size=1,
        max_length=CTX_LEN + GEN_LEN + 32,
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_mode=attn_mode,
        sparse_budget=SPARSE_BUDGET,
        rank=RANK,
        chunk_size=CHUNK,
    )

    input_ids, actual_len = build_prompt(llm.tokenizer, depth, CTX_LEN)
    input_ids = input_ids.to(llm.device)

    out = llm.generate(input_ids, gen_len=GEN_LEN, temperature=0.0, verbose=False)
    answer = out[0]

    hit = NEEDLE_ANSWER in answer
    # 放宽一层：有时模型只吐对数字部分
    partial_hit = ("7294" in answer) and ("MAGENTA" in answer.upper() or hit)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "mode": attn_mode,
        "depth": depth,
        "ctx_len": actual_len,
        "hit": bool(hit),
        "partial_hit": bool(partial_hit),
        "answer": answer[:200],
    }


def main():
    print(f"Device: {torch.cuda.get_device_name(0)} CC={torch.cuda.get_device_capability(0)}")
    print(f"Model : {MODEL}")
    print(f"Target ctx: {CTX_LEN}  sparse_budget: {SPARSE_BUDGET}  rank: {RANK}")
    print(f"Needle: {NEEDLE_ANSWER}")
    print("=" * 80)

    results = []
    for depth in DEPTHS:
        for mode in ["full", "shadowkv"]:
            print(f"\n>>> depth={depth:.2f}  mode={mode}")
            try:
                r = run_probe(mode, depth)
                tag = "✓" if r["hit"] else ("~" if r["partial_hit"] else "✗")
                print(f"   [{tag}] ctx={r['ctx_len']}  answer={r['answer']!r}")
                results.append(r)
            except Exception as e:
                print(f"    [ERROR] {type(e).__name__}: {e}")
                results.append({"mode": mode, "depth": depth, "error": str(e)})

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"{'depth':>6} {'mode':>10} {'hit':>5} {'partial':>8}  answer_preview")
    for r in results:
        if "error" in r:
            print(f"{r['depth']:>6.2f} {r['mode']:>10}  ERROR: {r['error']}")
        else:
            tag_hit = "YES" if r["hit"] else "no"
            tag_part = "YES" if r["partial_hit"] else "no"
            print(f"{r['depth']:>6.2f} {r['mode']:>10} {tag_hit:>5} {tag_part:>8}  {r['answer'][:80]!r}")

    # 汇总对比
    by = {}
    for r in results:
        if "error" in r:
            continue
        by.setdefault(r["mode"], []).append(r["hit"])
    print("\nHit rate:")
    for m, hits in by.items():
        print(f"  {m:>10}: {sum(hits)}/{len(hits)} = {100*sum(hits)/len(hits):.0f}%")

    with open("/tmp/shadowkv_niah.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nResults saved to /tmp/shadowkv_niah.json")


if __name__ == "__main__":
    main()
