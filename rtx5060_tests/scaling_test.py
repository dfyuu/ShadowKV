"""
ShadowKV scaling 测试 v2：扫 ctx，对比 full vs shadowkv 的 VRAM + prefill + decode throughput。

注意事项：
- ShadowKV 稀疏路径要求 prefill > 4096 token（base.py:157 硬编码 q_len > 4*1024）。
  ctx <= 4096 的 shadowkv 格跳过，仅测 full。
- 用 generate(benchmark=True) 自带的 decode-only 计时（stdout 捕获），
  避免外部 prefill + 内部 prefill 的双重 counting。
- RTX 5060 Laptop 8GB 上限：ctx=16K 是较安全上限。
"""
import gc
import io
import os
import re
import sys
import time
import json
import contextlib

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root (parent of rtx5060_tests/)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from models.qwen import Qwen2  # noqa: E402

MODEL = "Qwen/Qwen1.5-0.5B-Chat"
GEN_LEN = 32
SPARSE_BUDGET = 256
RANK = 160
CHUNK = 8

CTX_LIST = [2048, 4096, 6144, 8192, 16384]

BENCH_RE = re.compile(r"Generate\s+(\d+)\s+tokens\s+in\s+([\d.]+)s,\s+([\d.]+)\s+tokens/s")


def make_prompt(tokenizer, n_tokens: int) -> torch.Tensor:
    base = (
        "The quick brown fox jumps over the lazy dog. "
        "In a hole in the ground there lived a hobbit. "
        "It is a truth universally acknowledged that a single man "
        "in possession of a good fortune must be in want of a wife. "
    ) * 16384
    ids = tokenizer(base, return_tensors="pt").input_ids
    assert ids.size(1) >= n_tokens, f"filler too short: {ids.size(1)} < {n_tokens}"
    return ids[:, :n_tokens].contiguous()


def should_skip(ctx: int, mode: str) -> str | None:
    if mode == "shadowkv" and ctx <= 4096:
        return f"ctx={ctx} <= 4096 threshold; ShadowKV sparse path not triggered"
    return None


def run_one(ctx_len: int, attn_mode: str) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    gc.collect()

    llm = Qwen2(
        model_name=MODEL,
        batch_size=1,
        max_length=ctx_len + GEN_LEN + 16,
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_mode=attn_mode,
        sparse_budget=SPARSE_BUDGET,
        rank=RANK,
        chunk_size=CHUNK,
    )

    input_ids = make_prompt(llm.tokenizer, ctx_len).to(llm.device)

    # 单次 generate(benchmark=True)：外部测 total，内部打印的是 decode-only。
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = llm.generate(input_ids, gen_len=GEN_LEN, temperature=0.0,
                           verbose=False, benchmark=True)
    torch.cuda.synchronize()
    t_total = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1024 ** 3

    m = BENCH_RE.search(buf.getvalue())
    if m:
        n_gen = int(m.group(1))
        t_decode = float(m.group(2))
        decode_tok_s = float(m.group(3))
    else:
        n_gen = GEN_LEN
        t_decode = float("nan")
        decode_tok_s = float("nan")

    t_prefill = max(t_total - t_decode, 0.0) if t_decode == t_decode else float("nan")

    result = {
        "ctx": ctx_len,
        "mode": attn_mode,
        "n_gen": n_gen,
        "t_total_s": round(t_total, 3),
        "t_prefill_s": round(t_prefill, 3) if t_prefill == t_prefill else None,
        "t_decode_s": round(t_decode, 3) if t_decode == t_decode else None,
        "decode_tok_s": round(decode_tok_s, 2) if decode_tok_s == decode_tok_s else None,
        "peak_vram_gb": round(peak_gb, 3),
        "output_head": out[0][:80],
    }

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return result


def main():
    print(f"Device: {torch.cuda.get_device_name(0)} CC={torch.cuda.get_device_capability(0)}")
    print(f"Model : {MODEL}")
    print(f"Budget: sparse={SPARSE_BUDGET} rank={RANK} chunk={CHUNK} gen_len={GEN_LEN}")
    print("=" * 80)

    results = []
    for ctx in CTX_LIST:
        for mode in ["full", "shadowkv"]:
            skip = should_skip(ctx, mode)
            if skip:
                print(f"\n>>> ctx={ctx:>5}  mode={mode}  [SKIP] {skip}")
                results.append({"ctx": ctx, "mode": mode, "skip": skip})
                continue
            print(f"\n>>> ctx={ctx:>5}  mode={mode}")
            try:
                r = run_one(ctx, mode)
                print(f"    prefill={r['t_prefill_s']}s  decode={r['decode_tok_s']} tok/s  "
                      f"peakVRAM={r['peak_vram_gb']}GB  out={r['output_head']!r}")
                results.append(r)
            except torch.cuda.OutOfMemoryError as e:
                print(f"    [OOM] {e}")
                results.append({"ctx": ctx, "mode": mode, "error": "OOM"})
            except Exception as e:
                print(f"    [ERROR] {type(e).__name__}: {e}")
                results.append({"ctx": ctx, "mode": mode, "error": f"{type(e).__name__}: {e}"})

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"{'ctx':>6} {'mode':>10} {'prefill_s':>10} {'decode_tok/s':>14} {'peak_VRAM_GB':>13}  notes")
    for r in results:
        if "skip" in r:
            print(f"{r['ctx']:>6} {r['mode']:>10} {'---':>10} {'---':>14} {'---':>13}  SKIP")
        elif "error" in r:
            print(f"{r['ctx']:>6} {r['mode']:>10} {'---':>10} {'---':>14} {'---':>13}  {r['error']}")
        else:
            print(f"{r['ctx']:>6} {r['mode']:>10} {r['t_prefill_s']:>10} {r['decode_tok_s']:>14} {r['peak_vram_gb']:>13}")

    with open("/tmp/shadowkv_scaling.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to /tmp/shadowkv_scaling.json")


if __name__ == "__main__":
    main()
