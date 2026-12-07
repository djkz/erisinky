#!/usr/bin/env python3
"""Build a strictly disjoint 48-Train / 12-Holdout broad replay set for Exp 1 (DSpark fine-tune).

Train (48):
  - 16 Code (lcb_mix30, disjoint from holdout)
  - 16 Math (math_train_pool, disjoint from math_mix25)
  - 10 Domain (Rust, Metal/GPU, systems, agentic tool-call JSON)
  -  6 General (bench_prompts.txt lines 0..5: Python, word problem, prose, SQL, Rust, history)

Holdout (12):
  -  4 Code (lcb_mix30: 2 easy + 2 medium, disjoint from train)
  -  4 Math (math_mix25: L2, L3, L4, L5)
  -  2 Domain (Rust SwaRing + MoE/B-tree systems)
  -  2 General (bench_prompts.txt lines 6..7: Kyoto travel + FR/DE translation)
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = "/Users/tima/erisinky/experiments/erisinky-turbo-varloop/benchmarks"
BENCH_TXT = "/Users/tima/erisinky/bench_prompts.txt"
OUT_DIR = os.path.join(ROOT, "lab")


def one_line(s: str) -> str:
    return " ".join(s.strip().split())


def fmt_lcb(item: dict) -> str:
    p = f"Solve this competitive programming problem in Python 3. Return a clean, complete solution.\n\nTitle: {item['title']}\n\n{item['question_content']}"
    if item.get("starter_code"):
        p += f"\n\nStarter code:\n```python\n{item['starter_code']}\n```"
    return one_line(p)


def fmt_math(item: dict) -> str:
    return one_line(
        f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{item['problem']}"
    )


DOMAIN_TRAIN = [
    "Write a Rust function `pub fn parse_duration(s: &str) -> Result<std::time::Duration, String>` that parses compound durations like '1h30m', '45s', '2m5s', '500ms', rejects empty strings, duplicate or out-of-order units, negative numbers, overflow, and trailing garbage, with a `#[cfg(test)]` module of 6 unit tests.",
    "An Apple Silicon GPU has 546 GB/s unified memory bandwidth and 48 MB L2 cache. A 24-layer looped MoE runs 6 prelude layers, 4 passes over 12 loop layers, and 6 coda layers (60 layer visits). Each layer has 30.1 MB dense weights and 128 experts of 5.81 MB; a 5-token verify step touches 23 unique experts per layer plus 492 MB lm_head and 0.88 GB KV cache. Compute exact GB/step, max steps/sec at 80% bus efficiency, and tok/s at 3.8 accepted tokens/step.",
    "Write a Rust zero-copy binary parser for a tiny safetensors header: read a little-endian u64 header length, parse JSON tensor entries (name, dtype, shape, data_offsets), validate 8-byte alignment and non-overlapping bounds against file_len, and return a HashMap. Include unit tests for valid headers and truncated inputs.",
    "Write a Metal Shading Language compute kernel `k_rmsnorm_f16` that computes RMSNorm over rows of length E=2304 using one 256-thread threadgroup per row (9 elements per thread, simd_sum reduction across 8 simdgroups, eps=1e-6), multiplying by an fp32 weight vector and writing half output. Explain the threadgroup barrier placement.",
    "You are a code-review Sheriff auditing a concurrent write-ahead log (WAL) in Python. A patch adds `append(record)` and `recover()` using a threading.Lock, but exposes records to readers before `fsync()` completes and forgets to check for a torn trailing record on crash recovery. Write a concise review listing the two bugs, minimal reproduction tests, and exact code fixes.",
    "Write a Rust LRU cache `pub struct LruCache<K, V>` with `new(cap)`, `get(&mut self, k: &K) -> Option<&V>`, and `put(&mut self, k: K, v: V)` backed by a `HashMap` and an arena `Vec<Node<K, V>>` doubly-linked list (no `unsafe`, no `Rc<RefCell>`), plus 5 unit tests covering eviction and recency updates.",
    "Generate a sequence of 4 realistic coding-agent JSON tool calls (`read_file`, `grep_search`, `edit_file`, `run_command`) to diagnose and fix an off-by-one bug where a vocabulary slice uses padded size `201024` instead of unpadded `vocab_size_unpadded = 200058` in `train_dspark.py`.",
    "Write a Python script using `torch` and `safetensors` that dequantizes GGUF `Q8_0` blocks (34 bytes per 32-element block: 2-byte fp16 scale `d` + 32 int8 values `qs`) in chunks of 16,384 rows into a `bfloat16` tensor on CUDA, verifying finite values and standard deviation.",
    "Write a Go HTTP middleware `RateLimiter` implementing a per-IP token bucket (`rate` tokens/sec, `burst` max) with background cleanup of stale buckets, clean `sync.Mutex` discipline, and `httptest` unit tests verifying 200 vs 429 responses.",
    "Write a TypeScript module `diffPatch.ts` that parses a unified diff (`---`, `+++`, `@@ -a,b +c,d @@` hunks), applies it cleanly to an input string, rejects fuzzy mismatches with exact line-number diagnostics, and includes 4 test cases.",
]

DOMAIN_HOLDOUT = [
    "Write a zero-dependency Rust struct `pub struct SwaRing<T>` implementing a fixed-capacity sliding-window ring buffer of capacity `cap` (> 0) with `push(&mut self, pos: usize, val: T)`, `get(&self, pos: usize) -> Option<&T>`, `window_range(&self) -> std::ops::Range<usize>`, and `rewind(&mut self, new_len: usize)`. Include a `#[cfg(test)]` module with 6 unit tests covering wrap-around, eviction, and rewind.",
    "Compare two bottlenecks with exact math: (1) On a 546 GB/s GPU running 60 layer visits, compute GB/step and expected aggregate tok/s at 80% bus efficiency for a 4-agent batch sharing 8 pinned experts (46.5 MB/layer + 30.1 MB dense + 492 MB lm_head + 1.0 GB KV) vs an unpinned 4-agent batch touching 29 unique experts/layer; (2) Explain why a SQL composite B-tree index on (repo_id, created_at) serves `WHERE repo_id = 7 AND created_at > '2026-01-01'` cleanly but degrades on `WHERE LOWER(repo_id) = '7'` or `WHERE created_at > '2026-01-01'` alone.",
]


def main():
    lcb30 = json.load(open(os.path.join(BENCH_DIR, "lcb_mix30.json")))
    m25 = json.load(open(os.path.join(BENCH_DIR, "math_mix25.json")))
    mtrain = json.load(open(os.path.join(BENCH_DIR, "math_train_pool.json")))
    bench_lines = [one_line(x) for x in open(BENCH_TXT) if x.strip()]

    # Holdout Code (4): 2 easy + 2 medium
    hold_lcb_ids = {"lcb_E1_3753", "lcb_E5_abc400_b", "lcb_M1_3779", "lcb_M5_arc194_a"}
    lcb_by_id = {r["id"]: r for r in lcb30}
    hold_code = [fmt_lcb(lcb_by_id[i]) for i in ["lcb_E1_3753", "lcb_E5_abc400_b", "lcb_M1_3779", "lcb_M5_arc194_a"]]
    train_code = [fmt_lcb(r) for r in lcb30 if r["id"] not in hold_lcb_ids][:16]

    # Holdout Math (4): L2, L3, L4, L5 from math_mix25
    m25_by_id = {r["id"]: r for r in m25}
    hold_math = [fmt_math(m25_by_id[i]) for i in ["m500_L2_0", "m500_L3_3", "m500_L4_0", "m500_L5_4"]]
    hold_math_uids = {m25_by_id[i]["unique_id"] for i in ["m500_L2_0", "m500_L3_3", "m500_L4_0", "m500_L5_4"]}

    # Train Math (16): stratified across levels 1..5 from math_train_pool
    by_lvl = {lvl: [] for lvl in (1, 2, 3, 4, 5)}
    for r in mtrain:
        if r.get("unique_id") not in hold_math_uids and r.get("level") in by_lvl:
            by_lvl[r["level"]].append(r)
    train_math = []
    # Pick 2xL1, 3xL2, 4xL3, 4xL4, 3xL5 = 16
    for lvl, cnt in [(1, 2), (2, 3), (3, 4), (4, 4), (5, 3)]:
        for r in by_lvl[lvl][:cnt]:
            train_math.append(fmt_math(r))

    # General prose/mixed (bench_prompts.txt): 6 train, 2 holdout
    train_gen = bench_lines[:6]
    hold_gen = bench_lines[6:8]

    train_prompts = train_code + train_math + [one_line(x) for x in DOMAIN_TRAIN] + train_gen
    hold_prompts = hold_code + hold_math + [one_line(x) for x in DOMAIN_HOLDOUT] + hold_gen

    assert len(train_prompts) == 48, f"got {len(train_prompts)}"
    assert len(hold_prompts) == 12, f"got {len(hold_prompts)}"
    assert set(train_prompts).isdisjoint(set(hold_prompts)), "Train/holdout overlap!"

    with open(os.path.join(OUT_DIR, "broad_train.txt"), "w") as f:
        for p in train_prompts:
            f.write(p + "\n")
    with open(os.path.join(OUT_DIR, "broad_holdout.txt"), "w") as f:
        for p in hold_prompts:
            f.write(p + "\n")
    print(f"Wrote {len(train_prompts)} train + {len(hold_prompts)} holdout prompts (0 overlap) to {OUT_DIR}")


if __name__ == "__main__":
    main()
