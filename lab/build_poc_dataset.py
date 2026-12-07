#!/usr/bin/env python3
"""Build the tiny balanced 6-train / 6-holdout POC benchmark suite for exp-lab.

Split:
  Train   (6): 2 Code/SWE (lcb easy+med) + 2 Math (L3+L5) + 2 Domain (Rust + Metal/GPU systems)
  Holdout (6): 2 Code/SWE (lcb easy+med) + 2 Math (L3+L5) + 2 Domain (Rust + GPU/DB systems)
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = "/Users/tima/erisinky/experiments/erisinky-turbo-varloop/benchmarks"
OUT_DIR = os.path.join(ROOT, "lab")


def one_line(s: str) -> str:
    return " ".join(s.strip().split())


def format_lcb(item: dict) -> str:
    prompt = f"Solve this competitive programming problem in Python 3. Return a clean, complete solution.\n\nTitle: {item['title']}\n\n{item['question_content']}"
    if item.get("starter_code"):
        prompt += f"\n\nStarter code:\n```python\n{item['starter_code']}\n```"
    return one_line(prompt)


def format_math(item: dict) -> str:
    return one_line(
        f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{item['problem']}"
    )


DOMAIN_TRAIN = [
    {
        "id": "dom_train_rust_duration",
        "category": "domain",
        "split": "train",
        "difficulty": "medium",
        "prompt": one_line(
            "Write a Rust function `pub fn parse_duration(s: &str) -> Result<std::time::Duration, String>` "
            "that parses compound durations like '1h30m', '45s', '2m5s', '500ms', '1h250ms', rejects empty strings, "
            "duplicate or out-of-order units, negative numbers, overflow, and trailing garbage with clear error messages, "
            "and includes a `#[cfg(test)]` module with 6 unit tests covering valid and invalid edge cases."
        ),
        "check_type": "rust_compile_test",
    },
    {
        "id": "dom_train_metal_roofline",
        "category": "domain",
        "split": "train",
        "difficulty": "medium",
        "prompt": one_line(
            "An Apple Silicon GPU has 546 GB/s unified memory bandwidth and 48 MB L2 cache. A 24-layer looped MoE runs "
            "6 prelude layers, 4 passes over 12 loop layers, and 6 coda layers (60 layer visits total). Each layer has "
            "30.1 MB of dense weights and 128 experts of 5.81 MB each; a 5-token verify step touches 23 unique experts per layer "
            "and reads 492 MB for lm_head plus 0.88 GB of KV cache. Calculate the exact total memory traffic per verify step in GB, "
            "the theoretical max steps/sec at 80% effective bus efficiency, and the effective tok/s if mean accepted tokens per step is 3.8. "
            "Show all intermediate arithmetic clearly."
        ),
        "check_type": "numeric_rubric",
    },
]

DOMAIN_HOLDOUT = [
    {
        "id": "dom_hold_rust_swaring",
        "category": "domain",
        "split": "holdout",
        "difficulty": "medium",
        "prompt": one_line(
            "Write a zero-dependency Rust struct `pub struct SwaRing<T>` implementing a fixed-capacity sliding-window ring buffer "
            "of capacity `cap` (power of two or arbitrary > 0) with methods `push(&mut self, pos: usize, val: T)`, "
            "`get(&self, pos: usize) -> Option<&T>`, `window_range(&self) -> std::ops::Range<usize>`, and `rewind(&mut self, new_len: usize)` "
            "(truncating back to an earlier logical length without losing valid earlier entries still inside the ring). "
            "Include a `#[cfg(test)]` module with 6 unit tests covering wrap-around, eviction, and rewind."
        ),
        "check_type": "rust_compile_test",
    },
    {
        "id": "dom_hold_systems_moe_btree",
        "category": "domain",
        "split": "holdout",
        "difficulty": "medium",
        "prompt": one_line(
            "Compare two bottlenecks in systems engineering with exact math: (1) On a 546 GB/s GPU running 60 layer visits, "
            "explain why a 4-agent batch sharing 8 pinned experts (46.5 MB/layer + 30.1 MB dense + 492 MB lm_head + 1.0 GB KV) "
            "achieves much higher aggregate tok/s than an unpinned 4-agent batch touching 29 unique experts/layer, computing both "
            "GB/step figures and expected aggregate tok/s at 80% bus efficiency; (2) Explain why a SQL composite B-tree index on "
            "(repo_id, created_at) serves `WHERE repo_id = 7 AND created_at > '2026-01-01'` cleanly but degrades on "
            "`WHERE LOWER(repo_id) = '7'` or `WHERE created_at > '2026-01-01'` alone."
        ),
        "check_type": "numeric_rubric",
    },
]


def main():
    lcb = {r["id"]: r for r in json.load(open(os.path.join(BENCH_DIR, "lcb_mix12.json")))}
    m25 = {r["id"]: r for r in json.load(open(os.path.join(BENCH_DIR, "math_mix25.json")))}

    train_items = [
        {
            "id": "lcb_E0_3811",
            "category": "code",
            "split": "train",
            "difficulty": "easy",
            "prompt": format_lcb(lcb["lcb_E0_3811"]),
            "check_type": "lcb",
        },
        {
            "id": "lcb_M0_3737",
            "category": "code",
            "split": "train",
            "difficulty": "medium",
            "prompt": format_lcb(lcb["lcb_M0_3737"]),
            "check_type": "lcb",
        },
        {
            "id": "m500_L3_0",
            "category": "math",
            "split": "train",
            "difficulty": "L3",
            "answer": m25["m500_L3_0"]["answer"],
            "prompt": format_math(m25["m500_L3_0"]),
            "check_type": "math_exact",
        },
        {
            "id": "m500_L5_0",
            "category": "math",
            "split": "train",
            "difficulty": "L5",
            "answer": m25["m500_L5_0"]["answer"],
            "prompt": format_math(m25["m500_L5_0"]),
            "check_type": "math_exact",
        },
        *DOMAIN_TRAIN,
    ]

    holdout_items = [
        {
            "id": "lcb_E1_3753",
            "category": "code",
            "split": "holdout",
            "difficulty": "easy",
            "prompt": format_lcb(lcb["lcb_E1_3753"]),
            "check_type": "lcb",
        },
        {
            "id": "lcb_M1_3779",
            "category": "code",
            "split": "holdout",
            "difficulty": "medium",
            "prompt": format_lcb(lcb["lcb_M1_3779"]),
            "check_type": "lcb",
        },
        {
            "id": "m500_L3_3",
            "category": "math",
            "split": "holdout",
            "difficulty": "L3",
            "answer": m25["m500_L3_3"]["answer"],
            "prompt": format_math(m25["m500_L3_3"]),
            "check_type": "math_exact",
        },
        {
            "id": "m500_L5_4",
            "category": "math",
            "split": "holdout",
            "difficulty": "L5",
            "answer": m25["m500_L5_4"]["answer"],
            "prompt": format_math(m25["m500_L5_4"]),
            "check_type": "math_exact",
        },
        *DOMAIN_HOLDOUT,
    ]

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "poc_bench.json"), "w") as f:
        json.dump({"train": train_items, "holdout": holdout_items}, f, indent=2)
    with open(os.path.join(OUT_DIR, "train_prompts.txt"), "w") as f:
        for it in train_items:
            f.write(it["prompt"] + "\n")
    with open(os.path.join(OUT_DIR, "holdout_prompts.txt"), "w") as f:
        for it in holdout_items:
            f.write(it["prompt"] + "\n")

    print(f"Wrote {len(train_items)} train + {len(holdout_items)} holdout tasks to {OUT_DIR}")


if __name__ == "__main__":
    main()
