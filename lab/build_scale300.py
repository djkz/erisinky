#!/usr/bin/env python3
"""Build a strictly disjoint 300-prompt broad replay set for scaled Exp 1 DSpark fine-tuning.

Composition (300 prompts, 0 overlap with broad_holdout.txt / math_mix25 / aime25):
  - 80 Code (26 lcb_mix30 + 34 humanevalplus + 20 livebench_coding_128)
  - 80 Math (math_train_pool stratified L1..L5)
  - 48 Sheriff / Council (unique tasks from grpo_council_spec.jsonl + targeted code-audit tasks)
  - 62 Repo Domain (real Rust/Metal/docs excerpts from erisinky + inkarus)
  - 30 General / Prose / SQL / Multi-fact Recall (disjoint from broad_holdout lines 10..11)
"""
import glob
import json
import os
import random
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = "/Users/tima/erisinky/experiments/erisinky-turbo-varloop/benchmarks"
COUNCIL_PATH = "/Users/tima/erisinky/experiments/erisinky-turbo-varloop/runs/council_spec/grpo_council_spec.jsonl"
BENCH_TXT = "/Users/tima/erisinky/bench_prompts.txt"
OUT_DIR = os.path.join(ROOT, "lab")


def one_line(s: str, max_chars: int = 2600) -> str:
    s = " ".join(s.strip().split())
    return s[:max_chars] if len(s) > max_chars else s


def extract_user_msg(prompt_full: str) -> str:
    m = re.search(r"<\|message_user\|><\|content_text\|>(.*?)<\|end_message\|>", prompt_full, re.S)
    if m:
        return m.group(1).strip()
    return re.sub(r"<\|[^|]+\|>", " ", prompt_full).strip()


def build_repo_prompts(target_n: int, rng: random.Random) -> list[str]:
    files = []
    for pat in [
        "/Users/tima/erisinky/src/*.rs",
        "/Users/tima/erisinky/src/*.metal",
        "/Users/tima/inkarus/crates/*/src/*.rs",
        "/Users/tima/inkarus/src/*.rs",
        "/Users/tima/inkarus/docs/*.md",
    ]:
        files.extend(sorted(glob.glob(pat)))
    files = [f for f in files if os.path.isfile(f) and os.path.getsize(f) > 1500]
    rng.shuffle(files)

    tasks = [
        "Audit this excerpt from `{rel}` for subtle edge cases, integer overflow, bounds bugs, or stale-state invariants. List concrete findings with line-level reasoning:",
        "Explain the data layout, memory access pattern, and key invariants in this excerpt from `{rel}`, then suggest two focused unit tests that would catch regressions:",
        "Review this code from `{rel}` as a strict Sheriff reviewer: identify any hidden assumptions, error-handling gaps, or concurrency/synchronization risks:",
        "Write a concise architectural summary and a clean Rust/Python test harness covering the main branch conditions in this excerpt from `{rel}`:",
    ]
    out = []
    idx = 0
    while len(out) < target_n and files:
        f = files[idx % len(files)]
        idx += 1
        try:
            lines = open(f, errors="ignore").readlines()
        except Exception:
            continue
        if len(lines) < 25:
            continue
        start = rng.randint(0, max(0, len(lines) - 45))
        chunk = "".join(lines[start : start + 42])
        rel = f.replace("/Users/tima/", "")
        tmpl = tasks[len(out) % len(tasks)]
        prompt = f"{tmpl.format(rel=rel)}\n\n```\n{chunk}\n```"
        out.append(one_line(prompt, max_chars=2400))
    return out


EXTRA_GENERAL = [
    "Explain the difference between TCP congestion control algorithms CUBIC and BBR in clear engineering terms, including when each performs better on high-BDP links with mild packet loss.",
    "Compare MVCC snapshot isolation versus serializable snapshot isolation (SSI) in PostgreSQL. Give one concrete write-skew anomaly example that breaks SI and show how SSI detects it.",
    "Write a concise post-mortem template and fill it out for a fictional 18-minute production outage caused by a missing connection-pool timeout during a DNS failover.",
    "Explain how a Bloom filter works, derive the approximate false-positive probability formula, and calculate how many bits and hash functions are needed for 1 million keys at 1% false-positive rate.",
    "Summarize the key differences between Apple Silicon unified memory architecture and discrete PCIe GPU VRAM for LLM prefill versus token-by-token decode workloads.",
    "Translate this technical release note into Spanish and Japanese with crisp developer tone: 'Version 2.4 reduces cold-start latency by 38% via lazy index loading and fixes a rare deadlock during concurrent cache eviction.'",
    "You are given two short facts from separate notes: (Note 1) The `prod-eu` cluster upgraded its kernel to 6.12 on Tuesday and switched the default I/O scheduler to `none`. (Note 2) Jobs using direct-IO `io_uring` on kernel 6.12 trigger a known retry storm unless `SQPOLL` is disabled. A user asks why `prod-eu` started seeing retry storms Wednesday morning. Synthesize both facts clearly with citations.",
    "Explain how Raft leader election prevents split-brain networks during a symmetric network partition, walking through term numbers, majority quorums, and log-completeness checks.",
    "Write a clear guide explaining when to use `std::sync::RwLock`, `parking_lot::Mutex`, lock-free atomics, or message-passing channels in Rust services.",
    "Contrast cosine annealing with warmup, linear decay, and WSD (warmup-stable-decay) learning-rate schedules for fine-tuning small neural models on limited tokens.",
    "Explain how UTF-8 variable-length encoding preserves ASCII compatibility and self-synchronization, and trace the exact bit pattern for a 3-byte code point like U+20AC.",
    "Write a short, vivid two-paragraph scene set in a mountain train station at midnight during a snowstorm, using concrete sensory detail and avoiding cliches.",
    "Explain why B-tree write amplification happens on SSDs and how LSM-trees trade read amplification and compaction overhead for sequential write throughput.",
    "Given two log excerpts: (Log A, 14:02) 'Feature flag `fast_verify_v2` enabled for 100% of traffic.' (Log B, 14:09) 'Alert: p99 latency jumped 2.4x; stack trace points to fallback mutex in `verify_v2`.' Write a crisp 4-bullet incident triage note connecting both logs and proposing the immediate mitigation.",
    "Explain the mechanics of speculative decoding (draft-then-verify with rejection sampling) and prove intuitively why the output distribution stays mathematically identical to the target model.",
    "Compare SQLite WAL mode versus rollback journal mode: explain reader/writer concurrency, checkpointing, and the exact conditions under which a WAL file can grow unbounded.",
    "Write a concise troubleshooting checklist for diagnosing high memory bandwidth saturation versus compute saturation in GPU kernels.",
    "Summarize three classic causes of catastrophic forgetting during continual fine-tuning of language models and three practical mitigations (replay, KL anchoring, adapter isolation).",
    "Explain the difference between symmetric and asymmetric block quantization (e.g., Q8_0 vs Q4_K) and why outliers hurt per-tensor quantization more than per-32-element group quantization.",
    "Write a clear explanation of how SSH agent forwarding works, why it can be risky on untrusted jump hosts, and why `ProxyJump` (`-J`) is safer.",
    "Compare `mmap`-backed weight loading versus explicit `read()` into heap buffers on macOS for multi-gigabyte model files, covering page faults, warm-up touches, and unified memory.",
    "Explain how rotary position embeddings (RoPE) encode relative distance versus NoPE (no positional embeddings) with learned relative attention bias, and why NoPE simplifies stitching pre-computed KV blocks.",
    "Write a short executive summary comparing three caching strategies (write-through, write-back, and write-around) with one concrete workload example for each.",
    "Given two separate notes: (Note A) 'The nightly backup script runs at 02:00 UTC and locks the `events` table for 12 minutes.' (Note B) 'The billing reconciler times out if any query waits longer than 300 seconds; it was moved from 04:00 UTC to 02:05 UTC last Friday.' Explain why billing started failing every morning since Saturday.",
]


def main():
    rng = random.Random(20261207)
    holdout_set = {one_line(x) for x in open(os.path.join(OUT_DIR, "broad_holdout.txt")) if x.strip()}
    hold_lcb_ids = {"lcb_E1_3753", "lcb_E5_abc400_b", "lcb_M1_3779", "lcb_M5_arc194_a"}
    m25 = json.load(open(os.path.join(BENCH_DIR, "math_mix25.json")))
    m25_uids = {r.get("unique_id") for r in m25}

    # 1. Code (80): 26 lcb30 + 34 humanevalplus + 20 livebench_coding_128
    lcb30 = json.load(open(os.path.join(BENCH_DIR, "lcb_mix30.json")))
    code_lcb = []
    for r in lcb30:
        if r["id"] not in hold_lcb_ids:
            p = f"Solve this competitive programming problem in Python 3. Return a clean, complete solution.\n\nTitle: {r['title']}\n\n{r['question_content']}"
            if r.get("starter_code"):
                p += f"\n\nStarter code:\n```python\n{r['starter_code']}\n```"
            code_lcb.append(one_line(p))

    he = json.load(open(os.path.join(BENCH_DIR, "humanevalplus.json")))
    rng.shuffle(he)
    code_he = [
        one_line(f"Complete the following Python function cleanly and handle all edge cases:\n\n```python\n{r['prompt']}\n```")
        for r in he[:34]
    ]

    lb = json.load(open(os.path.join(BENCH_DIR, "livebench_coding_128.json")))
    rng.shuffle(lb)
    code_lb = [one_line(r["prompt"]) for r in lb[:20]]
    code_all = code_lcb[:26] + code_he + code_lb
    assert len(code_all) == 80, len(code_all)

    # 2. Math (80): stratified from math_train_pool (disjoint from math_mix25)
    mtrain = json.load(open(os.path.join(BENCH_DIR, "math_train_pool.json")))
    by_lvl = {lvl: [] for lvl in (1, 2, 3, 4, 5)}
    for r in mtrain:
        if r.get("unique_id") not in m25_uids and r.get("level") in by_lvl:
            by_lvl[r["level"]].append(r)
    for lvl in by_lvl:
        rng.shuffle(by_lvl[lvl])
    math_all = []
    for lvl, cnt in [(1, 10), (2, 14), (3, 20), (4, 20), (5, 16)]:
        for r in by_lvl[lvl][:cnt]:
            math_all.append(one_line(f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{r['problem']}"))
    assert len(math_all) == 80, len(math_all)

    # 3. Sheriff / Council (48): unique prompts from grpo_council_spec.jsonl (plus variants if <48 unique)
    seen_cs = set()
    sheriff_all = []
    for line in open(COUNCIL_PATH):
        r = json.loads(line)
        tid = r.get("task_id", "")
        if tid in seen_cs:
            continue
        seen_cs.add(tid)
        u = extract_user_msg(r.get("prompt_full", ""))
        if len(u) > 40:
            sheriff_all.append(one_line(u, max_chars=2400))
    rng.shuffle(sheriff_all)
    # If fewer than 48 unique council prompts, top up from remaining council rows with distinct prompts or repo audits
    sheriff_all = sheriff_all[:48]
    need_repo = 62 + (48 - len(sheriff_all))

    # 4. Repo Domain (62 + any sheriff shortfall)
    repo_all = build_repo_prompts(need_repo, rng)

    # 5. General / Prose / SQL / Multi-fact Recall (30)
    bench_lines = [one_line(x) for x in open(BENCH_TXT) if x.strip()][:6]
    gen_all = bench_lines + [one_line(x) for x in EXTRA_GENERAL[:24]]
    assert len(gen_all) == 30, len(gen_all)

    all_prompts = code_all + math_all + sheriff_all + repo_all + gen_all
    # Deduplicate and strictly exclude holdout
    final = []
    seen = set(holdout_set)
    for p in all_prompts:
        if p and p not in seen:
            seen.add(p)
            final.append(p)
    rng.shuffle(final)
    final = final[:300]
    assert len(final) == 300, f"Only got {len(final)} unique prompts!"
    assert set(final).isdisjoint(holdout_set), "Leak into broad_holdout!"

    out_all = os.path.join(OUT_DIR, "scale300_train.txt")
    with open(out_all, "w") as f:
        for p in final:
            f.write(p + "\n")

    # Also write 6 batches of 50 for pipelined harvest + upload
    batch_dir = os.path.join(OUT_DIR, "results/scale300_batches")
    os.makedirs(batch_dir, exist_ok=True)
    for bi in range(6):
        with open(os.path.join(batch_dir, f"batch_{bi}.txt"), "w") as f:
            for p in final[bi * 50 : (bi + 1) * 50]:
                f.write(p + "\n")

    print(
        f"Wrote {len(final)} unique train prompts (code={len(code_all)}, math={len(math_all)}, "
        f"sheriff={len(sheriff_all)}, repo={len(repo_all)}, gen={len(gen_all)}; 0 holdout overlap) -> {out_all}"
    )


if __name__ == "__main__":
    main()
