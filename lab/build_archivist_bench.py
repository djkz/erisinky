#!/usr/bin/env python3
"""Build a 24-question, 100%-real 2-hop Archivist recall benchmark directly from memory.db.

Each question mounts 5 real episodes from memory.db:
  [Gold_A, Distractor_1, Distractor_2, Distractor_3, Gold_B] (~3K-4.5K tokens total)
placing Gold_A well outside Inkling's 1,024-token SWA window to test real cross-slab 2-hop synthesis.
Each item defines strict regex/token checks for Fact A, Fact B, and the Joined Answer.
"""
import json
import os
import sqlite3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = "/Users/tima/erisinky/memory_lab/data/memory.db"
OUT_PATH = os.path.join(ROOT, "lab/archivist_2hop_bench.json")

DISTRACTOR_POOL = [
    "ep_381", "ep_376", "ep_375", "ep_374", "ep_365", "ep_364",
    "ep_347", "ep_345", "ep_344", "ep_343", "ep_337", "ep_327",
    "ep_325", "ep_314", "ep_307", "ep_295", "ep_290", "ep_221", "ep_208",
]

# 24 authentic 2-hop questions grounded in exact memory.db episodes
SPECS = [
    # --- Arithmetic / Delta Joins (8) ---
    {
        "id": "q01_wal_v4_to_v5_tests",
        "type": "join_math",
        "gold": ["ep_366", "ep_370"],
        "question": "Compare wal-recovery-ordering v4 and v5: v4 scored 0 (failed Isolated Recovery) while v5 passed 93/97 functional tests. How many tests failed in v5, and what extra keys caused v4's Isolated Recovery failure?",
        "check_a": [r"shard", r"etag"],
        "check_b": [r"\b4\b", r"93/97|test_p37"],
        "check_join": [r"shard", r"etag", r"\b4\b"],
    },
    {
        "id": "q02_mvcc_monolithic_vs_atomic",
        "type": "join_math",
        "gold": ["ep_349", "ep_342"],
        "question": "How much faster (in seconds saved) was the atomic 1-file bisect-plan pass on mvcc-lsm-compaction (15/15) compared to the Arm S1 agent run (14/15), and what single test did Arm S1 miss?",
        "check_a": [r"721|847", r"test_flush_storage_budget"],
        "check_b": [r"111\.0|111\b"],
        "check_join": [r"610|736", r"test_flush_storage_budget"],
    },
    {
        "id": "q03_aime_vs_lcb_4l_delta",
        "type": "join_math",
        "gold": ["ep_144", "ep_156"],
        "question": "Under 4L+ws5p+dspark+loopcd:0.25, compare the number of solved problems out of 30 on official AIME 2025 (no-tools) versus lcb_mix30: what is the difference in solved count, and what caused all 4 AIME 2025 misses?",
        "check_a": [r"22/30|22\b"],
        "check_b": [r"26/30|26\b", r"tc=True|context.wall|30\.5K|31\.0K"],
        "check_join": [r"\b4\b", r"tc=True|context.wall|30\.5K|31\.0K"],
    },
    {
        "id": "q04_r4a_vs_r4c_gpqa078",
        "type": "supersede",
        "gold": ["ep_236", "ep_260"],
        "question": "Did gpqa_078 pass on Round 4A s016 or on Round 4C s012, and what token count did Round 4A burn when it failed gpqa_078?",
        "check_a": [r"26,?423", r"FAIL|failed"],
        "check_b": [r"4c|round4c_s012", r"PASS|passed"],
        "check_join": [r"4c|round4c_s012", r"26,?423"],
    },
    {
        "id": "q05_sheriff_v3_fp_and_time",
        "type": "join_math",
        "gold": ["ep_332", "ep_333"],
        "question": "For varloop_sheriff_4l_v3_s016.ilora, how long did AWS L40S KL-GRPO training take, what is the checkpoint file size in MiB, and what was its Green FP rate on the 35-case 6-Lang Val set?",
        "check_a": [r"88\.4", r"17\.13"],
        "check_b": [r"8\.3%|8\.3\s*%"],
        "check_join": [r"88\.4", r"17\.13", r"8\.3%"],
    },
    {
        "id": "q06_aiomonitor_partial_to_binary1",
        "type": "supersede",
        "gold": ["ep_334", "ep_350"],
        "question": "How did aiomonitor progress from the DeepSWE v1.1 overnight run to Science-101 Arm S2? Give the earlier partial percentage, the final F2P+P2P pass counts, and how many live unwinds Arm S2 used.",
        "check_a": [r"95\.1%"],
        "check_b": [r"53/53", r"8/8", r"1 live unwind|\b1\b.*unwind"],
        "check_join": [r"95\.1%", r"53/53", r"8/8"],
    },
    {
        "id": "q07_scratch_sprawl_vs_clean_ofetch",
        "type": "join_synthesis",
        "gold": ["ep_340", "ep_339"],
        "question": "Contrast ipython's scratch sprawl against the clean ofetch-per-origin-circuit-breaker pass: how many throwaway /tmp scripts did each write, and what bug did Sheriff catch in ofetch?",
        "check_a": [r"\b55\b"],
        "check_b": [r"\b0\b.*scratch|0 /tmp", r"half-open|CircuitBreakerStore"],
        "check_join": [r"\b55\b", r"half-open|CircuitBreakerStore"],
    },
    {
        "id": "q08_slice_kv_speed_vs_monolithic",
        "type": "join_math",
        "gold": ["ep_359", "ep_342"],
        "question": "What decode tok/s did Slice 1 (~3K KV) achieve vs Slice 3 (~24K KV), and how does Slice 1's speed compare to the monolithic 46.2K token context problem identified in the bisect-plan proof?",
        "check_a": [r"124\.2", r"76\.2"],
        "check_b": [r"46\.2K|46\.2", r"1\.1K|111\.5|187\.1"],
        "check_join": [r"124\.2", r"76\.2", r"46\.2"],
    },
    # --- Causal / Bug-to-Fix Chains (6) ---
    {
        "id": "q09_amnesia_bug_to_recap_fix",
        "type": "causal",
        "gold": ["ep_368", "ep_370"],
        "question": "What file held the full task state that Cold Sheriff wasn't receiving due to the amnesia bug in src/varloop_bench.rs, and how did Cold Sheriff's recap size change (in chars) once fixed in v5?",
        "check_a": [r"/tmp/task_memory\.md|task_memory\.md"],
        "check_b": [r"40", r"6,?228"],
        "check_join": [r"task_memory\.md", r"6,?228"],
    },
    {
        "id": "q10_builder_stall_to_split",
        "type": "causal",
        "gold": ["ep_352", "ep_356"],
        "question": "Why did Builder stall for 15 read-only turns, and what exact signal/separation was designed to replace Builder's raw file-reading turns?",
        "check_a": [r"18,?000|4\.5K|4 raw tools|no request_memory"],
        "check_b": [r"missing_info", r"Planner|Researcher"],
        "check_join": [r"missing_info", r"18,?000|4 raw tools|request_memory"],
    },
    {
        "id": "q11_plan_step_bandit_and_ipython",
        "type": "causal",
        "gold": ["ep_338", "ep_355"],
        "question": "In the Plan Step redesign, what replaced the 20s timeout that caused 0 mounts on ipython, and what file/allowlist prevents bandit's oracle_rc=127 pytest failure?",
        "check_a": [r"ipython.*0|0 files|pack_l=4"],
        "check_b": [r"git ls-files", r"env_truth\.md|VERIFIED_TEST_RUNNERS"],
        "check_join": [r"git ls-files", r"env_truth\.md|VERIFIED_TEST_RUNNERS"],
    },
    {
        "id": "q12_sheriff_self_audit_to_fix",
        "type": "causal",
        "gold": ["ep_369", "ep_373"],
        "question": "Which two line numbers in run_bisect_plan.py did Sheriff v3_s016 flag during its self-audit, and what tamper-proof protection was later added for matrix_test.py?",
        "check_a": [r"1393", r"482"],
        "check_b": [r"host-private|tamper-proof|1182|1459"],
        "check_join": [r"1393", r"482", r"matrix_test\.py|host-private|tamper"],
    },
    {
        "id": "q13_varloop_tensors_and_drift",
        "type": "causal",
        "gold": ["ep_119", "ep_382"],
        "question": "Even though Inkling-2-Mini and TML-d24-varloop-research have an exact 704/704 tensor match, why can't an Inkling-2-Mini .ikv slab be mounted in varloop? Cite the cosine similarity or rel_l2 drift on blk.5 or blk.11.",
        "check_a": [r"704/704|704"],
        "check_b": [r"0\.998|6\.5%|0\.964|26\.8%|drift"],
        "check_join": [r"704", r"6\.5%|26\.8%|0\.964|0\.998"],
    },
    {
        "id": "q14_wal_expose_cond_and_v5",
        "type": "causal",
        "gold": ["ep_370", "ep_371"],
        "question": "In wal-recovery-ordering, what 2-line concurrency call did the Slice 3 Builder omit in commit_update(), and what percentage of the Slice 7/8 failure was attributed to oracle/harness bug vs agent laziness?",
        "check_a": [r"93/97|test_p37|v5"],
        "check_b": [r"_expose_cond\.wait", r"80%", r"20%"],
        "check_join": [r"_expose_cond\.wait", r"80%", r"20%"],
    },
    # --- Supersession / Contradiction Resolution (5) ---
    {
        "id": "q15_tb4_vs_deepswe_stock_and_wall",
        "type": "join_synthesis",
        "gold": ["ep_335", "ep_336"],
        "question": "What does stock Inkling-2-Mini score on TB4.1 vs DeepSWE, and what were the median runtimes (in minutes) of TB4.1 Cliff vs DeepSWE v1.1 in task-14011?",
        "check_a": [r"5\.6%", r"48\.2%"],
        "check_b": [r"12\.0", r"19\.4"],
        "check_join": [r"5\.6%", r"48\.2%", r"12\.0", r"19\.4"],
    },
    {
        "id": "q16_council_dataset_to_ab_lift",
        "type": "join_synthesis",
        "gold": ["ep_257", "ep_260"],
        "question": "How many rows and non-zero-variance groups were in the council_spec GRPO dataset, and what deterministic Council A/B reward lift and C++ flip did it achieve?",
        "check_a": [r"\b96\b", r"\b24\b"],
        "check_b": [r"\+0\.069|0\.069", r"syn_cpp_ring_compact", r"2/2"],
        "check_join": [r"\b96\b", r"0\.069", r"syn_cpp_ring_compact"],
    },
    {
        "id": "q17_r4a_vs_r3_aime26_savings",
        "type": "join_math",
        "gold": ["ep_236", "ep_260"],
        "question": "How many tokens did Round 4A s016 save over r3_s020 on aime26_01 and aime26_02 combined, and which later round (4B or 4C) hit 8/8 on the Q8_HYBRID Triage+Math/Code gate?",
        "check_a": [r"1,?101", r"1,?434", r"2,?704", r"4,?414"],
        "check_b": [r"4[cC]|round4c"],
        "check_join": [r"2,?043|333|1,?710", r"4[cC]|round4c"],
    },
    {
        "id": "q18_varloop_vs_stock_loops_and_defer",
        "type": "join_synthesis",
        "gold": ["ep_109", "ep_121"],
        "question": "What loop range was TML-d24-varloop-research trained for vs stock Inkling-2-Mini, and what score and avgL did zero-training defer:4:3.5:16 achieve on bench_mixed10?",
        "check_a": [r"1.?5", r"\b3\b"],
        "check_b": [r"7/10", r"1\.88"],
        "check_join": [r"1.?5", r"7/10", r"1\.88"],
    },
    {
        "id": "q19_aime25_3l_vs_4l_and_math25",
        "type": "join_math",
        "gold": ["ep_153", "ep_156"],
        "question": "Compare Eris v0.2.0 (3L --fast) against 4L+ws5p+dspark+loopcd:0.25+dyn_think on full 30-problem AIME 2025 (no-tools): give both percentages and the percentage-point gain, plus the math_mix25 score of both.",
        "check_a": [r"80\.0%", r"25/25", r"24/25"],
        "check_b": [r"86\.7%", r"26/30"],
        "check_join": [r"80\.0%", r"86\.7%", r"6\.7", r"25/25"],
    },
    # --- Cross-Episode Synthesis & Constraints (5) ---
    {
        "id": "q20_branch_wider_vs_metal_tuning",
        "type": "join_synthesis",
        "gold": ["ep_377", "ep_378"],
        "question": "Compare the two external papers/repos reviewed in ep_377 and ep_378: what speedup did arXiv:2612.04683's 3L K=2 final-loop mixture claim vs 4L (and its reasoning/QA gain), and what short-decode speedup did chrispatil's Metal tuning achieve on M3 Max?",
        "check_a": [r"22%", r"zero|flat|0\b|-0\.22"],
        "check_b": [r"35\.8%|40\.8.*55\.4"],
        "check_join": [r"22%", r"35\.8%"],
    },
    {
        "id": "q21_sheriff_v3_val_and_self_audit_speed",
        "type": "join_synthesis",
        "gold": ["ep_333", "ep_369"],
        "question": "On the 35-case 6-Lang Val set, what bug recall and accuracy did Sheriff v3 (s016) score, and how many seconds did it take to self-audit run_bisect_plan.py?",
        "check_a": [r"100%", r"97\.1%|34/35"],
        "check_b": [r"68\.6"],
        "check_join": [r"100%", r"97\.1%|34/35", r"68\.6"],
    },
    {
        "id": "q22_q8_ram_headroom_and_sw_best_policy",
        "type": "join_synthesis",
        "gold": ["ep_359", "ep_260"],
        "question": "How large is Q8_HYBRID in GiB, what port's 16.3 GiB daemon had to be paused to restore lossless 4L speed to 103-115 t/s, and what was the DSpark mean_acc range on planned slices?",
        "check_a": [r"8787", r"3\.0.?3\.6"],
        "check_b": [r"18\.32"],
        "check_join": [r"18\.32", r"8787", r"3\.0.?3\.6"],
    },
    {
        "id": "q23_lcb30_3l_vs_4l_hard_and_acc",
        "type": "join_math",
        "gold": ["ep_144", "ep_153"],
        "question": "On lcb_mix30, how did 4L+ws5p+dspark+loopcd:0.25 compare to 3L+ws5p+dspark on Hard problems (out of 10) AND on DSpark acceptance (acc)?",
        "check_a": [r"4/10", r"5/10", r"2\.14", r"2\.57"],
        "check_b": [r"5/10|8/10"],
        "check_join": [r"4/10", r"5/10", r"2\.14", r"2\.57"],
    },
    {
        "id": "q24_deepswe_cold_pack_vs_1l_zrk",
        "type": "join_synthesis",
        "gold": ["ep_338", "ep_349"],
        "question": "Why did DeepSWE task-14011 suffer 6.6-9.4s cold prefill in swe_oracle plan-index, and how many Turn-0 tokens did Arm S1 later reuse when 1L .zrk worked for the first time on mvcc-lsm-compaction?",
        "check_a": [r"pack_l=4|pasted=0"],
        "check_b": [r"6,?447"],
        "check_join": [r"pack_l=4|pasted=0", r"6,?447"],
    },
]


def load_ep_text(cur, pid: str, max_chars: int = 2400) -> str:
    row = cur.execute("SELECT title, l2_summary, l3_dialog FROM pages WHERE page_id=?", (pid,)).fetchone()
    if not row:
        raise ValueError(f"Missing episode {pid}")
    title, l2, l3 = row
    body = f"[{pid}] Title: {title or ''}\nSummary: {l2 or ''}"
    if l3 and len(body) < max_chars:
        rem = max_chars - len(body)
        body += f"\nExcerpt: {l3[:rem]}"
    return body[:max_chars]


def main():
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    cur = conn.cursor()
    items = []
    for idx, sp in enumerate(SPECS):
        g0, g1 = sp["gold"]
        # Pick 3 deterministic distractors disjoint from gold
        dists = [d for d in DISTRACTOR_POOL if d not in (g0, g1)]
        d3 = [dists[(idx * 3 + k) % len(dists)] for k in range(3)]
        # Mount order: [Gold_A, Dist_1, Dist_2, Dist_3, Gold_B] -> Gold_A sits ~3K tokens back!
        mount_ids = [g0, d3[0], d3[1], d3[2], g1]
        mounted_text = "\n\n---\n\n".join(load_ep_text(cur, pid, max_chars=2200) for pid in mount_ids)
        items.append({
            **sp,
            "mounted_ids": mount_ids,
            "mounted_text": mounted_text,
            "mounted_chars": len(mounted_text),
        })
    with open(OUT_PATH, "w") as f:
        json.dump(items, f, indent=2)
    avg_ch = sum(x["mounted_chars"] for x in items) / len(items)
    print(f"Wrote {len(items)} 2-hop recall questions to {OUT_PATH} (avg mounted context {avg_ch:.0f} chars ~{avg_ch/4:.0f} tok)")


if __name__ == "__main__":
    main()
