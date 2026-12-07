#!/usr/bin/env python3
"""Run Iterative Whiteboard Archivist A/B on the TWO hard 33%-50%-fail real-bank baselines:

  1. `--suite agy15`: transcript_3day (M01-M15) on the REAL 333K-token / 718-episode pre-packed `agy` bank
     (baseline = 5/15 base, 7/15 old adapter; uses exact BENCHMARK_QUESTIONS deterministic grader).
  2. `--suite lme20`: Official LongMemEval-S `ids20.txt` on the REAL 125K-token / 50-session haystacks
     (baseline = 10/20 strict, 0/5 multi-session counting; packs each 125K bank ONCE -> runs BOTH
     `single_pass` and `wb_archivist` on the exact same bank -> frees temp `.zrk`).
"""
import argparse
import ast
import collections
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_MEM_PY = "/Users/tima/erisinky/memory_lab/eval_memory.py"
AGY_ZRK_DIR = "/Users/tima/.inkarus/zrk/TML-d24-varloop-research-Q8_HYBRID-19666372288-1796359616810234859"
LME_DIR = "/Users/tima/.inkarus/bench/longmemeval"


def load_agy_questions():
    tree = ast.parse(open(EVAL_MEM_PY).read())
    for node in tree.body:
        target = getattr(node, "target", None) or (node.targets[0] if isinstance(node, ast.Assign) else None)
        if getattr(target, "id", None) == "BENCHMARK_QUESTIONS":
            return ast.literal_eval(node.value)
    raise RuntimeError("BENCHMARK_QUESTIONS not found")


def grade_agy(q, answer):
    hits = [label for label, pat in q["fact_groups"] if re.search(pat, answer, re.I | re.S)]
    return {
        "matched": len(hits),
        "total": len(q["fact_groups"]),
        "passed": len(hits) >= q["min_facts_for_pass"],
        "hits": hits,
        "misses": [label for label, _ in q["fact_groups"] if label not in hits],
    }


def run_agy15(a):
    qs = load_agy_questions()
    q_by_id = {q["id"]: q for q in qs}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    raw_jsonl = a.out.replace(".json", ".raw.jsonl")
    q_file = a.out.replace(".json", ".qs")

    with open(q_file, "w") as f:
        for q in qs:
            f.write(f"{q['id']}\0{q['question']}\x1e")

    cmd = [
        a.bin, "-m", a.model, "--dspark", a.dspark,
        "--zrk-dir", AGY_ZRK_DIR,
        "--questions", q_file,
        "--out", raw_jsonl,
        "--budget", str(a.budget),
        "--think-cap", str(a.think_cap),
        "--max-rounds", str(a.max_rounds),
        "--seed", str(a.seed),
        "--arms", a.arms,
    ]
    print(f"Running transcript_3day M01-M15 on REAL 333K agy bank ({a.arms}, think_cap={a.think_cap}, max_rounds={a.max_rounds})...", flush=True)
    rc = subprocess.call(cmd)
    if rc != 0:
        sys.exit(rc)

    by_arm = collections.defaultdict(list)
    for line in open(raw_jsonl):
        if not line.strip():
            continue
        r = json.loads(line)
        q = q_by_id[r["id"]]
        g = grade_agy(q, r["answer"])
        r["grade"] = g
        r["category"] = q["category"]
        by_arm[r["arm"]].append(r)

    by_q = collections.defaultdict(dict)
    for arm, rs in by_arm.items():
        for r in rs:
            by_q[r["id"]][arm] = r

    for q in qs:
        qid = q["id"]
        parts = []
        for arm in ("single_pass", "wb_archivist"):
            if arm in by_q[qid]:
                r = by_q[qid][arm]
                g = r["grade"]
                parts.append(f"{arm[:6]}={'PASS' if g['passed'] else 'FAIL'}({g['matched']}/{g['total']}) r={r['rounds']} {r['wall_s']:4.1f}s")
        print(f"  {qid} ({q['category']:16s}) | " + " | ".join(parts), flush=True)

    print("\n================ TRANSCRIPT_3DAY (REAL 333K AGY BANK) A/B SUMMARY ================", flush=True)
    for arm in ("single_pass", "wb_archivist"):
        rs = by_arm.get(arm, [])
        if not rs:
            continue
        p = sum(r["grade"]["passed"] for r in rs)
        fm = sum(r["grade"]["matched"] for r in rs)
        ft = sum(r["grade"]["total"] for r in rs)
        avg_r = sum(r["rounds"] for r in rs) / len(rs)
        avg_w = sum(r["wall_s"] for r in rs) / len(rs)
        print(f"  {arm:14s}: PASS={p:2d}/{len(rs)} ({p/len(rs)*100:5.1f}%) | facts={fm:2d}/{ft} ({fm/ft*100:5.1f}%) | avg_rounds={avg_r:.2f} | avg_wall={avg_w:.1f}s", flush=True)

    with open(a.out, "w") as f:
        json.dump(dict(by_arm), f, indent=2)
    print(f"Saved -> {a.out}", flush=True)


def write_lme_slabs(item, slab_dir, max_chars=32000):
    os.makedirs(slab_dir, exist_ok=True)
    sids = item["haystack_session_ids"]
    dates = item["haystack_dates"]
    sessions = item["haystack_sessions"]
    order = sorted(range(len(sids)), key=lambda i: dates[i])
    slabs = []
    cur = []
    cur_len = 0
    for i in order:
        lines = [f"=== {sids[i]} ({dates[i]}) ==="]
        for t in sessions[i]:
            lines.append(f"{t['role']}: {t['content']}")
        ep_txt = "\n".join(lines) + "\n\n"
        if cur and cur_len + len(ep_txt) > max_chars:
            slabs.append("".join(cur))
            cur = []
            cur_len = 0
        cur.append(ep_txt)
        cur_len += len(ep_txt)
    if cur:
        slabs.append("".join(cur))
    for idx, txt in enumerate(slabs):
        with open(os.path.join(slab_dir, f"haystack_p{idx+1:02d}.txt"), "w") as f:
            f.write(txt)
    return len(slabs)


def extract_final_ans(ans):
    m = re.search(r"ANSWER\s*:\s*(.*)", ans, re.I | re.S)
    return m.group(1).strip() if m else ans.strip()


def run_lme20(a):
    data = json.load(open(os.path.join(LME_DIR, "longmemeval_s_cleaned.json")))
    by_id = {x["question_id"]: x for x in data}
    ids20 = open(os.path.join(LME_DIR, "arms/ids20.txt")).read().strip().split(",")
    if a.only_ids:
        want = set(a.only_ids.split(","))
        ids20 = [x for x in ids20 if x in want]

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    all_rows = []
    for qi, qid in enumerate(ids20):
        item = by_id[qid]
        gold_set = set(item["answer_session_ids"])
        with tempfile.TemporaryDirectory(prefix=f"lme_{qid}_") as td:
            slab_dir = os.path.join(td, "slabs")
            tmp_zrk = os.path.join(td, "zrk")
            q_file = os.path.join(td, "q.rec")
            row_out = os.path.join(td, "out.jsonl")
            n_slabs = write_lme_slabs(item, slab_dir)
            q_msg = f"Current date: {item['question_date']}\n{item['question']}"
            with open(q_file, "w") as f:
                f.write(f"{qid}\0{q_msg}\x1e")

            print(f"\n[{qi+1:2d}/{len(ids20)}] LongMemEval {qid} ({item['question_type']}, gold={len(gold_set)}, {n_slabs} slabs)...", flush=True)
            cmd = [
                a.bin, "-m", a.model, "--dspark", a.dspark,
                "--pack-slabs", slab_dir, "--tmp-zrk", tmp_zrk,
                "--questions", q_file, "--out", row_out,
                "--budget", str(a.budget),
                "--think-cap", str(a.think_cap),
                "--max-rounds", str(a.max_rounds),
                "--seed", str(a.seed),
                "--arms", a.arms,
            ]
            rc = subprocess.call(cmd)
            if rc != 0:
                sys.exit(rc)
            for line in open(row_out):
                if not line.strip():
                    continue
                r = json.loads(line)
                m_ids = set(r["mounted"].split())
                r["question_type"] = item["question_type"]
                r["question"] = item["question"]
                r["gold_answer"] = str(item["answer"])
                r["gold_sessions"] = list(gold_set)
                r["gold_mounted"] = len(gold_set & m_ids)
                r["gold_total"] = len(gold_set)
                r["final_ans"] = extract_final_ans(r["answer"])
                all_rows.append(r)
                print(
                    f"    {r['arm']:13s} | gold_mounted={r['gold_mounted']}/{r['gold_total']} (rnd={r['rounds']}) | "
                    f"gold='{str(item['answer'])[:35]}' | pred='{r['final_ans'][:80].replace(chr(10),' ')}'",
                    flush=True,
                )
        # Incremental save after every question!
        with open(a.out, "w") as f:
            json.dump(all_rows, f, indent=2)

    print("\n================ LONGMEMEVAL-S (FULL 125K HAYSTACK) RETRIEVAL + ANSWER SUMMARY ================", flush=True)
    for arm in ("single_pass", "wb_archivist"):
        rs = [r for r in all_rows if r["arm"] == arm]
        if not rs:
            continue
        all_hit = sum(1 for r in rs if r["gold_mounted"] == r["gold_total"])
        ms_rs = [r for r in rs if r["question_type"] == "multi-session"]
        ms_hit = sum(1 for r in ms_rs if r["gold_mounted"] == r["gold_total"])
        avg_r = sum(r["rounds"] for r in rs) / len(rs)
        avg_w = sum(r["wall_s"] for r in rs) / len(rs)
        print(
            f"  {arm:13s}: mounted_all_gold={all_hit:2d}/{len(rs)} ({all_hit/len(rs)*100:5.1f}%) | "
            f"multi-session_all_gold={ms_hit}/{len(ms_rs)} | avg_rounds={avg_r:.2f} | avg_wall={avg_w:.1f}s",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["agy15", "lme20"], required=True)
    ap.add_argument("--bin", default=os.path.join(ROOT, "target/release/examples/eval_archivist_wb"))
    ap.add_argument("--model", default="/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf")
    ap.add_argument("--dspark", default=os.path.join(ROOT, "lab/results/varloop-mtp-scale300-best-acc.safetensors"))
    ap.add_argument("--budget", type=int, default=16384)
    ap.add_argument("--think-cap", type=int, default=128)
    ap.add_argument("--max-rounds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arms", default="both")
    ap.add_argument("--only-ids", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.suite == "agy15":
        run_agy15(a)
    else:
        run_lme20(a)


if __name__ == "__main__":
    main()
