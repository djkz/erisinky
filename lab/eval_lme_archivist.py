#!/usr/bin/env python3
"""Evaluate Archivist Protocol (EVIDENCE -> JOIN -> ANSWER) vs Arm F Direct on Official LongMemEval!

Loads official LongMemEval-S (`~/.inkarus/bench/longmemeval/longmemeval_s_cleaned.json`)
and evaluates on a clean 40-question hard multi-hop/temporal/update/recall slice:
  - All 20 official `ids20.txt` questions (matching `longmemeval.md`!)
  - + 20 more hard multi-session / temporal-reasoning / knowledge-update questions from the 500-Q set
    (strictly disjoint from any future train split).

Two modes:
  --mode realistic12k (default): Mounts all gold sessions + chronological haystack distractors up to ~10K tokens
                                 (placing early gold sessions outside the 1,024-tok SWA window — isolates Archivist
                                 reading/joining from single-pass retrieval misses).
  --mode run20_exact:            Replays the EXACT 16K mounted episodes from `run20_f.log` on `ids20.txt`!

Runs via single-load `target/release/examples/eval_batch_api` on `4L+ws5p+dspark+loopcd:0.25`
+ tuned `varloop-mtp-scale300-best-acc.safetensors`.
"""
import argparse
import collections
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LME_DIR = "/Users/tima/.inkarus/bench/longmemeval"

SYS_ARM_F = (
    "The memory recalled for a message holds your past chat sessions with this user, each headed by its date. "
    "Answer the user's question directly from that chat history; \"I\" and \"my\" in it are the user. "
    "Give your best answer from what the history says."
)

SYS_ARCHIVIST_LME = (
    "You are the Archivist reading recalled past chat sessions with this user (each headed by its date; \"I\" and \"my\" are the user). "
    "Scan EVERY session from top to bottom carefully — facts are often spread across multiple separate sessions, or updated in a later session. "
    "Always give your best answer from the history using this exact 3-step format:\n"
    "EVIDENCE:\n"
    "- [session_date / session_id]: exact relevant fact, item, count, or quote\n"
    "(list EVERY matching session/item separately so nothing is missed or double-counted)\n"
    "JOIN: deduplicate items, count explicitly (1, 2, 3...), sort events chronologically by date, compute exact day/time deltas, or keep the LATEST updated value.\n"
    "ANSWER: concise, direct final answer."
)


def fmt_session(sid: str, date: str, turns: list) -> str:
    lines = [f"=== {sid} ({date}) ==="]
    for t in turns:
        lines.append(f"{t['role']}: {t['content']}")
    return "\n".join(lines)


def build_realistic_mount(item: dict, target_chars: int = 34000) -> str:
    """Mount all gold sessions + interleaved distractor sessions in chronological order (~8.5K-10K tok),
    ensuring early gold sessions sit well outside the 1,024-tok SWA window."""
    sids = item["haystack_session_ids"]
    dates = item["haystack_dates"]
    sessions = item["haystack_sessions"]
    gold_set = set(item["answer_session_ids"])

    indexed = list(range(len(sids)))
    indexed.sort(key=lambda i: dates[i])

    gold_idxs = [i for i in indexed if sids[i] in gold_set]
    dist_idxs = [i for i in indexed if sids[i] not in gold_set]

    chosen = set(gold_idxs)
    total_chars = sum(len(fmt_session(sids[i], dates[i], sessions[i])) for i in gold_idxs)

    # Prefer distractors that sit BETWEEN or AFTER gold sessions so early gold sessions get pushed outside SWA!
    first_gold = min(gold_idxs) if gold_idxs else 0
    between_or_after = [i for i in dist_idxs if i > first_gold]
    before = [i for i in dist_idxs if i < first_gold]
    # Pick spread-out distractors between/after gold first
    step = max(1, len(between_or_after) // 8)
    ordered_dists = between_or_after[::step] + [i for i in between_or_after if i not in set(between_or_after[::step])] + before

    for i in ordered_dists:
        txt = fmt_session(sids[i], dates[i], sessions[i])
        if total_chars + len(txt) > target_chars:
            continue
        chosen.add(i)
        total_chars += len(txt)
        if total_chars >= target_chars - 2500:
            break

    final_idxs = sorted(chosen)
    return "\n\n".join(fmt_session(sids[i], dates[i], sessions[i]) for i in final_idxs)


def build_run20_mount(item: dict, mounted_ids: list) -> str:
    sid_to_idx = {}
    for i, sid in enumerate(item["haystack_session_ids"]):
        if sid not in sid_to_idx:
            sid_to_idx[sid] = i
    blocks = []
    for sid in mounted_ids:
        if sid in sid_to_idx:
            i = sid_to_idx[sid]
            blocks.append(fmt_session(sid, item["haystack_dates"][i], item["haystack_sessions"][i]))
    return "\n\n".join(blocks)


def parse_run20_mounts() -> dict:
    mounts = {}
    log_path = os.path.join(LME_DIR, "arms/run20_f.log")
    if not os.path.exists(log_path):
        return mounts
    for line in open(log_path):
        m = re.search(r"\[longmemeval\] (\S+) arm f_16k_answer: mounted ([^;]+);", line)
        if m:
            mounts[m.group(1)] = m.group(2).split()
    return mounts


def extract_final(ans: str) -> str:
    m = re.search(r"ANSWER\s*:\s*(.*)", ans, re.I | re.S)
    return m.group(1).strip() if m else ans.strip()


def simple_auto_check(pred_full: str, gold: str, qtype: str) -> bool:
    """Deterministic check for objective numeric/short answers; prints full pairs for manual audit too."""
    pred = extract_final(pred_full).lower()
    g = str(gold).strip().lower()
    # Direct substring match for short factual strings
    if len(g) <= 35 and g in pred:
        return True
    # Pure number match (multi-session counting, day deltas)
    num_words = {
        "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
        "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
        "10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen", "14": "fourteen",
    }
    if re.fullmatch(r"\d+", g):
        if re.search(rf"\b{re.escape(g)}\b", pred):
            return True
        if g in num_words and re.search(rf"\b{num_words[g]}\b", pred):
            return True
    # Day count like "14 days. 15 days..."
    m = re.match(r"(\d+)\s+days?", g)
    if m:
        d = int(m.group(1))
        if re.search(rf"\b({d}|{d+1})\s*days?\b", pred):
            return True
    # Keyword overlap fallback for short phrases
    toks = [w for w in re.findall(r"[a-z0-9]+", g) if len(w) >= 3 and w not in {"the", "and", "with", "that", "from", "have", "were", "your", "user", "would", "prefer", "responses"}]
    if toks and len(toks) <= 8:
        hits = sum(1 for w in toks if re.search(rf"\b{re.escape(w)}\b", pred))
        if hits / len(toks) >= 0.75:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "target/release/examples/eval_batch_api"))
    ap.add_argument("--model", default="/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf")
    ap.add_argument("--dspark", default=os.path.join(ROOT, "lab/results/varloop-mtp-scale300-best-acc.safetensors"))
    ap.add_argument("--mode", choices=["realistic12k", "run20_exact"], default="realistic12k")
    ap.add_argument("--n-extra", type=int, default=20, help="Extra multi-session/temporal/update Qs beyond ids20")
    ap.add_argument("--policy", default="4L+ws5p+dspark+loopcd:0.25")
    ap.add_argument("--effort", default="nothink", help="nothink or low")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--ctx", type=int, default=20480)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--out", default=os.path.join(ROOT, "lab/results/lme_archivist_ab.json"))
    ap.add_argument("--reuse-raw", default="")
    a = ap.parse_args()

    data = json.load(open(os.path.join(LME_DIR, "longmemeval_s_cleaned.json")))
    by_id = {x["question_id"]: x for x in data}
    ids20 = open(os.path.join(LME_DIR, "arms/ids20.txt")).read().strip().split(",")

    selected_ids = list(ids20)
    if a.mode == "realistic12k" and a.n_extra > 0:
        seen = set(selected_ids)
        # Add 10 multi-session + 5 temporal-reasoning + 5 knowledge-update (non-abstention)
        quotas = {"multi-session": 10, "temporal-reasoning": 5, "knowledge-update": 5}
        for x in data:
            qid = x["question_id"]
            qt = x["question_type"]
            if qid in seen or qid.endswith("_abs") or quotas.get(qt, 0) <= 0:
                continue
            selected_ids.append(qid)
            seen.add(qid)
            quotas[qt] -= 1
            if sum(quotas.values()) == 0:
                break

    run20_mounts = parse_run20_mounts() if a.mode == "run20_exact" else {}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    raw_jsonl = a.reuse_raw or a.out.replace(".json", ".raw.jsonl")
    jobs_file = a.out.replace(".json", ".jobs")

    if not a.reuse_raw:
        records = []
        for idx, qid in enumerate(selected_ids):
            item = by_id[qid]
            if a.mode == "run20_exact":
                mounted = build_run20_mount(item, run20_mounts.get(qid, []))
            else:
                mounted = build_realistic_mount(item)
            up = f"PAST CHAT SESSIONS:\n\n{mounted}\n\nCurrent date: {item['question_date']}\n{item['question']}"
            arms = [("arm_f_direct", SYS_ARM_F), ("archivist", SYS_ARCHIVIST_LME)]
            if idx % 2 == 1:
                arms = list(reversed(arms))
            for arm, sp in arms:
                jid = f"{arm}::{qid}"
                fields = [jid, a.policy, a.effort, str(a.seed), str(a.temp), str(a.max_new), sp, up]
                assert all("\0" not in f and "\x1e" not in f for f in fields)
                records.append("\0".join(fields))
        with open(jobs_file, "w") as f:
            f.write("\x1e".join(records) + "\x1e")

        cmd = [
            a.bin, "-m", a.model, "--dspark", a.dspark,
            "--ctx", str(a.ctx), "--spec-k", "0",
            "--jobs", jobs_file, "--out", raw_jsonl,
        ]
        print(f"Running {len(records)} jobs ({len(selected_ids)} official LongMemEval Qs x 2 arms, mode={a.mode}, effort={a.effort})...", flush=True)
        rc = subprocess.call(cmd)
        if rc != 0:
            sys.exit(rc)

    results = {"arm_f_direct": [], "archivist": []}
    with open(raw_jsonl) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            arm, qid = row["id"].split("::", 1)
            item = by_id[qid]
            ok = simple_auto_check(row["answer"], str(item["answer"]), item["question_type"])
            results[arm].append({
                "id": qid,
                "type": item["question_type"],
                "in_ids20": qid in set(ids20),
                "question": item["question"],
                "gold": str(item["answer"]),
                "pred_final": extract_final(row["answer"]),
                "answer": row["answer"],
                "auto_ok": ok,
                "prompt_toks": row["prompt_toks"],
                "gen_toks": row["gen_toks"],
                "gen_ms": row["gen_ms"],
                "tps": row["tps"],
            })

    by_q = {}
    for arm in ("arm_f_direct", "archivist"):
        for r in results[arm]:
            by_q.setdefault(r["id"], {})[arm] = r

    for qid in selected_ids:
        if qid not in by_q:
            continue
        da, db = by_q[qid]["arm_f_direct"], by_q[qid]["archivist"]
        tag20 = "*" if da["in_ids20"] else " "
        print(
            f"{tag20} {qid:14s} ({da['type']:24s}) gold={da['gold'][:24]:24s} | "
            f"Direct={'PASS' if da['auto_ok'] else 'FAIL'} ({da['pred_final'][:36]:36s}) | "
            f"Archiv={'PASS' if db['auto_ok'] else 'FAIL'} ({db['pred_final'][:36]:36s})",
            flush=True,
        )

    print(f"\n================ OFFICIAL LONGMEMEVAL ({a.mode}, effort={a.effort}) SUMMARY ================", flush=True)
    for arm in ("arm_f_direct", "archivist"):
        rs = results[arm]
        n = len(rs)
        ok = sum(r["auto_ok"] for r in rs)
        ok20 = sum(r["auto_ok"] for r in rs if r["in_ids20"])
        n20 = sum(1 for r in rs if r["in_ids20"])
        tot_t = sum(r["gen_toks"] for r in rs)
        tot_ms = sum(r["gen_ms"] for r in rs)
        tps = tot_t / (tot_ms / 1000.0) if tot_ms > 0 else 0.0
        print(
            f"  {arm:13s}: ALL={ok:2d}/{n} ({ok/n*100:5.1f}%) | ids20={ok20:2d}/{n20} ({ok20/max(1,n20)*100:5.1f}%) | "
            f"avg {tot_t/max(1,n):5.1f} tok ({tot_ms/max(1,n)/1000:.2f}s @ {tps:.1f} tok/s)",
            flush=True,
        )

    print("\n  By LongMemEval question_type:", flush=True)
    by_t = collections.defaultdict(lambda: {"arm_f_direct": [0, 0], "archivist": [0, 0]})
    for arm in ("arm_f_direct", "archivist"):
        for r in results[arm]:
            by_t[r["type"]][arm][0] += int(r["auto_ok"])
            by_t[r["type"]][arm][1] += 1
    for t, d in sorted(by_t.items()):
        a_ok, a_n = d["arm_f_direct"]
        b_ok, b_n = d["archivist"]
        print(f"    {t:26s}: Direct={a_ok:2d}/{a_n} ({a_ok/a_n*100:5.1f}%) | Archivist={b_ok:2d}/{b_n} ({b_ok/b_n*100:5.1f}%)", flush=True)

    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved detailed results -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
