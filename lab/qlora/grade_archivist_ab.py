#!/usr/bin/env python3
"""Paired Base vs Archivist `.ilora` A/B analyzer for LongMemEval-S (24 holdout Qs x multi-seed) and agy M01-M15.

Computes:
  1. Exact gold-session retrieval recall (mounted_any, mounted_all, gold_hits / gold_total) per arm.
  2. Over-refusal rate (abstaining on answerable questions when evidence was mounted).
  3. Abstention accuracy on `_abs` questions.
  4. Strict deterministic answer check + prints full side-by-side answers for manual verification / LLM-judge audit.
"""
import argparse
import json
import os
import re
from collections import defaultdict


REFUSAL_PATTERNS = [
    r"\bnot mentioned\b",
    r"\bnot stated\b",
    r"\bnot specified\b",
    r"\bnot provided\b",
    r"\bnot found\b",
    r"\bno mention\b",
    r"\bcannot determine\b",
    r"\bcan't determine\b",
    r"\bno information\b",
    r"\bdo not have enough information\b",
    r"\bdon't have enough information\b",
    r"\bdoes not contain\b",
    r"\bdoesn't contain\b",
    r"\bnot included in\b",
    r"\bnone of the (recalled|mounted|provided)\b",
    r"\bunable to (find|determine|answer)\b",
]


def is_refusal(ans: str) -> bool:
    low = ans.lower()
    return any(re.search(p, low) for p in REFUSAL_PATTERNS)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9$%./:-]+", " ", str(s).lower())).strip()


def extract_final_answer(ans: str) -> str:
    # For wb_archivist outputs containing "ANSWER:", grade ONLY the final ANSWER section
    # (never match stray numbers from dates/bullets inside the JOIN line!).
    m = re.search(r"\bANSWER\s*:\s*(.*)", ans, flags=re.I | re.S)
    return m.group(1).strip() if m else ans


def loose_match(gold: str, ans: str, is_abs: bool) -> bool:
    final = extract_final_answer(ans)
    if is_abs:
        return is_refusal(final) or is_refusal(ans)
    if is_refusal(final):
        return False
    gn = norm(gold)
    an = norm(final)
    if not gn:
        return False
    # Pure integer gold (e.g. "2", "3", "13", "350") — strip dates (2/8, 2023-03-02) before matching!
    if gn.isdigit():
        # Remove ISO dates, slash dates, and times so "2/8" or "2023/02/15" never matches gold "2"
        cleaned = re.sub(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", " ", final)
        cleaned = re.sub(r"\b\d{1,2}/\d{1,2}\b", " ", cleaned)
        cleaned = re.sub(r"\b\d{1,2}:\d{2}\b", " ", cleaned)
        # Check first sentence or bolded answer first for small integers
        first_sent = re.split(r"[.\n]", cleaned.strip())[0]
        word_map = {
            "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
            "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
            "10": "ten", "11": "eleven", "12": "twelve",
        }
        target_zone = first_sent.lower() if int(gn) <= 12 else cleaned.lower()
        if re.search(rf"(?<![\w/$%-])\b{re.escape(gn)}\b(?![\w/:%-])", target_zone):
            return True
        if gn in word_map and re.search(rf"\b{word_map[gn]}\b", target_zone):
            return True
        return False
    if gn in an:
        return True
    # Token overlap for short multi-word answers (skip stopwords)
    stop = {"the", "a", "an", "in", "on", "at", "of", "to", "for", "and", "or", "is", "was", "were", "by", "from", "with"}
    g_toks = [t for t in gn.split() if len(t) >= 2 and t not in stop]
    if g_toks:
        hits = sum(1 for t in g_toks if t in an)
        if hits == len(g_toks):
            return True
    return False


def load_lme_meta(banks_dir: str, qids: list):
    meta = {}
    for qid in qids:
        p = os.path.join(banks_dir, qid, "question.json")
        if os.path.exists(p):
            meta[qid] = json.load(open(p))
    return meta


def summarize_lme(jsonl_paths: list, banks_dir: str, dump_side_by_side: bool = False):
    rows = []
    for p in jsonl_paths:
        with open(p) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    qids = sorted({r["id"] for r in rows})
    meta = load_lme_meta(banks_dir, qids)

    # Group by (adapter, arm, seed)
    groups = defaultdict(list)
    for r in rows:
        groups[(r.get("adapter", "base"), r["arm"], r.get("seed", 42))].append(r)

    print("=" * 104)
    print(f"{'Adapter':<22} {'Arm':<13} {'Seed':<5} | {'Ans20':<7} {'Abs4':<5} {'All24':<7} | {'Refusal(A20)':<12} | {'MntAny':<7} {'MntAll':<7} | {'AvgWall':<7}")
    print("-" * 104)

    agg = defaultdict(lambda: defaultdict(list))
    for (ad, arm, seed), items in sorted(groups.items()):
        ans_ok = ans_tot = abs_ok = abs_tot = 0
        ref_mounted = ref_mounted_tot = 0
        mnt_any = mnt_all = mnt_tot = 0
        walls = []
        by_cat = defaultdict(lambda: [0, 0])
        for r in items:
            qid = r["id"]
            m = meta[qid]
            is_abs = qid.endswith("_abs")
            gold_sids = set(m["answer_session_ids"])
            mounted = set(r.get("mounted", "").split())
            has_any = bool(gold_sids & mounted)
            has_all = gold_sids.issubset(mounted)
            ok = loose_match(str(m["answer"]), r["answer"], is_abs)
            walls.append(float(r.get("wall_s", 0.0)))
            cat = m["question_type"] + ("_abs" if is_abs else "")
            by_cat[cat][1] += 1
            if ok:
                by_cat[cat][0] += 1
            if is_abs:
                abs_tot += 1
                if ok:
                    abs_ok += 1
            else:
                ans_tot += 1
                mnt_tot += 1
                if has_any:
                    mnt_any += 1
                if has_all:
                    mnt_all += 1
                    ref_mounted_tot += 1
                    if is_refusal(r["answer"]):
                        ref_mounted += 1
                if ok:
                    ans_ok += 1
        avg_w = sum(walls) / max(1, len(walls))
        print(
            f"{ad:<22} {arm:<13} {seed:<5} | {ans_ok:2d}/{ans_tot:<4d} {abs_ok:2d}/{abs_tot:<2d} {ans_ok+abs_ok:2d}/{ans_tot+abs_tot:<4d} | "
            f"{ref_mounted:2d}/{ref_mounted_tot:<9d} | {mnt_any:2d}/{mnt_tot:<4d} {mnt_all:2d}/{mnt_tot:<4d} | {avg_w:5.1f}s"
        )
        agg[(ad, arm)]["ans"].append((ans_ok, ans_tot))
        agg[(ad, arm)]["abs"].append((abs_ok, abs_tot))
        agg[(ad, arm)]["ref"].append((ref_mounted, ref_mounted_tot))
        agg[(ad, arm)]["by_cat"].append(by_cat)

    print("=" * 104)
    print("\nCategory Breakdown (summed across seeds):")
    for (ad, arm), d in sorted(agg.items()):
        cat_sum = defaultdict(lambda: [0, 0])
        for bc in d["by_cat"]:
            for k, (h, t) in bc.items():
                cat_sum[k][0] += h
                cat_sum[k][1] += t
        parts = [f"{k}={h}/{t}" for k, (h, t) in sorted(cat_sum.items())]
        print(f"  {ad:<20} {arm:<13}: " + " | ".join(parts))

    if dump_side_by_side:
        print("\n" + "=" * 104)
        print("PER-QUESTION ANSWERS (for manual/semantic audit):")
        by_q = defaultdict(list)
        for r in rows:
            by_q[r["id"]].append(r)
        for qid in qids:
            m = meta[qid]
            is_abs = qid.endswith("_abs")
            print(f"\n[{qid}] ({m['question_type']}{'_abs' if is_abs else ''}) Q: {m['question']}")
            print(f"  GOLD ({m['answer_session_ids']}): {m['answer']}")
            for r in sorted(by_q[qid], key=lambda x: (x.get("adapter", ""), x["arm"], x.get("seed", 0))):
                ok = loose_match(str(m["answer"]), r["answer"], is_abs)
                mnt = set(r.get("mounted", "").split())
                gh = len(set(m["answer_session_ids"]) & mnt)
                gt = len(set(m["answer_session_ids"]))
                ans_1l = re.sub(r"\s+", " ", r["answer"]).strip()[:220]
                print(
                    f"  {'OK' if ok else 'NO'} | {r.get('adapter','base'):<18} {r['arm']:<12} s={r.get('seed',0):<3} "
                    f"gold={gh}/{gt} | {ans_1l}"
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="One or more lme24_*.jsonl files")
    ap.add_argument("--banks-dir", default="/Users/tima/.inkarus/bench/longmemeval/banks")
    ap.add_argument("--dump", action="store_true", help="Print per-question answers for manual verification")
    a = ap.parse_args()
    summarize_lme(a.files, a.banks_dir, dump_side_by_side=a.dump)


if __name__ == "__main__":
    main()
