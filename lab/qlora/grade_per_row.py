#!/usr/bin/env python3
"""Per-row paired grader with automatic failure-mode tagging for Base vs Adapter LongMemEval & agy runs.

Tags each failed row into concrete failure modes:
  - PASS
  - gold_not_mounted   (gold session(s) missing from mounted episodes)
  - over_refusal       (answerable Q, gold mounted, model abstained / said insufficient info)
  - false_positive_abs (_abs Q where model failed to abstain)
  - board_empty        (wb_archivist produced empty whiteboard despite gold mounted)
  - wrong_answer       (gold mounted, non-empty answer/board, incorrect fact or temporal reasoning)
"""
import argparse
import collections
import json
import os
import re
import sys

sys.path.insert(0, "/Users/tima/erisinky-wt/exp-lab/lab/qlora")
from grade_archivist_ab import loose_match, is_refusal, extract_final_answer  # noqa: E402

LME_PATH = "/Users/tima/.inkarus/bench/longmemeval/longmemeval_s_cleaned.json"


def tag_row(row, item):
    qid = row["id"]
    is_abs = qid.endswith("_abs")
    gold_ans = str(item["answer"])
    gold_sids = set(item.get("answer_session_ids", []))
    mounted = set(row.get("mounted", "").split())
    gold_hit = bool(gold_sids) and gold_sids.issubset(mounted)
    gold_any = bool(gold_sids & mounted)
    ans = extract_final_answer(row.get("answer", ""))
    wb = row.get("whiteboard", "").strip()
    ok = loose_match(gold_ans, ans, is_abs)

    if ok:
        tag = "PASS"
    elif is_abs:
        tag = "false_positive_abs"
    elif not gold_any:
        tag = "gold_not_mounted"
    elif not gold_hit:
        tag = "partial_gold_mounted"
    elif is_refusal(ans):
        tag = "over_refusal"
    elif row.get("arm") == "wb_archivist" and not wb:
        tag = "board_empty"
    else:
        tag = "wrong_answer"

    return {
        "id": qid,
        "qtype": item["question_type"],
        "is_abs": is_abs,
        "arm": row["arm"],
        "adapter": row.get("adapter", ""),
        "seed": row["seed"],
        "pass": ok,
        "tag": tag,
        "gold_hit": gold_hit,
        "gold_any": gold_any,
        "think_toks": row.get("think_toks", 0),
        "ans_toks": row.get("ans_toks", 0),
        "wall_s": row.get("wall_s", 0.0),
        "gold": gold_ans,
        "pred": ans[:240],
    }


def summarize(label, verdicts):
    n = len(verdicts)
    if n == 0:
        return
    ans_v = [v for v in verdicts if not v["is_abs"]]
    abs_v = [v for v in verdicts if v["is_abs"]]
    n_pass = sum(v["pass"] for v in verdicts)
    n_ans = sum(v["pass"] for v in ans_v)
    n_abs = sum(v["pass"] for v in abs_v)
    mnt_all = sum(v["gold_hit"] for v in ans_v)
    avg_th = sum(v["think_toks"] for v in verdicts) / n
    avg_s = sum(v["wall_s"] for v in verdicts) / n
    tags = collections.Counter(v["tag"] for v in verdicts)
    print(f"\n=== {label} (n={n}) ===")
    print(
        f"  Overall: {n_pass}/{n} ({100*n_pass/n:.1f}%) | "
        f"Ans: {n_ans}/{len(ans_v)} ({100*n_ans/max(1,len(ans_v)):.1f}%) | "
        f"Abs: {n_abs}/{len(abs_v)} | MntAll: {mnt_all}/{len(ans_v)} | "
        f"think={avg_th:.0f}t | wall={avg_s:.1f}s"
    )
    print("  Tags:", dict(tags))
    by_t = collections.defaultdict(list)
    for v in ans_v:
        by_t[v["qtype"]].append(v["pass"])
    for qt in sorted(by_t):
        arr = by_t[qt]
        print(f"    {qt:28}: {sum(arr):2}/{len(arr):2} ({100*sum(arr)/len(arr):5.1f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--ids", default="", help="optional comma-separated subset of question ids")
    ap.add_argument("--arm", default="both", choices=["both", "single_pass", "wb_archivist"])
    ap.add_argument("--out-verdicts", default="", help="optional JSONL path to save per-row verdicts")
    args = ap.parse_args()

    data = {x["question_id"]: x for x in json.load(open(LME_PATH))}
    keep_ids = set(args.ids.split(",")) if args.ids else None

    def load_rows(path):
        rows = [json.loads(l) for l in open(path) if l.strip()]
        if keep_ids:
            rows = [r for r in rows if r["id"] in keep_ids]
        if args.arm != "both":
            rows = [r for r in rows if r["arm"] == args.arm]
        return rows

    base_rows = load_rows(args.base)
    cand_rows = load_rows(args.cand)
    # Match paired keys (arm, id, seed)
    b_map = {(r["arm"], r["id"], r["seed"]): tag_row(r, data[r["id"]]) for r in base_rows if r["id"] in data}
    c_map = {(r["arm"], r["id"], r["seed"]): tag_row(r, data[r["id"]]) for r in cand_rows if r["id"] in data}
    common = sorted(set(b_map) & set(c_map))
    print(f"Paired rows: {len(common)} (base={len(b_map)}, cand={len(c_map)})")

    arms = sorted({k[0] for k in common})
    all_out = []
    for arm in arms:
        ks = [k for k in common if k[0] == arm]
        bv = [b_map[k] for k in ks]
        cv = [c_map[k] for k in ks]
        summarize(f"BASE [{arm}]", bv)
        summarize(f"CAND [{arm}]", cv)
        flips_up = [k for k in ks if not b_map[k]["pass"] and c_map[k]["pass"]]
        flips_dn = [k for k in ks if b_map[k]["pass"] and not c_map[k]["pass"]]
        print(f"  PAIRED FLIPS [{arm}]: +{len(flips_up)} gained, -{len(flips_dn)} lost (net {len(flips_up)-len(flips_dn):+d})")
        for k in flips_up:
            print(f"    [+] {k[1]} s={k[2]} ({b_map[k]['qtype']}): {b_map[k]['tag']} -> PASS")
        for k in flips_dn:
            print(f"    [-] {k[1]} s={k[2]} ({b_map[k]['qtype']}): PASS -> {c_map[k]['tag']}")
        for k in ks:
            all_out.append({"arm": arm, "id": k[1], "seed": k[2], "base": b_map[k], "cand": c_map[k]})

    if args.out_verdicts:
        os.makedirs(os.path.dirname(args.out_verdicts), exist_ok=True)
        with open(args.out_verdicts, "w") as f:
            for r in all_out:
                f.write(json.dumps(r) + "\n")
        print(f"\nSaved {len(all_out)} paired per-row verdicts to {args.out_verdicts}")


if __name__ == "__main__":
    main()
