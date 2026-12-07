#!/usr/bin/env python3
"""Evaluate 24-question x 2-seed 2-hop Archivist Recall A/B/C on real mounted memory.db episodes.

Uses single-load `target/release/examples/eval_batch_api` over `inkling::api::Inkling`
so we run the EXACT production policy (`4L+ws5p+dspark+loopcd:0.25`) + tuned DSpark
(`varloop-mtp-scale300-best-acc.safetensors`) with zero per-prompt reload overhead.

Arms (interleaved per question x 2 seeds = 48 evals/arm):
  Arm A (direct):       Standard concise recall prompt, zero-think (prefilled `<|content_text|>`).
  Arm B (archivist):    Structured Extract ([ep_id] facts side-by-side into live SWA) -> Join -> Answer, zero-think.
  Arm C (direct_think): Direct prompt with low thinking + `+dyn_think` (reference upper/latency bound).
"""
import argparse
import collections
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SYS_DIRECT = (
    "You are answering a question from mounted session memory episodes. "
    "Answer directly and concisely using only the provided episodes."
)

SYS_ARCHIVIST = (
    "You are the Archivist. The question requires combining facts from MULTIPLE separate memory episodes. "
    "Always follow this exact 3-step format:\n"
    "EVIDENCE:\n"
    "- [ep_id]: exact relevant fact/number/identifier\n"
    "- [ep_id]: exact relevant fact/number/identifier\n"
    "JOIN: combine, compare, compute any delta, or resolve supersession between the extracted facts.\n"
    "ANSWER: concise final answer including the exact numbers/identifiers."
)


def grade(text: str, item: dict) -> dict:
    def all_match(pats):
        return all(re.search(p, text, re.I | re.S) is not None for p in pats)

    a_ok = all_match(item["check_a"])
    b_ok = all_match(item["check_b"])
    j_ok = all_match(item["check_join"])
    return {"a_ok": a_ok, "b_ok": b_ok, "join_ok": j_ok, "full_ok": a_ok and b_ok and j_ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "target/release/examples/eval_batch_api"))
    ap.add_argument("--model", default="/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf")
    ap.add_argument("--dspark", default=os.path.join(ROOT, "lab/results/varloop-mtp-scale300-best-acc.safetensors"))
    ap.add_argument("--bench", default=os.path.join(ROOT, "lab/archivist_2hop_bench.json"))
    ap.add_argument("--policy", default="4L+ws5p+dspark+loopcd:0.25")
    ap.add_argument("--think-policy", default="4L+ws5p+dspark+loopcd:0.25+dyn_think")
    ap.add_argument("--seeds", default="101,202")
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--think-max-new", type=int, default=1536)
    ap.add_argument("--no-think-arm", action="store_true")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--spec-k", type=int, default=0)
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--out", default=os.path.join(ROOT, "lab/results/archivist_ab.json"))
    ap.add_argument("--reuse-raw", default="", help="Skip inference and re-grade an existing JSONL output")
    a = ap.parse_args()

    items = json.load(open(a.bench))[: a.limit]
    item_by_id = {it["id"]: it for it in items}
    seeds = [int(x) for x in a.seeds.split(",")]
    arm_names = ["direct", "archivist"] + ([] if a.no_think_arm else ["direct_think"])

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    raw_jsonl = a.reuse_raw or (a.out.replace(".json", ".raw.jsonl"))
    jobs_file = a.out.replace(".json", ".jobs")

    if not a.reuse_raw:
        records = []
        for seed in seeds:
            for it in items:
                up = f"MOUNTED MEMORY EPISODES:\n\n{it['mounted_text']}\n\nQUESTION:\n{it['question']}"
                arm_specs = [
                    ("direct", a.policy, "nothink", a.max_new, SYS_DIRECT),
                    ("archivist", a.policy, "nothink", a.max_new, SYS_ARCHIVIST),
                ]
                if not a.no_think_arm:
                    arm_specs.append(("direct_think", a.think_policy, "low", a.think_max_new, SYS_DIRECT))
                for arm, pol, eff, mn, sp in arm_specs:
                    jid = f"{arm}::{it['id']}"
                    fields = [jid, pol, eff, str(seed), str(a.temp), str(mn), sp, up]
                    assert all("\0" not in f and "\x1e" not in f for f in fields)
                    records.append("\0".join(fields))
        with open(jobs_file, "w") as f:
            f.write("\x1e".join(records) + "\x1e")

        cmd = [
            a.bin,
            "-m", a.model,
            "--dspark", a.dspark,
            "--ctx", str(a.ctx),
            "--spec-k", str(a.spec_k),
            "--jobs", jobs_file,
            "--out", raw_jsonl,
        ]
        print(f"Running {len(records)} jobs ({len(items)} Q x {len(seeds)} seeds x {len(arm_names)} arms) via eval_batch_api...", flush=True)
        rc = subprocess.call(cmd)
        if rc != 0:
            sys.exit(rc)

    results = {arm: [] for arm in arm_names}
    with open(raw_jsonl) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            arm, qid = row["id"].split("::", 1)
            if arm not in results:
                continue
            it = item_by_id[qid]
            g = grade(row["answer"], it)
            results[arm].append({
                "id": qid,
                "type": it["type"],
                "seed": row["seed"],
                "prompt_toks": row["prompt_toks"],
                "gen_toks": row["gen_toks"],
                "prefill_ms": row["prefill_ms"],
                "gen_ms": row["gen_ms"],
                "tps": row["tps"],
                "avg_loops": row["avg_loops"],
                **g,
                "answer": row["answer"],
            })

    by_pair = {}
    for arm in arm_names:
        for r in results[arm]:
            by_pair.setdefault((r["seed"], r["id"]), {})[arm] = r
    for (seed, qid), pair in by_pair.items():
        parts = []
        for arm in arm_names:
            r = pair[arm]
            tag = "PASS" if r["full_ok"] else "FAIL"
            parts.append(f"{arm[:6]}={tag}(A={int(r['a_ok'])} B={int(r['b_ok'])} J={int(r['join_ok'])}) {r['gen_toks']:3d}t")
        print(f"[s={seed}] {qid:32s} ({pair['direct']['type']:12s}) | " + " | ".join(parts), flush=True)

    print("\n================ 2-HOP ARCHIVIST RECALL A/B SUMMARY ================", flush=True)
    summary = {}
    for arm in arm_names:
        rs = results[arm]
        n = len(rs)
        full = sum(r["full_ok"] for r in rs)
        a_ok = sum(r["a_ok"] for r in rs)
        b_ok = sum(r["b_ok"] for r in rs)
        both_no_join = sum((r["a_ok"] and r["b_ok"] and not r["join_ok"]) for r in rs)
        one_only = sum((r["a_ok"] != r["b_ok"]) for r in rs)
        neither = sum((not r["a_ok"] and not r["b_ok"]) for r in rs)
        tot_toks = sum(r["gen_toks"] for r in rs)
        tot_ms = sum(r["gen_ms"] for r in rs)
        tps = tot_toks / (tot_ms / 1000.0) if tot_ms > 0 else 0.0
        avg_toks = tot_toks / max(1, n)
        avg_ms = tot_ms / max(1, n)
        summary[arm] = {
            "n": n, "full": full, "full_pct": round(full / n * 100, 1),
            "fact_a": a_ok, "fact_b": b_ok,
            "one_only": one_only, "both_no_join": both_no_join, "neither": neither,
            "avg_gen_toks": round(avg_toks, 1), "avg_gen_ms": round(avg_ms, 1), "tps": round(tps, 2),
        }
        print(
            f"  {arm:13s}: FULL={full:2d}/{n} ({full/n*100:5.1f}%) | "
            f"FactA={a_ok:2d}/{n} FactB={b_ok:2d}/{n} | 1-fact-only={one_only:2d} | "
            f"both-seen-bad-join={both_no_join:2d} | neither={neither:2d} | "
            f"avg {avg_toks:5.1f} tok ({avg_ms/1000:.2f}s @ {tps:.1f} tok/s)",
            flush=True,
        )

    print("\n  By question type:", flush=True)
    by_type = collections.defaultdict(lambda: {arm: [0, 0] for arm in arm_names})
    for arm in arm_names:
        for r in results[arm]:
            by_type[r["type"]][arm][0] += int(r["full_ok"])
            by_type[r["type"]][arm][1] += 1
    for t, d in sorted(by_type.items()):
        line = " | ".join(
            f"{arm}={d[arm][0]:2d}/{d[arm][1]} ({d[arm][0]/d[arm][1]*100:5.1f}%)" for arm in arm_names
        )
        print(f"    {t:16s}: {line}", flush=True)

    with open(a.out, "w") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)
    print(f"\nSaved detailed results -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
