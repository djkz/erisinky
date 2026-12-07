#!/usr/bin/env python3
"""Evaluate Span-Level 4L <-> 5L Escalation (l17_ctrl on 5L) vs Plain 4L on 20 hard math problems x 2 seeds.

Dataset (20 verifiable problems x 2 seeds = 40 evals/arm, 80 total runs):
  - 10 AIME 2025 problems (aime25.json[0:10], exact integer answers 0..999)
  - 10 MATH-500 Level 4 & Level 5 problems (math_mix25.json L4 + L5)

Arms (interleaved per problem for fair tok/s):
  - Arm A (plain_4L):  4L+ws5p+dspark+loopcd:0.25+dyn_think
  - Arm B (span_4L5L): 5L+ws5p+dspark+loopcd:0.25+dyn_think+l17_ctrl
Both use our tuned DSpark checkpoint (varloop-mtp-scale300-best-acc.safetensors).
"""
import argparse
import fractions
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = "/Users/tima/erisinky/experiments/erisinky-turbo-varloop/benchmarks"

SYS_MATH = (
    "Solve the math problem step by step. "
    "Put your final answer inside \\boxed{...}."
)


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        # fallback: last standalone number/expression
        m = re.findall(r"(?:final answer is|answer is|answer:)\s*\$?([^\n.$]+)\$?", text, re.I)
        return m[-1].strip() if m else ""
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        c = text[i]
        if c == "{":
            depth += 1
            out.append(c)
        elif c == "}":
            depth -= 1
            if depth > 0:
                out.append(c)
        else:
            out.append(c)
        i += 1
    return "".join(out).strip()


def norm_math(s: str) -> str:
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("$", "").replace("%", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\frac([0-9])([0-9])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\s+", "", s)
    # Strip trailing degree marker if both or normalized
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("°", "")
    # Strip leading zeros on pure integers (AIME 042 == 42)
    if re.fullmatch(r"[+-]?0*[0-9]+", s):
        s = str(int(s))
    return s


def try_fraction(s: str):
    n = norm_math(s)
    m = re.fullmatch(r"([+-]?)\\frac\{([+-]?[0-9]+)\}\{([+-]?[0-9]+)\}", n)
    if m:
        sign = -1 if m.group(1) == "-" else 1
        return fractions.Fraction(sign * int(m.group(2)), int(m.group(3)))
    if re.fullmatch(r"[+-]?[0-9]+/[0-9]+", n):
        return fractions.Fraction(n)
    if re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", n):
        return fractions.Fraction(n)
    return None


def answers_match(pred_raw: str, gold_raw: str) -> bool:
    p = norm_math(pred_raw)
    g = norm_math(gold_raw)
    if not p:
        return False
    if p == g:
        return True
    fp, fg = try_fraction(p), try_fraction(g)
    if fp is not None and fg is not None and fp == fg:
        return True
    # Try sympy if installed
    try:
        import sympy as sp
        from sympy.parsing.latex import parse_latex
        ep = parse_latex(pred_raw.strip())
        eg = parse_latex(gold_raw.strip())
        if sp.simplify(ep - eg) == 0:
            return True
    except Exception:
        pass
    return False


def load_problems(n_aime: int, n_math: int):
    aime = json.load(open(os.path.join(BENCH_DIR, "aime25.json")))[:n_aime]
    mm = json.load(open(os.path.join(BENCH_DIR, "math_mix25.json")))
    hard = [x for x in mm if x.get("level", 0) >= 4][:n_math]
    probs = []
    for x in aime:
        probs.append({
            "id": f"aime25_{x['id']}",
            "suite": "aime25",
            "problem": x["problem"],
            "answer": str(x["answer"]).strip(),
        })
    for x in hard:
        probs.append({
            "id": x["id"],
            "suite": f"math_L{x['level']}",
            "problem": x["problem"],
            "answer": str(x["answer"]).strip(),
        })
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "target/release/examples/eval_batch_api"))
    ap.add_argument("--model", default="/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf")
    ap.add_argument("--dspark", default=os.path.join(ROOT, "lab/results/varloop-mtp-scale300-best-acc.safetensors"))
    ap.add_argument("--policy-a", default="4L+ws5p+dspark+loopcd:0.25+dyn_think")
    ap.add_argument("--policy-b", default="5L+ws5p+dspark+loopcd:0.25+dyn_think+l17_ctrl")
    ap.add_argument("--n-aime", type=int, default=10)
    ap.add_argument("--n-math", type=int, default=10)
    ap.add_argument("--seeds", default="101,202")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--max-new", type=int, default=8192)
    ap.add_argument("--ctx", type=int, default=12288)
    ap.add_argument("--spec-k", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "lab/results/span45_ab.json"))
    ap.add_argument("--reuse-raw", default="")
    a = ap.parse_args()

    probs = load_problems(a.n_aime, a.n_math)
    prob_by_id = {p["id"]: p for p in probs}
    seeds = [int(x) for x in a.seeds.split(",")]

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    raw_jsonl = a.reuse_raw or a.out.replace(".json", ".raw.jsonl")
    jobs_file = a.out.replace(".json", ".jobs")

    if not a.reuse_raw:
        records = []
        for seed in seeds:
            for idx, p in enumerate(probs):
                # Alternate A/B vs B/A across problems so thermal drift cancels completely!
                arms = [("plain_4L", a.policy_a), ("span_4L5L", a.policy_b)]
                if idx % 2 == 1:
                    arms = list(reversed(arms))
                for arm, pol in arms:
                    jid = f"{arm}::{p['id']}"
                    fields = [
                        jid, pol, a.effort, str(seed), str(a.temp), str(a.max_new),
                        SYS_MATH, p["problem"],
                    ]
                    assert all("\0" not in f and "\x1e" not in f for f in fields)
                    records.append("\0".join(fields))
        with open(jobs_file, "w") as f:
            f.write("\x1e".join(records) + "\x1e")

        cmd = [
            a.bin, "-m", a.model, "--dspark", a.dspark,
            "--ctx", str(a.ctx), "--spec-k", str(a.spec_k),
            "--jobs", jobs_file, "--out", raw_jsonl,
        ]
        print(f"Running {len(records)} jobs ({len(probs)} probs x {len(seeds)} seeds x 2 arms)...", flush=True)
        rc = subprocess.call(cmd)
        if rc != 0:
            sys.exit(rc)

    results = {"plain_4L": [], "span_4L5L": []}
    with open(raw_jsonl) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            arm, pid = row["id"].split("::", 1)
            p = prob_by_id[pid]
            pred = extract_boxed(row["answer"])
            # Fallback to full_text only if answer empty? No — truncated runs without final answer must fail!
            ok = answers_match(pred, p["answer"])
            results[arm].append({
                "id": pid,
                "suite": p["suite"],
                "seed": row["seed"],
                "gold": p["answer"],
                "pred": pred,
                "ok": ok,
                "truncated": (row["answer"] == ""),
                "gen_toks": row["gen_toks"],
                "gen_ms": row["gen_ms"],
                "re_prefill_ms": row["re_prefill_ms"],
                "tps": row["tps"],
                "avg_loops": row["avg_loops"],
                "drops": row["drops"],
                "spikes": row["spikes"],
                "hb_started": row["hb_started"],
                "hb_ret": row["hb_ret"],
                "hb_pro": row["hb_pro"],
            })

    by_pair = {}
    for arm in ("plain_4L", "span_4L5L"):
        for r in results[arm]:
            by_pair.setdefault((r["seed"], r["id"]), {})[arm] = r

    for (seed, pid), pair in by_pair.items():
        da, db = pair["plain_4L"], pair["span_4L5L"]
        print(
            f"[s={seed}] {pid:16s} (gold={da['gold']:10s}) | "
            f"4L={'PASS' if da['ok'] else 'FAIL'}({da['pred'][:10]:10s}) {da['gen_toks']:4d}t {da['tps']:4.1f}/s | "
            f"4L<->5L={'PASS' if db['ok'] else 'FAIL'}({db['pred'][:10]:10s}) {db['gen_toks']:4d}t {db['tps']:4.1f}/s "
            f"avgL={db['avg_loops']:.2f} spk={db['spikes']} drp={db['drops']} hb={db['hb_started']}/{db['hb_pro']}",
            flush=True,
        )

    print("\n================ SPAN 4L <-> 5L ESCALATION A/B SUMMARY ================", flush=True)
    summary = {}
    for arm in ("plain_4L", "span_4L5L"):
        rs = results[arm]
        n = len(rs)
        ok = sum(r["ok"] for r in rs)
        trunc = sum(r["truncated"] for r in rs)
        tot_toks = sum(r["gen_toks"] for r in rs)
        tot_ms = sum(r["gen_ms"] + r["re_prefill_ms"] for r in rs)
        tot_loop_toks = sum(r["gen_toks"] * r["avg_loops"] for r in rs)
        avg_l = tot_loop_toks / max(1, tot_toks)
        tps = tot_toks / (tot_ms / 1000.0) if tot_ms > 0 else 0.0
        spikes = sum(r["spikes"] for r in rs)
        drops = sum(r["drops"] for r in rs)
        hb_s = sum(r["hb_started"] for r in rs)
        hb_p = sum(r["hb_pro"] for r in rs)
        summary[arm] = {
            "n": n, "ok": ok, "acc_pct": round(ok / n * 100, 1),
            "truncated": trunc,
            "avg_toks": round(tot_toks / max(1, n), 1),
            "tps": round(tps, 2),
            "avg_loops": round(avg_l, 3),
            "spikes": spikes, "drops": drops, "hb_started": hb_s, "hb_pro": hb_p,
        }
        print(
            f"  {arm:10s}: PASS={ok:2d}/{n} ({ok/n*100:5.1f}%) | trunc={trunc} | "
            f"avg_toks={tot_toks/max(1,n):6.1f} | eff_tps={tps:5.2f} tok/s | avgL={avg_l:.3f} | "
            f"spikes={spikes} drops={drops} hb_start={hb_s} hb_pro={hb_p}",
            flush=True,
        )

    # Suite breakdown
    print("\n  By suite:", flush=True)
    for suite in sorted(set(p["suite"] for p in probs)):
        ra = [r for r in results["plain_4L"] if r["suite"] == suite]
        rb = [r for r in results["span_4L5L"] if r["suite"] == suite]
        print(
            f"    {suite:10s}: plain_4L={sum(r['ok'] for r in ra):2d}/{len(ra)} | "
            f"span_4L5L={sum(r['ok'] for r in rb):2d}/{len(rb)}",
            flush=True,
        )

    with open(a.out, "w") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)
    print(f"\nSaved detailed results -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
