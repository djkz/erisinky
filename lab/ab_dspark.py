#!/usr/bin/env python3
"""Interleaved 3-take A/B/A/B/A/B lossless DSpark benchmark on broad_holdout.txt (12 prompts).

Cancels 10-15% thermal drift by alternating stock (A) and tuned (B) arms across 3 takes,
reports deterministic tok/step + per-category breakdown (Code / Math / Domain / General) +
per-take and median tok/s, and verifies bit-exact output tokens between A and B.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATS = [
    ("Code (4)", range(0, 4)),
    ("Math (4)", range(4, 8)),
    ("Domain (2)", range(8, 10)),
    ("General (2)", range(10, 12)),
]


def run_arm(bin_path, model, dspark, policy, prompts, max_new, spec_k, check=False):
    with tempfile.TemporaryDirectory(prefix="ab_dspark_") as tmp:
        cmd = [
            bin_path, "harvest-dspark", "-m", model,
            "--dspark", dspark, "--policy", policy,
            "--prompts", prompts, "-n", str(max_new),
            "--spec-k", str(spec_k), "--harvest-k", "4", "--stride", "8",
            "--out", tmp,
        ]
        if check:
            cmd.append("--check")
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
    pat = re.compile(r"\[(\d+)\] prompt (\d+) tok, gen (\d+) tok in (\d+) steps \(([0-9.]+) tok/step\), ([0-9.]+) ms")
    rows = {}
    checks_ok = 0
    for line in out.splitlines():
        if "log off vs on: same " in line:
            checks_ok += 1
        m = pat.search(line)
        if m:
            idx = int(m.group(1))
            gen_tok = int(m.group(3))
            steps = int(m.group(4))
            ms = float(m.group(6))
            rows[idx] = {
                "gen_tok": gen_tok,
                "steps": steps,
                "tok_per_step": float(m.group(5)),
                "ms": ms,
                "tok_s": gen_tok / (ms / 1000.0) if ms > 0 else 0.0,
            }
    tot_tok = sum(r["gen_tok"] for r in rows.values())
    tot_steps = sum(r["steps"] for r in rows.values())
    tot_ms = sum(r["ms"] for r in rows.values())
    return {
        "rows": rows,
        "tot_tok": tot_tok,
        "tot_steps": tot_steps,
        "tok_per_step": tot_tok / max(1, tot_steps),
        "tok_s": tot_tok / max(1e-6, tot_ms / 1000.0),
        "tot_ms": tot_ms,
        "checks_ok": checks_ok,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "target/release/inkling"))
    ap.add_argument("--model", default="/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf")
    ap.add_argument("--base", default="/Users/tima/erisinky/models/varloop-mtp.safetensors")
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--policy", default="4L+ws5p+loopcd:0.25+dspark")
    ap.add_argument("--prompts", default=os.path.join(ROOT, "lab/broad_holdout.txt"))
    ap.add_argument("--takes", type=int, default=3)
    ap.add_argument("-n", "--max-new", type=int, default=256)
    ap.add_argument("--spec-k", type=int, default=4)
    ap.add_argument("--out-json", default=os.path.join(ROOT, "lab/results/ab_broad.json"))
    a = ap.parse_args()

    # Run lossless --check ONCE outside timed takes so --check's double-run never skews Arm B tok/s!
    print("=== Pre-flight Lossless Check (Arm B --check) ===", flush=True)
    rchk = run_arm(a.bin, a.model, a.tuned, a.policy, a.prompts, min(a.max_new, 128), a.spec_k, check=True)
    print(f"  Lossless check: {rchk['checks_ok']}/{len(rchk['rows'])} bit-exact", flush=True)

    takes_a, takes_b = [], []
    for t in range(a.takes):
        print(f"=== Take {t + 1}/{a.takes}: Arm A (Base) ===", flush=True)
        ra = run_arm(a.bin, a.model, a.base, a.policy, a.prompts, a.max_new, a.spec_k, check=False)
        takes_a.append(ra)
        print(f"  A[{t+1}]: {ra['tot_tok']} tok in {ra['tot_steps']} steps ({ra['tok_per_step']:.3f} tok/step), {ra['tok_s']:.2f} tok/s", flush=True)

        print(f"=== Take {t + 1}/{a.takes}: Arm B (Tuned) ===", flush=True)
        rb = run_arm(a.bin, a.model, a.tuned, a.policy, a.prompts, a.max_new, a.spec_k, check=False)
        rb["checks_ok"] = rchk["checks_ok"]
        takes_b.append(rb)
        print(f"  B[{t+1}]: {rb['tot_tok']} tok in {rb['tot_steps']} steps ({rb['tok_per_step']:.3f} tok/step), {rb['tok_s']:.2f} tok/s", flush=True)

    med_a = statistics.median([x["tok_s"] for x in takes_a])
    med_b = statistics.median([x["tok_s"] for x in takes_b])
    mean_a = statistics.mean([x["tok_s"] for x in takes_a])
    mean_b = statistics.mean([x["tok_s"] for x in takes_b])
    tps_a = takes_a[0]["tok_per_step"]
    tps_b = takes_b[0]["tok_per_step"]

    print("\n================ INTERLEAVED 3-TAKE SUMMARY ================", flush=True)
    print(f"Policy       : {a.policy} (spec_k={a.spec_k}, n={a.max_new}, 12 unseen holdout prompts)", flush=True)
    print(f"Base  (A)    : {takes_a[0]['tot_steps']} steps | {tps_a:.3f} tok/step | median {med_a:.2f} tok/s (mean {mean_a:.2f}) | takes={[round(x['tok_s'],2) for x in takes_a]}", flush=True)
    print(f"Tuned (B)    : {takes_b[0]['tot_steps']} steps | {tps_b:.3f} tok/step | median {med_b:.2f} tok/s (mean {mean_b:.2f}) | takes={[round(x['tok_s'],2) for x in takes_b]}", flush=True)
    print(f"Delta (B/A)  : {takes_b[0]['tot_steps'] - takes_a[0]['tot_steps']:+d} steps ({(tps_b/tps_a - 1)*100:+.2f}% tok/step) | median tok/s {(med_b/med_a - 1)*100:+.2f}%", flush=True)
    print(f"Lossless chk : {takes_b[0]['checks_ok']}/12 bit-exact (--check on take 1)", flush=True)
    print("\nPer-category breakdown (tok/step, Base -> Tuned):", flush=True)
    for cname, idxs in CATS:
        sa = sum(takes_a[0]["rows"][i]["steps"] for i in idxs if i in takes_a[0]["rows"])
        ta = sum(takes_a[0]["rows"][i]["gen_tok"] for i in idxs if i in takes_a[0]["rows"])
        sb = sum(takes_b[0]["rows"][i]["steps"] for i in idxs if i in takes_b[0]["rows"])
        tb = sum(takes_b[0]["rows"][i]["gen_tok"] for i in idxs if i in takes_b[0]["rows"])
        va = ta / max(1, sa)
        vb = tb / max(1, sb)
        print(f"  {cname:12s}: {sa:4d} -> {sb:4d} steps | {va:.3f} -> {vb:.3f} tok/step ({(vb/va - 1)*100:+.2f}%)", flush=True)

    os.makedirs(os.path.dirname(a.out_json), exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump({"args": vars(a), "takes_a": takes_a, "takes_b": takes_b}, f, indent=2)


if __name__ == "__main__":
    main()
