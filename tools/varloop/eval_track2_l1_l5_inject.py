#!/usr/bin/env python3
"""Track 2 Controlled Verification: Shared .zrk Repo Index + 1L-Inject -> 5L-Ramp A/B.

Tests whether:
1. Pre-indexed multi-file repo slabs (`<<< KV_MOUNT ... >>>`) persist in a shared `.zrk`
   store (`ERISINKY_IKV_SHARED_DIR`) and Zero-RoPE paste across seats with `pasted > 0`
   and large prefill speedup.
2. Packing repo slabs at `1L` (`ERISINKY_IKV_PACK_LOOPS=1`, 4x cheaper prefill) preserves
   exact cross-file comprehension when injected into a `4L` seat.
3. Ramping to `5L` post-KV-insert (`ERISINKY_5L_BURST_TOKS=16/32`) measurably improves
   extraction & cross-file synthesis over `5L=OFF` (`ERISINKY_NO_5L_BURST=1`).

100% deterministic (`temp=0.0`, `seed=42`), zero pretraining contamination (all 8 questions
reference freshly authored constants/guards across 4 live repo files).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop")
INKLING = ROOT / "target/release/inkling"
MODEL = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf"
DSPARK = "/Users/tima/erisinky/models/varloop-mtp.safetensors"
BASE_POLICY = "4L+ws5p+dspark+loopcd:0.25+dyn_think+l17_ctrl:0.0:0.0:0.985:4096:0:4:512:64+fast_emit"


def slice_lines(path: Path, start: int, end: int) -> str:
    ls = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(ls[start - 1 : end])


def build_repo_mount_block() -> str:
    """Mount 4 connected repo files verbatim inside <<< KV_MOUNT ... >>> delimiters (~6K-8K tok)."""
    files = [
        ("/app/tools/varloop/best_profiles.py", slice_lines(ROOT / "tools/varloop/best_profiles.py", 1, 80)),
        ("/app/src/kv_share_head.rs", slice_lines(ROOT / "src/kv_share.rs", 1, 40) + "\n// ...\n" + slice_lines(ROOT / "src/kv_share.rs", 3240, 3555)),
        ("/app/src/varloop_bench_hooks.rs", slice_lines(ROOT / "src/varloop_bench.rs", 1465, 1680) + "\n// ...\n" + slice_lines(ROOT / "src/varloop_bench.rs", 2385, 2445) + "\n// ...\n" + slice_lines(ROOT / "src/varloop_bench.rs", 2565, 2595) + "\n// ...\n" + slice_lines(ROOT / "src/varloop_bench.rs", 3130, 3210)),
        ("/app/tools/varloop/swe_oracle_check.py", slice_lines(ROOT / "tools/varloop/swe_oracle.py", 1150, 1215) + "\n# ...\n" + slice_lines(ROOT / "tools/varloop/swe_oracle.py", 5045, 5110)),
    ]
    parts = ["[ORACLE GRAPH + FULL CODEBASE MOUNT — DO NOT RELOAD]"]
    for fpath, body in files:
        parts.append(f"<<< KV_MOUNT {fpath} >>>\n{body}\n<<< END_KV_MOUNT {fpath} >>>")
    return "\n\n".join(parts)


QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "q1_sheriff_metrics",
        "q": "From best_profiles.py, give the exact rev percentage, greenFP percentage, redLoc value, and swe profile ctx size.",
        "checks": [["95.8"], ["0.0"], ["0.91"], ["98304"]],
    },
    {
        "id": "q2_kv_share_constants",
        "q": "From kv_share_head.rs, state the exact integer values of KV_BLK, N_SWA_SLOTS, N_FULL_SLOTS, CHECK_LAYER_SLOT, and name all 3 KV_SHARE_KERNELS.",
        "checks": [["32"], ["40"], ["8"], ["5"], ["k_attn_master_diff_b"], ["k_kv_diff_extract"], ["k_kvcomm_apply_offset"]],
    },
    {
        "id": "q3_zrk_format",
        "q": "From kv_share_head.rs, what is the 4-byte binary magic header for .zrk files, the minimum raw header length in bytes checked in read_disk, and the filename pattern used by disk_path?",
        "checks": [["zrk1"], ["56"], [".zrk"]],
    },
    {
        "id": "q4_burst_env_vars",
        "q": "From varloop_bench_hooks.rs, name the 3 ERISINKY_ environment variables controlling shared disk .zrk directory, pack loop depth, and 5L burst token count, plus the default 5L burst token count.",
        "checks": [["erisinky_ikv_shared_dir"], ["erisinky_ikv_pack_loops"], ["erisinky_5l_burst_toks"], ["4"]],
    },
    {
        "id": "q5_oracle_exit5",
        "q": "From swe_oracle_check.py, which pytest return code sets no_tests_collected = True, and what happens to mutation testing in cmd == 'check' when no_tests_collected is True?",
        "checks": [["5"], ["skip", "0"]],
    },
    {
        "id": "q6_crossfile_mount_dedup",
        "q": "Cross-file (best_profiles.py + varloop_bench_hooks.rs): What is the swe profile's default mount_budget, and what exact bracketed stderr tag does varloop_bench_hooks.rs print when a pure read-only bash cat hits files_in_kv?",
        "checks": [["18000"], ["swe-bash-cat-dedup"]],
    },
    {
        "id": "q7_crossfile_l1_to_l5",
        "q": "Cross-file (kv_share_head.rs + varloop_bench_hooks.rs): When ERISINKY_IKV_PACK_LOOPS=1 packs a KV_MOUNT block at 1L, what Engine method mirrors Pass 0 KV up to n_loops, and what src_pass index is mirrored up to 5 for the Turn-0 5L integration burst?",
        "checks": [["mirror_pass_kv_cs_range"], ["3"]],
    },
    {
        "id": "q8_crossfile_deadline_probe",
        "q": "Cross-file (best_profiles.py + varloop_bench_hooks.rs): At how many tool_calls with zero /app edits does swe-first-edit-deadline first fire, what ratio of swe_time_budget_s guards has_time_for_probe, and what exec_cap is set in SWE_BEST_POLICY?",
        "checks": [["10"], ["3/4", "75%", "4 < b * 3", "4<b*3"], ["2048"]],
    },
]


def grade_answer(ans: str, checks: list[list[str]]) -> tuple[bool, int, int]:
    low = ans.lower()
    hits = 0
    for group in checks:
        if any(tok.lower() in low for tok in group):
            hits += 1
    return hits == len(checks), hits, len(checks)


def run_arm(
    name: str,
    mount_block: str,
    *,
    effort: str,
    env_extra: dict[str, str],
    max_new: int = 384,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"track2_{name}_") as td:
        tsv = Path(td) / "prompts.tsv"
        rows = []
        for q in QUESTIONS:
            prompt = (
                f"{mount_block}\n\n"
                f"Answer concisely and accurately using ONLY the mounted code above. "
                f"Include every exact identifier, constant, and number asked for.\n\n"
                f"Question: {q['q']}"
            )
            flat = prompt.replace("\t", " ").replace("\n", "\\n")
            rows.append(f"{q['id']}\t{flat}")
        tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")

        cmd = [
            str(INKLING),
            "varloop-bench",
            "-m", MODEL,
            "--dspark", DSPARK,
            "-c", "32768",
            "-n", str(max_new),
            "--effort", effort,
            "--temp", "0.0",
            "--seed", "42",
            "--prompts", str(tsv),
            "--policy", BASE_POLICY,
            "--eris", "none",
        ]
        env = os.environ.copy()
        env.update(env_extra)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=900)
        wall = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"Arm {name} failed (rc={proc.returncode}): {proc.stderr[-800:]}")

        # Parse [swe-turn0-ikv ...] and [swe-5l-burst ...] telemetry from stderr
        turn0_lines = re.findall(
            r"\[swe-turn0-ikv total=(\d+) pasted=(\d+) cached=(\d+) pack_l=(\d+) \(([0-9.]+)ms\)\]",
            proc.stderr,
        )
        burst_lines = re.findall(r"\[swe-5l-burst [^\]]+\]", proc.stderr)

        # Parse JSONL or TSV outputs from stdout
        results_by_id: dict[str, str] = {}
        prefill_ms_list: list[float] = []
        for ln in proc.stdout.splitlines():
            ln_s = ln.strip()
            if not ln_s.startswith("{"):
                continue
            try:
                obj = json.loads(ln_s)
            except Exception:
                continue
            qid = obj.get("id") or obj.get("prompt_id")
            if qid:
                txt = obj.get("text") or obj.get("output") or obj.get("answer") or ""
                if "<|content_text|>" in txt:
                    txt = txt.rsplit("<|content_text|>", 1)[-1]
                txt = txt.split("<|end_message|>")[0].strip()
                results_by_id[qid] = txt
                if "prefill_ms" in obj:
                    prefill_ms_list.append(float(obj["prefill_ms"]))

        per_q = []
        strict_pass = 0
        total_hits = 0
        total_checks = 0
        for q in QUESTIONS:
            ans = results_by_id.get(q["id"], "")
            ok, h, n = grade_answer(ans, q["checks"])
            strict_pass += int(ok)
            total_hits += h
            total_checks += n
            per_q.append({"id": q["id"], "ok": ok, "hits": h, "checks": n, "answer": ans[:400]})

        pasted_sum = sum(int(x[1]) for x in turn0_lines)
        cached_sum = sum(int(x[2]) for x in turn0_lines)
        avg_pf = (
            sum(float(x[4]) for x in turn0_lines) / len(turn0_lines)
            if turn0_lines
            else (sum(prefill_ms_list) / len(prefill_ms_list) if prefill_ms_list else 0.0)
        )
        return {
            "arm": name,
            "effort": effort,
            "wall_s": round(wall, 2),
            "avg_prefill_ms": round(avg_pf, 1),
            "turn0_events": len(turn0_lines),
            "pasted_toks_total": pasted_sum,
            "cached_new_total": cached_sum,
            "burst_events": len(burst_lines),
            "strict_pass": strict_pass,
            "total_q": len(QUESTIONS),
            "fact_recall": round(total_hits / max(total_checks, 1), 4),
            "per_q": per_q,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Track 2 Controlled A/B: Shared .zrk + 1L-Inject -> 5L-Ramp")
    ap.add_argument("--effort", default="0", help="Thinking effort ('0' tests pure zero-think KV-vein extraction; '0.25' tests short CoT)")
    ap.add_argument("--arms", default="A,B,C,D,E,F", help="Comma-separated arms to run (A..F)")
    ap.add_argument("--dry-run", action="store_true", help="Build mount block and verify prompt/questions without running GPU")
    ap.add_argument("--out", default=str(ROOT / "runs/sheriff_4l_v2/track2_l1_l5_ab.json"))
    args = ap.parse_args()

    mount_block = build_repo_mount_block()
    n_mounts = sum(1 for ln in mount_block.splitlines() if ln.startswith("<<< KV_MOUNT ") and ln.endswith(" >>>"))
    print(f"[track2] mounted {n_mounts} repo files ({len(mount_block):,} chars, ~{len(mount_block)//4:,} est toks), {len(QUESTIONS)} cross-file questions")
    if args.dry_run:
        for q in QUESTIONS:
            print(f"  - {q['id']}: {len(q['checks'])} checks")
        print("[track2] dry-run OK (zero GPU used)")
        return

    want = {x.strip().upper() for x in args.arms.split(",") if x.strip()}
    zrk_4l = Path("/tmp/track2_zrk_4l")
    zrk_1l = Path("/tmp/track2_zrk_1l")
    if "B" in want or "C" in want:
        shutil.rmtree(zrk_4l, ignore_errors=True)
        zrk_4l.mkdir(parents=True, exist_ok=True)
    if "D" in want or "E" in want or "F" in want:
        shutil.rmtree(zrk_1l, ignore_errors=True)
        zrk_1l.mkdir(parents=True, exist_ok=True)

    arm_specs = [
        ("A", "A_raw_4l_no5l", {"ERISINKY_NO_5L_BURST": "1", "ERISINKY_IKV_SHARED_DIR": ""}),
        ("B", "B_zrk4l_paste_no5l", {"ERISINKY_NO_5L_BURST": "1", "ERISINKY_IKV_SHARED_DIR": str(zrk_4l), "ERISINKY_IKV_PACK_LOOPS": "4"}),
        ("C", "C_zrk4l_paste_5l16", {"ERISINKY_NO_5L_BURST": "0", "ERISINKY_5L_BURST_TOKS": "16", "ERISINKY_IKV_SHARED_DIR": str(zrk_4l), "ERISINKY_IKV_PACK_LOOPS": "4"}),
        ("D", "D_zrk1l_inject_no5l", {"ERISINKY_NO_5L_BURST": "1", "ERISINKY_IKV_SHARED_DIR": str(zrk_1l), "ERISINKY_IKV_PACK_LOOPS": "1"}),
        ("E", "E_zrk1l_inject_5l16", {"ERISINKY_NO_5L_BURST": "0", "ERISINKY_5L_BURST_TOKS": "16", "ERISINKY_IKV_SHARED_DIR": str(zrk_1l), "ERISINKY_IKV_PACK_LOOPS": "1"}),
        ("F", "F_zrk1l_inject_5l32", {"ERISINKY_NO_5L_BURST": "0", "ERISINKY_5L_BURST_TOKS": "32", "ERISINKY_IKV_SHARED_DIR": str(zrk_1l), "ERISINKY_IKV_PACK_LOOPS": "1"}),
    ]

    report = []
    for code, name, env_extra in arm_specs:
        if code not in want:
            continue
        print(f"\n=== Running {name} (effort={args.effort}) ===")
        res = run_arm(name, mount_block, effort=args.effort, env_extra=env_extra)
        print(
            f"  -> {res['strict_pass']}/{res['total_q']} strict | fact={res['fact_recall']*100:.1f}% | "
            f"avg_pf={res['avg_prefill_ms']}ms | pasted={res['pasted_toks_total']} | "
            f"bursts={res['burst_events']} | wall={res['wall_s']}s"
        )
        report.append(res)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[track2] saved -> {out_path}")


if __name__ == "__main__":
    main()
