#!/usr/bin/env python3
"""Round 4C Swarm & Executable Red-Green Council GRPO Rollout Collector (Q8_HYBRID 4L VarLoop).

100% ZERO BENCHMARK CONTAMINATION: uses ONLY synthetic multi-file repos from
`collect_round4a_rollouts.build_synthetic_repos()` + `collect_round4b_rollouts.build_extra_r4b_repos()`.
Never touches any held-out Terminal-Bench 4.1 or DeepSWE eval task.

Collects objective, executable GRPO contrast groups across 3 specialized swarm roles:
  1. `council_buggy` (Executable Red-Green Discriminating Test Synthesis):
     - Given a buggy or partial-fix multi-file diff, rewarded +1.0 ONLY for writing a self-contained
       test that FAILS (RED) on the buggy repo AND PASSES (GREEN) on the reference solution!
     - Penalizes hallucinated/API-breaking tests that fail on ref_solutions (-0.45) and missed bugs (-0.25).
  2. `council_clean` (Anti-Overshoot LGTM Precision):
     - Given an already-clean `ref_solutions` diff, rewarded +1.0 ONLY for crisp `VERDICT: LGTM`
       (zero false alarms, zero speculative refactors), heavily penalizing false BUG reports (-0.60).
  3. `greedy_scout` (Zero-Blind-Spot 2-Line File Relevance Scout):
     - Given (Task, Repo Graph, 1 source file), rewarded +1.0 for exact 2-line format, zero blind spots
       on required files, and naming real symbols; penalizes missed required files (-0.50).
  4. Retention mix from Round 4B (closed-loop SWE + math/code/triage) for zero regression.
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop")
sys.path.insert(0, str(REPO_ROOT / "tools/varloop"))
from collect_round4a_rollouts import build_synthetic_repos, materialize_repo  # type: ignore
from collect_round4b_rollouts import build_extra_r4b_repos  # type: ignore
from eval_swarm_configs import (  # type: ignore
    COUNCIL_VOICES,
    FAST_SCOUT_POLICY,
    FAST_TEXT_POLICY,
    MODEL_DEFAULT,
    PersistentInklingWorker,
    extract_answer_text,
)

R4B_DATA_DEFAULT = str(REPO_ROOT / "runs/round4b/grpo_round4b.jsonl")


def make_text_prompt_full(prompt: str, effort: str) -> str:
    return (
        f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
        f"<|message_user|><|content_text|>{prompt}<|end_message|>"
    )


def build_repo_graph_from_dict(files: dict[str, str]) -> str:
    lines = ["=== REPO DIRECTORY & SYMBOL GRAPH ==="]
    for path in sorted(files.keys()):
        txt = files[path]
        defs = re.findall(r"^(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)", txt, re.M)
        lines.append(f"- {path} ({len(txt.splitlines())}L) | defs: [{', '.join(defs[:10]) or '-'}]")
    return "\n".join(lines)


def make_unified_diff(old_files: dict[str, str], new_files: dict[str, str]) -> str:
    parts = []
    for rel in sorted(set(old_files) | set(new_files)):
        o, n = old_files.get(rel, ""), new_files.get(rel, "")
        if o != n:
            parts.append(
                "".join(
                    difflib.unified_diff(
                        o.splitlines(keepends=True),
                        n.splitlines(keepends=True),
                        fromfile=f"a/{rel}",
                        tofile=f"b/{rel}",
                        n=3,
                    )
                )
            )
    return "\n".join(parts)


def run_python_test_in_dir(workdir: Path, code: str, timeout_s: int = 10) -> tuple[int, str]:
    tf = workdir / "_rg_eval_tmp.py"
    tf.write_text(code + "\n")
    try:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(workdir)
        p = subprocess.run(
            [sys.executable, str(tf)],
            cwd=str(workdir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return p.returncode, (p.stdout + "\n" + p.stderr).strip()[-800:]
    except subprocess.TimeoutExpired:
        return 124, "TimeoutExpired"
    finally:
        try:
            tf.unlink()
        except OSError:
            pass


def build_partial_buggy_variants(repo: dict[str, Any]) -> list[tuple[str, dict[str, str], str]]:
    """Create (tag, candidate_files, diff_vs_initial) variants:
       - partial fix (all ref_solutions EXCEPT 1 required file left buggy) -> realistic post-edit audit!
       - clean fix (all ref_solutions applied) -> anti-overshoot LGTM test!
    """
    init_files = dict(repo["files"])
    ref_files = dict(repo["files"])
    ref_files.update(repo["ref_solutions"])
    variants: list[tuple[str, dict[str, str], str]] = []

    req = [f for f in repo["required_files"] if f in repo["ref_solutions"]]
    if len(req) >= 2:
        # Leave 1 required file buggy while others are fixed (partial-fix audit!)
        for drop_idx in range(min(2, len(req))):
            drop_f = req[drop_idx]
            part = dict(ref_files)
            part[drop_f] = init_files[drop_f]
            diff = make_unified_diff(init_files, part)
            variants.append((f"buggy_drop_{Path(drop_f).stem}", part, diff))
    else:
        variants.append(("buggy_init", init_files, "(no changes applied yet; initial buggy code)"))

    clean_diff = make_unified_diff(init_files, ref_files)
    variants.append(("clean_ref", ref_files, clean_diff))
    return variants


def score_council_rollout(
    ans: str,
    gen_toks: int,
    is_clean: bool,
    cand_dir: Path,
    ref_dir: Path,
) -> tuple[float, bool, str]:
    upper = ans.upper()
    has_lgtm = "VERDICT: LGTM" in upper and "VERDICT: BUG" not in upper
    has_bug = "VERDICT: BUG" in upper
    py_blocks = re.findall(r"```python\s*\n(.*?)```", ans, re.S)

    if is_clean:
        if has_lgtm:
            # Reward crisp zero-overshoot LGTM
            bonus = 0.0 if gen_toks <= 260 else -0.15
            return round(1.0 + bonus, 4), True, "clean_lgtm_ok"
        if has_bug and py_blocks:
            code = max(py_blocks, key=len).strip()
            rc_ref, out_ref = run_python_test_in_dir(ref_dir, code)
            if rc_ref == 0:
                return 0.10, False, "clean_false_alarm_but_green"
            return -0.60, False, f"clean_hallucinated_bug_rc{rc_ref}"
        return -0.35, False, "clean_bad_format"

    # Buggy / partial-fix case
    if has_lgtm:
        return -0.25, False, "buggy_missed_lgtm"
    if has_bug and py_blocks:
        code = max(py_blocks, key=len).strip()
        rc_cand, out_cand = run_python_test_in_dir(cand_dir, code)
        rc_ref, out_ref = run_python_test_in_dir(ref_dir, code)
        if any(e in out_ref for e in ("SyntaxError", "IndentationError")):
            return -0.50, False, "syntax_err"
        if rc_cand != 0 and rc_ref == 0:
            # GOLD DISCRIMINATOR: RED on buggy, GREEN on reference!
            bonus = 0.0 if gen_toks <= 750 else -0.10
            return round(1.0 + bonus, 4), True, "gold_red_green"
        if rc_cand == 0 and rc_ref == 0:
            return 0.15, False, "both_green_weak_test"
        return -0.45, False, f"fails_on_ref_rc{rc_ref}"
    return -0.40, False, "buggy_no_code"


def score_scout_rollout(ans: str, gen_toks: int, is_req: bool, file_defs: list[str]) -> tuple[float, bool, str]:
    lines = [ln.strip() for ln in ans.splitlines() if ln.strip()]
    if not lines:
        return -0.60, False, "empty"
    l1 = lines[0].upper()
    l2 = lines[1] if len(lines) > 1 else ""
    fmt_ok = len(lines) == 2 and ("RELEVANT" in l1 or "IRRELEVANT" in l1)
    said_high_med = "RELEVANT" in l1 and ("HIGH" in l1 or "MED" in l1)
    said_irrel_low = "IRRELEVANT" in l1 or ("RELEVANT" in l1 and "LOW" in l1)

    sym_hit = any(d in l2 for d in file_defs[:12]) if file_defs else bool(l2)
    if is_req:
        if said_high_med:
            r = 0.75 + (0.15 if fmt_ok else 0.0) + (0.10 if sym_hit else 0.0)
            if gen_toks > 350:
                r -= 0.10
            return round(r, 4), True, "req_hit"
        return -0.50, False, "req_blind_spot"
    else:
        if said_irrel_low:
            r = 0.85 + (0.15 if fmt_ok else 0.0)
            if gen_toks > 350:
                r -= 0.10
            return round(r, 4), True, "decoy_ok"
        return 0.10, False, "decoy_overflagged"


def finalize_group(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rs = [r["reward"] for r in rows]
    mean_r = sum(rs) / max(len(rs), 1)
    var_r = sum((x - mean_r) ** 2 for x in rs) / max(len(rs), 1)
    std_r = math.sqrt(var_r)
    if std_r < 1e-4:
        return []
    out = []
    for r in rows:
        rr = dict(r)
        rr["adv"] = round((r["reward"] - mean_r) / (std_r + 1e-6), 5)
        rr["group_mean_r"] = round(mean_r, 4)
        rr["group_std_r"] = round(std_r, 4)
        out.append(rr)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "runs/round4c"))
    ap.add_argument("--r4b-retention", default=R4B_DATA_DEFAULT)
    ap.add_argument("--k-rollouts", type=int, default=4)
    ap.add_argument("--max-repos", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "grpo_round4c.jsonl"

    all_repos = [r for r in (build_synthetic_repos() + build_extra_r4b_repos()) if r.get("lang") == "python"][: args.max_repos]
    print(f"[round4c] loaded {len(all_repos)} 100% synthetic Python repos (zero benchmark overlap)", flush=True)

    # Persistent Q8_HYBRID workers matching eval_swarm_configs.py exact policy/effort!
    worker = PersistentInklingWorker(
        model=args.model,
        lora=args.lora,
        policy=FAST_TEXT_POLICY,
        effort="0.35",
        ctx=20480,
        max_new=1536,
        temp=0.75,
        seed=420,
    )
    scout_worker = PersistentInklingWorker(
        model=args.model,
        lora=args.lora,
        policy=FAST_SCOUT_POLICY,
        effort="0.05",
        ctx=16384,
        max_new=320,
        temp=0.65,
        seed=421,
    )

    kept_rows: list[dict[str, Any]] = []
    stats = Counter()
    t0 = time.time()

    try:
        # 1. Executable Red-Green Council Rollouts (both buggy partial-fix AND clean ref_solutions!)
        for r_idx, repo in enumerate(all_repos):
            rid = repo["id"]
            variants = build_partial_buggy_variants(repo)
            ref_files = dict(repo["files"])
            ref_files.update(repo["ref_solutions"])

            with tempfile.TemporaryDirectory(prefix=f"r4c_{rid}_") as td:
                ref_dir = Path(td) / "ref"
                ref_dir.mkdir()
                for rel, txt in ref_files.items():
                    p = ref_dir / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(txt)

                for vtag, cand_files, diff_txt in variants:
                    is_clean = vtag == "clean_ref"
                    cand_dir = Path(td) / vtag
                    cand_dir.mkdir()
                    for rel, txt in cand_files.items():
                        p = cand_dir / rel
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_text(txt)

                    touched_txt = "\n\n".join(
                        f"<<< /app/{rel} >>>\n"
                        + "\n".join(f"{i+1:4d}: {ln}" for i, ln in enumerate(cand_files[rel].splitlines()))
                        for rel in repo["required_files"]
                        if rel in cand_files
                    )
                    vname, vrole = COUNCIL_VOICES[(r_idx + (0 if is_clean else 1)) % len(COUNCIL_VOICES)]
                    prompt = (
                        f"You are an Adversarial Red-Green Code Reviewer (`{vname}`): {vrole}\n"
                        "Inspect the TASK, the CURRENT DIFF, and the REPO FILES in `/app`.\n"
                        "Rules:\n"
                        "1. First trace EVERY task requirement carefully against the actual code lines below — do NOT rubber-stamp `LGTM` without checking every requirement, including unmodified files that may still contain bugs!\n"
                        "2. If you find ANY concrete bug violating the task specification (NOT a style nitpick or public signature change), output:\n"
                        "   VERDICT: BUG\n"
                        "   REASON: <1 sentence citing exact file/function and spec violation>\n"
                        "   followed by ONE self-contained ```python ... ``` test script (cwd=/app, PYTHONPATH=/app) that asserts the required behavior, "
                        "FAILS (non-zero exit / AssertionError) on the current buggy code, and PASSES once fixed.\n"
                        "3. ONLY if every task requirement in your domain is provably satisfied with zero remaining bugs, output:\n"
                        "   VERDICT: LGTM\n\n"
                        f"TASK:\n{repo['task_instruction']}\n\n"
                        f"CURRENT DIFF:\n{diff_txt[:5000]}\n\n"
                        f"REPO FILES:\n{touched_txt[:9000]}"
                    )
                    prompt_full = make_text_prompt_full(prompt, "0.35")
                    group_rows: list[dict[str, Any]] = []
                    for k in range(args.k_rollouts):
                        tid = f"r4c_council_{rid}_{vtag}"
                        rec = worker.query(f"{tid}_k{k}", prompt, timeout_s=90)
                        raw = rec.get("text", "")
                        ans = extract_answer_text(raw)
                        toks = int(rec.get("gen_toks", 0))
                        rew, ok, tag = score_council_rollout(ans, toks, is_clean, cand_dir, ref_dir)
                        stats[f"council_{tag}"] += 1
                        group_rows.append({
                            "task_id": tid,
                            "rollout_id": k,
                            "domain": "council_clean" if is_clean else "council_buggy",
                            "tier": "council",
                            "prompt_full": prompt_full,
                            "completion_text": raw,
                            "ok": ok,
                            "reward": rew,
                            "gen_toks": toks,
                            "tool_calls": 0,
                            "think_closed": bool(rec.get("think_closed", True)),
                        })
                    fin = finalize_group(group_rows)
                    rs_str = ",".join(f"{x['reward']:+.2f}" for x in group_rows)
                    print(f"  [council] {rid:18s} {vtag:20s} r=[{rs_str}] -> kept={len(fin)}", flush=True)
                    kept_rows.extend(fin)

        # 2. Greedy File Scout Rollouts (1 required + 1 decoy/test file per repo)
        for repo in all_repos:
            rid = repo["id"]
            files = dict(repo["files"])
            # Add one realistic decoy helper file so scout learns true IRRELEVANT precision too!
            files["utils/formatting_decoy.py"] = (
                "def format_bytes(n: int) -> str:\n"
                "    for unit in ('B', 'KB', 'MB', 'GB'):\n"
                "        if abs(n) < 1024:\n"
                "            return f'{n}{unit}'\n"
                "        n //= 1024\n"
                "    return f'{n}TB'\n"
            )
            graph_txt = build_repo_graph_from_dict(files)
            sample_paths = [repo["required_files"][0], "utils/formatting_decoy.py"]
            for sp in sample_paths:
                if sp not in files:
                    continue
                is_req = sp in repo["required_files"]
                txt = files[sp]
                fdefs = re.findall(r"^(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)", txt, re.M)
                numbered = "\n".join(f"{i+1:4d}: {ln}" for i, ln in enumerate(txt.splitlines()[:200]))
                prompt = (
                    "You are a fast, exact Codebase Scout. Given the TASK, REPO GRAPH, and ONE source file, "
                    "output EXACTLY 2 lines (no prose, no markdown fences):\n"
                    "Line 1: RELEVANT [HIGH|MED|LOW] or IRRELEVANT\n"
                    "Line 2: Key symbols, invariants, bugs, or API contracts in this file relevant to the task (1 concise sentence).\n\n"
                    f"TASK:\n{repo['task_instruction']}\n\n"
                    f"{graph_txt}\n\n"
                    f"FILE: /app/{sp} ({len(txt.splitlines())} lines)\n{numbered}"
                )
                prompt_full = make_text_prompt_full(prompt, "0.05")
                group_rows = []
                tid = f"r4c_scout_{rid}_{Path(sp).stem}"
                for k in range(args.k_rollouts):
                    rec = scout_worker.query(f"{tid}_k{k}", prompt, timeout_s=60)
                    raw = rec.get("text", "")
                    ans = extract_answer_text(raw)
                    toks = int(rec.get("gen_toks", 0))
                    rew, ok, tag = score_scout_rollout(ans, toks, is_req, fdefs)
                    stats[f"scout_{tag}"] += 1
                    group_rows.append({
                        "task_id": tid,
                        "rollout_id": k,
                        "domain": "greedy_scout",
                        "tier": "scout",
                        "prompt_full": prompt_full,
                        "completion_text": raw,
                        "ok": ok,
                        "reward": rew,
                        "gen_toks": toks,
                        "tool_calls": 0,
                        "think_closed": bool(rec.get("think_closed", True)),
                    })
                fin = finalize_group(group_rows)
                rs_str = ",".join(f"{x['reward']:+.2f}" for x in group_rows)
                print(f"  [scout  ] {rid:18s} {sp:26s} r=[{rs_str}] -> kept={len(fin)}", flush=True)
                kept_rows.extend(fin)
    finally:
        worker.close()
        scout_worker.close()

    # 3. Mix in Round 4B closed-loop SWE + math/code retention groups so nothing regresses!
    r4b_path = Path(args.r4b_retention)
    ret_added = 0
    if r4b_path.exists():
        by_tid: dict[str, list[dict[str, Any]]] = {}
        for ln in r4b_path.read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            by_tid.setdefault(r["task_id"], []).append(r)
        # Keep up to 10 closed-loop/planner/executor groups + 10 math/code retention groups
        swe_tids = [t for t, rows in by_tid.items() if rows[0].get("tier") in ("closed_loop", "planner", "executor")]
        ret_tids = [t for t, rows in by_tid.items() if rows[0].get("tier") not in ("closed_loop", "planner", "executor")]
        rng = random.Random(42)
        rng.shuffle(swe_tids)
        rng.shuffle(ret_tids)
        for t in swe_tids[:8] + ret_tids[:8]:
            kept_rows.extend(by_tid[t])
            ret_added += len(by_tid[t])

    with out_jsonl.open("w") as f:
        for r in kept_rows:
            f.write(json.dumps(r) + "\n")

    n_groups = len({r["task_id"] for r in kept_rows})
    dom_counts = Counter(r["domain"] for r in kept_rows)
    print(
        f"\n[DONE round4c] wrote {len(kept_rows)} rows across {n_groups} non-zero-var groups "
        f"(incl. {ret_added} retention rows) in {(time.time()-t0)/60:.1f}m -> {out_jsonl}",
        flush=True,
    )
    print("  domains:", dict(dom_counts), flush=True)
    print("  outcomes:", dict(stats), flush=True)


if __name__ == "__main__":
    main()
