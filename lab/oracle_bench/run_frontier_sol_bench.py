#!/usr/bin/env python3
"""Frontier Control Runner: `gpt-6.2-sol` (reasoning_effort=high) with plain default `codex exec` (ZERO custom tools/oracle).

Runs on the EXACT same 10 tasks (LiveBench 2.0 + Terminal-Bench 4.1 + DeepSWE v1.1) and exact same
isolated official verifiers as our local Inkling 2 Mini baselines so we have an apples-to-apples
frontier speed + accuracy side-by-side table (runs on cloud, zero Mac GPU usage).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any

CODEX_BIN = "/Users/tima/.local/bin/codex"
LB2_ROOT = Path("/Users/tima/erisinky-wt/exp-lab/lab/livebench2/tasks")
DEEPSWE_ROOT = Path("/Users/tima/erisinky-wt/exp-lab/lab/deep-swe/tasks")
SWE6_BASE = Path("/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench/swe6_baseline")

CLEAN_8 = (
    "lb2_log_triage,lb2_retry,lb2_interval,"
    "mvcc-lsm-compaction,"
    "aiomonitor-task-snapshots-diff,"
    "actionlint-action-pinning-lint,scc-bounded-memory-spilling,"
    "drizzle-orm-window-function-builders"
)


def extract_tb4_instruction(tid: str) -> str:
    pf = SWE6_BASE / f"prompt_{tid}.txt"
    txt = pf.read_text()
    if "TASK INSTRUCTION:\n" in txt:
        body = txt.split("TASK INSTRUCTION:\n", 1)[1]
        for marker in ("\n=== END TASK", "\nIMPORTANT:", "\nReturn a final"):
            if marker in body:
                body = body.split(marker, 1)[0]
        return body.strip()
    return txt.strip()


def run_codex_sol(prompt: str, cwd: Path, model: str, effort: str, timeout_s: int = 1800) -> dict[str, Any]:
    t0 = time.time()
    cmd = [
        CODEX_BIN, "exec",
        "--skip-git-repo-check",
        "--dangerously-bypass-approvals-and-sandbox",
        "-m", model,
        "-c", f'model_reasoning_effort="{effort}"',
        "--json",
        prompt,
    ]
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout_s)
    wall_s = round(time.time() - t0, 1)
    in_tok = out_tok = cached_tok = turns = 0
    for ln in (p.stdout or "").splitlines():
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            ev = json.loads(ln)
            if ev.get("type") == "turn.completed":
                turns += 1
                u = ev.get("usage") or {}
                in_tok += int(u.get("input_tokens", 0))
                out_tok += int(u.get("output_tokens", 0))
                cached_tok += int(u.get("cached_input_tokens", 0))
        except Exception:
            pass
    return {
        "wall_s": wall_s,
        "rc": p.returncode,
        "turns": turns,
        "input_tokens": in_tok,
        "cached_input_tokens": cached_tok,
        "output_tokens": out_tok,
        "eff_tok_s": round(out_tok / wall_s, 1) if wall_s > 0 else 0.0,
    }


def eval_one(tid: str, model: str, effort: str) -> dict[str, Any]:
    if tid.startswith("lb2_"):
        with tempfile.TemporaryDirectory(prefix=f"sol_{tid}_") as td:
            work = Path(td) / "workspace"
            if tid == "lb2_retry":
                tdir = LB2_ROOT / "coding/retry_sleeps_after_last_attempt"
                rec = json.loads((tdir / "records.jsonl").read_text().splitlines()[0])
                shutil.copytree(tdir / "repo", work)
                instr = rec["request"].replace("/home/ubuntu/workspace", str(work))
            elif tid == "lb2_interval":
                tdir = LB2_ROOT / "demo/fix_interval_merge"
                rec = json.loads((tdir / "records.jsonl").read_text().splitlines()[0])
                shutil.copytree(tdir / "seed", work)
                instr = rec["request"]
            elif tid == "lb2_log_triage":
                tdir = LB2_ROOT / "demo/log_triage"
                rec = json.loads((tdir / "records.jsonl").read_text().splitlines()[0])
                shutil.copytree(tdir / "seed", work)
                instr = rec["request"]
            else:
                raise ValueError(tid)

            run = run_codex_sol(f"Solve this task inside {work}:\n\n{instr}", work, model, effort, timeout_s=900)
            score = 0.0
            grade_out = ""
            if tid == "lb2_retry":
                shutil.copy2(tdir / "hidden/tests/test_retry_fix.py", work / "tests/test_retry_fix.py")
                all_tests = rec["grading"]["fail_to_pass"] + rec["grading"]["pass_to_pass"]
                gp = subprocess.run(["python3", "-m", "pytest", "-q", "-p", "no:cacheprovider"] + all_tests, cwd=str(work), capture_output=True, text=True, timeout=60)
                grade_out = (gp.stdout + "\n" + gp.stderr).strip()
                score = 1.0 if gp.returncode == 0 else 0.0
            elif tid == "lb2_interval":
                env = os.environ.copy(); env["GRADER"] = str(tdir / "hidden"); env["PYTHONPATH"] = str(work)
                gp = subprocess.run(["bash", str(tdir / "hidden/grade.sh")], cwd=str(work), env=env, capture_output=True, text=True, timeout=60)
                grade_out = (gp.stdout + "\n" + gp.stderr).strip()
                m = re.search(r"SCORE=([0-9.]+)", grade_out)
                score = float(m.group(1)) if m else 0.0
            elif tid == "lb2_log_triage":
                env = os.environ.copy(); env["GRADER"] = str(tdir / "hidden")
                gp = subprocess.run(["python3", str(tdir / "hidden/check.py")], cwd=str(work), env=env, capture_output=True, text=True, timeout=60)
                grade_out = (gp.stdout + "\n" + gp.stderr).strip()
                m = re.search(r"SCORE=([0-9.]+)", grade_out)
                score = float(m.group(1)) if m else 0.0
            return {"task": tid, "suite": "livebench2", "model": f"{model}:{effort}", "reward": 1.0 if score >= 0.9999 else 0.0, "partial_score": round(score, 4), "grade_tail": grade_out[-800:], **run}

    if (DEEPSWE_ROOT / tid).exists():
        tdir = DEEPSWE_ROOT / tid
        toml = tomllib.loads((tdir / "task.toml").read_text())
        image = toml["environment"]["docker_image"]
        base_commit = toml["metadata"]["base_commit_hash"]
        instr = (tdir / "instruction.md").read_text().strip()
        cid = subprocess.run(["docker", "run", "-d", "--network", "none", image, "sleep", "7200"], capture_output=True, text=True, check=True).stdout.strip()
        try:
            subprocess.run(["docker", "exec", cid, "bash", "-lc", "git config --global --add safe.directory /app && git config --global user.email 'sol@bench' && git config --global user.name 'Sol'"], capture_output=True)
            with tempfile.TemporaryDirectory(prefix=f"sol_ds_{tid}_") as td:
                td_p = Path(td)
                ctr = td_p / "ctr"
                ctr.write_text(f"#!/bin/bash\nexec docker exec -w /app {cid} bash -lc \"$*\"\n")
                ctr.chmod(ctr.stat().st_mode | stat.S_IEXEC)
                prompt = (
                    f"Solve this software engineering task (`{tid}`) inside isolated Docker container `{cid}` at `/app`.\n"
                    f"Run commands inside the container using `./ctr \"<bash command>\"` (working directory `/app`).\n"
                    f"Ensure your final changes are committed (`git add -A && git commit`) inside `/app` before finishing.\n\n"
                    f"TASK INSTRUCTION:\n{instr}"
                )
                run = run_codex_sol(prompt, td_p, model, effort, timeout_s=2400)

                art_dir = td_p / "artifacts"; ver_dir = td_p / "verifier"
                art_dir.mkdir(); ver_dir.mkdir()
                subprocess.run(["docker", "exec", cid, "bash", "-lc", f"cd /app && mkdir -p /logs/artifacts && git diff --binary {base_commit} HEAD > /logs/artifacts/model.patch"], capture_output=True)
                subprocess.run(["docker", "cp", f"{cid}:/logs/artifacts/model.patch", str(art_dir / "model.patch")], capture_output=True)
                patch_bytes = (art_dir / "model.patch").stat().st_size if (art_dir / "model.patch").exists() else 0
                reward = partial = 0.0
                f2p_str = p2p_str = ""
                grade_out = "empty model.patch"
                if patch_bytes > 0:
                    ev = subprocess.run(
                        ["docker", "run", "--rm", "--network", "none", "-v", f"{tdir / 'tests'}:/tests:ro", "-v", f"{art_dir}:/logs/artifacts:ro", "-v", f"{ver_dir}:/logs/verifier", image, "bash", "/tests/test.sh"],
                        capture_output=True, text=True, timeout=600,
                    )
                    grade_out = (ev.stdout + "\n" + ev.stderr).strip()
                    rjf = ver_dir / "reward.json"; rtxt = ver_dir / "reward.txt"
                    if rjf.exists():
                        rj = json.loads(rjf.read_text())
                        reward = float(rj.get("reward", 0.0))
                        partial = float(rj.get("partial", reward))
                        if "f2p_total" in rj:
                            f2p_str = f"{rj.get('f2p_passed',0)}/{rj.get('f2p_total',0)}"
                        if "p2p_total" in rj:
                            p2p_str = f"{rj.get('p2p_passed',0)}/{rj.get('p2p_total',0)}"
                    elif rtxt.exists():
                        reward = partial = float(rtxt.read_text().strip())
            return {"task": tid, "suite": "deepswe1.1", "model": f"{model}:{effort}", "reward": reward, "partial_score": round(partial, 4), "f2p": f2p_str, "p2p": p2p_str, "patch_bytes": patch_bytes, "grade_tail": grade_out[-1000:], **run}
        finally:
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True)

    # TB4
    env_img = f"tb4-env-{tid}:latest"; ver_img = f"tb4-ver-{tid}:latest"
    instr = extract_tb4_instruction(tid)
    cid = subprocess.run(["docker", "run", "-d", "--network", "none", env_img, "sleep", "7200"], capture_output=True, text=True, check=True).stdout.strip()
    vcid = ""
    try:
        with tempfile.TemporaryDirectory(prefix=f"sol_tb_{tid}_") as td:
            td_p = Path(td)
            ctr = td_p / "ctr"
            ctr.write_text(f"#!/bin/bash\nexec docker exec -w /app {cid} bash -lc \"$*\"\n")
            ctr.chmod(ctr.stat().st_mode | stat.S_IEXEC)
            prompt = (
                f"Solve this software engineering task (`{tid}`) inside isolated Docker container `{cid}` at `/app`.\n"
                f"Run commands inside the container using `./ctr \"<bash command>\"` (working directory `/app`).\n\n"
                f"TASK INSTRUCTION:\n{instr}"
            )
            run = run_codex_sol(prompt, td_p, model, effort, timeout_s=2400)

            app_copy = td_p / "app_copy"; app_copy.mkdir()
            subprocess.run(["docker", "cp", f"{cid}:/app/.", str(app_copy)], check=True)
            vcid = subprocess.run(["docker", "run", "-d", "--network", "none", ver_img, "sleep", "1800"], capture_output=True, text=True, check=True).stdout.strip()
            subprocess.run(["docker", "cp", f"{app_copy}/.", f"{vcid}:/app/"], check=True)
            subprocess.run(["docker", "exec", vcid, "bash", "-lc", "chmod -R a+rX /app && mkdir -p /logs && chown root:root /logs && chmod 755 /logs"], check=True)
            gp = subprocess.run(["docker", "exec", vcid, "bash", "/tests/test.sh"], capture_output=True, text=True, timeout=300)
            grade_out = (gp.stdout + "\n" + gp.stderr).strip()
            rp = subprocess.run(["docker", "exec", vcid, "cat", "/logs/verifier/reward.txt"], capture_output=True, text=True)
            try:
                reward = float(rp.stdout.strip())
            except ValueError:
                reward = 1.0 if gp.returncode == 0 else 0.0
            mp = re.search(r"(\d+)\s+passed", grade_out); mf = re.search(r"(\d+)\s+failed", grade_out)
            passed = int(mp.group(1)) if mp else 0; failed = int(mf.group(1)) if mf else 0
            partial = passed / max(1, passed + failed) if (passed + failed) > 0 else reward
        return {"task": tid, "suite": "tbench4", "model": f"{model}:{effort}", "reward": reward, "partial_score": round(partial, 4), "passed": passed, "failed": failed, "grade_tail": grade_out[-1000:], **run}
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
        if vcid:
            subprocess.run(["docker", "rm", "-f", vcid], capture_output=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=CLEAN_8)
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tlist = [x.strip() for x in args.tasks.split(",") if x.strip()]
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(eval_one, t, args.model, args.effort): t for t in tlist}
        for fut in concurrent.futures.as_completed(futs):
            t = futs[fut]
            try:
                r = fut.result()
            except Exception as e:
                r = {"task": t, "reward": 0.0, "partial_score": 0.0, "error": str(e)}
            results.append(r)
            print(
                f"[SOL-6.2:high] {r['task']:36s} rew={r.get('reward')} part={r.get('partial_score')} "
                f"f2p={r.get('f2p','-')} p2p={r.get('p2p','-')} wall={r.get('wall_s')}s "
                f"out_tok={r.get('output_tokens')} turns={r.get('turns')}",
                flush=True,
            )
            results_sorted = sorted(results, key=lambda x: tlist.index(x["task"]) if x["task"] in tlist else 999)
            Path(args.out).write_text(json.dumps(results_sorted, indent=2))

    solved = sum(1 for r in results if r.get("reward", 0.0) >= 0.9999)
    print(f"\n=== FRONTIER SOL-6.2:high SUMMARY: {solved}/{len(results)} PASS -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
