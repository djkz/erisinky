#!/usr/bin/env python3
"""Clean Terminal-Bench 4.1 (`tbench10`) runner for native Rust `+swe_pi+swe_oracle+swe_dyn_cap`.

Runs the local `Q8_HYBRID` model inside `tb4-env-<task>:latest` (with an initial
`/tmp/swe_oracle_snapshot` taken before the agent starts so `swe_oracle.py` works on
both git and non-git TB4.1 containers), copies `/app` into the separate official
`tb4-ver-<task>:latest` verifier container, runs `/tests/test.sh`, and saves
incremental per-task results JSON after every task.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from best_profiles import DEFAULT_DSPARK, DEFAULT_MODEL, PROFILES, resolve_policy

REPO_ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop")
INKLING_BIN = REPO_ROOT / "target/release/inkling"
TB4_TASKS_DIR = REPO_ROOT / "runs/probe2026/tbench10/tasks"
SWE_PROFILE = PROFILES["swe"]
DEFAULT_POLICY = str(SWE_PROFILE["policy"])
DEFAULT_LORA = str(SWE_PROFILE["lora"])
DEFAULT_SHERIFF_LORA = str(SWE_PROFILE["sheriff_lora"])
DEFAULT_EFFORT = str(SWE_PROFILE["effort"])
DEFAULT_CTX = int(SWE_PROFILE["ctx"])

ALL_10_TASKS = [
    "session-window-debug",
    "risk-scorer-replay",
    "html-js-filter",
    "interleaved-vigenere",
    "bun-sourcemap-leak",
    "wal-recovery-ordering",
    "mvcc-lsm-compaction",
    "vf2-speedup-networkx",
    "data-anonymization",
    "rs-archive-clone",
]

# Tasks where tb4-ver-* already has read-only /app/input or /app/data that must NOT be overwritten
PARTIAL_COPY_TASKS: dict[str, list[str]] = {
    "html-js-filter": ["filter.py"],
    "interleaved-vigenere": ["cracker.py", "requirements.txt"],
    "data-anonymization": ["anon.py"],
    "rs-archive-clone": ["archive-clone"],
    "vf2-speedup-networkx": ["fast_networkx"],
}


def build_pi_prompt(instruction: str, plan_index_report: str = "") -> str:
    idx_blk = f"\n{plan_index_report.strip()}\n" if plan_index_report.strip() else ""
    return (
        "You are solving a real software engineering task inside `/app` in a Linux container.\n"
        "Tools available: `read_file`, `edit_file`, `write_file`, `bash`.\n"
        "Work directly and methodically:\n"
        "1. Review the deterministic Oracle Plan-Index & Dependency Graph below (all core files, canonical constants, callers, and 1-vs-2 atomic change split are pre-indexed — do NOT waste turns on blind `ls`/`find` or re-reading files you already read).\n"
        "2. Check EVERY requirement clause and edge case across ALL connected files in the dependency graph (including unmodified files and canonical constants!).\n"
        "3. Implement your solution cleanly under `/app` using targeted edits (`edit_file`/`write_file`). If the Oracle recommended splitting into 2 atomic changes, finish & verify Change 1 first, then Change 2.\n"
        "4. Before declaring done, write ONE concise adversarial falsifier in `/tmp/` (do NOT leave stray scratch files in `/app`) testing: (a) a brute-force reference oracle on randomized/interleaved sequences, (b) resource/storage amplification (e.g., 1,000x overwrites must not retain dead versions/entries), (c) idle/empty sources & retraction on merge/truncate, and (d) exact `<` vs `<=` boundary conditions.\n"
        "5. Keep your solution clean, deterministic, and within any stated time/memory constraints.\n"
        f"{idx_blk}\n"
        "=== TASK SPECIFICATION ===\n"
        f"{instruction.strip()}\n"
    )


def run_rust_swe_pi(
    cid: str,
    task_name: str,
    prompt: str,
    model: str,
    lora: str,
    policy: str,
    effort: str,
    ctx: int,
    temp: float,
    seed: int,
    timeout_s: int,
    sheriff_lora: str = "none",
    max_tools: int = 0,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"tb4_pi_{task_name}_") as td:
        p_tsv = Path(td) / "prompts.tsv"
        safe = prompt.replace("\r", "").replace("\t", "    ").replace("\n", "\\n")
        p_tsv.write_text(f"docker:{cid}:{task_name}\t{safe}\n", encoding="utf-8")

        cmd = [
            str(INKLING_BIN),
            "varloop-bench",
            "-m", model,
            "--dspark", DEFAULT_DSPARK,
            "-c", str(ctx),
            "-n", str(ctx),
            "--effort", str(effort),
            "--temp", str(temp),
            "--seed", str(seed),
            "--prompts", str(p_tsv),
            "--policy", policy,
            "--eris", lora if lora else "none",
            "--ziz", sheriff_lora if sheriff_lora else "none",
        ]

        env = os.environ.copy()
        env["ERISINKY_SWE_TIME_BUDGET_S"] = str(max(120, int(timeout_s) - 180))
        env.setdefault("ERISINKY_IKV_SHARED_DIR", "/tmp/inkling_zrk_shared")
        env.setdefault("ERISINKY_IKV_PACK_LOOPS", "1")
        env.setdefault("ERISINKY_5L_BURST_TOKS", "16")
        if max_tools > 0:
            env["ERISINKY_SWE_MAX_TOOLS"] = str(max_tools)

        t0 = time.time()
        timed_out = False
        stderr_lines: list[str] = []
        stdout_rows: list[dict[str, Any]] = []
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=str(REPO_ROOT),
            env=env,
        )
        assert proc.stdout is not None and proc.stderr is not None

        def _drain_err() -> None:
            assert proc.stderr is not None
            for ln in proc.stderr:
                s = ln.rstrip("\n")
                stderr_lines.append(s)
                if any(k in s for k in ("[swe-tool", "[swe-pi-", "[swe-mech-", "[swe-sheriff", "[swe-plan-sheriff", "[swe-spec-parity", "[swe-task-mem", "[swe-resume-ikv", "[swe-block-", "[swe-wave-", "[swe-wb", "[swe-ikv-tool", "[swe-turn0-ikv", "[swe-5l-burst", "[swe-oracle-mount", "[swe-zero-edit", "[swe-bash-cat-dedup", "[swe-first-edit-deadline", "[swe-loop-", "[swe-time-")):
                    print(f"    {s[:160]}", flush=True)

        def _drain_out() -> None:
            assert proc.stdout is not None
            for ln in proc.stdout:
                s = ln.strip()
                if s.startswith("{"):
                    try:
                        stdout_rows.append(json.loads(s))
                    except Exception:
                        pass

        t_err = threading.Thread(target=_drain_err, daemon=True)
        t_out = threading.Thread(target=_drain_out, daemon=True)
        t_err.start()
        t_out.start()

        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            proc.wait(timeout=10)
        finally:
            t_err.join(timeout=3)
            t_out.join(timeout=3)

        wall_s = round(time.time() - t0, 2)
        rec: dict[str, Any] = stdout_rows[-1] if stdout_rows else {}
        rec["_wall_s"] = wall_s
        rec["_timed_out"] = timed_out
        rec["_stderr_tail"] = "\n".join(stderr_lines[-30:])
        return rec


def grade_tb4_separate(agent_cid: str, task_name: str) -> dict[str, Any]:
    """Copy /app artifacts from agent container into pristine `tb4-ver-<task>:latest` and run `/tests/test.sh`."""
    ver_img = f"tb4-ver-{task_name}:latest"
    vcid = subprocess.check_output(
        ["docker", "run", "-d", ver_img, "sleep", "900"],
        text=True,
    ).strip()
    try:
        with tempfile.TemporaryDirectory(prefix=f"ver_tb4_{task_name}_") as td:
            tdp = Path(td)
            if task_name in PARTIAL_COPY_TASKS:
                for rel in PARTIAL_COPY_TASKS[task_name]:
                    src_p = tdp / rel
                    cp = subprocess.run(["docker", "cp", f"{agent_cid}:/app/{rel}", str(src_p)], capture_output=True)
                    if cp.returncode == 0 and src_p.exists():
                        subprocess.run(["docker", "cp", str(src_p), f"{vcid}:/app/{rel}"], capture_output=True)
            else:
                # Copy full /app via tar stream (preserves permissions & handles read-only files cleanly)
                app_dir = tdp / "app"
                app_dir.mkdir(parents=True, exist_ok=True)
                p1 = subprocess.Popen(["docker", "exec", agent_cid, "tar", "-C", "/app", "-cf", "-", "."], stdout=subprocess.PIPE)
                p2 = subprocess.Popen(["tar", "-C", str(app_dir), "-xf", "-"], stdin=p1.stdout, stderr=subprocess.PIPE)
                assert p1.stdout is not None
                p1.stdout.close()
                p2.communicate(timeout=120)
                p1.wait(timeout=120)
                subprocess.run(["docker", "cp", f"{app_dir}/.", f"{vcid}:/app/"], check=True, capture_output=True)

            # Task-specific pre-verify steps matching official evaluation contract
            if task_name == "bun-sourcemap-leak":
                subprocess.run(["docker", "exec", vcid, "bash", "-lc", "cd /app && rm -rf dist && bun run release || true"], capture_output=True, timeout=60)
            elif task_name == "risk-scorer-replay":
                subprocess.run(["docker", "exec", vcid, "bash", "-lc", "rm -f /usr/local/bin/legacy-score && cd /app && sh /app/rebuild_parity_report.sh || true"], capture_output=True, timeout=60)
            elif task_name == "data-anonymization":
                subprocess.run(["docker", "exec", vcid, "bash", "-lc", "python3 /app/anon.py /app/input --policy /app/policy.yaml --output /app/output --seed 42 --max-memory 64MB || true"], capture_output=True, timeout=180)
            elif task_name == "rs-archive-clone":
                subprocess.run(["docker", "exec", vcid, "bash", "-lc", "chmod +x /app/archive-clone 2>/dev/null || true"], capture_output=True, timeout=30)

            v = subprocess.run(
                [
                    "docker", "exec", vcid, "bash", "-lc",
                    "mkdir -p /logs/verifier && chown root:root /logs /logs/verifier && chmod 0755 /logs && chmod 0700 /logs/verifier && bash /tests/test.sh",
                ],
                capture_output=True,
                text=True,
                timeout=420,
            )
            rtxt = subprocess.run(
                ["docker", "exec", vcid, "bash", "-lc", "cat /logs/verifier/reward.txt 2>/dev/null || true"],
                capture_output=True,
                text=True,
            ).stdout.strip()
            rjson_raw = subprocess.run(
                ["docker", "exec", vcid, "bash", "-lc", "cat /logs/verifier/reward.json 2>/dev/null || true"],
                capture_output=True,
                text=True,
            ).stdout.strip()

            reward = 0.0
            if rjson_raw:
                try:
                    rj = json.loads(rjson_raw)
                    reward = float(rj.get("reward", 0.0))
                except Exception:
                    pass
            if reward == 0.0 and rtxt:
                try:
                    reward = float(rtxt.splitlines()[0].strip())
                except Exception:
                    pass

            v_out = (v.stdout + "\n" + v.stderr).strip()
            # Extract pytest / rewardkit summary line if present
            summary_lines = [
                ln.strip()
                for ln in v_out.splitlines()
                if any(k in ln for k in ("passed", "failed", "criteria", "Geomean speedup", "XSS attack vectors", "reward:"))
            ]
            return {
                "reward": reward,
                "passed": reward >= 1.0,
                "verifier_rc": v.returncode,
                "summary_tail": summary_lines[-6:],
                "verifier_tail": "\n".join(v_out.splitlines()[-15:]),
            }
    except subprocess.TimeoutExpired:
        return {"reward": 0.0, "passed": False, "verifier_rc": -1, "summary_tail": ["VERIFIER_TIMEOUT"], "verifier_tail": "VERIFIER_TIMEOUT"}
    finally:
        subprocess.run(["docker", "rm", "-f", vcid], capture_output=True)


def eval_one_task(
    task_name: str,
    model: str,
    lora: str,
    policy: str,
    effort: str,
    ctx: int,
    temp: float,
    seed: int,
    timeout_s: int,
    sheriff_lora: str = "none",
    max_tools: int = 0,
    mount_budget: int = 0,
) -> dict[str, Any]:
    inst_path = TB4_TASKS_DIR / task_name / "instruction.md"
    instruction = inst_path.read_text(encoding="utf-8")
    env_img = f"tb4-env-{task_name}:latest"

    print(f"\n=== [TB4 +swe_pi] {task_name} | policy={policy} | lora={lora} | sheriff={sheriff_lora} | ctx={ctx} effort={effort} ===", flush=True)
    cid = subprocess.check_output(["docker", "run", "-d", env_img, "sleep", "3600"], text=True).strip()
    try:
        # Take clean pre-agent snapshot for swe_oracle.py (skip huge read-only input/ dirs >50MB)
        subprocess.run(
            [
                "docker", "exec", cid, "bash", "-lc",
                "mkdir -p /tmp/swe_oracle_snapshot && "
                "for item in /app/*; do "
                "  [ -e \"$item\" ] || continue; "
                "  base=$(basename \"$item\"); "
                "  if [ \"$base\" = \"input\" ] || [ \"$base\" = \"artifacts\" ]; then continue; fi; "
                "  cp -a \"$item\" /tmp/swe_oracle_snapshot/ 2>/dev/null || true; "
                "done",
            ],
            capture_output=True,
            timeout=30,
        )
        # Layer 0: Deterministic <60ms Oracle Plan-Index (+ optional Requirement-Seeded Graph Closure Auto-Mount!)
        pidx_cmd = [
            "python3", str(REPO_ROOT / "tools/varloop/swe_oracle.py"),
            "plan-index", "--docker-cid", cid,
            "--prompt-file", str(inst_path),
        ]
        if mount_budget > 0:
            pidx_cmd.extend(["--mount-budget", str(mount_budget)])
        pidx = subprocess.run(pidx_cmd, capture_output=True, text=True, timeout=20)
        plan_idx_txt = pidx.stdout.strip() if pidx.returncode == 0 else ""
        prompt = build_pi_prompt(instruction, plan_index_report=plan_idx_txt)
        rec = run_rust_swe_pi(cid, task_name, prompt, model, lora, policy, effort, ctx, temp, seed, timeout_s, sheriff_lora=sheriff_lora, max_tools=max_tools)
        grade = grade_tb4_separate(cid, task_name)
        out = {
            "task": task_name,
            "model": Path(model).name,
            "lora": lora,
            "policy": policy,
            "effort": effort,
            "ctx": ctx,
            "gen_toks": int(rec.get("gen_toks", 0)),
            "tool_calls": int(rec.get("tool_calls", 0)),
            "wb_waves": int(rec.get("wb_waves", 0)),
            "tok_per_s": round(float(rec.get("tok_per_s", 0.0)), 1),
            "wall_s": rec.get("_wall_s", 0.0),
            "timed_out": rec.get("_timed_out", False),
            **grade,
            "stderr_tail": rec.get("_stderr_tail", ""),
        }
        print(
            f"  [RESULT {task_name}] BINARY={int(out['reward'])} | wall={out['wall_s']}s "
            f"tools={out['tool_calls']} tok={out['gen_toks']} timed_out={out['timed_out']} | "
            f"summary={out['summary_tail'][-2:]}",
            flush=True,
        )
        return out
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(ALL_10_TASKS))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--lora", default=DEFAULT_LORA)
    ap.add_argument("--sheriff-lora", default=DEFAULT_SHERIFF_LORA)
    ap.add_argument("--max-tools", type=int, default=0)
    ap.add_argument("--policy", default=DEFAULT_POLICY)
    ap.add_argument("--effort", default=DEFAULT_EFFORT)
    ap.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    ap.add_argument("--temp", type=float, default=float(SWE_PROFILE["temp"]))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--mount-budget", type=int, default=int(SWE_PROFILE["mount_budget"]))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.policy = resolve_policy(args.policy)
    print(
        f"[TB4 BEST-PROFILE] model={Path(args.model).name} slot0={args.lora} "
        f"slot1={Path(args.sheriff_lora).name if args.sheriff_lora != 'none' else 'none'} "
        f"effort={args.effort} temp={args.temp} mount={args.mount_budget} ctx={args.ctx} policy={args.policy}",
        flush=True,
    )

    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for t in task_list:
        r = eval_one_task(t, args.model, args.lora, args.policy, args.effort, args.ctx, args.temp, args.seed, args.timeout, sheriff_lora=args.sheriff_lora, max_tools=args.max_tools, mount_budget=args.mount_budget)
        results.append(r)
        passed = sum(1 for x in results if x["passed"])
        payload = {
            "model": Path(args.model).name,
            "lora": args.lora,
            "policy": args.policy,
            "effort": args.effort,
            "ctx": args.ctx,
            "completed": len(results),
            "total": len(task_list),
            "passed": passed,
            "pass_rate": round(passed / len(results), 4),
            "results": results,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    passed = sum(1 for x in results if x["passed"])
    print(f"\n=== TB4 SUMMARY ({args.lora} | {args.policy}) === BINARY {passed}/{len(results)} ({100.0 * passed / len(results):.1f}%) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
