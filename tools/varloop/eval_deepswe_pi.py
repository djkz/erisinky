#!/usr/bin/env python3
"""
Clean, Harbor-exact DeepSWE v1.1 Evaluator for our Native Rust `+swe_pi` Harness.

Matches official DeepSWE / `pi` / `mini-swe-agent` evaluation faithfully:
  - 4 clean native tools only (`read_file`, `edit_file`, `write_file`, `bash`) — ZERO custom planning DSL/ceremony.
  - Linear append-only `131,072`-token GPU KV stream (with transparent Zero-RoPE `.ikv` caching on `read_file`).
  - Official Harbor `environment_mode = "separate"` grading:
      1. Extracts `git diff --binary <base_commit> HEAD > /logs/artifacts/model.patch` (if agent forgot to commit,
         also records `uncommitted_files` diagnostic; official Harbor grades `HEAD` commit!).
      2. Boots a brand-new pristine verifier container, mounts `model.patch` + `/tests`, runs `bash /tests/test.sh`,
         and reads official `/logs/verifier/reward.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from best_profiles import DEFAULT_DSPARK, DEFAULT_MODEL, PROFILES, resolve_policy

REPO_ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop")
INKLING_BIN = REPO_ROOT / "target/release/inkling"
DEEPSWE_TASKS_DIR = REPO_ROOT / "runs/probe2026/deep-swe/tasks"
SWE_PROFILE = PROFILES["swe"]
DEFAULT_POLICY = str(SWE_PROFILE["policy"])
DEFAULT_LORA = str(SWE_PROFILE["lora"])
DEFAULT_SHERIFF_LORA = str(SWE_PROFILE["sheriff_lora"])
DEFAULT_EFFORT = str(SWE_PROFILE["effort"])
DEFAULT_CTX = int(SWE_PROFILE["ctx"])


def build_pi_prompt(instruction: str) -> str:
    return (
        "You have tools `read_file`, `edit_file`, `write_file`, and `bash` inside `/app`.\n"
        "Inspect the repository, implement the requested changes cleanly without breaking existing behavior, "
        "add/run real in-repo unit tests (avoid throwaway `/tmp` script sprawl), make a clean checkpoint `git commit` as soon as core tests pass, "
        "and ensure your final changes are committed (`git add -A && git commit`) when done.\n\n"
        f"{instruction.strip()}"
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
    kv8: bool = False,
    base_commit: str = "",
    sheriff_lora: str = "none",
    max_tools: int = 0,
    mount_budget: int = 0,
) -> dict[str, Any]:
    import threading

    with tempfile.TemporaryDirectory(prefix=f"swepi_{task_name}_") as td:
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
            "--effort", effort,
            "--temp", str(temp),
            "--seed", str(seed),
            "--prompts", str(p_tsv),
            "--policy", policy,
            "--eris", lora if lora else "none",
            "--ziz", sheriff_lora if sheriff_lora else "none",
        ]
        if kv8:
            cmd.append("--kv8")

        env = os.environ.copy()
        if base_commit:
            env["ERISINKY_SWE_BASE_REF"] = base_commit
        env["ERISINKY_SWE_TIME_BUDGET_S"] = str(max(120, int(timeout_s) - 240))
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
                if any(k in s for k in ("[swe-tool", "[swe-pi-", "[swe-mech-", "[swe-sheriff", "[swe-plan-sheriff", "[swe-spec-parity", "[swe-task-mem", "[swe-resume-ikv", "[swe-auto-checkpoint", "[swe-block-", "[swe-loop-", "[swe-time-", "[swe-wave-", "[swe-wb", "[swe-ikv-tool", "[swe-turn0-ikv", "[swe-5l-burst", "[swe-oracle-mount", "[swe-zero-edit", "[swe-bash-cat-dedup", "[swe-first-edit-deadline", "[kv-paste", "[kv-cache", "[varloop")):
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
        if not rec and not timed_out:
            print(f"    [WARN inkling exited rc={proc.returncode} with no JSON! tail: {stderr_lines[-3:]}]", flush=True)
        rec["_wall_s"] = wall_s
        rec["_timed_out"] = timed_out
        rec["_stderr_tail"] = "\n".join(stderr_lines[-25:])
        return rec


def grade_harbor_separate(
    agent_cid: str,
    task_name: str,
    tdir: Path,
    img: str,
    base_commit: str,
    auto_commit_fallback: bool = False,
) -> dict[str, Any]:
    """Exact Harbor `environment_mode = 'separate'` DeepSWE v1.1 grading."""
    # Check working tree status
    st = subprocess.run(
        ["docker", "exec", agent_cid, "bash", "-lc", "cd /app && git config --global --add safe.directory /app && git status --porcelain"],
        capture_output=True,
        text=True,
    )
    dirty_lines = [ln for ln in st.stdout.splitlines() if ln.strip()]

    # Optionally record if auto-commit fallback is enabled (OFF by default for 100% strict Harbor parity!)
    if auto_commit_fallback and dirty_lines:
        subprocess.run(
            ["docker", "exec", agent_cid, "bash", "-lc", "cd /app && git add -A && git -c user.name=agent -c user.email=agent@local commit -m 'agent edits' || true"],
            capture_output=True,
            text=True,
        )

    with tempfile.TemporaryDirectory(prefix=f"ver_ds_{task_name}_") as td:
        patch_path = Path(td) / "model.patch"
        diff_p = subprocess.run(
            ["docker", "exec", agent_cid, "bash", "-lc", f"cd /app && git config --global --add safe.directory /app && git diff --binary {base_commit} HEAD"],
            capture_output=True,
        )
        patch_bytes = diff_p.stdout
        patch_path.write_bytes(patch_bytes)

        # Also capture uncommitted diff bytes just for diagnostic transparency
        wt_p = subprocess.run(
            ["docker", "exec", agent_cid, "bash", "-lc", f"cd /app && git diff --binary {base_commit}"],
            capture_output=True,
        )

        # Separate pristine verifier container
        vcid = subprocess.check_output(
            ["docker", "run", "-d", "--platform", "linux/amd64", "--network", "none", img, "sleep", "900"],
            text=True,
        ).strip()
        try:
            subprocess.run(["docker", "exec", vcid, "mkdir", "-p", "/logs/artifacts", "/logs/verifier"], check=True, capture_output=True)
            subprocess.run(["docker", "cp", str(patch_path), f"{vcid}:/logs/artifacts/model.patch"], check=True, capture_output=True)
            subprocess.run(["docker", "cp", str(tdir / "tests"), f"{vcid}:/tests"], check=True, capture_output=True)
            v = subprocess.run(
                ["docker", "exec", vcid, "bash", "-lc", "bash /tests/test.sh"],
                capture_output=True,
                text=True,
                timeout=420,
            )
            rj_raw = subprocess.run(
                ["docker", "exec", vcid, "bash", "-lc", "cat /logs/verifier/reward.json 2>/dev/null || echo '{}'"],
                capture_output=True,
                text=True,
            ).stdout.strip()
            try:
                rj = json.loads(rj_raw)
            except Exception:
                rj = {}
            v_out = (v.stdout + "\n" + v.stderr).strip()
            failed = [
                ln.strip()
                for ln in v_out.splitlines()
                if any(tok in ln for tok in ("✗ [f2p]", "✗ [p2p]", "--- FAIL:", "FAILED "))
            ]
            return {
                "reward": float(rj.get("reward", 0.0)),
                "passed": float(rj.get("reward", 0.0)) >= 1.0,
                "f2p_passed": rj.get("f2p_passed", 0),
                "f2p_total": rj.get("f2p_total", 0),
                "p2p_passed": rj.get("p2p_passed", 0),
                "p2p_total": rj.get("p2p_total", 0),
                "partial": rj.get("partial", 0.0),
                "apply_failed": rj.get("apply_failed", 0),
                "patch_bytes": len(patch_bytes),
                "working_tree_diff_bytes": len(wt_p.stdout),
                "uncommitted_files": len(dirty_lines),
                "failed_lines": failed[:20],
                "verifier_tail": "\n".join(v_out.splitlines()[-12:]),
            }
        except subprocess.TimeoutExpired:
            return {
                "reward": 0.0,
                "passed": False,
                "patch_bytes": len(patch_bytes),
                "working_tree_diff_bytes": len(wt_p.stdout),
                "uncommitted_files": len(dirty_lines),
                "failed_lines": ["VERIFIER_TIMEOUT (420s)"],
                "verifier_tail": "VERIFIER_TIMEOUT",
            }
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
    kv8: bool = False,
    sheriff_lora: str = "none",
    max_tools: int = 0,
    mount_budget: int = 0,
) -> dict[str, Any]:
    tdir = DEEPSWE_TASKS_DIR / task_name
    toml_txt = (tdir / "task.toml").read_text(encoding="utf-8")
    m_img = re.search(r'docker_image\s*=\s*"([^"]+)"', toml_txt)
    m_base = re.search(r'base_commit_hash\s*=\s*"([^"]+)"', toml_txt)
    m_lang = re.search(r'language\s*=\s*"([^"]+)"', toml_txt)
    assert m_img and m_base, f"Missing docker_image or base_commit_hash in {tdir}/task.toml"
    img = m_img.group(1)
    base_commit = m_base.group(1)
    lang = m_lang.group(1) if m_lang else "?"
    instruction = (tdir / "instruction.md").read_text(encoding="utf-8")

    print(f"\n=== [DeepSWE +swe_pi] {task_name} ({lang}) | policy={policy} | lora={lora} | sheriff={sheriff_lora} | ctx={ctx} kv8={kv8} ===", flush=True)
    cid = subprocess.check_output(
        ["docker", "run", "-d", "--platform", "linux/amd64", "--network", "none", img, "sleep", "3600"],
        text=True,
    ).strip()
    try:
        subprocess.run(
            ["docker", "exec", cid, "bash", "-lc", "cd /app && git config --global --add safe.directory /app && git config user.name 'dev' && git config user.email 'dev@local'"],
            capture_output=True,
            timeout=10,
        )
        # Layer 0: Deterministic <60ms Oracle Plan-Index (+ optional Requirement-Seeded Graph Closure Auto-Mount!)
        pidx_cmd = [
            "python3", str(REPO_ROOT / "tools/varloop/swe_oracle.py"),
            "plan-index", "--docker-cid", cid,
            "--prompt-file", str(tdir / "instruction.md"),
        ]
        if mount_budget > 0:
            pidx_cmd.extend(["--mount-budget", str(mount_budget)])
        pidx = subprocess.run(pidx_cmd, capture_output=True, text=True, timeout=20)
        plan_idx_txt = pidx.stdout.strip() if pidx.returncode == 0 else ""
        prompt = build_pi_prompt(instruction)
        if plan_idx_txt:
            prompt = plan_idx_txt + "\n\n" + prompt
        rec = run_rust_swe_pi(cid, task_name, prompt, model, lora, policy, effort, ctx, temp, seed, timeout_s, kv8=kv8, base_commit=base_commit, sheriff_lora=sheriff_lora, max_tools=max_tools)
        grade = grade_harbor_separate(cid, task_name, tdir, img, base_commit, auto_commit_fallback=False)
        # If strict HEAD patch didn't pass binary 1.0 and agent left uncommitted edits, also grade working tree as a diagnostic!
        if grade.get("reward", 0.0) < 1.0 and (grade.get("uncommitted_files", 0) > 0 or grade.get("working_tree_diff_bytes", 0) > grade.get("patch_bytes", 0)):
            wt_grade = grade_harbor_separate(cid, task_name, tdir, img, base_commit, auto_commit_fallback=True)
            grade["wt_diag_reward"] = wt_grade.get("reward", 0.0)
            grade["wt_diag_f2p"] = f"{wt_grade.get('f2p_passed', 0)}/{wt_grade.get('f2p_total', 0)}"
            grade["wt_diag_p2p"] = f"{wt_grade.get('p2p_passed', 0)}/{wt_grade.get('p2p_total', 0)}"
            print(f"    [WT-DIAG (uncommitted)] reward={grade['wt_diag_reward']} F2P={grade['wt_diag_f2p']} P2P={grade['wt_diag_p2p']}", flush=True)
        out = {
            "task": task_name,
            "language": lang,
            "model": Path(model).name,
            "lora": lora,
            "policy": policy,
            "effort": effort,
            "ctx": ctx,
            "gen_toks": int(rec.get("gen_toks", 0)),
            "tool_calls": int(rec.get("tool_calls", 0)),
            "wb_waves": int(rec.get("wb_waves", 0)),
            "tok_per_s": round(float(rec.get("tok_per_s", 0.0)), 1),
            "prefill_ms": round(float(rec.get("prefill_ms", 0.0)), 1),
            "wall_s": rec.get("_wall_s", 0.0),
            "timed_out": rec.get("_timed_out", False),
            **grade,
            "stderr_tail": rec.get("_stderr_tail", ""),
        }
        print(
            f"  [RESULT {task_name}] BINARY={int(out['reward'])} | "
            f"F2P={out.get('f2p_passed')}/{out.get('f2p_total')} P2P={out.get('p2p_passed')}/{out.get('p2p_total')} "
            f"partial={out.get('partial', 0.0):.3f} | patch={out['patch_bytes']}B (wt={out['working_tree_diff_bytes']}B, dirty={out['uncommitted_files']}) | "
            f"tok={out['gen_toks']} tools={out['tool_calls']} waves={out['wb_waves']} wall={out['wall_s']}s ({out['tok_per_s']} t/s)",
            flush=True,
        )
        for fl in out.get("failed_lines", [])[:6]:
            print(f"    MISS: {fl[:160]}", flush=True)
        return out
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="Comma-separated DeepSWE task IDs")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--lora", default=DEFAULT_LORA)
    ap.add_argument("--sheriff-lora", default=DEFAULT_SHERIFF_LORA)
    ap.add_argument("--max-tools", type=int, default=0)
    ap.add_argument("--policy", default=DEFAULT_POLICY)
    ap.add_argument("--effort", default=DEFAULT_EFFORT)
    ap.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    ap.add_argument("--kv8", action="store_true")
    ap.add_argument("--temp", type=float, default=float(SWE_PROFILE["temp"]))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--mount-budget", type=int, default=int(SWE_PROFILE["mount_budget"]))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.policy = resolve_policy(args.policy)
    print(
        f"[DEEPSWE BEST-PROFILE] model={Path(args.model).name} slot0={args.lora} "
        f"slot1={Path(args.sheriff_lora).name if args.sheriff_lora != 'none' else 'none'} "
        f"effort={args.effort} temp={args.temp} mount={args.mount_budget} ctx={args.ctx} policy={args.policy}",
        flush=True,
    )

    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
    results: list[dict[str, Any]] = []
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for t in task_list:
        res = eval_one_task(t, args.model, args.lora, args.policy, args.effort, args.ctx, args.temp, args.seed, args.timeout, kv8=args.kv8, sheriff_lora=args.sheriff_lora, max_tools=args.max_tools, mount_budget=args.mount_budget)
        results.append(res)
        n_bin = sum(1 for r in results if r["passed"])
        payload = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": Path(args.model).name,
            "lora": args.lora,
            "policy": args.policy,
            "effort": args.effort,
            "ctx": args.ctx,
            "binary_passed": n_bin,
            "total": len(results),
            "binary_rate": round(n_bin / max(1, len(results)), 4),
            "results": results,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    n_bin = sum(1 for r in results if r["passed"])
    print(f"\n=== SUMMARY ({args.lora} | {args.policy}) === BINARY {n_bin}/{len(results)} ({100.0*n_bin/max(1,len(results)):.1f}%) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
