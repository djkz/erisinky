#!/usr/bin/env python3
"""6-Task Hard Multi-File Concurrency SWE A/B Runner (Astra Arm A vs Arm B with onto-oracle v0.4).

Runs `codex exec` (gpt-6.2-astra) against live isolated Docker containers (`--network none`)
for 2 Terminal-Bench 4.1 tasks + 4 DeepSWE tasks, then grades each solution using the exact
official isolated verifier containers.

Usage:
  python3 run_swe6_ab.py --arm baseline --tasks mvcc-lsm-compaction,wal-recovery-ordering --jobs 2
  python3 run_swe6_ab.py --arm oracle --tasks all --jobs 2
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any

PROBE_ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop/runs/probe2026")
BENCH_ROOT = Path("/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench")
BIN_DIR = BENCH_ROOT / "bin"
CODEX_BIN = "/Users/tima/.local/bin/codex"

TASKS: list[dict[str, str]] = [
    {"id": "mvcc-lsm-compaction", "suite": "tbench", "lang": "cpp"},
    {"id": "wal-recovery-ordering", "suite": "tbench", "lang": "python"},
    {"id": "aiomonitor-task-snapshots-diff", "suite": "deepswe", "lang": "python"},
    {"id": "scc-bounded-memory-spilling", "suite": "deepswe", "lang": "go"},
    {"id": "drizzle-orm-window-function-builders", "suite": "deepswe", "lang": "typescript"},
    {"id": "termenv-preserve-ansi-resets", "suite": "deepswe", "lang": "go"},
]


def run_cmd(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def task_paths(spec: dict[str, str]) -> tuple[Path, dict[str, Any], str, str, str]:
    tid = spec["id"]
    if spec["suite"] == "tbench":
        tdir = PROBE_ROOT / "tbench10/tasks" / tid
        toml = tomllib.loads((tdir / "task.toml").read_text())
        env_img = f"tb4-env-{tid}:latest"
        ver_img = f"tb4-ver-{tid}:latest"
        arch = run_cmd(["docker", "image", "inspect", "-f", "{{.Architecture}}", env_img], timeout=15).stdout.strip()
        return tdir, toml, env_img, ver_img, arch
    else:
        tdir = PROBE_ROOT / "deep-swe/tasks" / tid
        toml = tomllib.loads((tdir / "task.toml").read_text())
        img = toml["environment"]["docker_image"]
        arch = run_cmd(["docker", "image", "inspect", "-f", "{{.Architecture}}", img], timeout=15).stdout.strip()
        return tdir, toml, img, img, arch


def copy_artifacts_between_containers(src_cid: str, dst_cid: str, artifacts: list[str], tmp_dir: Path) -> int:
    copied = 0
    for art in artifacts:
        art_clean = art.rstrip("/")
        is_dir = art.endswith("/")
        local_dst = tmp_dir / f"art_{copied}"
        local_dst.mkdir(parents=True, exist_ok=True)
        cp1 = run_cmd(["docker", "cp", f"{src_cid}:{art_clean}", str(local_dst)], timeout=120)
        if cp1.returncode != 0:
            continue
        base_name = Path(art_clean).name
        parent_in_dst = str(Path(art_clean).parent)
        run_cmd(["docker", "exec", dst_cid, "mkdir", "-p", parent_in_dst], timeout=30)
        src_path = local_dst / base_name
        if is_dir:
            run_cmd(["docker", "exec", dst_cid, "mkdir", "-p", art_clean], timeout=30)
            cp2 = run_cmd(["docker", "cp", f"{src_path}/.", f"{dst_cid}:{art_clean}"], timeout=120)
        else:
            cp2 = run_cmd(["docker", "cp", str(src_path), f"{dst_cid}:{art_clean}"], timeout=120)
        if cp2.returncode == 0:
            copied += 1
    return copied


def verify_tbench(task_dir: Path, task_toml: dict[str, Any], agent_cid: str, ver_tag: str) -> dict[str, Any]:
    artifacts = task_toml.get("artifacts") or ["/app/"]
    with tempfile.TemporaryDirectory(prefix="swe6_tbver_") as td:
        td_p = Path(td)
        logs_dir = td_p / "verifier_logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        ver_cid = ""
        try:
            p = run_cmd(["docker", "run", "-d", "--network", "none", ver_tag, "sleep", "infinity"], timeout=60)
            if p.returncode != 0:
                return {"reward": -1.0, "status": "ENV_ERR", "verify_tail": p.stderr[-400:]}
            ver_cid = p.stdout.strip()
            copied = copy_artifacts_between_containers(agent_cid, ver_cid, artifacts, td_p)
            run_cmd(
                ["docker", "exec", ver_cid, "bash", "-lc", "mkdir -p /logs && chown root:root /logs && chmod 755 /logs"],
                timeout=30,
            )
            ev = run_cmd(["docker", "exec", ver_cid, "bash", "/tests/test.sh"], timeout=420)
            run_cmd(["docker", "cp", f"{ver_cid}:/logs/verifier/.", str(logs_dir)], timeout=60)
            reward = 0.0
            rjson: dict[str, Any] = {}
            rjf = logs_dir / "reward.json"
            rtxt = logs_dir / "reward.txt"
            if rjf.exists():
                try:
                    rjson = json.loads(rjf.read_text())
                    if "reward" in rjson:
                        reward = float(rjson["reward"])
                except Exception:
                    pass
            if rtxt.exists():
                try:
                    reward = float(rtxt.read_text().strip().splitlines()[0])
                except Exception:
                    pass
            tail = (ev.stdout + "\n" + ev.stderr).strip()[-1600:]
            return {
                "reward": reward,
                "reward_json": rjson,
                "copied_artifacts": copied,
                "verify_rc": ev.returncode,
                "verify_tail": tail,
            }
        finally:
            if ver_cid:
                run_cmd(["docker", "rm", "-f", ver_cid], timeout=30)


def verify_deepswe(task_dir: Path, task_toml: dict[str, Any], agent_cid: str, image: str) -> dict[str, Any]:
    base_commit = task_toml.get("metadata", {}).get("base_commit_hash", "HEAD")
    with tempfile.TemporaryDirectory(prefix="swe6_dsver_") as td:
        td_p = Path(td)
        art_dir = td_p / "artifacts"
        ver_dir = td_p / "verifier"
        art_dir.mkdir(parents=True, exist_ok=True)
        ver_dir.mkdir(parents=True, exist_ok=True)

        chk_uncomm = run_cmd(["docker", "exec", agent_cid, "bash", "-lc", "cd /app && git status --porcelain"], timeout=30)
        had_uncommitted = bool((chk_uncomm.stdout or "").strip())

        stat_out = run_cmd(
            ["docker", "exec", agent_cid, "bash", "-lc", f"cd /app && git diff --stat {base_commit} HEAD"],
            timeout=30,
        ).stdout.strip()

        collect_cmd = (
            f"cd /app && mkdir -p /logs/artifacts && git config --global --add safe.directory /app && "
            f"git diff --binary {base_commit} HEAD > /logs/artifacts/model.patch"
        )
        run_cmd(["docker", "exec", agent_cid, "bash", "-lc", collect_cmd], timeout=60)
        run_cmd(["docker", "cp", f"{agent_cid}:/logs/artifacts/model.patch", str(art_dir / "model.patch")], timeout=60)
        patch_bytes = (art_dir / "model.patch").stat().st_size if (art_dir / "model.patch").exists() else 0

        wt_patch_bytes = 0
        if patch_bytes == 0 and had_uncommitted:
            wt_cmd = f"cd /app && git add -A && git diff --binary --cached {base_commit} > /logs/artifacts/wt.patch"
            run_cmd(["docker", "exec", agent_cid, "bash", "-lc", wt_cmd], timeout=60)
            run_cmd(["docker", "cp", f"{agent_cid}:/logs/artifacts/wt.patch", str(art_dir / "wt.patch")], timeout=60)
            wt_patch_bytes = (art_dir / "wt.patch").stat().st_size if (art_dir / "wt.patch").exists() else 0

        if patch_bytes == 0:
            return {
                "reward": 0.0,
                "patch_bytes": 0,
                "wt_patch_bytes": wt_patch_bytes,
                "had_uncommitted": had_uncommitted,
                "diff_stat": stat_out,
                "verify_tail": "empty model.patch (no committed diff vs base_commit)",
            }

        tests_dir = task_dir / "tests"
        ev = run_cmd(
            [
                "docker", "run", "--rm", "--network", "none",
                "-v", f"{tests_dir}:/tests:ro",
                "-v", f"{art_dir}:/logs/artifacts:ro",
                "-v", f"{ver_dir}:/logs/verifier",
                image,
                "bash", "/tests/test.sh",
            ],
            timeout=600,
        )
        reward = 0.0
        rjson: dict[str, Any] = {}
        rjf = ver_dir / "reward.json"
        rtxt = ver_dir / "reward.txt"
        if rjf.exists():
            try:
                rjson = json.loads(rjf.read_text())
                if "reward" in rjson:
                    reward = float(rjson["reward"])
            except Exception:
                pass
        if rtxt.exists():
            try:
                reward = float(rtxt.read_text().strip().splitlines()[0])
            except Exception:
                pass
        tail = (ev.stdout + "\n" + ev.stderr).strip()[-1600:]
        return {
            "reward": reward,
            "reward_json": rjson,
            "patch_bytes": patch_bytes,
            "wt_patch_bytes": wt_patch_bytes,
            "had_uncommitted": had_uncommitted,
            "diff_stat": stat_out,
            "verify_rc": ev.returncode,
            "verify_tail": tail,
        }


def build_prompt(arm: str, spec: dict[str, str], instruction: str, cid: str) -> str:
    tid = spec["id"]
    is_deepswe = spec["suite"] == "deepswe"
    commit_rule = (
        "\n- IMPORTANT GIT COMMIT RULE: The evaluator scores `git diff <base_commit> HEAD` inside `/app`. "
        "Before finishing, make sure ALL your changes (including new files) are committed cleanly in `/app` "
        "(and if the task asks for a new branch from main, create/commit on it) so `git status` is clean.\n"
        if is_deepswe
        else "\n- Make sure all modified/added source and test files are saved cleanly under `/app`.\n"
    )
    env_block = f"""ENVIRONMENT:
- The target repository and build/test toolchain live inside a running Linux Docker container: `{cid}` at `/app`.
- You are running in a scratch directory on the host. Use the helper script `./ctr '<bash command>'` (which runs `docker exec -i {cid} bash -lc ...` in `/app`) to inspect files, edit files, compile, and run tests inside the container.
- For multi-line writes/patches inside the container, you can pipe heredocs or python scripts through `docker exec -i {cid} bash -lc '...'` or `docker cp`.
- Do NOT rely on files outside `/app` inside the container.{commit_rule}"""

    if arm == "baseline":
        return f"""You are solving a hard multi-file software engineering benchmark task (`{tid}`).

{env_block}
TASK INSTRUCTION:
{instruction}

WORKFLOW & OUTPUT REQUIREMENTS:
1. Explore `/app`, read all relevant files, identify concurrency/ordering/cross-file invariants, plan your edits across all affected files, implement them, and run thorough tests inside the container.
2. In your final response, include a concise `REASONING_SUMMARY:` section describing:
   - The key files/symbols you touched and the root cause / core design invariants.
   - How you planned, checked cross-file blast radius, and verified concurrency/edge cases.
   - The exact test commands you ran and their results.
"""
    else:
        return f"""You are solving a hard multi-file software engineering benchmark task (`{tid}`) using our native Rust Semantic-Ontology Oracle v0.5 (`/usr/local/bin/onto-oracle`, state file `/tmp/onto.state` inside container `{cid}`).

{env_block}
SEMANTIC-ONTOLOGY ORACLE v0.5 (`/usr/local/bin/onto-oracle --state /tmp/onto.state`):
Goal: Test an Obsidian-style verifiable knowledge vault + multi-turn "inspect file -> record grounded fact/constraint/invariant/edit -> query blast/links/check -> edit -> shared prove" workflow that compresses cross-file reasoning into a tiny verified graph (<300 tokens).

Key commands (run inside the container via `./ctr`, always with `--state /tmp/onto.state`):
  - `onto-oracle --state /tmp/onto.state ingest-code /app`
      Cleanly re-indexes C/C++/Go/TS/JS/Py/Rust files, symbols, imports/aliases, qualified calls, and concurrency/sync/ordering sites.
      Auto-relocates shifted working anchors and flags modified lines `STALE` / `STALE_PROOF` via content hashes!
  - `onto-oracle --state /tmp/onto.state query files [filter]`
  - `onto-oracle --state /tmp/onto.state query symbols [filter]`
  - `onto-oracle --state /tmp/onto.state query locks [filter]`   # mutex/lock/cond/event/wait/set/notify/atomic/chan/asyncio/fsync
  - `onto-oracle --state /tmp/onto.state query blast <sym_or_file> [--out|--rev|--both] [--depth 2]`  # flags ambiguous calls
  - `onto-oracle --state /tmp/onto.state query links <node_id>`  # Obsidian backlink card (status, hash, incoming & outgoing links)
  - `onto-oracle --state /tmp/onto.state find "<q1|q2>" [--file <sub_path>]`
  - `onto-oracle --state /tmp/onto.state show <rel_path> --lines 1:80`
  - `onto-oracle --state /tmp/onto.state node <id> <kind> "<value>" --anchor <rel_path:L#>`
      Kinds: `constraint`, `fact`, `invariant`, `bug`, `plan`, `edit`, `lemma`, `claim`.
      Line anchor `<rel_path:L#>` auto-verifies the line, prints its snippet, and stores a content hash for drift detection!
  - `onto-oracle --state /tmp/onto.state edge <src> <rel> <dst> [--anchor <id>] [--note "<txt>"]`
      Relations: `implies`, `contradicts`, `fixes`, `touches`, `blocks`, `depends_on`, `guards`, `proves`, `supersedes`.
  - `onto-oracle --state /tmp/onto.state batch`  (pipe multiple node/edge/query lines via stdin in ONE call!)
  - `onto-oracle --state /tmp/onto.state prove <proof_id> --nodes <n1,n2,...> --cmd "<shell test cmd>" [--timeout 120]`
      Runs the build/test/constraint check ONCE, stores ONE compact proof record, and marks all listed nodes `PROVED`/`DISPROVED`!
  - `onto-oracle --state /tmp/onto.state query check`      # audits STALE/STALE_PROOF anchors, CONFLICT, DISPROVED & open constraints/edits
  - `onto-oracle --state /tmp/onto.state query checklist`  # open vs PROVED constraints, invariants, bugs, plans, edits
  - `onto-oracle --state /tmp/onto.state query render`     # compact working-memory ontology graph

REQUIRED MULTI-TURN ORACLE WORKFLOW:
1. Start by running `ingest-code /app`, `query files`, and (if relevant) `query locks` / `query symbols`.
2. Record ALL hard spec requirements/constraints (e.g. forbidden imports, public API signatures, branch/commit rules, edge cases) as `constraint` / `invariant` nodes early so nothing gets violated at the end.
3. As you inspect files across turns, add grounded `fact`, `bug`, and per-file `edit` nodes with `--anchor <relpath:L#>` + semantic edges (use `batch`). Before editing shared symbols/types, run `query blast <symbol_or_file>`.
4. After edits, re-run `ingest-code /app` + `query check` (re-verify any `STALE`/`STALE_PROOF` anchors!) and run shared `prove <proof_id> --nodes ... --cmd "..."` on your test suite & constraint checks until `query check` reports `ALL_CLEAR`.
5. Do NOT put `/tmp/onto.state` inside `/app` (keep `/app` git working tree clean!).

TASK INSTRUCTION:
{instruction}

FINAL RESPONSE FORMAT (include both sections at the end):
1. `GRAPH_PROOF:` — paste the exact output of `onto-oracle --state /tmp/onto.state query render` and `query check`.
2. `ORACLE_FEEDBACK:` — candid engineering critique of `onto-oracle` v0.5 as an Obsidian-style verifiable knowledge store on this multi-file SWE task:
   - What actually saved turns/tokens or caught cross-file/concurrency/constraint bugs?
   - What was still friction, noisy, or missing in the multi-turn "look at file -> add verifiable fact -> link -> prove" knowledge-store flow?
   - Top 3 concrete upgrades for `onto-oracle` v0.6 (and how to structure a persistent verifiable knowledge store so a smaller <100K-context local model can reason cleanly over linked verified facts).
"""


def parse_codex_jsonl(events_path: Path) -> dict[str, Any]:
    usage = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
    turns = 0
    cmd_calls = 0
    oracle_calls = 0
    errors: list[str] = []
    if not events_path.exists():
        return {"usage": usage, "turns": 0, "cmd_calls": 0, "oracle_calls": 0, "errors": ["missing events"]}
    for line in events_path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        et = ev.get("type", "")
        if et == "turn.completed":
            turns += 1
            u = ev.get("usage") or {}
            usage["input_tokens"] += int(u.get("input_tokens", 0))
            usage["cached_input_tokens"] += int(u.get("cached_input_tokens", 0))
            usage["output_tokens"] += int(u.get("output_tokens", 0))
        elif et == "item.completed":
            item = ev.get("item") or {}
            if item.get("type") == "command_execution":
                cmd_calls += 1
                cmd_str = str(item.get("command") or "")
                if "onto-oracle" in cmd_str:
                    oracle_calls += 1
        elif et == "error" or et == "turn.failed":
            errors.append(str(ev)[:240])
    return {
        "usage": usage,
        "turns": turns,
        "cmd_calls": cmd_calls,
        "oracle_calls": oracle_calls,
        "errors": errors[:5],
    }


def run_one(spec: dict[str, str], arm: str, out_dir: Path, timeout_s: int, model: str | None) -> dict[str, Any]:
    tid = spec["id"]
    tdir, toml, env_img, ver_img, arch = task_paths(spec)
    instruction = (tdir / "instruction.md").read_text()
    work_dir = out_dir / f"work_{tid}"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    cname = f"swe6_{arm}_{tid}_{int(time.time())}_{os.getpid()}"
    cid = ""
    t0 = time.time()
    print(f"[{arm}] START {tid} ({spec['suite']}/{spec['lang']}, arch={arch})", flush=True)
    try:
        sp = run_cmd(["docker", "run", "-d", "--network", "none", "--name", cname, env_img, "sleep", "infinity"], timeout=60)
        if sp.returncode != 0:
            raise RuntimeError(f"docker run failed: {sp.stderr[-400:]}")
        cid = sp.stdout.strip()

        if arm == "oracle":
            bin_name = "onto-oracle-linux-arm64" if "arm64" in arch or "aarch64" in arch else "onto-oracle-linux-amd64"
            bin_path = BIN_DIR / bin_name
            if not bin_path.exists():
                raise RuntimeError(f"missing linux binary: {bin_path}")
            cp = run_cmd(["docker", "cp", str(bin_path), f"{cid}:/usr/local/bin/onto-oracle"], timeout=30)
            if cp.returncode != 0:
                raise RuntimeError(f"docker cp onto-oracle failed: {cp.stderr}")
            run_cmd(["docker", "exec", cid, "chmod", "+x", "/usr/local/bin/onto-oracle"], timeout=15)

        ctr_script = work_dir / "ctr"
        ctr_script.write_text(f"#!/usr/bin/env bash\nexec docker exec -i {cid} bash -lc \"cd /app && $*\"\n")
        ctr_script.chmod(ctr_script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        prompt = build_prompt(arm, spec, instruction, cid)
        (out_dir / f"prompt_{tid}.txt").write_text(prompt)
        events_path = out_dir / f"events_{tid}.jsonl"
        final_path = out_dir / f"final_{tid}.txt"

        cmd = [
            CODEX_BIN, "exec",
            "--dangerously-bypass-approvals-and-sandbox",
            "--skip-git-repo-check",
            "--json",
            "-C", str(work_dir),
            "-o", str(final_path),
        ]
        if model:
            cmd += ["-m", model]
        cmd.append("-")

        codex_rc = -1
        timed_out = False
        with open(events_path, "w") as evf:
            try:
                proc = subprocess.run(
                    cmd,
                    input=prompt,
                    stdout=evf,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=timeout_s,
                )
                codex_rc = proc.returncode
                if proc.stderr:
                    (out_dir / f"stderr_{tid}.txt").write_text(proc.stderr)
            except subprocess.TimeoutExpired:
                timed_out = True
                codex_rc = 124

        solve_s = round(time.time() - t0, 1)

        # Snapshot oracle state & rendered graph if Arm B
        oracle_render = ""
        if arm == "oracle":
            run_cmd(["docker", "cp", f"{cid}:/tmp/onto.state", str(out_dir / f"onto_{tid}.state")], timeout=30)
            rr = run_cmd(
                ["docker", "exec", cid, "bash", "-lc", "if [ -f /tmp/onto.state ]; then onto-oracle --state /tmp/onto.state query render; echo '---'; onto-oracle --state /tmp/onto.state query checklist; fi"],
                timeout=30,
            )
            oracle_render = rr.stdout.strip()
            (out_dir / f"graph_{tid}.txt").write_text(oracle_render)

        # Run official isolated verifier
        tv0 = time.time()
        if spec["suite"] == "tbench":
            ver = verify_tbench(tdir, toml, cid, ver_img)
        else:
            ver = verify_deepswe(tdir, toml, cid, ver_img)
        verify_s = round(time.time() - tv0, 1)

        stats = parse_codex_jsonl(events_path)
        final_txt = final_path.read_text(errors="replace") if final_path.exists() else ""
        rec = {
            "task": tid,
            "suite": spec["suite"],
            "lang": spec["lang"],
            "arm": arm,
            "reward": ver.get("reward", 0.0),
            "reward_json": ver.get("reward_json", {}),
            "passed": float(ver.get("reward", 0.0)) >= 1.0,
            "solve_s": solve_s,
            "verify_s": verify_s,
            "codex_rc": codex_rc,
            "timed_out": timed_out,
            "usage": stats["usage"],
            "turns": stats["turns"],
            "cmd_calls": stats["cmd_calls"],
            "oracle_calls": stats["oracle_calls"],
            "errors": stats["errors"],
            "diff_stat": ver.get("diff_stat", ""),
            "patch_bytes": ver.get("patch_bytes"),
            "had_uncommitted": ver.get("had_uncommitted"),
            "verify_rc": ver.get("verify_rc"),
            "verify_tail": ver.get("verify_tail", "")[-800:],
            "oracle_render_chars": len(oracle_render),
            "final_chars": len(final_txt),
        }
        (out_dir / f"result_{tid}.json").write_text(json.dumps(rec, indent=2))
        u = stats["usage"]
        print(
            f"[{arm}] DONE  {tid}: reward={rec['reward']} (PASS={rec['passed']}) | "
            f"solve={solve_s}s ver={verify_s}s | in={u['input_tokens']} (cached={u['cached_input_tokens']}) "
            f"out={u['output_tokens']} | cmds={stats['cmd_calls']} (onto={stats['oracle_calls']})",
            flush=True,
        )
        return rec
    except Exception as e:
        dt = round(time.time() - t0, 1)
        print(f"[{arm}] ERROR {tid} after {dt}s: {e}", flush=True)
        rec = {"task": tid, "arm": arm, "reward": -1.0, "passed": False, "error": str(e), "solve_s": dt}
        (out_dir / f"result_{tid}.json").write_text(json.dumps(rec, indent=2))
        return rec
    finally:
        if cid:
            run_cmd(["docker", "rm", "-f", cid], timeout=30)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["baseline", "oracle"], required=True)
    ap.add_argument("--tasks", default="all", help="Comma-separated task IDs or 'all'")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    if args.tasks == "all":
        selected = TASKS
    else:
        want = {t.strip() for t in args.tasks.split(",") if t.strip()}
        selected = [t for t in TASKS if t["id"] in want]
        if not selected:
            raise SystemExit(f"No tasks matched: {want}")

    out_dir = Path(args.out_dir) if args.out_dir else (BENCH_ROOT / f"swe6_{args.arm}")
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(run_one, spec, args.arm, out_dir, args.timeout, args.model) for spec in selected]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())

    # Merge with any prior task results in out_dir so incremental runs build one summary
    merged: dict[str, dict[str, Any]] = {}
    for p in sorted(out_dir.glob("result_*.json")):
        try:
            r = json.loads(p.read_text())
            merged[r["task"]] = r
        except Exception:
            pass
    ordered = [merged[t["id"]] for t in TASKS if t["id"] in merged]
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(ordered, indent=2))

    passed = sum(1 for r in ordered if r.get("passed"))
    print(f"\n=== SWE6 [{args.arm}] SUMMARY ({passed}/{len(ordered)} PASSED) ===", flush=True)
    for r in ordered:
        u = r.get("usage") or {}
        rj = r.get("reward_json") or {}
        print(
            f"  {r['task']:40s} reward={r.get('reward')} partial={rj.get('partial_reward', '-')} "
            f"solve={r.get('solve_s')}s in={u.get('input_tokens', 0)} out={u.get('output_tokens', 0)} "
            f"cmds={r.get('cmd_calls', 0)} onto={r.get('oracle_calls', 0)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
