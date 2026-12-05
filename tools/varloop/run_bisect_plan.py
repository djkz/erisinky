#!/usr/bin/env python3
"""Orchestrator-Driven High-Memory Proactive Council Commit-Plan + Pure-Builder `missing_info` Runner.

Architecture:
  0. PHASE 0 GROUND-TRUTH PROBE (<2s): deterministic `swe_oracle.py plan-index --json` probes live container
     test runners (`VERIFIED_TEST_RUNNERS`, `has_makefile`, `make_targets`, `example_test_files`) + O(N) repo graph
     + uncapped `1L` `.zrk` pre-pack (up to 140K chars = ~35K-45K tokens of verbatim source + sibling tests!).
  1. PHASE 1-2 HIGH-MEMORY COMMIT-PLAN DRAFT: mounts `1L` `.zrk` repo + 7-Lens Council (`council_7lens.md`)
     + verified runners -> drafts 2-4 atomic Red-Green commits.
  2. PHASE 3 PROACTIVE SHERIFF PLAN-GATE + HARD `validate_and_fix_plan()`:
     - Sheriff `.ilora` rides the EXACT SAME warm `1L` `.zrk` slabs (<1s paste!) to audit the Draft Plan JSON
       BEFORE Slice 1 starts: splits out missing concurrency-barrier / storage-budget / spec-surface commits
       and RED-FLAGS missing tests for any recorded Builder misses.
     - Deterministic `validate_and_fix_plan()` checks every `oracle_cmd` binary against live container `PATH`
       so `oracle_rc=127` is structurally impossible.
  3. PHASE 4 PURE-BUILDER PER-SLICE (8K-20K lean KV -> 90-105 t/s!) + `missing_info` KV REPOPULATION:
     - Builder has `edit_file`, `write_file`, `bash`, and `missing_info(need)` (unmounted `read_file` auto-intercepted!).
     - On `missing_info`: logs a `BUILDER_MISS` (so Sheriff will red-flag missing tests for that blindspot!),
       retriggers Plan Researcher over the warm `1L` `.zrk` repo pool, mounts the exact missing untruncated
       file slabs + research brief, and resumes Builder on a fresh, fixed KV cache (preserving all edits!).
  4. BISECT / UNWIND ON INVALIDATION + OFFICIAL GRADING (untouched TB4.1 / Harbor DeepSWE verifier).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from best_profiles import DEFAULT_DSPARK, DEFAULT_MODEL, PROFILES, resolve_policy

REPO_ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop")
INKLING_BIN = REPO_ROOT / "target/release/inkling"
TB4_TASKS_DIR = REPO_ROOT / "runs/probe2026/tbench10/tasks"
DEEPSWE_TASKS_DIR = REPO_ROOT / "runs/probe2026/deep-swe/tasks"

COUNCIL_7LENS_MOUNT = (
    "<<< KV_MOUNT /oracle/council_7lens.md >>>\n"
    "# 7-Lens Adversarial Engineering Invariants Council\n"
    "Apply ALL 7 lenses to EVERY modified and untouched file before declaring GREEN:\n"
    "1. RESOURCE & STORAGE BUDGET (Kleppmann / CALM): Does the fix pass correctness only by keeping ALL historical versions, tombstones, buffers, or probe slots? Check 1,000x repeated overwrites of one key, memory/disk amplification, and whether dead entries below the active floor/watermark are actually reclaimed.\n"
    "2. RETRACTION, IDEMPOTENCY & INTERACTING FSMs (Khourshid / Lamport): On merge, truncation, rollback, retry, or double-replay, are previously emitted/fired results properly retracted/updated, and are partial/unpublished tails preserved without corruption? Check every cross-product transition `FSM_A x FSM_B`.\n"
    "3. EMPTY, IDLE & BACKPRESSURE / PERMIT LEAKS (Brooker / Nygard): Check 0 items, 1 item, an idle/silent source alongside active sources (must not stall liveness/watermarks), interleaved multi-key out-of-order completions, bounded queues, and leaked half-open permits/slots on error or success paths.\n"
    "4. DOMAIN TYPES, MULTI-PARAM & BOUNDARY GEOMETRY (Wlaschin / King): Check illegal state combinations, multi-parameter delimiters (';', escaped/nested attributes), wide/multi-byte Unicode right at a truncation boundary, and exact `<` vs `<=` / off-by-one boundaries.\n"
    "5. UNTOUCHED CALLERS, HEADERS & LEAK SURFACES (Fowler / Nygard): Check every file in the dependency graph (including headers, build outputs, response headers, sourcemaps, and required CLI/file deliverables) for missed updates or leaked internals.\n"
    "6. DIFFERENTIAL REFERENCE ORACLE & DETERMINISM (Jepsen / TigerBeetle DST): Contrast the implementation against a simple brute-force reference model over randomized interleaved sequences, crash-between-flush-and-ack, injected clocks, and boundary inputs.\n"
    "7. HOUSE-STYLE & CROSS-FILE CONSISTENCY (Ousterhout / Hickey): Check if the codebase uses a less-common local house convention across sibling files (injected Clock interface, explicit sentinel error returns, shared canonical constants module, immutable copy-on-write helpers, deterministic tie-breakers) — flag ANY deviation in the diff as a real bug.\n"
    "<<< END_KV_MOUNT /oracle/council_7lens.md >>>"
)


def docker_exec(cid: str, cmd: str, timeout: int = 120) -> tuple[int, str]:
    p = subprocess.run(
        ["docker", "exec", cid, "bash", "-lc", cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return p.returncode, (p.stdout + ("\n" + p.stderr if p.stderr else "")).strip()


def snapshot_green(cid: str, is_git: bool, label: str) -> str:
    if is_git:
        rc, out = docker_exec(cid, "cd /app && git rev-parse HEAD")
        return out.strip() if rc == 0 else ""
    snap = f"/tmp/.green_snap_{label}.tar"
    docker_exec(cid, f"tar -cf {snap} -C /app . 2>/dev/null || true")
    return snap


def unwind_to_green(cid: str, is_git: bool, snap: str) -> None:
    if not snap:
        return
    if is_git:
        docker_exec(cid, f"cd /app && git reset --hard {snap} && git clean -fd")
    else:
        docker_exec(cid, f"rm -rf /app/* && tar -xf {snap} -C /app")


def read_numbered_mount(cid: str, rel_path: str, max_chars: int = 48000) -> str:
    rel = rel_path.lstrip("/")
    if rel.startswith("app/"):
        rel = rel[4:]
    py = (
        "import sys\n"
        f"p='/app/{rel}'\n"
        "try:\n txt=open(p,errors='ignore').read()\n"
        "except Exception:\n sys.exit(0)\n"
        f"if len(txt)>{max_chars}: txt=txt[:int({max_chars}*0.72)]+'\\n... (truncated — call missing_info if you need omitted lines)\\n'+txt[-int({max_chars}*0.25):]\n"
        "print('\\n'.join(f'{i+1:>4}: {ln}' for i,ln in enumerate(txt.splitlines())))"
    )
    p = subprocess.run(["docker", "exec", cid, "python3", "-c", py], capture_output=True, text=True, timeout=15)
    body = p.stdout.rstrip("\n")
    if not body:
        return ""
    return f"<<< KV_MOUNT /app/{rel} >>>\n{body}\n<<< END_KV_MOUNT /app/{rel} >>>"


def render_task_memory(
    version: int,
    slices: list[dict[str, Any]],
    completed: list[str],
    verified: list[str],
    retracted: list[str],
    builder_misses: list[str],
    scratch_notes: str,
) -> str:
    plan_lines = []
    for s in slices:
        mark = "[DONE]" if s["id"] in completed else "[TODO]"
        plan_lines.append(
            f"- {mark} {s['id']} ({', '.join(s.get('files', []))}): {s.get('goal', '')} | oracle=`{s.get('oracle_cmd', '')}`"
        )
    return (
        f"# SHARED TASK MEMORY & SCRATCHPAD (v{version})\n\n"
        "## BISECTABLE_COMMIT_PLAN\n"
        + ("\n".join(plan_lines) if plan_lines else "- (pending)")
        + "\n\n## VERIFIED_STATE\n"
        + ("\n".join(f"- {v}" for v in verified) if verified else "- (initial)")
        + "\n\n## BUILDER_MISSES_REQUIRING_TESTS\n"
        + ("\n".join(f"- {m}" for m in builder_misses) if builder_misses else "- (none yet)")
        + "\n\n## RETRACTED_DO_NOT_RETRY\n"
        + ("\n".join(f"- {r}" for r in retracted) if retracted else "- (none)")
        + "\n\n## SCRATCHPAD_NOTES\n"
        + (scratch_notes.strip() if scratch_notes.strip() else "- (add concise architectural notes here)")
        + "\n"
    )


def write_task_memory(cid: str, doc: str) -> None:
    subprocess.run(
        ["docker", "exec", "-i", cid, "bash", "-lc", "cat > /tmp/task_memory.md"],
        input=doc,
        text=True,
        capture_output=True,
        timeout=15,
    )


def read_scratchpad_notes(cid: str) -> str:
    py = (
        "import os\np='/tmp/task_memory.md'\n"
        "if os.path.isfile(p):\n"
        " txt=open(p,errors='ignore').read()\n"
        " k='## SCRATCHPAD_NOTES'\n"
        " print(txt.split(k,1)[1].strip()[:1400] if k in txt else '')"
    )
    p = subprocess.run(["docker", "exec", cid, "python3", "-c", py], capture_output=True, text=True, timeout=10)
    return p.stdout.strip()


def pick_fallback_runner(env_info: dict[str, Any], target_test_file: str = "") -> str:
    runners = env_info.get("verified_runners") or []
    has_mk = bool(env_info.get("has_makefile"))
    mk_tgts = set(env_info.get("make_targets") or [])
    if target_test_file and target_test_file.endswith(".py"):
        for r in runners:
            if r.startswith("pytest "):
                return f"pytest {target_test_file} -q"
            if r.startswith("python3 -m pytest"):
                return f"python3 -m pytest {target_test_file} -q"
            if r.startswith("python -m pytest"):
                return f"python -m pytest {target_test_file} -q"
        for r in runners:
            if r.startswith("python3 -m unittest"):
                return f"python3 -m unittest {target_test_file}"
            if r.startswith("python -m unittest"):
                return f"python -m unittest {target_test_file}"
            if r.startswith("stestr "):
                stem = Path(target_test_file).stem
                return f"stestr run {stem}"
        return f"python3 {target_test_file}"
    if has_mk and "test" in mk_tgts:
        return "make -C /app test"
    for r in runners:
        if r.startswith("go test"):
            return "go test ./..."
        if r.startswith("cargo test"):
            return "cargo test"
        if r.startswith("ctest"):
            return "ctest --output-on-failure"
        if r.startswith("bun test"):
            return "bun test"
        if r.startswith("npm test"):
            return "npm test"
        if r.startswith("pytest "):
            ex = (env_info.get("example_test_files") or [""])[0]
            return f"pytest {ex} -q" if ex else "pytest -q"
        if r.startswith("python3 -m pytest"):
            ex = (env_info.get("example_test_files") or [""])[0]
            return f"python3 -m pytest {ex} -q" if ex else "python3 -m pytest -q"
        if r.startswith("python3 -m unittest"):
            return "python3 -m unittest discover -s tests"
        if r.startswith("stestr "):
            return "stestr run"
    return "python3 -m unittest discover"


def validate_and_fix_plan(cid: str, slices: list[dict[str, Any]], env_info: dict[str, Any]) -> list[dict[str, Any]]:
    """Hard deterministic Phase-3 validator: verifies EVERY slice's oracle_cmd binary exists in container!
    Makes hallucinated missing test runners (`oracle_rc=127` / missing Makefile `rc=2`) structurally impossible.
    """
    if not slices:
        return slices
    has_mk = bool(env_info.get("has_makefile"))
    mk_tgts = set(env_info.get("make_targets") or [])
    verified_runners = env_info.get("verified_runners") or []
    has_py3_pytest = any(r.startswith("python3 -m pytest") for r in verified_runners)
    has_py_pytest = any(r.startswith("python -m pytest") for r in verified_runners)
    has_pytest_bin = any(r.startswith("pytest ") for r in verified_runners)
    has_unittest3 = any(r.startswith("python3 -m unittest") for r in verified_runners)
    has_unittest = any(r.startswith("python -m unittest") for r in verified_runners)
    has_stestr = any(r.startswith("stestr ") for r in verified_runners)

    # Probe exact binary existence inside container in one fast call
    check_bins = set()
    for sl in slices:
        cmd = (sl.get("oracle_cmd") or "").strip()
        for seg in re.split(r"&&|\|\||;", cmd):
            toks = seg.strip().split()
            for t in toks:
                if "=" in t and not t.startswith("-"):
                    continue
                if t in ("cd", "env", "timeout"):
                    continue
                check_bins.add(t)
                break
    avail: dict[str, bool] = {}
    if check_bins:
        py_chk = (
            "import json, shutil, sys\n"
            "bins = sys.argv[1:]\n"
            "print(json.dumps({b: bool(shutil.which(b)) for b in bins}))"
        )
        p = subprocess.run(["docker", "exec", cid, "python3", "-c", py_chk, *sorted(check_bins)], capture_output=True, text=True, timeout=10)
        try:
            avail = json.loads(p.stdout.strip())
        except Exception:
            avail = {}

    fixed = []
    for sl in slices:
        sl = dict(sl)
        cmd = (sl.get("oracle_cmd") or "").strip()
        # Guess test file from slice files or oracle_cmd
        tf_match = re.search(r"([A-Za-z0-9_./-]*test[A-Za-z0-9_./-]*\.py)", cmd)
        test_file = tf_match.group(1) if tf_match else next((f for f in sl.get("files", []) if "test" in f.lower() and f.endswith(".py")), "")
        orig_cmd = cmd
        reason = ""

        # Case 1: `make` requested when no Makefile or nonexistent target
        if re.search(r"(^|[;&|]\s*)make\b", cmd):
            if not has_mk or not avail.get("make", False):
                cmd = pick_fallback_runner(env_info, test_file)
                reason = "no Makefile in /app"
            else:
                req_tgts = re.findall(r"\bmake\b(?:\s+-C\s+\S+)?\s+([A-Za-z0-9_.-]+)", cmd)
                bad_tgts = [t for t in req_tgts if t not in mk_tgts]
                if bad_tgts and mk_tgts:
                    cmd = pick_fallback_runner(env_info, test_file)
                    reason = f"missing make target(s) {bad_tgts}"

        # Case 2: `pytest` requested when pytest isn't installed
        elif re.search(r"(^|[;&|]\s*)pytest\b", cmd) and not has_pytest_bin:
            if has_py3_pytest:
                cmd = re.sub(r"(^|[;&|]\s*)pytest\b", r"\1python3 -m pytest", cmd)
                reason = "rewrote pytest -> python3 -m pytest"
            elif has_py_pytest:
                cmd = re.sub(r"(^|[;&|]\s*)pytest\b", r"\1python -m pytest", cmd)
                reason = "rewrote pytest -> python -m pytest"
            elif test_file and (has_unittest3 or has_unittest):
                pybin = "python3" if has_unittest3 else "python"
                cmd = f"{pybin} -m unittest {test_file}"
                reason = "pytest missing; rewrote -> unittest"
            elif has_stestr and test_file:
                cmd = f"stestr run {Path(test_file).stem}"
                reason = "pytest missing; rewrote -> stestr"
            else:
                cmd = pick_fallback_runner(env_info, test_file)
                reason = "pytest missing; switched to verified runner"

        # Case 3: `python -m pytest` or `python3 -m pytest` when pytest module missing
        elif re.search(r"\bpython3?\s+-m\s+pytest\b", cmd) and not (has_py3_pytest or has_py_pytest):
            if test_file and (has_unittest3 or has_unittest):
                pybin = "python3" if has_unittest3 else "python"
                cmd = f"{pybin} -m unittest {test_file}"
                reason = "pytest module missing; rewrote -> unittest"
            else:
                cmd = pick_fallback_runner(env_info, test_file)
                reason = "pytest module missing; switched to verified runner"

        # Case 4: Generic missing primary binary check
        elif not cmd:
            cmd = pick_fallback_runner(env_info, test_file)
            reason = "empty oracle_cmd"
        else:
            first_seg = re.split(r"&&|\|\||;", cmd)[0].strip().split()
            first_bin = next((t for t in first_seg if not ("=" in t and not t.startswith("-")) and t not in ("cd", "env", "timeout")), "")
            if first_bin and first_bin in avail and not avail[first_bin]:
                cmd = pick_fallback_runner(env_info, test_file)
                reason = f"binary `{first_bin}` not found on PATH"

        if cmd != orig_cmd:
            print(f"  [VALIDATE-PLAN FIX `{sl.get('id')}`] ({reason}): `{orig_cmd}` -> `{cmd}`", flush=True)
        sl["oracle_cmd"] = cmd
        fixed.append(sl)
    return fixed


def run_inkling_step(
    prompt_id: str,
    prompt: str,
    *,
    model: str,
    policy: str,
    lora: str,
    sheriff_lora: str,
    effort: str,
    ctx: int,
    max_new: int,
    temp: float,
    seed: int,
    timeout_s: int,
    extra_flags: list[str],
    extra_env: dict[str, str],
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="bisect_step_") as td:
        p_tsv = Path(td) / "prompts.tsv"
        safe = prompt.replace("\r", "").replace("\t", "    ").replace("\n", "\\n")
        p_tsv.write_text(f"{prompt_id}\t{safe}\n", encoding="utf-8")
        cmd = [
            str(INKLING_BIN),
            "varloop-bench",
            "-m", model,
            "--dspark", DEFAULT_DSPARK,
            "-c", str(ctx),
            "-n", str(max_new),
            "--effort", str(effort),
            "--temp", str(temp),
            "--seed", str(seed),
            "--prompts", str(p_tsv),
            "--policy", policy,
            "--eris", lora,
            "--ziz", sheriff_lora,
        ] + extra_flags
        env = os.environ.copy()
        env.setdefault("ERISINKY_IKV_SHARED_DIR", "/tmp/inkling_zrk_shared")
        env.setdefault("ERISINKY_IKV_PACK_LOOPS", "1")
        env.setdefault("ERISINKY_5L_BURST_TOKS", "16")
        env.update(extra_env)
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout_s)
            timed_out = False
            out_txt, err_txt = p.stdout, p.stderr
        except subprocess.TimeoutExpired as e:
            timed_out = True
            out_txt = (e.stdout or b"").decode("utf-8", errors="ignore") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err_txt = (e.stderr or b"").decode("utf-8", errors="ignore") if isinstance(e.stderr, bytes) else (e.stderr or "")
        wall_s = round(time.time() - t0, 2)
        rec: dict[str, Any] = {}
        for ln in out_txt.splitlines():
            if ln.strip().startswith("{"):
                try:
                    rec = json.loads(ln)
                except Exception:
                    pass
        rec["_wall_s"] = wall_s
        rec["_timed_out"] = timed_out
        rec["_stderr_tail"] = "\n".join(err_txt.splitlines()[-30:])
        # Detect clean `missing_info` signal emitted by Pure-Builder!
        mi_need = ""
        for ln in err_txt.splitlines():
            if "[MISSING_INFO_SIGNAL]" in ln:
                mi_need = ln.split("[MISSING_INFO_SIGNAL]", 1)[1].strip()
        if not mi_need and "[MISSING_INFO_SIGNAL]" in rec.get("text", ""):
            mi_need = rec["text"].split("[MISSING_INFO_SIGNAL]", 1)[1].splitlines()[0].strip()
        rec["_missing_info"] = mi_need
        return rec


def append_cot_trace(cot_path: Path | None, phase: str, rec: dict[str, Any], meta: dict[str, Any] | None = None) -> None:
    if not cot_path:
        return
    try:
        cot_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "phase": phase,
            "wall_s": rec.get("_wall_s", 0.0),
            "gen_toks": rec.get("gen_toks", 0),
            "tok_per_s": rec.get("tok_per_s", 0.0),
            "timed_out": rec.get("_timed_out", False),
            "missing_info": rec.get("_missing_info", ""),
            "meta": meta or {},
            "text": rec.get("text", ""),
            "stderr_tail": rec.get("_stderr_tail", ""),
        }
        with cot_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        pass


def parse_commit_plan(raw_text: str) -> list[dict[str, Any]]:
    txt = raw_text
    if "<|content_text|>" in txt:
        txt = txt.rsplit("<|content_text|>", 1)[-1]
    txt = txt.split("<|end_message|>", 1)[0].strip()
    m = re.search(r"```json\s*(\[.*?\])\s*```", txt, re.S) or re.search(r"(\[\s*\{.*?\}\s*\])", txt, re.S)
    if not m:
        return []
    try:
        arr = json.loads(m.group(1))
    except Exception:
        return []
    out = []
    for i, item in enumerate(arr[:5], 1):
        if not isinstance(item, dict):
            continue
        files = [str(f).strip() for f in (item.get("files") or []) if str(f).strip()][:5]
        out.append({
            "id": str(item.get("id") or f"s{i}"),
            "files": files,
            "context_files": list(dict.fromkeys([str(f).strip() for f in (item.get("context_files") or []) if str(f).strip()])),
            "red_test": str(item.get("red_test") or "Write failing test reproducing this slice's requirement").strip(),
            "oracle_cmd": str(item.get("oracle_cmd") or "").strip(),
            "goal": str(item.get("goal") or "").strip(),
            "invariants": str(item.get("invariants") or "").strip(),
        })
    return out


def generate_commit_plan(
    instruction: str,
    plan_index_txt: str,
    task_mem_doc: str,
    *,
    model: str,
    planner_lora: str,
    extra_flags: list[str],
    replan_reason: str = "",
    completed_slices: list[str] | None = None,
    cot_path: Path | None = None,
) -> tuple[list[dict[str, Any]], float]:
    done_list = completed_slices or []
    replan_blk = ""
    if replan_reason:
        replan_blk = (
            f"\nREPLAN TRIGGER (previous theory invalidated):\n{replan_reason}\n"
            f"ALREADY COMMITTED & GREEN SLICES (DO NOT re-emit or redo these!): {', '.join(done_list) if done_list else '(none)'}\n"
            "Output ONLY the 1-2 REMAINING smallest slices needed to finish the uncompleted requirements (including any missing regression test for logged Builder misses)!\n"
        )
    mem_mount = f"\n<<< KV_MOUNT /oracle/task_memory.md >>>\n{task_mem_doc.strip()}\n<<< END_KV_MOUNT /oracle/task_memory.md >>>\n" if task_mem_doc else ""
    pidx_trimmed = plan_index_txt[:140000] if len(plan_index_txt) > 140000 else plan_index_txt
    max_slices_txt = "1 to 2 REMAINING" if replan_reason else "2 to 5"
    prompt = (
        f"{pidx_trimmed}\n\n{COUNCIL_7LENS_MOUNT}\n{mem_mount}\n"
        "[HIGH-MEMORY BISECTABLE COMMIT-PLANNER — TOOLS ARE DISABLED — DO NOT CALL ANY TOOLS]\n"
        f"You are the Lead Architect designing a BISECTABLE COMMIT-PLAN of {max_slices_txt} smallest atomic commits.\n"
        "Tools are DISABLED for this planning turn — do NOT emit any tool call. Use ONLY the mounted verbatim codebase, sibling tests, verified runners, and 7-Lens Council above.\n"
        "STRICT RULES:\n"
        "1. Every commit touches only 1-3 coupled files (`files`) so each slice executes in lean KV (`90-105 t/s`). Add any read-only reference files needed in `context_files`.\n"
        "2. Pair EVERY commit with its OWN smallest RED-GREEN test (`red_test`) written BEFORE editing production code, matching the repo's real test style shown above.\n"
        "3. `oracle_cmd` MUST use ONLY a command from `VERIFIED_TEST_RUNNERS` above (NEVER invent `make` if MAKEFILE_TARGETS is NONE, NEVER invent `pytest` if absent!).\n"
        "4. PROACTIVE COUNCIL INVARIANTS: Whenever the Task Specification ACTUALLY requires live concurrency/blocking/ordering OR storage/reclamation/memory bounds, NEVER lump it into a generic commit — split it into its OWN dedicated commit with a fault-injected / stress RED test (do NOT invent synthetic slices for constraints not in the spec!).\n"
        "5. Explicitly cover EVERY literal route (`/api/...`), CLI flag, and public API named in the spec.\n"
        f"{replan_blk}\n"
        "=== TASK SPECIFICATION ===\n"
        f"{instruction.strip()[:6500]}\n\n"
        "Output ONLY a ```json [...] ``` array of objects with keys: `id`, `files`, `context_files`, `red_test`, `oracle_cmd`, `invariants`, `goal`. Do NOT call any tools."
    )
    plan_policy = "4L+ws5p+dspark+loopcd:0.25+dyn_think+l17_ctrl:0.0:0.0:0.985:4096:0:4:512:64+fast_emit+exec_cap:1024"
    rec = run_inkling_step(
        "bisect_planner",
        prompt,
        model=model,
        policy=plan_policy,
        lora=planner_lora,
        sheriff_lora="none",
        effort="0.15",
        ctx=65536,
        max_new=3072,
        temp=0.2,
        seed=42,
        timeout_s=130,
        extra_flags=extra_flags,
        extra_env={"ERISINKY_NO_PLAN_SHERIFF": "1"},
    )
    append_cot_trace(cot_path, "replan" if replan_reason else "draft_plan", rec, {"replan_reason": replan_reason[:160]})
    slices = parse_commit_plan(rec.get("text", ""))
    if not slices:
        print(f"  [WARN bisect_planner raw tail]: {rec.get('text', '')[-400:]}", flush=True)
        print(f"  [WARN bisect_planner stderr]: {rec.get('_stderr_tail', '')[-400:]}", flush=True)
    return slices, float(rec.get("_wall_s", 0.0))


def proactive_sheriff_plan_gate(
    instruction: str,
    plan_index_txt: str,
    draft_slices: list[dict[str, Any]],
    builder_misses: list[str],
    *,
    model: str,
    sheriff_lora: str,
    extra_flags: list[str],
    cot_path: Path | None = None,
) -> tuple[list[dict[str, Any]], float, str]:
    """Phase 3: Proactive Sheriff `.ilora` Plan-Gate BEFORE Slice 1 runs!
    Rides the EXACT SAME warm `1L` `.zrk` slabs from Phase 1 (<1s paste!), audits the draft plan against
    every spec sentence + all 7 Council Lenses + logged Builder misses, and splits/adds missing invariant
    or missing-regression-test commits BEFORE code is written.
    """
    if not draft_slices:
        return draft_slices, 0.0, "SKIP_EMPTY"
    pidx_trimmed = plan_index_txt[:140000] if len(plan_index_txt) > 140000 else plan_index_txt
    misses_blk = (
        "\nBUILDER MISSES LOGGED SO FAR (RED-FLAG ANY MISSING REGRESSION/ADVERSARIAL TESTS FOR THESE!):\n"
        + "\n".join(f"- {m}" for m in builder_misses)
        + "\n"
    ) if builder_misses else ""
    draft_json = json.dumps(draft_slices, indent=2)
    prompt = (
        f"{pidx_trimmed}\n\n{COUNCIL_7LENS_MOUNT}\n\n"
        "[PROACTIVE SHERIFF PLAN-GATE — TOOLS ARE DISABLED — DO NOT CALL ANY TOOLS]\n"
        "You are the Adversarial Sheriff auditing the DRAFT COMMIT PLAN below BEFORE the Builder writes any code.\n"
        "Audit the Draft Plan against EVERY sentence of the Task Specification AND all 7 Council Lenses:\n"
        "1. MISSING INVARIANT COMMIT? Does the spec require live concurrent-writer blocking/ordering (e.g. higher LSN ack waits for global durable prefix), a 1,000x storage/reclamation budget, retraction on rollback/merge, or idle-source liveness that is lumped into a generic slice without its OWN fault-injected/stress RED test? If so, SPLIT IT OUT as a dedicated commit!\n"
        "2. MISSING SPEC SURFACE? Is any required route, CLI flag, exported API, or untouched caller file omitted from `files`?\n"
        "3. MISSING TESTS FOR BUILDER MISSES? If Builder misses are listed below, RED-FLAG any blindspot that lacks a concrete regression/adversarial test in the plan!\n"
        "4. VERIFIED RUNNERS ONLY: Every `oracle_cmd` MUST use ONLY a command from `VERIFIED_TEST_RUNNERS` above.\n"
        f"{misses_blk}\n"
        "=== TASK SPECIFICATION ===\n"
        f"{instruction.strip()[:6500]}\n\n"
        "=== DRAFT COMMIT PLAN JSON ===\n"
        f"```json\n{draft_json}\n```\n\n"
        "If the Draft Plan already covers ALL spec sentences, ALL 7 Council Lenses, and ALL Builder-miss tests cleanly, output ONLY: `PLAN_APPROVED`.\n"
        "Otherwise, output a 1-line `PLAN_REVISED: <what commit/test was missing>` followed by the COMPLETE revised ```json [...] ``` array (max 5 slices). Do NOT call any tools."
    )
    gate_policy = "4L+ws5p+dspark+loopcd:0.25+dyn_think+l17_ctrl:0.0:0.0:0.985:4096:0:4:512:64+fast_emit+exec_cap:1024"
    rec = run_inkling_step(
        "proactive_sheriff_gate",
        prompt,
        model=model,
        policy=gate_policy,
        lora=sheriff_lora,
        sheriff_lora="none",
        effort="0.15",
        ctx=65536,
        max_new=3072,
        temp=0.0,
        seed=42,
        timeout_s=110,
        extra_flags=extra_flags,
        extra_env={"ERISINKY_NO_PLAN_SHERIFF": "1"},
    )
    append_cot_trace(cot_path, "proactive_sheriff_gate", rec, {"n_draft": len(draft_slices), "n_misses": len(builder_misses)})
    raw = rec.get("text", "")
    ans = raw.rsplit("<|content_text|>", 1)[-1] if "<|content_text|>" in raw else raw
    ans = ans.split("<|end_message|>", 1)[0].strip()
    wall = float(rec.get("_wall_s", 0.0))
    if "PLAN_APPROVED" in ans and "```json" not in ans:
        return draft_slices, wall, "PLAN_APPROVED"
    revised = parse_commit_plan(raw)
    if revised:
        note = next((ln.strip() for ln in ans.splitlines() if "PLAN_REVISED" in ln), "PLAN_REVISED")
        return revised, wall, note[:180]
    return draft_slices, wall, "PLAN_APPROVED_FALLBACK"


def research_missing_info(
    cid: str,
    need: str,
    sl: dict[str, Any],
    plan_index_txt: str,
    *,
    model: str,
    extra_flags: list[str],
    cot_path: Path | None = None,
) -> tuple[list[str], str, float]:
    """Instant Plan-Researcher KV repopulation when Pure-Builder flags `missing_info(need)`!
    1. Fast (<100ms) deterministic path/symbol search inside container to find candidate files.
    2. High-Memory Plan Researcher (warm 1L .zrk repo pool, <1s paste!) outputs exact extra files to mount
       + concise grounded contract notes so Builder's KV cache is fixed cleanly without read_file bloat.
    """
    t0 = time.time()
    extra_files: list[str] = []
    # Direct path hit if Builder named a file (e.g. `read_file:/app/foo/bar.py` or `bandit/core/tester.py`)
    for m in re.findall(r"(?:/app/)?([A-Za-z0-9_./-]+\.(?:py|go|ts|tsx|js|jsx|rs|cc|cpp|c|h|hpp|md|rst|toml|cfg|yaml|yml|json))", need):
        rel = m.lstrip("/")
        if rel.startswith("app/"):
            rel = rel[4:]
        rc, _ = docker_exec(cid, f"test -f /app/{shlex.quote(rel)}", timeout=5)
        if rc == 0 and rel not in extra_files:
            extra_files.append(rel)

    # Fast symbol grep in container for identifiers mentioned in `need`
    kws = [
        w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", need)
        if w.lower() not in {"read_file", "lines", "none", "need", "missing", "file", "files", "definition", "callers", "symbol", "where", "what", "from", "with", "that", "this"}
    ][:6]
    grep_hits = ""
    if kws:
        pat = "|".join(re.escape(k) for k in kws)
        _, grep_hits = docker_exec(
            cid,
            f"cd /app && grep -rnE --include='*.py' --include='*.go' --include='*.ts' --include='*.js' --include='*.cc' --include='*.h' --include='*.rs' {shlex.quote(pat)} . 2>/dev/null | head -n 40",
            timeout=10,
        )
        for ln in grep_hits.splitlines():
            p_cand = ln.split(":", 1)[0].lstrip("./")
            if p_cand and p_cand not in extra_files and not p_cand.startswith(".git"):
                extra_files.append(p_cand)
                if len(extra_files) >= 4:
                    break

    # If deterministic lookup already found exact files (e.g. intercepted `read_file`), fast-mount + concise brief in <0.5s!
    if extra_files and need.startswith("read_file:"):
        brief = f"Mounted requested missing file(s): {', '.join(extra_files[:3])}"
        return extra_files[:3], brief, round(time.time() - t0, 2)

    # Otherwise invoke Plan Researcher over the warm 1L .zrk repo pool (<1s paste!) to synthesize exact files + brief
    pidx_trimmed = plan_index_txt[:100000] if len(plan_index_txt) > 100000 else plan_index_txt
    prompt = (
        f"{pidx_trimmed}\n\n"
        "[PLAN RESEARCHER — MISSING INFO RESOLUTION — DO NOT CALL ANY TOOLS]\n"
        f"Builder on slice `{sl['id']}` (files={sl.get('files', [])}) flagged MISSING_INFO:\n  `{need}`\n"
        + (f"\nFast container grep hits:\n```\n{grep_hits[:2400]}\n```\n" if grep_hits else "")
        + "\nReturn ONLY a compact JSON object: `{\"mount_files\": [\"rel/path1\", ...], \"brief\": \"<=120 words exact grounded facts, signatures, callers, and any coupled file that must also be edited\"}`."
    )
    rec = run_inkling_step(
        "plan_researcher",
        prompt,
        model=model,
        policy="4L+ws5p+dspark+loopcd:0.25+dyn_think+l17_ctrl:0.0:0.0:0.985:4096:0:4:512:64+fast_emit+exec_cap:768",
        lora="none",
        sheriff_lora="none",
        effort="0.10",
        ctx=65536,
        max_new=512,
        temp=0.0,
        seed=42,
        timeout_s=60,
        extra_flags=extra_flags,
        extra_env={"ERISINKY_NO_PLAN_SHERIFF": "1"},
    )
    append_cot_trace(cot_path, "plan_researcher", rec, {"slice": sl.get("id", ""), "need": need[:160]})
    raw = rec.get("text", "")
    ans = raw.rsplit("<|content_text|>", 1)[-1] if "<|content_text|>" in raw else raw
    brief = ""
    m = re.search(r"\{.*\}", ans, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            for mf in (obj.get("mount_files") or []):
                mf = str(mf).lstrip("/")
                if mf.startswith("app/"):
                    mf = mf[4:]
                if mf and mf not in extra_files:
                    extra_files.insert(0, mf)
            brief = str(obj.get("brief") or "").strip()[:700]
        except Exception:
            pass
    if not brief:
        brief = f"Plan Researcher mounted {', '.join(extra_files[:3]) or '(grep hits)'} for `{need[:120]}`"
    return extra_files[:4], brief, round(time.time() - t0, 2)


def run_slice_session(
    cid: str,
    task_name: str,
    sl: dict[str, Any],
    instruction: str,
    task_mem_doc: str,
    *,
    is_git: bool,
    is_final_slice: bool,
    model: str,
    policy: str,
    sheriff_lora: str,
    temp: float,
    slice_timeout_s: int,
    extra_flags: list[str],
    extra_research_brief: str = "",
) -> dict[str, Any]:
    mount_paths = list(dict.fromkeys((sl.get("files") or []) + (sl.get("context_files") or [])))
    file_mounts = []
    for f in mount_paths:
        blk = read_numbered_mount(cid, f, max_chars=48000)
        if blk:
            file_mounts.append(blk)
    mem_mount = f"<<< KV_MOUNT /oracle/task_memory.md >>>\n{task_mem_doc.strip()}\n<<< END_KV_MOUNT /oracle/task_memory.md >>>"
    mounts_txt = "\n\n".join([mem_mount] + file_mounts)
    slice_policy = policy if is_final_slice else policy.replace("+swe_sheriff", "").replace("+swe_oracle", "")
    research_note = f"\n[UPDATED CONTEXT FROM PLAN RESEARCHER]\n{extra_research_brief}\n" if extra_research_brief else ""
    test_loc_rule = (
        "STEP 1 (RED FIRST): Write/add ONE real in-repo test inside the repo's `tests/` directory covering: "
        if is_git
        else "STEP 1 (RED FIRST): Write/add ONE test file under `/tmp/slice_tests/` (NEVER create new `test_*.py` files inside `/app/` — `/app/` must stay strictly production modules!) covering: "
    )
    prompt = (
        f"{mounts_txt}\n\n"
        f"=== ATOMIC COMMIT SLICE `{sl['id']}` (Pure Writer & Tester — Red-Green TDD) ===\n"
        f"GOAL: {sl['goal']}\n"
        f"TARGET FILES (mounted verbatim above): {', '.join(sl.get('files', []))}\n"
        + (f"REFERENCE FILES (mounted verbatim above): {', '.join(sl.get('context_files', []))}\n" if sl.get("context_files") else "")
        + f"{research_note}"
        "PURE-BUILDER RULE (ZERO EXPLORATION BLOAT):\n"
        "- Your tools are `edit_file`, `write_file`, `bash` (tests/build only), and `missing_info(need)`.\n"
        "- NEVER waste turns exploring or reading files! Every file for this slice is ALREADY mounted verbatim above.\n"
        "- If you realize you are missing ANY caller, helper, type definition, or file needed to implement cleanly, IMMEDIATELY invoke `missing_info({\"need\": \"<exact missing symbol/file/question>\"})` — the Plan Researcher will instantly repopulate/fix your KV cache and preserve all your edits!\n"
        f"{test_loc_rule}{sl['red_test']} and run `{sl['oracle_cmd']}` to see it fail.\n"
        f"STEP 2 (MINIMAL GREEN EDIT): Edit ONLY the target files needed for slice `{sl['id']}` while honoring invariants: {sl.get('invariants', 'check storage budget, concurrency/ordering, boundaries, and existing tests')}.\n"
        f"STEP 3 (VERIFY): Run `{sl['oracle_cmd']}` and confirm ALL existing tests still pass. "
        + ("Do NOT `git commit` yet — the orchestrator verifies & commits this slice atomically once you stop.\n" if is_git else "Leave clean edits in `/app` and delete any `/tmp` scratch files before stopping.\n")
        + "\n=== FULL TASK SPEC (reference for exact contracts/routes/names) ===\n"
        + instruction.strip()[:5000]
    )
    return run_inkling_step(
        f"docker:{cid}:{task_name}_{sl['id']}",
        prompt,
        model=model,
        policy=slice_policy,
        lora="none",
        sheriff_lora=sheriff_lora if is_final_slice else "none",
        effort="0.25",
        ctx=65536,
        max_new=32768,
        temp=temp,
        seed=42,
        timeout_s=slice_timeout_s,
        extra_flags=extra_flags,
        extra_env={
            "ERISINKY_NO_PLAN_SHERIFF": "1",
            "ERISINKY_BUILDER_MISSING_INFO_MODE": "1",
            "ERISINKY_SWE_MAX_TOOLS": "24",
            "ERISINKY_SWE_TIME_BUDGET_S": str(max(90, slice_timeout_s - 45)),
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="High-Memory Proactive Council Commit-Plan + Pure-Builder Runner")
    ap.add_argument("--suite", choices=["tb4", "deepswe"], required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--planner-lora", default="none", help="Draft Planner LoRA ('none' = raw Base 4L)")
    ap.add_argument("--sheriff-lora", default=str(PROFILES["swe"]["sheriff_lora"]))
    ap.add_argument("--temp", type=float, default=float(PROFILES["swe"]["temp"]))
    ap.add_argument("--slice-timeout", type=int, default=260)
    ap.add_argument("--plan-mount-budget", type=int, default=140000, help="High-Memory Plan Step 1L .zrk char budget (~35K-45K toks)")
    ap.add_argument("--extra-flags", default="", help="Extra inkling engine flags")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    extra_flags = args.extra_flags.split() if args.extra_flags.strip() else []
    cot_path = Path(args.out).with_suffix(".cot.jsonl") if args.out else None
    if cot_path and cot_path.exists():
        cot_path.unlink()
    swe_policy = str(PROFILES["swe"]["policy"])
    t_total0 = time.time()

    if args.suite == "tb4":
        tdir = TB4_TASKS_DIR / args.task
        instruction = (tdir / "instruction.md").read_text(encoding="utf-8")
        img = f"tb4-env-{args.task}:latest"
        is_git = False
        base_commit = ""
        cid = subprocess.check_output(
            ["docker", "run", "-d", "--network", "none", img, "sleep", "3600"], text=True
        ).strip()
    else:
        tdir = DEEPSWE_TASKS_DIR / args.task
        toml_txt = (tdir / "task.toml").read_text(encoding="utf-8")
        img = re.search(r'docker_image\s*=\s*"([^"]+)"', toml_txt).group(1)  # type: ignore[union-attr]
        base_commit = re.search(r'base_commit_hash\s*=\s*"([^"]+)"', toml_txt).group(1)  # type: ignore[union-attr]
        instruction = (tdir / "instruction.md").read_text(encoding="utf-8")
        is_git = True
        cid = subprocess.check_output(
            ["docker", "run", "-d", "--platform", "linux/amd64", "--network", "none", img, "sleep", "3600"], text=True
        ).strip()
        docker_exec(cid, "cd /app && git config --global --add safe.directory /app && git config user.name 'dev' && git config user.email 'dev@local'")

    try:
        # Snapshot initial `/app` file list for non-git repos so temporary slice test files never pollute `/app` at grading!
        init_app_files: set[str] = set()
        if not is_git:
            docker_exec(cid, "mkdir -p /tmp/slice_tests")
            _, flist = docker_exec(cid, "find /app -maxdepth 3 -type f")
            init_app_files = {ln.strip() for ln in flist.splitlines() if ln.strip()}

        # Phase 0: Deterministic Ground-Truth Runner Probe + O(N) Repo Graph + Uncapped 1L .zrk Pre-Pack!
        t_p0 = time.time()
        pidx = subprocess.run(
            [
                "python3", str(REPO_ROOT / "tools/varloop/swe_oracle.py"),
                "plan-index", "--json", "--docker-cid", cid,
                "--prompt-file", str(tdir / "instruction.md"),
                "--mount-budget", str(args.plan_mount_budget),
            ],
            capture_output=True, text=True, timeout=25,
        )
        env_info: dict[str, Any] = {}
        plan_idx_txt = ""
        if pidx.returncode == 0 and pidx.stdout.strip():
            try:
                env_info = json.loads(pidx.stdout)
                plan_idx_txt = str(env_info.get("report") or "")
            except Exception:
                plan_idx_txt = pidx.stdout.strip()
        print(
            f"\n[PHASE-0 {args.task}] ({time.time()-t_p0:.2f}s) core={env_info.get('n_core_files', '?')} mounted={len(env_info.get('mounted_files', []))} "
            f"chars={len(plan_idx_txt)} runners={env_info.get('verified_runners', [])[:4]} makefile={env_info.get('has_makefile', False)}",
            flush=True,
        )

        completed: list[str] = []
        verified: list[str] = []
        retracted: list[str] = []
        builder_misses: list[str] = []
        mem_ver = 1

        # Phase 1-2: High-Memory Commit-Plan Draft
        draft_slices, plan_wall = generate_commit_plan(
            instruction, plan_idx_txt, "", model=args.model, planner_lora=args.planner_lora, extra_flags=extra_flags, cot_path=cot_path
        )
        print(f"[PHASE-1/2 DRAFT-PLAN {args.task}] planned {len(draft_slices)} slices in {plan_wall:.1f}s", flush=True)

        # Phase 3: Proactive Sheriff `.ilora` Plan-Gate (BEFORE Slice 1 starts!) + Hard Runner Validator!
        slices, gate_wall, gate_status = proactive_sheriff_plan_gate(
            instruction, plan_idx_txt, draft_slices, builder_misses,
            model=args.model, sheriff_lora=args.sheriff_lora, extra_flags=extra_flags, cot_path=cot_path,
        )
        slices = validate_and_fix_plan(cid, slices, env_info)
        print(f"[PHASE-3 SHERIFF-PLAN-GATE] ({gate_wall:.1f}s) {gate_status} -> {len(slices)} verified slices:", flush=True)
        for s in slices:
            print(f"  - {s['id']}: files={s['files']} ctx={s.get('context_files', [])} | oracle=`{s['oracle_cmd']}` | goal={s['goal'][:85]}", flush=True)

        if not slices:
            fb_cmd = pick_fallback_runner(env_info)
            slices = [{"id": "s1", "files": (env_info.get("mounted_files") or [])[:4], "context_files": [], "red_test": "Add targeted in-repo spec test", "oracle_cmd": fb_cmd, "goal": "Implement full specification cleanly", "invariants": "all spec requirements"}]

        unwinds = 0
        missing_info_events = 0
        slice_logs = []
        idx = 0
        attempts_on_slice = 0
        while idx < len(slices):
            sl = slices[idx]
            green_snap = snapshot_green(cid, is_git, sl["id"])
            scratch = read_scratchpad_notes(cid)
            mem_doc = render_task_memory(mem_ver, slices, completed, verified, retracted, builder_misses, scratch)
            write_task_memory(cid, mem_doc)
            mem_ver += 1

            print(f"\n[SLICE {idx+1}/{len(slices)} {sl['id']}] files={sl['files']} ctx={sl.get('context_files', [])} (attempt {attempts_on_slice+1})", flush=True)
            is_final = (idx == len(slices) - 1)
            eff_timeout = max(args.slice_timeout, 360) if is_final else args.slice_timeout

            # Pure-Builder loop with instant `missing_info` -> Plan-Researcher KV Repopulation (max 3 per attempt)
            research_brief = ""
            rec: dict[str, Any] = {}
            for mi_round in range(4):
                rec = run_slice_session(
                    cid, args.task, sl, instruction, mem_doc,
                    is_git=is_git, is_final_slice=is_final,
                    model=args.model, policy=swe_policy,
                    sheriff_lora=args.sheriff_lora, temp=args.temp,
                    slice_timeout_s=eff_timeout, extra_flags=extra_flags,
                    extra_research_brief=research_brief,
                )
                append_cot_trace(cot_path, f"slice:{sl['id']}", rec, {"attempt": attempts_on_slice + 1, "mi_round": mi_round, "is_final": is_final})
                mi_need = rec.get("_missing_info", "")
                if not mi_need or mi_round >= 3:
                    break
                missing_info_events += 1
                builder_misses.append(f"Slice `{sl['id']}` flagged missing_info: {mi_need[:160]} (verify regression test covers this area!)")
                extra_fs, brief, r_wall = research_missing_info(
                    cid, mi_need, sl, plan_idx_txt, model=args.model, extra_flags=extra_flags, cot_path=cot_path
                )
                cur_ctx = list(sl.get("context_files") or [])
                for ef in extra_fs:
                    if ef not in sl.get("files", []) and ef not in cur_ctx:
                        cur_ctx.append(ef)
                sl["context_files"] = cur_ctx[:6]
                research_brief = (research_brief + "\n" + brief).strip()
                print(
                    f"  [MISSING-INFO REPOP #{mi_round+1}] ({r_wall:.1f}s) need=`{mi_need[:90]}` -> mounted={extra_fs} | brief={brief[:100]}",
                    flush=True,
                )
                mem_doc = render_task_memory(
                    mem_ver, slices, completed, verified, retracted, builder_misses,
                    (read_scratchpad_notes(cid) + "\n- [Research] " + brief).strip()[:1400],
                )
                write_task_memory(cid, mem_doc)
                mem_ver += 1

            gt = float(rec.get("gen_toks", 0))
            gm = float(rec.get("gen_ms", 0.0))
            tps = (gt / (gm / 1000.0)) if gm > 0 else 0.0

            ocmd = sl.get("oracle_cmd") or pick_fallback_runner(env_info)
            try:
                orc, oout = docker_exec(cid, f"cd /app && {ocmd}", timeout=120)
            except subprocess.TimeoutExpired:
                orc, oout = 124, f"oracle_cmd timed out after 120s: {ocmd}"
            print(f"  [SLICE {sl['id']} RESULT] wall={rec['_wall_s']}s toks={int(gt)} t/s={tps:.1f} oracle_rc={orc} TO={rec['_timed_out']}", flush=True)
            slice_logs.append({"slice": sl["id"], "attempt": attempts_on_slice + 1, "wall_s": rec["_wall_s"], "gen_toks": int(gt), "tps": round(tps, 1), "oracle_rc": orc})

            if orc == 0:
                if is_git:
                    docker_exec(cid, f"cd /app && git add -A && git commit -m 'slice {sl['id']}: {sl['goal'][:60].replace(chr(39), '')}' || true")
                completed.append(sl["id"])
                verified.append(f"Slice {sl['id']} PASSED (`{ocmd}`) in {rec['_wall_s']}s @ {tps:.1f} t/s")
                idx += 1
                attempts_on_slice = 0
            else:
                attempts_on_slice += 1
                fail_tail = " | ".join(oout.splitlines()[-4:])[:240]
                retracted.append(f"Slice {sl['id']} attempt {attempts_on_slice} FAILED (`{ocmd}` rc={orc}): {fail_tail}")
                builder_misses.append(f"Slice `{sl['id']}` failed attempt {attempts_on_slice} (`{ocmd}` rc={orc}: {fail_tail[:140]}) — Sheriff MUST verify regression test locks this down!")
                if attempts_on_slice >= 2 and unwinds < 1:
                    unwinds += 1
                    print(f"  [BISECT-UNWIND] unwinding slice `{sl['id']}` to {green_snap} and replanning remaining work...", flush=True)
                    unwind_to_green(cid, is_git, green_snap)
                    mem_doc = render_task_memory(mem_ver, slices, completed, verified, retracted, builder_misses, read_scratchpad_notes(cid))
                    write_task_memory(cid, mem_doc)
                    mem_ver += 1
                    new_slices, rp_wall = generate_commit_plan(
                        instruction, plan_idx_txt, mem_doc,
                        model=args.model, planner_lora=args.planner_lora,
                        extra_flags=extra_flags, replan_reason=retracted[-1],
                        completed_slices=completed,
                    )
                    if new_slices:
                        new_slices, rg_wall, rg_status = proactive_sheriff_plan_gate(
                            instruction, plan_idx_txt, new_slices, builder_misses,
                            model=args.model, sheriff_lora=args.sheriff_lora, extra_flags=extra_flags,
                        )
                        new_slices = validate_and_fix_plan(cid, new_slices, env_info)
                        slices = slices[:idx] + new_slices[:2]
                        attempts_on_slice = 0
                        print(f"  [REPLAN + SHERIFF-GATE] {len(new_slices[:2])} remaining slice(s) in {rp_wall+rg_wall:.1f}s ({rg_status})", flush=True)
                    else:
                        idx += 1
                        attempts_on_slice = 0
                elif attempts_on_slice >= 2:
                    if is_git:
                        st_rc, st_out = docker_exec(cid, "cd /app && git status --porcelain")
                        if st_rc == 0 and st_out.strip():
                            docker_exec(cid, f"cd /app && git add -A && git commit -m 'wip slice {sl['id']}' || true")
                    idx += 1
                    attempts_on_slice = 0

        # Stage 3: Official Grading
        if args.suite == "tb4":
            # Clean any stray test_*.py files accidentally created in `/app/` (non-git TB4 structural gates forbid extra files/imports in /app/)
            if init_app_files:
                _, cur_flist = docker_exec(cid, "find /app -maxdepth 3 -type f")
                for fp in cur_flist.splitlines():
                    fp = fp.strip()
                    if fp and fp not in init_app_files and ("test_" in Path(fp).name or Path(fp).name.endswith("_test.py")):
                        docker_exec(cid, f"rm -f {shlex.quote(fp)}")
            import eval_tb4_pi
            grade = eval_tb4_pi.grade_tb4_separate(cid, args.task)
        else:
            import eval_deepswe_pi
            grade = eval_deepswe_pi.grade_harbor_separate(cid, args.task, tdir, img, base_commit, auto_commit_fallback=False)

        total_wall = round(time.time() - t_total0, 2)
        summary = {
            "suite": args.suite,
            "task": args.task,
            "total_wall_s": total_wall,
            "slices_total": len(slices),
            "slices_completed": len(completed),
            "unwinds": unwinds,
            "missing_info_events": missing_info_events,
            "builder_misses": builder_misses,
            "sheriff_plan_gate": gate_status,
            "final_slices": slices,
            "slice_logs": slice_logs,
            "grade": grade,
        }
        print(f"\n[BISECT-FINAL {args.task}] wall={total_wall}s slices={len(completed)}/{len(slices)} unwinds={unwinds} mi={missing_info_events} grade={json.dumps(grade)[:300]}", flush=True)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(summary, indent=2))
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)


if __name__ == "__main__":
    main()
