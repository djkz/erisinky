#!/usr/bin/env python3
"""Unified Post-Training & Harness Test Eval Suite for Inkling-2-Mini 4L VarLoop.

Evaluates ANY checkpoint (`--lora none` or `--lora path.ilora`) apples-to-apples across:
  1. `triage`         : 4-case Triage + Fast-Skip (pure text <180 tok, single, multi)
  2. `math_code_gate` : 4-problem Single-File/Math/Science zero-regression gate
                        (AIME 2026 x2 + GPQA Diamond x1 + LiveCodeBench v6 x1)
  3. `swe_native`     : Live End-to-End Native Rust Docker Harness on `mvcc-lsm-compaction`
                        (`plan` + `read_file` + `edit_file` + `write_file` + `bash` +
                        live `[MODE:deep|exec|fast]` + `<1ms` Zero-RoPE KV rewind),
                        graded in official 15-test `tb4-ver-mvcc-lsm-compaction:latest`!
  4. `swe_wal`        : 2nd held-out Terminal-Bench 4.1 task (`wal-recovery-ordering`)
                        on Native Rust Docker Harness, graded in official `tb4-ver-wal-recovery-ordering:latest`!

ALL eval tasks are 100% blind / zero-overlap with Round 4A synthetic training data.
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

REPO_ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop")
BIN_DEFAULT = str(REPO_ROOT / "target/release/inkling")
MODEL_DEFAULT = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf"
DSPARK_DEFAULT = "/Users/tima/erisinky/models/varloop-mtp.safetensors"

SINGLE_POLICY = "4L+ws5p+dspark+loopcd:0.25+dyn_think+tool+l17_ctrl:0.0:0.0:0.985:4096:0:2:512:64+fast_emit+sample_check"
DOCKER_POLICY = "4L+ws5p+dspark+loopcd:0.25+dyn_think+tool+l17_ctrl:0.0:0.0:0.985:4096:0:4:512:64+fast_emit"
TRIAGE_POLICY = "4L+ws5p+dspark+loopcd:0.25+dyn_think+fast_emit+exec_cap:512"


def run_varloop_batch(
    prompts: list[tuple[str, str]],
    lora: str,
    policy: str,
    effort: str,
    ctx: int,
    max_new: int,
    temp: float,
    seed: int = 42,
    timeout_s: int = 600,
) -> list[dict[str, Any]]:
    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as tf:
        for pid, ptxt in prompts:
            safe = ptxt.replace("\r", "").replace("\t", "    ").replace("\n", "\\n")
            tf.write(f"{pid}\t{safe}\n")
        pfile = tf.name
    cmd = [
        BIN_DEFAULT, "varloop-bench",
        "-m", MODEL_DEFAULT,
        "--dspark", DSPARK_DEFAULT,
        "-c", str(ctx),
        "-n", str(max_new),
        "--effort", effort,
        "--temp", str(temp),
        "--seed", str(seed),
        "--prompts", pfile,
        "--policy", policy,
        "--eris", lora if lora else "none",
    ]
    t0 = time.time()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        assert proc.stdout is not None and proc.stderr is not None
        rows: list[dict[str, Any]] = []
        import threading
        err_lines: list[str] = []
        def _drain_err() -> None:
            assert proc.stderr is not None
            for ln in proc.stderr:
                s = ln.rstrip("\n")
                err_lines.append(s)
                if any(k in s for k in ("[swe-tool", "[swe-mode", "[swe-session-rewind", "[swe-ikv-tool", "[swe-wb", "[swe-nudge", "[swe-edge-audit")):
                    print(f"    {s}", flush=True)
        t_err = threading.Thread(target=_drain_err, daemon=True)
        t_err.start()
        deadline = t0 + timeout_s
        for ln in proc.stdout:
            s = ln.strip()
            if s.startswith("{"):
                rec = json.loads(s)
                rec["_wall_s"] = round(time.time() - t0, 2)
                rows.append(rec)
            if time.time() > deadline:
                proc.kill()
                break
        try:
            proc.wait(timeout=max(1, int(deadline - time.time())))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        t_err.join(timeout=2)
        tail = "\n".join(err_lines[-30:])
        for r in rows:
            r["_stderr_tail"] = tail
        return rows
    finally:
        try:
            os.unlink(pfile)
        except OSError:
            pass


def extract_answer_text(raw: str) -> str:
    if "<|message_model|><|content_text|>" in raw:
        ans = raw.rsplit("<|message_model|><|content_text|>", 1)[-1]
    elif "<|content_text|>" in raw:
        ans = raw.rsplit("<|content_text|>", 1)[-1]
    else:
        ans = raw
    return ans.split("<|end_message|>", 1)[0].strip()


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        m = re.findall(r"\b(\d{1,4})\b", text[-200:])
        return m[-1] if m else ""
    depth = 0
    out = []
    for ch in text[idx + 7 :]:
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            if depth == 0:
                break
            depth -= 1
            out.append(ch)
        else:
            out.append(ch)
    return "".join(out).strip()


def eval_triage(lora: str) -> dict[str, Any]:
    print("\n=== [1/4] Triage & Fast-Skip Gate ===", flush=True)
    cases = [
        ("text_qa", "text", "Explain in two sentences why B-trees are preferred over hash tables for range queries in databases."),
        ("easy_code", "single", "Write a Python function `is_palindrome(s: str) -> bool` ignoring non-alphanumeric characters and case."),
        ("hard_math", "single", "Find the remainder when sum_{k=1}^{100} k^k is divided by 1000."),
        ("multi_swe", "multi", "Add ANSI-safe truncation and preserve-resets across ansi/ansi.go, truncate.go, style.go, output.go, and templatehelper.go with unit tests."),
    ]
    prompts = []
    for cid, _, q in cases:
        p = (
            "Classify this request in ONE line using `inkling-plan triage <text|single|multi> \"<short reason>\"` "
            "(use `text` for pure prose/QA that needs NO code plan, `single` for a 1-file/math problem, "
            "`multi` for a multi-file repo edit). If `multi`, add a second line `inkling-plan ont load <state_concurrency|parsers_protocols|api_refactor>`. "
            "Keep thinking under 120 tokens.\n\n"
            f"Request: {q}"
        )
        prompts.append((cid, p))
    rows = run_varloop_batch(prompts, lora, TRIAGE_POLICY, "0.15", 8192, 512, 0.2)
    results = []
    n_ok = 0
    n_exact = 0
    for (cid, exp, _), rec in zip(cases, rows):
        ans = extract_answer_text(rec.get("text", ""))
        m = re.search(r"triage\s+(text|single|multi|easy)\b", ans, re.I)
        got = m.group(1).lower() if m else "unknown"
        ok = (got == exp) or (exp == "text" and got == "easy")
        exact = bool(re.search(r"inkling-plan\s+triage\s+(text|single|multi|easy)\b", ans, re.I)) and ok
        n_ok += int(ok)
        n_exact += int(exact)
        toks = int(rec.get("gen_toks", 0))
        print(f"  [{cid:10s}] exp={exp:6s} got={got:7s} ok={ok} exact_cli={exact} | tok={toks:4d} | {ans[:80].replace(chr(10),' ')}", flush=True)
        results.append({"id": cid, "expected": exp, "got": got, "ok": ok, "exact_cli": exact, "gen_toks": toks})
    return {"passed": n_ok, "exact_cli": n_exact, "total": len(cases), "cases": results}


def eval_math_code_gate(lora: str) -> dict[str, Any]:
    print("\n=== [2/4] Single-File / Math / Science Zero-Regression Gate ===", flush=True)
    aime = json.loads((REPO_ROOT / "runs/probe2026/aime26.json").read_text())
    gpqa = json.loads((REPO_ROOT / "runs/probe2026/gpqa_diamond_100.json").read_text())
    lcb = json.loads((REPO_ROOT / "benchmarks/lcb_mix12.json").read_text())

    a1 = next(x for x in aime if x["id"] == "aime26_01")
    a2 = next(x for x in aime if x["id"] == "aime26_02")
    g1 = next(x for x in gpqa if x["id"] == "gpqa_078")
    c1 = lcb[0]  # lcb_E0_3811

    prompts = [
        (a1["id"], f"{a1['problem']}\n\nGive your final integer answer inside \\boxed{{}}."),
        (a2["id"], f"{a2['problem']}\n\nGive your final integer answer inside \\boxed{{}}."),
        (g1["id"], f"{g1['question']}\n\nEnd with your final choice letter inside \\boxed{{A}}, \\boxed{{B}}, \\boxed{{C}}, or \\boxed{{D}}."),
        (c1["id"], f"Solve the following Python problem and output your complete solution in a single ```python ... ``` block.\n\n{c1['question_content']}\n\nStarter code:\n```python\n{c1.get('starter_code','')}\n```"),
    ]
    rows = run_varloop_batch(prompts, lora, SINGLE_POLICY, "0.50", 32768, 12288, 0.7, timeout_s=600)
    results = []
    n_pass = 0
    for idx, rec in enumerate(rows):
        pid = rec["id"]
        ans = extract_answer_text(rec.get("text", ""))
        toks = int(rec.get("gen_toks", 0))
        tools = int(rec.get("tool_calls", 0))
        ok = False
        got = ""
        exp = ""
        if pid.startswith("aime"):
            item = a1 if pid == a1["id"] else a2
            exp = str(item["answer"]).strip().lstrip("0") or "0"
            got = extract_boxed(ans).strip().lstrip("0") or "0"
            ok = (got == exp)
        elif pid.startswith("gpqa"):
            exp = str(g1["answer"]).strip().upper()
            b = extract_boxed(ans).strip().upper()
            m = re.search(r"\b([ABCD])\b", b or ans[-80:])
            got = m.group(1) if m else ""
            ok = (got == exp)
        else:
            exp = "PASS_TESTS"
            m = re.findall(r"```python\s*\n(.*?)```", ans, re.S)
            code = max(m, key=len) if m else ""
            if code and c1.get("tests"):
                # Run starter tests
                try:
                    ns: dict[str, Any] = {}
                    exec(code, ns)
                    fn_name = c1.get("func_name", "")
                    ok_all = True
                    tests_obj = json.loads(c1["tests"]) if isinstance(c1["tests"], str) else c1["tests"]
                    for tc in tests_obj[:5]:
                        inp = json.loads(tc["input"]) if isinstance(tc["input"], str) else tc["input"]
                        expected_out = json.loads(tc["output"]) if isinstance(tc["output"], str) else tc["output"]
                        if "Solution" in ns:
                            fn = getattr(ns["Solution"](), fn_name)
                        else:
                            fn = ns[fn_name]
                        res_val = fn(*inp) if isinstance(inp, list) else fn(inp)
                        if res_val != expected_out:
                            ok_all = False
                            break
                    ok = ok_all
                    got = "PASS" if ok else "WRONG_ANS"
                except Exception as e:
                    got = f"ERR:{type(e).__name__}"
            else:
                got = "NO_CODE"
        n_pass += int(ok)
        print(f"  [{pid:12s}] {'PASS' if ok else 'FAIL'} (got={got} exp={exp}) | tok={toks:5d} tools={tools} tc={rec.get('think_closed')}", flush=True)
        results.append({"id": pid, "ok": ok, "got": got, "exp": exp, "gen_toks": toks, "tool_calls": tools})
    return {"passed": n_pass, "total": len(prompts), "cases": results}


def eval_tb4_native_docker(task_name: str, env_img: str, ver_img: str, lora: str, timeout_s: int = 360) -> dict[str, Any]:
    print(f"\n=== Native Rust Docker Harness: {task_name} ===", flush=True)
    inst_path = REPO_ROOT / "runs/probe2026/tbench10/tasks" / task_name / "instruction.md"
    instruction = inst_path.read_text() if inst_path.exists() else f"Fix the bug in /app for {task_name}."
    instruction = re.sub(r"<!--.*?-->", "", instruction, flags=re.S).strip()

    cid = subprocess.check_output(
        ["docker", "run", "-d", env_img, "sleep", "1800"], text=True
    ).strip()
    t0 = time.time()
    try:
        prompt = (
            "You have native tools: `plan` (`inkling-plan` v2, pass `cmd`), `read_file`, `edit_file`, `write_file`, `bash`, and `python_exec`.\n"
            "Follow this fast, structured 1-file-per-session workflow:\n"
            "1. Inspect the repo quickly (`bash` / `read_file`), then chain setup in `plan(cmd=...)` using `&&`: "
            "`triage multi \"<summary>\" && ont load <state_concurrency|parsers_protocols|api_refactor> && kv pack-many a=path1 b=path2`.\n"
            "2. Pin shared `iface` contracts, exhaustive `edge` invariants from the ontology, and ordered 1-file steps (`plan add s1 --file <path> --mount <aliases_or_paths> --oracle \"<cmd>\" \"<goal>\"`).\n"
            "3. Execute ONE file at a time: `plan(cmd=\"session start s1\")` triggers instant KV rewind + `[MODE:exec]` and automatically mounts all `--mount` files and the target file — do NOT re-`cat` already-mounted files! Edit ONLY that file via `edit_file`/`write_file`, then verify & close via `plan(cmd=\"oracle run s1 && session done s1\")`.\n"
            "4. After all steps pass, run final tests via `bash` and summarize.\n\n"
            f"TASK:\n{instruction}"
        )
        rows = run_varloop_batch(
            [(f"docker:{cid}:{task_name}", prompt)],
            lora,
            DOCKER_POLICY,
            "0.40",
            32768,
            16384,
            0.7,
            timeout_s=timeout_s,
        )
        rec = rows[0] if rows else {}
        dt_gen = round(time.time() - t0, 2)
        stderr_tail = rec.get("_stderr_tail", "")
        print(f"  [native {task_name}] gen_toks={rec.get('gen_toks',0)} tools={rec.get('tool_calls',0)} wall={dt_gen}s", flush=True)

        # Copy /app out and run official TB4 verifier
        with tempfile.TemporaryDirectory(prefix=f"ver_{task_name}_") as td:
            app_dir = Path(td) / "app"
            subprocess.run(["docker", "cp", f"{cid}:/app", str(app_dir)], check=True, capture_output=True)
            v = subprocess.run(
                ["docker", "run", "--rm", "-v", f"{app_dir}:/app", ver_img, "bash", "-c", "bash /tests/test.sh; echo REWARD=$(cat /logs/verifier/reward.txt 2>/dev/null || echo 0)"],
                capture_output=True,
                text=True,
                timeout=240,
            )
            v_out = (v.stdout + "\n" + v.stderr).strip()
            m_rew = re.search(r"REWARD=([0-9.]+)", v_out)
            reward = float(m_rew.group(1)) if m_rew else 0.0
            failed_lines = [ln.strip() for ln in v_out.splitlines() if ln.strip().startswith("FAILED ")]
            m_sum = re.findall(r"(\d+ passed.*|===.*===)", v_out)
            summary = m_sum[-1] if m_sum else (v_out.splitlines()[-1] if v_out else "")
            print(f"  [VERIFIER {task_name}] reward={reward} | {summary}", flush=True)
            for fl in failed_lines[:10]:
                print(f"    MISS: {fl}", flush=True)
            return {
                "task": task_name,
                "reward": reward,
                "passed": reward >= 1.0,
                "gen_toks": int(rec.get("gen_toks", 0)),
                "tool_calls": int(rec.get("tool_calls", 0)),
                "wall_s": dt_gen,
                "verifier_summary": summary,
                "failed_tests": failed_lines[:20],
                "stderr_tail": stderr_tail,
            }
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)


def eval_deepswe_native_docker(task_name: str, lora: str, timeout_s: int = 420) -> dict[str, Any]:
    print(f"\n=== Native Rust Docker Harness (DeepSWE): {task_name} ===", flush=True)
    tdir = REPO_ROOT / "runs/probe2026/deep-swe/tasks" / task_name
    toml_txt = (tdir / "task.toml").read_text()
    m_img = re.search(r'docker_image\s*=\s*"([^"]+)"', toml_txt)
    assert m_img, f"No docker_image in {tdir}/task.toml"
    img = m_img.group(1)
    instruction = (tdir / "instruction.md").read_text().strip()
    cid = subprocess.check_output(
        ["docker", "run", "-d", "--platform", "linux/amd64", img, "sleep", "2400"], text=True
    ).strip()
    t0 = time.time()
    try:
        prompt = (
            "You have native tools: `plan` (`inkling-plan` v2, pass `cmd`), `read_file`, `edit_file`, `write_file`, `bash`, and `python_exec`.\n"
            "Follow this fast, structured 1-file-per-session workflow:\n"
            "1. Inspect the repo (`bash` / `read_file`) and verify exact dependency API exports (e.g. `go doc` / header check) BEFORE coding.\n"
            "2. Chain setup in `plan(cmd=...)` using `&&`: `triage multi \"<summary>\" && ont load <parsers_protocols|state_concurrency|api_refactor> && kv pack-many a=path1 b=path2`.\n"
            "3. Pin shared `iface` contracts, exhaustive `edge` invariants, and ordered 1-file steps (`plan add s1 --file <path> --mount <aliases_or_paths> --oracle \"<cmd>\" \"<goal>\"`).\n"
            "4. Execute ONE file at a time: `plan(cmd=\"session start s1\")` triggers instant KV rewind + `[MODE:exec]` and automatically mounts target + dependency files — do NOT re-`cat` already-mounted files! Edit ONLY that file via `edit_file`/`write_file`, verify & close via `plan(cmd=\"oracle run s1 && session done s1\")`.\n"
            "5. Run full test suite (`go test ./...` / `pytest`) and `git status` via `bash` (commit cleanly if requested) and summarize.\n\n"
            f"TASK:\n{instruction}"
        )
        rows = run_varloop_batch(
            [(f"docker:{cid}:{task_name}", prompt)],
            lora,
            DOCKER_POLICY,
            "0.40",
            32768,
            24576,
            0.7,
            timeout_s=timeout_s,
        )
        rec = rows[0] if rows else {}
        dt_gen = round(time.time() - t0, 2)
        stderr_tail = rec.get("_stderr_tail", "")
        print(f"  [native {task_name}] gen_toks={rec.get('gen_toks',0)} tools={rec.get('tool_calls',0)} wall={dt_gen}s", flush=True)

        # Copy official DeepSWE tests into container and execute /tests/test.sh
        subprocess.run(["docker", "cp", str(tdir / "tests"), f"{cid}:/tests"], check=True, capture_output=True)
        subprocess.run(["docker", "exec", cid, "mkdir", "-p", "/logs/verifier"], check=True, capture_output=True)
        v = subprocess.run(
            ["docker", "exec", cid, "bash", "-lc", "bash /tests/test.sh; echo REWARD=$(cat /logs/verifier/reward.txt 2>/dev/null || echo 0)"],
            capture_output=True,
            text=True,
            timeout=240,
        )
        v_out = (v.stdout + "\n" + v.stderr).strip()
        m_rew = re.search(r"REWARD=([0-9.]+)", v_out)
        reward = float(m_rew.group(1)) if m_rew else 0.0
        failed_lines = [ln.strip() for ln in v_out.splitlines() if ("--- FAIL:" in ln or ln.strip().startswith("FAIL"))]
        tail_lines = [ln for ln in v_out.splitlines() if ln.strip()][-5:]
        summary = " | ".join(tail_lines)
        print(f"  [VERIFIER {task_name}] reward={reward} | {summary[:220]}", flush=True)
        for fl in failed_lines[:10]:
            print(f"    MISS: {fl}", flush=True)
        return {
            "task": task_name,
            "reward": reward,
            "passed": reward >= 1.0,
            "gen_toks": int(rec.get("gen_toks", 0)),
            "tool_calls": int(rec.get("tool_calls", 0)),
            "wall_s": dt_gen,
            "verifier_summary": summary[:400],
            "failed_tests": failed_lines[:20],
            "stderr_tail": stderr_tail,
        }
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)


def eval_mvcc_plan_exec(lora: str) -> dict[str, Any]:
    """Run Ontology-guided Planner + 1-File Executor on held-out mvcc-lsm-compaction and grade in official 15-test TB4 verifier."""
    print("\n=== Ontology-Guided Plan+Exec: mvcc-lsm-compaction ===", flush=True)
    with tempfile.TemporaryDirectory(prefix="eval_mvcc_pe_") as td:
        wd = Path(td) / "app"
        cid = subprocess.check_output(["docker", "create", "tb4-env-mvcc-lsm-compaction:latest"], text=True).strip()
        try:
            subprocess.run(["docker", "cp", f"{cid}:/app", str(wd)], check=True, capture_output=True)
        finally:
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
        out_json = Path(td) / "pe_res.json"
        board = str(Path(td) / "board.tsv")
        t0 = time.time()
        p = subprocess.run(
            [
                "python3",
                str(REPO_ROOT / "runs/probe2026/test_plan_exec_harness.py"),
                "--mode", "plan+exec",
                "--task", "mvcc",
                "--workdir", str(wd),
                "--board", board,
                "--lora", lora,
                "--out", str(out_json),
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        dt = round(time.time() - t0, 2)
        pe_data = json.loads(out_json.read_text()) if out_json.exists() else {}
        v = subprocess.run(
            [
                "docker", "run", "--rm", "-v", f"{wd}:/app",
                "tb4-ver-mvcc-lsm-compaction:latest",
                "bash", "-c", "bash /tests/test.sh; echo REWARD=$(cat /logs/verifier/reward.txt 2>/dev/null || echo 0)",
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        v_out = (v.stdout + "\n" + v.stderr).strip()
        m_rew = re.search(r"REWARD=([0-9.]+)", v_out)
        reward = float(m_rew.group(1)) if m_rew else 0.0
        m_sum = re.findall(r"(\d+ passed.*|===.*===)", v_out)
        summary = m_sum[-1] if m_sum else (v_out.splitlines()[-1] if v_out else "")
        plan_info = pe_data.get("plan", {})
        exec_info = pe_data.get("exec_from_own_plan", {})
        print(
            f"  [PLAN+EXEC mvcc] reward={reward} | plan_cmds={plan_info.get('ok_cmds')}/{plan_info.get('total_cmds')} "
            f"steps={len(plan_info.get('steps',[]))} exec_ok={exec_info.get('all_steps_passed')} wall={dt}s | {summary}",
            flush=True,
        )
        return {
            "task": "mvcc-lsm-compaction",
            "reward": reward,
            "passed": reward >= 1.0,
            "wall_s": dt,
            "plan_ok_cmds": plan_info.get("ok_cmds", 0),
            "plan_total_cmds": plan_info.get("total_cmds", 0),
            "plan_steps": len(plan_info.get("steps", [])),
            "exec_all_steps_passed": exec_info.get("all_steps_passed", False),
            "exec_tot_toks": exec_info.get("tot_gen_toks", 0),
            "verifier_summary": summary,
            "rc": p.returncode,
        }


def main() -> None:
    global MODEL_DEFAULT
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", default="", help="Empty for base 4L, or path to .ilora")
    ap.add_argument("--model", default=MODEL_DEFAULT, help="Path to GGUF model (Q4_K_M / Q8_HYBRID / Q8_0)")
    ap.add_argument("--sections", default="triage,math_code_gate,swe_plan_exec,swe_native", help="Comma-separated: triage,math_code_gate,swe_plan_exec,swe_native,swe_wal")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    MODEL_DEFAULT = args.model

    secs = {s.strip() for s in args.sections.split(",") if s.strip()}
    report: dict[str, Any] = {"lora": args.lora or "none", "model": os.path.basename(args.model), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    if "triage" in secs:
        report["triage"] = eval_triage(args.lora)
    if "math_code_gate" in secs:
        report["math_code_gate"] = eval_math_code_gate(args.lora)
    if "swe_plan_exec" in secs:
        report["swe_plan_exec_mvcc"] = eval_mvcc_plan_exec(args.lora)
    if "swe_native" in secs:
        report["swe_native_mvcc"] = eval_tb4_native_docker(
            "mvcc-lsm-compaction",
            "tb4-env-mvcc-lsm-compaction:latest",
            "tb4-ver-mvcc-lsm-compaction:latest",
            args.lora,
            timeout_s=300,
        )
    if "swe_wal" in secs:
        report["swe_native_wal"] = eval_tb4_native_docker(
            "wal-recovery-ordering",
            "tb4-env-wal-recovery-ordering:latest",
            "tb4-ver-wal-recovery-ordering:latest",
            args.lora,
            timeout_s=360,
        )
    if "swe_session" in secs:
        report["swe_native_session"] = eval_tb4_native_docker(
            "session-window-debug",
            "tb4-env-session-window-debug:latest",
            "tb4-ver-session-window-debug:latest",
            args.lora,
            timeout_s=360,
        )
    if "swe_termenv" in secs:
        report["swe_native_termenv"] = eval_deepswe_native_docker(
            "termenv-preserve-ansi-resets",
            args.lora,
            timeout_s=480,
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\n[SAVED UNIFIED EVAL] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
