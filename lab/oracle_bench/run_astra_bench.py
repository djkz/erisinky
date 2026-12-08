#!/usr/bin/env python3
"""Run gpt-6.2-astra via `codex exec` on `suite12.json` in Arm A (baseline) or Arm B (with native Rust `onto-oracle`).

Captures full JSONL event stream, exact token counts, tool calls, wall time, reasoning summary,
and deterministic ground-truth grading across Memory, Math, Science, and Coding.
"""
import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from debrief_ledger import append_debrief, extract_section

ROOT = Path("/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench")
CODEX_BIN = "/Users/tima/.local/bin/codex"
ORACLE_BIN = "/Users/tima/erisinky-wt/exp-lab/crates/onto-oracle/target/release/onto-oracle"

sys.path.insert(0, "/Users/tima/erisinky-wt/exp-lab/lab/qlora")
from grade_archivist_ab import loose_match  # noqa: E402


def extract_boxed(text: str) -> str:
    # Match last \boxed{...} supporting simple nested braces
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return ""
    i = idx + 7
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    s = "".join(out).strip()
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s).strip()
    return s


def grade_lcb(task: dict, workdir: Path) -> tuple[bool, str]:
    sol_path = workdir / "solution.py"
    if not sol_path.exists():
        return False, "missing solution.py"
    tdata = json.loads(Path(task["tests_file"]).read_text())
    tests = tdata["tests"]
    func_name = tdata.get("func_name")
    testtype = tdata.get("testtype")
    sol_code = sol_path.read_text()

    runner = f"""
import json, sys, math, collections, heapq, bisect, itertools, functools
from typing import *

{sol_code}

tdata = json.loads(open({json.dumps(task["tests_file"])}).read())
tests = tdata["tests"]
fn_name = tdata.get("func_name")
sol_obj = Solution() if "Solution" in globals() else None
fn = getattr(sol_obj, fn_name) if (sol_obj is not None and fn_name and hasattr(sol_obj, fn_name)) else globals().get(fn_name)
assert fn is not None, f"function {{fn_name}} not found"

passed = 0
for i, tc in enumerate(tests):
    inp = tc["input"]
    exp = json.loads(tc["output"])
    args = [json.loads(line) for line in inp.strip().splitlines() if line.strip() != ""]
    got = fn(*args)
    if got != exp:
        print(f"FAIL test {{i}}: got={{repr(got)[:120]}} exp={{repr(exp)[:120]}}")
        sys.exit(1)
    passed += 1
print(f"PASS {{passed}}/{{len(tests)}}")
"""
    try:
        p = subprocess.run([sys.executable, "-c", runner], capture_output=True, text=True, timeout=20)
        if p.returncode == 0:
            return True, p.stdout.strip()
        return False, (p.stdout + " " + p.stderr).strip()[:240]
    except subprocess.TimeoutExpired:
        return False, "timeout (20s)"


def grade_task(task: dict, final_text: str, workdir: Path) -> tuple[bool, str]:
    cat = task["category"]
    if cat == "math":
        pred = extract_boxed(final_text)
        m = re.search(r"-?\d+", pred)
        pred_num = m.group(0) if m else pred
        ok = pred_num == str(task["gold"]).strip()
        return ok, f"pred={pred_num!r} gold={task['gold']!r}"
    if cat == "science":
        pred = extract_boxed(final_text).strip().upper()
        m = re.search(r"\b([A-D])\b", pred)
        letter = m.group(1) if m else ""
        ok = letter == task["gold"].strip().upper()
        return ok, f"pred={letter!r} gold={task['gold']!r}"
    if cat == "coding":
        return grade_lcb(task, workdir)
    if cat == "memory":
        # Extract FINAL_ANSWER block if present and normalize markdown/smart quotes for fair grading
        m = re.search(r"FINAL_ANSWER\s*:\s*(.*?)(?:\nPROCESS_LOG|\nGRAPH_PROOF|\nORACLE_FEEDBACK|\Z)", final_text, re.S | re.I)
        ans = m.group(1).strip() if m else final_text.strip()
        ans_norm = ans.replace("**", "").replace("’", "'").replace("“", '"').replace("”", '"')
        if task.get("is_abs", False):
            abs_cues = ("doesn't establish", "does not establish", "not enough", "insufficient", "no mention", "never mentioned", "cannot determine", "don't have", "no entry mentions", "not mentioned", "doesn't mention")
            ok = loose_match(task["gold"], ans_norm, True) or any(c in ans_norm.lower() for c in abs_cues)
        elif task["id"] == "mem_tr_18c2b244":
            low = ans_norm.lower()
            p1, p2, p3 = low.find("luvs"), low.find("ibotta"), low.find("shoprite")
            ok = (p1 != -1 and p2 != -1 and p3 != -1 and p1 < p2 < p3)
        else:
            ok = loose_match(task["gold"], ans_norm, False)
        return ok, f"ans={ans_norm[:140]!r}"
    return False, "unknown category"


def build_prompt(task: dict, arm: str) -> str:
    if arm == "baseline":
        extra = (
            "\n\n---\n"
            "Instructions:\n"
            "1. Solve the task accurately using whatever reasoning or local shell/python checks you normally prefer.\n"
            "2. ALWAYS structure your final response with ALL THREE sections:\n"
            "   - `FINAL_ANSWER:` (for math/science also include `\\boxed{...}`; for coding write `./solution.py`)\n"
            "   - `TASK_DIFFICULTY_DEBRIEF:` What was genuinely hard, deceptive, or error-prone on THIS task? "
            "Include (a) key facts/invariants anchored, (b) subtle traps or edge cases you avoided, and "
            "(c) the shortest checkable proof that would let a smaller local model 1-shot this.\n"
            "   - `ORACLE_FEEDBACK:` What deterministic oracle primitive, knowledge-graph query, or verifier check "
            "would best compress reasoning or prevent errors on THIS specific domain/category?"
        )
        return task["prompt"] + extra

    # Arm B: with native Rust `onto-oracle` v0.6
    extra = (
        "\n\n---\n"
        f"ORACLE TOOL AVAILABLE (`{ORACLE_BIN}` — native Rust semantic-ontology graph & deterministic checker v0.6):\n"
        "Use `onto-oracle` to ground facts into a tiny checkable ontology graph (`--state graph.onto`) and compress "
        "long chains of reasoning into short deterministic proofs.\n"
        "Run `" + ORACLE_BIN + " --help` to see all verbs (`ingest-bank`, `ingest-file`, `ingest-graph`, `ingest-code`, "
        "`find \"a|b|c\" --user-only`, `show <anchor> --user-only`, `verify`, `node ... [--match <sub|>]`, `edge`, "
        "`date delta|resolve`, `prove <id> [--nodes a,b] [--expect-red] --py|--py-file|--cmd`, `mutate`, `batch`, "
        "`query timeline|order|latest|count|absent|blast|focus|links|check|render`).\n"
        "Instructions:\n"
        "1. Use `onto-oracle --state graph.onto ...` (prefer `batch` to pack multiple graph/query/prove steps into 1–2 calls!) "
        "to anchor facts, verify quotes/invariants/brute-force fuzz checks, and inspect `query check` + `query render` before finalizing.\n"
        "2. ALWAYS structure your final response with ALL FOUR sections:\n"
        "   - `FINAL_ANSWER:` (for math/science also include `\\boxed{...}`; for coding write `./solution.py`)\n"
        "   - `GRAPH_PROOF:` paste the compact rendered ontology proof from `onto-oracle`.\n"
        "   - `TASK_DIFFICULTY_DEBRIEF:` What was genuinely hardest or most deceptive on THIS task/domain (traps, edge cases, subtle invariants)?\n"
        "   - `ORACLE_FEEDBACK:` 3–5 concrete, blunt engineering suggestions on what helped vs had friction in `onto-oracle` v0.6 on THIS specific domain, and what exact primitives would compress long reasoning into short verified proofs (<100K ctx, ideally <3K out tok) for a smaller 24-layer local model."
    )
    return task["prompt"] + extra


def run_one(task: dict, arm: str, out_dir: Path, model: str, effort: str, timeout_s: int) -> dict:
    tid = task["id"]
    workdir = out_dir / "work" / tid
    if workdir.exists():
        shutil.rmtree(workdir)
    shutil.copytree(task["task_dir"], workdir)

    prompt = build_prompt(task, arm)
    last_msg_path = out_dir / f"last_{tid}.txt"
    events_path = out_dir / f"events_{tid}.jsonl"

    cmd = [
        CODEX_BIN, "exec",
        "-m", model,
        "-c", f'model_reasoning_effort="{effort}"',
        "-s", "workspace-write",
        "--ephemeral",
        "--skip-git-repo-check",
        "--json",
        "-o", str(last_msg_path),
        "-C", str(workdir),
        "-",
    ]
    t0 = time.time()
    timed_out = False
    try:
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout_s)
        rc = p.returncode
        events_path.write_text(p.stdout)
        if p.stderr:
            (out_dir / f"stderr_{tid}.txt").write_text(p.stderr)
    except subprocess.TimeoutExpired as e:
        timed_out = True
        rc = -1
        events_path.write_text((e.stdout or "") if isinstance(e.stdout, str) else "")
    wall_s = time.time() - t0

    # Parse usage & tool calls from JSONL event stream
    in_tok = cached_tok = out_tok = tool_calls = oracle_calls = 0
    reasoning_chars = 0
    for line in events_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        et = ev.get("type", "")
        if et == "turn.completed" and isinstance(ev.get("usage"), dict):
            u = ev["usage"]
            in_tok += int(u.get("input_tokens", 0))
            cached_tok += int(u.get("cached_input_tokens", 0))
            out_tok += int(u.get("output_tokens", 0))
        elif et == "item.completed" and isinstance(ev.get("item"), dict):
            it = ev["item"]
            itype = it.get("type", "")
            if itype == "command_execution":
                tool_calls += 1
                if "onto-oracle" in str(it.get("command", "")):
                    oracle_calls += 1
            elif itype == "reasoning":
                reasoning_chars += len(str(it.get("text", "")))

    final_text = last_msg_path.read_text() if last_msg_path.exists() else ""
    ok, detail = grade_task(task, final_text, workdir)
    res = {
        "id": tid,
        "category": task["category"],
        "difficulty": task["difficulty"],
        "arm": arm,
        "model": model,
        "ok": ok,
        "detail": detail,
        "rc": rc,
        "timed_out": timed_out,
        "wall_s": round(wall_s, 1),
        "input_tokens": in_tok,
        "cached_input_tokens": cached_tok,
        "output_tokens": out_tok,
        "tool_calls": tool_calls,
        "oracle_calls": oracle_calls,
        "reasoning_chars": reasoning_chars,
        "local_baseline": task["local_baseline"],
        "last_msg_path": str(last_msg_path),
        "task_difficulty_debrief": extract_section(final_text, "TASK_DIFFICULTY_DEBRIEF"),
        "oracle_feedback": extract_section(final_text, "ORACLE_FEEDBACK"),
    }
    append_debrief(
        suite="suite12",
        task=tid,
        domain=f"{task['category']}/{task['difficulty']}",
        arm=arm,
        oracle_version="v0.6" if arm == "oracle" else "none",
        passed=bool(ok),
        reward=1.0 if ok else 0.0,
        final_text=final_text,
        meta={"wall_s": round(wall_s, 1), "out_tok": out_tok, "oracle_calls": oracle_calls},
    )
    print(
        f"[{arm:8}] {tid:18} ({task['category']:7}/{task['difficulty']:6}) | "
        f"{'PASS' if ok else 'FAIL'} | out={out_tok:5d}t in={in_tok:6d}t tools={tool_calls:2d} "
        f"(onto={oracle_calls:2d}) | {wall_s:5.1f}s | {detail[:70]}",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["baseline", "oracle"], required=True)
    ap.add_argument("--model", default="gpt-6.2-astra")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--ids", default="", help="optional comma-separated task IDs")
    args = ap.parse_args()

    suite = json.loads((ROOT / "suite12.json").read_text())
    if args.ids:
        keep = set(args.ids.split(","))
        suite = [t for t in suite if t["id"] in keep]

    out_dir = ROOT / f"run_{args.arm}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running {len(suite)} tasks | arm={args.arm} | model={args.model} | effort={args.effort} | workers={args.workers}", flush=True)

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, t, args.arm, out_dir, args.model, args.effort, args.timeout): t["id"] for t in suite}
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())

    results.sort(key=lambda r: [t["id"] for t in suite].index(r["id"]))
    summary_path = out_dir / "summary.jsonl"
    with open(summary_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    n_ok = sum(r["ok"] for r in results)
    tot_out = sum(r["output_tokens"] for r in results)
    tot_in = sum(r["input_tokens"] for r in results)
    print(f"\n=== SUMMARY [{args.arm}] {n_ok}/{len(results)} PASS | avg_out={tot_out/len(results):.0f}t | avg_in={tot_in/len(results):.0f}t ===", flush=True)


if __name__ == "__main__":
    main()
