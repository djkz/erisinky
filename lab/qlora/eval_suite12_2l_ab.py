#!/usr/bin/env python3
"""Apples-to-apples Metal A/B on `suite12` non-memory tasks (3 AIME25, 2 GPQA, 3 LCB Med/Hard)
+ `lb2×3` (LiveBench 2.0: log_triage, retry, interval) using ONE loaded `inkling_session`
(`Q8_HYBRID` + `2L+ws5p+dspark`), toggling `sheriff=0` (base 2L) vs `sheriff=1` (`theseus_2l_v2_cfgD.ilora`).
"""
import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SESSION_BIN = "/Users/tima/erisinky/target/release/inkling_session"
MODEL = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf"
DSPARK = "/Users/tima/erisinky-wt/exp-lab/lab/results/varloop-mtp-scale300-best-acc.safetensors"
SUITE12 = Path("/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench/suite12.json")
LB2_ROOT = Path("/Users/tima/erisinky-wt/exp-lab/lab/livebench2/tasks")


class SessionClient:
    def __init__(self, adapter: str, policy: str = "2L+ws5p+dspark", ctx: int = 16384):
        cmd = [
            SESSION_BIN,
            "--model", MODEL,
            "--dspark", DSPARK,
            "--ctx", str(ctx),
            "--policy", policy,
            "--zrk-dir", "/tmp/theseus_eval_zrk",
        ]
        if adapter:
            cmd += ["--sheriff-adapter", adapter]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, text=True)
        ready = self.p.stdout.readline().strip()
        if not ready.startswith("READY"):
            raise RuntimeError(f"inkling_session failed: {ready}")

    def cmd(self, line: str) -> str:
        assert self.p.stdin and self.p.stdout
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        out = self.p.stdout.readline().strip()
        if not out.startswith("OK") and out != "BYE":
            raise RuntimeError(f"session error on {line[:40]}: {out}")
        return out

    def run_single(self, user_prompt: str, loops: int, use_adapter: bool, effort: str, max_tokens: int, temp: float, seed: int):
        r = self.cmd("NEW_SESSION ctx=16384")
        sid = int(re.search(r"id=(\d+)", r).group(1))
        try:
            full = (
                f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
                f"<|message_user|><|content_text|>{user_prompt}<|end_message|>"
                f"<|message_model|><|content_thought|>"
            )
            b64 = base64.b64encode(full.encode("utf-8")).decode("ascii")
            self.cmd(f"FEED id={sid} pack_loops=0 sheriff={1 if use_adapter else 0} text_b64={b64}")
            t0 = time.time()
            gr = self.cmd(
                f"GEN id={sid} max_tokens={max_tokens} temp={temp} loops={loops} burst_5l=0 sheriff={1 if use_adapter else 0} seed={seed}"
            )
            wall_s = time.time() - t0
            kv = dict(tok.split("=", 1) for tok in gr.split()[1:] if "=" in tok)
            txt = base64.b64decode(kv["text_b64"]).decode("utf-8", errors="replace")
            toks_n = int(kv.get("toks", 0))
            wall_ms = float(kv.get("wall_ms", wall_s * 1000.0))
            # Standing Law 4: if thinking hit budget without closing, close cleanly with <|content_text|> and emit final answer
            if "<|content_text|>" not in txt and toks_n >= max_tokens:
                b64_close = base64.b64encode(b"\n<|content_text|>").decode("ascii")
                self.cmd(f"FEED id={sid} pack_loops=0 sheriff={1 if use_adapter else 0} text_b64={b64_close}")
                gr2 = self.cmd(
                    f"GEN id={sid} max_tokens=1536 temp={temp} loops={loops} burst_5l=0 sheriff={1 if use_adapter else 0} seed={seed+1}"
                )
                kv2 = dict(tok.split("=", 1) for tok in gr2.split()[1:] if "=" in tok)
                txt += "\n<|content_text|>" + base64.b64decode(kv2["text_b64"]).decode("utf-8", errors="replace")
                toks_n += int(kv2.get("toks", 0))
                wall_ms += float(kv2.get("wall_ms", 0.0))
            tok_s = (toks_n * 1000.0 / wall_ms) if wall_ms > 0 else float(kv.get("tok_s", 0.0))
            return {
                "text": txt,
                "toks": toks_n,
                "wall_ms": wall_ms,
                "tok_s": tok_s,
            }
        finally:
            try:
                self.cmd(f"DROP_SESSION id={sid}")
            except Exception:
                pass

    def close(self):
        try:
            self.cmd("QUIT")
        except Exception:
            pass
        self.p.terminate()
        self.p.wait(timeout=5)


def final_text(txt: str) -> str:
    if "<|content_text|>" in txt:
        txt = txt.rsplit("<|content_text|>", 1)[-1]
    return txt.split("<|end_message|>", 1)[0].split("<|content_model_end_sampling|>", 1)[0]


def extract_boxed(txt: str) -> str:
    body = final_text(txt)
    ms = re.findall(r"\\boxed\{([^}]+)\}", body)
    return ms[-1].strip() if ms else ""


def extract_code(txt: str) -> str:
    body = final_text(txt)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", body, re.S | re.I)
    return blocks[-1].strip() if blocks else body.strip()


def grade_lcb(tests_path: str, code: str):
    if not code:
        return False, 0, 0, "empty"
    d = json.loads(Path(tests_path).read_text())
    tests = d["tests"]
    fn = d["func_name"]
    header = (
        "from typing import *\nimport math, collections, heapq, bisect, itertools, functools, string\n"
        "from collections import defaultdict, Counter, deque\n"
        "from functools import lru_cache, cache\nimport json, sys\n"
        "sys.setrecursionlimit(200000)\n\n"
    )
    runner = f"""
_TESTS = {json.dumps(tests)}
_fn = {json.dumps(fn)}
_sol = Solution() if 'Solution' in globals() else None
_call = getattr(_sol, _fn, None) if _sol is not None else globals().get(_fn)
if _call is None:
    print("SCORE:0/" + str(len(_TESTS)) + ":missing_" + _fn)
    sys.exit(1)
_ok = 0
_err = ""
for _i, _tc in enumerate(_TESTS):
    try:
        _args = [json.loads(line) for line in _tc["input"].splitlines() if line.strip() != ""]
        _exp = json.loads(_tc["output"])
        _got = _call(*_args)
        if isinstance(_got, tuple) and isinstance(_exp, list):
            _got = list(_got)
        if _got == _exp:
            _ok += 1
        elif not _err:
            _err = f"t{{_i}}:got={{str(_got)[:24]}} exp={{str(_exp)[:24]}}"
    except Exception as _e:
        if not _err:
            _err = f"t{{_i}}:{{type(_e).__name__}}:{{str(_e)[:40]}}"
print(f"SCORE:{{_ok}}/{{len(_TESTS)}}:{{_err}}")
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(header + code + "\n" + runner)
        tf = Path(f.name)
    try:
        p = subprocess.run([sys.executable, str(tf)], capture_output=True, text=True, timeout=15)
        out = (p.stdout + "\n" + p.stderr).strip()
        m = re.search(r"SCORE:(\d+)/(\d+):(.*)", out)
        if m:
            ok_n, tot_n, err = int(m.group(1)), int(m.group(2)), m.group(3).strip()
            return ok_n == tot_n and tot_n > 0, ok_n, tot_n, err[:60]
        return False, 0, len(tests), out.splitlines()[-1][:60] if out else "crash"
    except subprocess.TimeoutExpired:
        return False, 0, len(tests), "timeout"
    finally:
        tf.unlink(missing_ok=True)


def run_suite12(client: SessionClient, arms, effort: str, max_tokens: int, temp: float, seed: int):
    s12 = [x for x in json.loads(SUITE12.read_text()) if x["category"] != "memory"]
    out = []
    for x in s12:
        tid = x["id"]
        cat = x["category"]
        if cat == "coding":
            tdir = Path(x["task_dir"])
            prob = (tdir / "problem.md").read_text()
            starter = (tdir / "starter.py").read_text() if (tdir / "starter.py").exists() else ""
            prompt = (
                "Solve the following algorithmic coding problem in Python 3. Return a single ```python ... ``` code block "
                "implementing the required Solution class/method.\n\n"
                f"{prob}\n\nStarter code:\n```python\n{starter}\n```"
            )
        else:
            prompt = x["prompt"]

        for arm_name, loops, use_ad in arms:
            res = client.run_single(prompt, loops=loops, use_adapter=use_ad, effort=effort, max_tokens=max_tokens, temp=temp, seed=seed)
            if cat == "math":
                bx = extract_boxed(res["text"])
                nums = re.findall(r"-?\d+", bx)
                got = str(int(nums[-1])) if nums else ""
                ok = got == str(int(x["gold"]))
                detail = f"got={got} exp={x['gold']}"
            elif cat == "science":
                bx = extract_boxed(res["text"]).upper()
                m = re.search(r"\b([ABCD])\b", bx)
                got = m.group(1) if m else bx[:1]
                ok = got == x["gold"].upper()
                detail = f"got={got} exp={x['gold']}"
            else:
                ok, pn, tn, err = grade_lcb(x["tests_file"], extract_code(res["text"]))
                detail = f"{pn}/{tn} {err}".strip()
            rec = {
                "suite": "suite12", "id": tid, "cat": cat, "diff": x["difficulty"],
                "arm": arm_name, "ok": ok, "detail": detail,
                "toks": res["toks"], "wall_ms": res["wall_ms"], "tok_s": res["tok_s"],
            }
            out.append(rec)
            print(f"[suite12] {tid:14s} ({x['difficulty']:6s}) | {arm_name:14s} | {'PASS' if ok else 'FAIL'} ({detail:28s}) | {res['toks']:4d}t @ {res['tok_s']:5.1f} t/s", flush=True)
    return out


def run_lb2_oneshot(client: SessionClient, arms, effort: str, max_tokens: int, temp: float, seed: int):
    """Run LiveBench 2.0 coding tasks (`lb2_log_triage`, `lb2_retry`, `lb2_interval`) cleanly in single-turn
    file-edit format and grade against the official hidden test suites."""
    tasks = [
        ("lb2_log_triage", LB2_ROOT / "demo/log_triage", "seed"),
        ("lb2_interval", LB2_ROOT / "demo/fix_interval_merge", "seed"),
        ("lb2_retry", LB2_ROOT / "coding/retry_sleeps_after_last_attempt", "repo"),
    ]
    out = []
    for tid, tdir, sub in tasks:
        rec = json.loads((tdir / "records.jsonl").read_text().splitlines()[0])
        instr = rec["request"].replace("/home/ubuntu/workspace", "the current directory")
        src_root = tdir / sub
        files = []
        for p in sorted(src_root.rglob("*")):
            if p.is_file() and "__pycache__" not in str(p) and ".git" not in str(p) and p.stat().st_size < 40000:
                rel = str(p.relative_to(src_root))
                files.append((rel, p.read_text(errors="replace")))
        files_blob = "\n\n".join(f"### FILE: {rel}\n```\n{content}\n```" for rel, content in files)
        prompt = (
            f"{instr}\n\nHere are ALL files in the workspace:\n\n{files_blob}\n\n"
            "Return the complete updated content for EVERY file you modify or create, using exact blocks of the form:\n"
            "FILE: <relative/path>\n```python\n<full file content>\n```\n"
            "(use the appropriate language tag or plain ``` for non-Python files)."
        )
        for arm_name, loops, use_ad in arms:
            res = client.run_single(prompt, loops=loops, use_adapter=use_ad, effort=effort, max_tokens=max_tokens, temp=temp, seed=seed)
            body = final_text(res["text"])
            edits = re.findall(r"FILE:\s*([^\n`]+?)\s*\n```[a-zA-Z0-9_+-]*\n(.*?)```", body, re.S)
            with tempfile.TemporaryDirectory(prefix=f"lb2_{tid}_") as td:
                work = Path(td) / "work"
                shutil.copytree(src_root, work)
                written = []
                for rel, content in edits:
                    rel = rel.strip().lstrip("./")
                    if not rel or ".." in rel:
                        continue
                    dst = work / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(content)
                    written.append(rel)
                if tid == "lb2_retry":
                    shutil.copy2(tdir / "hidden/tests/test_retry_fix.py", work / "tests/test_retry_fix.py")
                    all_tests = rec["grading"]["fail_to_pass"] + rec["grading"]["pass_to_pass"]
                    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"] + all_tests,
                                       cwd=str(work), capture_output=True, text=True, timeout=60)
                    gout = (p.stdout + "\n" + p.stderr).strip()
                    ok = p.returncode == 0
                    detail = f"files={written} " + (gout.splitlines()[-1][:45] if gout else "")
                else:
                    env = os.environ.copy()
                    env["GRADER"] = str(tdir / "hidden")
                    env["PYTHONPATH"] = str(work)
                    p = subprocess.run(["bash", str(tdir / "hidden/grade.sh")], cwd=str(work), env=env, capture_output=True, text=True, timeout=60)
                    gout = (p.stdout + "\n" + p.stderr).strip()
                    m = re.search(r"SCORE=([0-9.]+)", gout)
                    sc = float(m.group(1)) if m else 0.0
                    ok = sc >= 0.999
                    detail = f"files={written} score={sc:.2f}"
            row = {
                "suite": "lb2", "id": tid, "cat": "coding", "diff": "lb2",
                "arm": arm_name, "ok": ok, "detail": detail,
                "toks": res["toks"], "wall_ms": res["wall_ms"], "tok_s": res["tok_s"],
            }
            out.append(row)
            print(f"[lb2]     {tid:14s} (lb2   ) | {arm_name:14s} | {'PASS' if ok else 'FAIL'} ({detail:28s}) | {res['toks']:4d}t @ {res['tok_s']:5.1f} t/s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="/Users/tima/erisinky/models/theseus_2l_v2_cfgD.ilora")
    ap.add_argument("--effort", default="0.50")
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--temp", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--suites", default="suite12,lb2")
    ap.add_argument("--include-4l", action="store_true")
    ap.add_argument("--out", default="/tmp/eval_suite12_lb2_2l_ab.json")
    a = ap.parse_args()

    arms = [("base_2L", 2, False), ("theseus_2L", 2, True)]
    if a.include_4l:
        arms.append(("base_4L", 4, False))

    client = SessionClient(adapter=a.adapter, policy="2L+ws5p+dspark", ctx=16384)
    all_rows = []
    try:
        suites = [s.strip() for s in a.suites.split(",") if s.strip()]
        if "lb2" in suites:
            all_rows.extend(run_lb2_oneshot(client, arms, a.effort, a.max_tokens, a.temp, a.seed))
        if "suite12" in suites:
            all_rows.extend(run_suite12(client, arms, a.effort, a.max_tokens, a.temp, a.seed))
    finally:
        client.close()

    Path(a.out).write_text(json.dumps(all_rows, indent=2))
    print("\n=== SUMMARY ===")
    for suite in ("lb2", "suite12"):
        srows = [r for r in all_rows if r["suite"] == suite]
        if not srows:
            continue
        for arm_name, _, _ in arms:
            xs = [r for r in srows if r["arm"] == arm_name]
            ok = sum(1 for x in xs if x["ok"])
            toks = sum(x["toks"] for x in xs)
            sec = sum(x["wall_ms"] for x in xs) / 1000.0
            tps = toks / sec if sec > 0 else 0
            print(f"  {suite:8s} | {arm_name:14s} | PASS={ok}/{len(xs)} ({100*ok/len(xs):5.1f}%) | {toks:6d}t @ {tps:5.1f} tok/s")


if __name__ == "__main__":
    main()
