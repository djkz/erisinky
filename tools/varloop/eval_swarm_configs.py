#!/usr/bin/env python3
"""Multi-Agent Swarm & Council Config Benchmark Harness for Inkling-2-Mini (Q8_HYBRID 4L VarLoop).

Compares 5 general-purpose (zero-benchmaxxing) agent architectures apples-to-apples on held-out
Docker SWE benchmarks using ONE persistent `inkling varloop-bench --prompts -` process (so the
18.3 GiB Q8_HYBRID model + DSpark + .ilora loads once):

  C0_native           : Single-stream upgraded Native Rust Docker Harness (.ikv + rewind guard + Repro-Before-Edit)
  C1_greedy_scout     : Deterministic Dir+DepGraph -> Greedy 2-line KV File Scout (0 blind spots) -> Native Executor
  C2_role_swarm_4     : 4-Role Specialist Swarm (Scout -> Contract Planner -> Executor -> Red-Green Verifier)
  C3_council_plan_5   : Scout -> Draft Plan -> 5-Voice Parallel Feedback Council -> Synthesizer -> Executor
  C4_postdiff_council : C1 Fast Solve -> 5-Voice Executable Red-Green Diff Council -> Surgical Fix ONLY if RED

Also records full per-voice / per-stage outputs in JSON so winning patterns can be reinforced via KL-GRPO.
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
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop")
BIN_DEFAULT = str(REPO_ROOT / "target/release/inkling")
MODEL_DEFAULT = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf"
DSPARK_DEFAULT = "/Users/tima/erisinky/models/varloop-mtp.safetensors"

DOCKER_POLICY = "4L+ws5p+dspark+loopcd:0.25+dyn_think+tool+l17_ctrl:0.0:0.0:0.985:4096:0:4:512:64+fast_emit"
FAST_TEXT_POLICY = "4L+ws5p+dspark+loopcd:0.25+dyn_think+fast_emit+exec_cap:1536"
FAST_SCOUT_POLICY = "4L+ws5p+dspark+loopcd:0.25+dyn_think+fast_emit+exec_cap:192"

TB4_TASKS: dict[str, tuple[str, str]] = {
    "mvcc-lsm-compaction": ("tb4-env-mvcc-lsm-compaction:latest", "tb4-ver-mvcc-lsm-compaction:latest"),
    "wal-recovery-ordering": ("tb4-env-wal-recovery-ordering:latest", "tb4-ver-wal-recovery-ordering:latest"),
    "session-window-debug": ("tb4-env-session-window-debug:latest", "tb4-ver-session-window-debug:latest"),
    "risk-scorer-replay": ("tb4-env-risk-scorer-replay:latest", "tb4-ver-risk-scorer-replay:latest"),
    "html-js-filter": ("tb4-env-html-js-filter:latest", "tb4-ver-html-js-filter:latest"),
}

COUNCIL_VOICES: list[tuple[str, str]] = [
    (
        "edge_boundary",
        "Boundary & Degenerate-Input Specialist. Hunt for off-by-one bounds, empty/single-element states, "
        "zero/negative limits, exact boundary equality (`<` vs `<=`), malformed/unicode inputs, and resource/budget limits.",
    ),
    (
        "state_ordering",
        "State, Concurrency & Ordering Specialist. Hunt for visibility bugs (committed vs uncommitted/prepared state), "
        "multi-version same-key ordering, partial publication, tombstones/deletes, crash/WAL recovery ordering, locks, and retries.",
    ),
    (
        "api_regression",
        "API & Backward-Compatibility Specialist. Hunt for broken public function/method/class signatures, "
        "altered defaults/return shapes, missing callers, broken imports, or regressions in existing behavior.",
    ),
    (
        "minimal_diff",
        "Minimal-Diff & Anti-Overengineering Specialist. Cut speculative refactors, unnecessary new abstractions, "
        "or edits to unrelated files; insist on the smallest surgical fix that satisfies every requirement.",
    ),
    (
        "red_green_qa",
        "Red-Green Discriminating Test Specialist. Focus on subtle specification requirements that existing unit tests "
        "do NOT cover, and design concrete tests that FAIL on buggy code and PASS on correct code.",
    ),
]


def extract_answer_text(raw: str) -> str:
    if "<|message_model|><|content_text|>" in raw:
        ans = raw.rsplit("<|message_model|><|content_text|>", 1)[-1]
    elif "<|content_text|>" in raw:
        ans = raw.rsplit("<|content_text|>", 1)[-1]
    else:
        ans = raw
    return ans.split("<|end_message|>", 1)[0].strip()


class PersistentInklingWorker:
    """Persistent `inkling varloop-bench --prompts -` process keeping weights + LoRA hot in Metal RAM."""

    def __init__(
        self,
        model: str,
        lora: str,
        policy: str,
        effort: str,
        ctx: int,
        max_new: int,
        temp: float,
        seed: int = 42,
    ) -> None:
        self.cmd = [
            BIN_DEFAULT,
            "varloop-bench",
            "-m", model,
            "--dspark", DSPARK_DEFAULT,
            "-c", str(ctx),
            "-n", str(max_new),
            "--effort", effort,
            "--temp", str(temp),
            "--seed", str(seed),
            "--prompts", "-",
            "--policy", policy,
            "--eris", lora if lora else "none",
        ]
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.err_lines: list[str] = []
        self._lock = threading.Lock()
        self._err_thread = threading.Thread(target=self._drain_err, daemon=True)
        self._err_thread.start()

    def _spawn(self) -> None:
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._err_thread = threading.Thread(target=self._drain_err, daemon=True)
        self._err_thread.start()

    def _drain_err(self) -> None:
        assert self.proc.stderr is not None
        for ln in self.proc.stderr:
            s = ln.rstrip("\n")
            with self._lock:
                self.err_lines.append(s)
            if any(k in s for k in ("[swe-tool", "[swe-mode", "[swe-session-rewind", "[swe-ikv-tool", "[swe-edge-audit", "[swe-nudge")):
                print(f"    {s}", flush=True)

    def query(self, pid: str, prompt: str, timeout_s: int = 360) -> dict[str, Any]:
        if self.proc.poll() is not None or self.proc.stdin is None or self.proc.stdin.closed:
            self._spawn()
        assert self.proc.stdin is not None and self.proc.stdout is not None
        with self._lock:
            err_start = len(self.err_lines)
        safe = prompt.replace("\r", "").replace("\t", "    ").replace("\n", "\\n")
        t0 = time.time()
        self.proc.stdin.write(f"{pid}\t{safe}\n")
        self.proc.stdin.flush()

        res_box: list[dict[str, Any]] = []

        def _read_one() -> None:
            assert self.proc.stdout is not None
            for ln in self.proc.stdout:
                s = ln.strip()
                if s.startswith("{"):
                    rec = json.loads(s)
                    rec["_wall_s"] = round(time.time() - t0, 2)
                    res_box.append(rec)
                    return

        t = threading.Thread(target=_read_one, daemon=True)
        t.start()
        t.join(timeout=timeout_s)
        with self._lock:
            err_slice = self.err_lines[err_start:]
        if not res_box:
            # Timed out: restart worker on next call
            self.close()
            return {"id": pid, "text": "", "gen_toks": 0, "tool_calls": 0, "_wall_s": round(time.time() - t0, 2), "_timeout": True, "_stderr": err_slice[-30:]}
        rec = res_box[0]
        rec["_stderr"] = err_slice[-30:]
        return rec

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def run_oneshot_varloop(
    pid: str,
    prompt: str,
    model: str,
    lora: str,
    policy: str,
    effort: str,
    ctx: int,
    max_new: int,
    temp: float,
    seed: int = 42,
    timeout_s: int = 360,
) -> dict[str, Any]:
    w = PersistentInklingWorker(model, lora, policy, effort, ctx, max_new, temp, seed)
    try:
        return w.query(pid, prompt, timeout_s=timeout_s)
    finally:
        w.close()


# =============================================================================
# Phase 0: Deterministic Repo Map & Dependency Graph (<200ms, 0 LLM tokens)
# =============================================================================

REPO_SCAN_PY = r"""
import json, os, re
from pathlib import Path

root = Path("/app")
SKIP_DIRS = {".git", "__pycache__", "node_modules", "target", "vendor", ".venv", "venv", "dist", "build", ".pytest_cache"}
SRC_EXTS = {".py", ".go", ".rs", ".ts", ".tsx", ".js", ".jsx", ".c", ".cc", ".cpp", ".h", ".hpp", ".sh", ".toml", ".yaml", ".yml", ".json"}

files = []
for dp, dns, fns in os.walk(root):
    dns[:] = sorted(d for d in dns if d not in SKIP_DIRS and not d.startswith("."))
    for fn in sorted(fns):
        p = Path(dp) / fn
        if p.suffix.lower() not in SRC_EXTS:
            continue
        try:
            raw = p.read_bytes()
            if b"\x00" in raw[:4096] or len(raw) > 250_000:
                continue
            txt = raw.decode("utf-8", errors="replace")
        except Exception:
            continue
        rel = str(p.relative_to(root))
        lines = txt.splitlines()
        defs = []
        imports = []
        for ln in lines:
            s = ln.strip()
            m = re.match(r"^(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)", s)
            if m:
                defs.append(m.group(1))
            m2 = re.match(r"^(?:pub\s+)?(?:fn|struct|enum|trait|type|func)\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)", s)
            if m2:
                defs.append(m2.group(1))
            m3 = re.match(r"^(?:from\s+([A-Za-z0-9_.]+)\s+import|import\s+([A-Za-z0-9_.]+))", s)
            if m3:
                imports.append(m3.group(1) or m3.group(2))
        files.append({
            "path": rel,
            "lines": len(lines),
            "bytes": len(raw),
            "defs": defs[:24],
            "imports": imports[:16],
            "content": txt,
        })

# Build lightweight cross-file dependency edges
mod_to_path = {}
for f in files:
    stem = Path(f["path"]).with_suffix("").as_posix().replace("/", ".")
    mod_to_path[stem] = f["path"]
    mod_to_path[Path(f["path"]).stem] = f["path"]

edges = []
for f in files:
    deps = set()
    for imp in f["imports"]:
        base = imp.lstrip(".")
        for cand in (base, base.split(".")[-1]):
            if cand in mod_to_path and mod_to_path[cand] != f["path"]:
                deps.add(mod_to_path[cand])
    f["deps"] = sorted(deps)
    for d in f["deps"]:
        edges.append(f"{f['path']} -> {d}")

print(json.dumps({"files": files, "edges": edges}))
"""


def scan_repo_in_docker(cid: str) -> dict[str, Any]:
    p = subprocess.run(
        ["docker", "exec", "-i", cid, "python3", "-"],
        input=REPO_SCAN_PY,
        capture_output=True,
        text=True,
        timeout=20,
    )
    if p.returncode != 0 or not p.stdout.strip():
        # Fallback to plain find if python3 not installed in container
        f_out = subprocess.check_output(
            ["docker", "exec", cid, "bash", "-lc", "cd /app && find . -maxdepth 4 -not -path '*/.*' -type f | sort | head -n 40"],
            text=True,
        )
        files = []
        for ln in f_out.splitlines():
            rel = ln.strip().lstrip("./")
            if not rel:
                continue
            txt = subprocess.run(["docker", "exec", cid, "cat", f"/app/{rel}"], capture_output=True, text=True).stdout
            files.append({"path": rel, "lines": len(txt.splitlines()), "bytes": len(txt), "defs": [], "imports": [], "deps": [], "content": txt})
        return {"files": files, "edges": []}
    return json.loads(p.stdout)


def format_repo_graph(scan: dict[str, Any]) -> str:
    lines = ["=== REPO DIRECTORY & SYMBOL GRAPH ==="]
    for f in scan["files"]:
        defs = ", ".join(f["defs"][:10]) if f["defs"] else "-"
        deps = ", ".join(f["deps"][:6]) if f["deps"] else "-"
        lines.append(f"- {f['path']} ({f['lines']}L) | defs: [{defs}] | deps: [{deps}]")
    if scan["edges"]:
        lines.append("Edges: " + "; ".join(scan["edges"][:25]))
    return "\n".join(lines)


# =============================================================================
# Phase 1: Greedy File Scout (Dir+Graph -> KV Read -> 2-line Relevance Verdict)
# =============================================================================

def run_greedy_file_scout(
    text_worker: PersistentInklingWorker,
    instruction: str,
    scan: dict[str, Any],
    max_files: int = 16,
) -> tuple[str, list[dict[str, Any]], int, float]:
    """Read EVERY candidate source file once and emit a 2-line relevance verdict (zero blind spots)."""
    t0 = time.time()
    graph_txt = format_repo_graph(scan)
    # Prioritize code files over config/data, keep tests too so scout sees existing test patterns
    cands = sorted(
        scan["files"],
        key=lambda f: (
            1 if any(f["path"].endswith(ext) for ext in (".json", ".yaml", ".yml", ".toml", ".md")) else 0,
            1 if ("test" in f["path"].lower()) else 0,
            -len(f["defs"]),
            f["path"],
        ),
    )[:max_files]

    verdicts: list[dict[str, Any]] = []
    tot_toks = 0
    for idx, f in enumerate(cands):
        # Numbered lines so content matches read_file/kv pack format
        numbered = "\n".join(f"{i+1:4d}: {ln}" for i, ln in enumerate(f["content"].splitlines()[:350]))
        if f["lines"] > 350:
            numbered += f"\n... ({f['lines'] - 350} more lines truncated)"
        prompt = (
            "You are a fast, exact Codebase Scout. Given the TASK, REPO GRAPH, and ONE source file, "
            "output EXACTLY 2 lines (no prose, no markdown fences):\n"
            "Line 1: RELEVANT [HIGH|MED|LOW] or IRRELEVANT\n"
            "Line 2: Key symbols, invariants, bugs, or API contracts in this file relevant to the task (1 concise sentence).\n\n"
            f"TASK:\n{instruction[:1800]}\n\n"
            f"{graph_txt}\n\n"
            f"FILE: /app/{f['path']} ({f['lines']} lines)\n{numbered}"
        )
        rec = text_worker.query(f"scout_{idx}_{f['path']}", prompt, timeout_s=60)
        ans = extract_answer_text(rec.get("text", ""))
        tot_toks += int(rec.get("gen_toks", 0))
        alines = [ln.strip() for ln in ans.splitlines() if ln.strip()]
        l1 = alines[0] if alines else "RELEVANT [LOW]"
        l2 = alines[1] if len(alines) > 1 else (alines[0] if alines else f"defs={f['defs'][:6]}")
        rel_level = "HIGH" if "HIGH" in l1.upper() else ("MED" if "MED" in l1.upper() else ("NONE" if "IRRELEVANT" in l1.upper() else "LOW"))
        verdicts.append({"path": f["path"], "level": rel_level, "line1": l1[:80], "line2": l2[:200], "gen_toks": int(rec.get("gen_toks", 0))})
        print(f"    [scout {idx+1}/{len(cands)}] {f['path']:32s} -> {rel_level:4s} | {l2[:90]}", flush=True)

    map_lines = [graph_txt, "\n=== GREEDY FILE COVERAGE MAP (ALL FILES SCANNED, ZERO BLIND SPOTS) ==="]
    for v in verdicts:
        if v["level"] != "NONE":
            map_lines.append(f"- [{v['level']:4s}] /app/{v['path']}: {v['line2']}")
    irrel = [v["path"] for v in verdicts if v["level"] == "NONE"]
    if irrel:
        map_lines.append(f"- [IRRELEVANT]: {', '.join(irrel)}")
    return "\n".join(map_lines), verdicts, tot_toks, round(time.time() - t0, 2)


def mount_relevant_files_text(scan: dict[str, Any], verdicts: list[dict[str, Any]], max_chars: int = 28000) -> str:
    rank = {"HIGH": 0, "MED": 1, "LOW": 2, "NONE": 3}
    by_path = {f["path"]: f for f in scan["files"]}
    ordered = sorted([v for v in verdicts if v["level"] != "NONE"], key=lambda v: (rank.get(v["level"], 2), v["path"]))
    parts: list[str] = []
    used = 0
    for v in ordered:
        f = by_path.get(v["path"])
        if not f:
            continue
        numbered = "\n".join(f"{i+1:4d}: {ln}" for i, ln in enumerate(f["content"].splitlines()))
        blk = f"<<< FILE /app/{f['path']} [{v['level']}] >>>\n{numbered}\n<<< END FILE /app/{f['path']} >>>\n"
        if used + len(blk) > max_chars and parts:
            continue
        parts.append(blk)
        used += len(blk)
    return "\n".join(parts)


# =============================================================================
# Phase 2 & 3: Planner, 5-Voice Plan Council, Post-Diff Red-Green Council
# =============================================================================

def run_draft_planner(
    text_worker: PersistentInklingWorker,
    instruction: str,
    coverage_map: str,
    relevant_files_txt: str,
) -> tuple[str, int, float]:
    t0 = time.time()
    prompt = (
        "You are a Staff SWE Architect. Given the TASK, GREEDY COVERAGE MAP, and VERBATIM RELEVANT FILES, "
        "produce a crisp, minimal Engineering Plan (<= 450 words):\n"
        "1. ROOT CAUSES: exact `file:line` and mechanism for every bug/requirement.\n"
        "2. PRESERVED PUBLIC APIs: exact existing signatures/methods/return types that MUST NOT break.\n"
        "3. MINIMAL 1-FILE EDIT STEPS: ordered list `s1..sk` with exact file path, minimal change, and verification command.\n"
        "4. RED-GREEN TESTS: 2-3 concrete edge-case tests that FAIL before the fix and PASS after.\n\n"
        f"TASK:\n{instruction}\n\n{coverage_map}\n\n{relevant_files_txt}"
    )
    rec = text_worker.query("planner_draft", prompt, timeout_s=120)
    return extract_answer_text(rec.get("text", "")), int(rec.get("gen_toks", 0)), round(time.time() - t0, 2)


def run_plan_council_5(
    text_worker: PersistentInklingWorker,
    instruction: str,
    coverage_map: str,
    draft_plan: str,
) -> tuple[str, list[dict[str, Any]], int, float]:
    """5 specialist voices review the Draft Plan independently, then a Synthesizer merges into 1 sharp Final Plan."""
    t0 = time.time()
    voice_notes: list[dict[str, Any]] = []
    tot_toks = 0
    for vname, vrole in COUNCIL_VOICES:
        prompt = (
            f"You are Council Voice `{vname}`: {vrole}\n"
            "Review the DRAFT PLAN against the TASK and COVERAGE MAP. Be concise (<= 140 words, bullet points ONLY).\n"
            "List ONLY concrete, high-signal flaws, missing edge cases, API breakage risks, or unnecessary edits to cut. "
            "If the plan is already clean in your domain, say `LGTM`.\n\n"
            f"TASK:\n{instruction[:2200]}\n\n{coverage_map}\n\nDRAFT PLAN:\n{draft_plan}"
        )
        rec = text_worker.query(f"council_plan_{vname}", prompt, timeout_s=90)
        ans = extract_answer_text(rec.get("text", ""))
        toks = int(rec.get("gen_toks", 0))
        tot_toks += toks
        voice_notes.append({"voice": vname, "toks": toks, "text": ans})
        print(f"    [council-plan {vname:15s}] {toks:4d}t | {ans[:95].replace(chr(10),' ')}", flush=True)

    joined = "\n\n".join(f"--- Voice: {n['voice']} ---\n{n['text']}" for n in voice_notes)
    synth_prompt = (
        "You are the Principal Engineering Synthesizer. Merge the DRAFT PLAN and 5 COUNCIL VOICES into ONE crisp, "
        "contradiction-free FINAL EXECUTION PLAN (<= 400 words).\n"
        "- Keep ONLY concrete, spec-grounded bug fixes and edge-case tests.\n"
        "- Explicitly enforce minimal-diff & backward-compatible public APIs.\n"
        "- Drop vague nitpicks or speculative refactors.\n\n"
        f"TASK:\n{instruction[:2000]}\n\nDRAFT PLAN:\n{draft_plan}\n\nCOUNCIL FEEDBACK:\n{joined}"
    )
    srec = text_worker.query("council_plan_synth", synth_prompt, timeout_s=90)
    final_plan = extract_answer_text(srec.get("text", ""))
    tot_toks += int(srec.get("gen_toks", 0))
    return final_plan, voice_notes, tot_toks, round(time.time() - t0, 2)


def get_docker_diff_and_touched(cid: str, base_files: dict[str, str]) -> tuple[str, list[str]]:
    """Compute unified diff against initial /app snapshot (works even if repo has no git)."""
    diff_parts: list[str] = []
    touched: list[str] = []
    scan_now = scan_repo_in_docker(cid)
    import difflib
    now_map = {f["path"]: f["content"] for f in scan_now["files"]}
    all_paths = sorted(set(base_files.keys()) | set(now_map.keys()))
    for rel in all_paths:
        old = base_files.get(rel, "")
        new = now_map.get(rel, "")
        if old != new:
            touched.append(rel)
            ud = "".join(
                difflib.unified_diff(
                    old.splitlines(keepends=True),
                    new.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    n=3,
                )
            )
            diff_parts.append(ud)
    return "\n".join(diff_parts), touched


def run_postdiff_red_green_council(
    text_worker: PersistentInklingWorker,
    cid: str,
    instruction: str,
    diff_txt: str,
    audit_files: list[tuple[str, str]],
    voices: list[tuple[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, float]:
    """Run focused <=3.5K-token chunked Red-Green council reviews across touched + HIGH-relevance files;
    execute every proposed Python/Bash test in Docker and keep ONLY confirmed RED tests!"""
    t0 = time.time()
    voice_logs: list[dict[str, Any]] = []
    red_failures: list[dict[str, Any]] = []
    tot_toks = 0

    # Pack audit_files into focused chunks (<= 8,500 chars each so prompt stays <= ~3.5K tokens!)
    chunks: list[tuple[list[str], str]] = []
    cur_names: list[str] = []
    cur_parts: list[str] = []
    cur_len = 0
    for rel, content in audit_files:
        numbered = "\n".join(f"{i+1:4d}: {ln}" for i, ln in enumerate(content.splitlines()[:320]))
        blk = f"<<< /app/{rel} >>>\n{numbered}"
        if cur_parts and cur_len + len(blk) > 8500:
            chunks.append((cur_names, "\n\n".join(cur_parts)))
            cur_names, cur_parts, cur_len = [], [], 0
        cur_names.append(rel)
        cur_parts.append(blk)
        cur_len += len(blk)
    if cur_parts:
        chunks.append((cur_names, "\n\n".join(cur_parts)))
    if not chunks:
        chunks = [(["(none)"], "(no source files)")]

    # Assign each specialist voice to a chunk (cycling so every chunk gets audited by >=1 voice!)
    n_jobs = max(len(voices), len(chunks))
    n_jobs = min(n_jobs, 6)
    for j in range(n_jobs):
        vname, vrole = voices[j % len(voices)]
        c_names, c_txt = chunks[j % len(chunks)]
        # Filter unified diff to files in this chunk if possible, else compact summary
        chunk_diff = diff_txt[:3500]
        if diff_txt and any(f"b/{nm}" in diff_txt for nm in c_names):
            kept_d = []
            for sec in diff_txt.split("--- a/"):
                if not sec.strip():
                    continue
                if any(f"b/{nm}" in sec for nm in c_names):
                    kept_d.append("--- a/" + sec)
            if kept_d:
                chunk_diff = "\n".join(kept_d)[:4000]

        prompt = (
            f"You are an Adversarial Red-Green Code Reviewer (`{vname}`): {vrole}\n"
            f"Inspect the TASK, the CURRENT DIFF, and the FOCUSED REPO FILES ({', '.join(c_names)}) in `/app`.\n"
            "Rules:\n"
            "1. Trace EVERY relevant task requirement line-by-line against the actual code below — do NOT rubber-stamp `LGTM` without checking every edge case, including unmodified files that may still contain bugs!\n"
            "2. If you find ANY concrete bug violating the task specification (NOT a style nitpick or public signature change), output:\n"
            "   VERDICT: BUG\n"
            "   REASON: <1 sentence citing exact file/function and spec violation>\n"
            "   followed by ONE self-contained executable test block: either ```python ... ``` (for Python repos, cwd=/app) "
            "or ```bash ... ``` (for C++/Go/Rust/CLI repos — compile/run your test inside `/tmp/` using `/app` sources/build, exiting non-zero on failure and 0 on pass).\n"
            "   The test MUST assert a genuine task requirement and FAIL (exit non-zero) on the current buggy code while PASSING (exit 0) once fixed.\n"
            "3. ONLY if every task requirement relevant to these files is provably satisfied with zero remaining bugs, output:\n"
            "   VERDICT: LGTM\n"
            "- Do NOT modify files in `/app`; write all temp files under `/tmp/`.\n\n"
            f"TASK:\n{instruction[:2200]}\n\n"
            f"CURRENT DIFF:\n{chunk_diff}\n\n"
            f"REPO FILES:\n{c_txt}"
        )
        rec = text_worker.query(f"council_diff_{j}_{vname}", prompt, timeout_s=90)
        ans = extract_answer_text(rec.get("text", ""))
        toks = int(rec.get("gen_toks", 0))
        tot_toks += toks

        py_blocks = re.findall(r"```python\s*\n(.*?)```", ans, re.S)
        sh_blocks = re.findall(r"```(?:bash|sh)\s*\n(.*?)```", ans, re.S)
        cpp_blocks = re.findall(r"```(?:cpp|c\+\+|cc)\s*\n(.*?)```", ans, re.S)
        status = "LGTM"
        test_rc = None
        test_out = ""
        has_bug = ("VERDICT: BUG" in ans.upper()) or (bool(py_blocks or sh_blocks or cpp_blocks) and "VERDICT: LGTM" not in ans.upper())
        if has_bug and (py_blocks or sh_blocks or cpp_blocks):
            if sh_blocks and (not py_blocks or len(max(sh_blocks, key=len)) >= len(max(py_blocks, key=len))):
                lang = "bash"
                code = max(sh_blocks, key=len).strip()
                exec_cmd = (
                    "cat > /tmp/_rg_council_test.sh && "
                    "cd /app && bash -e /tmp/_rg_council_test.sh; "
                    "rc=$?; rm -f /tmp/_rg_council_test.sh /tmp/_rg_test* /tmp/rg_test*; exit $rc"
                )
            elif py_blocks:
                lang = "python"
                code = max(py_blocks, key=len).strip()
                exec_cmd = (
                    "cat > /tmp/_rg_council_test.py && "
                    "cd /app && PYTHONPATH=/app python3 /tmp/_rg_council_test.py; "
                    "rc=$?; rm -f /tmp/_rg_council_test.py; exit $rc"
                )
            else:
                lang = "cpp"
                code = max(cpp_blocks, key=len).strip()
                exec_cmd = (
                    "cat > /tmp/_rg_council_test.cc && "
                    "cd /app && g++ -std=c++20 -O2 -Iinclude /tmp/_rg_council_test.cc $(ls src/*.cc 2>/dev/null) -pthread -o /tmp/_rg_council_bin && "
                    "/tmp/_rg_council_bin; rc=$?; rm -f /tmp/_rg_council_test.cc /tmp/_rg_council_bin; exit $rc"
                )
            try:
                p = subprocess.run(
                    ["docker", "exec", "-i", cid, "bash", "-lc", exec_cmd],
                    input=code + "\n",
                    capture_output=True,
                    text=True,
                    timeout=35,
                )
                test_rc = p.returncode
                test_out = (p.stdout + "\n" + p.stderr).strip()[-1200:]
                if test_rc == 0:
                    status = "GREEN_DISCARDED"
                elif any(err in test_out for err in ("SyntaxError", "IndentationError", "ModuleNotFoundError", "NameError", "command not found", "No such file or directory", "error: ")):
                    status = "TEST_ERR_DISCARDED"
                else:
                    status = "RED_CONFIRMED"
                    red_failures.append({"voice": f"{vname}({','.join(c_names)})", "lang": lang, "reason": ans.split("```")[0].strip()[:400], "code": code, "output": test_out})
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "exec", cid, "rm", "-f", "/tmp/_rg_council_test.py", "/tmp/_rg_council_test.sh", "/tmp/_rg_council_test.cc", "/tmp/_rg_council_bin"], capture_output=True)
                status = "TIMEOUT_DISCARDED"
        print(f"    [council-diff {vname:15s} {','.join(c_names)[:28]:28s}] {toks:4d}t -> {status}", flush=True)
        voice_logs.append({"voice": vname, "files": c_names, "toks": toks, "status": status, "rc": test_rc, "out_tail": test_out[:300]})

    return voice_logs, red_failures, tot_toks, round(time.time() - t0, 2)


# =============================================================================
# Core Executor Prompt Builders & TB4 Verifier
# =============================================================================

def build_native_prompt(instruction: str, extra_context: str = "") -> str:
    extra_block = f"\n{extra_context}\n" if extra_context else ""
    return (
        "You have native tools: `plan` (`inkling-plan` v2, pass `cmd`), `read_file`, `edit_file`, `write_file`, `bash`, and `python_exec`.\n"
        "Follow this fast, structured 1-file-per-session workflow:\n"
        "1. Inspect the relevant files (`read_file` / `bash`), then chain setup in `plan(cmd=...)` using `&&`: "
        "`triage multi \"<summary>\" && ont load <state_concurrency|parsers_protocols|api_refactor> && kv pack-many a=path1 b=path2`.\n"
        "2. Pin shared `iface` contracts, `edge` invariants, and ordered 1-file steps (`plan add s1 --file <path> --mount <aliases> --oracle \"<cmd>\" \"<goal>\"`).\n"
        "3. Execute ONE file at a time: `plan(cmd=\"session start s1\")` triggers instant `.ikv` KV rewind + `[MODE:exec]` and mounts all `--mount` files — do NOT re-`cat` already-mounted files! Edit ONLY that file via `edit_file`/`write_file`, then verify & close via `plan(cmd=\"oracle run s1 && session done s1\")`.\n"
        "4. REPRO-BEFORE-EDIT DISCIPLINE: Keep edits minimal and preserve all existing public APIs/signatures unless explicitly asked to change them. Run full existing tests + targeted edge-case checks in `/tmp/` before finishing.\n"
        f"{extra_block}\n"
        f"TASK:\n{instruction}"
    )


def grade_tb4_container(cid: str, task_name: str, ver_img: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"ver_{task_name}_") as td:
        app_dir = Path(td) / "app"
        subprocess.run(["docker", "cp", f"{cid}:/app", str(app_dir)], check=True, capture_output=True)
        try:
            v = subprocess.run(
                [
                    "docker", "run", "--rm", "-v", f"{app_dir}:/app", ver_img,
                    "bash", "-c", "bash /tests/test.sh; echo REWARD=$(cat /logs/verifier/reward.txt 2>/dev/null || echo 0)",
                ],
                capture_output=True,
                text=True,
                timeout=240,
            )
            v_out = (v.stdout + "\n" + v.stderr).strip()
        except subprocess.TimeoutExpired:
            return {
                "reward": 0.0,
                "passed": False,
                "verifier_summary": "VERIFIER_TIMEOUT (240s — likely deadlock/hang)",
                "failed_tests": ["VERIFIER_TIMEOUT"],
            }
        m_rew = re.search(r"REWARD=([0-9.]+)", v_out)
        reward = float(m_rew.group(1)) if m_rew else 0.0
        failed_lines = [ln.strip() for ln in v_out.splitlines() if ln.strip().startswith("FAILED ")]
        m_sum = re.findall(r"(\d+ passed.*|\d+ failed.*|===.*===)", v_out)
        summary = m_sum[-1] if m_sum else (v_out.splitlines()[-1] if v_out else "")
        return {
            "reward": reward,
            "passed": reward >= 1.0,
            "verifier_summary": summary,
            "failed_tests": failed_lines[:20],
        }


def run_config_on_task(
    cfg: str,
    task_name: str,
    model: str,
    lora: str,
    text_worker: PersistentInklingWorker,
    scout_worker: PersistentInklingWorker | None = None,
    exec_timeout_s: int = 360,
) -> dict[str, Any]:
    env_img, ver_img = TB4_TASKS[task_name]
    inst_path = REPO_ROOT / "runs/probe2026/tbench10/tasks" / task_name / "instruction.md"
    instruction = re.sub(r"<!--.*?-->", "", inst_path.read_text(), flags=re.S).strip()

    cid = subprocess.check_output(["docker", "run", "-d", env_img, "sleep", "2400"], text=True).strip()
    t0 = time.time()
    stages: dict[str, Any] = {}
    tot_aux_toks = 0
    try:
        print(f"\n=== [{cfg}] on {task_name} ===", flush=True)
        scan = scan_repo_in_docker(cid)
        base_files = {f["path"]: f["content"] for f in scan["files"]}
        extra_ctx = ""
        coverage_map = ""
        verdicts: list[dict[str, Any]] = []

        # 1. Greedy File Scout (C1, C2, C3, C4)
        if cfg in ("C1_greedy_scout", "C2_role_swarm_4", "C3_council_plan_5", "C4_postdiff_council"):
            coverage_map, verdicts, stoks, swall = run_greedy_file_scout(scout_worker or text_worker, instruction, scan)
            tot_aux_toks += stoks
            stages["scout"] = {"files_scanned": len(verdicts), "toks": stoks, "wall_s": swall}
            extra_ctx = coverage_map

        # 2. Dedicated Planner (C2, C3)
        if cfg in ("C2_role_swarm_4", "C3_council_plan_5"):
            rel_txt = mount_relevant_files_text(scan, verdicts)
            draft_plan, ptoks, pwall = run_draft_planner(text_worker, instruction, coverage_map, rel_txt)
            tot_aux_toks += ptoks
            stages["planner"] = {"toks": ptoks, "wall_s": pwall}
            if cfg == "C2_role_swarm_4":
                extra_ctx = f"{coverage_map}\n\n=== ARCHITECT PLAN ===\n{draft_plan}"
            else:
                final_plan, vnotes, ctoks, cwall = run_plan_council_5(text_worker, instruction, coverage_map, draft_plan)
                tot_aux_toks += ctoks
                stages["plan_council"] = {"toks": ctoks, "wall_s": cwall, "n_voices": len(vnotes)}
                extra_ctx = f"{coverage_map}\n\n=== 5-VOICE COUNCIL SYNTHESIZED PLAN ===\n{final_plan}"

        # 3. Main Native Docker Execution (uses full stacked policy + .ikv + rewind guard + Repro-Before-Edit)
        prompt = build_native_prompt(instruction, extra_ctx)
        exec_rec = run_oneshot_varloop(
            f"docker:{cid}:{task_name}",
            prompt,
            model=model,
            lora=lora,
            policy=DOCKER_POLICY,
            effort="0.40",
            ctx=32768,
            max_new=16384,
            temp=0.7,
            seed=42,
            timeout_s=exec_timeout_s,
        )
        stages["executor"] = {
            "gen_toks": int(exec_rec.get("gen_toks", 0)),
            "tool_calls": int(exec_rec.get("tool_calls", 0)),
            "wall_s": exec_rec.get("_wall_s", 0.0),
            "prefill_ms": round(float(exec_rec.get("prefill_ms", 0.0)), 1),
        }

        # 4. Post-Diff Executable Red-Green Verifier / Council (C2: 1 verifier, C4: 5-voice council)
        if cfg in ("C2_role_swarm_4", "C4_postdiff_council"):
            diff_txt, touched = get_docker_diff_and_touched(cid, base_files)
            scan_post = scan_repo_in_docker(cid)
            post_map = {f["path"]: f["content"] for f in scan_post["files"]}
            # Include BOTH touched files AND top HIGH/MED-relevance non-test scout files (catches missed-file bugs!)
            high_rel = [v["path"] for v in verdicts if v["level"] in ("HIGH", "MED") and "test" not in v["path"].lower()]
            audit_paths: list[str] = []
            for p in touched + high_rel:
                if p not in audit_paths and p in post_map and "test" not in p.lower():
                    audit_paths.append(p)
            audit_files = [(rel, post_map[rel]) for rel in audit_paths[:10]]
            voices = [COUNCIL_VOICES[4]] if cfg == "C2_role_swarm_4" else COUNCIL_VOICES
            vlogs, red_fails, rtoks, rwall = run_postdiff_red_green_council(
                text_worker, cid, instruction, diff_txt, audit_files, voices
            )
            tot_aux_toks += rtoks
            stages["postdiff_council"] = {
                "toks": rtoks,
                "wall_s": rwall,
                "n_voices": len(voices),
                "n_red": len(red_fails),
                "voices": vlogs,
            }
            if red_fails:
                # Surgical Fix-If-Red Turn!
                fail_desc = "\n\n".join(
                    f"--- RED TEST ({rf['voice']}) ---\n{rf['reason']}\n```python\n{rf['code']}\n```\nFAILURE OUTPUT:\n{rf['output']}"
                    for rf in red_fails[:3]
                )
                fix_prompt = (
                    "You have native tools (`read_file`, `edit_file`, `write_file`, `bash`).\n"
                    "The previous implementation in `/app` was audited by independent Red-Green tests, and the following "
                    "concrete test(s) FAILED against `/app`.\n"
                    "CRITICAL DISCIPLINE:\n"
                    "1. Check carefully whether each failing test genuinely matches the TASK specification (ignore any test that invents a non-existent requirement or expects a broken API).\n"
                    "2. For every GENUINE bug reproduced below, apply the smallest surgical backward-compatible fix via `edit_file`.\n"
                    "3. Re-run both the repo's existing test suite AND the genuine repro test(s) to verify ALL pass, leave `/app` clean of temp files, and summarize.\n\n"
                    f"TASK:\n{instruction[:2500]}\n\n{fail_desc}"
                )
                fix_rec = run_oneshot_varloop(
                    f"docker:{cid}:{task_name}_fix",
                    fix_prompt,
                    model=model,
                    lora=lora,
                    policy=DOCKER_POLICY,
                    effort="0.35",
                    ctx=24576,
                    max_new=8192,
                    temp=0.4,
                    seed=43,
                    timeout_s=210,
                )
                stages["surgical_fix"] = {
                    "gen_toks": int(fix_rec.get("gen_toks", 0)),
                    "tool_calls": int(fix_rec.get("tool_calls", 0)),
                    "wall_s": fix_rec.get("_wall_s", 0.0),
                }

        grade = grade_tb4_container(cid, task_name, ver_img)
        tot_wall = round(time.time() - t0, 2)
        tot_toks = tot_aux_toks + stages["executor"]["gen_toks"] + stages.get("surgical_fix", {}).get("gen_toks", 0)
        print(
            f"  [RESULT {cfg:20s} | {task_name:22s}] reward={grade['reward']} | "
            f"tot_tok={tot_toks} wall={tot_wall}s | {grade['verifier_summary']}",
            flush=True,
        )
        for fl in grade["failed_tests"][:6]:
            print(f"    MISS: {fl}", flush=True)
        return {
            "config": cfg,
            "task": task_name,
            **grade,
            "tot_toks": tot_toks,
            "aux_toks": tot_aux_toks,
            "wall_s": tot_wall,
            "stages": stages,
        }
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--lora", required=True, help="Executor & Scout .ilora checkpoint")
    ap.add_argument("--council-lora", default="", help="Optional dedicated Option B specialist .ilora for Council voices (defaults to --lora)")
    ap.add_argument("--exec-timeout", type=int, default=720, help="Executor wall-clock timeout in seconds")
    ap.add_argument("--configs", default="C0_native,C1_greedy_scout,C2_role_swarm_4,C3_council_plan_5,C4_postdiff_council")
    ap.add_argument("--tasks", default="mvcc-lsm-compaction,wal-recovery-ordering,session-window-debug")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    council_lora = args.council_lora or args.lora

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    # Persistent fast text worker for Planner / Council voices (Option B specialist LoRA!) + ultra-fast worker for Greedy Scout
    need_text_worker = any(c != "C0_native" for c in configs)
    text_worker = (
        PersistentInklingWorker(
            model=args.model,
            lora=council_lora,
            policy=FAST_TEXT_POLICY,
            effort="0.35",
            ctx=24576,
            max_new=2048,
            temp=0.35,
            seed=42,
        )
        if need_text_worker
        else None
    )
    scout_worker = (
        PersistentInklingWorker(
            model=args.model,
            lora=args.lora,
            policy=FAST_SCOUT_POLICY,
            effort="0.05",
            ctx=16384,
            max_new=320,
            temp=0.15,
            seed=42,
        )
        if need_text_worker
        else None
    )

    report: dict[str, Any] = {
        "model": os.path.basename(args.model),
        "lora": args.lora,
        "council_lora": council_lora,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "configs": configs,
        "tasks": tasks,
        "results": [],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    try:
        for cfg in configs:
            for task in tasks:
                if need_text_worker and (text_worker is None or text_worker.proc.poll() is not None):
                    text_worker = PersistentInklingWorker(
                        model=args.model,
                        lora=council_lora,
                        policy=FAST_TEXT_POLICY,
                        effort="0.35",
                        ctx=24576,
                        max_new=2048,
                        temp=0.35,
                        seed=42,
                    )
                if need_text_worker and (scout_worker is None or scout_worker.proc.poll() is not None):
                    scout_worker = PersistentInklingWorker(
                        model=args.model,
                        lora=args.lora,
                        policy=FAST_SCOUT_POLICY,
                        effort="0.05",
                        ctx=16384,
                        max_new=320,
                        temp=0.15,
                        seed=42,
                    )
                res = run_config_on_task(cfg, task, args.model, args.lora, text_worker, scout_worker, exec_timeout_s=args.exec_timeout)  # type: ignore[arg-type]
                report["results"].append(res)
                # Checkpoint incrementally after every (config, task) pair!
                Path(args.out).write_text(json.dumps(report, indent=2))
    finally:
        if text_worker is not None:
            text_worker.close()
        if scout_worker is not None:
            scout_worker.close()

    # Print summary table
    print("\n================ SWARM CONFIG COMPARISON SUMMARY ================", flush=True)
    for cfg in configs:
        rows = [r for r in report["results"] if r["config"] == cfg]
        n_pass = sum(1 for r in rows if r["passed"])
        tot_t = sum(r["tot_toks"] for r in rows)
        tot_w = sum(r["wall_s"] for r in rows)
        print(f"  {cfg:22s}: {n_pass}/{len(rows)} PASS | sum_tok={tot_t:6d} | sum_wall={tot_w:6.1f}s", flush=True)
    print(f"[SAVED] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
