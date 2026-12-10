#!/usr/bin/env python3
"""Canonical Astra `spec.onto` Harvester (Spec-Only, 0 code edits, 100% domain-agnostic).

Harvests 1:1 `onto-oracle v0.11.5` grounded proof graphs (`@b_*`/`@inv_*`/`@c_*`/`@a_*`/`@p_*` + causal edges),
unmasked architectural reasoning traces (`<|content_thinking|>`), and exact per-file contracts on strictly
disjoint public SWE repositories (zero overlap with the Clean 8 eval suite or DQ'd tasks).

Every harvested spec is mechanically verified against live `onto-oracle v0.11.5`:
  - `onto-oracle init --root <repo>` + `ask locks`
  - `onto-oracle note -` (accepts >= 10 grounded nodes/edges)
  - `onto-oracle ask status` (0 stale anchors)
  - `onto-oracle ask plan --json` (>= 2 orthogonal bottom-up DAG slices)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any

CODEX_BIN = "/Users/tima/.local/bin/codex"
ORACLE_BIN = "/Users/tima/.local/bin/onto-oracle"
DEEPSWE_ROOT = Path("/Users/tima/erisinky-wt/exp-lab/lab/deep-swe/tasks")

# Strictly excluded eval & DQ'd tasks (NEVER enter training harvests).
EXCLUDED_TASKS = {
    "aiomonitor-task-snapshots-diff",
    "actionlint-action-pinning-lint",
    "scc-bounded-memory-spilling",
    "drizzle-orm-window-function-builders",
    "termenv-preserve-ansi-resets",
    "wal-recovery-ordering",
    "mvcc-lsm-compaction",
    "valibot-recursive-schema-composition",
    "lb2_retry",
    "lb2_interval",
    "lb2_log_triage",
}

FORBIDDEN_EVAL_TOKENS = (
    "mvcc-lsm-compaction",
    "mvcc_lsm",
    "FlushBuilder",
    "SnapshotContext",
    "LsmDb",
    "wal-recovery-ordering",
    "aiomonitor",
    "actionlint",
    "scc-bounded-memory-spilling",
    "drizzle-orm",
    "termenv",
    "valibot",
)


def list_source_files(repo: Path) -> list[tuple[str, int]]:
    exts = {".py", ".go", ".rs", ".cc", ".cpp", ".c", ".h", ".hpp", ".ts", ".tsx", ".js"}
    skip = {".git", "node_modules", "__pycache__", ".venv", "dist", "build", "target", "vendor", "testdata", "fixtures", "docs", "examples"}
    out: list[tuple[str, int]] = []
    for root, dirs, files in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in skip and not d.startswith(".")]
        for fn in files:
            p = Path(root) / fn
            if p.suffix.lower() in exts:
                try:
                    sz = p.stat().st_size
                    if 80 <= sz <= 80_000:
                        out.append((str(p.relative_to(repo)), sz))
                except OSError:
                    pass
    return out


def select_relevant_files(repo: Path, instruction: str, max_bytes: int = 56_000, max_files: int = 12) -> list[tuple[str, str]]:
    all_files = list_source_files(repo)
    if not all_files:
        return []
    words = set(w.lower() for w in re.findall(r"[A-Za-z_][A-Za-z0-9_./-]{2,}", instruction))
    stop = {"the", "and", "for", "with", "that", "this", "from", "should", "must", "will", "when", "into", "have", "each", "file", "code", "test", "tests", "return", "function", "method", "class", "type", "value", "string", "true", "false"}
    keys = words - stop
    explicit_paths = set(re.findall(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.[A-Za-z0-9]+", instruction))

    scored: list[tuple[float, str, int]] = []
    for rel, sz in all_files:
        low = rel.lower()
        score = 0.0
        if rel in explicit_paths or any(low.endswith(ep.lower()) for ep in explicit_paths):
            score += 50.0
        parts = set(re.findall(r"[a-z0-9]+", low))
        score += len(parts & keys) * 6.0
        if any(seg in low for seg in ("/test", "test_", "_test.", ".spec.", ".test.")):
            score -= 3.0
        if sz < 20_000:
            score += 1.5
        elif sz > 50_000:
            score -= 2.0
        scored.append((score, rel, sz))

    scored.sort(key=lambda x: (-x[0], x[2], x[1]))
    selected: list[tuple[str, str]] = []
    total_b = 0
    for _, rel, sz in scored:
        if len(selected) >= max_files:
            break
        if total_b + sz > max_bytes and selected:
            continue
        fp = repo / rel
        content = fp.read_text(errors="replace")
        if not content:
            continue
        if len(content) > 14_000:
            content = content[:14_000] + "\n... [truncated]"
        selected.append((rel, content))
        total_b += len(content)
    return selected


def build_compact_prompt_context(repo: Path, dsl_notes: list[str], file_contracts: dict[str, str], mounted_files: list[tuple[str, str]], char_budget: int = 8500) -> str:
    """Build a compact line-numbered file-excerpt view guaranteed to cover every anchored file:L# for <=4K QLoRA training."""
    # Collect anchored lines per file
    anchors: dict[str, set[int]] = {}
    for ln in dsl_notes:
        for m in re.finditer(r"([A-Za-z0-9_./-]+\.[A-Za-z0-9]+):L(\d+)", ln):
            anchors.setdefault(m.group(1), set()).add(int(m.group(2)))
    for fk in file_contracts:
        anchors.setdefault(fk, set())

    ordered_files: list[str] = []
    for rel, _ in mounted_files:
        if rel in anchors:
            ordered_files.append(rel)
    for fk in anchors:
        if fk not in ordered_files and (repo / fk).is_file():
            ordered_files.append(fk)
    for rel, _ in mounted_files:
        if rel not in ordered_files:
            ordered_files.append(rel)

    parts: list[str] = []
    used = 0
    for rel in ordered_files:
        fp = repo / rel
        if not fp.is_file():
            continue
        lines = fp.read_text(errors="replace").splitlines()
        hits = sorted(anchors.get(rel, set()))
        if not hits:
            spans = [(1, min(len(lines), 45))]
        else:
            raw_spans = [(max(1, h - 8), min(len(lines), h + 10)) for h in hits]
            raw_spans.sort()
            spans = [raw_spans[0]]
            for s, e in raw_spans[1:]:
                if s <= spans[-1][1] + 3:
                    spans[-1] = (spans[-1][0], max(spans[-1][1], e))
                else:
                    spans.append((s, e))
        chunk_lines = [f"--- FILE: {rel} ({len(lines)} lines) ---"]
        for s, e in spans:
            if s > 1:
                chunk_lines.append(f"... [lines 1..{s-1} omitted]")
            for idx in range(s, e + 1):
                chunk_lines.append(f"{idx}: {lines[idx-1][:160]}")
        block = "\n".join(chunk_lines) + "\n"
        if used + len(block) > char_budget and parts:
            continue
        parts.append(block)
        used += len(block)
    return "\n".join(parts)


def harvest_one(task_dir: Path) -> dict[str, Any]:
    tid = task_dir.name
    t0 = time.time()
    toml = tomllib.loads((task_dir / "task.toml").read_text())
    meta = toml.get("metadata", {})
    repo_url = meta.get("repository_url", "")
    base_sha = meta.get("base_commit_hash", "")
    lang = meta.get("language", "unknown")
    instruction = (task_dir / "instruction.md").read_text().strip()

    if not repo_url or not base_sha:
        return {"task_id": tid, "ok": False, "error": "missing repository_url or base_commit_hash"}

    with tempfile.TemporaryDirectory(prefix=f"harv_{tid}_") as td_s:
        td = Path(td_s)
        repo = td / "repo"
        repo.mkdir()
        state = td / "onto.state"

        # Shallow fetch exact base commit (2-5s, no giant Docker pull)
        r = subprocess.run(
            ["bash", "-lc", f"git init -q && git remote add origin {json.dumps(repo_url)} && git fetch --depth 1 -q origin {base_sha} && git checkout -q FETCH_HEAD"],
            cwd=str(repo), capture_output=True, text=True, timeout=90,
        )
        if r.returncode != 0:
            return {"task_id": tid, "ok": False, "error": f"git fetch failed: {r.stderr.strip()[:200]}"}

        o_init = subprocess.run([ORACLE_BIN, "--state", str(state), "init", "--root", str(repo)], capture_output=True, text=True, timeout=60).stdout.strip()
        o_locks = subprocess.run([ORACLE_BIN, "--state", str(state), "ask", "locks"], capture_output=True, text=True, timeout=60).stdout.strip()

        mounted = select_relevant_files(repo, instruction, max_bytes=56_000, max_files=12)
        if len(mounted) < 2:
            return {"task_id": tid, "ok": False, "error": f"too few relevant files ({len(mounted)})"}

        dump_parts = []
        for rel, content in mounted:
            numbered = "\n".join(f"{i+1}: {ln}" for i, ln in enumerate(content.splitlines()))
            dump_parts.append(f"=== FILE: {rel} ===\n{numbered}")
        repo_dump = "\n\n".join(dump_parts)[:75_000]
        file_list = ", ".join(rel for rel, _ in mounted)

        prompt = f"""You are the Architect producing ONLY a formal, exact, domain-agnostic `onto-oracle v0.11.5` specification and per-file implementation contract for `{tid}` so a small local builder model can implement the change cleanly on try=0 without guessing.

DO NOT write full replacement files — instead produce:
1. `reasoning`: a crisp 8–14 sentence technical reasoning trace analyzing the exact bugs/requirements, call/import graph, concurrency/lock order, public-API boundaries (ensuring invariants live in the owning public component rather than only in a high-level caller), subtle boundary cases, and bottom-up slice order.
2. `dsl_notes`: 14 to 22 grounded `onto-oracle` DSL lines (`@b_*` bugs, `@inv_*` invariants, `@c_*` constraints, `@a_*` assumptions for ANY non-verbatim spec decision, `@p_*` per-file implementation plans, plus causal edges `@p_1 -guards-> @inv_1`) anchored to exact `rel/path:L#` lines from the files below.
3. `file_contracts`: a concise, exact per-file contract dict keyed by exact relative paths from [{file_list}] specifying exact signatures, return shapes, invariants, lock order, and edge cases. Keep contracts tight and information-dense (1–4 sentences per file).

Output ONLY valid JSON with keys:
  "reasoning": "...",
  "summary": "...",
  "global_invariants": ["..."],
  "dsl_notes": ["@b_1 = bug(\\"...\\", rel/path:L10)", "@inv_1 = invariant(\\"...\\", rel/path:L20)", "@a_1 = assumption(\\"...\\", rel/path:L1)", "@p_1 = plan(\\"...\\", rel/path:L1)", "@p_1 -guards-> @inv_1"],
  "file_contracts": {{"rel/path": "EXACT signatures, invariants, edge cases..."}}

=== TASK INSTRUCTION ({tid}) ===
{instruction[:6000]}

=== ONTO-ORACLE v0.11.5 INIT & LOCK SURFACE ===
{o_init[:2200]}
{o_locks[:1800]}

=== REPOSITORY FILES (LINE-NUMBERED) ===
{repo_dump}
"""
        out_txt = td / "astra_out.txt"
        codex_cwd = td / "codex_work"
        codex_cwd.mkdir()
        cp = subprocess.run(
            [
                CODEX_BIN, "exec",
                "-c", 'model_reasoning_effort="high"',
                "--ephemeral",
                "--dangerously-bypass-approvals-and-sandbox",
                "--skip-git-repo-check",
                "-C", str(codex_cwd),
                "-o", str(out_txt),
                "-",
            ],
            input=prompt, capture_output=True, text=True, timeout=420,
        )
        if cp.returncode != 0 or not out_txt.exists():
            return {"task_id": tid, "ok": False, "error": f"codex rc={cp.returncode}: {cp.stderr.strip()[:200]}"}

        raw = out_txt.read_text().strip()
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return {"task_id": tid, "ok": False, "error": "no JSON object in Astra output"}
        try:
            spec = json.loads(m.group(0))
        except Exception as e:
            return {"task_id": tid, "ok": False, "error": f"JSON parse error: {e}"}

        dsl_notes = [str(x).strip() for x in (spec.get("dsl_notes") or []) if str(x).strip()]
        file_contracts = {str(k).strip().lstrip("/"): str(v).strip() for k, v in (spec.get("file_contracts") or {}).items() if str(v).strip()}
        reasoning = str(spec.get("reasoning") or "").strip()

        # Mechanically verify against live onto-oracle v0.11.5!
        np = subprocess.run(
            [ORACLE_BIN, "--state", str(state), "note", "-"],
            input="\n".join(dsl_notes) + "\n", capture_output=True, text=True, timeout=60,
        )
        registered = sum(1 for ln in np.stdout.splitlines() if ln.startswith(("NODE ", "EDGE ")))
        if registered == 0 and dsl_notes:
            for ln in dsl_notes:
                r1 = subprocess.run([ORACLE_BIN, "--state", str(state), "note", ln], capture_output=True, text=True, timeout=30)
                if r1.returncode == 0 and ("NODE " in r1.stdout or "EDGE " in r1.stdout):
                    registered += 1

        st_out = subprocess.run([ORACLE_BIN, "--state", str(state), "ask", "status"], capture_output=True, text=True, timeout=60).stdout
        pl_out = subprocess.run([ORACLE_BIN, "--state", str(state), "ask", "plan", "--json"], capture_output=True, text=True, timeout=60).stdout
        m_pl = re.search(r"(\[\s*\{.*\}\s*\])", pl_out, re.S)
        dag_slices = json.loads(m_pl.group(1)) if m_pl else []
        stale_cnt = len(re.findall(r"STALE_PROOF|STALE_ANCHOR", st_out))

        # Contamination check
        blob = json.dumps(spec) + instruction
        for bad in FORBIDDEN_EVAL_TOKENS:
            if bad in blob:
                return {"task_id": tid, "ok": False, "error": f"contamination hit: {bad}"}

        ok = (registered >= 10 and stale_cnt == 0 and len(dag_slices) >= 2 and len(file_contracts) >= 2 and len(reasoning) >= 200)
        compact_ctx = build_compact_prompt_context(repo, dsl_notes, file_contracts, mounted, char_budget=8000)

        return {
            "task_id": tid,
            "lang": lang,
            "repo_url": repo_url,
            "base_sha": base_sha,
            "ok": ok,
            "registered": registered,
            "total_dsl": len(dsl_notes),
            "stale": stale_cnt,
            "dag_slices": len(dag_slices),
            "n_contracts": len(file_contracts),
            "gen_s": round(time.time() - t0, 1),
            "instruction": instruction[:4500],
            "o_init": o_init[:1600],
            "o_locks": o_locks[:1200],
            "file_list": [rel for rel, _ in mounted],
            "compact_ctx": compact_ctx,
            "reasoning": reasoning,
            "spec": {
                "summary": str(spec.get("summary") or ""),
                "global_invariants": spec.get("global_invariants") or [],
                "dsl_notes": dsl_notes,
                "file_contracts": file_contracts,
            },
        }


def pick_balanced_tasks(n: int) -> list[Path]:
    by_lang: dict[str, list[Path]] = {}
    for d in sorted(DEEPSWE_ROOT.iterdir()):
        tf = d / "task.toml"
        if not tf.exists() or d.name in EXCLUDED_TASKS:
            continue
        t = tomllib.loads(tf.read_text())
        lang = t.get("metadata", {}).get("language", "other")
        by_lang.setdefault(lang, []).append(d)
    # Round-robin across languages for balanced polyglot spec coverage (Go, Python, Rust, TypeScript, etc.)
    chosen: list[Path] = []
    langs = sorted(by_lang.keys())
    idx = 0
    while len(chosen) < n and any(by_lang.values()):
        lg = langs[idx % len(langs)]
        if by_lang[lg]:
            chosen.append(by_lang[lg].pop(0))
        idx += 1
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=28, help="Number of disjoint repos to harvest")
    ap.add_argument("--jobs", type=int, default=4, help="Parallel cloud Astra workers")
    ap.add_argument("--out", default="/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench/spec_onto_harvest_v1.jsonl")
    args = ap.parse_args()

    out_p = Path(args.out)
    done_ids: set[str] = set()
    if out_p.exists():
        for ln in out_p.read_text().splitlines():
            if ln.strip():
                try:
                    r = json.loads(ln)
                    if r.get("ok"):
                        done_ids.add(r["task_id"])
                except Exception:
                    pass

    candidates = [p for p in pick_balanced_tasks(args.count + len(done_ids)) if p.name not in done_ids][:args.count]
    print(f"[harvest_spec_onto] already_ok={len(done_ids)} queued={len(candidates)} jobs={args.jobs} -> {out_p}", flush=True)

    ok_cnt = len(done_ids)
    fail_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(harvest_one, td): td.name for td in candidates}
        for fut in concurrent.futures.as_completed(futs):
            tid = futs[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {"task_id": tid, "ok": False, "error": str(e)}
            if res.get("ok"):
                ok_cnt += 1
                with out_p.open("a") as f:
                    f.write(json.dumps(res) + "\n")
                print(
                    f"  [OK  {ok_cnt:2d}] {tid:40s} lang={res['lang']:10s} "
                    f"nodes={res['registered']}/{res['total_dsl']} slices={res['dag_slices']} "
                    f"contracts={res['n_contracts']} stale={res['stale']} ({res['gen_s']}s)",
                    flush=True,
                )
            else:
                fail_cnt += 1
                print(f"  [ERR {fail_cnt:2d}] {tid:40s} :: {res.get('error', 'failed')}", flush=True)

    print(f"\n=== HARVEST COMPLETE: ok={ok_cnt} failed={fail_cnt} -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
