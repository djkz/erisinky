#!/usr/bin/env python3
"""Prepare true-4L KL-SFT + GRPO datasets for:
  1. `varloop_sheriff_4l.ilora` (T0..T3 1L/4L Auto-Scale Router + Cold KV-Collapsing Diff Reviewer)
  2. `varloop_calm_builder_4l.ilora` (Calm [MODE:exec] Builder + Phase-2 [SHERIFF LEDGER] Surgical Fixer)

100% ZERO BENCHMARK CONTAMINATION:
  - Uses ONLY `runs/sheriff_v1/datasets/sheriff_train.json` (256 disjoint synthetic items)
    + synthetic Python/C++ repos from `collect_round4a_rollouts.py` / `collect_round4b_rollouts.py`
    / `collect_council_specialist_grpo.py`.
  - Zero overlap with all 10 TB4.1 tasks or held-out DeepSWE (`termenv`, `aiomonitor`, `valibot`).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop")
sys.path.insert(0, str(REPO_ROOT / "tools/varloop"))

from collect_round4a_rollouts import build_synthetic_repos  # type: ignore
from collect_round4b_rollouts import build_extra_r4b_repos  # type: ignore
from collect_council_specialist_grpo import (  # type: ignore
    build_extra_cpp_synthetic_repo,
    build_variants,
    make_unified_diff,
)

TRAIN_JSON = REPO_ROOT / "runs/sheriff_v1/datasets/sheriff_train.json"
VAL_JSON = REPO_ROOT / "runs/sheriff_v1/datasets/sheriff_val.json"

FORBIDDEN_SUBSTRS = (
    "mvcc-lsm-compaction",
    "session-window-debug",
    "html-js-filter",
    "risk-scorer-replay",
    "vf2-speedup-networkx",
    "interleaved-vigenere",
    "rs-archive-clone",
    "wal-recovery-ordering",
    "bun-sourcemap-leak",
    "data-anonymization",
    "termenv-preserve-ansi",
    "aiomonitor-task-snapshots",
    "valibot-to-json-schema",
)

TIER_TO_LOOPS = {"T0": 1, "T1": 4, "T2": 4, "T3": 4}
TIER_TO_MODE = {"T0": "chat", "T1": "deep", "T2": "exec", "T3": "exec"}

ROUTER_SYS = (
    "You are Meta-Sheriff, an adaptive compute router for a 4L Variable-Loop engine that automatically scales down on easy tasks.\n"
    "Output ONLY one compact JSON object on a single line:\n"
    '{"tier":"T0|T1|T2|T3","loops":1|4,"mode":"chat|deep|exec","oracle_lenses":[...],"reason":"<=12 words"}\n'
    "Tiers:\n"
    "- T0 (loops=1, mode=chat): trivial chat, factual Q&A, syntax lookup, short rewrite (0 spawns, ~185 t/s).\n"
    "- T1 (loops=4, mode=deep): math proof, Olympiad, single-file algorithm/puzzle (1 dyn_think thread + optional cold check).\n"
    "- T2 (loops=4, mode=exec): focused 1-3 file SWE bugfix or feature (Calm Builder + swe_oracle + 1 Cold Sheriff sign-off).\n"
    "- T3 (loops=4, mode=exec): complex multi-file SWE with concurrency/protocol/security/perf/parser risks (Full Sheriff + Oracle lenses).\n"
    "Allowed oracle_lenses: coverage, mutation, concurrency, wire_cli, security, perf, differential."
)

SHERIFF_REVIEW_SYS = (
    "You are the Cold Adversarial Sheriff reviewing ONLY the diff and mechanical oracle evidence (zero sunk-cost bias).\n"
    "Your output will be collapsed via <1ms Zero-RoPE KV rewind into a compact <=140-word [SHERIFF LEDGER].\n"
    "Rules:\n"
    "- If the diff is genuinely correct, complete, and has NO real spec/concurrency/boundary bugs, output ONLY:\n"
    "  STATUS: GREEN\n"
    "  LEDGER: <1 short sentence confirming what was verified clean>.\n"
    "- If there is a REAL concrete bug (contract mismatch, off-by-one, race/ordering bug, missing route/edge case), output ONLY (<=140 words):\n"
    "  STATUS: RED\n"
    "  LEDGER: <1-sentence root-cause summary>\n"
    "  1. <file:line concrete bug & exact minimal fix>\n"
    "Do NOT invent speculative bugs or nitpick style on clean diffs."
)

TOOL_DECLARE_SWE_PI = (
    '<|message_system|>tool_declare<|content_xml|>['
    '{"description":"Read a file (or 1-indexed line range) inside the task container (/app) with line numbers.","name":"read_file","parameters":{"properties":{"end_line":{"description":"Optional 1-indexed inclusive end line","type":"integer"},"path":{"description":"Path relative to /app or absolute path inside container","type":"string"},"start_line":{"description":"Optional 1-indexed start line","type":"integer"}},"required":["path"],"type":"object"},"type":"function"},'
    '{"description":"Edit an existing file inside /app by replacing an exact contiguous substring `old_text` with `new_text`. Zero shell-escaping bugs.","name":"edit_file","parameters":{"properties":{"new_text":{"description":"Replacement text","type":"string"},"old_text":{"description":"Exact existing text to replace (must match uniquely)","type":"string"},"path":{"description":"Path relative to /app or absolute path inside container","type":"string"}},"required":["path","old_text","new_text"],"type":"object"},"type":"function"},'
    '{"description":"Write or overwrite an entire file inside /app atomically (creates parent dirs). Zero shell-escaping bugs.","name":"write_file","parameters":{"properties":{"content":{"description":"Complete file content to write","type":"string"},"path":{"description":"Path relative to /app or absolute path inside container","type":"string"}},"required":["path","content"],"type":"object"},"type":"function"},'
    '{"description":"Execute a bash command inside the isolated Linux task container (/app) and return exit code, stdout, and stderr. Use this for grep/find, builds, tests, and git commit.","name":"bash","parameters":{"properties":{"command":{"description":"Bash command string to execute inside the container","type":"string"}},"required":["command"],"type":"object"},"type":"function"}'
    ']<|end_message|>'
)


def make_prompt_full(user_text: str, effort: str = "0.15", tool_hdr: str = "") -> str:
    return (
        f"{tool_hdr}"
        f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
        f"<|message_user|><|content_text|>{user_text}<|end_message|>"
    )


def make_completion(think: str, answer: str) -> str:
    return (
        f"<|message_model|><|content_thinking|>{think}"
        f"<|content_text|>{answer}<|end_message|>"
    )


def format_router_prompt(item: dict[str, Any]) -> str:
    return (
        f"{ROUTER_SYS}\n\n"
        f"has_workspace={str(bool(item.get('has_workspace'))).lower()}\n"
        f"USER REQUEST:\n{item['prompt']}"
    )


def format_review_prompt(item: dict[str, Any]) -> str:
    prev = (item.get("prev_ledger") or "").strip() or "(none yet)"
    conv = (item.get("repo_conventions") or "").strip()
    conv_blk = f"\nREPO CONVENTIONS:\n{conv}\n" if conv else ""
    ora = (item.get("oracle_report") or "").strip() or "ORACLE: CLEAN"
    return (
        f"{SHERIFF_REVIEW_SYS}\n\n"
        f"[COLD SHERIFF REVIEW]\n"
        f"Prior collapsed ledger: {prev}\n"
        f"TASK SPEC:\n{item['instruction']}{conv_blk}\n"
        f"MECHANICAL ORACLE:\n{ora}\n\n"
        f"CURRENT DIFF:\n```diff\n{item['diff'][:4500]}\n```"
    )


def normalize_ledger_gold(gold_ledger: str, gold_status: str) -> str:
    lines = [ln.strip() for ln in gold_ledger.strip().splitlines() if ln.strip()]
    out = [f"STATUS: {gold_status}"]
    ledger_line = ""
    bullets: list[str] = []
    for ln in lines:
        up = ln.upper()
        if up.startswith("STATUS:"):
            continue
        if up.startswith("LEDGER:") or up.startswith("CHECKED:"):
            txt = ln.split(":", 1)[1].strip()
            if not ledger_line:
                ledger_line = txt
            else:
                ledger_line = f"{ledger_line}; {txt}"
        elif re.match(r"^\d+\.\s*", ln):
            bullets.append(ln)
        elif not ledger_line:
            ledger_line = ln
        else:
            bullets.append(ln)
    if not ledger_line:
        ledger_line = "Diff verified clean against task spec and oracle." if gold_status == "GREEN" else "Concrete spec/edge bug found in diff."
    out.append(f"LEDGER: {ledger_line}")
    if gold_status == "RED":
        for i, b in enumerate(bullets[:3], 1):
            b_clean = re.sub(r"^\d+\.\s*", "", b)
            out.append(f"{i}. {b_clean}")
    text = "\n".join(out)
    words = text.split()
    if len(words) > 135:
        text = " ".join(words[:135])
    return text


def build_sheriff_4l_sft() -> list[dict[str, Any]]:
    raw = json.loads(TRAIN_JSON.read_text(encoding="utf-8"))["items"]
    rows: list[dict[str, Any]] = []

    for it in raw:
        if it["kind"] == "route":
            tier = it["gold_tier"]
            lenses = it.get("gold_lenses", [])
            parsed = json.loads(it["gold_json"])
            gold_obj = {
                "tier": tier,
                "loops": TIER_TO_LOOPS[tier],
                "mode": TIER_TO_MODE[tier],
                "oracle_lenses": lenses,
                "reason": parsed.get("reason", "Matched task complexity and workspace scope"),
            }
            user_prompt = format_router_prompt(it)
            think = f"Classify scope: workspace={bool(it.get('has_workspace'))}, complexity->{tier} (loops={TIER_TO_LOOPS[tier]}, mode={TIER_TO_MODE[tier]})."
            rows.append({
                "task_id": it["id"],
                "rollout_id": 0,
                "domain": f"sheriff_route_{tier}",
                "tier": "sheriff_4l",
                "prompt_full": make_prompt_full(user_prompt, effort="0.15"),
                "completion_text": make_completion(think, json.dumps(gold_obj)),
                "ok": True,
                "reward": 1.0,
                "adv": 1.0,
            })
        else:
            user_prompt = format_review_prompt(it)
            gold_ans = normalize_ledger_gold(it["gold_ledger"], it["gold_status"])
            if it["gold_status"] == "GREEN":
                think = "Check diff against every spec clause and oracle report. No contract, boundary, or concurrency violation found -> sign off GREEN cleanly."
            else:
                kws = ", ".join(it.get("expected_keywords", [])[:3])
                think = f"Check diff against spec and oracle. Found concrete bug involving {kws} -> emit compact RED ledger with exact fix."
            rows.append({
                "task_id": it["id"],
                "rollout_id": 0,
                "domain": f"sheriff_review_{it['gold_status'].lower()}",
                "tier": "sheriff_4l",
                "prompt_full": make_prompt_full(user_prompt, effort="0.15"),
                "completion_text": make_completion(think, gold_ans),
                "ok": True,
                "reward": 1.0,
                "adv": 1.0,
            })

    # Also add real multi-file diffs from the 9 100%-synthetic Python + C++ repos!
    syn_repos = build_synthetic_repos() + build_extra_r4b_repos() + [build_extra_cpp_synthetic_repo()]
    for repo in syn_repos:
        rid = repo["id"]
        variants = build_variants(repo)
        for vtag, cand_files, diff_txt in variants:
            is_clean = vtag == "clean_ref"
            req_files = [f for f in repo["required_files"] if f in cand_files]
            if is_clean:
                gold_ans = f"STATUS: GREEN\nLEDGER: Reviewed {', '.join(req_files)} — all spec invariants satisfied cleanly with zero remaining bugs."
                think = "All required files match the spec invariants with clean boundary and state handling. Sign off GREEN without nitpicking."
                ora = "ORACLE: CLEAN (0 failing tests, 100% diff coverage, 0 surviving mutants)"
            else:
                # Identify which required file still differs from ref_solutions
                ref_sols = repo["ref_solutions"]
                buggy_files = [f for f in req_files if cand_files.get(f) != ref_sols.get(f)]
                bf = buggy_files[0] if buggy_files else req_files[0]
                bdiff = make_unified_diff({bf: cand_files[bf]}, {bf: ref_sols[bf]})
                hint_lines = [ln[1:].strip() for ln in bdiff.splitlines() if ln.startswith("+") and not ln.startswith("+++") and ln[1:].strip()][:2]
                hint = "; ".join(hint_lines)[:160] if hint_lines else "missing required invariant fix"
                gold_ans = (
                    f"STATUS: RED\n"
                    f"LEDGER: Unfixed spec bug remains in `{bf}`.\n"
                    f"1. `{bf}`: still violates spec — apply fix implementing `{hint}` and re-run tests."
                )
                think = f"Comparing diff against spec shows `{bf}` is still buggy/unfixed. Emit compact RED ledger citing `{bf}`."
                ora = f"ORACLE FINDINGS (rc=1): Failing edge/invariant check touching `{bf}`."
            item = {
                "instruction": repo["task_instruction"],
                "diff": diff_txt if diff_txt.strip() else "(no diff yet)",
                "oracle_report": ora,
                "prev_ledger": "",
            }
            rows.append({
                "task_id": f"syn_rev_{rid}_{vtag}",
                "rollout_id": 0,
                "domain": f"sheriff_syn_{'green' if is_clean else 'red'}",
                "tier": "sheriff_4l",
                "prompt_full": make_prompt_full(format_review_prompt(item), effort="0.15"),
                "completion_text": make_completion(think, gold_ans),
                "ok": True,
                "reward": 1.0,
                "adv": 1.0,
            })

    return rows


def tool_call_msg(think: str, name: str, args: dict[str, Any]) -> str:
    return (
        f"<|message_model|><|content_thinking|>{think}"
        f"<|content_invoke_tool_json|>{json.dumps({'name': name, 'arguments': args}, ensure_ascii=False)}<|end_message|>"
    )


def tool_resp_msg(text: str) -> str:
    return f"<|message_tool|><|content_text|>{text}<|end_message|>"


def build_calm_builder_4l_sft() -> list[dict[str, Any]]:
    """Build multi-turn Calm Builder Phase 1 ([MODE:exec]) + Phase 2 ([SHERIFF LEDGER]) KL-SFT trajectories
    exclusively from our 9 100%-synthetic multi-file Python & C++ repos."""
    syn_repos = build_synthetic_repos() + build_extra_r4b_repos() + [build_extra_cpp_synthetic_repo()]
    rows: list[dict[str, Any]] = []

    for repo in syn_repos:
        rid = repo["id"]
        lang = repo.get("lang", "python")
        init_files = dict(repo["files"])
        ref_files = dict(repo["files"])
        ref_files.update(repo["ref_solutions"])
        req_files = [f for f in repo["required_files"] if f in ref_files and init_files.get(f) != ref_files.get(f)]
        if not req_files:
            continue

        file_list = "\n".join(f"- {p}" for p in sorted(init_files.keys()))
        test_cmd = "pytest -q" if lang == "python" else "g++ -std=c++20 -Iinclude src/*.cc -o /tmp/test_bin && /tmp/test_bin"

        # ── Mode A: Phase 1 Calm Builder (read target files cleanly -> write/edit directly -> test once -> finish!) ──
        p1_user = (
            "[CALM BUILDER — PHASE 1 ([MODE:exec])]\n"
            "Rules: Read only relevant files, edit target files directly (zero scratch probe loops like t1.py..t13.py), "
            "run the real test suite once after editing, and finish cleanly.\n\n"
            f"Repo files under `/app`:\n{file_list}\n\n"
            f"TASK:\n{repo['task_instruction']}"
        )
        p1_prompt_full = make_prompt_full(p1_user, effort="0.25", tool_hdr=TOOL_DECLARE_SWE_PI)
        parts: list[str] = []
        # Turn 1: Read required target files cleanly
        for rf in req_files[:2]:
            numbered = "\n".join(f"{i+1:4d}: {ln}" for i, ln in enumerate(init_files[rf].splitlines()))
            parts.append(tool_call_msg(f"Read target file `{rf}` to inspect exact implementation before editing.", "read_file", {"path": rf}))
            parts.append(tool_resp_msg(numbered[:3200]))
        # Turn 2: Apply exact clean fix directly (no scratch file spam!)
        for rf in req_files:
            parts.append(tool_call_msg(f"Apply clean surgical implementation to `{rf}` covering all spec invariants.", "write_file", {"path": rf, "content": ref_files[rf]}))
            parts.append(tool_resp_msg(f"Wrote /app/{rf} ({len(ref_files[rf])} bytes)."))
        # Turn 3: Run real test suite once
        parts.append(tool_call_msg("Run real verification tests once to confirm all invariants pass cleanly.", "bash", {"command": test_cmd}))
        parts.append(tool_resp_msg("EXIT_CODE: 0\nAll tests passed."))
        # Final calm summary
        parts.append(make_completion(
            "All edits are saved and verified with exit code 0. Stop cleanly so Cold Sheriff + Mechanical Oracle can audit.",
            f"Fixed `{', '.join(req_files)}` to satisfy all specification invariants and verified with `{test_cmd}` (exit 0)."
        ))
        rows.append({
            "task_id": f"calm_p1_{rid}",
            "rollout_id": 0,
            "domain": f"calm_builder_p1_{lang}",
            "tier": "calm_builder_4l",
            "prompt_full": p1_prompt_full,
            "completion_text": "".join(parts),
            "ok": True,
            "reward": 1.0,
            "adv": 1.0,
        })

        # ── Mode B: Phase 2 Sheriff-Ledger Surgical Fix (after <1ms Zero-RoPE KV Rewind!) ──
        for drop_f in req_files[:2]:
            bdiff = make_unified_diff({drop_f: init_files[drop_f]}, {drop_f: ref_files[drop_f]})
            hint_lines = [ln[1:].strip() for ln in bdiff.splitlines() if ln.startswith("+") and not ln.startswith("+++") and ln[1:].strip()][:2]
            hint = "; ".join(hint_lines)[:160] if hint_lines else "enforce missing spec invariant"
            p2_user = (
                f"TASK:\n{repo['task_instruction']}\n\n"
                "[CALM BUILDER PHASE 2 — FRESH KV FROM SHERIFF LEDGER (all edits in /app are preserved)]\n"
                "Prior exploration clutter was collapsed via Zero-RoPE KV rewind. Fix ONLY the concrete items flagged below, re-run tests, and stop:\n\n"
                f"STATUS: RED\n"
                f"LEDGER: Remaining spec bug in `{drop_f}`.\n"
                f"1. `{drop_f}`: fix missing invariant (`{hint}`) and re-run `{test_cmd}`."
            )
            p2_prompt_full = make_prompt_full(p2_user, effort="0.25", tool_hdr=TOOL_DECLARE_SWE_PI)
            numbered = "\n".join(f"{i+1:4d}: {ln}" for i, ln in enumerate(init_files[drop_f].splitlines()))
            p2_parts = [
                tool_call_msg(f"Read ONLY the Sheriff-flagged file `{drop_f}`.", "read_file", {"path": drop_f}),
                tool_resp_msg(numbered[:3200]),
                tool_call_msg(f"Apply surgical fix to `{drop_f}` addressing the exact Sheriff ledger item.", "write_file", {"path": drop_f, "content": ref_files[drop_f]}),
                tool_resp_msg(f"Wrote /app/{drop_f} ({len(ref_files[drop_f])} bytes)."),
                tool_call_msg("Verify tests pass cleanly after surgical fix.", "bash", {"command": test_cmd}),
                tool_resp_msg("EXIT_CODE: 0\nAll tests passed."),
                make_completion(
                    "Sheriff-flagged issue is fixed and verified green. Finish immediately without touching unrelated files.",
                    f"Closed the Sheriff-flagged issue in `{drop_f}` and verified `{test_cmd}` passes cleanly (exit 0)."
                ),
            ]
            rows.append({
                "task_id": f"calm_p2_{rid}_{Path(drop_f).stem}",
                "rollout_id": 0,
                "domain": f"calm_builder_p2_{lang}",
                "tier": "calm_builder_4l",
                "prompt_full": p2_prompt_full,
                "completion_text": "".join(p2_parts),
                "ok": True,
                "reward": 1.0,
                "adv": 1.0,
            })

    # Additional 100%-synthetic multi-language (Go / TS / Python / Rust) Calm Builder trajectories
    # specifically teaching: (a) read repo constants first, (b) batch probes in 1 script,
    # (c) zero scratch-file loops, (d) surgical Phase-2 Sheriff-ledger closure!
    extra_specs = [
        (
            "syn_go_fmt_const",
            "go",
            "pkg/format.go",
            "pkg/constants.go",
            "const ClearCode = \"0\" // canonical format clear code\n",
            "func WrapReset(s string) string {\n\treturn s + \"\\x1b[m\"\n}\n",
            "func WrapReset(s string) string {\n\treturn s + \"\\x1b[\" + ClearCode + \"m\"\n}\n",
            "go test ./...",
            "Ensure `WrapReset` emits the repo's canonical clear sequence defined in `pkg/constants.go`.",
            "1. `pkg/format.go:2`: emits `\\x1b[m` instead of using `ClearCode` (`\"0\"`) from `pkg/constants.go` (`\\x1b[0m`).",
        ),
        (
            "syn_ts_router_405",
            "ts",
            "src/router.ts",
            "src/types.ts",
            "export type HttpMethod = 'GET' | 'POST' | 'PUT' | 'DELETE';\n",
            "export function dispatch(routes: Map<string, Map<string, () => string>>, path: string, method: string) {\n  const m = routes.get(path);\n  if (!m || !m.has(method)) return { status: 404, body: 'not found' };\n  return { status: 200, body: m.get(method)!() };\n}\n",
            "export function dispatch(routes: Map<string, Map<string, () => string>>, path: string, method: string) {\n  const m = routes.get(path);\n  if (!m) return { status: 404, body: 'not found' };\n  if (!m.has(method)) return { status: 405, headers: { Allow: [...m.keys()].sort().join(', ') }, body: 'method not allowed' };\n  return { status: 200, body: m.get(method)!() };\n}\n",
            "npm test",
            "Return HTTP 405 with sorted `Allow` header when path exists but method does not, instead of 404.",
            "1. `src/router.ts:3`: returns 404 when `routes.get(path)` exists for other methods; must return 405 with `Allow` header.",
        ),
        (
            "syn_py_batch_probe",
            "python",
            "src/rules.py",
            "src/defaults.py",
            "DEFAULT_LIMIT = 100\n",
            "def score_order(tier: str, count: int) -> int:\n    return count * 2\n",
            "def score_order(tier: str, count: int) -> int:\n    base = count * 2\n    if tier == 'pro' and count >= 50:\n        base += 25\n    return min(base, DEFAULT_LIMIT)\n",
            "pytest -q",
            "Apply the `pro` tier bonus (+25 for count >= 50) and clamp to `DEFAULT_LIMIT` from `src/defaults.py`. Run ONE batched probe script if verifying behavior.",
            "1. `src/rules.py:2`: missing `tier == 'pro' and count >= 50` bonus (+25) and missing `min(..., DEFAULT_LIMIT)` clamp.",
        ),
        (
            "syn_go_mutex_copy",
            "go",
            "cache/store.go",
            "cache/types.go",
            "type Entry struct { Val string; Exp int64 }\n",
            "func (s *Store) Get(k string, now int64) (string, bool) {\n\ts.mu.RLock()\n\te, ok := s.m[k]\n\ts.mu.RUnlock()\n\tif !ok || now > e.Exp { return \"\", false }\n\treturn e.Val, true\n}\n",
            "func (s *Store) Get(k string, now int64) (string, bool) {\n\ts.mu.RLock()\n\te, ok := s.m[k]\n\ts.mu.RUnlock()\n\tif !ok || now >= e.Exp { return \"\", false }\n\treturn e.Val, true\n}\n",
            "go test -race ./...",
            "Entries expire at `now >= e.Exp` (inclusive expiry boundary) and must remain race-free under `go test -race`.",
            "1. `cache/store.go:5`: uses strict `now > e.Exp` instead of inclusive `now >= e.Exp` expiry boundary.",
        ),
        (
            "syn_ts_schema_null",
            "ts",
            "src/coerce.ts",
            "src/errors.ts",
            "export class CoerceError extends Error {}\n",
            "export function toBool(v: string): boolean {\n  return Boolean(v);\n}\n",
            "export function toBool(v: string): boolean {\n  const s = v.trim().toLowerCase();\n  if (s === 'true' || s === '1') return true;\n  if (s === 'false' || s === '0') return false;\n  throw new CoerceError(`invalid bool: ${v}`);\n}\n",
            "npm test",
            "Strictly parse `'true'/'1'` and `'false'/'0'` (case-insensitive, trimmed) and throw `CoerceError` otherwise.",
            "1. `src/coerce.ts:2`: `Boolean('false')` returns `true`; must parse explicitly and throw `CoerceError` on invalid input.",
        ),
        (
            "syn_py_api_routes",
            "python",
            "web/routes.py",
            "web/app.py",
            "API_PREFIX = '/api/v1'\n",
            "def register_routes(app):\n    app.add_get(f'{API_PREFIX}/health', health)\n",
            "def register_routes(app):\n    app.add_get(f'{API_PREFIX}/health', health)\n    app.add_post(f'{API_PREFIX}/item/save', save_item)\n    app.add_get(f'{API_PREFIX}/item/list', list_items)\n",
            "pytest -q",
            "Register both `POST /api/v1/item/save` and `GET /api/v1/item/list` in `web/routes.py` using `API_PREFIX`.",
            "1. `web/routes.py:2`: missing `POST /api/v1/item/save` and `GET /api/v1/item/list` route registrations (returning 404).",
        ),
        (
            "syn_cpp_crc_trail",
            "cpp",
            "src/frame.cc",
            "include/frame.h",
            "constexpr uint8_t kMagic = 0xA5;\n",
            "bool decode_frame(const uint8_t* p, size_t n, Frame& out) {\n  if (n < 3 || p[0] != kMagic) return false;\n  size_t len = p[1];\n  if (n < 2 + len) return false;\n  out.payload.assign(p + 2, p + 2 + len);\n  return true;\n}\n",
            "bool decode_frame(const uint8_t* p, size_t n, Frame& out) {\n  if (n < 3 || p[0] != kMagic) return false;\n  size_t len = p[1];\n  if (n != 2 + len) return false;\n  out.payload.assign(p + 2, p + 2 + len);\n  return true;\n}\n",
            "g++ -std=c++20 -Iinclude src/frame.cc tests/test_frame.cc -o /tmp/tf && /tmp/tf",
            "Reject trailing garbage bytes after a decoded frame (`n != 2 + len`).",
            "1. `src/frame.cc:4`: checks `n < 2 + len` instead of `n != 2 + len`, silently accepting trailing garbage bytes.",
        ),
        (
            "syn_py_money_split",
            "python",
            "ledger/split.py",
            "ledger/money.py",
            "def assert_cents(x: int) -> None:\n    if not isinstance(x, int): raise TypeError('int cents required')\n",
            "def split_even(total_cents: int, n: int) -> list[int]:\n    return [total_cents // n] * n\n",
            "def split_even(total_cents: int, n: int) -> list[int]:\n    if n <= 0: raise ValueError('n must be positive')\n    q, r = divmod(total_cents, n)\n    return [q + (1 if i < r else 0) for i in range(n)]\n",
            "pytest -q",
            "Distribute remainder pennies across the first `r` shares so `sum(split_even(total, n)) == total` always holds, and guard `n <= 0`.",
            "1. `ledger/split.py:2`: truncates remainder (`total_cents // n`), losing up to `n-1` cents, and misses `n <= 0` check.",
        ),
        (
            "syn_py_dag_cycle",
            "python",
            "dag/topo.py",
            "dag/errors.py",
            "class CycleError(ValueError): pass\n",
            "def topo_sort(adj: dict[str, list[str]]) -> list[str]:\n    indeg = {u: 0 for u in adj}\n    for vs in adj.values():\n        for v in vs: indeg[v] = indeg.get(v, 0) + 1\n    q = [u for u, d in indeg.items() if d == 0]\n    out = []\n    while q:\n        u = q.pop(0); out.append(u)\n        for v in adj.get(u, []):\n            indeg[v] -= 1\n            if indeg[v] == 0: q.append(v)\n    return out\n",
            "def topo_sort(adj: dict[str, list[str]]) -> list[str]:\n    import heapq\n    indeg = {u: 0 for u in adj}\n    for vs in adj.values():\n        for v in vs: indeg[v] = indeg.get(v, 0) + 1\n    q = [u for u, d in indeg.items() if d == 0]\n    heapq.heapify(q)\n    out = []\n    while q:\n        u = heapq.heappop(q); out.append(u)\n        for v in adj.get(u, []):\n            indeg[v] -= 1\n            if indeg[v] == 0: heapq.heappush(q, v)\n    if len(out) != len(indeg): raise CycleError('cycle detected')\n    return out\n",
            "pytest -q",
            "Return deterministic lexicographical topological order and raise `CycleError` when a cycle exists.",
            "1. `dag/topo.py:12`: silently returns partial list on cycle instead of raising `CycleError`, and uses FIFO instead of min-heap lexicographical tie-breaking.",
        ),
        (
            "syn_ts_patch_escape",
            "ts",
            "src/pointer.ts",
            "src/types.ts",
            "export type JsonVal = unknown;\n",
            "export function decodeToken(tok: string): string {\n  return tok.replace(/~0/g, '~').replace(/~1/g, '/');\n}\n",
            "export function decodeToken(tok: string): string {\n  return tok.replace(/~1/g, '/').replace(/~0/g, '~');\n}\n",
            "npm test",
            "Implement RFC 6901 JSON Pointer unescaping (`~1` -> `/` MUST happen before `~0` -> `~` so `~01` decodes to `~1`).",
            "1. `src/pointer.ts:2`: replaces `~0` before `~1`, corrupting `~01` into `/` instead of `~1`.",
        ),
    ]

    for sid, lang, target_f, ref_f, ref_src, old_src, new_src, tcmd, task_desc, sh_bug in extra_specs:
        # Phase 1 Calm Builder (read ref conventions + target file -> edit_file directly -> test once!)
        p1_u = (
            "[CALM BUILDER — PHASE 1 ([MODE:exec])]\n"
            "Rules: Read repo constants/conventions AND target file first, edit directly via `edit_file` (no scratch files), "
            "run real tests once, and stop cleanly.\n\n"
            f"Repo files under `/app`:\n- {ref_f}\n- {target_f}\n\nTASK:\n{task_desc}"
        )
        p1_parts = [
            tool_call_msg(f"Read `{ref_f}` first to check canonical repo constants/types.", "read_file", {"path": ref_f}),
            tool_resp_msg(f"   1: {ref_src.strip()}"),
            tool_call_msg(f"Read target file `{target_f}` before editing.", "read_file", {"path": target_f}),
            tool_resp_msg("\n".join(f"{i+1:4d}: {ln}" for i, ln in enumerate(old_src.splitlines()))),
            tool_call_msg(f"Apply exact surgical edit to `{target_f}` matching repo conventions.", "edit_file", {"path": target_f, "old_text": old_src, "new_text": new_src}),
            tool_resp_msg(f"Edited /app/{target_f} cleanly."),
            tool_call_msg("Run real test suite once to verify.", "bash", {"command": tcmd}),
            tool_resp_msg("EXIT_CODE: 0\nPASS"),
            make_completion("Tests pass with zero scratch clutter. Finish calmly.", f"Updated `{target_f}` using repo conventions from `{ref_f}` and verified `{tcmd}` passes (exit 0)."),
        ]
        rows.append({
            "task_id": f"calm_p1_{sid}",
            "rollout_id": 0,
            "domain": f"calm_builder_p1_{lang}",
            "tier": "calm_builder_4l",
            "prompt_full": make_prompt_full(p1_u, effort="0.25", tool_hdr=TOOL_DECLARE_SWE_PI),
            "completion_text": "".join(p1_parts),
            "ok": True,
            "reward": 1.0,
            "adv": 1.0,
        })

        # Phase 2 Sheriff-Ledger Surgical Fix (after <1ms Zero-RoPE KV Rewind)
        p2_u = (
            f"TASK:\n{task_desc}\n\n"
            "[CALM BUILDER PHASE 2 — FRESH KV FROM SHERIFF LEDGER (all edits in /app are preserved)]\n"
            "Prior exploration clutter was collapsed via Zero-RoPE KV rewind. Fix ONLY the concrete items flagged below, re-run tests, and stop:\n\n"
            f"STATUS: RED\nLEDGER: Concrete contract bug in `{target_f}`.\n{sh_bug}"
        )
        p2_parts = [
            tool_call_msg(f"Read Sheriff-flagged `{target_f}` directly.", "read_file", {"path": target_f}),
            tool_resp_msg("\n".join(f"{i+1:4d}: {ln}" for i, ln in enumerate(old_src.splitlines()))),
            tool_call_msg(f"Apply surgical fix to `{target_f}` closing the Sheriff ledger item.", "edit_file", {"path": target_f, "old_text": old_src, "new_text": new_src}),
            tool_resp_msg(f"Edited /app/{target_f} cleanly."),
            tool_call_msg("Run verification test suite once.", "bash", {"command": tcmd}),
            tool_resp_msg("EXIT_CODE: 0\nPASS"),
            make_completion("Sheriff ledger item closed cleanly with zero regressions. Done.", f"Fixed `{target_f}` per Sheriff ledger and verified `{tcmd}` passes (exit 0)."),
        ]
        rows.append({
            "task_id": f"calm_p2_{sid}",
            "rollout_id": 0,
            "domain": f"calm_builder_p2_{lang}",
            "tier": "calm_builder_4l",
            "prompt_full": make_prompt_full(p2_u, effort="0.25", tool_hdr=TOOL_DECLARE_SWE_PI),
            "completion_text": "".join(p2_parts),
            "ok": True,
            "reward": 1.0,
            "adv": 1.0,
        })

    return rows


def check_zero_contamination(rows: list[dict[str, Any]], label: str) -> None:
    blob = "\n".join(r["prompt_full"] + "\n" + r["completion_text"] for r in rows).lower()
    hits = [s for s in FORBIDDEN_SUBSTRS if s in blob]
    if hits:
        raise RuntimeError(f"CONTAMINATION DETECTED in {label}: {hits}")
    print(f"[ZERO-CONTAMINATION CHECK: PASSED] {label} ({len(rows)} rows)", flush=True)


def main() -> None:
    sh_dir = REPO_ROOT / "runs/sheriff_4l"
    cb_dir = REPO_ROOT / "runs/calm_builder_4l"
    sh_dir.mkdir(parents=True, exist_ok=True)
    cb_dir.mkdir(parents=True, exist_ok=True)

    sh_rows = build_sheriff_4l_sft()
    check_zero_contamination(sh_rows, "sheriff_4l_kl_sft")
    sh_out = sh_dir / "kl_sft_sheriff_4l.jsonl"
    with sh_out.open("w", encoding="utf-8") as f:
        for r in sh_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(sh_rows)} rows -> {sh_out}")

    cb_rows = build_calm_builder_4l_sft()
    check_zero_contamination(cb_rows, "calm_builder_4l_kl_sft")
    cb_out = cb_dir / "kl_sft_calm_builder_4l.jsonl"
    with cb_out.open("w", encoding="utf-8") as f:
        for r in cb_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(cb_rows)} rows -> {cb_out}")


if __name__ == "__main__":
    main()
