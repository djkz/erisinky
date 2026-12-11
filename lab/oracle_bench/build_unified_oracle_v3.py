#!/usr/bin/env python3
"""Canonical Unified Oracle-Wielder v3 Dataset Compiler (SWE + Repair + Sheriff + Long-Horizon Memory).

Upgrades over v2 (`build_unified_oracle_v2.py`):
  1. Syncs `SPEC_PLAN_PROMPT` & `SPOT2_PROMPT` byte-for-byte with live `inkarus @ a58d813`:
     - New-file parent/exporter anchoring rule (fixes `drizzle-orm` `PLAN_REJECTED`).
     - Explicit untouched public-API preservation rule (fixes `mvcc` `14/15` over-edit drift).
  2. Adds `spec_plan_repair` mode matching `inkarus/plugins/onto-oracle/src/lib.rs:2296`.
  3. Adds `memory_oracle` mode using 100% NATIVE `inkarus` JSON `onto_oracle` tool calls
     (`ask`, `show`, `date delta/resolve`, `note`, `timeline`, `absent`) over live-executed
     125K-token LongMemEval-S training banks — ZERO vanilla `ORACLE:` text-line hacks!
  4. Dual hard zero-contamination gate:
     - Rejects ALL Clean-8 + DQ SWE eval repos/symbols (`mvcc`, `aiomonitor`, `actionlint`,
       `scc`, `drizzle-orm`, `wal`, `termenv`, `lb2_*`).
     - Rejects ALL 53 LongMemEval-S holdout `question_id`s AND ALL 103 holdout `answer_session_ids`.
  5. Strict `inkarus` `parse_call` JSON/schema verifier + unmasked `<think>` (`train: true`)
     + mandatory EOS `200006` (`<|content_model_end_sampling|>`) verified against GGUF header.
  6. Reports token-length bucket distribution (`<4K`, `4K-8K`, `8K-12K`, `12K-16K`, `16K+`)
     and turn distribution so long-context coverage is measured explicitly.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any

# Reuse verified GGUF special-token table, wire-format constants, and tool_list_json from v2
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_unified_oracle_v2 as v2  # noqa: E402

DEFAULT_V2_DIR = Path("/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench/unified_oracle_v2")
DEFAULT_V3_DIR = Path("/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench/unified_oracle_v3")
DEFAULT_OUT_DIR = DEFAULT_V3_DIR / "compiled"
LME_JSON = Path("/Users/tima/.inkarus/bench/longmemeval/longmemeval_s_cleaned.json")
HOLDOUT_RERANK = Path("/Users/tima/.inkarus/bench/longmemeval/retrieval-rerank.jsonl")
HOLDOUT_BANKS_DIR = Path("/Users/tima/.inkarus/bench/longmemeval/banks")

# Byte-exact match to live `inkarus/plugins/onto-oracle/src/lib.rs` (`a58d813`)
LIVE_SPEC_PLAN_PROMPT = (
    "You are a concise, read-only Spec-Planner producing a tight grounded `spec.onto` proof graph BEFORE any edits. "
    "READ-ONLY SANDBOX (NO bash): wield `onto_oracle` (`verb = \"ask\"`) FIRST as your structural shortcut, then batch `read_file` or `ast_grep` on the exact target & boundary files. Do NOT edit files or run shell commands.\n\n"
    "BE FAST & ORACLE-FIRST (typically 3–6 tool calls total):\n"
    "1. Query `onto_oracle` (`ask files`, `ask locks`, and ONE batched `ask boundaries <f1> [f2 ...]`) to immediately see the repo layout, sync/concurrency hotspots, outside callers, untested public API entries, and async/channel boundaries — do NOT waste turns manually grepping what the graph already indexed.\n"
    "2. Batch-read ONLY the relevant source, header, outside-caller boundary, and test files.\n"
    "3. Output 6–18 dense, grounded DSL lines anchored to real files/lines (`path/to/file:L#` or `path/to/file::symbol`, zero prose filler):\n"
    "- `@b_* = bug(\"<root cause>\", file:L#)`\n"
    "- `@inv_* = invariant(\"<exact invariant or output shape that MUST hold at the true public API boundary>\", file:L#)`\n"
    "- `@c_* = constraint(\"<boundary 0/1/N, resource/storage bound, concurrency/ordering, or error-code rule>\", file:L#)`\n"
    "- `@p_* = plan(\"<exact per-file contract: public types, optional/neutral defaults, signatures, outputs>\", file:L#)`\n"
    "- Edges: `@b_1 -causes-> @inv_1`, `@p_1 -satisfies-> @inv_1`, `@p_2 -depends_on-> @p_1`\n\n"
    "Every node MUST carry a valid non-blank file:L# or file::symbol anchor on an EXISTING repo file (for any NEW file to be created, anchor `@p_*` to the existing parent/exporter/entrypoint file:L# that will import or wire it — never a nonexistent file path), every edge endpoint MUST be declared above, and `depends_on` edges MUST be acyclic. Explicitly preserve existing public API behavior on untouched callers/methods unless the request asks to change them.\n"
    "Output ONLY the grounded DSL lines (no code patches)."
)

VALID_MODES = frozenset({"spec_plan", "spec_plan_repair", "sheriff_spot2", "memory_oracle"})
VALID_ORACLE_VERBS = frozenset({"ask", "note", "check", "init"})


def load_lme_holdout_sets() -> tuple[set[str], set[str]]:
    holdout_qids: set[str] = set()
    if HOLDOUT_RERANK.exists():
        for line in HOLDOUT_RERANK.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                qid = obj.get("question_id") or obj.get("id")
                if qid:
                    holdout_qids.add(str(qid))
    if HOLDOUT_BANKS_DIR.is_dir():
        for p in HOLDOUT_BANKS_DIR.iterdir():
            if p.is_dir():
                holdout_qids.add(p.name)

    eval_gold_sids: set[str] = set()
    if LME_JSON.exists() and holdout_qids:
        for q in json.loads(LME_JSON.read_text(encoding="utf-8")):
            if q["question_id"] in holdout_qids:
                eval_gold_sids.update(q.get("answer_session_ids") or [])
    return holdout_qids, eval_gold_sids


def memory_tool_list_json() -> str:
    """Exact `inkarus` `tool_declare` JSON for `memory_oracle` sessions (`onto_oracle` only, key-sorted)."""
    specs = [s for s in v2.canonical_side_tool_specs("trained") if s.name == "onto_oracle"]
    return v2.tool_list_json(specs)


def upgrade_v2_prompt(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize v2 shard schema (`turns` + `tool_name`) and upgrade `SPEC_PLAN_PROMPT` to live `inkarus @ a58d813`."""
    r = dict(row)
    if "turns" in r and "messages" not in r:
        turns = r.get("turns") or []
        user_prompt = ""
        msgs: list[dict[str, Any]] = []
        for t in turns:
            role = t.get("role")
            if role == "user" and not user_prompt:
                user_prompt = str(t.get("content") or "")
            elif role == "tool":
                msgs.append({
                    "role": "tool",
                    "name": t.get("tool_name") or t.get("name") or "",
                    "content": str(t.get("content") or ""),
                })
            elif role == "assistant":
                msgs.append({
                    "role": "assistant",
                    "thinking": str(t.get("thinking") or ""),
                    "tool_calls": t.get("tool_calls") or [],
                    "content": str(t.get("content") or ""),
                })
        r["user_prompt"] = user_prompt
        r["messages"] = msgs

    up = r.get("user_prompt", "")
    if r.get("mode") == "spec_plan" and v2.SPEC_PLAN_PROMPT in up:
        r["user_prompt"] = up.replace(v2.SPEC_PLAN_PROMPT, LIVE_SPEC_PLAN_PROMPT, 1)
    return r


def validate_tool_call_strict(tc: dict[str, Any], allowed_tools: frozenset[str], mode: str) -> list[str]:
    errs: list[str] = []
    if not isinstance(tc, dict):
        return ["tool_call_not_object"]
    name = tc.get("name")
    args = tc.get("arguments")
    if not isinstance(name, str) or not name:
        return ["tool_call_missing_name"]
    if name == "bash":
        errs.append("forbidden_tool_bash")
    elif name not in allowed_tools:
        errs.append(f"disallowed_tool:{name}")
    if not isinstance(args, dict):
        errs.append(f"tool_args_not_object:{name}")
        return errs
    # Verify exact `inkarus` `parse_call` parameter contracts
    if name == "onto_oracle":
        verb = args.get("verb")
        if verb not in VALID_ORACLE_VERBS:
            errs.append(f"invalid_onto_oracle_verb:{verb!r}")
        if verb == "note" and not (args.get("dsl") or args.get("args")):
            errs.append("onto_oracle_note_missing_dsl")
        extra_keys = set(args.keys()) - {"verb", "args", "dsl"}
        if extra_keys:
            errs.append(f"onto_oracle_unknown_keys:{sorted(extra_keys)}")
    elif name == "read_file":
        if not isinstance(args.get("path"), str) or not args["path"].strip():
            errs.append("read_file_missing_path")
    elif name == "ast_grep":
        if not isinstance(args.get("pattern"), str) or not args["pattern"].strip():
            errs.append("ast_grep_missing_pattern")
    # Verify clean JSON round-trip (matches `crates/kernel/src/tools.rs::parse_call`)
    payload = json.dumps({"name": name, "arguments": args}, ensure_ascii=False, separators=(",", ":"))
    reparsed = json.loads(payload)
    if reparsed.get("name") != name or not isinstance(reparsed.get("arguments"), dict):
        errs.append("tool_json_roundtrip_failed")
    return errs


def compile_record(
    raw: dict[str, Any],
    swe_tools_json: str,
    mem_tools_json: str,
    effort: str,
    holdout_qids: set[str],
    eval_gold_sids: set[str],
) -> tuple[dict[str, Any] | None, list[str]]:
    errs: list[str] = []
    rid = str(raw.get("id", "")).strip()
    mode = str(raw.get("mode", "")).strip()
    lang = str(raw.get("lang", "")).strip() or "unknown"
    arch = str(raw.get("archetype", "")).strip() or "general"
    user_prompt = str(raw.get("user_prompt", "")).strip()
    msgs = raw.get("messages")

    if not rid:
        errs.append("missing_id")
    if mode not in VALID_MODES:
        errs.append(f"invalid_mode:{mode!r}")
    if not user_prompt:
        errs.append("missing_user_prompt")
    if not isinstance(msgs, list) or len(msgs) < 2:
        errs.append("insufficient_messages")
        return None, errs

    # Hard Dual Contamination Gate (SWE Clean-8/DQ + LongMemEval 53 holdout Qs & 103 gold sessions)
    if mode == "memory_oracle":
        qid = str(raw.get("question_id", ""))
        if qid in holdout_qids:
            errs.append(f"lme_holdout_qid:{qid}")
        for sid in raw.get("gold_session_ids") or []:
            if sid in eval_gold_sids:
                errs.append(f"lme_holdout_gold_sid:{sid}")
    else:
        full_blob = json.dumps(raw, ensure_ascii=False)
        contam = v2.find_contamination(full_blob)
        if contam:
            errs.append(f"contamination_gate:{','.join(contam)}")

    allowed_tools = frozenset({"onto_oracle"}) if mode == "memory_oracle" else v2.ALLOWED_TOOLS
    tools_json = mem_tools_json if mode == "memory_oracle" else swe_tools_json

    system_text = (
        f"Thinking effort: {effort}. Follow the task instructions strictly, use tools via native JSON calls, "
        "and keep final answers concise and grounded."
    )

    segments: list[dict[str, Any]] = [
        {"role": "tools", "text": f"{v2.MESSAGE_SYSTEM}tool_declare{v2.CONTENT_XML}{tools_json}{v2.END_MESSAGE}", "train": False},
        {"role": "system", "text": f"{v2.MESSAGE_SYSTEM}{v2.CONTENT_TEXT}{system_text}{v2.END_MESSAGE}", "train": False},
        {"role": "user", "text": f"{v2.MESSAGE_USER}{v2.CONTENT_TEXT}{user_prompt}{v2.END_MESSAGE}", "train": False},
    ]

    tool_counts: collections.Counter[str] = collections.Counter()
    assistant_turns = 0
    total_tool_calls = 0
    final_content = ""
    think_chars = 0

    for mi, m in enumerate(msgs):
        role = m.get("role")
        if role == "assistant":
            assistant_turns += 1
            thinking = str(m.get("thinking", "")).strip()
            if not thinking:
                errs.append(f"empty_thinking_turn_{mi}")
            think_chars += len(thinking)
            segments.append({
                "role": "assistant_thinking",
                "text": f"{v2.MESSAGE_MODEL}{v2.CONTENT_THINKING}{thinking}{v2.END_MESSAGE}",
                "train": True,
            })

            tcs = m.get("tool_calls") or []
            content = str(m.get("content", "")).strip()
            if tcs:
                for ti, tc in enumerate(tcs):
                    tc_errs = validate_tool_call_strict(tc, allowed_tools, mode)
                    errs.extend(tc_errs)
                    if not tc_errs:
                        tool_counts[tc["name"]] += 1
                        total_tool_calls += 1
                        payload = json.dumps(
                            {"name": tc["name"], "arguments": tc["arguments"]},
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        is_last_tc = (ti == len(tcs) - 1) and not content
                        suffix = f"{v2.END_MESSAGE}{v2.END_SAMPLING}" if is_last_tc else v2.END_MESSAGE
                        segments.append({
                            "role": "assistant_tool_call",
                            "text": f"{v2.MESSAGE_MODEL}{v2.CONTENT_TOOL_JSON}{payload}{suffix}",
                            "train": True,
                        })
            if content:
                # Reject legacy vanilla `ORACLE:` text hacks in assistant replies!
                if re.search(r"(?m)^ORACLE:\s+", content):
                    errs.append("forbidden_vanilla_oracle_text_hack")
                segments.append({
                    "role": "assistant_text",
                    "text": f"{v2.MESSAGE_MODEL}{v2.CONTENT_TEXT}{content}{v2.END_MESSAGE}{v2.END_SAMPLING}",
                    "train": True,
                })
                final_content = content
            elif not tcs:
                errs.append(f"empty_assistant_turn_{mi}")
        elif role == "tool":
            tname = str(m.get("name", "")).strip()
            tout = str(m.get("content", ""))
            if tname == "bash":
                errs.append("forbidden_tool_bash")
            elif tname not in allowed_tools:
                errs.append(f"disallowed_tool_response:{tname}")
            segments.append({
                "role": "tool",
                "text": f"{v2.MESSAGE_TOOL}{tname}{v2.CONTENT_TEXT}{tout}{v2.END_MESSAGE}",
                "train": False,
            })
        else:
            errs.append(f"unknown_role:{role!r}")

    # Mode-specific discipline gates
    if mode in ("spec_plan", "spec_plan_repair"):
        if not raw.get("oracle_verified", False):
            errs.append("spec_plan_unverified")
        dsl_nodes = re.findall(r"(?m)^@[A-Za-z0-9_]+\s*=", final_content)
        if len(dsl_nodes) < 3:
            errs.append("spec_plan_insufficient_dsl")
    elif mode == "sheriff_spot2":
        if re.search(r"\bVERDICT:\s*GREEN\b", final_content):
            errs.append("forbidden_verdict_green")
        if "REVIEW_INPUT" not in user_prompt and "receipt" not in user_prompt:
            errs.append("missing_typed_review_input")
    elif mode == "memory_oracle":
        if tool_counts["onto_oracle"] < 2:
            errs.append("memory_oracle_too_few_calls")
        if not final_content:
            errs.append("memory_oracle_empty_answer")

    text = "".join(s["text"] for s in segments)
    for bad_tok in v2.FORBIDDEN_FRAMING_TOKENS:
        if bad_tok in text:
            errs.append(f"forbidden_framing_token:{bad_tok}")
    if not text.endswith(f"{v2.END_MESSAGE}{v2.END_SAMPLING}"):
        errs.append("missing_eos_end_sampling")

    if errs:
        return None, errs

    est_total = max(1, len(text) // 4)
    est_sup = max(1, sum(len(s["text"]) for s in segments if s["train"]) // 4)
    est_think = max(1, think_chars // 4)

    verdict = str(raw.get("verdict") or "").strip()
    if not verdict:
        if mode in ("spec_plan", "spec_plan_repair"):
            verdict = "PLAN"
        elif "NO_DEVIATIONS_FOUND" in final_content:
            verdict = "NO_DEVIATIONS_FOUND"
        elif "ACTION_REQUIRED" in final_content:
            verdict = "ACTION_REQUIRED"
        else:
            verdict = "ANSWER"

    return {
        "id": rid,
        "mode": mode,
        "lang": lang,
        "archetype": arch,
        "verdict": verdict,
        "text": text,
        "segments": segments,
        "eos_token_id": v2.EOS_TOKEN_ID,
        "unmasked_thinking": True,
        "tool_counts": dict(tool_counts),
        "tool_calls": total_tool_calls,
        "assistant_turns": assistant_turns,
        "est_tokens": est_total,
        "est_supervised_tokens": est_sup,
        "est_thinking_tokens": est_think,
    }, []


def token_bucket(toks: int) -> str:
    if toks < 4000:
        return "<4K"
    if toks < 8000:
        return "4K-8K"
    if toks < 12000:
        return "8K-12K"
    if toks < 16000:
        return "12K-16K"
    return "16K+"


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile Unified Oracle-Wielder v3 dataset.")
    ap.add_argument("--v2-dir", type=Path, default=DEFAULT_V2_DIR)
    ap.add_argument("--v3-dir", type=Path, default=DEFAULT_V3_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--effort", type=str, default="0.50")
    args = ap.parse_args()

    gguf_check = v2.verify_gguf_special_table(v2.DEFAULT_GGUF)
    holdout_qids, eval_gold_sids = load_lme_holdout_sets()
    swe_tools_json = v2.tool_list_json(v2.canonical_side_tool_specs("trained"))
    mem_tools_json = memory_tool_list_json()

    shard_paths = sorted(args.v2_dir.glob("shard_*.jsonl")) + sorted(args.v3_dir.glob("shard_*.jsonl"))
    if not shard_paths:
        raise FileNotFoundError(f"no shard_*.jsonl in {args.v2_dir} or {args.v3_dir}")

    valid: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    total_rows = 0

    for sp in shard_paths:
        is_v2 = sp.parent == args.v2_dir
        for lno, raw_line in enumerate(sp.read_text(encoding="utf-8").splitlines(), 1):
            if not raw_line.strip():
                continue
            total_rows += 1
            obj = json.loads(raw_line)
            if is_v2:
                obj = upgrade_v2_prompt(obj)
            rid = str(obj.get("id", ""))
            if rid in seen_ids:
                rejected.append({"source": f"{sp.name}:{lno}", "id": rid, "errors": ["duplicate_id"]})
                continue
            rec, errs = compile_record(obj, swe_tools_json, mem_tools_json, args.effort, holdout_qids, eval_gold_sids)
            if rec is None:
                rejected.append({"source": f"{sp.name}:{lno}", "id": rid, "errors": errs})
            else:
                seen_ids.add(rid)
                valid.append(rec)

    train, val = v2.stratified_split(valid, val_frac=args.val_frac, seed=args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fn, bucket in (("train.jsonl", train), ("val.jsonl", val)):
        with (args.out_dir / fn).open("w", encoding="utf-8") as fh:
            for r in bucket:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (args.out_dir / "rejected.jsonl").open("w", encoding="utf-8") as fh:
        for r in rejected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    buckets = collections.Counter(token_bucket(r["est_tokens"]) for r in valid)
    turn_hist = collections.Counter(r["assistant_turns"] for r in valid)
    base_report = v2.build_coverage_report(shard_paths, total_rows, valid, rejected, train, val, gguf_check)
    base_report["token_buckets"] = {k: buckets[k] for k in ("<4K", "4K-8K", "8K-12K", "12K-16K", "16K+")}
    base_report["assistant_turn_histogram"] = {str(k): turn_hist[k] for k in sorted(turn_hist)}
    base_report["lme_holdout_guard"] = {
        "holdout_qids_excluded": len(holdout_qids),
        "eval_gold_sids_excluded": len(eval_gold_sids),
    }

    (args.out_dir / "coverage_report.json").write_text(json.dumps(base_report, indent=2) + "\n", encoding="utf-8")
    v2.print_coverage_report(base_report)
    print(f"Token buckets: {base_report['token_buckets']}")
    print(f"Turn hist:     {base_report['assistant_turn_histogram']}")
    print(f"LME guard:     {base_report['lme_holdout_guard']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
