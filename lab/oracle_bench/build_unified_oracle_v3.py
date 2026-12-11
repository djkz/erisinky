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
import subprocess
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
    """Fail-closed holdout loader: refuses to compile if ANY holdout source is missing or empty."""
    if not HOLDOUT_RERANK.is_file():
        raise FileNotFoundError(f"missing mandatory holdout manifest: {HOLDOUT_RERANK}")
    if not HOLDOUT_BANKS_DIR.is_dir():
        raise FileNotFoundError(f"missing mandatory holdout banks dir: {HOLDOUT_BANKS_DIR}")
    if not LME_JSON.is_file():
        raise FileNotFoundError(f"missing mandatory LongMemEval dataset: {LME_JSON}")
    rerank_qids: set[str] = set()
    for line in HOLDOUT_RERANK.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            qid = obj.get("question_id") or obj.get("id")
            if qid:
                rerank_qids.add(str(qid))
    if not rerank_qids:
        raise RuntimeError("rerank holdout_qids set is empty — refusing to compile")
    bank_qids = {p.name for p in HOLDOUT_BANKS_DIR.iterdir() if p.is_dir()}
    if not bank_qids:
        raise RuntimeError("holdout banks dir contains 0 bank directories — refusing to compile")
    holdout_qids = rerank_qids | bank_qids

    eval_gold_sids: set[str] = set()
    for q in json.loads(LME_JSON.read_text(encoding="utf-8")):
        if q["question_id"] in holdout_qids:
            eval_gold_sids.update(q.get("answer_session_ids") or [])
    if not eval_gold_sids:
        raise RuntimeError("eval_gold_sids set is empty — refusing to compile without holdout guard")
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


def normalize_repo_path(raw_path: str) -> str:
    p = raw_path.strip()
    for pfx in ("/app/", "/workspace/", "./"):
        if p.startswith(pfx):
            p = p[len(pfx) :]
    return p.lstrip("/") if raw_path.strip().startswith(("/app/", "/workspace/")) else p


READ_FILE_ERROR_RE = re.compile(
    r"^\s*(?:error\b|failed\b|not found\b|no such file\b|permission denied\b|cannot read\b|unable to read\b)",
    re.I,
)
READ_FILE_HDR_RE = re.compile(r"^\[FILE\s+([^:]+):\s+lines\s+(\d+)-(\d+)\s+of\s+(\d+)\]")


def parse_successful_read_file(tout: str) -> tuple[str, str, int, int, int, set[int], str] | None:
    """Parse a valid, non-error `read_file` tool response. Rejects errors, empty/inverted ranges, and headerless text."""
    if not tout or not tout.strip() or READ_FILE_ERROR_RE.match(tout):
        return None
    first_line = tout.splitlines()[0]
    m = READ_FILE_HDR_RE.match(first_line)
    if not m:
        return None
    raw_path = m.group(1).strip()
    s1, e1, total = int(m.group(2)), int(m.group(3)), int(m.group(4))
    if not (1 <= s1 <= e1 <= total):
        return None
    shown_lines = {int(lm.group(1)) for lm in re.finditer(r"(?m)^\s*(\d+):\s", tout)}
    if not shown_lines:
        return None
    rel_path = normalize_repo_path(raw_path)
    return raw_path, rel_path, s1, e1, total, shown_lines, tout


def parse_show_episode(tout: str) -> tuple[str, dict[int, str]] | None:
    """Parse an `onto-oracle` `SHOW [<ep> | ...]:` output into `(ep_id, {line_no: line_body})`."""
    sm_hdr = re.match(r"^SHOW\s+\[([A-Za-z0-9_.-]+)\b", tout or "")
    if not sm_hdr:
        return None
    ep_id = sm_hdr.group(1)
    line_map: dict[int, str] = {}
    for ln in tout.splitlines()[1:]:
        lm = re.match(r"^\s*L(\d+):\s*(.*)$", ln)
        if lm:
            line_map[int(lm.group(1))] = lm.group(2).strip()
    return ep_id, line_map


def parse_mem_note_nodes(dsl: str) -> tuple[list[tuple[str, str, str, int]], list[str]]:
    """Parse every `@id = kind("quote", ep:L#)` line from a memory `note` DSL block."""
    nodes: list[tuple[str, str, str, int]] = []
    perrs: list[str] = []
    for raw_ln in dsl.splitlines():
        ln = raw_ln.strip()
        if not ln or not re.match(r"^@[A-Za-z0-9_]+\s*=", ln):
            continue
        m = re.match(
            r'^(@[A-Za-z0-9_]+)\s*=\s*[a-z_]+\(\s*"([^"\r\n]*)"\s*,\s*([A-Za-z0-9_.-]+):L(\d+)\s*\)\s*$',
            ln,
        )
        if not m:
            perrs.append(f"memory_oracle_note_malformed_node:{ln[:60]}")
            continue
        nodes.append((m.group(1), m.group(2), m.group(3), int(m.group(4))))
    return nodes, perrs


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
        if not qid:
            errs.append("memory_oracle_missing_question_id")
        if qid in holdout_qids:
            errs.append(f"lme_holdout_qid:{qid}")
        for sid in raw.get("gold_session_ids") or []:
            if sid in eval_gold_sids:
                errs.append(f"lme_holdout_gold_sid:{sid}")
        hsids = raw.get("haystack_session_ids")
        if not isinstance(hsids, list) or not hsids:
            errs.append("memory_oracle_missing_haystack_session_ids")
        else:
            for sid in hsids:
                if sid in eval_gold_sids:
                    errs.append(f"lme_holdout_haystack_sid:{sid}")
        # Reject any `_abs` label leak in the visible prompt!
        if "_abs" in user_prompt:
            errs.append("memory_oracle_abs_label_leak_in_prompt")
    else:
        full_blob = json.dumps(raw, ensure_ascii=False)
        contam = v2.find_contamination(full_blob)
        if contam:
            errs.append(f"contamination_gate:{','.join(contam)}")

    allowed_tools = frozenset({"onto_oracle"}) if mode == "memory_oracle" else v2.ALLOWED_TOOLS
    tools_json = mem_tools_json if mode == "memory_oracle" else swe_tools_json

    # Byte-exact match to live `inkarus/crates/session/src/presets.rs:32` (`effort_system`)!
    system_text = f"Thinking effort level: {effort}"

    segments: list[dict[str, Any]] = [
        {"role": "tools", "text": f"{v2.MESSAGE_SYSTEM}tool_declare{v2.CONTENT_XML}{tools_json}{v2.END_MESSAGE}", "train": False},
        {"role": "system", "text": f"{v2.MESSAGE_SYSTEM}{v2.CONTENT_TEXT}{system_text}{v2.END_MESSAGE}", "train": False},
        {"role": "user", "text": f"{v2.MESSAGE_USER}{v2.CONTENT_TEXT}{user_prompt}{v2.END_MESSAGE}", "train": False},
    ]

    tool_counts: collections.Counter[str] = collections.Counter()
    assistant_turns = 0
    total_tool_calls = 0
    final_content = ""
    last_thinking = ""
    think_chars = 0
    # Strictly enforce temporal ordering, exact read ranges, verbatim memory quotes, and terminal receipts!
    visible_so_far: list[str] = [user_prompt]
    pending_calls: list[tuple[str, dict[str, Any]]] = []
    pending_oracle_verbs: list[tuple[str, str]] = []
    note_calls_issued = 0
    note_receipts_verified = 0
    empty_absent_responses = 0
    shown_episode_lines: dict[str, dict[int, str]] = {}
    successful_reads: dict[str, list[tuple[int, int, int, set[int], str]]] = {}
    reads_at_final_content: dict[str, list[tuple[int, int, int, set[int], str]]] = {}
    tool_outputs_all: list[str] = []

    for mi, m in enumerate(msgs):
        role = m.get("role")
        if role == "assistant":
            if pending_calls:
                errs.append(f"unanswered_tool_calls_before_turn_{mi}:{len(pending_calls)}")
                pending_calls.clear()
            if pending_oracle_verbs:
                errs.append(f"unanswered_oracle_verbs_before_turn_{mi}:{[v for v, _ in pending_oracle_verbs]}")
                pending_oracle_verbs.clear()

            assistant_turns += 1
            thinking = str(m.get("thinking", "")).strip()
            if not thinking:
                errs.append(f"empty_thinking_turn_{mi}")
            think_chars += len(thinking)
            last_thinking = thinking
            segments.append({
                "role": "assistant_thinking",
                "text": f"{v2.MESSAGE_MODEL}{v2.CONTENT_THINKING}{thinking}{v2.END_MESSAGE}",
                "train": True,
            })

            tcs = m.get("tool_calls") or []
            content = str(m.get("content", "")).strip()
            if tcs:
                prior_ctx = "\n".join(visible_so_far)
                for ti, tc in enumerate(tcs):
                    tc_errs = validate_tool_call_strict(tc, allowed_tools, mode)
                    errs.extend(tc_errs)
                    if not tc_errs:
                        pending_calls.append((tc["name"], tc["arguments"]))
                        if tc["name"] == "onto_oracle":
                            verb = str(tc["arguments"].get("verb") or "")
                            a_str = str(tc["arguments"].get("args") or "").strip()
                            pending_oracle_verbs.append((verb, a_str))
                            if verb == "note":
                                note_calls_issued += 1
                            if mode == "memory_oracle":
                                if verb == "ask":
                                    sm = re.match(r"^show\s+([A-Za-z0-9_.-]+)\b", a_str)
                                    if sm and sm.group(1) not in prior_ctx:
                                        errs.append(f"memory_oracle_unseen_show_episode:{sm.group(1)}")
                                elif verb == "note":
                                    dsl_arg = str(tc["arguments"].get("dsl") or tc["arguments"].get("args") or "")
                                    # TEMPORAL & VERBATIM GATE: verify RIGHT NOW against ALREADY-SHOWN episodes!
                                    parsed_nodes, perrs = parse_mem_note_nodes(dsl_arg)
                                    errs.extend(perrs)
                                    if not parsed_nodes and not perrs:
                                        errs.append("memory_oracle_note_no_grounded_nodes")
                                    for _nid, quote_txt, ep_id, lno in parsed_nodes:
                                        ep_lines = shown_episode_lines.get(ep_id)
                                        if ep_lines is None:
                                            errs.append(f"memory_oracle_note_before_show_episode:{ep_id}")
                                        elif lno not in ep_lines:
                                            errs.append(f"memory_oracle_note_before_show_line:{ep_id}:L{lno}")
                                        else:
                                            shown_body = ep_lines[lno]
                                            q_strip = quote_txt.strip()
                                            if not q_strip or (len(q_strip) < 8 and q_strip != shown_body.strip()):
                                                errs.append(f"memory_oracle_note_quote_too_short:{ep_id}:L{lno}")
                                            elif quote_txt not in shown_body:
                                                errs.append(f"memory_oracle_note_non_verbatim_claim:{ep_id}:L{lno}")
                                            if arch == "lme_single-session-assistant" and not re.match(
                                                r"^(?:\[[^\]]+\]\s*)?assistant:", shown_body, re.I
                                            ):
                                                errs.append(f"memory_oracle_assistant_q_cited_non_assistant:{ep_id}:L{lno}")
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
                reads_at_final_content = {k: list(v) for k, v in successful_reads.items()}
            elif not tcs:
                errs.append(f"empty_assistant_turn_{mi}")
        elif role == "tool":
            tname = str(m.get("name", "")).strip()
            tout = str(m.get("content", ""))
            if tname == "bash":
                errs.append("forbidden_tool_bash")
            elif tname not in allowed_tools:
                errs.append(f"disallowed_tool_response:{tname}")
            if pending_calls:
                pending_calls.pop(0)
            else:
                errs.append(f"orphan_tool_response_turn_{mi}:{tname}")

            if tname == "read_file":
                if READ_FILE_ERROR_RE.match(tout or ""):
                    if mode in ("spec_plan", "spec_plan_repair"):
                        errs.append("spec_plan_failed_read_file_output")
                else:
                    parsed_rf = parse_successful_read_file(tout)
                    if parsed_rf is None:
                        if mode in ("spec_plan", "spec_plan_repair"):
                            errs.append("spec_plan_invalid_read_file_output")
                    else:
                        raw_p, rel_p, s1, e1, tot, slines, body = parsed_rf
                        entry = (s1, e1, tot, slines, body)
                        successful_reads.setdefault(rel_p, []).append(entry)
                        if raw_p != rel_p:
                            successful_reads.setdefault(raw_p, []).append(entry)

            if tname == "onto_oracle":
                if pending_oracle_verbs:
                    pverb, pargs = pending_oracle_verbs.pop(0)
                    if pverb == "note":
                        if not tout.startswith("RECORDED OK\n"):
                            errs.append("onto_oracle_note_output_not_plugin_format")
                        else:
                            try:
                                rcpt_obj = json.loads(tout.split("\n", 1)[1])
                                if not isinstance(rcpt_obj, dict) or "verdict" not in rcpt_obj:
                                    errs.append("onto_oracle_note_receipt_invalid_json_schema")
                                else:
                                    note_receipts_verified += 1
                            except json.JSONDecodeError:
                                errs.append("onto_oracle_note_receipt_not_json")
                    elif mode == "memory_oracle" and pverb == "ask" and pargs == "absent":
                        if "- SEARCH " not in tout and "ZERO_HITS:" not in tout:
                            empty_absent_responses += 1
                if mode == "memory_oracle":
                    if "_abs" in tout or re.search(r"\banswer_[0-9a-f]+", tout):
                        errs.append("memory_oracle_session_id_label_leak_in_tool")
                    parsed_show = parse_show_episode(tout)
                    if parsed_show is not None:
                        ep_id, lmap = parsed_show
                        shown_episode_lines.setdefault(ep_id, {}).update(lmap)

            visible_so_far.append(tout)
            tool_outputs_all.append(tout)
            segments.append({
                "role": "tool",
                "text": f"{v2.MESSAGE_TOOL}{tname}{v2.CONTENT_TEXT}{tout}{v2.END_MESSAGE}",
                "train": False,
            })
        else:
            errs.append(f"unknown_role:{role!r}")

    # Terminal tool-response & receipt gates (NO unsatisfied pending calls or notes allowed!)
    if pending_calls:
        errs.append(f"unsatisfied_pending_tool_calls:{len(pending_calls)}")
    if pending_oracle_verbs:
        errs.append(f"unsatisfied_pending_oracle_verbs:{[v for v, _ in pending_oracle_verbs]}")
    if note_calls_issued != note_receipts_verified:
        errs.append(f"missing_note_receipts:issued={note_calls_issued},verified={note_receipts_verified}")

    # Mode-specific discipline & real grounding gates (NEVER trust `oracle_verified=True` blindly!)
    all_tool_blob = "\n".join(tool_outputs_all)
    if mode in ("spec_plan", "spec_plan_repair"):
        if not raw.get("oracle_verified", False):
            errs.append("spec_plan_unverified")
        dsl_nodes = re.findall(r"(?m)^@[A-Za-z0-9_]+\s*=", final_content)
        if len(dsl_nodes) < 3:
            errs.append("spec_plan_insufficient_dsl")
        if total_tool_calls == 0 or len(all_tool_blob.strip()) < 80 or not reads_at_final_content:
            errs.append("spec_plan_missing_real_tool_evidence")
        # Every declared `@node = kind("...", <file:L#|file::sym>)` MUST be covered by a PRIOR successful `read_file`
        # of that EXACT file path whose read range & visible lines cover `L#` (NO failed reads, NO basename substring match!).
        anchor_matches = re.findall(
            r'(?m)^@[A-Za-z0-9_]+\s*=\s*[a-z_]+\(\s*"(?:\\.|[^"\\])*"\s*,\s*(.+?)\s*\)\s*$',
            final_content,
        )
        if len(anchor_matches) < len(dsl_nodes):
            errs.append("spec_plan_unanchored_dsl_node")
        for anc in anchor_matches:
            anc = anc.strip()
            if ":L" in anc:
                file_part, lpart = anc.rsplit(":L", 1)
                file_part = file_part.strip()
                if not file_part or not re.fullmatch(r"\d+", lpart.strip()):
                    errs.append(f"spec_plan_invalid_line_anchor:{anc}")
                    continue
                lnum = int(lpart.strip())
                norm_file = normalize_repo_path(file_part)
                ranges = reads_at_final_content.get(norm_file) or reads_at_final_content.get(file_part)
                if not ranges:
                    errs.append(f"spec_plan_unread_anchor_file:{file_part}")
                elif not any(
                    1 <= s1 <= lnum <= e1 <= tot and lnum in slines
                    for s1, e1, tot, slines, _ in ranges
                ):
                    errs.append(f"spec_plan_uncovered_anchor_line:{file_part}:L{lnum}")
            elif "::" in anc:
                file_part, sym = anc.split("::", 1)
                file_part = file_part.strip()
                sym = sym.strip()
                if not file_part or not sym:
                    errs.append(f"spec_plan_invalid_symbol_anchor:{anc}")
                    continue
                norm_file = normalize_repo_path(file_part)
                ranges = reads_at_final_content.get(norm_file) or reads_at_final_content.get(file_part)
                if not ranges:
                    errs.append(f"spec_plan_unread_anchor_file:{file_part}")
                elif not any(sym in body for _, _, _, _, body in ranges):
                    errs.append(f"spec_plan_unobserved_anchor_symbol:{anc}")
            else:
                errs.append(f"spec_plan_unanchored_format:{anc}")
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
        if empty_absent_responses > 0 and re.search(
            r"\b(confirmed|verified|proof|certificate)\b",
            final_content + " " + last_thinking,
            re.I,
        ):
            errs.append("memory_oracle_false_absence_confirmation")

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


def grouped_train_val_split(
    records: list[dict[str, Any]],
    val_frac: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group-disjoint train/val split:
    - Non-memory SWE rows are grouped by `archetype` so ZERO SWE archetypes leak across train and val!
    - Memory rows are stratified by `(archetype, verdict)` and split by unique question/id.
    """
    rng = random.Random(seed)
    swe_rows = [r for r in records if r["mode"] != "memory_oracle"]
    mem_rows = [r for r in records if r["mode"] == "memory_oracle"]

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []

    # 1. Group SWE rows strictly by archetype (so clean/buggy twins & same-archetype variants stay on ONE side)
    by_arch: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in swe_rows:
        by_arch[r["archetype"]].append(r)
    arches = sorted(by_arch.keys())
    rng.shuffle(arches)
    target_swe_val = max(1, round(len(swe_rows) * val_frac)) if swe_rows else 0
    swe_val_cnt = 0
    for arch in arches:
        grp = by_arch[arch]
        if swe_val_cnt < target_swe_val and (swe_val_cnt == 0 or swe_val_cnt + len(grp) <= target_swe_val + 2):
            val.extend(grp)
            swe_val_cnt += len(grp)
        else:
            train.extend(grp)

    # 2. Stratify memory rows by archetype (each row is an independent question_id)
    by_mem: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in mem_rows:
        by_mem[r["archetype"]].append(r)
    for arch in sorted(by_mem.keys()):
        grp = list(by_mem[arch])
        rng.shuffle(grp)
        nv = max(1, round(len(grp) * val_frac)) if len(grp) >= 5 else (1 if len(grp) >= 3 and arch.endswith("_abs") else 0)
        val.extend(grp[:nv])
        train.extend(grp[nv:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def tokenize_with_gguf(in_jsonl: Path, out_jsonl: Path, exp_lab_root: Path, max_bpe: int, expected_rows: int) -> dict[str, Any]:
    """Run exact GGUF BPE tokenizer (`tokenize_segments`) and assert EOS + length budget on every row."""
    cmd = [
        "cargo", "run", "--release", "--quiet", "--example", "tokenize_segments", "--",
        "--model", str(v2.DEFAULT_GGUF),
        "--in", str(in_jsonl),
        "--out", str(out_jsonl),
        "--max-len", str(max_bpe),
    ]
    res = subprocess.run(cmd, cwd=str(exp_lab_root), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"tokenize_segments failed ({res.returncode}): {res.stderr.strip()}")

    lengths: list[int] = []
    sup_lengths: list[int] = []
    buckets: collections.Counter[str] = collections.Counter()
    eos_ok = 0
    final_text_ok = 0
    exceeding = 0
    for lno, line in enumerate(out_jsonl.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        ids = obj["input_ids"]
        lbs = obj["labels"]
        n = len(ids)
        nsup = sum(1 for x in lbs if x != -100)
        lengths.append(n)
        sup_lengths.append(nsup)
        buckets[token_bucket(n)] += 1
        if ids and ids[-1] == v2.EOS_TOKEN_ID and lbs[-1] == v2.EOS_TOKEN_ID:
            eos_ok += 1
        else:
            raise RuntimeError(f"{out_jsonl.name}:{lno}: missing supervised EOS {v2.EOS_TOKEN_ID}")
        # Token 200001 = <|content_text|> supervised in final assistant text
        if any(tok == 200001 and lb == 200001 for tok, lb in zip(ids, lbs)):
            final_text_ok += 1
        if n > max_bpe:
            exceeding += 1
    if len(lengths) != expected_rows:
        raise RuntimeError(
            f"{out_jsonl.name}: tokenize_segments kept {len(lengths)}/{expected_rows} rows "
            f"({expected_rows - len(lengths)} dropped for exceeding --max-len {max_bpe})!"
        )
    lengths.sort()
    n_rows = len(lengths)
    return {
        "rows": n_rows,
        "min_bpe_tokens": lengths[0] if lengths else 0,
        "p50_bpe_tokens": lengths[n_rows // 2] if lengths else 0,
        "max_bpe_tokens": lengths[-1] if lengths else 0,
        "max_supervised_bpe_tokens": max(sup_lengths) if sup_lengths else 0,
        "eos_verified_rows": eos_ok,
        "final_text_supervised_rows": final_text_ok,
        "rows_exceeding_max_bpe": exceeding,
        "exact_bpe_buckets": {k: buckets[k] for k in ("<4K", "4K-8K", "8K-12K", "12K-16K", "16K+")},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile Unified Oracle-Wielder v3 dataset.")
    ap.add_argument("--v2-dir", type=Path, default=DEFAULT_V2_DIR)
    ap.add_argument("--v3-dir", type=Path, default=DEFAULT_V3_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--effort", type=str, default="0.50")
    ap.add_argument("--max-bpe", type=int, default=11264, help="Hard max exact BPE tokens per row (matching train_ilora.py)")
    ap.add_argument("--skip-tokenize", action="store_true")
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

    train, val = grouped_train_val_split(valid, val_frac=args.val_frac, seed=args.seed)
    swe_train_arches = {r["archetype"] for r in train if r["mode"] != "memory_oracle"}
    swe_val_arches = {r["archetype"] for r in val if r["mode"] != "memory_oracle"}
    assert not (swe_train_arches & swe_val_arches), f"SWE archetype split leak: {swe_train_arches & swe_val_arches}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fn, bucket in (("train.jsonl", train), ("val.jsonl", val)):
        with (args.out_dir / fn).open("w", encoding="utf-8") as fh:
            for r in bucket:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (args.out_dir / "rejected.jsonl").open("w", encoding="utf-8") as fh:
        for r in rejected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    bpe_stats: dict[str, Any] = {}
    if not args.skip_tokenize:
        exp_lab_root = Path(__file__).resolve().parents[2]
        bpe_stats["train"] = tokenize_with_gguf(args.out_dir / "train.jsonl", args.out_dir / "train_tok.jsonl", exp_lab_root, args.max_bpe, len(train))
        bpe_stats["val"] = tokenize_with_gguf(args.out_dir / "val.jsonl", args.out_dir / "val_tok.jsonl", exp_lab_root, args.max_bpe, len(val))
        if bpe_stats["train"]["rows_exceeding_max_bpe"] > 0 or bpe_stats["val"]["rows_exceeding_max_bpe"] > 0:
            raise RuntimeError(
                f"exact BPE rows exceed --max-bpe {args.max_bpe}: "
                f"train={bpe_stats['train']['rows_exceeding_max_bpe']} val={bpe_stats['val']['rows_exceeding_max_bpe']}"
            )

    turn_hist = collections.Counter(r["assistant_turns"] for r in valid)
    base_report = v2.build_coverage_report(shard_paths, total_rows, valid, rejected, train, val, gguf_check)
    base_report["assistant_turn_histogram"] = {str(k): turn_hist[k] for k in sorted(turn_hist)}
    base_report["swe_archetype_split_overlap"] = sorted(swe_train_arches & swe_val_arches)
    base_report["exact_bpe_stats"] = bpe_stats
    base_report["lme_holdout_guard"] = {
        "holdout_qids_excluded": len(holdout_qids),
        "eval_gold_sids_excluded": len(eval_gold_sids),
    }

    (args.out_dir / "coverage_report.json").write_text(json.dumps(base_report, indent=2) + "\n", encoding="utf-8")
    v2.print_coverage_report(base_report)
    print(f"Exact BPE:     {json.dumps(bpe_stats)}")
    print(f"Turn hist:     {base_report['assistant_turn_histogram']}")
    print(f"SWE overlap:   {base_report['swe_archetype_split_overlap']}")
    print(f"LME guard:     {base_report['lme_holdout_guard']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
