#!/usr/bin/env python3
"""Canonical Unified Oracle-Wielder v2 dataset compiler, contamination gate,
and Inkling 2 Mini wire-format / token verifier.

100% wire-format parity with `inkarus`:
  - Framing (`crates/kernel/src/format.rs`):
      <|message_system|>tool_declare<|content_xml|>{tool_list_json}<|end_message|>
      <|message_system|><|content_text|>{system}<|end_message|>
      <|message_user|><|content_text|>{user}<|end_message|>
      <|message_model|><|content_thinking|>{think}<|end_message|>
      <|message_model|><|content_invoke_tool_json|>{call_json}<|end_message|><|content_model_end_sampling|>
      <|message_tool|>{tool_name}<|content_text|>{output}<|end_message|>
      <|message_model|><|content_thinking|>{think}<|end_message|>
      <|message_model|><|content_text|>{answer}<|end_message|><|content_model_end_sampling|>
  - Tool schema (`crates/kernel/src/tools.rs`, `crates/kernel/src/perms.rs`,
    `plugins/fs-tools/src/lib.rs`, `plugins/fs-tools/src/ast.rs`,
    `plugins/onto-oracle/src/lib.rs`):
      Strictly read-only `FRESH_SIDE_TOOLS` (`read_file`, `ast_grep`, `onto_oracle`)
      in exact `TRAINED_ORDER` + registration order, keys sorted at every JSON level.
  - Unmasked `<think>` supervision: every assistant segment (`thinking`, `tool_call`,
    `text`, plus turn-ending `<|content_model_end_sampling|>` EOS `200006`) is marked
    `train: true` in `segments`, while `tools` / `system` / `user` / `tool` are `train: false`.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import struct
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# =============================================================================
# 1. Exact Inkling 2 Mini / `inkarus` Wire-Format Constants
#    Verified against `/Users/tima/inkarus/crates/kernel/src/format.rs` and
#    `/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf`.
# =============================================================================

MESSAGE_USER = "<|message_user|>"
MESSAGE_MODEL = "<|message_model|>"
MESSAGE_SYSTEM = "<|message_system|>"
MESSAGE_TOOL = "<|message_tool|>"
CONTENT_TEXT = "<|content_text|>"
CONTENT_THINKING = "<|content_thinking|>"
CONTENT_XML = "<|content_xml|>"
CONTENT_TOOL_JSON = "<|content_invoke_tool_json|>"
END_MESSAGE = "<|end_message|>"
END_SAMPLING = "<|content_model_end_sampling|>"

REQUIRED_SPECIAL_TOKENS: tuple[str, ...] = (
    MESSAGE_SYSTEM,
    MESSAGE_USER,
    MESSAGE_MODEL,
    MESSAGE_TOOL,
    CONTENT_TEXT,
    CONTENT_THINKING,
    CONTENT_XML,
    CONTENT_TOOL_JSON,
    END_MESSAGE,
    END_SAMPLING,
)

# Verified against `TML-d24-varloop-research-Q8_HYBRID.gguf` (`token_type == 3`).
EXPECTED_SPECIAL_TOKEN_IDS: dict[str, int] = {
    "<|endoftext|>": 199999,
    MESSAGE_USER: 200000,
    MESSAGE_MODEL: 200001,
    MESSAGE_SYSTEM: 200002,
    MESSAGE_TOOL: 200003,
    CONTENT_TEXT: 200004,
    "<|content_image|>": 200005,
    END_SAMPLING: 200006,
    CONTENT_THINKING: 200008,
    END_MESSAGE: 200010,
    "<|content_tool_error|>": 200022,
    CONTENT_XML: 200024,
    "<|begin_of_text|>": 200028,
    CONTENT_TOOL_JSON: 200049,
    "<|content_invoke_tool_text|>": 200057,
}

# Non-existent / legacy tokens that must NEVER appear in compiled framing.
FORBIDDEN_FRAMING_TOKENS: tuple[str, ...] = (
    "<|end_turn|>",
    "<|content_declare_tools|>",
    "<|message_tool_response|>",
)

EOS_TOKEN_ID = 200006
END_MESSAGE_TOKEN_ID = 200010
THINKING_TOKEN_ID = 200008

DEFAULT_INPUT_DIR = Path("/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench/unified_oracle_v2")
DEFAULT_OUT_DIR = DEFAULT_INPUT_DIR / "compiled"
DEFAULT_GGUF = Path("/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf")

# =============================================================================
# 2. Exact `inkarus` Tool Specs & Prompts
# =============================================================================

ONTO_ORACLE_TOOL_DESCRIPTION = (
    "Query, record, and verify a grounded code ontology & proof graph using the 4-verb "
    "onto-oracle engine (`ask`, `note`, `check`; `init` runs automatically). Use `ask` for "
    "`boundaries [file ...]`, `files [pat]`, `symbols [pat]`, `locks [pat]`, `plan --json`, "
    "`status`, `assumptions`, `diff`, `checklist`, or `<file_or_symbol>` (<=599t worker packet); "
    "`note` with `dsl` to record anchored bugs/invariants/constraints/assumptions/plans "
    "(`@id = kind(\"text\", path:L#)` and `@a -rel-> @b`); and `check` with `args` like "
    "`--cmd '<test_cmd>' --nodes b_1,inv_1` to verify proofs and print the JSON Verification Receipt."
)

SPEC_PLAN_PROMPT = (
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
    "Every node MUST carry a valid non-blank file:L# or file::symbol anchor, every edge endpoint MUST be declared above, and `depends_on` edges MUST be acyclic.\n"
    "Output ONLY the grounded DSL lines (no code patches)."
)

SPOT2_PROMPT = (
    "You are an independent, read-only adversarial reviewer (7-Skeptic Sheriff). "
    "YOU CANNOT APPROVE OR STAMP GREEN — `onto-oracle` and executed tests are the sole pass/fail gate. "
    "Your ONLY job on `UNKNOWN_SURFACES` is to hunt for possible deviations from `ORIGINAL USER REQUEST` and output extra files/obligations + extra executable checks/counterexamples.\n"
    "READ-ONLY SANDBOX (NO bash): use `onto_oracle` (`verb = \"ask\"`) FIRST as a structural shortcut — `boundaries <f1> [f2 ...]` (hidden outside callers/callees/untested public entries/async edges), `<file>` (targeted worker packet), `locks` (sync & async boundaries), `assumptions`, `checklist`, `files`, `symbols` — then inspect only the targeted lines via `read_file` or `ast_grep`. Batch reads cleanly (typically 2–6 calls).\n\n"
    "Audit strictly through 7 domain-agnostic lenses:\n"
    "1. 1:1 REQUIREMENT MATRIX (MANDATORY): Check EVERY listed requirement, public method, CLI subcommand (including exact output contents, not just headers), HTTP endpoint, and error code in `ORIGINAL USER REQUEST` against the actual implementation.\n"
    "2. PUBLIC_API_BOUNDARY_LEAKS: Are invariants enforced at the true underlying public struct/builder/constructor boundary — OR hacked around only inside one high-level caller so direct callers (including default/zero-initialized structs) still fail? Never assume a public type/function is only called by existing internal callers (closed-world fallacy), and never excuse a zero/default-initialized newly-added struct field as \"fail-safe over-retention/over-inclusion\" when a dual resource/bound/eviction invariant exists — any `public_struct_field_added:*` surface MUST prove direct `PublicFn(items, DefaultStruct{})` callers preserve BOTH safety and resource bounds.\n"
    "3. MULTI-OPERATION BOUNDARIES & RESOURCE BOUNDS: Hand-step (a) `N>=2` concurrent/stacked pending operations on the same entity/key (including intermediate deletions/overwrites, partial completion of the first, and a follow-up cleanup/refresh pass before the second completes), (b) direct default-struct callers, (c) `M=100` obsolete items with no active readers.\n"
    "4. STATE_AND_UNWIND: Are errors, cancellations, evictions, and partial failures cleanly unwound?\n"
    "5. CONCURRENCY_AND_ORDERING: Are locks, shared mutable state, and deterministic tie-breaks sound?\n"
    "6. REGRESSION_AND_SIDE_EFFECTS: Any broken existing callers, imports, or passing tests?\n"
    "7. ORACLE_UNKNOWN_SURFACES: Remember `ANCHORED_LINE` means ONLY that a line exists on disk — NEVER treat it as behavioral proof. Inspect every `UNKNOWN_SURFACES` item and propose an executable check for any untested path.\n\n"
    "No style nitpicks. Cite concrete `file:line` evidence for every item checked, then end with EXACTLY one structured disposition:\n"
    "- `VERDICT: ACTION_REQUIRED` (or `VERDICT: RED`) followed by:\n"
    "  (a) numbered blocking defects (`file:line` + why it breaks + exact fix),\n"
    "  (b) `EXTRA_FILES_OR_OBLIGATIONS:` any untouched files or missing `@req_*`/`@inv_*`/`@a_*` contracts to add, and\n"
    "  (c) `EXTRA_CHECKS:` concrete executable test cases / counterexample probes the builder MUST add and run.\n"
    "- `VERDICT: NO_DEVIATIONS_FOUND` ONLY if you verified every requirement, public API boundary, and `UNKNOWN_SURFACES` item with `file:line` citations and found zero deviations or missing checks (advisory only — never closes oracle obligations)."
)

# `TRAINED_ORDER` from `/Users/tima/inkarus/crates/kernel/src/tools.rs`
TRAINED_ORDER: tuple[str, ...] = ("plan", "read_file", "edit_file", "write_file", "bash", "python_exec")

# Strict read-only side-task tool allowlist (ZERO `bash`).
ALLOWED_TOOLS: frozenset[str] = frozenset({"onto_oracle", "read_file", "ast_grep"})


@dataclass(frozen=True)
class ToolParamSpec:
    name: str
    ty: str  # "string" | "integer" | "boolean"
    description: str
    required: bool


@dataclass(frozen=True)
class ToolSpecDef:
    name: str
    description: str
    params: tuple[ToolParamSpec, ...]


def canonical_side_tool_specs(wording: str = "trained") -> list[ToolSpecDef]:
    """Return exact `inkarus` `FRESH_SIDE_TOOLS` specs in kernel registration order:
    `read_file` (TRAINED_ORDER idx 1), `ast_grep` (fs-tools), `onto_oracle` (onto-oracle).
    """
    if wording == "host":
        rf_desc = "Read a file (or 1-indexed line range) with line numbers."
        path_desc = "Path relative to the working directory or absolute path"
    elif wording == "trained":
        rf_desc = "Read a file (or 1-indexed line range) inside the task container (/app) with line numbers."
        path_desc = "Path relative to /app or absolute path inside container"
    else:
        raise ValueError(f"unsupported wording {wording!r}; expected 'trained' or 'host'")

    specs = [
        ToolSpecDef(
            name="read_file",
            description=rf_desc,
            params=(
                ToolParamSpec("path", "string", path_desc, True),
                ToolParamSpec("start_line", "integer", "Optional 1-indexed start line", False),
                ToolParamSpec("end_line", "integer", "Optional 1-indexed inclusive end line", False),
            ),
        ),
        ToolSpecDef(
            name="ast_grep",
            description=(
                "Structural tree-sitter code search (never matches inside comments/strings). "
                "Use `$NAME` for one AST node and `$$$NAME` for zero or more nodes. "
                "Supports rust, python, javascript, typescript, tsx, go, c, cpp, bash."
            ),
            params=(
                ToolParamSpec(
                    "pattern",
                    "string",
                    "ast-grep structural pattern (e.g. `fn $F($$$A) -> $R` or `$OBJ.method($$$ARGS)`)",
                    True,
                ),
                ToolParamSpec(
                    "path",
                    "string",
                    "Optional file or directory relative to cwd (default: workspace root)",
                    False,
                ),
                ToolParamSpec(
                    "lang",
                    "string",
                    "Optional language override (rust|python|javascript|typescript|tsx|go|c|cpp|bash)",
                    False,
                ),
                ToolParamSpec(
                    "limit",
                    "integer",
                    "Optional max matches (default 60, max 300)",
                    False,
                ),
            ),
        ),
        ToolSpecDef(
            name="onto_oracle",
            description=ONTO_ORACLE_TOOL_DESCRIPTION,
            params=(
                ToolParamSpec("verb", "string", "Operation: `ask`, `note`, `check` (or `init`).", True),
                ToolParamSpec(
                    "args",
                    "string",
                    "Arguments for the verb (e.g. `plan --json`, `status`, `assumptions`, `diff`, `checklist`, `path/to/file.rs`, or `--cmd 'pytest -q' --nodes b_1,inv_1`).",
                    False,
                ),
                ToolParamSpec(
                    "dsl",
                    "string",
                    'Multiline grounded ontology DSL for `verb = "note"`.',
                    False,
                ),
            ),
        ),
    ]
    specs.sort(key=lambda s: TRAINED_ORDER.index(s.name) if s.name in TRAINED_ORDER else len(TRAINED_ORDER))
    return specs


def _js(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def tool_list_json(specs: list[ToolSpecDef]) -> str:
    """Byte-identical to `/Users/tima/inkarus/crates/kernel/src/tools.rs::tool_list_json`.
    Keys sorted at every level; `required` preserves parameter declaration order.
    """
    items: list[str] = []
    for s in specs:
        props_sorted = sorted(s.params, key=lambda p: p.name)
        props = ",".join(
            f'{_js(p.name)}:{{"description":{_js(p.description)},"type":{_js(p.ty)}}}'
            for p in props_sorted
        )
        required = ",".join(_js(p.name) for p in s.params if p.required)
        items.append(
            f'{{"description":{_js(s.description)},"name":{_js(s.name)},'
            f'"parameters":{{"properties":{{{props}}},"required":[{required}],"type":"object"}},"type":"function"}}'
        )
    return "[" + ",".join(items) + "]"


# =============================================================================
# 3. Hard Zero-Contamination Gate (Clean 8 + DQ Eval Suite)
# =============================================================================

CONTAMINATION_TERMS: tuple[str, ...] = (
    "mvcc-lsm-compaction",
    "mvcc_lsm",
    "FlushBuilder",
    "SnapshotContext",
    "LsmDb",
    "wal-recovery-ordering",
    "wal_recovery",
    "aiomonitor",
    "actionlint",
    "scc-bounded-memory-spilling",
    "drizzle-orm",
    "termenv",
    "valibot",
    "lb2_retry",
    "lb2_interval",
    "lb2_log_triage",
)

_CONTAMINATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (term, re.compile(re.escape(term), re.IGNORECASE)) for term in CONTAMINATION_TERMS
)


def find_contamination(text: str) -> list[str]:
    """Return every Clean 8 / DQ eval task ID or symbol matched in `text`."""
    hits: list[str] = []
    for term, pat in _CONTAMINATION_PATTERNS:
        if pat.search(text):
            hits.append(term)
    return hits


# =============================================================================
# 4. Schema Normalization & Strict Validation
# =============================================================================

# Matches anchored DSL node definitions:
#   @b_1 = bug("root cause", path/to/file.rs:L42)
#   @inv_1 = invariant("desc", path/to/file.go:10-20)
#   @p_1 = plan("contract", src/lib.rs::MyStruct)
DSL_NODE_LINE_RE = re.compile(
    r"^\s*@[A-Za-z0-9_.:-]+\s*=\s*[A-Za-z_][A-Za-z0-9_]*\s*\("
    r".*,\s*[^\s,)]+(?::L?\d+(?:-L?\d+)?|::[A-Za-z_][A-Za-z0-9_:]*)\s*\)\s*$"
)

VERDICT_LINE_RE = re.compile(r"VERDICT\s*:\s*([A-Za-z0-9_]+)", re.IGNORECASE)
TYPED_REVIEW_HEADER = "## TYPED REVIEW INPUT (JSON)"
TYPED_REVIEW_FENCE_RE = re.compile(
    r"##\s*TYPED\s+REVIEW\s+INPUT\s*\(JSON\)\s*\n+```(?:json)?\s*\n(.*?)\n```",
    re.DOTALL,
)

REQUIRED_TOOL_PARAMS: dict[str, tuple[str, ...]] = {
    "onto_oracle": ("verb",),
    "read_file": ("path",),
    "ast_grep": ("pattern",),
}

ALLOWED_ORACLE_VERBS: frozenset[str] = frozenset({"ask", "note", "check", "init"})

SPECIAL_TOKEN_SCAN_RE = re.compile(r"<\|[a-zA-Z0-9_]+\|>")


@dataclass
class ToolCallItem:
    name: str
    arguments: dict[str, Any]


@dataclass
class AssistantTurn:
    thinking: str
    tool_calls: list[ToolCallItem] = field(default_factory=list)
    text: str = ""


@dataclass
class ToolResultItem:
    name: str
    content: str


@dataclass
class NormalizedTrajectory:
    row_id: str
    mode: str
    lang: str
    verdict: str
    archetype: str
    oracle_verified: bool
    system: str
    user_prompt: str
    events: list[AssistantTurn | ToolResultItem]


def _parse_tool_call(raw: Any, ctx: str) -> tuple[ToolCallItem | None, str | None]:
    if not isinstance(raw, dict):
        return None, f"{ctx}: tool call must be an object"
    # Support both flat {"name", "arguments"} and OpenAI {"function": {"name", "arguments"}}
    fn = raw.get("function") if isinstance(raw.get("function"), dict) else raw
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return None, f"{ctx}: tool call missing non-empty string 'name'"
    name = name.strip()
    args_raw = fn.get("arguments")
    if args_raw is None:
        args_raw = fn.get("args", fn.get("parameters", {}))
    if isinstance(args_raw, str):
        try:
            args_raw = json.loads(args_raw)
        except json.JSONDecodeError as exc:
            return None, f"{ctx}: tool call '{name}' arguments not valid JSON ({exc})"
    if not isinstance(args_raw, dict):
        return None, f"{ctx}: tool call '{name}' arguments must be a JSON object"
    return ToolCallItem(name=name, arguments=args_raw), None


def _extract_thinking(msg: dict[str, Any]) -> str:
    for key in ("thinking", "reasoning", "thought"):
        val = msg.get(key)
        if isinstance(val, str):
            return val
    return ""


def _extract_text(msg: dict[str, Any]) -> str:
    for key in ("text", "content", "answer"):
        val = msg.get(key)
        if isinstance(val, str):
            return val
    return ""


def normalize_row(row: dict[str, Any], default_effort: str, src_label: str) -> tuple[NormalizedTrajectory | None, list[str]]:
    errors: list[str] = []
    if not isinstance(row, dict):
        return None, [f"{src_label}: row is not a JSON object"]

    row_id = str(row.get("id") or row.get("task_id") or row.get("case_id") or "").strip()
    if not row_id:
        errors.append("missing_id: row requires non-empty 'id' (or 'task_id')")

    mode = str(row.get("mode") or "").strip().lower()
    if mode not in ("spec_plan", "sheriff_spot2"):
        errors.append(f"invalid_mode: expected 'spec_plan' or 'sheriff_spot2', got {mode!r}")

    lang = str(row.get("lang") or row.get("language") or "unknown").strip().lower() or "unknown"
    archetype = str(row.get("archetype") or row.get("category") or "unspecified").strip() or "unspecified"
    oracle_verified = row.get("oracle_verified") is True

    system = str(row.get("system") or f"Thinking effort level: {default_effort}").strip()
    user_prompt = str(row.get("user_prompt") or row.get("prompt") or "").strip()
    events: list[AssistantTurn | ToolResultItem] = []

    raw_seq = row.get("messages") if isinstance(row.get("messages"), list) else row.get("turns")
    if not isinstance(raw_seq, list) or not raw_seq:
        errors.append("missing_turns: row requires non-empty 'messages' or 'turns' list")
        return None, errors

    for idx, item in enumerate(raw_seq):
        if not isinstance(item, dict):
            errors.append(f"turn_{idx}: entry must be an object")
            continue
        role = str(item.get("role") or "").strip().lower()
        if role == "system":
            txt = _extract_text(item).strip()
            if txt:
                system = txt
            continue
        if role == "user":
            txt = _extract_text(item).strip()
            if not user_prompt:
                user_prompt = txt
            else:
                errors.append(f"turn_{idx}: unexpected extra user turn inside single-request side task")
            continue
        if role in ("tool", "tool_result", "tool_response"):
            tname = str(item.get("name") or item.get("tool_name") or "").strip()
            tcontent = item.get("content")
            if tcontent is None:
                tcontent = item.get("output", "")
            if not tname:
                errors.append(f"turn_{idx}: tool result missing 'name'")
                continue
            events.append(ToolResultItem(name=tname, content=str(tcontent)))
            continue
        if role in ("assistant", "model", ""):
            thinking = _extract_thinking(item)
            text = _extract_text(item)
            calls_raw = item.get("tool_calls") or []
            if not isinstance(calls_raw, list):
                errors.append(f"turn_{idx}: 'tool_calls' must be a list")
                calls_raw = []
            parsed_calls: list[ToolCallItem] = []
            for ci, c_raw in enumerate(calls_raw):
                tc, err = _parse_tool_call(c_raw, f"turn_{idx}.tool_call_{ci}")
                if err:
                    errors.append(err)
                elif tc is not None:
                    parsed_calls.append(tc)
            events.append(AssistantTurn(thinking=thinking, tool_calls=parsed_calls, text=text))

            # Format B support: paired `tool_results` inside the same turn dict
            results_raw = item.get("tool_results")
            if isinstance(results_raw, list):
                for ri, r_raw in enumerate(results_raw):
                    if not isinstance(r_raw, dict):
                        errors.append(f"turn_{idx}.tool_result_{ri}: must be an object")
                        continue
                    rname = str(r_raw.get("name") or r_raw.get("tool_name") or "").strip()
                    rbody = r_raw.get("content")
                    if rbody is None:
                        rbody = r_raw.get("output", "")
                    if not rname:
                        errors.append(f"turn_{idx}.tool_result_{ri}: missing 'name'")
                        continue
                    events.append(ToolResultItem(name=rname, content=str(rbody)))
            continue
        errors.append(f"turn_{idx}: unknown role {role!r}")

    if not user_prompt:
        errors.append("missing_user_prompt: no user prompt found in 'user_prompt' or messages")

    verdict = str(row.get("verdict") or "").strip().upper()
    if mode == "spec_plan" and not verdict:
        verdict = "VERIFIED" if oracle_verified else "UNVERIFIED"

    if errors:
        return None, errors

    return (
        NormalizedTrajectory(
            row_id=row_id,
            mode=mode,
            lang=lang,
            verdict=verdict,
            archetype=archetype,
            oracle_verified=oracle_verified,
            system=system,
            user_prompt=user_prompt,
            events=events,
        ),
        [],
    )


def validate_typed_review_input(user_prompt: str) -> list[str]:
    errs: list[str] = []
    if TYPED_REVIEW_HEADER not in user_prompt:
        return [f"missing_typed_review_input: user prompt lacks {TYPED_REVIEW_HEADER!r}"]

    m = TYPED_REVIEW_FENCE_RE.search(user_prompt)
    if m:
        raw_json = m.group(1).strip()
    else:
        tail = user_prompt.split(TYPED_REVIEW_HEADER, 1)[1].strip()
        start = tail.find("{")
        if start < 0:
            return ["invalid_typed_review_input: no JSON object after ## TYPED REVIEW INPUT (JSON)"]
        raw_json = tail[start:]

    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return [f"invalid_typed_review_input_json: {exc}"]

    if not isinstance(payload, dict):
        return ["invalid_typed_review_input: parsed payload must be a JSON object"]
    if "revision" not in payload or not isinstance(payload["revision"], int) or isinstance(payload["revision"], bool):
        errs.append("invalid_typed_review_input: missing integer 'revision'")
    if "changed_paths" not in payload or not isinstance(payload["changed_paths"], list):
        errs.append("invalid_typed_review_input: missing list 'changed_paths'")
    if "diff" not in payload or not isinstance(payload["diff"], str):
        errs.append("invalid_typed_review_input: missing string 'diff'")
    if "receipt" in payload and payload["receipt"] is not None and not isinstance(payload["receipt"], dict):
        errs.append("invalid_typed_review_input: 'receipt' must be object or null")
    return errs


def validate_sheriff_verdict(final_text: str) -> tuple[str | None, list[str]]:
    errs: list[str] = []
    matches = [m.group(1).strip().upper() for m in VERDICT_LINE_RE.finditer(final_text)]
    if any(tok == "GREEN" for tok in matches):
        return None, ["forbidden_verdict_green: sheriff_spot2 must NEVER emit VERDICT: GREEN"]
    if not matches:
        return None, ["missing_verdict: sheriff_spot2 final text must end with VERDICT: ACTION_REQUIRED or VERDICT: NO_DEVIATIONS_FOUND"]

    last_tok = matches[-1]
    if last_tok not in ("ACTION_REQUIRED", "NO_DEVIATIONS_FOUND"):
        return None, [
            f"invalid_verdict: expected VERDICT: ACTION_REQUIRED or VERDICT: NO_DEVIATIONS_FOUND, got {last_tok!r}"
        ]

    # Require the final non-empty line to be the explicit VERDICT line (stripping optional markdown formatting).
    non_empty = [ln.strip() for ln in final_text.splitlines() if ln.strip()]
    if not non_empty:
        return None, ["empty_final_text: sheriff_spot2 final text is empty"]
    last_line_clean = non_empty[-1].strip("`*_ ")
    ends_with_verdict = bool(
        re.fullmatch(r"VERDICT\s*:\s*(?:ACTION_REQUIRED|NO_DEVIATIONS_FOUND)", last_line_clean, re.IGNORECASE)
    )
    if not ends_with_verdict:
        # Also allow SPOT2_PROMPT disposition block ONLY if VERDICT: ACTION_REQUIRED is followed by
        # structured blocking defects / EXTRA_FILES_OR_OBLIGATIONS / EXTRA_CHECKS and no conflicting verdict.
        last_match = list(VERDICT_LINE_RE.finditer(final_text))[-1]
        trailing = final_text[last_match.end() :]
        has_structured_tail = last_tok == "ACTION_REQUIRED" and (
            "EXTRA_CHECKS:" in trailing or "EXTRA_FILES_OR_OBLIGATIONS:" in trailing
        )
        if not has_structured_tail:
            errs.append(
                f"verdict_not_at_end: final non-empty line must be 'VERDICT: {last_tok}', got {non_empty[-1]!r}"
            )
    return last_tok, errs


def validate_trajectory(traj: NormalizedTrajectory, raw_blob: str) -> list[str]:
    errs: list[str] = []

    # 1. Hard zero-contamination gate
    contam = find_contamination(raw_blob)
    if contam:
        return [f"contamination_gate: forbidden eval term(s) matched: {', '.join(contam)}"]

    # 2. Check no raw Inkling control tokens leaked inside plain text payloads
    def _check_no_raw_specials(s: str, where: str) -> None:
        found = [tok for tok in SPECIAL_TOKEN_SCAN_RE.findall(s) if tok in EXPECTED_SPECIAL_TOKEN_IDS or tok in FORBIDDEN_FRAMING_TOKENS]
        if found:
            errs.append(f"raw_special_token_leak({where}): {sorted(set(found))}")

    _check_no_raw_specials(traj.system, "system")
    _check_no_raw_specials(traj.user_prompt, "user_prompt")

    # 3. Turn structure, tool discipline, and unmasked thinking
    assistant_turns: list[AssistantTurn] = []
    pending_tool_names: list[str] = []

    for idx, ev in enumerate(traj.events):
        if isinstance(ev, AssistantTurn):
            if pending_tool_names:
                errs.append(
                    f"turn_order: assistant turn at event {idx} arrived before tool result(s) for {pending_tool_names}"
                )
                pending_tool_names.clear()
            assistant_turns.append(ev)
            if not ev.thinking.strip():
                errs.append(f"empty_thinking: assistant turn #{len(assistant_turns)} has empty thinking")
            _check_no_raw_specials(ev.thinking, f"assistant_{len(assistant_turns)}_thinking")
            _check_no_raw_specials(ev.text, f"assistant_{len(assistant_turns)}_text")

            if not ev.tool_calls and not ev.text.strip():
                errs.append(f"empty_assistant_turn: assistant turn #{len(assistant_turns)} has neither tool_calls nor text")

            for tc in ev.tool_calls:
                low_name = tc.name.lower()
                if low_name in ("bash", "shell", "sh", "exec"):
                    errs.append(f"forbidden_tool_bash: assistant turn #{len(assistant_turns)} called {tc.name!r}")
                    continue
                if tc.name not in ALLOWED_TOOLS:
                    errs.append(
                        f"disallowed_tool: assistant turn #{len(assistant_turns)} called {tc.name!r} "
                        f"(allowed: {sorted(ALLOWED_TOOLS)})"
                    )
                    continue
                for req_p in REQUIRED_TOOL_PARAMS.get(tc.name, ()):
                    val = tc.arguments.get(req_p)
                    if val is None or (isinstance(val, str) and not val.strip()):
                        errs.append(
                            f"missing_tool_param: {tc.name} in turn #{len(assistant_turns)} missing required param {req_p!r}"
                        )
                if tc.name == "onto_oracle":
                    verb = str(tc.arguments.get("verb", "")).strip().lower()
                    if verb and verb not in ALLOWED_ORACLE_VERBS:
                        errs.append(f"invalid_oracle_verb: {verb!r} (expected one of {sorted(ALLOWED_ORACLE_VERBS)})")
                pending_tool_names.append(tc.name)
        else:
            _check_no_raw_specials(ev.content, f"tool_{ev.name}")
            if ev.name.lower() in ("bash", "shell", "sh", "exec") or ev.name not in ALLOWED_TOOLS:
                errs.append(f"disallowed_tool_result: tool result from disallowed tool {ev.name!r}")
            if not pending_tool_names:
                errs.append(f"orphan_tool_result: unexpected tool result for {ev.name!r} at event {idx}")
            else:
                expected = pending_tool_names.pop(0)
                if expected != ev.name:
                    errs.append(f"tool_result_mismatch: expected result for {expected!r}, got {ev.name!r}")

    if pending_tool_names:
        errs.append(f"dangling_tool_calls: trajectory ended with unanswered tool call(s): {pending_tool_names}")

    if not assistant_turns:
        errs.append("no_assistant_turns: trajectory contains 0 assistant turns")
        return errs

    final_turn = assistant_turns[-1]
    if final_turn.tool_calls:
        errs.append("final_turn_has_tool_calls: final assistant turn must emit final text without tool_calls")
    final_text = final_turn.text.strip()
    if not final_text:
        errs.append("empty_final_text: final assistant turn has empty text")
        return errs

    # 4. Mode-specific checks
    if traj.mode == "spec_plan":
        if not traj.oracle_verified:
            errs.append("spec_plan_unverified: mode 'spec_plan' requires oracle_verified == true")
        dsl_lines = [ln for ln in final_text.splitlines() if DSL_NODE_LINE_RE.match(ln)]
        if len(dsl_lines) < 5:
            errs.append(
                f"spec_plan_insufficient_dsl: found {len(dsl_lines)} grounded '@id = kind(..., file:L#)' lines (min 5)"
            )
    elif traj.mode == "sheriff_spot2":
        errs.extend(validate_typed_review_input(traj.user_prompt))
        parsed_verdict, v_errs = validate_sheriff_verdict(final_text)
        errs.extend(v_errs)
        if parsed_verdict:
            if traj.verdict and traj.verdict != parsed_verdict:
                errs.append(
                    f"verdict_mismatch: row metadata verdict={traj.verdict!r} != final text VERDICT: {parsed_verdict}"
                )
            traj.verdict = parsed_verdict

    return errs


# =============================================================================
# 5. Exact Inkling 2 Mini Renderer & Token Verifier
# =============================================================================

def estimate_tokens(text: str) -> int:
    """Fast deterministic token-count estimate (~3.6 chars/tok for code/JSON + special tokens)."""
    if not text:
        return 0
    specials = SPECIAL_TOKEN_SCAN_RE.findall(text)
    plain = SPECIAL_TOKEN_SCAN_RE.sub("", text)
    return len(specials) + max(1, math.ceil(len(plain) / 3.6)) if plain else len(specials)


def render_trajectory(
    traj: NormalizedTrajectory,
    tools_json_str: str,
) -> dict[str, Any]:
    """Render a validated trajectory into exact `inkarus` / Inkling 2 Mini wire format."""
    segments: list[dict[str, Any]] = []

    # 1. Tool declaration (`RegionKind::Tools` -> format.rs:179)
    segments.append({
        "role": "tools",
        "train": False,
        "text": f"{MESSAGE_SYSTEM}tool_declare{CONTENT_XML}{tools_json_str}{END_MESSAGE}",
    })

    # 2. System message (`RegionKind::System` -> format.rs:186)
    if traj.system:
        segments.append({
            "role": "system",
            "train": False,
            "text": f"{MESSAGE_SYSTEM}{CONTENT_TEXT}{traj.system}{END_MESSAGE}",
        })

    # 3. User prompt (`RegionKind::User` -> format.rs:181)
    segments.append({
        "role": "user",
        "train": False,
        "text": f"{MESSAGE_USER}{CONTENT_TEXT}{traj.user_prompt}{END_MESSAGE}",
    })

    tool_counts: collections.Counter[str] = collections.Counter()
    assistant_turns = 0
    thinking_tokens = 0
    supervised_tokens = 0

    for ev in traj.events:
        if isinstance(ev, AssistantTurn):
            assistant_turns += 1
            # Thinking section (ALWAYS unmasked: train=True)
            think_seg = f"{MESSAGE_MODEL}{CONTENT_THINKING}{ev.thinking}{END_MESSAGE}"
            segments.append({"role": "assistant_thinking", "train": True, "text": think_seg})
            t_est = estimate_tokens(think_seg)
            thinking_tokens += t_est
            supervised_tokens += t_est

            has_text = bool(ev.text.strip())
            n_calls = len(ev.tool_calls)

            # Optional assistant text before/without tool calls
            if has_text and n_calls == 0:
                txt_seg = f"{MESSAGE_MODEL}{CONTENT_TEXT}{ev.text}{END_MESSAGE}{END_SAMPLING}"
                segments.append({"role": "assistant_text", "train": True, "text": txt_seg})
                supervised_tokens += estimate_tokens(txt_seg)
            elif has_text and n_calls > 0:
                txt_seg = f"{MESSAGE_MODEL}{CONTENT_TEXT}{ev.text}{END_MESSAGE}"
                segments.append({"role": "assistant_text", "train": True, "text": txt_seg})
                supervised_tokens += estimate_tokens(txt_seg)

            # Tool call sections (`RegionKind::ToolCall` -> format.rs:188-198);
            # EOS `<|content_model_end_sampling|>` lands strictly on the last section of the turn.
            for ci, tc in enumerate(ev.tool_calls):
                tool_counts[tc.name] += 1
                is_last = ci == n_calls - 1
                payload = json.dumps(
                    {"name": tc.name, "arguments": tc.arguments},
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=False,
                )
                eos_s = END_SAMPLING if is_last else ""
                call_seg = f"{MESSAGE_MODEL}{CONTENT_TOOL_JSON}{payload}{END_MESSAGE}{eos_s}"
                segments.append({"role": "assistant_tool_call", "train": True, "text": call_seg})
                supervised_tokens += estimate_tokens(call_seg)
        else:
            # Tool result (`RegionKind::ToolResult` -> format.rs:183)
            res_seg = f"{MESSAGE_TOOL}{ev.name}{CONTENT_TEXT}{ev.content}{END_MESSAGE}"
            segments.append({"role": "tool", "train": False, "text": res_seg})

    rendered = "".join(seg["text"] for seg in segments)
    verify_rendered_wire_format(rendered, segments, traj.row_id)

    total_est = estimate_tokens(rendered)
    return {
        "id": traj.row_id,
        "mode": traj.mode,
        "lang": traj.lang,
        "verdict": traj.verdict,
        "archetype": traj.archetype,
        "oracle_verified": traj.oracle_verified,
        "assistant_turns": assistant_turns,
        "tool_calls": sum(tool_counts.values()),
        "tool_counts": dict(sorted(tool_counts.items())),
        "est_tokens": total_est,
        "est_supervised_tokens": supervised_tokens,
        "est_thinking_tokens": thinking_tokens,
        "eos_token_id": EOS_TOKEN_ID,
        "end_message_token_id": END_MESSAGE_TOKEN_ID,
        "thinking_token_id": THINKING_TOKEN_ID,
        "unmasked_thinking": True,
        "wire_format": "inkarus_format_rs_v1",
        "text": rendered,
        "segments": segments,
    }


def verify_rendered_wire_format(rendered: str, segments: list[dict[str, Any]], row_id: str) -> None:
    """Assert 100% Inkling 2 Mini / `inkarus` wire-format invariants on every compiled record."""
    if not rendered.startswith(f"{MESSAGE_SYSTEM}tool_declare{CONTENT_XML}"):
        raise AssertionError(f"{row_id}: rendered text must begin with tool_declare header")
    if not rendered.endswith(f"{END_MESSAGE}{END_SAMPLING}"):
        raise AssertionError(f"{row_id}: rendered text must end with {END_MESSAGE}{END_SAMPLING} (EOS {EOS_TOKEN_ID})")
    for bad in FORBIDDEN_FRAMING_TOKENS:
        if bad in rendered:
            raise AssertionError(f"{row_id}: forbidden non-GGUF framing token {bad!r} found in rendered text")
    for tok in SPECIAL_TOKEN_SCAN_RE.findall(rendered):
        if tok not in EXPECTED_SPECIAL_TOKEN_IDS:
            raise AssertionError(f"{row_id}: unknown special token {tok!r} not in Inkling 2 Mini GGUF vocab")
    if not any(s["role"] == "assistant_thinking" and s["train"] is True for s in segments):
        raise AssertionError(f"{row_id}: missing unmasked assistant_thinking segment (train=True)")
    if "".join(s["text"] for s in segments) != rendered:
        raise AssertionError(f"{row_id}: segments concatenation mismatch with rendered text")
    contam = find_contamination(rendered)
    if contam:
        raise AssertionError(f"{row_id}: contamination leaked into rendered text: {contam}")


def read_gguf_special_tokens(gguf_path: Path) -> tuple[int, dict[str, int]]:
    """Read exact `eos_token_id` and `token_type == 3` special token IDs directly from an Inkling GGUF header."""
    with gguf_path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{gguf_path}: invalid GGUF magic")
        _ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def read_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def read_val(t: int) -> Any:
            if t == 0:
                return struct.unpack("<B", f.read(1))[0]
            if t == 1:
                return struct.unpack("<b", f.read(1))[0]
            if t == 2:
                return struct.unpack("<H", f.read(2))[0]
            if t == 3:
                return struct.unpack("<h", f.read(2))[0]
            if t == 4:
                return struct.unpack("<I", f.read(4))[0]
            if t == 5:
                return struct.unpack("<i", f.read(4))[0]
            if t == 6:
                return struct.unpack("<f", f.read(4))[0]
            if t == 7:
                return struct.unpack("<?", f.read(1))[0]
            if t == 8:
                return read_str()
            if t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                return [read_val(et) for _ in range(cnt)]
            if t == 10:
                return struct.unpack("<Q", f.read(8))[0]
            if t == 11:
                return struct.unpack("<q", f.read(8))[0]
            if t == 12:
                return struct.unpack("<d", f.read(8))[0]
            raise ValueError(f"unsupported GGUF value type {t}")

        tokens: list[str] | None = None
        tok_types: list[int] | None = None
        eos_id: int | None = None
        for _ in range(n_kv):
            key = read_str()
            val_type = struct.unpack("<I", f.read(4))[0]
            if key in ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.eos_token_id"):
                val = read_val(val_type)
                if key == "tokenizer.ggml.tokens":
                    tokens = val
                elif key == "tokenizer.ggml.token_type":
                    tok_types = val
                elif key == "tokenizer.ggml.eos_token_id":
                    eos_id = int(val)
            else:
                read_val(val_type)

    if tokens is None or tok_types is None or eos_id is None:
        raise ValueError(f"{gguf_path}: missing tokenizer metadata in GGUF")
    specials = {
        tok: idx
        for idx, (tok, tt) in enumerate(zip(tokens, tok_types))
        if tt == 3 and not tok.startswith("<|unused")
    }
    return eos_id, specials


def verify_gguf_special_table(gguf_path: Path) -> dict[str, Any]:
    if not gguf_path.is_file():
        return {"checked": False, "reason": f"gguf not found at {gguf_path}"}
    eos_id, specials = read_gguf_special_tokens(gguf_path)
    if eos_id != EOS_TOKEN_ID:
        raise AssertionError(f"GGUF eos_token_id={eos_id} != expected {EOS_TOKEN_ID}")
    for tok in REQUIRED_SPECIAL_TOKENS:
        if tok not in specials:
            raise AssertionError(f"GGUF missing required special token {tok!r}")
        if specials[tok] != EXPECTED_SPECIAL_TOKEN_IDS[tok]:
            raise AssertionError(
                f"GGUF token ID mismatch for {tok!r}: got {specials[tok]}, expected {EXPECTED_SPECIAL_TOKEN_IDS[tok]}"
            )
    return {"checked": True, "gguf": str(gguf_path), "eos_token_id": eos_id, "verified_tokens": len(REQUIRED_SPECIAL_TOKENS)}


# =============================================================================
# 6. Deterministic Stratified 90/10 Splitter & Coverage Report
# =============================================================================

def stratified_split(
    records: list[dict[str, Any]],
    val_frac: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic stratified split by `(mode, lang, verdict)` using Largest Remainder."""
    if not records:
        return [], []
    rng = random.Random(seed)

    strata: dict[tuple[str, str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in records:
        key = (rec["mode"], rec["lang"], rec["verdict"])
        strata[key].append(rec)

    ordered_keys = sorted(strata.keys())
    for key in ordered_keys:
        strata[key].sort(key=lambda r: r["id"])
        rng.shuffle(strata[key])

    total = len(records)
    target_val = max(1, round(total * val_frac)) if (total >= 2 and val_frac > 0.0) else 0
    target_val = min(target_val, total - 1) if total >= 2 else 0

    alloc: dict[tuple[str, str, str], int] = {}
    remainders: list[tuple[int, float, float, tuple[str, str, str]]] = []
    for key in ordered_keys:
        n = len(strata[key])
        exact = n * val_frac
        base = min(int(math.floor(exact)), max(0, n - 1))
        alloc[key] = base
        # Prefer strata with n >= 2 (priority 1) over singletons (priority 0) when distributing remainder
        prio = 1 if n >= 2 else 0
        remainders.append((prio, exact - base, rng.random(), key))

    rem = target_val - sum(alloc.values())
    remainders.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    for _, _, _, key in remainders:
        if rem <= 0:
            break
        n = len(strata[key])
        max_for_stratum = n - 1 if n >= 2 else 1
        if alloc[key] < max_for_stratum:
            alloc[key] += 1
            rem -= 1

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for key in ordered_keys:
        k_val = alloc[key]
        group = strata[key]
        val.extend(group[:k_val])
        train.extend(group[k_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def _quantile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def build_coverage_report(
    shard_paths: list[Path],
    total_rows: int,
    valid_records: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    gguf_check: dict[str, Any],
) -> dict[str, Any]:
    by_mode = collections.Counter(r["mode"] for r in valid_records)
    by_lang = collections.Counter(r["lang"] for r in valid_records)
    by_verdict = collections.Counter(r["verdict"] for r in valid_records)
    by_archetype = collections.Counter(r["archetype"] for r in valid_records)
    by_tool: collections.Counter[str] = collections.Counter()
    for r in valid_records:
        for tname, cnt in r["tool_counts"].items():
            by_tool[tname] += cnt

    strata_split: dict[str, dict[str, int]] = {}
    for split_name, bucket in (("train", train), ("val", val)):
        for r in bucket:
            sk = f"{r['mode']}|{r['lang']}|{r['verdict']}"
            strata_split.setdefault(sk, {"train": 0, "val": 0})[split_name] += 1

    rej_reasons: collections.Counter[str] = collections.Counter()
    for rej in rejected:
        for err in rej["errors"]:
            rej_reasons[err.split(":", 1)[0]] += 1

    toks = sorted(r["est_tokens"] for r in valid_records)
    sup_toks = sorted(r["est_supervised_tokens"] for r in valid_records)
    think_toks = sorted(r["est_thinking_tokens"] for r in valid_records)
    tool_calls = [r["tool_calls"] for r in valid_records]
    turns = [r["assistant_turns"] for r in valid_records]

    def _stats(vals: list[int]) -> dict[str, float | int]:
        if not vals:
            return {"min": 0, "p50": 0, "mean": 0.0, "p95": 0, "max": 0}
        return {
            "min": vals[0],
            "p50": _quantile(vals, 0.50),
            "mean": round(sum(vals) / len(vals), 1),
            "p95": _quantile(vals, 0.95),
            "max": vals[-1],
        }

    return {
        "shards": [str(p) for p in shard_paths],
        "rows_read": total_rows,
        "valid": len(valid_records),
        "rejected": len(rejected),
        "rejection_reasons": dict(sorted(rej_reasons.items())),
        "split": {
            "train": len(train),
            "val": len(val),
            "val_ratio": round(len(val) / len(valid_records), 4) if valid_records else 0.0,
        },
        "by_mode": dict(sorted(by_mode.items())),
        "by_lang": dict(sorted(by_lang.items())),
        "by_verdict": dict(sorted(by_verdict.items())),
        "by_archetype": dict(sorted(by_archetype.items())),
        "by_stratum": dict(sorted(strata_split.items())),
        "tool_usage": {
            "counts": dict(sorted(by_tool.items())),
            "avg_calls_per_traj": round(sum(tool_calls) / len(tool_calls), 2) if tool_calls else 0.0,
            "max_calls_per_traj": max(tool_calls) if tool_calls else 0,
            "avg_assistant_turns": round(sum(turns) / len(turns), 2) if turns else 0.0,
            "max_assistant_turns": max(turns) if turns else 0,
        },
        "token_estimates": {
            "total": _stats(toks),
            "supervised_assistant": _stats(sup_toks),
            "thinking": _stats(think_toks),
        },
        "verification": {
            "zero_contamination_gate": True,
            "unmasked_thinking": True,
            "eos_token_id": EOS_TOKEN_ID,
            "gguf_check": gguf_check,
        },
    }


def print_coverage_report(report: dict[str, Any]) -> None:
    print("=== Unified Oracle-Wielder v2 Coverage Report ===")
    print(
        f"Shards: {len(report['shards'])} | Read: {report['rows_read']} | "
        f"Valid: {report['valid']} | Rejected: {report['rejected']}"
    )
    sp = report["split"]
    print(f"Split: train={sp['train']} val={sp['val']} (val_ratio={sp['val_ratio']:.2%})")
    print(f"By mode:      {report['by_mode']}")
    print(f"By lang:      {report['by_lang']}")
    print(f"By verdict:   {report['by_verdict']}")
    print(f"By archetype: {report['by_archetype']}")
    print(f"Tool usage:   {report['tool_usage']}")
    te = report["token_estimates"]
    print(f"Tokens (est): total={te['total']} | supervised={te['supervised_assistant']} | thinking={te['thinking']}")
    if report["rejection_reasons"]:
        print(f"Rejections:   {report['rejection_reasons']}")
    print(f"Verification: {report['verification']}")


# =============================================================================
# 7. Compilation Pipeline
# =============================================================================

def compile_shards(
    input_dir: Path,
    out_dir: Path,
    val_frac: float = 0.10,
    seed: int = 42,
    effort: str = "0.50",
    wording: str = "trained",
    gguf_path: Path | None = DEFAULT_GGUF,
) -> dict[str, Any]:
    gguf_check = verify_gguf_special_table(gguf_path) if gguf_path else {"checked": False, "reason": "disabled"}

    shard_paths = sorted(input_dir.glob("shard_*.jsonl"))
    if not shard_paths:
        raise FileNotFoundError(f"no shard_*.jsonl files found in {input_dir}")

    tools_json_str = tool_list_json(canonical_side_tool_specs(wording=wording))
    valid_records: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    total_rows = 0

    for sp in shard_paths:
        for line_no, raw_line in enumerate(sp.read_text(encoding="utf-8").splitlines(), 1):
            if not raw_line.strip():
                continue
            total_rows += 1
            src_label = f"{sp.name}:{line_no}"
            try:
                raw_obj = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                rejected.append({"source": src_label, "id": "", "errors": [f"json_decode_error: {exc}"]})
                continue

            # Run contamination gate immediately on raw JSON before anything else
            contam = find_contamination(raw_line)
            if contam:
                rid = str(raw_obj.get("id") or raw_obj.get("task_id") or "") if isinstance(raw_obj, dict) else ""
                rejected.append({
                    "source": src_label,
                    "id": rid,
                    "errors": [f"contamination_gate: forbidden eval term(s) matched: {', '.join(contam)}"],
                })
                continue

            traj, norm_errs = normalize_row(raw_obj, default_effort=effort, src_label=src_label)
            if norm_errs or traj is None:
                rid = str(raw_obj.get("id") or raw_obj.get("task_id") or "") if isinstance(raw_obj, dict) else ""
                rejected.append({"source": src_label, "id": rid, "errors": norm_errs})
                continue

            if traj.row_id in seen_ids:
                rejected.append({"source": src_label, "id": traj.row_id, "errors": [f"duplicate_id: {traj.row_id!r}"]})
                continue

            val_errs = validate_trajectory(traj, raw_line)
            if val_errs:
                rejected.append({"source": src_label, "id": traj.row_id, "errors": val_errs})
                continue

            compiled = render_trajectory(traj, tools_json_str)
            seen_ids.add(traj.row_id)
            valid_records.append(compiled)

    train, val = stratified_split(valid_records, val_frac=val_frac, seed=seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    rej_path = out_dir / "rejected.jsonl"
    report_path = out_dir / "coverage_report.json"

    for path, bucket in ((train_path, train), (val_path, val)):
        with path.open("w", encoding="utf-8") as fh:
            for row in bucket:
                line = json.dumps(row, ensure_ascii=False)
                if find_contamination(line):
                    raise AssertionError(f"POST-WRITE CONTAMINATION FAILURE in {path}: {row['id']}")
                fh.write(line + "\n")

    with rej_path.open("w", encoding="utf-8") as fh:
        for row in rejected:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = build_coverage_report(shard_paths, total_rows, valid_records, rejected, train, val, gguf_check)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


# =============================================================================
# 8. Built-In End-to-End `--self-test`
# =============================================================================

def _make_synthetic_spec_plan_row() -> dict[str, Any]:
    return {
        "id": "synth_spec_plan_rust_001",
        "mode": "spec_plan",
        "lang": "rust",
        "archetype": "public_api_boundary_contract",
        "oracle_verified": True,
        "user_prompt": (
            f"{SPEC_PLAN_PROMPT}\n\n## TASK REQUEST\n"
            "Fix ring-buffer eviction when `BatchWriter::new` is called directly with default `WriteOpts::default()`."
        ),
        "messages": [
            {
                "role": "assistant",
                "thinking": "Query onto_oracle first for file layout, locks, and boundary cuts around ring_buf.rs and writer.rs.",
                "tool_calls": [
                    {"name": "onto_oracle", "arguments": {"verb": "ask", "args": "files"}},
                    {"name": "onto_oracle", "arguments": {"verb": "ask", "args": "boundaries src/ring_buf.rs src/writer.rs"}},
                ],
            },
            {
                "role": "tool",
                "name": "onto_oracle",
                "content": "FILES (3):\nsrc/ring_buf.rs\nsrc/writer.rs\ntests/writer_test.rs",
            },
            {
                "role": "tool",
                "name": "onto_oracle",
                "content": "BOUNDARIES core=2 files | PUBLIC_ENTRY BatchWriter::new (src/writer.rs:L18) | OUTSIDE_CALLERS tests/writer_test.rs",
            },
            {
                "role": "assistant",
                "thinking": "Batch-read src/writer.rs and src/ring_buf.rs to anchor exact line numbers for all contracts.",
                "tool_calls": [
                    {"name": "read_file", "arguments": {"path": "src/writer.rs", "start_line": 1, "end_line": 120}},
                    {"name": "ast_grep", "arguments": {"pattern": "pub struct WriteOpts { $$$FIELDS }", "path": "src"}},
                ],
            },
            {
                "role": "tool",
                "name": "read_file",
                "content": "[FILE /app/src/writer.rs: lines 1-45 of 45]\n  18: pub fn new(opts: WriteOpts) -> Self {\n  32:     self.buf.evict_stale(opts.max_bytes);\n",
            },
            {
                "role": "tool",
                "name": "ast_grep",
                "content": "src/writer.rs:5: pub struct WriteOpts { pub max_bytes: usize }",
            },
            {
                "role": "assistant",
                "thinking": "Emit 6 grounded @-DSL nodes with acyclic edges covering root cause, public boundary invariant, resource bound, and per-file plans.",
                "content": "\n".join([
                    '@b_1 = bug("WriteOpts::default() sets max_bytes=0 which disables eviction in BatchWriter::new", src/writer.rs:L18)',
                    '@b_2 = bug("ring_buf::evict_stale treats limit==0 as unlimited retention", src/ring_buf.rs:L44)',
                    '@inv_1 = invariant("Direct BatchWriter::new(WriteOpts::default()) enforces default 64 MiB cap", src/writer.rs:L18)',
                    '@c_1 = constraint("Zero-initialized or None max_bytes must normalize to DEFAULT_MAX_BYTES without retaining obsolete pages", src/ring_buf.rs:L44)',
                    '@p_1 = plan("Change WriteOpts.max_bytes to Option<usize> defaulting to None -> DEFAULT_MAX_BYTES in BatchWriter::new", src/writer.rs:L5)',
                    '@p_2 = plan("Add direct default-struct unit test covering M=100 obsolete pages eviction", tests/writer_test.rs:L12)',
                    "@b_1 -causes-> @inv_1",
                    "@b_2 -causes-> @inv_1",
                    "@p_1 -satisfies-> @inv_1",
                    "@p_2 -depends_on-> @p_1",
                ]),
            },
        ],
    }


def _make_synthetic_sheriff_row() -> dict[str, Any]:
    review_input = {
        "revision": 3,
        "receipt": {
            "receipt_hash": "a1b2c3d4e5f6",
            "revision": 3,
            "verdict": "TAINTED",
            "taints": ["untested_public_struct_field_added:QueueOpts::retention_floor"],
            "unknowns": ["public_struct_field_added:QueueOpts::retention_floor"],
            "disproved": [],
            "refuted_assumptions": [],
            "open_assumptions": [],
        },
        "changed_paths": ["pkg/queue/opts.go", "pkg/queue/compact.go"],
        "boundary_cut": "PUBLIC_ENTRY CompactQueue(items, opts) pkg/queue/compact.go:L24",
        "diff": "### Edit 1: pkg/queue/opts.go (edit_file)\n+++ new\ntype QueueOpts struct {\n\tRetentionFloor int\n}\n",
    }
    user_prompt = (
        f"{SPOT2_PROMPT}\n\n"
        "## ORIGINAL USER REQUEST\nEnsure obsolete queue segments are evicted under memory cap while active readers keep pinned segments.\n\n"
        f"## TYPED REVIEW INPUT (JSON)\n```json\n{json.dumps(review_input, indent=2)}\n```\n"
    )
    return {
        "id": "synth_sheriff_spot2_go_001",
        "mode": "sheriff_spot2",
        "lang": "go",
        "verdict": "ACTION_REQUIRED",
        "archetype": "public_struct_field_added_boundary_leak",
        "oracle_verified": False,
        "user_prompt": user_prompt,
        "messages": [
            {
                "role": "assistant",
                "thinking": "Inspect boundaries and read pkg/queue/compact.go to verify whether direct CompactQueue(items, QueueOpts{}) callers leak obsolete segments.",
                "tool_calls": [
                    {"name": "onto_oracle", "arguments": {"verb": "ask", "args": "boundaries pkg/queue/compact.go"}},
                    {"name": "read_file", "arguments": {"path": "pkg/queue/compact.go", "start_line": 1, "end_line": 80}},
                ],
            },
            {
                "role": "tool",
                "name": "onto_oracle",
                "content": "PUBLIC_ENTRY CompactQueue (pkg/queue/compact.go:L24) | UNTESTED_PUBLIC_FIELD QueueOpts::RetentionFloor",
            },
            {
                "role": "tool",
                "name": "read_file",
                "content": "[FILE /app/pkg/queue/compact.go: lines 20-40 of 40]\n  24: func CompactQueue(items []Item, opts QueueOpts) []Item {\n  28:     if item.Gen >= opts.RetentionFloor { keep = true }\n",
            },
            {
                "role": "assistant",
                "thinking": "Direct callers passing zero-value QueueOpts{} have RetentionFloor==0, so item.Gen >= 0 keeps all M=100 obsolete items forever. Emit ACTION_REQUIRED with fix and probe.",
                "content": (
                    "1. `pkg/queue/compact.go:28` (`PUBLIC_API_BOUNDARY_LEAK`): `QueueOpts{}` zero-initializes `RetentionFloor` to `0`, "
                    "causing `item.Gen >= 0` to retain all `M=100` obsolete items with no active readers. Make `RetentionFloor *int` (nil = neutral) "
                    "or default to `math.MaxInt` inside `CompactQueue`.\n\n"
                    "EXTRA_FILES_OR_OBLIGATIONS:\n"
                    "- `pkg/queue/compact_test.go`: add `@inv_default_opts` proving `CompactQueue(obsolete100, QueueOpts{})` evicts all 100 items.\n\n"
                    "EXTRA_CHECKS:\n"
                    "- `go test ./pkg/queue -run TestCompactQueue_DefaultOptsEvictsObsolete`\n\n"
                    "VERDICT: ACTION_REQUIRED"
                ),
            },
        ],
    }


def run_self_test(gguf_path: Path | None = DEFAULT_GGUF) -> int:
    print("[self-test] Running end-to-end smoke test & gate verification...")
    spec_row = _make_synthetic_spec_plan_row()
    sheriff_row = _make_synthetic_sheriff_row()

    # Tainted row (contamination gate MUST reject)
    tainted_row = json.loads(json.dumps(spec_row))
    tainted_row["id"] = "synth_tainted_mvcc_001"
    tainted_row["user_prompt"] += "\nNote: keep FlushBuilder compatible with mvcc-lsm-compaction."

    # Discipline-violating rows (strict checks MUST reject)
    bash_row = json.loads(json.dumps(spec_row))
    bash_row["id"] = "synth_bad_bash_001"
    bash_row["messages"][0]["tool_calls"] = [{"name": "bash", "arguments": {"command": "ls"}}]
    bash_row["messages"][1]["name"] = "bash"

    green_row = json.loads(json.dumps(sheriff_row))
    green_row["id"] = "synth_bad_green_001"
    green_row["verdict"] = "GREEN"
    green_row["messages"][-1]["content"] = "All checks look fine.\n\nVERDICT: GREEN"

    empty_think_row = json.loads(json.dumps(spec_row))
    empty_think_row["id"] = "synth_bad_empty_think_001"
    empty_think_row["messages"][0]["thinking"] = "   "

    unverified_spec = json.loads(json.dumps(spec_row))
    unverified_spec["id"] = "synth_bad_unverified_001"
    unverified_spec["oracle_verified"] = False

    missing_review_json = json.loads(json.dumps(sheriff_row))
    missing_review_json["id"] = "synth_bad_no_review_json_001"
    missing_review_json["user_prompt"] = f"{SPOT2_PROMPT}\n\nNo typed review JSON block here."

    with tempfile.TemporaryDirectory(prefix="unified_oracle_v2_selftest_") as td:
        tmp = Path(td)
        in_dir = tmp / "in"
        out_dir = tmp / "out"
        in_dir.mkdir()
        shard_path = in_dir / "shard_00.jsonl"
        all_rows = [
            spec_row,
            sheriff_row,
            tainted_row,
            bash_row,
            green_row,
            empty_think_row,
            unverified_spec,
            missing_review_json,
        ]
        shard_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n",
            encoding="utf-8",
        )

        report = compile_shards(
            input_dir=in_dir,
            out_dir=out_dir,
            val_frac=0.10,
            seed=42,
            effort="0.50",
            wording="trained",
            gguf_path=gguf_path,
        )
        print_coverage_report(report)

        assert report["rows_read"] == 8, f"expected 8 rows read, got {report['rows_read']}"
        assert report["valid"] == 2, f"expected 2 valid rows, got {report['valid']}"
        assert report["rejected"] == 6, f"expected 6 rejected rows, got {report['rejected']}"
        assert report["by_mode"] == {"sheriff_spot2": 1, "spec_plan": 1}, report["by_mode"]
        assert report["split"]["train"] == 1 and report["split"]["val"] == 1, report["split"]

        rej_rows = [
            json.loads(line)
            for line in (out_dir / "rejected.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        rej_by_id = {r["id"]: r["errors"] for r in rej_rows}
        assert any("contamination_gate" in e and "FlushBuilder" in e for e in rej_by_id["synth_tainted_mvcc_001"])
        assert any("forbidden_tool_bash" in e for e in rej_by_id["synth_bad_bash_001"])
        assert any("forbidden_verdict_green" in e for e in rej_by_id["synth_bad_green_001"])
        assert any("empty_thinking" in e for e in rej_by_id["synth_bad_empty_think_001"])
        assert any("spec_plan_unverified" in e for e in rej_by_id["synth_bad_unverified_001"])
        assert any("missing_typed_review_input" in e for e in rej_by_id["synth_bad_no_review_json_001"])

        # Verify compiled wire format & unmasked thinking segments
        compiled_rows = []
        for fn in ("train.jsonl", "val.jsonl"):
            for line in (out_dir / fn).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    compiled_rows.append(json.loads(line))
        assert len(compiled_rows) == 2
        for cr in compiled_rows:
            txt = cr["text"]
            assert txt.startswith(f"{MESSAGE_SYSTEM}tool_declare{CONTENT_XML}[")
            assert '"name":"read_file"' in txt and '"name":"ast_grep"' in txt and '"name":"onto_oracle"' in txt
            assert '"name":"bash"' not in txt
            assert f"{MESSAGE_MODEL}{CONTENT_THINKING}" in txt
            assert f"{MESSAGE_MODEL}{CONTENT_TOOL_JSON}" in txt
            assert f"{MESSAGE_TOOL}" in txt
            assert txt.endswith(f"{END_MESSAGE}{END_SAMPLING}")
            assert cr["eos_token_id"] == EOS_TOKEN_ID
            assert cr["unmasked_thinking"] is True
            think_segs = [s for s in cr["segments"] if s["role"] == "assistant_thinking"]
            assert len(think_segs) >= 2 and all(s["train"] is True for s in think_segs)

    print("[self-test] ALL ASSERTIONS PASSED (wire format, unmasked <think>, EOS 200006, contamination & discipline gates).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Compile & verify Unified Oracle-Wielder v2 shards into Inkling 2 Mini SFT JSONL."
    )
    ap.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR, help="Directory containing shard_*.jsonl")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for train.jsonl/val.jsonl")
    ap.add_argument("--val-frac", type=float, default=0.10, help="Stratified validation fraction (default: 0.10)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    ap.add_argument("--effort", type=str, default="0.50", help="Default system thinking effort level (default: 0.50)")
    ap.add_argument("--wording", choices=("trained", "host"), default="trained", help="fs-tools wording (default: trained)")
    ap.add_argument("--gguf", type=Path, default=DEFAULT_GGUF, help="Inkling GGUF path for special-token ID verification")
    ap.add_argument("--no-gguf", action="store_true", help="Skip GGUF header special-token verification")
    ap.add_argument("--fail-on-reject", action="store_true", help="Exit nonzero if any shard row is rejected")
    ap.add_argument("--self-test", action="store_true", help="Run end-to-end synthetic smoke test & exit")
    args = ap.parse_args()

    gguf_path = None if args.no_gguf else args.gguf
    if args.self_test:
        return run_self_test(gguf_path=gguf_path)

    report = compile_shards(
        input_dir=args.input_dir,
        out_dir=args.out_dir,
        val_frac=args.val_frac,
        seed=args.seed,
        effort=args.effort,
        wording=args.wording,
        gguf_path=gguf_path,
    )
    print_coverage_report(report)
    if args.fail_on_reject and report["rejected"] > 0:
        print(f"[ERROR] {report['rejected']} row(s) rejected (--fail-on-reject)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
