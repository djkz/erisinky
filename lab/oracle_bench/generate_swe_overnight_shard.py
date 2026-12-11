#!/usr/bin/env python3
"""Generate strictly-disjoint SWE overnight-lesson trajectories for `unified_oracle_v3`:
  1. `spec_plan_repair`: 1-shot recovery after `PLAN_REJECTED` (new-file anchor -> parent/exporter,
     blank-line anchor -> real declaration line, same-file cycle -> acyclic DAG).
  2. `spec_plan` (long-context, 14–20 file multi-module repos, 4–6 turns, 10K–16K tokens):
     directly fixes `oracle_architect_v2`'s `8,092`-tok / `3`-turn `<think>` spiral ceiling!
  3. `sheriff_spot2` (anti-over-edit / P2P preservation + public-struct-field default traps):
     catches builders gratuitously altering existing untouched public methods (`Get()`/`Format()`/`Render()`)
     beyond the user request (the exact overnight `mvcc` `14/15` failure mode, taught 100% domain-agnostically!).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT_PATH = Path("/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench/unified_oracle_v3/shard_swe_overnight_repairs.jsonl")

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

LIVE_SPOT2_PROMPT = (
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


def _pad_file_content(prefix: str, lang: str, lines_count: int = 85) -> str:
    """Realistic multi-function source file listing (numbered) to exercise 10K-16K long context."""
    out = []
    for i in range(1, lines_count + 1):
        if lang == "rust":
            if i % 15 == 1:
                out.append(f"{i:4d} | pub fn {prefix}_helper_{i}(ctx: &mut State, key: u64) -> Result<usize, Error> {{")
            elif i % 15 == 5:
                out.append(f"{i:4d} |     let guard = ctx.lock_shard(key)?;")
            elif i % 15 == 10:
                out.append(f"{i:4d} |     guard.validate_bounds(ctx.capacity, ctx.active_epoch)?;")
            elif i % 15 == 14:
                out.append(f"{i:4d} |     Ok(guard.committed_len())")
            elif i % 15 == 0:
                out.append(f"{i:4d} | }}")
            else:
                out.append(f"{i:4d} |     // invariant check line {i} for {prefix}: preserve caller-visible ordering")
        elif lang == "typescript":
            if i % 14 == 1:
                out.append(f"{i:4d} | export function {prefix}Builder_{i}(ast: ExprNode, opts: EmitOpts = {{}}): SqlFragment {{")
            elif i % 14 == 6:
                out.append(f"{i:4d} |   const dialect = opts.dialect ?? 'ansi';")
            elif i % 14 == 13:
                out.append(f"{i:4d} |   return compileFragment(ast, dialect, opts.params ?? []);")
            elif i % 14 == 0:
                out.append(f"{i:4d} | }}")
            else:
                out.append(f"{i:4d} |   // preserve existing AST formatting for {prefix} line {i}")
        elif lang == "cpp":
            if i % 16 == 1:
                out.append(f"{i:4d} | Status {prefix}_stage_{i}(EntryTable& tbl, const EntryOpts& opts, uint64_t seq) {{")
            elif i % 16 == 7:
                out.append(f"{i:4d} |   if (opts.keep_uncommitted && seq > tbl.watermark()) {{ return Status::Ok(); }}")
            elif i % 16 == 15:
                out.append(f"{i:4d} |   return tbl.flush_bounded(seq, opts.max_retained);")
            elif i % 16 == 0:
                out.append(f"{i:4d} | }}")
            else:
                out.append(f"{i:4d} |   // record invariant line {i} in {prefix}")
        elif lang == "go":
            if i % 14 == 1:
                out.append(f"{i:4d} | func {prefix}Step{i}(w *WorkerPool, cfg SpillConfig) error {{")
            elif i % 14 == 6:
                out.append(f"{i:4d} | \tif cfg.MaxBytes > 0 && w.bufferedBytes() >= cfg.MaxBytes {{ return w.spillSorted() }}")
            elif i % 14 == 13:
                out.append(f"{i:4d} | \treturn w.emitNext(cfg.OutputFormat)")
            elif i % 14 == 0:
                out.append(f"{i:4d} | }}")
            else:
                out.append(f"{i:4d} | \t// pool line {i} for {prefix}")
        else:
            if i % 12 == 1:
                out.append(f"{i:4d} | async def {prefix}_step_{i}(registry, limit: int = 0) -> dict:")
            elif i % 12 == 5:
                out.append(f"{i:4d} |     snap = registry.capture_pending(limit=limit)")
            elif i % 12 == 11:
                out.append(f"{i:4d} |     return {{\"count\": len(snap), \"items\": snap}}")
            else:
                out.append(f"{i:4d} |     # preserve public inspect output for {prefix} line {i}")
    return "\n".join(out)


def build_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Group 1: `spec_plan_repair` (4 languages: TS, Rust, Go, Python)
    # Directly teaches 1-shot recovery from `PLAN_REJECTED` (new-file anchor,
    # blank-line anchor, same-file dependency cycle).
    # ------------------------------------------------------------------
    repair_cases = [
        (
            "repair_ts_new_file_parent_anchor",
            "typescript",
            "new_file_parent_anchor_repair",
            "Add `rankOver` and `denseRankOver` expression builders in a new module `src/query/window_expr.ts`, export them from `src/query/index.ts`, and wire dialect emission in `src/dialects/pg.ts` and `src/dialects/sqlite.ts`.",
            "node `@p_new` references nonexistent file `src/query/window_expr.ts:L1`",
            '@inv_1 = invariant("rankOver/denseRankOver emit valid OVER (PARTITION BY ... ORDER BY ...) SQL across pg and sqlite", src/dialects/pg.ts:L42)\n'
            '@p_new = plan("Create src/query/window_expr.ts implementing RankOverBuilder with neutral default frame", src/query/window_expr.ts:L1)\n'
            '@p_exp = plan("Export rankOver and denseRankOver from src/query/index.ts", src/query/index.ts:L14)\n'
            "@p_exp -depends_on-> @p_new",
            "src/query/index.ts",
            "10 | export { selectExpr } from './select.ts';\n11 | export { joinExpr } from './join.ts';\n12 | export { groupExpr } from './group.ts';\n13 | // Export new query builders below\n14 | export { orderExpr } from './order.ts';",
            '@b_1 = bug("Query builders lack window ranking expression nodes and dialect SQL compilers", src/query/index.ts:L14)\n'
            '@inv_1 = invariant("rankOver/denseRankOver emit exact OVER (PARTITION BY ... ORDER BY ...) SQL in pg and sqlite without altering existing select/order emission", src/dialects/pg.ts:L42)\n'
            '@c_1 = constraint("Preserve all existing select/join/order AST outputs on untouched callers", src/query/index.ts:L10)\n'
            '@p_1 = plan("Create new module src/query/window_expr.ts implementing RankOverBuilder/DenseRankOverBuilder and export both from src/query/index.ts", src/query/index.ts:L14)\n'
            '@p_2 = plan("Wire window ranking AST compilation in src/dialects/pg.ts without modifying non-window clauses", src/dialects/pg.ts:L42)\n'
            '@p_3 = plan("Wire window ranking AST compilation in src/dialects/sqlite.ts", src/dialects/sqlite.ts:L38)\n'
            "@b_1 -causes-> @inv_1\n"
            "@p_1 -satisfies-> @inv_1\n"
            "@p_2 -depends_on-> @p_1\n"
            "@p_3 -depends_on-> @p_1",
        ),
        (
            "repair_rust_new_mod_and_cycle",
            "rust",
            "new_file_and_cycle_repair",
            "Add a bounded disk-spill module `src/spool/writer.rs` wired from `src/spool/mod.rs` and integrated into `src/pipeline/merge.rs`.",
            "node `@p_writer` references nonexistent file `src/spool/writer.rs:L1`; cycle detected: @p_mod -> @p_merge -> @p_mod",
            '@p_writer = plan("Create src/spool/writer.rs", src/spool/writer.rs:L1)\n'
            '@p_mod = plan("Expose writer in src/spool/mod.rs", src/spool/mod.rs:L3)\n'
            '@p_merge = plan("Call writer from src/pipeline/merge.rs", src/pipeline/merge.rs:L28)\n'
            "@p_mod -depends_on-> @p_merge\n"
            "@p_merge -depends_on-> @p_mod",
            "src/spool/mod.rs",
            "1 | pub mod reader;\n2 | pub mod index;\n3 | pub use reader::SpoolReader;",
            '@b_1 = bug("Pipeline buffers all sorted runs in RAM without a disk-spill writer", src/pipeline/merge.rs:L28)\n'
            '@inv_1 = invariant("Memory stays below max_bytes via bounded disk spill while preserving exact sorted output order", src/pipeline/merge.rs:L28)\n'
            '@c_1 = constraint("Default SpoolConfig::default() must preserve existing unbounded in-memory behavior for direct callers unless max_bytes > 0", src/spool/mod.rs:L3)\n'
            '@p_1 = plan("Create new file src/spool/writer.rs (SpoolWriter) and declare `pub mod writer;` in src/spool/mod.rs", src/spool/mod.rs:L3)\n'
            '@p_2 = plan("Integrate SpoolWriter k-way merge into src/pipeline/merge.rs while keeping existing in-memory path untouched when max_bytes == 0", src/pipeline/merge.rs:L28)\n'
            "@b_1 -causes-> @inv_1\n"
            "@p_1 -satisfies-> @inv_1\n"
            "@p_2 -satisfies-> @inv_1\n"
            "@p_2 -depends_on-> @p_1",
        ),
        (
            "repair_go_blank_line_and_new_test_file",
            "go",
            "blank_line_and_new_file_repair",
            "Add `pkg/lint/pin_check.go` and `pkg/lint/pin_check_test.go` wired into `pkg/lint/registry.go`.",
            "node `@p_check` references nonexistent file `pkg/lint/pin_check.go:L1`; anchor `pkg/lint/registry.go:L19` is a blank line",
            '@p_check = plan("Add PinCheck rule", pkg/lint/pin_check.go:L1)\n'
            '@p_reg = plan("Register PinCheck", pkg/lint/registry.go:L19)',
            "pkg/lint/registry.go",
            "17 | func DefaultRules() []Rule {\n18 | \treturn []Rule{\n19 | \n20 | \t\tNewSyntaxRule(),\n21 | \t}\n22 | }",
            '@b_1 = bug("DefaultRules omits digest-pinning lint rule", pkg/lint/registry.go:L17)\n'
            '@inv_1 = invariant("DefaultRules includes PinCheck and flags unpinned refs while leaving existing rules unchanged", pkg/lint/registry.go:L17)\n'
            '@c_1 = constraint("Zero regressions to existing DefaultRules ordering or error formatting", pkg/lint/registry.go:L20)\n'
            '@p_1 = plan("Create pkg/lint/pin_check.go + pkg/lint/pin_check_test.go and register NewPinCheckRule() in pkg/lint/registry.go:DefaultRules", pkg/lint/registry.go:L17)\n'
            "@b_1 -causes-> @inv_1\n"
            "@p_1 -satisfies-> @inv_1",
        ),
        (
            "repair_python_new_module_parent_init",
            "python",
            "python_new_file_parent_repair",
            "Add `pkg/metrics/diff_view.py` implementing task snapshot diffing and expose it via `pkg/metrics/__init__.py` and CLI `pkg/metrics/cli.py`.",
            "node `@p_diff` references nonexistent file `pkg/metrics/diff_view.py:L1`",
            '@p_diff = plan("Create diff_view.py", pkg/metrics/diff_view.py:L1)\n'
            '@p_cli = plan("Wire diff command", pkg/metrics/cli.py:L55)\n'
            "@p_cli -depends_on-> @p_diff",
            "pkg/metrics/__init__.py",
            "1 | from .capture import SnapshotStore\n2 | __all__ = ['SnapshotStore']",
            '@b_1 = bug("Metrics package lacks snapshot diff calculation and CLI reporting", pkg/metrics/cli.py:L55)\n'
            '@inv_1 = invariant("Snapshot diff reports added, removed, and state-changed entries deterministically", pkg/metrics/__init__.py:L1)\n'
            '@c_1 = constraint("Preserve existing SnapshotStore methods and CLI subcommand output formats", pkg/metrics/__init__.py:L2)\n'
            '@p_1 = plan("Create new file pkg/metrics/diff_view.py (compute_diff) and export it from pkg/metrics/__init__.py", pkg/metrics/__init__.py:L2)\n'
            '@p_2 = plan("Add diff subcommand in pkg/metrics/cli.py calling compute_diff", pkg/metrics/cli.py:L55)\n'
            "@b_1 -causes-> @inv_1\n"
            "@p_1 -satisfies-> @inv_1\n"
            "@p_2 -depends_on-> @p_1",
        ),
    ]

    for rid, lang, arch, req, err_txt, prev_dsl, read_path, read_out, fixed_dsl in repair_cases:
        base_prompt = f"{LIVE_SPEC_PLAN_PROMPT}\n\n## TASK REQUEST\n{req}"
        repair_prompt = (
            f"{base_prompt}\n\n"
            "## PREVIOUS DRAFT REJECTED BY MECHANICAL VALIDATOR\n"
            "Fix ONLY the exact validation error(s) below and re-emit the complete corrected `@...` DSL "
            "(no prose, no extra exploration unless needed to verify a line anchor; for any NEW file to be created, "
            "anchor `@p_*` to an EXISTING parent/exporter file:L#):\n"
            f"Errors:\n- {err_txt}\n\n"
            f"Previous draft:\n```\n{prev_dsl}\n```"
        )
        rows.append({
            "id": f"v3_{rid}",
            "mode": "spec_plan_repair",
            "lang": lang,
            "archetype": arch,
            "verdict": "PLAN",
            "oracle_verified": True,
            "user_prompt": repair_prompt,
            "messages": [
                {
                    "role": "assistant",
                    "thinking": f"Validator rejected the previous draft: {err_txt}. I only need to verify the exact non-blank line in existing parent/exporter file `{read_path}` and re-emit an acyclic, grounded DSL.",
                    "tool_calls": [{"name": "read_file", "arguments": {"path": read_path, "start_line": 1, "end_line": 40}}],
                },
                {"role": "tool", "name": "read_file", "content": read_out},
                {
                    "role": "assistant",
                    "thinking": f"Confirmed non-blank anchor line in `{read_path}`. Re-anchor the new-file contract to `{read_path}`, ensure `depends_on` is strictly acyclic, and preserve untouched public API behavior.",
                    "content": fixed_dsl,
                },
            ],
        })

    # ------------------------------------------------------------------
    # Group 2: Long-Context Multi-File `spec_plan` (14–18 files, 4–5 turns, 10K–16K tok!)
    # Directly fixes `oracle_architect_v2`'s `8,092`-tok / `3`-turn `<think>` spiral!
    # ------------------------------------------------------------------
    long_repos = [
        (
            "longctx_cpp_16file_ledger",
            "cpp",
            "longctx_cpp_16file_storage_plan",
            "Implement atomic multi-shard compaction retention with neutral default `RetentionOpts` (`min_keep_seq = UINT64_MAX`, `published = true`) so direct `ShardCompactor::Run(entries, RetentionOpts{})` callers evict obsolete rows while preserving active snapshots. Do NOT change `EntryStore::Lookup()` or `EntryStore::FormatSummary()` output for existing callers.",
            [
                "include/shard/types.h", "include/shard/options.h", "include/shard/entry_store.h",
                "include/shard/compactor.h", "include/shard/snapshot.h", "include/shard/wal_cursor.h",
                "src/shard/entry_store.cc", "src/shard/compactor.cc", "src/shard/snapshot.cc",
                "src/shard/wal_cursor.cc", "src/shard/manifest.cc", "src/shard/metrics.cc",
                "tests/test_entry_store.cc", "tests/test_compactor.cc", "tests/test_snapshot.cc", "tests/test_e2e.cc",
            ],
            "include/shard/options.h", "src/shard/compactor.cc", "src/shard/entry_store.cc", "tests/test_compactor.cc",
            '@b_1 = bug("ShardCompactor drops active snapshot versions when N>=2 concurrent flushes overlap", src/shard/compactor.cc:L17)\n'
            '@inv_1 = invariant("RetentionOpts default initializes published=true and min_keep_seq=UINT64_MAX so direct ShardCompactor::Run(entries, RetentionOpts{}) evicts all M obsolete entries", include/shard/options.h:L1)\n'
            '@inv_2 = invariant("EntryStore::Lookup and EntryStore::FormatSummary keep exact existing return/string behavior for untouched callers", src/shard/entry_store.cc:L1)\n'
            '@c_1 = constraint("Must preserve safety for N>=2 stacked unpublished batches AND bound storage under M=100 obsolete entries", src/shard/compactor.cc:L33)\n'
            '@p_1 = plan("Add neutral defaults published=true and min_keep_seq=UINT64_MAX to RetentionOpts in include/shard/options.h", include/shard/options.h:L1)\n'
            '@p_2 = plan("Enforce watermark + neutral-default eviction inside ShardCompactor::Run in src/shard/compactor.cc without altering src/shard/entry_store.cc Lookup/FormatSummary", src/shard/compactor.cc:L17)\n'
            '@p_3 = plan("Add direct default-struct and N>=2 stacked-batch tests in tests/test_compactor.cc", tests/test_compactor.cc:L1)\n'
            "@b_1 -causes-> @inv_1\n"
            "@p_1 -satisfies-> @inv_1\n"
            "@p_2 -satisfies-> @inv_1\n"
            "@p_2 -satisfies-> @inv_2\n"
            "@p_2 -depends_on-> @p_1\n"
            "@p_3 -depends_on-> @p_2",
        ),
        (
            "longctx_rust_18file_scheduler",
            "rust",
            "longctx_rust_18file_async_plan",
            "Add bounded backpressure draining with clean cancellation unwind to `JobQueue::drain_bounded`, preserving existing `JobQueue::len()` and `JobQueue::peek_next()` semantics for all callers.",
            [
                "crates/sched/src/lib.rs", "crates/sched/src/queue.rs", "crates/sched/src/worker.rs",
                "crates/sched/src/cancel.rs", "crates/sched/src/lease.rs", "crates/sched/src/metrics.rs",
                "crates/sched/src/backoff.rs", "crates/sched/src/codec.rs", "crates/sched/src/store.rs",
                "crates/sched/src/config.rs", "crates/sched/src/clock.rs", "crates/sched/src/error.rs",
                "crates/sched/tests/queue_test.rs", "crates/sched/tests/cancel_test.rs",
                "crates/sched/tests/lease_test.rs", "crates/sched/tests/e2e_test.rs",
                "crates/cli/src/main.rs", "crates/cli/src/status.rs",
            ],
            "crates/sched/src/config.rs", "crates/sched/src/queue.rs", "crates/sched/src/cancel.rs", "crates/sched/tests/queue_test.rs",
            '@b_1 = bug("JobQueue::drain_bounded holds shard lock across cancellation and leaks inflight leases on early drop", crates/sched/src/queue.rs:L16)\n'
            '@inv_1 = invariant("drain_bounded unwinds partial leases atomically on cancel and bounds memory to cfg.max_inflight", crates/sched/src/queue.rs:L16)\n'
            '@inv_2 = invariant("JobQueue::len and JobQueue::peek_next keep identical read semantics for existing CLI/metrics callers", crates/sched/src/queue.rs:L1)\n'
            '@c_1 = constraint("QueueConfig::default() stays neutral (no artificial zero-capacity stall) and lock order is always queue->lease", crates/sched/src/config.rs:L1)\n'
            '@p_1 = plan("Add optional max_inflight default in crates/sched/src/config.rs keeping Default neutral", crates/sched/src/config.rs:L1)\n'
            '@p_2 = plan("Add RAII lease unwind guard in crates/sched/src/cancel.rs", crates/sched/src/cancel.rs:L1)\n'
            '@p_3 = plan("Implement drain_bounded in crates/sched/src/queue.rs using cancel guard without changing len/peek_next", crates/sched/src/queue.rs:L16)\n'
            '@p_4 = plan("Add concurrent cancel + default-config + N>=2 lease tests in crates/sched/tests/queue_test.rs", crates/sched/tests/queue_test.rs:L1)\n'
            "@b_1 -causes-> @inv_1\n"
            "@p_1 -satisfies-> @inv_1\n"
            "@p_2 -satisfies-> @inv_1\n"
            "@p_3 -satisfies-> @inv_1\n"
            "@p_3 -satisfies-> @inv_2\n"
            "@p_3 -depends_on-> @p_1\n"
            "@p_3 -depends_on-> @p_2\n"
            "@p_4 -depends_on-> @p_3",
        ),
        (
            "longctx_go_16file_spiller",
            "go",
            "longctx_go_16file_spill_plan",
            "Add bounded-memory external merge spilling for `csv-stream` and `json` multi-file formatters when `--max-mem` is set, while keeping existing unsorted/in-memory output byte-identical when `--max-mem == 0`.",
            [
                "pkg/proc/flags.go", "pkg/proc/pipeline.go", "pkg/proc/format_json.go", "pkg/proc/format_csv.go",
                "pkg/proc/format_tabular.go", "pkg/proc/format_wide.go", "pkg/proc/spill_run.go", "pkg/proc/merge_heap.go",
                "pkg/proc/walker.go", "pkg/proc/counter.go", "pkg/proc/stats.go", "pkg/proc/output.go",
                "pkg/proc/format_csv_test.go", "pkg/proc/format_json_test.go", "pkg/proc/pipeline_test.go", "cmd/tool/main.go",
            ],
            "pkg/proc/flags.go", "pkg/proc/spill_run.go", "pkg/proc/format_csv.go", "pkg/proc/format_csv_test.go",
            '@b_1 = bug("csv-stream and json formatters buffer all file records in RAM and deadlock k-way channel merge when channel fills", pkg/proc/format_csv.go:L15)\n'
            '@inv_1 = invariant("SpillRun caps heap usage at MaxBytes and merges sorted runs without channel deadlock across csv-stream and json", pkg/proc/spill_run.go:L1)\n'
            '@inv_2 = invariant("Default SpillConfig{} (MaxBytes==0) preserves byte-identical existing formatter output and sorting", pkg/proc/flags.go:L1)\n'
            '@c_1 = constraint("Always close producer channels on error/EOF and clean temporary spill files via defer", pkg/proc/format_csv.go:L29)\n'
            '@p_1 = plan("Add MaxBytes flag/field with neutral zero default in pkg/proc/flags.go", pkg/proc/flags.go:L1)\n'
            '@p_2 = plan("Implement bounded run-file writer and non-blocking k-way heap reader in pkg/proc/spill_run.go", pkg/proc/spill_run.go:L1)\n'
            '@p_3 = plan("Wire SpillRun into pkg/proc/format_csv.go and pkg/proc/format_json.go preserving MaxBytes==0 fast path", pkg/proc/format_csv.go:L15)\n'
            '@p_4 = plan("Add bounded-memory csv-stream file-output and deadlock regression tests in pkg/proc/format_csv_test.go", pkg/proc/format_csv_test.go:L1)\n'
            "@b_1 -causes-> @inv_1\n"
            "@p_1 -satisfies-> @inv_2\n"
            "@p_2 -satisfies-> @inv_1\n"
            "@p_3 -satisfies-> @inv_1\n"
            "@p_3 -depends_on-> @p_1\n"
            "@p_3 -depends_on-> @p_2\n"
            "@p_4 -depends_on-> @p_3",
        ),
        (
            "longctx_ts_18file_query_ast",
            "typescript",
            "longctx_ts_18file_builder_plan",
            "Add typed `over(...)` window-clause support to `SelectBuilder` across `pg`, `mysql`, and `sqlite` dialects, creating new `src/sql/window_clause.ts` re-exported from `src/sql/index.ts`, without breaking existing `select().from().where()` SQL output.",
            [
                "src/sql/index.ts", "src/sql/expr.ts", "src/sql/select.ts", "src/sql/order.ts",
                "src/sql/group.ts", "src/sql/join.ts", "src/sql/params.ts", "src/sql/escape.ts",
                "src/dialects/pg/dialect.ts", "src/dialects/mysql/dialect.ts", "src/dialects/sqlite/dialect.ts",
                "src/dialects/pg/query.ts", "src/dialects/mysql/query.ts", "src/dialects/sqlite/query.ts",
                "tests/pg_window.test.ts", "tests/mysql_window.test.ts", "tests/sqlite_window.test.ts", "tests/select_p2p.test.ts",
            ],
            "src/sql/index.ts", "src/sql/select.ts", "src/dialects/pg/dialect.ts", "tests/pg_window.test.ts",
            '@b_1 = bug("SelectBuilder and dialect compilers lack typed WindowClause AST nodes and OVER() emission", src/sql/select.ts:L15)\n'
            '@inv_1 = invariant("WindowClause emits exact dialect-escaped OVER (PARTITION BY ... ORDER BY ... ROWS/RANGE ...) across pg, mysql, sqlite", src/dialects/pg/dialect.ts:L15)\n'
            '@inv_2 = invariant("Untouched select/from/where/join queries produce byte-identical SQL and bound params", src/sql/select.ts:L1)\n'
            '@c_1 = constraint("Anchor new file src/sql/window_clause.ts to its existing exporter src/sql/index.ts; reject invalid frame bounds", src/sql/index.ts:L1)\n'
            '@p_1 = plan("Create new file src/sql/window_clause.ts (WindowClause, over()) and re-export from src/sql/index.ts", src/sql/index.ts:L1)\n'
            '@p_2 = plan("Attach WindowClause support to SelectBuilder in src/sql/select.ts preserving non-window builders", src/sql/select.ts:L15)\n'
            '@p_3 = plan("Compile WindowClause in src/dialects/pg/dialect.ts, src/dialects/mysql/dialect.ts, and src/dialects/sqlite/dialect.ts", src/dialects/pg/dialect.ts:L15)\n'
            '@p_4 = plan("Add window clause unit + dialect SQL snapshot tests in tests/pg_window.test.ts", tests/pg_window.test.ts:L1)\n'
            "@b_1 -causes-> @inv_1\n"
            "@p_1 -satisfies-> @inv_1\n"
            "@p_2 -satisfies-> @inv_2\n"
            "@p_3 -satisfies-> @inv_1\n"
            "@p_2 -depends_on-> @p_1\n"
            "@p_3 -depends_on-> @p_2\n"
            "@p_4 -depends_on-> @p_3",
        ),
    ]

    for lid, lang, arch, req, all_files, f1, f2, f3, f4, dsl_out in long_repos:
        files_listing = f"FILES ({len(all_files)}):\n" + "\n".join(all_files)
        locks_listing = f"LOCKS_AND_ASYNC (4):\nSYNC [{f2}:L21] mutex/lock guard\nSYNC [{f2}:L52] channel/watermark boundary\nASYNC {f2} --async_boundary(Channel)--> {f3}"
        bounds_listing = (
            f"BOUNDARIES core=3 files | PUBLIC_ENTRY {f1}::DefaultOpts ({f1}:L1) | "
            f"PUBLIC_ENTRY {f2}::Run ({f2}:L15) | OUTSIDE_CALLERS {f3}, {f4}"
        )
        rows.append({
            "id": f"v3_{lid}",
            "mode": "spec_plan",
            "lang": lang,
            "archetype": arch,
            "verdict": "PLAN",
            "oracle_verified": True,
            "user_prompt": f"{LIVE_SPEC_PLAN_PROMPT}\n\n## TASK REQUEST\n{req}",
            "messages": [
                {
                    "role": "assistant",
                    "thinking": f"Large {len(all_files)}-file repo — start with batched `onto_oracle` `files`, `locks`, and `boundaries` queries instead of reading every file.",
                    "tool_calls": [
                        {"name": "onto_oracle", "arguments": {"verb": "ask", "args": "files"}},
                        {"name": "onto_oracle", "arguments": {"verb": "ask", "args": "locks"}},
                    ],
                },
                {"role": "tool", "name": "onto_oracle", "content": files_listing},
                {"role": "tool", "name": "onto_oracle", "content": locks_listing},
                {
                    "role": "assistant",
                    "thinking": f"Repo has {len(all_files)} files; narrow immediately via `ask boundaries` on `{f1}`, `{f2}`, `{f3}` and batch-read `{f1}` and `{f2}`.",
                    "tool_calls": [
                        {"name": "onto_oracle", "arguments": {"verb": "ask", "args": f"boundaries {f1} {f2} {f3}"}},
                        {"name": "read_file", "arguments": {"path": f1, "start_line": 1, "end_line": 120}},
                        {"name": "read_file", "arguments": {"path": f2, "start_line": 1, "end_line": 120}},
                    ],
                },
                {"role": "tool", "name": "onto_oracle", "content": bounds_listing},
                {"role": "tool", "name": "read_file", "content": _pad_file_content("core_opts", lang, 120)},
                {"role": "tool", "name": "read_file", "content": _pad_file_content("core_impl", lang, 120)},
                {
                    "role": "assistant",
                    "thinking": f"Now read the outside caller `{f3}` and test harness `{f4}` to verify untouched public methods and exact test entrypoints, then stop exploring and emit the tight grounded DSL.",
                    "tool_calls": [
                        {"name": "read_file", "arguments": {"path": f3, "start_line": 1, "end_line": 120}},
                        {"name": "read_file", "arguments": {"path": f4, "start_line": 1, "end_line": 100}},
                    ],
                },
                {"role": "tool", "name": "read_file", "content": _pad_file_content("outside_caller", lang, 120)},
                {"role": "tool", "name": "read_file", "content": _pad_file_content("unit_tests", lang, 100)},
                {
                    "role": "assistant",
                    "thinking": (
                        f"I have all verified line anchors across `{f1}`, `{f2}`, `{f3}`, and `{f4}` across this {len(all_files)}-file repo. "
                        "No further reads needed — close thinking cleanly and emit the concise, acyclic grounded DSL preserving untouched public methods."
                    ),
                    "content": dsl_out,
                },
            ],
        })

    # ------------------------------------------------------------------
    # Group 3: `sheriff_spot2` anti-over-edit / P2P regression catches
    # Directly teaches catching builders that gratuitously modify untouched
    # public methods (`Get`/`Format`/`Render`) beyond the spec (mvcc v5 lesson!).
    # ------------------------------------------------------------------
    over_edit_cases = [
        (
            "sheriff_cpp_gratuitous_get_format_edit",
            "cpp",
            "gratuitous_public_method_over_edit",
            "Fix `ShardCompactor::Compact` to retain entries with `published == false` during active flush while keeping `RetentionOpts{}` default-safe.",
            "src/shard/entry_store.cc",
            "@@ -42,6 +42,10 @@ Entry* EntryStore::Get(uint64_t id) {\n   auto it = entries_.find(id);\n   if (it == entries_.end()) return nullptr;\n+  if (!it->second.published) return nullptr;\n   return &it->second;\n }\n@@ -61,4 +65,5 @@ std::string EntryStore::Format(const Entry& e) {\n-  return e.key + \"=\" + e.val;\n+  return e.key + \"=\" + e.val + (e.published ? \"\" : \" (pending)\");\n }",
            "40 | Entry* EntryStore::Get(uint64_t id) {\n41 |   auto it = entries_.find(id);\n42 |   if (it == entries_.end()) return nullptr;\n43 |   if (!it->second.published) return nullptr;\n44 |   return &it->second;\n45 | }\n60 | std::string EntryStore::Format(const Entry& e) {\n61 |   return e.key + \"=\" + e.val + (e.published ? \"\" : \" (pending)\");\n62 | }",
            "1. `src/shard/entry_store.cc:43` (`REGRESSION_AND_SIDE_EFFECTS` / Lens 6): Gratuitously added `if (!it->second.published) return nullptr;` inside `EntryStore::Get()`. The user request only asked to fix `ShardCompactor::Compact`, NOT hide pending entries from existing `EntryStore::Get()` callers.\n"
            "2. `src/shard/entry_store.cc:61` (`REGRESSION_AND_SIDE_EFFECTS` / Lens 6): Appending `\" (pending)\"` inside `EntryStore::Format()` breaks existing string-format expectations for callers inspecting un-published entries. Revert both unrequested changes in `src/shard/entry_store.cc`.\n\n"
            "EXTRA_FILES_OR_OBLIGATIONS:\n"
            "- `src/shard/entry_store.cc:L40`: add `@inv_get_format_unchanged` preserving exact `Get()` and `Format()` behavior on `published == false` entries.\n\n"
            "EXTRA_CHECKS:\n"
            "- `ctest -R test_entry_store_get_and_format_preserve_pending`\n\n"
            "VERDICT: ACTION_REQUIRED",
        ),
        (
            "sheriff_py_gratuitous_repr_change",
            "python",
            "gratuitous_public_repr_over_edit",
            "Add a `diff_snapshots(a, b)` helper to `pkg/monitor/snapshots.py` without changing existing `TaskRecord.format_row()` CLI table output.",
            "pkg/monitor/snapshots.py",
            "@@ -18,4 +18,5 @@ class TaskRecord:\n     def format_row(self) -> str:\n-        return f\"{self.id}\\t{self.state}\\t{self.name}\"\n+        return f\"{self.id}\\t{self.state}\\t{self.name}\\t{self.generation}\"\n",
            "16 | class TaskRecord:\n17 |     def format_row(self) -> str:\n18 |         return f\"{self.id}\\t{self.state}\\t{self.name}\\t{self.generation}\"",
            "1. `pkg/monitor/snapshots.py:18` (`REGRESSION_AND_SIDE_EFFECTS` / Lens 6): `TaskRecord.format_row()` was gratuitously widened with a 4th `\\t{self.generation}` column, breaking existing 3-column CLI table parsers and P2P tests. Revert `format_row()` to its exact 3-column output.\n\n"
            "EXTRA_FILES_OR_OBLIGATIONS:\n"
            "- `pkg/monitor/snapshots.py:L17`: record `@inv_format_row_3col` pinning exact 3-column output.\n\n"
            "EXTRA_CHECKS:\n"
            "- `pytest -q tests/test_snapshots.py -k test_format_row_columns`\n\n"
            "VERDICT: ACTION_REQUIRED",
        ),
        (
            "sheriff_rust_clean_twin_no_over_edit",
            "rust",
            "clean_twin_bounded_scope_verified",
            "Add `RetryPolicy::with_jitter(bool)` defaulting to `false` so existing `RetryPolicy::default()` callers stay deterministic.",
            "src/retry.rs",
            "@@ -12,6 +12,11 @@ pub struct RetryPolicy {\n     pub max_attempts: usize,\n+    pub jitter: bool,\n }\n+impl RetryPolicy {\n+    pub fn with_jitter(mut self, enabled: bool) -> Self { self.jitter = enabled; self }\n+}",
            "10 | #[derive(Debug, Clone, Default)]\n11 | pub struct RetryPolicy {\n12 |     pub max_attempts: usize,\n13 |     pub jitter: bool,\n14 | }\n15 | impl RetryPolicy {\n16 |     pub fn with_jitter(mut self, enabled: bool) -> Self { self.jitter = enabled; self }\n17 | }",
            "Checked all 7 lenses against `src/retry.rs:10-17` and `tests/retry_test.rs:1-42`:\n"
            "- Lens 1–2: `RetryPolicy::default()` initializes `jitter: false` (neutral default) and `with_jitter(true)` is covered by unit tests.\n"
            "- Lens 6: Existing `next_delay()` for `jitter == false` is byte-identical; zero unrequested modifications to other public methods.\n\n"
            "VERDICT: NO_DEVIATIONS_FOUND",
        ),
    ]

    for sid, lang, arch, orig_req, path, diff_txt, file_txt, verdict_txt in over_edit_cases:
        review_input = {
            "revision": 3,
            "receipt": {
                "verdict": "UNKNOWN",
                "taints": [],
                "unknowns": [f"dynamic_test_only:{path}"],
                "receipt_hash": f"rcpt_{sid[:10]}",
            },
            "changed_paths": [path],
            "diff": diff_txt,
        }
        verdict = "NO_DEVIATIONS_FOUND" if "NO_DEVIATIONS_FOUND" in verdict_txt else "ACTION_REQUIRED"
        rows.append({
            "id": f"v3_{sid}",
            "mode": "sheriff_spot2",
            "lang": lang,
            "archetype": arch,
            "verdict": verdict,
            "oracle_verified": True,
            "user_prompt": (
                f"{LIVE_SPOT2_PROMPT}\n\n"
                f"## ORIGINAL USER REQUEST\n{orig_req}\n\n"
                f"## REVIEW_INPUT_JSON\n```json\n{json.dumps(review_input, indent=2)}\n```"
            ),
            "messages": [
                {
                    "role": "assistant",
                    "thinking": f"Inspect boundaries around `{path}` via `onto_oracle` and read the changed lines in `{path}` to check for public API boundary leaks and unrequested side effects on untouched callers.",
                    "tool_calls": [
                        {"name": "onto_oracle", "arguments": {"verb": "ask", "args": f"boundaries {path}"}},
                        {"name": "read_file", "arguments": {"path": path, "start_line": 1, "end_line": 80}},
                    ],
                },
                {"role": "tool", "name": "onto_oracle", "content": f"BOUNDARIES core=1 | PUBLIC_ENTRY {path}:L10 | OUTSIDE_CALLERS tests/existing_p2p"},
                {"role": "tool", "name": "read_file", "content": file_txt},
                {
                    "role": "assistant",
                    "thinking": "Cross-checked diff against ORIGINAL USER REQUEST line by line under all 7 lenses. Ready to emit concise disposition without stamping GREEN.",
                    "content": verdict_txt,
                },
            ],
        })

    return rows


def main() -> int:
    rows = build_rows()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[swe-overnight-shard] WROTE {len(rows)} rows -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
