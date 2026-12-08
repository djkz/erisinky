# Cross-Language Synthesis: `google/anneal` + Anthropic "Unhobbling Agent Harnesses"

**Date:** 2026-12-08  
**Sources:**
- `google/anneal` (`META_PRINCIPLES.md`, `docs/extending/build-systems-and-receipts.md`, `docs/review-policy-design.md`, `docs/two-phase-bug-management.md`, `docs/red-teaming.md`, `docs/codex-review.md`, `skills/change-review/SKILL.md`)
- `claude.dev/blog/unhobbling-agent-harnesses/` (Lance Martin, Dec 8, 2026)

---

## 1. Cross-Language Primitives Pulled from `google/anneal`

1. **Bounded Review-Surface Receipt (`onto-oracle query receipt` — SHIPPED in v0.9.1):**
   - Anneal separates *finding* a proof/patch from *checking* it and shrinks review to **exactly two bounded surfaces**:
     1. **`SPEC_SURFACE`**: stated `constraint` & `invariant` nodes + proof status.
     2. **`TRUST_AUDIT_SURFACE`**: every `assumption`, every `WAIVED` mutant + reason, and every taint flag (`STALE`, `OPEN`, `DISPROVED`, `UNGROUNDED_ASSUMPTION`).
   - Content-addressed `receipt_id` lets evidence carry forward across no-op rebases (identity = content hash, not commit metadata).
2. **Touched-Path Accounting (`git status --porcelain=v1 -uall` / `git diff --raw --no-renames --text --no-ext-diff`):**
   - Every added/modified/deleted file must be explicitly accounted for (`edit`/`bug`/`constraint` node) or flagged `UNACCOUNTED_TOUCHED_PATHS` — catching accidental edits to existing test files (`scc`'s `formatters_test.go`) or stray temp files.
3. **No Security Theater — Total Defenses vs Explicit Assumptions:**
   - Never fake coverage with bypassable band-aids (`0/0 = 100%`, silent fallback). Either enforce structurally/mechanically OR record an explicit `assumption` in the `TRUST_AUDIT_SURFACE`.
4. **Two-Phase Fail-Closed Containment (`Phase 0 Tripwire → Phase 1 Root Fix`):**
   - Unsupported constructs fail closed (`UNCHECKED` / `UNSUPPORTED`) rather than failing open; Phase 1 deletes the tripwire and flips the negative regression test to positive.
5. **Cross-Family Gate 2 Review + Fix-Only Re-Push:**
   - Pair different model families (`Inkling` / `Gemini` author ↔ `Astra` reviewer) to break correlated blind spots. If a follow-up patch touches only already-changed non-spec files to fix a Gate 2 finding, carry forward prior local review without redundant re-audits.
6. **Reviewer Sandbox Hygiene:**
   - Never launch a reviewer host inside an unaudited candidate working tree that modifies `AGENTS.md`/`CLAUDE.md`/`mcp_config.json`; inspect via read-only `git diff` from clean base.

---

## 2. Harness Calibration from Anthropic "Unhobbling Agent Harnesses"

Direct anti-patterns to **strip** from our harness & prompts (especially as models get stronger):

| Anti-Pattern | Measured Penalty (`claude.dev`) | Action for Our Harness + `onto-oracle` |
|---|---|---|
| **Verification rituals** ("double-check after every action") | `+23%` cost, `0%` gain | Remove per-action rituals; run **one final completion gate** (`query receipt` + `mutate`) and send ONLY concrete failures back. |
| **Per-step / per-tool reviewer** | `+89%` cost, `0%` gain | Run Sheriff / Gate 2 **once on finished work** (not after every tool call!). |
| **Prompt boosters** (`IMPORTANT`, `MUST`, `CRITICAL`, "be extra careful") | `+11%` cost | Strip ALL-CAPS boosters; control depth via `effort` / loop count (`2L` vs `4L-5L`) instead. |
| **Rigid step recipes & overlapping narrow tools** | Hobbles frontier models (Claude Code cut >80% of system prompt) | Give goal + completion criteria + **8 general MCP tools** (`onto_*`), not 30 single-purpose tools. |
| **Hiding real time/token limits** | Causes mid-patch timeouts (`scc`/`bandit` `1200s` before `git commit`!) | Always show real remaining time & KV budget so agents pace work and commit cleanly before timeout. |
| **Missing environment-problem reporting tool** | Hides harness/tool bugs in unattended runs | Keep our `DEBRIEF_LEDGER.jsonl` + Phase-2 Post-Mortem Reveal loop (which caught `mutate`'s Python `.pyc` poisoning bug & equivalent-mutant Goodharting!). |
