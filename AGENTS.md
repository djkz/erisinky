---
description: Standing project laws, architecture boundaries, training goals, and hard constraints for erisinky / onto-oracle / inkling.
---

# Standing Project Laws (Always Active — Never Drift or Forget)

## 1. Discipline & Memory
- **No flattery / filler:** Never write "good catch", "great point", or excuses. Be concise, blunt, and factual.
- **No silent downgrades:** Never substitute a dumbed-down stub for a requested 1:1 design. If something is not at feature parity, state it explicitly before running.
- **Overnight autonomy:** When the user says they are "out for the night", do not stop early — queue the full chain of work and monitor cleanly.
- **Mandatory persistence:** Whenever a major architectural rule, training goal, or verified result changes, update ALL three: (1) this `AGENTS.md`, (2) `memory_lab/data/memory.db` (`dream_crystals` + `pg_memory_sync.py` to `:5499`), and (3) `/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench/EXPERIMENT_AND_RSI_LEDGER.md`.

## 2. Native Rust First — Zero Python Sprawl
- **`onto-oracle` (`/Users/tima/erisinky-wt/exp-lab/crates/onto-oracle`, single ~1.3 MB static Rust binary)** owns ALL AST/call/import/sync indexing, inline DSL `note` proof graphs, **bottom-up orthogonal DAG plan compression (`ask plan --json`)**, `<600t` worker packets (`ask <file>`), assumption auditing (`ask assumptions`), lock-hotspot / untouched-file / balanced-diff analysis, and proof verification (`check`).
- **4-verb API invariant:** Keep `onto-oracle` and `onto-research` strictly at 4 top-level verbs (`init`, `ask`, `note`, `check`). Put new capabilities under the hood, never add new top-level verbs.
- **Self-oracle RSI:** After editing `crates/onto-oracle`, always run `onto-oracle` on itself (`crates/onto-oracle/self_proof.onto` -> `VERDICT: UNTAINTED`, `ASSUMPTIONS_AUDIT -> CLEAN`) and rebuild macOS + static Linux `amd64`/`arm64` binaries.
- **`inkling_session` (`/Users/tima/erisinky/src/bin/inkling_session.rs`)** owns Metal inference (`Q8_HYBRID`, `4L`, `ws5p`, `dspark`, `AdaptiveK`, `1L .zrk` Zero-RoPE slabs, `FORK_SESSION`, `SNAP`/`RESTORE`, `PersonaHook`).
- **Thin Python only:** Python in `lab/oracle_bench/` is strictly a thin Docker / eval / harvest pipe (ONE eval runner, ONE Astra `spec.onto` harvester). Move graph/DAG/diff/hotspot logic into Rust `onto-oracle` and delete obsolete one-off experiment `.py` scripts.

## 3. Core Training & Planner Parity Goal (Factorization Theorem)
- **Proved theorem:** Given Astra's frozen 21-note grounded `spec.onto` (`@b_*` bugs, `@inv_*` invariants, `@c_*` constraints, `@p_*` per-file contracts -> `onto-oracle note -` -> `ask <file>` + `ask plan --json`, zero code written by Astra), local Base Inkling 2 Mini executed **`14/14` (`100%`) of the spec on `try=0` in `122.1s @ 121.6 tok/s`** (`N=2` clusters).
- **1:1 Feature Parity Requirement:** Local Stage 2.5 Spec-Planner MUST match Astra's full grounded `spec.onto` workflow (`bug`/`invariant`/`constraint`/`assumption`/`plan` DSL anchored to `file:L#` + exact per-file contracts -> `onto-oracle note -` -> `ask plan --json` + `ask <file>`). Never settle for a 1-shot `INV:` one-liner stub.
- **Unified Oracle Planner Training (Single Engine, Not Task LoRAs):**
  - Do NOT keep underperforming task-specific LoRAs (`archivist`, `distill_4to2`, etc.).
  - Harvest Astra (`codex exec`, Spec-Only mode, `0` code edits) generating real 15–25 note `spec.onto` proof graphs on **strictly disjoint public SWE repos**, verified via `ask plan --json` + local Base Inkling clean builds.
  - Train **ONE unified local Oracle Spec-Planner** (plus Sheriff review where needed) on `rig`'s RTX 4080 to reproduce Astra's `spec.onto` **1:1**, using **unmasked `<think>`** (supervise thinking + DSL output, verifying EOS token `200006` `<|content_model_end_sampling|>`).
- **Zero contamination / zero benchmaxxing:** Eval tasks (`LiveBench 2.0`, `TB4` `wal`/`mvcc`, `DeepSWE v1.1` 5 tasks) must NEVER enter training harvests; all harness improvements must be 100% general.

## 4. Benchmarks & Execution Rules (Zero Invented Caps)
- **ZERO invented caps:** Never invent arbitrary turn caps, artificial wall-clock timeouts (e.g. `1200s`), or tight token caps (`-n 1536`) that abort valid runs. Use official `task.toml` `[agent].timeout_sec`, unlimited turns, generous per-turn budgets (`4096`/`8192`+), and close thinking strictly with `<|content_text|>` (never `<|end_message|><|message_model|>`).
- **Primary eval suite (low-root, high-signal):** LiveBench 2.0 Coding (3), Terminal-Bench 4.1 (`wal-recovery-ordering`, `mvcc-lsm-compaction`), DeepSWE v1.1 (5 tasks). Compare apples-to-apples against archived baselines: `Eriskii` Q4 floor (`3/10`), `Q8_HYBRID` simple floor (`3/10`), Frontier `gpt-6.2-sol high` (`8/10` — failed `wal` `96/97` and `termenv` `34/35`).
- **Small-batch go/no-go:** Validate on 1 -> 2 -> 3 hard tasks before running full suites. Drop underperforming features and default the proven winners (`Q8_HYBRID`, `4L`, `ws5p`, `dspark`, `AdaptiveK`, `1L .zrk` mounts, clean `N=2..4` forked builders, Spot-2 7-Skeptic Sheriff).

## 5. Hardware, Git, Merge Discipline & Workspace Boundaries
- **Strict Experiment Lifecycle (Zero Lost Wins, Zero Rotting Branches):**
  1. **WIN -> MERGE -> VERIFY -> DELETE:** When an experiment proves a measured win, merge/cherry-pick it cleanly onto trunk (`inkarus` or `exp-lab`), run `cargo test` + parity check, push to `fork`, and **immediately `git worktree remove` + `git branch -d`** the merged experiment branch/worktree. Never leave merged experiment worktrees rotting on disk.
  2. **LOSS / REFUTED -> RECORD -> DELETE:** Record a 1-line empirical entry in `EXPERIMENT_AND_RSI_LEDGER.md` DROP table, then **immediately delete** the experiment branch, worktree, temp `.py` script, and checkpoints.
  3. **Zero Silent Discards:** Never delete any unmerged branch (`git branch --no-merged`), worktree, or dirty diff without first verifying whether it holds an unmerged win and either merging it or getting explicit user sign-off to drop it.
- **One local M5 Max GPU job at a time:** Never run `ink-serve` or a second local Metal model during an eval. Cloud `codex exec` and `rig` RTX 4080 (`ssh rig`) run freely in parallel.
- **Git push ONLY to `fork`:** (`fork/inkarus`, `fork/exp-lab`) — NEVER push to `origin`.
- **No blog edits** unless explicitly requested.
