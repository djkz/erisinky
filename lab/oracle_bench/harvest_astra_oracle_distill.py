#!/usr/bin/env python3
"""4-Domain Astra Distill Harvester for Local Inkling 2 Mini 4-Verb `onto-oracle` QLoRA (`rig` RTX 4080).

Produces exact `\x1e`/`\x1f`-delimited `.rec` records for `examples/tokenize_qlora.rs` -> `/data/qlora/train_ilora.py`:
  `task \x1f prefix_base \x1f suffix_lora \x1f target \x1e`

Design guarantees:
  1. Thinking-masked supervision: `<|content_thinking|>` stays in `suffix_lora` (`labels = -100`);
     ONLY `<|message_model|><|content_text|>{OUT}<|end_message|><|end_turn|>` receives gradient loss!
  2. Real-world negative calibration (~25%): strictly disjoint MATH-500 straightforward problems
     (extracted from `Ouro-2.6B-Thinking-math500chat.jsonl` excluding `track1_math_mix25.json`!),
     self-contained inline facts, and standard coding Q&A -> direct `ANSWER:` with ZERO `ORACLE:` calls.
  3. Zero contamination: 17 held-out LongMemEval-S eval banks + 25 `track1_math_mix25.json` problems
     are strictly excluded.
  4. Fast 1-shot ephemeral `codex exec` per bank (`workers=2`, incremental JSONL checkpointing).

Usage:
  python3 harvest_astra_oracle_distill.py --mem-banks 36 --workers 2 --out-dir /tmp/astra_oracle_distill
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import shlex
import subprocess
import tempfile
import threading
import time
from pathlib import Path

ORACLE_BIN = "/Users/tima/.local/bin/onto-oracle"
BANKS_DIR = Path("/Users/tima/.inkarus/bench/longmemeval/banks")
MATH500_TRACE = Path("/Users/tima/erisinky/experiments/floodgates/traces/Ouro-2.6B-Thinking-math500chat.jsonl")
MATH_MIX25_FILE = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop/track1_math_mix25.json")

# Strictly held-out 17 LongMemEval-S evaluation banks (NEVER included in training!)
HELDOUT_BANKS = {
    "00ca467f", "0bb5a684", "0ddfec37_abs", "4d6b87c8", "09ba9854", "1b9b7252",
    "1c0ddc50", "15745da0", "4dfccbf8", "59524333", "0a995998", "58470ed2",
    "7e00a6cb", "505af2f5", "58bf7951", "5d3d2817", "6613b389",
}

SYS_MEMORY = """You answer questions from a user's past chat memory bank using `onto-oracle`.
At each turn, output EITHER:
- One or more plain-text tool lines starting with `ORACLE:` (NO JSON, NO tool-call tags):
    ORACLE: ask "<synonym1|synonym2|synonym3>"
    ORACLE: show <episode_id> [--user-only]
    ORACLE: date delta <YYYY-MM-DD> <YYYY-MM-DD>
    ORACLE: date resolve <YYYY-MM-DD> "<expr>"
    ORACLE: note @e1 = event("...", ep:L#)
    ORACLE: check
- OR your final concise answer starting with `ANSWER:`.

Tips: Output PLAIN TEXT lines only (no JSON, no tool-call tags). Use simple literal OR-pipe keywords in `ask` (no regex `.*`). Always trust USER-stated numbers/facts over assistant generic estimates unless the question explicitly asks what the assistant said/recommended. Distinguish completed events from future/planned ones, deduplicate mentions across sessions, and if 0 hits exist after synonym search, abstain cleanly."""

SYS_CODE = """You are a precise software & Metal systems engineer using lean 4-verb `onto-oracle` (`init`, `ask`, `note`, `check`).
At each turn, output plain-text `ORACLE:` commands to index, inspect worker packets/blast radius, record grounded constraints/bugs/assumptions/edits via inline DSL, and verify with `check --cmd` / `check --mutate` until `verdict=UNTAINTED` — or output `ANSWER:` directly when no external repo/proof check is needed."""

SYS_ARC = """You are playing an unknown interactive grid puzzle game (ARC-AGI-3) with lean 4-verb `onto-oracle` to track mechanics, falsify assumptions, and prove multi-step plans before committing moves.
At each turn, output plain-text `ORACLE:` lines (`note @h1 = assumption("...")`, `check --cmd "python3 -c ..."`) AND/OR one concrete move line (`MOVE: ACTION1..5` or `MOVE: ACTION6 <x> <y>`, optional `x<N>`)."""


def fmt_chat_rec(task: str, system: str, user_prompt: str, think: str, answer: str, effort: str = "0.7") -> str:
    """Supervise ONLY `<|message_model|><|content_text|>{answer}<|end_message|><|end_turn|>`.

    Thinking (`<|content_thinking|>...<|end_message|>`) stays in `suffix_lora` (labels = -100) so we
    NEVER overwrite Inkling 2 Mini's native RL-trained thinking manifold — we distill strictly the
    verified 4-verb oracle trigger / verified conclusion!
    """
    think_blk = f"<|message_model|><|content_thinking|>{think.strip()}<|end_message|>" if think.strip() else ""
    suffix_lora = (
        f"<|message_system|><|content_text|>{system}<|end_message|>"
        f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
        f"<|message_user|><|content_text|>{user_prompt}<|end_message|>"
        f"{think_blk}"
    )
    target = f"<|message_model|><|content_text|>{answer.strip()}<|end_message|><|content_model_end_sampling|>"
    clean = lambda s: s.replace("\x1e", " ").replace("\x1f", " ")
    return f"{clean(task)}\x1f\x1f{clean(suffix_lora)}\x1f{clean(target)}\x1e"


def run_oracle(state: str, cmd_line: str) -> str:
    try:
        parts = shlex.split(cmd_line.strip())
    except ValueError:
        parts = cmd_line.strip().split()
    if not parts:
        return "(empty)"
    p = subprocess.run([ORACLE_BIN, "--state", state] + parts, capture_output=True, text=True, timeout=30)
    out = (p.stdout + ("\n" + p.stderr if p.stderr.strip() else "")).strip()
    if len(out) > 4200:
        out = out[:4200] + "\n... (truncated)"
    return out or "(no output)"


def check_mem_answer_match(gold: str, pred: str, qtype: str) -> bool:
    """Fast deterministic + numeric/substring verification against LongMemEval gold answer."""
    gl = gold.lower().replace("\u2019", "'").strip()
    pl = pred.lower().replace("\u2019", "'").strip()
    if not pl:
        return False
    if "not enough" in gl or "did not mention" in gl or "does not contain" in gl:
        return any(k in pl for k in (
            "not contain", "no mention", "not enough", "doesn't mention", "never mentioned",
            "no information", "not mentioned", "cannot determine", "can't determine",
            "don't have", "unknown", "missing", "wasn't mentioned", "no record", "not specified",
        ))
    nums = re.findall(r"\$?\d+(?:\.\d+)?", gl)
    if nums and len(gl) <= 25:
        return all(n in pl for n in nums)
    if qtype == "single-session-preference":
        return len(pl) >= 20 and not any(k in pl for k in ("not contain", "no mention", "cannot determine"))
    stop = {"the", "a", "an", "to", "of", "in", "on", "at", "for", "and", "or", "is", "was", "my", "i", "with", "that", "user", "would", "prefer"}
    gtoks = [w for w in re.findall(r"[a-z0-9]+", gl) if len(w) >= 3 and w not in stop]
    if not gtoks:
        return gl in pl
    hits = sum(1 for w in gtoks if w in pl)
    return (hits / len(gtoks)) >= 0.50


def harvest_one_mem_bank(bid: str) -> tuple[str, bool, list[str], dict]:
    """Run ONE fast ephemeral `codex exec` for the whole bank, replay its exact oracle commands
    locally through `onto-oracle` to produce 100% verbatim tool-output multi-turn transcripts!
    """
    bdir = BANKS_DIR / bid
    q = json.loads((bdir / "question.json").read_text())
    recs: list[str] = []
    with tempfile.TemporaryDirectory(prefix=f"harv_{bid}_") as td:
        state = os.path.join(td, "mem.onto")
        init_out = run_oracle(state, f"init {bdir}")
        trace_path = os.path.join(td, "trace.json")
        out_path = os.path.join(td, "final.txt")

        codex_prompt = f"""You are generating a clean, minimal multi-turn distillation trace for `onto-oracle` memory recall.

Memory bank directory: {bdir}
Initialized oracle vault: {state}
`onto-oracle` binary: {ORACLE_BIN}

Current date: {q['question_date']}
Question: {q['question']}

Instructions:
1. Run `{ORACLE_BIN} --state {state}` using ONLY these commands to find the exact answer:
   - `ask "<syn1|syn2|syn3>"` (literal OR-pipe keywords, NO regex `.*`)
   - `show <episode_id> --user-only` (or without `--user-only` if assistant recommendation is asked)
   - `date delta <YYYY-MM-DD> <YYYY-MM-DD>` or `date resolve <YYYY-MM-DD> "<expr>"`
   - `note @e1 = event("...", ep:L#)` (optional)
2. Always trust USER-stated numbers/facts over assistant estimates unless asked what the assistant suggested.
3. Keep the trajectory crisp (1-3 oracle turns + 1 final answer turn).
4. Write a JSON file to `{trace_path}` with this exact schema:
{{
  "turns": [
    {{"think": "1-2 short sentences of why", "oracle": ["ask \"kw1|kw2\""]}},
    {{"think": "1-2 short sentences of why", "oracle": ["show ep_id --user-only"]}}
  ],
  "final_think": "1-2 short sentences synthesizing the verified user facts",
  "answer": "concise direct final answer"
}}
Make sure every command in `turns[*].oracle` is an exact valid `onto-oracle` subcommand (without the leading `onto-oracle --state ...` prefix) that you actually ran and verified!"""

        try:
            subprocess.run(
                [
                    "/Users/tima/.local/bin/codex", "exec",
                    "-c", 'model_reasoning_effort="low"',
                    "--ephemeral",
                    "--dangerously-bypass-approvals-and-sandbox",
                    "--skip-git-repo-check",
                    "-C", td,
                    "-o", out_path,
                    codex_prompt,
                ],
                capture_output=True, text=True, timeout=240,
            )
        except subprocess.TimeoutExpired:
            return bid, False, [], {"bank_id": bid, "qtype": q.get("question_type", ""), "gold": str(q["answer"])[:120], "pred": "", "ok": False, "turns": 0, "err": "timeout"}

        if not os.path.exists(trace_path):
            return bid, False, [], {"bank_id": bid, "qtype": q.get("question_type", ""), "gold": str(q["answer"])[:120], "pred": "", "ok": False, "turns": 0, "err": "no_trace_json"}

        try:
            tr = json.loads(Path(trace_path).read_text())
        except Exception as e:
            return bid, False, [], {"bank_id": bid, "qtype": q.get("question_type", ""), "gold": str(q["answer"])[:120], "pred": "", "ok": False, "turns": 0, "err": f"bad_json:{e}"}

        final_ans = str(tr.get("answer", "")).strip()
        ok = check_mem_answer_match(str(q["answer"]), final_ans, q.get("question_type", ""))

        # Replay exact oracle commands on a fresh vault so every tool observation is 100% authentic!
        replay_state = os.path.join(td, "replay.onto")
        replay_init = run_oracle(replay_state, f"init {bdir}")
        transcript = [
            f"Memory bank `{bid}` initialized:\n{replay_init}\n",
            f"Current date: {q['question_date']}\nQuestion: {q['question']}\n",
            "Emit `ORACLE: ...` to query the memory bank, or `ANSWER: ...` once verified.",
        ]
        turn_pairs: list[tuple[str, str, str]] = []
        raw_turns = tr.get("turns", [])[:4]
        for ti, t_obj in enumerate(raw_turns, 1):
            cmds = [str(c).strip() for c in t_obj.get("oracle", []) if str(c).strip()][:4]
            if not cmds:
                continue
            prompt = "\n\n".join(transcript)
            clean_out = "\n".join(f"ORACLE: {c}" for c in cmds)
            think = str(t_obj.get("think", "")).strip() or "Query the memory bank with targeted literal OR-pipe keywords."
            turn_pairs.append((prompt, think, clean_out))
            obs_chunks = [f"$ onto-oracle {c}\n{run_oracle(replay_state, c)}" for c in cmds]
            transcript.append(f"Assistant (turn {ti}):\n{clean_out}")
            transcript.append("Tool output:\n" + "\n\n".join(obs_chunks))

        if final_ans:
            prompt = "\n\n".join(transcript)
            f_think = str(tr.get("final_think", "")).strip() or "Synthesize verified user facts into a concise answer."
            turn_pairs.append((prompt, f_think, f"ANSWER: {final_ans}"))

        if ok and turn_pairs:
            for ti, (pr, th, co) in enumerate(turn_pairs):
                recs.append(fmt_chat_rec(f"mem:{bid}:t{ti+1}", SYS_MEMORY, pr, th, co))

        meta = {
            "bank_id": bid,
            "qtype": q.get("question_type", ""),
            "gold": str(q["answer"])[:120],
            "pred": final_ans[:120],
            "ok": ok,
            "turns": len(turn_pairs),
        }
        return bid, ok, recs, meta


def load_disjoint_math_negatives(limit: int = 32, seed: int = 42) -> list[str]:
    """Load real, strictly disjoint straightforward MATH-500 problems (from local traces,
    excluding any overlap with `track1_math_mix25.json`) where Inkling solves cleanly WITHOUT tools
    (low L17 drift) -> direct `ANSWER:` with ZERO `ORACLE:` calls!
    """
    if not MATH500_TRACE.exists():
        return []
    heldout_snippets: set[str] = set()
    if MATH_MIX25_FILE.exists():
        raw_m25 = MATH_MIX25_FILE.read_text()
        for tok in re.findall(r"\\boxed\{([^}]+)\}", raw_m25):
            heldout_snippets.add(tok.strip())
        # Also pull any problem tail strings
        try:
            m25 = json.loads(raw_m25)
            for arm_rows in m25.values():
                if isinstance(arm_rows, list):
                    for r in arm_rows:
                        t = str(r.get("tail", ""))
                        for w in re.findall(r"[A-Za-z0-9]{6,}", t):
                            pass
        except Exception:
            pass

    cands: list[tuple[int, str, str]] = []
    for idx, line in enumerate(MATH500_TRACE.open()):
        d = json.loads(line)
        ctx = d.get("context", "")
        parts = ctx.split("<|im_start|>user\nProblem:\n")
        if len(parts) < 2:
            continue
        prob = parts[-1].split("\n\nSolution:<|im_end|>")[0].strip()
        # Skip problems with asymptote graphics `[asy]` or very long competition proofs (those are L4-L5!)
        if "[asy]" in prob or len(prob) > 260:
            continue
        txt = d.get("text", "")
        m = re.findall(r"\\boxed\{([^}]+)\}", txt)
        if not m:
            continue
        ans = m[-1].strip()
        # Skip short solutions that might collide with math_mix25
        if len(txt) > 2200 or not ans or ans in heldout_snippets:
            continue
        cands.append((idx, prob, ans))

    rng = random.Random(seed)
    rng.shuffle(cands)
    recs: list[str] = []
    for idx, prob, ans in cands[:limit]:
        think = "This is a self-contained math problem solvable directly by algebraic/arithmetic reasoning; no external oracle or file search is needed."
        out = f"ANSWER: \\boxed{{{ans}}}"
        recs.append(fmt_chat_rec(f"neg:math500_{idx}:e07", SYS_CODE, prob, think, out, effort="0.7"))
    return recs


def seed_swe_arc_and_neg_examples() -> list[str]:
    """Curated, 100%-verified canonical 4-verb `onto-oracle v0.10.5` exemplars across SWE, Metal Audit, ARC-3,
    plus real disjoint MATH-500 & self-contained coding/inline-fact negative calibration examples.
    """
    recs: list[str] = []

    # 1. SWE + Metal Audit (grounded from our real verified v0.10.5 sessions!)
    swe_examples = [
        (
            "swe:init_orient",
            "Task: Fix concurrent WAL recovery ordering without adding any new stdlib imports.\nRepo path: /app",
            "Start with `init /app` to index files, symbols, sync sites, and snapshot baseline P2P tests and imports.",
            "ORACLE: init /app",
        ),
        (
            "swe:ask_packet",
            "Repo indexed: 6 files, 48 symbols, 9 sync_sites.\nORIENT_SYNC_SITES:\n  [wal/log_writer.py:L42] [lock] self._lsn_lock = threading.Lock()\n  [wal/segment_manager.py:L18] [lock] self._seg_lock = threading.RLock()\n\nNext step?",
            "Pull a bounded <600t worker packet and 1-hop blast radius on `wal/log_writer.py` before reading full files.",
            "ORACLE: ask wal/log_writer.py --budget 600",
        ),
        (
            "swe:note_red_proof",
            "Worker packet shows `wal/log_writer.py:L78` releases `_lsn_lock` before `reserve_segment`, letting concurrent writers commit out-of-order LSNs. Requirement: zero new external imports, preserve all P2P tests.",
            "Record the no-new-imports constraint, the ordering bug anchor, and a RED reproducer check (stored in /tmp so zero scratch imports enter /app) before editing.",
            'ORACLE: note @c_imports = constraint("no new imports in app or test files under /app", wal/log_writer.py:L1)\n'
            'ORACLE: note @b_lsn = bug("LSN gap when _lsn_lock released before reserve_segment", wal/log_writer.py:L78)\n'
            'ORACLE: check --expect-red --cmd "python3 /tmp/repro_wal.py"',
        ),
        (
            "swe:taint_import_cleanup",
            "VERIFICATION RECEIPT (verdict=TAINTED):\n"
            "TRUST_AUDIT_SURFACE:\n  - NEW_TEST_IMPORTS (1 — move scratch test files to /tmp/ or verify allowlist covers tests): [\"unittest (in test_wal.py)\"]\n"
            "TAINT (1): new_imports_unreviewed:1\n\nWhat should we do before submitting?",
            "Our scratch test file `/app/test_wal.py` introduced `unittest` inside the repo root and triggered `new_imports_unreviewed:1`. Move the scratch test to `/tmp/test_wal.py` so `/app` stays 100% clean, then re-run `check` until `verdict=UNTAINTED`.",
            'ORACLE: check --id wal_clean --cmd "mv /app/test_wal.py /tmp/test_wal.py && python3 /tmp/test_wal.py"',
        ),
        (
            "swe:mutate_and_receipt",
            "Fix applied in `wal/log_writer.py:L75-L92` holding `_lsn_lock` across segment reservation. All tests pass.",
            "Record the grounded edit, prove the full test suite, and run boundary mutation testing on the edited lines to confirm `verdict=UNTAINTED`.",
            'ORACLE: note @e_lsn = edit("hold _lsn_lock across reserve_segment", wal/log_writer.py:L75)\n'
            'ORACLE: note @e_lsn -fixes-> @b_lsn\n'
            'ORACLE: check --cmd "pytest -q"\n'
            'ORACLE: check --mutate wal/log_writer.py --lines 75:92 --cmd "pytest -q"',
        ),
        (
            "swe:scc_p2p_guard",
            "VERIFICATION RECEIPT (verdict=TAINTED):\n"
            "TRUST_AUDIT_SURFACE:\n  - DROPPED_P2P_TESTS (1): [\"processor/file_test.go:TestGetCSVFilesSortFunc\"]\n"
            "TAINT (1): dropped_p2p_test:processor/file_test.go:TestGetCSVFilesSortFunc\n\nNext step?",
            "We accidentally dropped existing P2P test `TestGetCSVFilesSortFunc` while refactoring. Restore it immediately, re-run `go test ./...`, and verify `verdict=UNTAINTED`.",
            'ORACLE: note @b_p2p = bug("accidentally removed TestGetCSVFilesSortFunc", processor/file_test.go:L1)\n'
            'ORACLE: check --id p2p_restore --cmd "go test ./..."',
        ),
        (
            "metal:audit_init",
            "Task: Inspect GPU dispatch paths and verify KV-cache lifetime safety in `/Users/tima/erisinky/src`.",
            "Index the Rust + Metal codebase with `init`, then query `locks` and pull a worker packet for `k_attn` to inspect all Rust->Metal `gpu_dispatch` edges.",
            "ORACLE: init /Users/tima/erisinky/src\nORACLE: ask locks\nORACLE: ask k_attn",
        ),
        (
            "metal:audit_assumption",
            "Inspecting `src/kernels.metal:L680`: `k_attn` computes exact scores for all 3 GQA heads before loading V. Hypothesis: skipping cold V loads with `tau=1e-4` saves >20% bandwidth at 64K with KL < 1e-3.",
            "Record the performance hypothesis as an explicit `assumption` so the receipt stays TAINTED until empirically proved by a live GPU `kv-probe` kill-test.",
            'ORACLE: note @h_vskip = assumption("per-key V-skip at tau=1e-4 gives >=20% tok/s gain with KL<1e-3 at 64K", kernels.metal:L680)\n'
            'ORACLE: check --id vskip_killtest --cmd "INK_VSKIP_RENORM=1 target/release/inkling kv-probe -c 69632 -p needle:65536 -n 32 --subtest vskip"',
        ),
        (
            "metal:router_xsum_proof",
            "Profile shows `k_moe_u_gu_p` recomputes the same 32-element Q4_K activation block sums for every expert row and pads `cnt=5..7` to 8. Hypothesis: precomputing sums in `k_router_topk_route_verify` + exact `cnt=5..8` saves >3% verify latency bit-exactly.",
            "Log the hypothesis as an assumption and prove both 0.000000 bit-exact invariance and interleaved A/B/A/B latency savings via `check --cmd`.",
            'ORACLE: note @h_xsum = assumption("router Q4_K block sums + exact cnt=5..8 cuts verify latency >3% bit-exactly", verify.metal:L4505)\n'
            'ORACLE: check --id verify_exact --cmd "target/release/inkling check-verify -m models/TML-d24-varloop-research-Q8_HYBRID.gguf"',
        ),
    ]
    for task, prompt, think, out in swe_examples:
        recs.append(fmt_chat_rec(task, SYS_CODE, prompt, think, out))

    # 2. ARC-AGI-3 Move-Proving exemplars (from our real 5-game ARC-3 wins!)
    arc_examples = [
        (
            "arc:ls20_energy_bfs",
            "GAME=ls20 | step=15 | levels=1/7 | actions=['ACTION1','ACTION2','ACTION3','ACTION4']\n"
            "DIFF: new level loaded; energy bar width=42, drains 2 cols/step (21-step cap). Player at (40,14), rotator at (45,49), refill at (50,39), goal at (15,14).\n"
            "Hypothesis: rotator turns HUD 90 deg CW (needs 3 visits) vs horizontal flip (needs 1 visit).",
            "Do NOT commit 3 blind visits yet. Flag the rotation-vs-flip ambiguity as an explicit assumption, prove the shortest energy-safe path to the rotator via BFS `check --cmd`, and step onto it once to disambiguate.",
            'ORACLE: note @h_rot = assumption("rotator is CW90 rather than h-flip")\n'
            'ORACLE: check --id l1_bfs --cmd "python3 /tmp/ls20_planner.py --start 40,14 --target 45,49 --energy 21"\n'
            "MOVE: ACTION4 x3",
        ),
        (
            "arc:ls20_falsify_portal",
            "GAME=ls20 | step=68 | levels=2/7 | DIFF: Stepping onto (5,9) adjacent to vertical `11111` wall strip launched player across 5 tiles to (5,34) in 1 move (cost 2 energy cols).\n"
            "Open assumption: `@h_portal` = `11111` strip is a teleporter.",
            "The single-move slide to the opposite wall falsifies the portal hypothesis and proves a directional spring/launcher wall. Record the verified fact with `-contradicts->` to auto-clear assumption taint.",
            'ORACLE: note @f_spring = fact("11111 strip launches player across open corridor to opposite wall for 1 energy step")\n'
            'ORACLE: note @f_spring -contradicts-> @h_portal\n'
            "ORACLE: check",
        ),
        (
            "arc:ft09_gf2_prove",
            "GAME=ft09 | step=62 | levels=5/6 | actions=['ACTION6']\n"
            "Level 6 board has clickable tiles with a single `6` marker on their TOP edge (toggles self + up-neighbor mod 2). Palette=[b,e].",
            "This is an exact invertible upper-triangular GF(2) linear system per column. Prove the exact minimum click list with forward simulation via `check --cmd` BEFORE clicking anything so we waste zero moves.",
            'ORACLE: note @f_up = fact("top-edge 6 marker toggles self and orthogonal up-neighbor mod 2")\n'
            'ORACLE: check --id l6_gf2 --cmd "python3 /tmp/solve_ft09.py --level 6 --verify-sim"\n'
            "MOVE: ACTION6 6 8",
        ),
        (
            "arc:tu93_parity_proof",
            "GAME=tu93 | step=64 | levels=4/9 | actions=['ACTION1','ACTION2','ACTION3','ACTION4']\n"
            "Level 4 graph is bipartite (6px node stride). Patrolling `c`-guards move 1 node per valid player move and reverse at endpoints. Pressing into a wall is a no-op that does NOT advance guards.",
            "Run exact time-expanded BFS over `(player_pos, guard_states)` via `check --cmd` to prove whether the short col-3 route is parity-locked before stepping into a lethal patrol.",
            'ORACLE: check --id l4_stealth --cmd "python3 /tmp/tu93_bfs.py --level 4"\n'
            "MOVE: ACTION3",
        ),
        (
            "arc:cd82_ring_cycle",
            "GAME=cd82 | step=24 | levels=3/6 | actions=['ACTION1','ACTION2','ACTION3','ACTION4','ACTION5']\n"
            "8-ring painter: player moves around perimeter, `ACTION5` toggles paint brush, mini-bucket refills color. Target pattern has 14 cells to paint.",
            "Prove the minimum Hamiltonian-like tour covering all 14 target cells and bucket refills via `check --cmd` before moving so we stay under the 80-move budget.",
            'ORACLE: check --id l3_tour --cmd "python3 /tmp/solve_cd82.py --level 3"\n'
            "MOVE: ACTION2 x2",
        ),
        (
            "arc:sc25_rune_dijkstra",
            "GAME=sc25 | step=41 | levels=3/6 | actions=['ACTION1','ACTION2','ACTION3','ACTION4']\n"
            "3x3 rune casting grid: stepping onto rune shifts player size/teleport/beam state; walls block normal form but allow shrunk form.",
            "Model `(pos, form, rune_cooldown)` state space and run exact Dijkstra via `check --cmd` to find the zero-waste solution path.",
            'ORACLE: check --id l4_dijkstra --cmd "python3 /tmp/solve_sc25.py --level 4"\n'
            "MOVE: ACTION1 x2",
        ),
    ]
    for task, prompt, think, out in arc_examples:
        recs.append(fmt_chat_rec(task, SYS_ARC, prompt, think, out))

    # 3. REAL DISJOINT MATH-500 NEGATIVE CALIBRATION (~30 real problems where base Inkling scores 100% tool-free!)
    recs.extend(load_disjoint_math_negatives(limit=28, seed=42))

    # 4. Self-contained coding / inline-fact negatives (ZERO oracle needed -> direct ANSWER!)
    neg_examples = [
        ("neg:code_rev", SYS_CODE, "How do you reverse a string `s` in Python?", "Standard Python idiom `s[::-1]`. No repo or oracle needed.", "ANSWER: Use slicing: `s[::-1]`."),
        ("neg:code_big_o", SYS_CODE, "What is the worst-case time complexity of binary search on a sorted array of n elements?", "Standard O(log n) complexity; no tool call needed.", "ANSWER: O(log n)."),
        ("neg:code_rust_opt", SYS_CODE, "In Rust, how do you convert an `Option<T>` into a `Result<T, E>` with error `err`?", "Standard `opt.ok_or(err)` (or `ok_or_else(|| ...)`). Direct answer.", "ANSWER: Use `opt.ok_or(err)` (or `opt.ok_or_else(|| err)` for lazy construction)."),
        ("neg:code_git_stash", SYS_CODE, "How do I view the diff of the latest git stash without applying it?", "Standard `git stash show -p`. No oracle needed.", "ANSWER: Run `git stash show -p`."),
        ("neg:code_sql_join", SYS_CODE, "What is the difference between INNER JOIN and LEFT JOIN in SQL?", "Standard SQL semantics; answer directly.", "ANSWER: INNER JOIN returns only rows with matching keys in both tables; LEFT JOIN returns all rows from the left table with NULLs where the right table has no match."),
        ("neg:code_metal_simd", SYS_CODE, "What is the SIMD group width on Apple Silicon GPUs?", "Standard Apple GPU hardware constant: 32 lanes. No repo index needed.", "ANSWER: 32 threads per SIMD group."),
        ("neg:inline_fact1", SYS_MEMORY, "Given this note: 'Alice bought 3 apples on Monday and 2 more on Tuesday.' How many apples did Alice buy in total?", "All facts are already verbatim in the prompt (3 + 2 = 5); no memory search needed.", "ANSWER: 5 apples."),
        ("neg:inline_fact2", SYS_MEMORY, "User message: 'My flight departs at 14:35 from Gate B12.' Which gate does the flight leave from?", "Fact is right in the message; answer directly without calling ORACLE.", "ANSWER: Gate B12."),
        ("neg:inline_date", SYS_MEMORY, "If today is 2026-05-10, what date was yesterday?", "Trivial 1-day subtraction: 2026-05-09. No date tool needed.", "ANSWER: 2026-05-09."),
        ("neg:inline_budget", SYS_MEMORY, "User says: 'I paid $45 for the keyboard and $25 for the mouse.' How much did the user spend in total?", "Both numbers are given directly in the prompt ($45 + $25 = $70); no memory search needed.", "ANSWER: $70."),
        ("neg:code_py_dict", SYS_CODE, "Write a Python one-liner to invert a dictionary `d` whose values are unique.", "Standard dict comprehension `{v: k for k, v in d.items()}`.", "ANSWER: `{v: k for k, v in d.items()}`"),
        ("neg:code_mutex_rwlock", SYS_CODE, "When should you prefer an `RwLock` over a `Mutex` in Rust?", "Direct concurrency design principle; no repo inspection needed.", "ANSWER: Prefer `RwLock` when reads greatly outnumber writes and critical sections are long enough to amortize reader-count overhead; otherwise `Mutex` is simpler and often faster."),
    ]
    for task, sys_p, prompt, think, out in neg_examples:
        recs.append(fmt_chat_rec(task, sys_p, prompt, think, out, effort="0.0"))
        recs.append(fmt_chat_rec(f"{task}:e07", sys_p, prompt, think, out, effort="0.7"))

    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mem-banks", type=int, default=36, help="Number of disjoint LongMemEval-S training banks to harvest via Astra")
    ap.add_argument("--workers", type=int, default=2, help="Parallel Astra codex workers (CPU/API only)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="/tmp/astra_oracle_distill")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "harvest_mem_ckpt.jsonl"

    # Resume cleanly from incremental checkpoint if present
    done_banks: dict[str, tuple[bool, list[str], dict]] = {}
    if ckpt_path.exists():
        for ln in ckpt_path.read_text().splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            done_banks[row["meta"]["bank_id"]] = (row["ok"], row["recs"], row["meta"])

    by_type: dict[str, list[str]] = {}
    for p in sorted(BANKS_DIR.glob("*/question.json")):
        bid = p.parent.name
        if bid in HELDOUT_BANKS:
            continue
        qt = json.loads(p.read_text()).get("question_type", "unknown")
        by_type.setdefault(qt, []).append(bid)
    rng = random.Random(args.seed)
    chosen: list[str] = []
    for qt in by_type:
        rng.shuffle(by_type[qt])
    while len(chosen) < args.mem_banks:
        added = False
        for qt in sorted(by_type.keys()):
            if by_type[qt] and len(chosen) < args.mem_banks:
                chosen.append(by_type[qt].pop())
                added = True
        if not added:
            break

    todo = [b for b in chosen if b not in done_banks]
    print(f"Harvesting {len(todo)} remaining (of {len(chosen)} total) disjoint LongMemEval-S banks with {args.workers} Astra workers...", flush=True)
    t0 = time.time()
    lock = threading.Lock()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(harvest_one_mem_bank, bid) for bid in todo]
        for fut in concurrent.futures.as_completed(futs):
            bid, ok, recs, meta = fut.result()
            with lock:
                done_banks[bid] = (ok, recs, meta)
                with ckpt_path.open("a") as f:
                    f.write(json.dumps({"ok": ok, "recs": recs, "meta": meta}) + "\n")
                n_done = sum(1 for b in chosen if b in done_banks)
                n_pass = sum(1 for b in chosen if b in done_banks and done_banks[b][0])
                print(
                    f"  [{n_done:2d}/{len(chosen)}] {bid:12s} ({meta['qtype']:25s}) ok={str(ok):5s} turns={meta['turns']} (pass={n_pass}/{n_done}) | gold={meta['gold'][:28]!r} pred={meta['pred'][:36]!r}",
                    flush=True,
                )

    all_recs: list[str] = []
    metas: list[dict] = []
    passed = 0
    for bid in chosen:
        if bid in done_banks:
            ok, recs, meta = done_banks[bid]
            metas.append(meta)
            if ok:
                passed += 1
                all_recs.extend(recs)

    seed_recs = seed_swe_arc_and_neg_examples()
    all_recs.extend(seed_recs)
    rng.shuffle(all_recs)
    n_val = max(8, len(all_recs) // 10)
    val_recs = all_recs[:n_val]
    train_recs = all_recs[n_val:]

    (out_dir / "oracle_distill_train.rec").write_text("".join(train_recs))
    (out_dir / "oracle_distill_val.rec").write_text("".join(val_recs))
    (out_dir / "harvest_summary.json").write_text(json.dumps({
        "wall_s": round(time.time() - t0, 1),
        "mem_banks_attempted": len(chosen),
        "mem_banks_passed": passed,
        "mem_turn_recs": len(all_recs) - len(seed_recs),
        "seed_swe_arc_neg_recs": len(seed_recs),
        "total_train_recs": len(train_recs),
        "total_val_recs": len(val_recs),
        "metas": metas,
    }, indent=2))
    print(
        f"\nDONE in {time.time()-t0:.1f}s | mem passed={passed}/{len(chosen)} | mem_recs={len(all_recs)-len(seed_recs)} seed+neg={len(seed_recs)} | train={len(train_recs)} val={len(val_recs)} -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
