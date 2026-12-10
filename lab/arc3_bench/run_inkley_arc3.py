#!/usr/bin/env python3
"""Naked Inkley vs Inkley + 4-Verb `onto-oracle` ARC-AGI-3 Runner (Batch 1 -> 5).

Plays official local ARC-AGI-3 games strictly blind via `arc3_bridge.py` using local `Inkling 2 Mini`
(`$0` on M5 Max). Supports `--mode naked` (raw frames/diffs) and `--mode oracle` (4-verb `onto-oracle`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import tempfile
import time
from pathlib import Path

VENV_PY = "/Users/tima/erisinky-wt/exp-lab/lab/arc3_bench/.venv/bin/python"
BRIDGE = "/Users/tima/erisinky-wt/exp-lab/lab/arc3_bench/arc3_bridge.py"
INKLING_BIN = "/Users/tima/erisinky/target/release/inkling"
MODEL_PATH = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf"
DSPARK_PATH = "/Users/tima/erisinky-wt/exp-lab/lab/results/varloop-mtp-scale300-best-acc.safetensors"
ORACLE_BIN = "/Users/tima/.local/bin/onto-oracle"

SYS_NAKED = """You are playing an unknown interactive grid puzzle game (ARC-AGI-3). You do NOT know the rules beforehand; discover the mechanics from frame diffs and beat levels (`levels_completed`).
At each turn, output ONE move line:
  MOVE: ACTION1
  (or ACTION2 / ACTION3 / ACTION4 / ACTION5, or `MOVE: ACTION6 <x> <y>` for coordinate games; optionally add `x<N>` e.g. `MOVE: ACTION1 x3` to repeat up to 5 steps).
Keep reasoning crisp and output a `MOVE:` line."""

SYS_ORACLE = """You are playing an unknown interactive grid puzzle game (ARC-AGI-3) with `onto-oracle` to track mechanics, ruled-out hypotheses, and prove multi-step plans.
At each turn, output either:
- Tool lines starting with `ORACLE:` (`note @h1 = assumption("...", ...)`, `ask status|render`, `check --py "..."`) to record rules or test a move plan, AND/OR
- One game action line: `MOVE: ACTION1` (or `ACTION2..5`, or `MOVE: ACTION6 <x> <y>`, optional `x<N>` repeat).
Record every falsified hypothesis so you never repeat dead moves, and use `ORACLE: check --py` when simulating multi-step paths."""


def run_bridge(argv: list[str]) -> str:
    p = subprocess.run([VENV_PY, BRIDGE] + argv, capture_output=True, text=True, timeout=30)
    return (p.stdout + ("\n" + p.stderr if p.stderr.strip() else "")).strip()


def run_oracle(state: str, cmd_line: str) -> str:
    try:
        parts = shlex.split(cmd_line.strip())
    except ValueError:
        parts = cmd_line.strip().split()
    if not parts:
        return "(empty)"
    p = subprocess.run([ORACLE_BIN, "--state", state] + parts, capture_output=True, text=True, timeout=30)
    out = (p.stdout + ("\n" + p.stderr if p.stderr.strip() else "")).strip()
    return out[:2500] if out else "(no output)"


def run_inkling(sys_prompt: str, prompt_text: str, effort: str, seed: int, max_tokens: int, fast: bool, adapter: str = "") -> tuple[str, float]:
    t0 = time.time()
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write(prompt_text)
        pf = tf.name
    try:
        cmd = [
            INKLING_BIN, "run",
            "-m", MODEL_PATH,
            "--fast" if fast else "--slow",
            "--dspark", DSPARK_PATH,
            "--effort", effort,
            "--seed", str(seed),
            "-n", str(max_tokens),
            "--hide-thinking",
            "--system", sys_prompt,
            "-f", pf,
        ]
        if adapter:
            cmd += ["--adapter", adapter]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        raw = re.sub(r"\x1b\[[0-9;]*m", "", p.stdout or "")
        return raw.strip(), round(time.time() - t0, 1)
    finally:
        try:
            os.unlink(pf)
        except OSError:
            pass


def compact_obs(obs: str, include_map: bool) -> str:
    if include_map:
        return obs
    lines = obs.splitlines()
    out = []
    for ln in lines:
        if ln.startswith("MAP_32x32"):
            break
        out.append(ln)
    return "\n".join(out)


def play_game(game_id: str, mode: str, max_turns: int, effort: str, seed: int, max_tokens: int, fast: bool, adapter: str = "") -> dict:
    sys_prompt = SYS_ORACLE if mode == "oracle" else SYS_NAKED
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=f"arc3_{mode}_{game_id}_") as td:
        sess_path = os.path.join(td, "session.json")
        state_path = os.path.join(td, "world.onto")
        init_obs = run_bridge(["start", game_id, "--session", sess_path])
        cur_obs = init_obs
        move_log: list[str] = []
        oracle_calls = 0
        moves_taken = 0
        invalid_turns = 0

        for turn in range(1, max_turns + 1):
            # Keep context razor-lean: compact object summary + diffs (no giant 32x32 hex grid burning <think> tokens!)
            parts = []
            if move_log:
                parts.append("Recent moves & diffs:\n" + "\n".join(move_log[-10:]))
            parts.append(f"Current observation:\n{compact_obs(cur_obs, include_map=(turn == 1))}")
            if mode == "oracle" and os.path.exists(state_path):
                ost = run_oracle(state_path, "query render")
                parts.append(f"World Model (`onto-oracle`):\n{ost[:1000]}")
            prompt = "\n\n---\n\n".join(parts) + f"\n\nTurn {turn}/{max_turns}: be concise (<120 words) and output `MOVE: ACTION<N>` (or `MOVE: ACTION6 <x> <y>`)."
            reply, dt = run_inkling(sys_prompt, prompt, effort, seed + turn, max_tokens, fast, adapter)
            clean = re.sub(r"^\(thinking…\)\s*", "", reply).strip()

            ran_oracle = False
            if mode == "oracle":
                olines = [m.group(1).strip() for m in re.finditer(r"(?im)^ORACLE:\s*(.+)$", clean)]
                if not olines and "ORACLE:" in clean:
                    for m in re.finditer(r'ORACLE:\s*([^}\n]+)', clean):
                        olines.append(m.group(1).strip().rstrip('}"\' '))
                if not olines:
                    for m in re.finditer(r'"(?:command|cmd|args)"\s*:\s*"((?:\\.|[^"\\])+)"', clean):
                        c_s = m.group(1).replace('\\"', '"').replace("\\'", "'").replace('\\n', '\n').strip()
                        c_s = re.sub(r'^onto-oracle\s+', '', c_s)
                        if c_s:
                            olines.append(c_s)
                for ol in olines[:2]:
                    ol = ol.replace('\\"', '"').replace("\\'", "'").strip()
                    ran_oracle = True
                    oracle_calls += 1
                    ores = run_oracle(state_path, ol)
                    move_log.append(f"t{turn} ORACLE `{ol}` -> {ores[:220].replace(chr(10), ' | ')}")
                    print(f"  [{mode}:{game_id} t={turn:2d}/{max_turns} {dt:4.1f}s] ORACLE `{ol[:60]}` -> {ores.splitlines()[0] if ores else '(ok)'}", flush=True)

            mv_m = re.search(r"MOVE:\s*ACTION([1-7])(?:\s+(\d+)\s+(\d+))?(?:\s+x(\d+))?", clean, re.I)
            if not mv_m:
                mv_m = re.search(r"ACTION([1-7])(?:\s+(\d+)\s+(\d+))?", clean, re.I)
            if mv_m:
                act = int(mv_m.group(1))
                x = int(mv_m.group(2)) if mv_m.group(2) else 0
                y = int(mv_m.group(3)) if mv_m.group(3) else 0
                rep = min(5, max(1, int(mv_m.group(4)))) if mv_m.lastindex and mv_m.lastindex >= 4 and mv_m.group(4) else 1
                argv = ["step", "--session", sess_path, "--action", str(act), "--repeat", str(rep)]
                if act == 6:
                    argv += ["--x", str(x), "--y", str(y)]
                step_obs = run_bridge(argv)
                cur_obs = step_obs
                moves_taken += rep
                lines = step_obs.splitlines()
                head = lines[0] if lines else ""
                diff_ln = lines[1] if len(lines) > 1 else ""
                move_log.append(f"t{turn} ACTION{act}" + (f"({x},{y})" if act == 6 else "") + (f"x{rep}" if rep > 1 else "") + f" -> {head} | {diff_ln}")
                print(f"  [{mode}:{game_id} t={turn:2d}/{max_turns} {dt:4.1f}s] ACTION{act}x{rep} -> {head} | {diff_ln}", flush=True)
            elif not ran_oracle:
                invalid_turns += 1
                move_log.append(f"t{turn} INVALID (output a concrete `MOVE: ACTION<N>` line)")
                print(f"  [{mode}:{game_id} t={turn:2d}/{max_turns} {dt:4.1f}s] INVALID: {clean[:90]}", flush=True)

            sess = json.loads(Path(sess_path).read_text())
            if sess.get("win_levels", 0) > 0 and sess.get("levels_completed", 0) >= sess["win_levels"]:
                break

        sess = json.loads(Path(sess_path).read_text())
        return {
            "game_id": game_id,
            "mode": mode,
            "levels_completed": sess.get("levels_completed", 0),
            "win_levels": sess.get("win_levels", 0),
            "moves_taken": len(sess.get("moves", [])),
            "turns": max_turns,
            "oracle_calls": oracle_calls,
            "invalid_turns": invalid_turns,
            "wall_s": round(time.time() - t0, 1),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", required=True, help="Comma-separated ARC-3 game IDs")
    ap.add_argument("--mode", choices=["naked", "oracle"], default="naked")
    ap.add_argument("--max-turns", type=int, default=15)
    ap.add_argument("--effort", default="0.7")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--slow", action="store_true", help="Use exact --slow instead of --fast")
    ap.add_argument("--adapter", default="", help="Optional .ilora adapter path")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = []
    for g in [x.strip() for x in args.games.split(",") if x.strip()]:
        print(f"\n=== ARC-3 [{args.mode}{'+lora' if args.adapter else ''}] {g} (max_turns={args.max_turns}, effort={args.effort}) ===", flush=True)
        r = play_game(g, args.mode, args.max_turns, args.effort, args.seed, args.max_tokens, not args.slow, args.adapter)
        out.append(r)
        print(f"  => RESULT {g}: levels={r['levels_completed']}/{r['win_levels']} moves={r['moves_taken']} oracle={r['oracle_calls']} wall={r['wall_s']}s", flush=True)

    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
