#!/usr/bin/env python3
"""Local Inkling 2 Mini + 4-Verb `onto-oracle` Memory Recall Benchmark (Batch 1 -> 2 -> 3).

Runs local `inkling` (TML-d24-varloop-research-Q8_HYBRID + tuned DSpark) in a lean multi-turn loop
over real LongMemEval-S `v1/slabs/` banks using our 4-verb `onto-oracle` (`init`/`ask`/`note`/`check`)
at `$0` on M5 Max.

Usage:
  python3 eval_inkley_oracle_mem.py --banks 00ca467f
  python3 eval_inkley_oracle_mem.py --banks 00ca467f,0bb5a684,0ddfec37_abs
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

INKLING_BIN = "/Users/tima/erisinky/target/release/inkling"
MODEL_PATH = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf"
DSPARK_PATH = "/Users/tima/erisinky-wt/exp-lab/lab/results/varloop-mtp-scale300-best-acc.safetensors"
ORACLE_BIN = "/Users/tima/.local/bin/onto-oracle"
BANKS_DIR = Path("/Users/tima/.inkarus/bench/longmemeval/banks")

SYSTEM_PROMPT = """You answer questions from a user's past chat memory bank using `onto-oracle`.
At each turn, output EITHER:
- One or more tool lines starting with `ORACLE:` (they will be executed and results returned):
    ORACLE: ask "<synonym1|synonym2|synonym3>"
    ORACLE: show <episode_id> [--user-only]   (omit --user-only when the answer is in an assistant reply!)
    ORACLE: date delta <YYYY-MM-DD> <YYYY-MM-DD>
    ORACLE: date resolve <YYYY-MM-DD> "<expr>"
    ORACLE: note @e1 = event("...", ep:L#)
    ORACLE: check
- OR your final concise answer starting with `ANSWER:`.

Tips: Output PLAIN TEXT lines only (no JSON, no tool-call tags). Use simple literal OR-pipe keywords in `ask` (no regex `.*`), e.g. `doctor|physician|appointment|Dr.`. Always trust USER-stated numbers/facts over assistant generic estimates unless the question explicitly asks what the assistant said/recommended. Distinguish completed user events from future/planned/hypothetical ones, deduplicate multiple mentions of the same event across sessions, and if 0 hits exist after synonym search, say the history does not contain that information. Once you have the verified facts from `show`, emit `ANSWER:` immediately."""


def run_oracle(state: str, cmd_line: str) -> str:
    try:
        parts = shlex.split(cmd_line.strip())
    except ValueError:
        parts = cmd_line.strip().split()
    if not parts:
        return "(empty command)"
    p = subprocess.run([ORACLE_BIN, "--state", state] + parts, capture_output=True, text=True, timeout=30)
    out = (p.stdout + ("\n" + p.stderr if p.stderr.strip() else "")).strip()
    if len(out) > 4500:
        out = out[:4500] + "\n... (truncated)"
    return out or "(no output)"


def run_inkling_turn(prompt_text: str, effort: str, seed: int, max_tokens: int, adapter: str = "") -> tuple[str, float]:
    t0 = time.time()
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write(prompt_text)
        pf = tf.name
    try:
        cmd = [
            INKLING_BIN, "run",
            "-m", MODEL_PATH,
            "--slow", "--dspark", DSPARK_PATH,
            "--effort", effort,
            "--seed", str(seed),
            "-n", str(max_tokens),
            "--hide-thinking",
            "--system", SYSTEM_PROMPT,
            "-f", pf,
        ]
        if adapter:
            cmd += ["--adapter", adapter]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        return (p.stdout or "").strip(), round(time.time() - t0, 1)
    finally:
        try:
            os.unlink(pf)
        except OSError:
            pass


def eval_bank(bank_id: str, effort: str, seed: int, max_turns: int, max_tokens: int, adapter: str = "") -> dict:
    bdir = BANKS_DIR / bank_id
    q = json.loads((bdir / "question.json").read_text())
    t_start = time.time()
    with tempfile.TemporaryDirectory(prefix=f"ink_onto_{bank_id}_") as td:
        state = os.path.join(td, "mem.onto")
        init_out = run_oracle(state, f"init {bdir}")
        transcript = [
            f"Memory bank `{bank_id}` initialized:\n{init_out}\n",
            f"Current date: {q['question_date']}\nQuestion: {q['question']}\n",
            "Emit `ORACLE: ...` to query the memory bank, or `ANSWER: ...` once verified.",
        ]
        oracle_calls = 0
        final_answer = ""
        turns_log = []

        for turn in range(1, max_turns + 1):
            prompt = "\n\n".join(transcript)
            reply, dt = run_inkling_turn(prompt, effort, seed + turn, max_tokens, adapter)
            turns_log.append({"turn": turn, "wall_s": dt, "reply": reply})
            print(f"  [turn {turn} | {dt}s] {reply.replace(chr(10), ' | ')[:240]}", flush=True)

            # Parse BOTH plain `ORACLE: ...` lines AND Inkling native `<|content_invoke_tool_json|>` tool emissions
            clean_reply = re.sub(r"\x1b\[[0-9;]*m", "", reply)
            clean_reply = re.sub(r"^\(thinking…\)\s*", "", clean_reply).strip()
            norm_reply = clean_reply.replace("\\n", "\n").replace('\\"', '"').replace("\\'", "'")
            ans_m = re.search(r"(?im)^ANSWER:\s*(.+)", norm_reply, re.S)
            oracle_lines = [m.group(1).strip().rstrip('}"\' ') for m in re.finditer(r"(?im)^ORACLE:\s*(.+)$", norm_reply)]
            if not oracle_lines:
                for m in re.finditer(r'"(?:cmd|command|query|args)"\s*:\s*"((?:\\.|[^"\\])+)"', clean_reply):
                    raw_c = m.group(1).replace("\\n", "\n").replace('\\"', '"').replace("\\'", "'")
                    for sub in raw_c.splitlines():
                        cmd_s = re.sub(r'^(?:onto-oracle|ORACLE:)\s*', '', sub.strip()).strip()
                        if cmd_s:
                            oracle_lines.append(cmd_s)
            if not oracle_lines and "ORACLE:" in norm_reply:
                for m in re.finditer(r'ORACLE:\s*([^}\n]+)', norm_reply):
                    cmd_s = m.group(1).strip().rstrip('}"\' ')
                    if cmd_s.count('"') % 2 == 1:
                        cmd_s += '"'
                    if cmd_s:
                        oracle_lines.append(cmd_s)

            if oracle_lines and not ans_m:
                obs_chunks = []
                for ol in oracle_lines[:4]:
                    oracle_calls += 1
                    res = run_oracle(state, ol)
                    obs_chunks.append(f"$ onto-oracle {ol}\n{res}")
                transcript.append(f"Assistant (turn {turn}):\n{reply}")
                transcript.append("Tool output:\n" + "\n\n".join(obs_chunks))
                if turn == max_turns - 1:
                    transcript.append("Final turn: emit `ANSWER: ...` now.")
            else:
                cand = ans_m.group(1).strip() if ans_m else clean_reply
                if cand and cand != "(thinking…)":
                    final_answer = cand
                    break
                # Truncated inside <think>; continue to next turn / final synthesis turn!
                transcript.append("(Previous turn hit thinking token cap before answering; be concise and answer now.)")

        if not final_answer:
            transcript.append("Tool budget exhausted. Do NOT call ORACLE. Based strictly on the verified tool outputs above, write your final concise answer starting with `ANSWER:`.")
            reply, dt = run_inkling_turn("\n\n".join(transcript), effort, seed + max_turns + 1, max_tokens, adapter)
            turns_log.append({"turn": max_turns + 1, "wall_s": dt, "reply": reply})
            clean_reply = re.sub(r"\x1b\[[0-9;]*m", "", reply)
            clean_reply = re.sub(r"^\(thinking…\)\s*", "", clean_reply).strip()
            ans_m = re.search(r"(?im)^ANSWER:\s*(.+)", clean_reply, re.S)
            final_answer = ans_m.group(1).strip() if ans_m else clean_reply
            print(f"  [final | {dt}s] {final_answer.replace(chr(10), ' | ')[:240]}", flush=True)

        total_s = round(time.time() - t_start, 1)
        return {
            "bank_id": bank_id,
            "question_type": q["question_type"],
            "question": q["question"],
            "gold": str(q["answer"]),
            "answer": final_answer,
            "oracle_calls": oracle_calls,
            "turns": len(turns_log),
            "wall_s": total_s,
            "turns_log": turns_log,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banks", required=True, help="Comma-separated LongMemEval bank IDs")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-turns", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--adapter", default="", help="Optional .ilora adapter path")
    ap.add_argument("--out", default="/tmp/inkley_oracle_mem.json")
    args = ap.parse_args()

    results = []
    for bid in [b.strip() for b in args.banks.split(",") if b.strip()]:
        print(f"\n=== Bank {bid} ===", flush=True)
        r = eval_bank(bid, args.effort, args.seed, args.max_turns, args.max_tokens, args.adapter)
        results.append(r)
        print(f"  => GOLD: {r['gold']} | PRED: {r['answer'][:160]} | calls={r['oracle_calls']} wall={r['wall_s']}s", flush=True)

    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nSaved {len(results)} result(s) -> {args.out}")


if __name__ == "__main__":
    main()
