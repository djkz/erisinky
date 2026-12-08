#!/usr/bin/env python3
"""Shared cross-domain debrief extractor & ledger (`DEBRIEF_LEDGER.jsonl`).

Every Astra run (Arm A baseline OR Arm B oracle; Memory, Math, Science, LCB, or Multi-File SWE)
records:
  - `task_difficulty_debrief`: what was genuinely hard, subtle invariants/edge cases, near-misses
  - `oracle_feedback`: concrete oracle/LSP/knowledge-store/mechanical-gate feedback specific to that domain

Run standalone (`python3 debrief_ledger.py --backfill`) to index all existing completed runs.
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

BENCH_ROOT = Path("/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench")
LEDGER_PATH = BENCH_ROOT / "DEBRIEF_LEDGER.jsonl"
_LOCK = threading.Lock()

SECTION_HEADERS = (
    "FINAL_ANSWER",
    "GRAPH_PROOF",
    "PROCESS_LOG",
    "REASONING_SUMMARY",
    "TASK_DIFFICULTY_DEBRIEF",
    "ORACLE_FEEDBACK",
)


def extract_section(text: str, name: str) -> str:
    # Match `#* **NAME:**` or `NAME:` up to next known section header or EOF
    others = "|".join(h for h in SECTION_HEADERS if h != name)
    pat = re.compile(
        rf"(?:^|\n)\s*(?:#+\s*)?(?:\*\*)?{re.escape(name)}(?:\*\*)?\s*:?\s*(?:\*\*)?\s*\n?(.*?)(?=\n\s*(?:#+\s*)?(?:\*\*)?(?:{others})(?:\*\*)?\s*:|\Z)",
        re.S | re.I,
    )
    m = pat.search(text)
    return m.group(1).strip() if m else ""


def append_debrief(
    *,
    suite: str,
    task: str,
    domain: str,
    arm: str,
    oracle_version: str,
    passed: bool,
    reward: float,
    final_text: str,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    diff_debrief = extract_section(final_text, "TASK_DIFFICULTY_DEBRIEF")
    if not diff_debrief:
        diff_debrief = extract_section(final_text, "REASONING_SUMMARY") or extract_section(final_text, "PROCESS_LOG")
    ora_fb = extract_section(final_text, "ORACLE_FEEDBACK")
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "suite": suite,
        "task": task,
        "domain": domain,
        "arm": arm,
        "oracle_version": oracle_version,
        "passed": bool(passed),
        "reward": float(reward),
        "task_difficulty_debrief": diff_debrief,
        "oracle_feedback": ora_fb,
        "meta": meta or {},
    }
    with _LOCK:
        with open(LEDGER_PATH, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec


def backfill() -> None:
    if LEDGER_PATH.exists():
        LEDGER_PATH.unlink()
    n = 0
    # 1. Backfill swe6_baseline, swe6_oracle, swe6_oracle_v05_wal
    for sub, ver in [("swe6_baseline", "none"), ("swe6_oracle", "v0.4/v0.5"), ("swe6_oracle_v05_wal", "v0.5")]:
        d = BENCH_ROOT / sub
        if not d.exists():
            continue
        for rp in sorted(d.glob("result_*.json")):
            r = json.loads(rp.read_text())
            tid = r["task"]
            fp = d / f"final_{tid}.txt"
            ftxt = fp.read_text(errors="replace") if fp.exists() else ""
            v = "v0.4" if (sub == "swe6_oracle" and tid in ("mvcc-lsm-compaction", "wal-recovery-ordering")) else ver
            append_debrief(
                suite=r.get("suite", "swe6"),
                task=tid,
                domain=f"swe/{r.get('lang', '?')}",
                arm=r.get("arm", "unknown"),
                oracle_version=v,
                passed=bool(r.get("passed", False)),
                reward=float(r.get("reward", 0.0)),
                final_text=ftxt,
                meta={"solve_s": r.get("solve_s"), "cmd_calls": r.get("cmd_calls"), "oracle_calls": r.get("oracle_calls")},
            )
            n += 1

    # 2. Backfill suite12 (run_baseline & run_oracle)
    for sub, arm, ver in [("run_baseline", "baseline", "none"), ("run_oracle", "oracle", "v0.2")]:
        sp = BENCH_ROOT / sub / "summary.jsonl"
        if not sp.exists():
            continue
        for line in sp.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            mp = Path(r.get("last_msg_path", ""))
            ftxt = mp.read_text(errors="replace") if mp.exists() else ""
            append_debrief(
                suite="suite12",
                task=r["id"],
                domain=f"{r.get('category', '?')}/{r.get('difficulty', '?')}",
                arm=arm,
                oracle_version=ver,
                passed=bool(r.get("ok", False)),
                reward=1.0 if r.get("ok") else 0.0,
                final_text=ftxt,
                meta={"wall_s": r.get("wall_s"), "out_tok": r.get("output_tokens"), "oracle_calls": r.get("oracle_calls")},
            )
            n += 1

    print(f"BACKFILLED {n} diverse debrief records -> {LEDGER_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", action="store_true")
    args = ap.parse_args()
    if args.backfill:
        backfill()
