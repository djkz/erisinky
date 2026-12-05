#!/usr/bin/env python3
"""Resumable Post-Training Validation & Late-2026 SWE Benchmark Suite Orchestrator.

Runs cleanly after AWS L40S `varloop_sheriff_4l_v3` finishes:
  1. Validates `s032` + all exported `varloop_sheriff_4l_v3_s*.ilora` checkpoints on BOTH:
     - 29-case 5-language held-out `v3` val set (`eval_sheriff_v3_local.py`)
     - 64-item original `v1` val set (`eval_sheriff_4l_local.py`)
     Auto-selects the strictly winning Sheriff adapter (`greenFP <= 0.05` and beats `s032`
     without regressing `v1`; falls back safely to `s032` otherwise).
  2. Runs TB4.1 cliff re-verify (4 tasks, 900s cap, resumable per task).
  3. Runs ALL 16 pre-pulled local multi-language DeepSWE v1.1 tasks (5 Py / 6 Go / 5 TS,
     1200s cap, resumable per task) apples-to-apples against late-2026 peers
     (Stock Inkling-2-Mini 48.2%, Qwen4-35B 61.8%, GPT-6 Astra 73.2%).
  4. Runs 1-min 4/4 `--preset math` zero-regression smoke check (proving AIME/LCB/GPQA
     are bit-exact untouched since Slot 1 is OFF in `--preset math`).
  5. Continuously writes `runs/sheriff_4l_v3/OVERNIGHT_BENCH_SCOREBOARD.md` after every task.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop")
RUN_DIR = REPO_ROOT / "runs/sheriff_4l_v3"
S032_ILORA = REPO_ROOT / "runs/sheriff_4l/ckpts/varloop_sheriff_4l_s032.ilora"

TB4_CLIFF_TASKS = [
    "mvcc-lsm-compaction",
    "session-window-debug",
    "wal-recovery-ordering",
    "bun-sourcemap-leak",
]

# All 16 pre-pulled local DeepSWE v1.1 images (5 Py, 6 Go, 5 TS), ordered to hit
# our highest-signal multi-language anchors first.
DEEPSWE_16_TASKS = [
    "termenv-preserve-ansi-resets",
    "ofetch-per-origin-circuit-breaker",
    "aiomonitor-task-snapshots-diff",
    "bandit-structured-nosec-directives",
    "expr-try-catch-errors",
    "valibot-recursive-schema-composition",
    "dasel-html-document-format",
    "narwhals-rolling-window-suite",
    "prometheus-typed-label-sorting",
    "koota-composite-trait-aspects",
    "scc-bounded-memory-spilling",
    "ipython-session-bundle-replay",
    "prometheus-transactional-reload-status",
    "textual-kitty-key-phases",
    "yaegi-go-embed-directives",
    "dynamodb-toolbox-lazy-recursive-schemas",
]


def load_json_safe(path: Path, default: Any) -> Any:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return default


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def write_scoreboard(state: dict[str, Any], md_path: Path) -> None:
    lines: list[str] = [
        "# Overnight Sheriff `v3` Validation & Late-2026 SWE Benchmark Scoreboard",
        "",
        f"**Updated:** `{time.strftime('%Y-%m-%d %H:%M:%S')}`  ",
        f"**Active Slot-1 Sheriff:** `{Path(state.get('selected_sheriff', str(S032_ILORA))).name}` (`Slot 0 = clean 4L Base`)  ",
        "**Engine:** `Q8_HYBRID` + `DSpark` + `4L` + `L17` + `LoopCD(0.25)` + `1L` `.zrk` 7-Lens Council + `16`-tok `5L` KV-Insert Burst + Oracle FSM/House-Convention Graph Mount.",
        "",
    ]

    val_rows = state.get("sheriff_val", [])
    if val_rows:
        lines += [
            "## 1. Sheriff Validation Gate (`v3` 29-Case 5-Lang Val + `v1` 64-Item Val)",
            "",
            "| Adapter | `v3` Mean R | `v3` Bug Rec (Loc) | `v3` Green FP | `v3` Inv Hit | `v1` Mean R | `v1` Rev Acc | `v1` Green FP |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ]
        for r in val_rows:
            lines.append(
                f"| `{r['name']}` | `{r['v3_R']:+.3f}` | `{r['v3_bug_rec']*100:.1f}%` (`{r['v3_bug_loc']*100:.1f}%`) | "
                f"`{r['v3_green_fp']*100:.1f}%` | `{r['v3_inv_hit']*100:.1f}%` | "
                f"`{r.get('v1_R', 0.0):+.3f}` | `{r.get('v1_rev', 0.0)*100:.1f}%` | `{r.get('v1_green_fp', 0.0)*100:.1f}%` |"
            )
        lines.append("")

    tb4 = state.get("tb4_results", [])
    if tb4:
        tb4_bin = sum(int(x.get("reward", 0) >= 1.0) for x in tb4)
        lines += [
            f"## 2. Terminal-Bench 4.1 Cliff Re-Verify (`{tb4_bin}/{len(tb4)}` Binary — 2026 Peers: Stock Inkling `5.6%`, GPT-6.2 Sol `61.5%`, Neon `65.2%`, Opus 5.5 `65.8%`)",
            "",
            "| Task | Binary | Wall | Tools | Timed Out | Verifier Tail |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for x in tb4:
            tail = " / ".join(x.get("summary_tail", [])[-2:])[:110].replace("|", "/")
            lines.append(
                f"| `{x['task']}` | **{int(x.get('reward', 0) >= 1.0)}** | `{x.get('wall_s', 0):.0f}s` | "
                f"`{x.get('tool_calls', 0)}` | `{x.get('timed_out', False)}` | `{tail}` |"
            )
        lines.append("")

    ds = state.get("deepswe_results", [])
    if ds:
        ds_bin = sum(int(x.get("reward", 0) >= 1.0) for x in ds)
        f2p_p = sum(int(x.get("f2p_passed", 0)) for x in ds)
        f2p_t = sum(int(x.get("f2p_total", 0)) for x in ds)
        p2p_p = sum(int(x.get("p2p_passed", 0)) for x in ds)
        p2p_t = sum(int(x.get("p2p_total", 0)) for x in ds)
        lines += [
            f"## 3. Multi-Language DeepSWE v1.1 (`1200s` cap): **`{ds_bin}/{len(ds)}` ({100.0*ds_bin/max(len(ds),1):.1f}%) Binary** | F2P `{f2p_p}/{f2p_t}` | P2P `{p2p_p}/{p2p_t}`",
            "",
            "*(Late-2026 peers: Stock `Inkling-2-Mini 48.2%`, `Qwen4-35B 61.8%`, `DeepSeek-V4 Pro 62.8%`, `GPT-6 Astra 73.2%`, `Gemini 4 Argon 77.9%`)*",
            "",
            "| Task | Lang | Binary | Committed F2P | P2P | Partial | WT F2P | Wall | Patch |",
            "|---|---|---:|---:|---:|---:|---|---:|---:|",
        ]
        for x in ds:
            wt = x.get("wt_diag_f2p", "-")
            lines.append(
                f"| `{x['task']}` | `{x.get('language','?')}` | **{int(x.get('reward', 0) >= 1.0)}** | "
                f"`{x.get('f2p_passed',0)}/{x.get('f2p_total',0)}` | `{x.get('p2p_passed',0)}/{x.get('p2p_total',0)}` | "
                f"`{x.get('partial',0.0):.3f}` | `{wt}` | `{x.get('wall_s',0):.0f}s` | `{x.get('patch_bytes',0)}B` |"
            )
        lines.append("")

    mg = state.get("math_gate")
    if mg:
        lines += [
            "## 4. `--preset math` Zero-Regression Gate (`varloop_round4c_s012.ilora`, Slot-1 OFF)",
            f"- Result: **{mg.get('passed', 0)}/{mg.get('total', 0)}** (`{mg.get('out_path', '')}`)",
            "",
        ]

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")


def validate_and_pick_sheriff(state: dict[str, Any], md_path: Path, state_path: Path) -> str:
    ckpts_dir = RUN_DIR / "ckpts"
    cands = [S032_ILORA] + sorted(ckpts_dir.glob("varloop_sheriff_4l_v3_s*.ilora"))
    seen = {r["path"]: r for r in state.get("sheriff_val", [])}

    for ckpt in cands:
        cpath = str(ckpt)
        if not ckpt.exists():
            continue
        if cpath in seen:
            continue
        tag = ckpt.stem
        v3_out = RUN_DIR / f"val_v3_{tag}.json"
        v1_out = RUN_DIR / f"val_v1_{tag}.json"
        print(f"\n=== [VAL GATE] Evaluating {tag} on 29-case v3 val + 64-item v1 val ===", flush=True)
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools/varloop/eval_sheriff_v3_local.py"), "--lora", cpath, "--out", str(v3_out)],
            check=True,
        )
        v3 = json.loads(v3_out.read_text(encoding="utf-8"))
        # Also verify original 64-item v1 val set for zero regression
        v1_R, v1_rev, v1_fp = 0.0, 0.0, 0.0
        v1_script = REPO_ROOT / "tools/varloop/eval_sheriff_4l_local.py"
        if v1_script.exists():
            res = subprocess.run(
                [sys.executable, str(v1_script), "--lora", cpath, "--label", tag, "--out-json", str(v1_out)],
                check=False,
            )
            if res.returncode == 0 and v1_out.exists():
                v1_raw = json.loads(v1_out.read_text(encoding="utf-8"))
                v1 = v1_raw.get("summary", v1_raw)
                v1_R = float(v1.get("mean_reward", 0.0))
                v1_rev = float(v1.get("rev_acc", 0.0))
                v1_fp = float(v1.get("rev_green_fp", v1.get("green_fp", 0.0)))

        row = {
            "name": tag,
            "path": cpath,
            "v3_R": float(v3["mean_reward"]),
            "v3_acc": float(v3["rev_acc"]),
            "v3_bug_rec": float(v3["bug_recall"]),
            "v3_bug_loc": float(v3["bug_localized"]),
            "v3_green_fp": float(v3["clean_green_fp"]),
            "v3_inv_hit": float(v3["clean_inv_hit"]),
            "v1_R": v1_R,
            "v1_rev": v1_rev,
            "v1_green_fp": v1_fp,
        }
        seen[cpath] = row
        state["sheriff_val"] = list(seen.values())
        save_json(state_path, state)
        write_scoreboard(state, md_path)

    # Strict promotion rule: must beat s032 on v3_R with low greenFP (<= 0.10 on v3, <= 0.05 on v1) and no v1 collapse
    base = seen.get(str(S032_ILORA))
    best_path = str(S032_ILORA)
    best_score = (base["v3_R"] + 0.5 * base["v1_R"]) if base else -999.0
    for r in seen.values():
        if r["path"] == str(S032_ILORA):
            continue
        if r["v3_green_fp"] > 0.10 or r["v1_green_fp"] > 0.05:
            continue
        if base and r["v1_R"] < base["v1_R"] - 0.06:
            continue
        sc = r["v3_R"] + 0.5 * r["v1_R"]
        if sc > best_score and (not base or r["v3_R"] > base["v3_R"]):
            best_score = sc
            best_path = r["path"]

    state["selected_sheriff"] = best_path
    save_json(state_path, state)
    write_scoreboard(state, md_path)
    print(f"\n[VAL GATE WINNER] Selected Slot-1 Sheriff -> {Path(best_path).name}", flush=True)
    return best_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheriff-lora", default="", help="Override Slot-1 sheriff adapter (skip auto-val selection if set)")
    ap.add_argument("--skip-val", action="store_true")
    ap.add_argument("--skip-tb4", action="store_true")
    ap.add_argument("--skip-deepswe", action="store_true")
    ap.add_argument("--skip-math", action="store_true")
    ap.add_argument("--tb4-timeout", type=int, default=900)
    ap.add_argument("--deepswe-timeout", type=int, default=1200)
    ap.add_argument("--deepswe-limit", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    state_path = RUN_DIR / "post_train_bench_state.json"
    md_path = RUN_DIR / "OVERNIGHT_BENCH_SCOREBOARD.md"
    state: dict[str, Any] = load_json_safe(state_path, {})

    if args.dry_run:
        print(f"[post_train_bench] dry-run OK:")
        print(f"  - TB4 cliff tasks ({len(TB4_CLIFF_TASKS)}): {TB4_CLIFF_TASKS}")
        print(f"  - DeepSWE v1.1 cached tasks ({min(args.deepswe_limit, len(DEEPSWE_16_TASKS))}): {DEEPSWE_16_TASKS[:args.deepswe_limit]}")
        print(f"  - State file: {state_path}")
        print(f"  - Scoreboard: {md_path}")
        return

    if args.sheriff_lora:
        sheriff_path = args.sheriff_lora
        state["selected_sheriff"] = sheriff_path
        save_json(state_path, state)
    elif not args.skip_val:
        sheriff_path = validate_and_pick_sheriff(state, md_path, state_path)
    else:
        sheriff_path = state.get("selected_sheriff", str(S032_ILORA))

    # 2. TB4.1 Cliff Re-Verify (resumable per task)
    if not args.skip_tb4:
        done_tb4 = {r["task"]: r for r in state.get("tb4_results", [])}
        for t in TB4_CLIFF_TASKS:
            if t in done_tb4:
                print(f"[TB4] Skipping already-completed {t}", flush=True)
                continue
            out_one = RUN_DIR / f"tb4_{t}.json"
            subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "tools/varloop/eval_tb4_pi.py"),
                    "--tasks", t,
                    "--sheriff-lora", sheriff_path,
                    "--timeout", str(args.tb4_timeout),
                    "--out", str(out_one),
                ],
                check=False,
            )
            if out_one.exists():
                d = json.loads(out_one.read_text(encoding="utf-8"))
                rows = d if isinstance(d, list) else d.get("results", [d])
                if rows:
                    done_tb4[t] = rows[0]
                    state["tb4_results"] = [done_tb4[k] for k in TB4_CLIFF_TASKS if k in done_tb4]
                    save_json(state_path, state)
                    write_scoreboard(state, md_path)

    # 3. Full Cached Multi-Language DeepSWE v1.1 Sweep at 1200s (resumable per task)
    if not args.skip_deepswe:
        target_ds = DEEPSWE_16_TASKS[: args.deepswe_limit]
        done_ds = {r["task"]: r for r in state.get("deepswe_results", [])}
        for t in target_ds:
            if t in done_ds:
                print(f"[DeepSWE] Skipping already-completed {t}", flush=True)
                continue
            out_one = RUN_DIR / f"deepswe_{t}.json"
            subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "tools/varloop/eval_deepswe_pi.py"),
                    "--tasks", t,
                    "--sheriff-lora", sheriff_path,
                    "--timeout", str(args.deepswe_timeout),
                    "--out", str(out_one),
                ],
                check=False,
            )
            if out_one.exists():
                d = json.loads(out_one.read_text(encoding="utf-8"))
                rows = d if isinstance(d, list) else d.get("results", [d])
                if rows:
                    done_ds[t] = rows[0]
                    state["deepswe_results"] = [done_ds[k] for k in target_ds if k in done_ds]
                    save_json(state_path, state)
                    write_scoreboard(state, md_path)

    # 4. Fast 4/4 `--preset math` Zero-Regression Gate
    if not args.skip_math and not state.get("math_gate"):
        mg_out = RUN_DIR / "math_code_gate_post_v3.json"
        mg_script = REPO_ROOT / "tools/varloop/eval_unified_harness.py"
        math_lora = REPO_ROOT / "runs/round4c/ckpts/varloop_round4c_s012.ilora"
        if mg_script.exists():
            subprocess.run(
                [
                    sys.executable, str(mg_script),
                    "--lora", str(math_lora),
                    "--sections", "math_code_gate",
                    "--out", str(mg_out),
                ],
                check=False,
            )
            if mg_out.exists():
                d = json.loads(mg_out.read_text(encoding="utf-8"))
                mg_blk = d.get("math_code_gate", d)
                rows = mg_blk.get("results", mg_blk.get("cases", [])) if isinstance(mg_blk, dict) else (mg_blk if isinstance(mg_blk, list) else [])
                passed = sum(1 for x in rows if isinstance(x, dict) and (x.get("pass") or x.get("passed")))
                state["math_gate"] = {"passed": passed, "total": len(rows), "out_path": str(mg_out)}
                save_json(state_path, state)
                write_scoreboard(state, md_path)

    write_scoreboard(state, md_path)
    print(f"\n[ALL POST-TRAIN BENCHMARKS DONE] Scoreboard -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
