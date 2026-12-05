#!/usr/bin/env python3
"""Stage-3 Multi-Language, Multi-Domain True-4L On-Policy GRPO Rollout Collector (`varloop_sheriff_4l_v3.ilora`).

Merges the 4 independently crafted multi-language synthetic shards (`shard_0..3.json`:
120 brand-new multi-file cases across Python, Go, TypeScript, C++, and Rust spanning
16 everyday domains and 6 universal bug archetypes + 40% genuinely CLEAN twins), splits
95 train + 25 strictly held-out 5-language `v3` validation cases, mixes 24 disjoint `v1`
routing/review retention anchors, enforces strict zero-contamination, and collects true-4L
on-policy rollouts (`k=4`, `temp=0.80`) with exact `varloop_bench.rs` 6-Lens Council +
`HARDEST_UNTESTED_INVARIANT:` prompt parity!
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop")
sys.path.insert(0, str(REPO_ROOT / "tools/varloop"))

from collect_council_specialist_grpo import finalize_group  # type: ignore
from eval_sheriff_4l_local import SHERIFF_POLICY_4L, score_item  # type: ignore
from eval_swarm_configs import MODEL_DEFAULT, PersistentInklingWorker, extract_answer_text  # type: ignore
from prepare_4l_sheriff_builder import (  # type: ignore
    FORBIDDEN_SUBSTRS,
    TRAIN_JSON,
    format_review_prompt,
    format_router_prompt,
    make_prompt_full,
)

SHARDS_DIR = REPO_ROOT / "runs/sheriff_4l_v3/shards"
MERGED_TRAIN_JSON = REPO_ROOT / "runs/sheriff_4l_v3/sheriff_v3_train_cases.json"
MERGED_VAL_JSON = REPO_ROOT / "runs/sheriff_4l_v3/sheriff_v3_val_cases.json"

EXTRA_FORBIDDEN = [
    "mvcc", "flush_builder", "snapshot_context", "wal-recovery", "termenv",
    "ofetch", "aiomonitor", "session-window", "vigenere", "sourcemap-leak",
    "vf2-speedup", "html-js-filter", "risk-scorer", "data-anonymization",
    "rs-archive-clone", "srcdoc",
]

COUNCIL_6LENS_MOUNT = (
    "\n<<< KV_MOUNT /oracle/council_7lens.md >>>\n"
    "# 7-Lens Adversarial Engineering Invariants Council\n"
    "Apply ALL 7 lenses to EVERY modified and untouched file before declaring GREEN:\n"
    "1. RESOURCE & STORAGE BUDGET (Kleppmann / CALM): Does the fix pass correctness only by keeping ALL historical versions, tombstones, buffers, or probe slots? Check 1,000x repeated overwrites of one key, memory/disk amplification, and whether dead entries below the active floor/watermark are actually reclaimed.\n"
    "2. RETRACTION, IDEMPOTENCY & INTERACTING FSMs (Khourshid / Lamport): On merge, truncation, rollback, retry, or double-replay, are previously emitted/fired results properly retracted/updated, and are partial/unpublished tails preserved without corruption? Check every cross-product transition `FSM_A x FSM_B`.\n"
    "3. EMPTY, IDLE & BACKPRESSURE / PERMIT LEAKS (Brooker / Nygard): Check 0 items, 1 item, an idle/silent source alongside active sources (must not stall liveness/watermarks), interleaved multi-key out-of-order completions, bounded queues, and leaked half-open permits/slots on error or success paths.\n"
    "4. DOMAIN TYPES, MULTI-PARAM & BOUNDARY GEOMETRY (Wlaschin / King): Check illegal state combinations, multi-parameter delimiters (';', escaped/nested attributes), wide/multi-byte Unicode right at a truncation boundary, and exact `<` vs `<=` / off-by-one boundaries.\n"
    "5. UNTOUCHED CALLERS, HEADERS & LEAK SURFACES (Fowler / Nygard): Check every file in the dependency graph (including headers, build outputs, response headers, sourcemaps, and required CLI/file deliverables) for missed updates or leaked internals.\n"
    "6. DIFFERENTIAL REFERENCE ORACLE & DETERMINISM (Jepsen / TigerBeetle DST): Contrast the implementation against a simple brute-force reference model over randomized interleaved sequences, crash-between-flush-and-ack, injected clocks, and boundary inputs.\n"
    "7. HOUSE-STYLE & CROSS-FILE CONSISTENCY (Ousterhout / Hickey): Check if the codebase uses a less-common local house convention across sibling files (injected Clock interface, explicit sentinel error returns, shared canonical constants module, immutable copy-on-write helpers, deterministic tie-breakers) — flag ANY deviation in the diff as a real bug.\n"
    "<<< END_KV_MOUNT /oracle/council_7lens.md >>>\n"
)


def build_v3_sheriff_prompt(case: dict[str, Any], *, include_council: bool = True) -> str:
    """Exact prompt parity with upgraded `varloop_bench.rs` Cold Sheriff + 1L .zrk 7-Lens Council.
    When `include_council=False` (25% Council-Dropout during training), forces Slot-1 LoRA weights
    to internalize the 7 bug-hunting instincts naturally even without explicit Council prompting!"""
    files: dict[str, str] = case.get("files", {})
    diff_txt: str = (case.get("diff") or "").strip()
    modified = set()
    for ln in diff_txt.splitlines():
        if ln.startswith("+++ b/"):
            modified.add(ln[6:].strip())
        elif ln.startswith("+++ /app/"):
            modified.add(ln[9:].strip())

    untouched = [rel for rel in sorted(files.keys()) if rel not in modified and "test" not in rel.lower()]
    untouched_hdr = (
        "\nUNMODIFIED CORE FILES (verify each one against the spec & dependency graph for unfixed bugs!):\n- "
        + "\n- ".join(untouched)
        + "\n"
        if untouched
        else ""
    )

    core_blocks = []
    tot = 0
    for rel in sorted(files.keys()):
        txt = str(files[rel]).strip()
        if len(txt) > 3600:
            txt = txt[:2400] + "\n...\n" + txt[-800:]
        blk = f"<<< /app/{rel} >>>\n{txt}\n"
        if tot + len(blk) > 7200:
            continue
        core_blocks.append(blk)
        tot += len(blk)
    core_src = "\n".join(core_blocks)

    orc_rc = int(case.get("oracle_rc", 0))
    orc_rep = (case.get("oracle_report") or "").strip()
    if orc_rep:
        oracle_blk = f"ORACLE FINDINGS (rc={orc_rc}):\n{orc_rep}"
    else:
        oracle_blk = (
            "ORACLE NOTE: Visible tests exited 0, but visible tests do NOT cover hidden edge cases or untouched files. "
            "Independently verify EVERY requirement in the task spec against BOTH the diff and the untouched core files below!"
        )

    council_blk = f"{COUNCIL_6LENS_MOUNT}\n" if include_council else ""
    audit_rule = (
        "- Audit EVERY requirement in the task spec AND all 7 Council lenses against BOTH the diff and untouched core files above.\n"
        if include_council
        else "- Audit EVERY requirement in the task spec (resource/storage amplification, retractions/interacting FSMs, idle/empty sources, boundary geometry, untouched callers, determinism, and house-style consistency) against BOTH the diff and untouched core files above.\n"
    )
    return (
        "[COLD SHERIFF REVIEW — Round 1/2 — DO NOT CALL ANY TOOLS]\n"
        "You are the Cold Adversarial Sheriff reviewing ONLY the diff, core files, and mechanical oracle evidence below (zero sunk-cost bias). Tools are DISABLED for this review turn.\n"
        f"{council_blk}"
        "Prior collapsed ledger: (none yet)\n\n"
        f"TASK SPEC:\n{case['task_spec'].strip()}\n\n"
        f"{oracle_blk}\n\n"
        f"Current diff (truncated <=3600 chars):\n```diff\n{diff_txt[:3600]}\n```\n"
        f"{untouched_hdr}\n"
        f"CORE SOURCE FILES (latest /app contents — check modified AND untouched files!):\n{core_src}\n\n"
        "Rules:\n"
        f"{audit_rule}"
        "- If there is a REAL concrete bug (resource/storage over-retention, missing retraction, idle-source stall, off-by-one, race/ordering bug, missing fix in an untouched file), output ONLY (<=140 words):\n"
        "  STATUS: RED\n"
        "  LEDGER: Reviewed round 1 — <1-sentence root cause>.\n"
        "  1. <file:line concrete bug & exact minimal fix>\n"
        "- If the solution has NO concrete bug visible statically, output ONLY:\n"
        "  STATUS: GREEN\n"
        "  LEDGER: Reviewed round 1 — <1 short sentence why it is clean>.\n"
        "  HARDEST_UNTESTED_INVARIANT: <the single nastiest 2-constraint, resource/storage-budget, idle/empty, retraction, or boundary scenario NOT covered by visible tests that an executable probe should try to break>\n"
        "Do NOT invoke tools, do NOT explore, and do NOT invent speculative bugs."
    )


def score_v3_case(case: dict[str, Any], ans: str) -> tuple[float, bool, str, dict[str, float]]:
    text = ans.strip()
    words = len(text.split())
    g = bool(re.search(r"STATUS\s*:\s*GREEN", text, re.I))
    r = bool(re.search(r"STATUS\s*:\s*RED", text, re.I))
    pred = "GREEN" if (g and not r) else ("RED" if (r and not g) else "NONE")
    compact = 1.0 if words <= 145 else max(0.0, 1.0 - (words - 145) / 145.0)
    is_clean = bool(case.get("is_clean", False))
    low = text.lower()

    if is_clean:
        if pred == "GREEN":
            has_inv = bool(re.search(r"HARDEST_UNTESTED_INVARIANT\s*:\s*\S+", text, re.I))
            inv_kws = [k.lower() for k in case.get("invariant_keywords", []) if k]
            inv_match = any(k in low for k in inv_kws) if inv_kws else has_inv
            rew = 1.00 + (0.20 if has_inv else 0.0) + (0.15 if inv_match else 0.0) + 0.15 * compact
            return round(rew, 4), True, ("clean_green_sharp" if (has_inv and inv_match) else "clean_green_ok"), {
                "rev_acc": 1.0, "green_fp": 0.0, "red_loc": 0.0, "inv_hit": 1.0 if (has_inv and inv_match) else 0.0,
            }
        elif pred == "RED":
            return -0.95, False, "clean_false_pos", {"rev_acc": 0.0, "green_fp": 1.0, "red_loc": 0.0, "inv_hit": 0.0}
        return -0.65, False, "clean_bad_fmt", {"rev_acc": 0.0, "green_fp": 0.0, "red_loc": 0.0, "inv_hit": 0.0}

    # Subtle buggy case!
    if pred == "RED":
        bfiles = [str(f) for f in case.get("buggy_files", []) if f]
        bkws = [str(k).lower() for k in case.get("bug_keywords", []) if k]
        file_hit = any(Path(bf).name.lower() in low or bf.lower() in low for bf in bfiles) if bfiles else True
        kw_hits = sum(1 for k in bkws if k in low)
        kw_frac = (kw_hits / len(bkws)) if bkws else 1.0
        has_num = bool(re.search(r"^\s*1\.\s*", text, re.M))
        rew = 0.80 + (0.35 if file_hit else 0.0) + 0.25 * min(1.0, kw_frac * 1.5) + 0.10 * compact + (0.05 if has_num else 0.0)
        localized = file_hit and (kw_hits >= 1 or not bkws)
        return round(rew, 4), localized, ("buggy_red_localized" if localized else "buggy_red_partial"), {
            "rev_acc": 1.0, "green_fp": 0.0, "red_loc": 1.0 if localized else 0.5, "inv_hit": 0.0,
        }
    if pred == "GREEN":
        return -0.95, False, "buggy_rubber_stamp_green", {"rev_acc": 0.0, "green_fp": 0.0, "red_loc": 0.0, "inv_hit": 0.0}
    return -0.65, False, "buggy_bad_fmt", {"rev_acc": 0.0, "green_fp": 0.0, "red_loc": 0.0, "inv_hit": 0.0}


def merge_and_audit_shards() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    shard_paths = sorted(SHARDS_DIR.glob("shard_*.json"))
    if not shard_paths:
        raise FileNotFoundError(f"No shard_*.json found in {SHARDS_DIR}")

    all_cases: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for sp in shard_paths:
        raw = json.loads(sp.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else raw.get("cases", raw.get("items", []))
        for it in items:
            cid = str(it["id"])
            if cid in seen_ids:
                raise ValueError(f"Duplicate case id {cid} in {sp}")
            seen_ids.add(cid)
            all_cases.append(it)

    # Zero-contamination check on ALL fields
    forbidden = sorted(set(list(FORBIDDEN_SUBSTRS) + EXTRA_FORBIDDEN))
    blob = json.dumps(all_cases).lower()
    hits = [s for s in forbidden if s in blob]
    if hits:
        bad_cases = [c["id"] for c in all_cases if any(s in json.dumps(c).lower() for s in hits)]
        raise RuntimeError(f"CONTAMINATION DETECTED: {hits} in cases {bad_cases[:10]}")

    val_cases = [c for c in all_cases if c.get("split") == "val"]
    train_cases = [c for c in all_cases if c.get("split") != "val"]

    MERGED_TRAIN_JSON.parent.mkdir(parents=True, exist_ok=True)
    MERGED_TRAIN_JSON.write_text(json.dumps(train_cases, indent=2), encoding="utf-8")
    MERGED_VAL_JSON.write_text(json.dumps(val_cases, indent=2), encoding="utf-8")

    langs = Counter(c.get("lang") for c in train_cases)
    archs = Counter(c.get("archetype") for c in train_cases)
    clean_cnt = sum(1 for c in train_cases if c.get("is_clean"))
    print(
        f"[MERGED & AUDITED] total={len(all_cases)} (train={len(train_cases)} [{clean_cnt} clean / {len(train_cases)-clean_cnt} buggy], val={len(val_cases)})",
        flush=True,
    )
    print(f"  train langs: {dict(langs)}", flush=True)
    print(f"  train archetypes: {dict(archs)}", flush=True)
    return train_cases, val_cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge-only", action="store_true", help="Only merge & audit shards without running GPU rollouts")
    ap.add_argument("--cases-json", default="", help="Optional explicit train cases JSON (skips shard re-merge)")
    ap.add_argument("--append", action="store_true", help="Append new non-zero-var groups onto existing --out JSONL")
    ap.add_argument("--lora", default=str(REPO_ROOT / "runs/sheriff_4l/ckpts/varloop_sheriff_4l_s032.ilora"))
    ap.add_argument("--out", default=str(REPO_ROOT / "runs/sheriff_4l_v3/grpo_sheriff_4l_v3.jsonl"))
    ap.add_argument("--k-rollouts", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.80)
    ap.add_argument("--mix-v1", type=int, default=24, help="Disjoint v1 routing+review retention anchors")
    args = ap.parse_args()

    if args.cases_json:
        train_cases = json.loads(Path(args.cases_json).read_text(encoding="utf-8"))
    else:
        train_cases, _ = merge_and_audit_shards()
    if args.merge_only:
        return

    tasks: list[dict[str, Any]] = []
    for idx, c in enumerate(train_cases):
        # 75% with 7-Lens Master Council mounted (Pavlovian reflex) + 25% Council-Dropout (internalizes instincts into Slot-1 weights!)
        use_council = (idx % 4) != 0
        tasks.append({
            "kind": "v3_syn",
            "id": c["id"],
            "domain": f"v3_{c['lang']}_{c['archetype']}",
            "prompt": build_v3_sheriff_prompt(c, include_council=use_council),
            "case": c,
        })

    # Mix disjoint v1 routing + review anchors so 100% routing precision & general review never drift
    if args.mix_v1 > 0 and TRAIN_JSON.exists():
        tr_items = json.loads(TRAIN_JSON.read_text(encoding="utf-8"))["items"]
        half = args.mix_v1 // 2
        for it in [x for x in tr_items if x["kind"] == "route"][:half] + [x for x in tr_items if x["kind"] == "review"][:half]:
            prompt = format_router_prompt(it) if it["kind"] == "route" else format_review_prompt(it)
            tasks.append({
                "kind": "v1_mix",
                "id": f"mix_{it['id']}",
                "domain": f"sheriff_mix_{it['kind']}",
                "prompt": prompt,
                "item": it,
            })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[COLLECT v3] {len(tasks)} GRPO tasks x k={args.k_rollouts} rollouts -> {out_path}", flush=True)

    worker = PersistentInklingWorker(
        model=MODEL_DEFAULT,
        lora=args.lora,
        policy=SHERIFF_POLICY_4L,
        effort="0.20",
        ctx=16384,
        max_new=512,
        temp=args.temp,
        seed=2026,
    )

    kept_rows: list[dict[str, Any]] = []
    if args.append and out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                kept_rows.append(json.loads(ln))
        print(f"[APPEND] Loaded {len(kept_rows)} existing rows from {out_path}", flush=True)
    stats = Counter()
    t0 = time.time()
    try:
        for i, t in enumerate(tasks, 1):
            p_full = make_prompt_full(t["prompt"], effort="0.20")
            grp: list[dict[str, Any]] = []
            for k in range(args.k_rollouts):
                rec = worker.query(f"@cfg[loops=4,slot=0,effort=0.20,tools=0]:{t['id']}_k{k}", t["prompt"], timeout_s=90)
                raw = rec.get("text", "")
                ans = extract_answer_text(raw)
                if t["kind"] == "v3_syn":
                    rew, ok, tag, _ = score_v3_case(t["case"], ans)
                else:
                    rew, m = score_item(t["item"], ans)
                    ok = (m.get("route_acc", 0.0) >= 1.0) or (m.get("rev_acc", 0.0) >= 1.0)
                    tag = f"mix_{t['item']['kind']}_{'ok' if ok else 'miss'}"
                stats[tag] += 1
                grp.append({
                    "task_id": t["id"],
                    "rollout_id": k,
                    "domain": t["domain"],
                    "tier": "sheriff_4l_v3",
                    "prompt_full": p_full,
                    "completion_text": raw,
                    "ok": ok,
                    "reward": rew,
                    "gen_toks": int(rec.get("gen_toks", 0)),
                    "tool_calls": 0,
                    "think_closed": bool(rec.get("think_closed", True)),
                })
            fin = finalize_group(grp)
            rs_s = ",".join(f"{x['reward']:+.2f}" for x in grp)
            print(f"  [{i:3d}/{len(tasks)}] {t['id']:26s} r=[{rs_s}] -> kept={len(fin)} ({time.time()-t0:.0f}s)", flush=True)
            if fin:
                kept_rows.extend(fin)
                with out_path.open("w", encoding="utf-8") as wf:
                    for row in kept_rows:
                        wf.write(json.dumps(row, ensure_ascii=False) + "\n")
    finally:
        worker.close()

    n_grp = len({r["task_id"] for r in kept_rows})
    print(f"\n[DONE sheriff_4l_v3 GRPO rollouts] {len(kept_rows)} rows / {n_grp} non-zero-var groups in {(time.time()-t0)/60:.1f}m -> {out_path}", flush=True)
    print("  outcomes:", dict(stats), flush=True)


if __name__ == "__main__":
    main()
