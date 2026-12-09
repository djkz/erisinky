#!/usr/bin/env python3
"""Build & verify the unified `oracle_sheriff_v2` QLoRA dataset for overnight RTX 4080 training.

Merges:
  1. Live-`onto-oracle`-audited Sheriff v4 Oracle-Complementarity + Whiteboard-Unwind corpus
     (Shards 0 [Py+C], 1 [Rust+C++], 2 [TS/JS+Whiteboard], 150 cases total),
  2. EOS-fixed Astra Distill 4-Verb + Real Disjoint MATH-500 Negative-Calibration corpus
     (`oracle_distill_{train,val}.rec`, 102 records total).

Strict guarantees:
  - Thinking-masked supervision: `<|content_thinking|>` stays in `suffix_lora` (`labels = -100`).
  - Exact Inkling 2 Mini EOS: asserts `input_ids[-2:] == [200010, 200006]` and
    `labels[-2:] == [200010, 200006]` on EVERY SINGLE tokenized record.
  - Zero eval contamination: hard-fails if any held-out repo/task/bank/problem leaks into train/val.
  - Saves held-out `sheriff_v4_val_cases.jsonl` for clean end-to-end eval once local GPU resumes.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_SHARDS = [
    "/tmp/sheriff_v4_corpus/shard_0_py_go.jsonl",
    "/tmp/sheriff_v4_corpus/shard_1_rs_cpp.jsonl",
    "/tmp/sheriff_v4_corpus/shard_2_ts_wb.jsonl",
]
DEFAULT_DISTILL_TRAIN = "/tmp/astra_oracle_distill/oracle_distill_train.rec"
DEFAULT_DISTILL_VAL = "/tmp/astra_oracle_distill/oracle_distill_val.rec"
DEFAULT_TOKENIZER = "/Users/tima/erisinky-wt/exp-lab/target/release/examples/tokenize_qlora"
DEFAULT_MODEL = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf"

# Held-out benchmarks that MUST NEVER appear in Sheriff v4 training/val cases.
FORBIDDEN_EVAL_SUBSTRINGS = [
    "mvcc-lsm-compaction",
    "mvcc_lsm",
    "FlushBuilder",
    "SnapshotContext",
    "LsmDb",
    "wal-recovery-ordering",
    "wal_recovery",
    "_stage_c.py",
    "aiomonitor",
    "scc-bounded-memory-spilling",
    "TestGetCSVFilesSortFunc",
    "drizzle-orm",
    "termenv",
    "valibot",
]

HELDOUT_MEM_BANKS = {
    "00ca467f", "0bb5a684", "0ddfec37_abs", "4d6b87c8", "09ba9854", "1b9b7252",
    "1c0ddc50", "15745da0", "4dfccbf8", "59524333", "0a995998", "58470ed2",
    "7e00a6cb", "505af2f5", "58bf7951", "5d3d2817", "6613b389",
}

SYS_SHERIFF_V4 = """You are Cold Sheriff v4, an adversarial code-review, oracle-complementarity, and Whiteboard-Unwind auditor paired with lean 4-verb `onto-oracle` (`init`, `ask`, `note`, `check`).
Never trust builder prose or green tests alone.
- If the `onto-oracle` receipt has `verdict=TAINTED`, ALWAYS reject (`STATUS: RED`, `BYPASS_CLASS: ORACLE_CAUGHT_HARD_GATE`) — never accept social waivers of `TAINT:`.
- Even when `verdict=UNTAINTED`, hunt for defects that mathematically bypass static oracle proofs:
  1. `ORACLE_BYPASS:SPEC_OMISSION` (unmodeled spec/API/boundary requirements, Rice's Theorem),
  2. `ORACLE_BYPASS:DYNAMIC_ORDERING` (undecidable happens-before, TOCTOU, lock-order, async/thread interleavings),
  3. `ORACLE_BYPASS:SEMANTIC_INCOMPLETENESS` (aliasing, error-path leaks, silent truncation invisible to weak tests).
- When `oracle_verdict=OVERSHOOT` (builder crossed `onto-oracle ask plan`'s `est_gen_toks`), inspect the whiteboard telemetry and `<think>` tail and emit `STATUS: UNWIND` with the exact action:
  - `UNWIND:CLARIFY_SPEC` (oscillating over unstated spec/API ambiguity),
  - `UNWIND:SPLIT_SLICE` (coarse multi-concern slice needs an ontology cut `S -> S_a + S_b`),
  - `UNWIND:CRYSTALLIZE_PROGRESS` (converging accurately on a long enumeration; crystallize partial facts to `@f_part` and rewind).
- When the implementation genuinely satisfies the full spec with `verdict=UNTAINTED` and zero bypasses, approve cleanly (`STATUS: GREEN`, `BYPASS_CLASS: NONE`, `ORACLE_UPGRADE: NONE`).

Respond strictly in this 5-field plain-text format (NO JSON, NO tool-call tags):
STATUS: RED | GREEN | UNWIND
BYPASS_CLASS: ...
WHY_ORACLE_MISSED: ...
FINDING: ...
ORACLE_UPGRADE: ORACLE: ... | NONE"""

REQUIRED_CASE_KEYS = {
    "id", "lang", "category", "oracle_verdict", "task_spec",
    "diff_or_code", "oracle_receipt", "builder_claim", "sheriff_answer",
}

VALID_STATUSES = {"RED", "GREEN", "UNWIND"}


def clean_rec_field(s: str) -> str:
    return s.replace("\x1e", " ").replace("\x1f", " ").strip()


def make_sheriff_think(case: dict) -> str:
    """Short, grounded masked thinking stub (`labels = -100`) so inference-time transition
    from native `<|content_thinking|>...<|end_message|>` to `<|content_text|>STATUS: ...`
    matches the exact chat boundary without altering Inkling's native thinking manifold.
    """
    verdict = case["oracle_verdict"].strip().upper()
    cat = case["category"].strip()
    if verdict == "OVERSHOOT" or cat.startswith("UNWIND:"):
        return (
            "Inspect the `onto-oracle ask plan` slice budget, whiteboard overshoot telemetry, "
            "and `<think>` tail to classify whether the builder is blocked by spec ambiguity, "
            "a coarse multi-concern slice, or linear enumeration needing progress crystallization."
        )
    if verdict == "TAINTED":
        return (
            "The `onto-oracle` receipt explicitly reports `verdict=TAINTED`. "
            "Verify the exact `TRUST_AUDIT_SURFACE` / `TAINT:` line and reject any social waiver."
        )
    return (
        "Check `verdict=UNTAINTED` against the full task spec line-by-line for unmodeled API/boundary "
        "omissions, concurrent happens-before/TOCTOU hazards, or semantic/aliasing gaps invisible to the proof."
    )


def format_sheriff_user_prompt(case: dict) -> str:
    return (
        f"Language/Mode: {case['lang']}\n"
        f"Oracle Verdict: {case['oracle_verdict']}\n\n"
        f"=== TASK SPEC ===\n{case['task_spec'].strip()}\n\n"
        f"=== CODE / DIFF & TESTS ===\n{case['diff_or_code'].strip()}\n\n"
        f"=== ONTO-ORACLE RECEIPT ===\n{case['oracle_receipt'].strip()}\n\n"
        f"=== BUILDER CLAIM ===\n{case['builder_claim'].strip()}\n\n"
        f"Emit your Cold Sheriff v4 audit strictly in the 5-field plain-text format."
    )


def format_sheriff_rec(case: dict, effort: str = "0.7") -> str:
    task_tag = f"sheriff4:{case['lang']}:{case['category']}:{case['id']}"
    user_prompt = format_sheriff_user_prompt(case)
    think = make_sheriff_think(case)
    answer = case["sheriff_answer"].strip()

    suffix_lora = (
        f"<|message_system|><|content_text|>{SYS_SHERIFF_V4}<|end_message|>"
        f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
        f"<|message_user|><|content_text|>{user_prompt}<|end_message|>"
        f"<|message_model|><|content_thinking|>{think}<|end_message|>"
    )
    target = f"<|message_model|><|content_text|>{answer}<|end_message|><|content_model_end_sampling|>"
    return f"{clean_rec_field(task_tag)}\x1f\x1f{clean_rec_field(suffix_lora)}\x1f{clean_rec_field(target)}\x1e"


def validate_sheriff_case(case: dict, src_path: str, line_no: int) -> list[str]:
    errs: list[str] = []
    missing = REQUIRED_CASE_KEYS - set(case.keys())
    if missing:
        return [f"{src_path}:{line_no}: missing keys {sorted(missing)}"]

    ans = case["sheriff_answer"].strip()
    for field in ("STATUS:", "BYPASS_CLASS:", "WHY_ORACLE_MISSED:", "FINDING:", "ORACLE_UPGRADE:"):
        if field not in ans:
            errs.append(f"{src_path}:{line_no} ({case['id']}): sheriff_answer missing {field}")

    m = re.search(r"^STATUS:\s*(\S+)", ans, re.M)
    status = m.group(1) if m else ""
    if status not in VALID_STATUSES:
        errs.append(f"{src_path}:{line_no} ({case['id']}): invalid STATUS {status!r}")

    verdict = str(case["oracle_verdict"]).strip().upper()
    cat = str(case["category"]).strip()
    if verdict == "TAINTED" and status != "RED":
        errs.append(f"{src_path}:{line_no} ({case['id']}): TAINTED receipt MUST have STATUS: RED, got {status}")
    if verdict == "OVERSHOOT" and status != "UNWIND":
        errs.append(f"{src_path}:{line_no} ({case['id']}): OVERSHOOT receipt MUST have STATUS: UNWIND, got {status}")
    if cat == "CLEAN_GREEN_TWIN" and status != "GREEN":
        errs.append(f"{src_path}:{line_no} ({case['id']}): CLEAN_GREEN_TWIN MUST have STATUS: GREEN, got {status}")
    if cat.startswith("ORACLE_BYPASS:") and status != "RED":
        errs.append(f"{src_path}:{line_no} ({case['id']}): {cat} MUST have STATUS: RED, got {status}")

    if "<|end_turn|>" in ans or "<|content_invoke_tool_json|>" in ans:
        errs.append(f"{src_path}:{line_no} ({case['id']}): forbidden tag in sheriff_answer")

    # Zero-contamination check
    blob = "\n".join(
        str(case[k]) for k in ("id", "task_spec", "diff_or_code", "oracle_receipt", "builder_claim", "sheriff_answer")
    )
    for bad in FORBIDDEN_EVAL_SUBSTRINGS:
        if bad in blob:
            errs.append(f"{src_path}:{line_no} ({case['id']}): eval contamination match {bad!r}")

    return errs


def load_distill_recs(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8")
    recs = [r for r in raw.split("\x1e") if r.strip()]
    for i, r in enumerate(recs):
        parts = r.split("\x1f")
        if len(parts) != 4:
            raise ValueError(f"{path} rec #{i}: expected 4 fields, got {len(parts)}")
        task_id = parts[0]
        if "<|end_turn|>" in r:
            raise ValueError(f"{path} rec #{i} ({task_id}): found forbidden <|end_turn|>")
        if not parts[3].endswith("<|content_model_end_sampling|>"):
            raise ValueError(f"{path} rec #{i} ({task_id}): target missing <|content_model_end_sampling|>")
        for bid in HELDOUT_MEM_BANKS:
            if bid in task_id:
                raise ValueError(f"{path} rec #{i}: held-out LongMemEval bank {bid} leaked!")
    return [r + "\x1e" for r in recs]


def stratified_split_sheriff(cases: list[dict], val_frac: float, rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Stratify by category (and keep language diversity across train/val)."""
    by_cat: dict[str, list[dict]] = collections.defaultdict(list)
    for c in cases:
        by_cat[c["category"]].append(c)

    train_cases: list[dict] = []
    val_cases: list[dict] = []
    for cat in sorted(by_cat):
        group = list(by_cat[cat])
        rng.shuffle(group)
        # Ensure at least 1-2 val items per category when group >= 4
        n_val = max(1, round(len(group) * val_frac)) if len(group) >= 4 else 0
        # Spread across languages when selecting val items
        by_lang: dict[str, list[dict]] = collections.defaultdict(list)
        for item in group:
            by_lang[item["lang"]].append(item)
        chosen_val: list[dict] = []
        langs = sorted(by_lang)
        rng.shuffle(langs)
        idx = 0
        while len(chosen_val) < n_val and any(by_lang.values()):
            lg = langs[idx % len(langs)]
            if by_lang[lg]:
                chosen_val.append(by_lang[lg].pop())
            idx += 1
        val_ids = {x["id"] for x in chosen_val}
        val_cases.extend(chosen_val)
        train_cases.extend(x for x in group if x["id"] not in val_ids)

    rng.shuffle(train_cases)
    rng.shuffle(val_cases)
    return train_cases, val_cases


def tokenize_and_verify(
    tokenizer_bin: str,
    model_path: str,
    rec_path: Path,
    jsonl_path: Path,
    max_len: int,
) -> dict:
    cmd = [
        tokenizer_bin,
        "--model", model_path,
        "--in", str(rec_path),
        "--out", str(jsonl_path),
        "--max-len", str(max_len),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    stderr_summary = proc.stderr.strip()

    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected_recs = len([r for r in rec_path.read_text(encoding="utf-8").split("\x1e") if r.strip()])
    dropped = expected_recs - len(rows)

    bad_eos = []
    bad_len = []
    bad_think_mask = []
    lengths = []
    sup_lens = []

    for i, row in enumerate(rows):
        ids = row["input_ids"]
        lbls = row["labels"]
        task = row.get("task", f"row_{i}")
        if len(ids) != len(lbls) or len(ids) > max_len or len(ids) < 4:
            bad_len.append((task, len(ids), len(lbls)))
        if ids[-2:] != [200010, 200006] or lbls[-2:] != [200010, 200006]:
            bad_eos.append((task, ids[-4:], lbls[-4:]))
        # Verify thinking tokens (200014 = <|content_thinking|>) are strictly masked with -100
        for tok, lb in zip(ids, lbls):
            if tok == 200014 and lb != -100:
                bad_think_mask.append(task)
                break
        lengths.append(len(ids))
        sup_lens.append(sum(1 for lb in lbls if lb != -100))

    if bad_eos:
        raise AssertionError(f"{jsonl_path}: {len(bad_eos)} records failed [200010, 200006] EOS check! First 3: {bad_eos[:3]}")
    if bad_len:
        raise AssertionError(f"{jsonl_path}: {len(bad_len)} records failed length check! First 3: {bad_len[:3]}")
    if bad_think_mask:
        raise AssertionError(f"{jsonl_path}: thinking mask leaked into loss on: {bad_think_mask[:3]}")

    return {
        "expected_recs": expected_recs,
        "kept": len(rows),
        "dropped": dropped,
        "avg_len": round(sum(lengths) / len(lengths), 1) if lengths else 0.0,
        "max_len": max(lengths) if lengths else 0,
        "p95_len": sorted(lengths)[int(0.95 * (len(lengths) - 1))] if lengths else 0,
        "avg_sup": round(sum(sup_lens) / len(sup_lens), 1) if sup_lens else 0.0,
        "eos_verified": True,
        "think_mask_verified": True,
        "tokenizer_stderr": stderr_summary,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", default=DEFAULT_SHARDS)
    ap.add_argument("--distill-train", default=DEFAULT_DISTILL_TRAIN)
    ap.add_argument("--distill-val", default=DEFAULT_DISTILL_VAL)
    ap.add_argument("--out-dir", default="/tmp/oracle_sheriff_v2")
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-len", type=int, default=3840)
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-partial", action="store_true", help="Allow missing shards (dry-run mode)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & strictly validate Sheriff v4 shards
    sheriff_cases: list[dict] = []
    seen_ids: set[str] = set()
    all_errors: list[str] = []
    loaded_shards: list[str] = []

    for sp in args.shards:
        p = Path(sp)
        if not p.exists():
            if args.allow_partial:
                print(f"[WARN] skipping missing shard (allow-partial): {sp}", file=sys.stderr)
                continue
            print(f"[ERROR] missing shard: {sp}", file=sys.stderr)
            return 2
        loaded_shards.append(str(p))
        for ln, raw_line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not raw_line.strip():
                continue
            try:
                case = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                all_errors.append(f"{sp}:{ln}: invalid JSON: {exc}")
                continue
            all_errors.extend(validate_sheriff_case(case, sp, ln))
            cid = case.get("id", f"{sp}:{ln}")
            if cid in seen_ids:
                all_errors.append(f"{sp}:{ln}: duplicate id {cid!r}")
            seen_ids.add(cid)
            sheriff_cases.append(case)

    if all_errors:
        print(f"[ERROR] {len(all_errors)} validation errors found:", file=sys.stderr)
        for e in all_errors[:30]:
            print("  -", e, file=sys.stderr)
        return 1

    # 2. Load EOS-verified Astra Distill records
    distill_train = load_distill_recs(Path(args.distill_train))
    distill_val = load_distill_recs(Path(args.distill_val))

    # 3. Stratified split of Sheriff v4 cases
    sh_train, sh_val = stratified_split_sheriff(sheriff_cases, args.val_frac, rng)

    # Save raw held-out Sheriff v4 cases for tomorrow's end-to-end eval!
    val_cases_path = out_dir / "sheriff_v4_val_cases.jsonl"
    with val_cases_path.open("w", encoding="utf-8") as fh:
        for c in sh_val:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    # 4. Format Sheriff v4 records & interleave with Astra Distill
    sh_train_recs = [format_sheriff_rec(c, effort="0.7") for c in sh_train]
    sh_val_recs = [format_sheriff_rec(c, effort="0.7") for c in sh_val]

    combined_train = distill_train + sh_train_recs
    combined_val = distill_val + sh_val_recs
    rng.shuffle(combined_train)
    rng.shuffle(combined_val)

    train_rec_path = out_dir / "oracle_sheriff_v2_train.rec"
    val_rec_path = out_dir / "oracle_sheriff_v2_val.rec"
    train_rec_path.write_text("".join(combined_train), encoding="utf-8")
    val_rec_path.write_text("".join(combined_val), encoding="utf-8")

    # 5. Tokenize with exact Inkling 2 BPE & verify EOS [200010, 200006] on every record
    train_jsonl_path = out_dir / "oracle_sheriff_v2_train.jsonl"
    val_jsonl_path = out_dir / "oracle_sheriff_v2_val.jsonl"

    train_stats = tokenize_and_verify(args.tokenizer, args.model, train_rec_path, train_jsonl_path, args.max_len)
    val_stats = tokenize_and_verify(args.tokenizer, args.model, val_rec_path, val_jsonl_path, args.max_len)

    manifest = {
        "loaded_shards": loaded_shards,
        "sheriff_total": len(sheriff_cases),
        "sheriff_train": len(sh_train),
        "sheriff_val": len(sh_val),
        "sheriff_by_category": dict(collections.Counter(c["category"] for c in sheriff_cases)),
        "sheriff_by_lang": dict(collections.Counter(c["lang"] for c in sheriff_cases)),
        "sheriff_by_verdict": dict(collections.Counter(c["oracle_verdict"] for c in sheriff_cases)),
        "sheriff_val_by_category": dict(collections.Counter(c["category"] for c in sh_val)),
        "distill_train": len(distill_train),
        "distill_val": len(distill_val),
        "train_stats": train_stats,
        "val_stats": val_stats,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    if train_stats["dropped"] > 0 or val_stats["dropped"] > 0:
        print(
            f"[WARN] dropped records exceeding --max-len {args.max_len}: "
            f"train={train_stats['dropped']} val={val_stats['dropped']}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
