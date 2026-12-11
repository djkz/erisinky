#!/usr/bin/env python3
"""Build a contamination-free, 4-regime Easy/Med/Hard corpus for Theseus-2L distillation + L17 gate training.

Two modes:
  1. `--make-manifest` (runs on Mac, read-only on scale300_train.txt):
     Strictly classifies all 300 scale300 prompts (no silent fallback to general), EXCLUDES all
     eval-contaminated slices (`lcb_mix30`, `humanevalplus`, `livebench_coding`), keeping ONLY:
       - `math`     : 80 stratified disjoint MATH-500 L1..L5 (`math_train_pool`, 0 overlap with math_mix25/aime25)
       - `code_swe` : 110 Rust/Metal/docs repo audits + Sheriff/Council prompts
       - `general`  : 30 known Systems/SQL/prose/multi-fact prompts
     Writes pinned `scale300_clean_manifest.json` with SHA-256.

  2. `--build-on-rig` (runs on `rig` CPU, 0% GPU):
     Assembles `/data/qlora/theseus/theseus_2l_{train,val}.jsonl` with:
       - Explicit deployment mode (`--mode standalone` sets `lora_start=0` on all sources;
         `--mode mounted_side_role` preserves source `lora_start` on structured datasets).
       - Source-aware response masks:
           * `oracle_unified` & `archivist_v2`: preserves exact source `labels`, requires
             post-truncation terminal EOS `[200010, 200006]` and non-empty response (`>= 16` toks).
           * `scale300` & multi-turn `distill_4to2`: parses exact assistant turns
             (`<|message_model|>=200001` .. `<|end_message|>=200010`) so later user turns
             are NEVER marked as responses.
       - Asserts every manifest shard exists (no silent skip).
       - Writes SHA-256 hashes, per-source stats, and row IDs to sibling metadata JSON.
"""
import argparse
import collections
import hashlib
import json
import os
import random


REGIME_TO_ID = {
    "math": 0,
    "code_swe": 1,
    "retrieval": 2,
    "general": 3,
}

# Known prefixes for the 30 clean general/systems prompts in build_scale300.py
KNOWN_GENERAL_PREFIXES = (
    "Explain ",
    "Compare ",
    "Write a concise ",
    "Write a clear ",
    "Write a short",
    "Summarize ",
    "Translate ",
    "You are given two ",
    "Given two ",
    "Contrast ",
    # bench_prompts.txt first 6 lines
    "Write a Python function merge_intervals",
    "Write a Rust function fn parse_duration",
    "What ",
    "How ",
    "Why ",
    "Describe ",
    "List ",
    "Implement ",
    "Design ",
    "In ",
    "A ",
    "The ",
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def classify_scale300_prompt(line: str) -> str:
    s = line.strip()
    # STRICT EXCLUSION: lcb_mix30, humanevalplus, livebench_coding_128
    if s.startswith("Solve this competitive programming problem in Python 3."):
        return "EXCLUDE_LCB"
    if s.startswith("Complete the following Python function cleanly"):
        return "EXCLUDE_HE"
    if s.startswith("### Instructions: You are an expert Python programmer."):
        return "EXCLUDE_LB"
    if "LiveBench" in s or "humaneval" in s.lower():
        return "EXCLUDE_OTHER"
    # CLEAN DISJOINT MATH (math_train_pool, already excluded math_mix25 & aime25)
    if s.startswith("Solve the following math problem step by step"):
        return "math"
    # CLEAN DISJOINT CODE / SHERIFF / REPO AUDITS
    if (
        s.startswith("Audit this excerpt from")
        or s.startswith("Explain the data layout, memory access pattern")
        or s.startswith("Review this code from")
        or s.startswith("Write a concise architectural summary")
        or s.startswith("You are an Adversarial Red-Green Code Reviewer")
    ):
        return "code_swe"
    # CLEAN GENERAL / SYSTEMS / MULTI-FACT (strict prefix check; fail loudly on unknown)
    if s.startswith(KNOWN_GENERAL_PREFIXES):
        return "general"
    raise ValueError(f"Unrecognized scale300 prompt prefix (refusing silent fallback): {s[:100]!r}")


def make_manifest(scale300_txt: str, out_json: str):
    lines = [l.rstrip("\n") for l in open(scale300_txt) if l.strip()]
    assert len(lines) == 300, f"Expected 300 lines, got {len(lines)}"
    counts = collections.Counter()
    kept = []
    for idx, line in enumerate(lines):
        cls = classify_scale300_prompt(line)
        counts[cls] += 1
        if cls in REGIME_TO_ID:
            b = idx // 50
            j = idx % 50
            kept.append({
                "idx": idx,
                "shard": f"b{b}_shard_{j:05d}.pt",
                "regime": cls,
                "regime_id": REGIME_TO_ID[cls],
                "prompt_sha256": hashlib.sha256(line.encode("utf-8")).hexdigest()[:16],
                "prefix": line[:90],
            })
    assert counts["EXCLUDE_LCB"] == 26 and counts["EXCLUDE_HE"] == 34 and counts["EXCLUDE_LB"] == 20, dict(counts)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    payload = {
        "scale300_txt_sha256": sha256_file(scale300_txt),
        "counts": dict(counts),
        "kept": kept,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[manifest] total=300 kept={len(kept)} breakdown={dict(counts)} -> {out_json}")


def parse_assistant_turn_labels(ids: list[int]) -> tuple[list[int], int, bool]:
    """Parse exact assistant turns (`<|message_model|>=200001` .. `<|end_message|>=200010` + EOS `200006`).
    Later user turns (`200000 .. 200010`) stay masked (-100).
    Returns (labels, first_supervised_idx, has_model_turns).
    """
    T = len(ids)
    labels = [-100] * T
    in_model = False
    first_sup = -1
    has_model = False

    for i, tok in enumerate(ids):
        if tok == 200001:  # <|message_model|>
            in_model = True
            has_model = True
            continue  # mask the message_model header itself; supervise content + <think> + end_message
        if tok in (200000, 200002):  # <|message_user|> or <|message_system|>
            in_model = False
            continue
        if in_model:
            labels[i] = tok
            if first_sup < 0:
                first_sup = i
            if tok == 200006:  # <|content_model_end_sampling|>
                in_model = False
    return labels, (first_sup if first_sup >= 0 else T), has_model


def build_on_rig(
    manifest_json: str,
    out_train: str,
    out_val: str,
    max_len: int,
    mode: str,
    seed: int,
):
    import torch

    assert mode in ("standalone", "mounted_side_role"), f"Invalid mode: {mode}"
    rng = random.Random(seed)
    man = json.load(open(manifest_json))
    kept = man["kept"]

    train_rows = []
    val_rows = []
    drop_stats = collections.Counter()

    # 1. Clean scale300 4L rollouts (assert every manifest shard exists!)
    by_reg = collections.defaultdict(list)
    for item in kept:
        shard_path = os.path.join("/data/shards/scale300/train", item["shard"])
        if not os.path.exists(shard_path):
            raise FileNotFoundError(f"Missing pinned scale300 shard: {shard_path}")
        s = torch.load(shard_path, map_location="cpu", weights_only=False)
        ids = s["tok_ids"].tolist()[:max_len]
        if len(ids) < 64:
            drop_stats["scale300:too_short"] += 1
            continue
        labels, prompt_len, has_model = parse_assistant_turn_labels(ids)
        n_resp = sum(1 for x in labels if x != -100)
        if not has_model or n_resp < 16:
            drop_stats["scale300:no_resp"] += 1
            continue
        row = {
            "row_id": f"scale300:{item['regime']}:{item['idx']}",
            "input_ids": ids,
            "labels": labels,
            "lora_start": 0,
            "prompt_len": prompt_len,
            "n_resp": n_resp,
            "has_eos": ids[-2:] == [200010, 200006],
            "regime": item["regime"],
            "regime_id": item["regime_id"],
            "source": "scale300",
            "task": f"scale300:{item['regime']}:{item['idx']}",
        }
        by_reg[item["regime"]].append(row)

    val_quotas = {"math": 12, "code_swe": 10, "general": 6}
    for reg, rows in by_reg.items():
        rng.shuffle(rows)
        vq = min(val_quotas.get(reg, 6), max(1, len(rows) // 6))
        val_rows.extend(rows[:vq])
        train_rows.extend(rows[vq:])

    # 2. Structured EOS-verified datasets (oracle_unified_v1, archivist_v2):
    #    Preserve exact source labels, require post-truncation EOS [200010, 200006] & non-empty response.
    def load_structured_jsonl(path: str, regime: str, source: str, cap: int | None):
        out = []
        with open(path) as f:
            for li, line in enumerate(f):
                if not line.strip():
                    continue
                r = json.loads(line)
                orig_ids = r["input_ids"]
                orig_lbs = r["labels"]
                assert len(orig_ids) == len(orig_lbs), f"{source}:{li} ids/labels len mismatch"
                if len(orig_ids) > max_len:
                    drop_stats[f"{source}:truncated_over_max_len"] += 1
                    continue  # Never accept clipped responses missing terminal EOS
                ids = orig_ids
                labels = orig_lbs
                if ids[-2:] != [200010, 200006]:
                    drop_stats[f"{source}:missing_eos"] += 1
                    continue
                first_sup = next((i for i, x in enumerate(labels) if x != -100), -1)
                n_resp = sum(1 for x in labels if x != -100)
                if first_sup < 0 or n_resp < 16:
                    drop_stats[f"{source}:no_resp"] += 1
                    continue
                src_lstart = int(r.get("lora_start", 0))
                lstart = 0 if mode == "standalone" else min(src_lstart, len(ids) - 2)
                out.append({
                    "row_id": f"{source}:{li}",
                    "input_ids": ids,
                    "labels": labels,
                    "lora_start": lstart,
                    "src_lora_start": src_lstart,
                    "prompt_len": first_sup,
                    "n_resp": n_resp,
                    "has_eos": True,
                    "regime": regime,
                    "regime_id": REGIME_TO_ID[regime],
                    "source": source,
                    "task": r.get("task", source),
                })
        rng.shuffle(out)
        return out[:cap] if cap is not None else out

    # 3. Multi-turn chat / raw prose fluency (`distill_4to2`): parse exact assistant turns!
    def load_distill_jsonl(path: str, regime: str, source: str, cap: int | None):
        out = []
        with open(path) as f:
            for li, line in enumerate(f):
                if not line.strip():
                    continue
                r = json.loads(line)
                ids = r["input_ids"][:max_len]
                if len(ids) < 64:
                    drop_stats[f"{source}:too_short"] += 1
                    continue
                labels, first_sup, has_model = parse_assistant_turn_labels(ids)
                if not has_model:
                    # Raw code/prose doc (no chat headers): supervise after prefix=16
                    p = min(16, len(ids) // 4)
                    labels = [-100] * p + ids[p:]
                    first_sup = p
                n_resp = sum(1 for x in labels if x != -100)
                if n_resp < 16:
                    drop_stats[f"{source}:no_resp"] += 1
                    continue
                out.append({
                    "row_id": f"{source}:{li}",
                    "input_ids": ids,
                    "labels": labels,
                    "lora_start": 0,
                    "prompt_len": first_sup,
                    "n_resp": n_resp,
                    "has_eos": ids[-2:] == [200010, 200006],
                    "regime": regime,
                    "regime_id": REGIME_TO_ID[regime],
                    "source": source,
                    "task": r.get("task", source),
                })
        rng.shuffle(out)
        return out[:cap] if cap is not None else out

    train_rows.extend(load_structured_jsonl("/data/qlora/data/oracle_unified_v1_train.jsonl", "code_swe", "oracle_unified", 160))
    val_rows.extend(load_structured_jsonl("/data/qlora/data/oracle_unified_v1_val.jsonl", "code_swe", "oracle_unified", 15))

    train_rows.extend(load_structured_jsonl("/data/qlora/data/archivist_v2_train.jsonl", "retrieval", "archivist_v2", 110))
    val_rows.extend(load_structured_jsonl("/data/qlora/data/archivist_v2_val.jsonl", "retrieval", "archivist_v2", 16))

    train_rows.extend(load_distill_jsonl("/data/qlora/data/distill_4to2_train.jsonl", "general", "distill_4to2", 110))
    val_rows.extend(load_distill_jsonl("/data/qlora/data/distill_4to2_val.jsonl", "general", "distill_4to2", 15))

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    meta = {"mode": mode, "max_len": max_len, "seed": seed, "drops": dict(drop_stats), "splits": {}}
    for path, rows, split in [(out_train, train_rows, "train"), (out_val, val_rows, "val")]:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        lens = sorted(len(r["input_ids"]) for r in rows)
        tot_toks = sum(lens)
        tot_resp = sum(r["n_resp"] for r in rows)
        reg_c = collections.Counter(r["regime"] for r in rows)
        src_c = collections.Counter(r["source"] for r in rows)
        nonzero_ls = sum(1 for r in rows if r["lora_start"] > 0)
        h = sha256_file(path)
        meta["splits"][split] = {
            "path": path,
            "sha256": h,
            "n": len(rows),
            "min_len": lens[0] if lens else 0,
            "med_len": lens[len(lens) // 2] if lens else 0,
            "max_len": lens[-1] if lens else 0,
            "resp_tok_frac": round(tot_resp / max(1, tot_toks), 4),
            "nonzero_lora_start": nonzero_ls,
            "regimes": dict(reg_c),
            "sources": dict(src_c),
        }
        print(
            f"[corpus:{split}] mode={mode} n={len(rows)} len=[{lens[0]},{lens[len(lens)//2]},{lens[-1]}] "
            f"resp_frac={100*tot_resp/max(1,tot_toks):.1f}% nz_lstart={nonzero_ls} "
            f"regimes={dict(reg_c)} sha256={h[:12]} -> {path}"
        )
    if drop_stats:
        print(f"[corpus] drops={dict(drop_stats)}")
    meta_path = os.path.join(os.path.dirname(os.path.abspath(out_train)), "theseus_2l_corpus_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[corpus] metadata -> {meta_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-manifest", action="store_true")
    ap.add_argument("--scale300-txt", default="/Users/tima/erisinky-wt/exp-lab/lab/scale300_train.txt")
    ap.add_argument("--manifest", default="/Users/tima/erisinky-wt/theseus-2l/lab/scale300_clean_manifest.json")
    ap.add_argument("--build-on-rig", action="store_true")
    ap.add_argument("--mode", choices=["standalone", "mounted_side_role"], default="standalone")
    ap.add_argument("--out-train", default="/data/qlora/theseus/theseus_2l_train.jsonl")
    ap.add_argument("--out-val", default="/data/qlora/theseus/theseus_2l_val.jsonl")
    ap.add_argument("--max-len", type=int, default=3840)
    ap.add_argument("--seed", type=int, default=20261210)
    a = ap.parse_args()
    if a.make_manifest:
        make_manifest(a.scale300_txt, a.manifest)
    if a.build_on_rig:
        build_on_rig(a.manifest, a.out_train, a.out_val, a.max_len, a.mode, a.seed)


if __name__ == "__main__":
    main()
