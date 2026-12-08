#!/usr/bin/env python3
"""Build a diverse, domain-balanced corpus for 4L -> 2L forward-pass KL logit distillation on `rig`.

Mixes three clean sources (zero overlap with LongMemEval 50 holdout Qs):
  1. Disjoint LongMemEval chat & Archivist QA turns (~50%)
  2. Real `agy` engineering discussion slabs (~25%)
  3. Real Rust/Metal/Python source files from `erisinky` (~25%)

Outputs `.rec` files (`prefix_base \x1f suffix_lora \x1f target \x1e`) for pure-CPU `tokenize_qlora`,
with `lora_start = 0` (since 2L speed adapter runs on ALL tokens during inference, not just side-role suffix!).
"""
import argparse
import glob
import json
import os
import random


def chunk_text(text: str, chunk_chars: int = 4600, stride_chars: int = 4200):
    out = []
    n = len(text)
    i = 0
    while i < n:
        c = text[i : i + chunk_chars].strip()
        if len(c) >= 900:
            out.append(c)
        if i + chunk_chars >= n:
            break
        i += stride_chars
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lme-json", default="/Users/tima/.inkarus/bench/longmemeval/longmemeval_s_cleaned.json")
    ap.add_argument("--holdout-jsonl", default="/Users/tima/.inkarus/bench/longmemeval/retrieval-rerank.jsonl")
    ap.add_argument("--agy-slabs", default="/Users/tima/.inkarus/banks/agy/v1/slabs")
    ap.add_argument("--repo-root", default="/Users/tima/erisinky-wt/exp-lab")
    ap.add_argument("--out-prefix", default="/tmp/distill_4to2")
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-val", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    rng = random.Random(a.seed)

    # 1. Code chunks (Rust, Metal, Python)
    code_files = []
    for pat in ("src/*.rs", "src/*.metal", "examples/*.rs", "lab/qlora/*.py"):
        code_files.extend(sorted(glob.glob(os.path.join(a.repo_root, pat))))
    code_chunks = []
    for p in code_files:
        rel = os.path.relpath(p, a.repo_root)
        txt = open(p, errors="replace").read()
        for c in chunk_text(txt, chunk_chars=4400, stride_chars=3800):
            code_chunks.append(
                f"<|message_user|><|content_text|>Review and explain this code from `{rel}`:\n```\n{c[:2400]}\n```<|end_message|>"
                f"<|message_model|><|content_text|>Continuation of `{rel}`:\n```\n{c[2400:]}\n```<|end_message|>"
            )

    # 2. agy engineering slabs (raw episodes, excluding nothing since 4L->2L is self-distillation)
    agy_chunks = []
    for p in sorted(glob.glob(os.path.join(a.agy_slabs, "*.txt"))):
        txt = open(p, errors="replace").read()
        for c in chunk_text(txt, chunk_chars=4600, stride_chars=4400):
            agy_chunks.append(
                f"<|message_system|><|content_text|>Technical session log:<|end_message|>"
                f"<|message_user|><|content_text|>{c[:2200]}<|end_message|>"
                f"<|message_model|><|content_text|>{c[2200:]}<|end_message|>"
            )

    # 3. Disjoint LongMemEval chat conversations (strictly excluding 50 holdout Qs + their gold sessions!)
    holdout_qids = set()
    holdout_gold_sids = set()
    with open(a.holdout_jsonl) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                holdout_qids.add(r["question_id"])
    raw_lme = json.load(open(a.lme_json))
    for q in raw_lme:
        if q["question_id"] in holdout_qids:
            holdout_gold_sids.update(q["answer_session_ids"])

    chat_chunks = []
    seen_sids = set()
    for q in raw_lme:
        if q["question_id"] in holdout_qids:
            continue
        for sid, dt, sess in zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]):
            if sid in holdout_gold_sids or sid in seen_sids:
                continue
            seen_sids.add(sid)
            if len(sess) < 4:
                continue
            buf = [f"<|message_system|><|content_text|>Date: {dt}<|end_message|>"]
            for t in sess[:8]:
                role = "<|message_user|>" if t["role"] == "user" else "<|message_model|>"
                buf.append(f"{role}<|content_text|>{t['content'].strip()[:1100]}<|end_message|>")
            s = "".join(buf)
            if 1200 <= len(s) <= 5500:
                chat_chunks.append(s)
            if len(chat_chunks) >= 900:
                break
        if len(chat_chunks) >= 900:
            break

    rng.shuffle(code_chunks)
    rng.shuffle(agy_chunks)
    rng.shuffle(chat_chunks)

    total = a.n_train + a.n_val
    n_code = min(len(code_chunks), total // 4)
    n_agy = min(len(agy_chunks), total // 4)
    n_chat = min(len(chat_chunks), total - n_code - n_agy)

    pool = (
        [("code", x) for x in code_chunks[:n_code]]
        + [("agy", x) for x in agy_chunks[:n_agy]]
        + [("chat", x) for x in chat_chunks[:n_chat]]
    )
    rng.shuffle(pool)
    val_set = pool[: a.n_val]
    train_set = pool[a.n_val : a.n_val + a.n_train]

    for split_name, items in (("train", train_set), ("val", val_set)):
        out_p = f"{a.out_prefix}_{split_name}.rec"
        with open(out_p, "w") as f:
            for tag, txt in items:
                clean = txt.replace("\x1e", " ").replace("\x1f", " ")
                # task \x1f prefix_base="" (lora_start=0) \x1f suffix_lora="" \x1f target=full text
                f.write(f"distill_{tag}\x1f\x1f\x1f{clean}\x1e")
        print(f"[build_distill_corpus] wrote {split_name}: {len(items)} items -> {out_p}")
    print(f"  sources available: code={len(code_chunks)} agy={len(agy_chunks)} chat={len(chat_chunks)}")
    print(f"  selected: code={n_code} agy={n_agy} chat={n_chat}")


if __name__ == "__main__":
    main()
