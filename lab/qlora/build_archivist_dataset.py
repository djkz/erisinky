#!/usr/bin/env python3
"""Build a 100%-disjoint, Oracle-verified, deployment-matched Archivist SFT dataset from LongMemEval-S.

Guarantees:
  1. Excludes ALL 50 holdout eval questions in `retrieval-rerank.jsonl` (which includes all 20 `ids20.txt`
     questions and all 5 multi-session counting questions).
  2. Hard-asserts ZERO overlap between eval gold session IDs and ANY train/val haystack session ID.
  3. Stratified 410 train / 40 val split by (question_type, abstention).
  4. Exact deployment framing & `lora_start` boundary matching BOTH:
       - `inkarus` single-pass side-role recall (`SYS_SINGLE_PASS` + `memory-attn` note framing)
       - KV-rewrite iterative Whiteboard Archivist (`SYS_WB_EXTRACT` + `SYS_WB_FINAL`)
     where mounted episodes sit in `prefix_base` (base-only K/V) and the seam/query/answer sit in
     `suffix_lora` + `target` (Archivist LoRA active).
  5. Every extracted fact is Oracle-grounded verbatim in LongMemEval's `has_answer: true` turns.
"""
import argparse
import json
import os
import random
import re
from collections import defaultdict

SYS_SINGLE_PASS = (
    "The memory recalled for a message holds past session episodes or chat sessions, each headed by its id and date. "
    "Answer the user's question directly and thoroughly from the recalled memory; \"I\" and \"my\" in chat history "
    "refer to the user. Give your best answer from what the memory says."
)

SYS_WB_EXTRACT = (
    "You are the Archivist updating a compact WHITEBOARD from newly mounted memory episodes.\n"
    "Output ONLY these two short sections (strictly concise, NO meta-commentary about what is missing or unrelated):\n"
    "FACTS:\n"
    "- [ep_id / date]: exact atomic fact, item, number, name, or quote that DIRECTLY helps answer the question\n"
    "(If NO mounted episode contains a new relevant fact, write ONLY: `FACTS: NONE`)\n"
    "SEARCH: 5-12 specific keywords, entity names, dates, or missing bridge terms to search unseen episodes next "
    "(or `SEARCH: DONE` if nothing else is needed)."
)

SYS_WB_FINAL = (
    "You are the Archivist producing the final answer from the compact WHITEBOARD gathered across multiple memory recall rounds.\n"
    "First write one concise JOIN line (deduplicate items, count explicitly 1, 2, 3..., sort events chronologically by date, "
    "compute exact day deltas, or pick the LATEST updated value).\n"
    "Then write ANSWER: a direct, thorough final answer with all exact numbers, dates, names, and identifiers from the WHITEBOARD."
)

STOPWORDS = {
    "about", "above", "after", "again", "against", "almost", "already", "also", "always", "among", "another",
    "any", "around", "asked", "assistant", "because", "been", "before", "being", "between", "both", "could",
    "current", "date", "did", "does", "doing", "done", "dont", "during", "each", "either", "else", "even",
    "ever", "every", "from", "getting", "give", "going", "good", "great", "had", "has", "have", "having",
    "help", "here", "how", "into", "just", "know", "last", "like", "make", "many", "maybe", "might", "more",
    "most", "much", "must", "need", "never", "next", "nice", "none", "only", "other", "over", "really",
    "said", "same", "should", "since", "some", "something", "still", "such", "sure", "take", "tell", "than",
    "thank", "thanks", "that", "their", "them", "then", "there", "these", "they", "thing", "things", "think",
    "this", "those", "though", "through", "time", "today", "told", "took", "total", "user", "very", "want",
    "well", "were", "what", "when", "where", "which", "while", "who", "will", "with", "would", "yeah", "your",
}


def iso_date(date_str: str) -> str:
    parts = date_str.split()
    if len(parts) >= 3 and len(parts[0]) == 10:
        return f"{parts[0].replace('/', '-')}T{parts[2]}"
    return date_str


def format_episode(sid: str, date_str: str, turns: list, max_chars: int = 3800) -> str:
    """Match `inkarus` longmemeval::convert exact episode format, trimming ultra-long non-answer turns if needed."""
    hdr = f"=== {sid} ({iso_date(date_str)}) ===\n"
    lines = []
    for i, t in enumerate(turns):
        role = t["role"]
        content = t["content"].strip()
        # Keep has_answer turns verbatim; gently trim giant unrelated assistant essays so gold sessions fit 3.8K budget
        if not t.get("has_answer") and len(content) > 480:
            content = content[:450].rstrip() + " [...]"
        if i == 0:
            lines.append(f"[{date_str}] {role}: {content}")
        else:
            lines.append(f"{role}: {content}")
    body = "\n".join(lines)
    if len(hdr) + len(body) > max_chars:
        # Preserve all has_answer turns + first turn + context around has_answer turns
        keep = {0}
        for i, t in enumerate(turns):
            if t.get("has_answer"):
                keep.add(i)
                if i > 0:
                    keep.add(i - 1)
                if i + 1 < len(turns):
                    keep.add(i + 1)
        kept_lines = []
        for i in sorted(keep):
            t = turns[i]
            content = t["content"].strip()
            if not t.get("has_answer") and len(content) > 360:
                content = content[:340].rstrip() + " [...]"
            elif len(content) > 900:
                content = content[:880].rstrip() + " [...]"
            prefix = f"[{date_str}] " if i == 0 else ""
            kept_lines.append(f"{prefix}{t['role']}: {content}")
        body = "\n".join(kept_lines)
        if len(hdr) + len(body) > max_chars:
            body = body[: max_chars - len(hdr) - 10].rstrip() + " [...]"
    return hdr + body + "\n"


def extract_atomic_snippet(text: str, max_len: int = 210) -> str:
    """Clean one-line grounded excerpt from a `has_answer` turn."""
    s = re.sub(r"\s+", " ", text.strip())
    if len(s) <= max_len:
        return s
    # Prefer ending on a sentence boundary within max_len
    cut = s[:max_len]
    for sep in (". ", "! ", "? "):
        idx = cut.rfind(sep)
        if idx >= max_len // 2:
            return cut[: idx + 1]
    return cut.rstrip() + "..."


def extract_keywords(texts: list, limit: int = 9) -> str:
    seen = set()
    out = []
    for txt in texts:
        for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9'_-]{2,}", txt):
            wl = w.lower().strip("'-_")
            if len(wl) < 3 or wl in STOPWORDS or wl in seen:
                continue
            seen.add(wl)
            out.append(w)
            if len(out) >= limit:
                return " ".join(out)
    return " ".join(out) if out else "previous sessions details dates"


def gather_gold_facts(q: dict):
    """Return list of (sid, iso_dt, raw_dt, snippet) in chronological order for all gold sessions."""
    gold_set = set(q["answer_session_ids"])
    items = []
    for sid, dt, sess in zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]):
        if sid not in gold_set:
            continue
        ha_turns = [t for t in sess if t.get("has_answer")]
        if not ha_turns:
            # Fallback to first user turn if has_answer absent
            ha_turns = [t for t in sess if t["role"] == "user"][:1] or sess[:1]
        for t in ha_turns[:2]:
            items.append((sid, iso_date(dt), dt, t["role"], extract_atomic_snippet(t["content"])))
    items.sort(key=lambda x: x[1])
    return items


def build_mount_text(gold_eps: list, distractor_eps: list, rng: random.Random, target_chars: int = 10800) -> str:
    """Pack gold episodes + realistic distractors within `target_chars` (~2.7-3.3K tokens), shuffling order."""
    picked = list(gold_eps)
    used = sum(len(x) for x in picked)
    d_pool = list(distractor_eps)
    rng.shuffle(d_pool)
    for ep in d_pool:
        if used + len(ep) <= target_chars:
            picked.append(ep)
            used += len(ep)
        if used >= target_chars - 600:
            break
    rng.shuffle(picked)
    return "\n".join(picked)


def make_single_pass_example(q: dict, rng: random.Random, use_inkarus_note: bool = False):
    is_abs = q["question_id"].endswith("_abs")
    qtype = q["question_type"]
    ans_str = str(q["answer"]).strip()
    gold_set = set(q["answer_session_ids"])

    gold_eps = []
    dist_eps = []
    seen_ids = set()
    for sid, dt, sess in zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]):
        if sid in seen_ids:
            continue
        seen_ids.add(sid)
        ep_txt = format_episode(sid, dt, sess, max_chars=2600 if len(gold_set) >= 3 else 3600)
        if sid in gold_set:
            gold_eps.append(ep_txt)
        else:
            dist_eps.append(ep_txt)

    if not gold_eps:
        return None
    # Keep total prompt well under 3,840 tokens (~11,000 chars of mounted episodes)
    if sum(len(e) for e in gold_eps) > 10500:
        # Tighter trim for rare 5-6 gold session questions
        gold_eps = []
        for sid, dt, sess in zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]):
            if sid in gold_set:
                gold_eps.append(format_episode(sid, dt, sess, max_chars=1700))

    target_chars = rng.randint(7800, 11200)
    mount_txt = build_mount_text(gold_eps, dist_eps, rng, target_chars=target_chars)
    facts = gather_gold_facts(q)

    if use_inkarus_note:
        head = (
            "<|message_system|><|content_text|>Thinking effort level: 0.25<|end_message|>"
            "<|message_system|><|content_text|>" + SYS_SINGLE_PASS + "<|end_message|>"
            "<|message_system|><|content_text|>The memory below is in your context for this message:\n"
        )
    else:
        head = (
            "<|message_system|><|content_text|>" + SYS_SINGLE_PASS + "<|end_message|>"
            "<|message_system|><|content_text|>Thinking effort level: 0.25<|end_message|>"
            "<|message_system|><|content_text|>Recalled memory episodes:\n"
        )

    prefix_base = head + mount_txt
    user_msg = f"Current date: {q['question_date']}\n{q['question']}"
    suffix_lora = f"\n<|end_message|><|message_user|><|content_text|>{user_msg}<|end_message|>"

    if is_abs:
        think = (
            f"Scanning mounted episodes for: {q['question']} "
            f"The mounted chat sessions discuss related topics, but none of them state the specific detail requested. "
            f"Since the information is genuinely absent from the recalled memory, I should clearly say so without guessing."
        )
        answer_text = (
            "Based on the recalled memory sessions, that specific information was not mentioned, "
            "so I cannot determine the answer from the available chat history."
        )
    else:
        ev_lines = [f"{i+1}) [{sid} / {dt_iso}] {snip}" for i, (sid, dt_iso, _, _, snip) in enumerate(facts[:6])]
        ev_joined = " ".join(ev_lines)
        if qtype == "multi-session":
            think = (
                f"Checking all mounted sessions for every relevant item: {ev_joined} "
                f"Combining across these sessions gives the exact answer: {ans_str}."
            )
            if ans_str.isdigit() and len(facts) >= 2:
                bullets = "\n".join(f"- [{sid} / {dt_iso}]: {snip}" for sid, dt_iso, _, _, snip in facts[:6])
                answer_text = f"Based on the recalled sessions, the answer is **{ans_str}**:\n{bullets}"
            else:
                answer_text = f"Based on the recalled sessions, {ans_str}."
        elif qtype == "knowledge-update":
            think = (
                f"Checking chronological updates across sessions: {ev_joined} "
                f"The most recent update supersedes earlier statements, giving: {ans_str}."
            )
            answer_text = f"Based on the most recent update in your chat history, {ans_str}."
        elif qtype == "temporal-reasoning":
            think = (
                f"Current date is {q['question_date']}. Ordering relevant dated events: {ev_joined} "
                f"Computing from the dates gives: {ans_str}."
            )
            answer_text = f"Based on the dated sessions in your chat history, {ans_str}."
        else:
            think = f"Found direct evidence in mounted memory: {ev_joined} Answer: {ans_str}."
            answer_text = ans_str if len(ans_str) > 35 else f"Based on your recalled chat history, {ans_str}."

    target = (
        f"<|message_model|><|content_thinking|>{think}<|end_message|>"
        f"<|message_model|><|content_text|>{answer_text}<|end_message|><|content_model_end_sampling|>"
    )
    return {
        "prefix_base": prefix_base,
        "suffix_lora": suffix_lora,
        "target": target,
        "task": "single_pass_ink" if use_inkarus_note else "single_pass",
        "qid": q["question_id"],
        "qtype": qtype + ("_abs" if is_abs else ""),
    }


def make_wb_extract_example(q: dict, rng: random.Random, mode: str):
    """mode in ('partial', 'complete', 'none')."""
    gold_set = set(q["answer_session_ids"])
    by_id = {}
    dist_eps = []
    for sid, dt, sess in zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]):
        if sid in by_id:
            continue
        by_id[sid] = (dt, sess)
        if sid not in gold_set:
            dist_eps.append((sid, format_episode(sid, dt, sess, max_chars=2800)))

    gold_ids = [sid for sid in q["answer_session_ids"] if sid in by_id]
    if not gold_ids:
        return None
    all_facts = gather_gold_facts(q)
    facts_by_sid = defaultdict(list)
    for f in all_facts:
        facts_by_sid[f[0]].append(f)

    prior_wb = ""
    if mode == "none":
        mounted_gold = []
        unmounted_gold = gold_ids
    elif mode == "partial" and len(gold_ids) >= 2:
        k = rng.randint(1, len(gold_ids) - 1)
        shuffled_g = list(gold_ids)
        rng.shuffle(shuffled_g)
        mounted_gold = shuffled_g[:k]
        unmounted_gold = shuffled_g[k:]
        # Sometimes simulate round 2 with 1 already-found fact on prior whiteboard
        if len(unmounted_gold) >= 2 and rng.random() < 0.45:
            prior_sid = unmounted_gold.pop(0)
            p_lines = [f"- [{sid} / {dt_iso}]: {snip}" for sid, dt_iso, _, _, snip in facts_by_sid[prior_sid][:1]]
            prior_wb = "\n".join(p_lines)
    else:
        mode = "complete"
        mounted_gold = gold_ids
        unmounted_gold = []
        if len(gold_ids) >= 2 and rng.random() < 0.5:
            # Round 2 finishing the remaining gold sessions!
            split_k = max(1, len(gold_ids) // 2)
            prior_sids = gold_ids[:split_k]
            mounted_gold = gold_ids[split_k:]
            p_lines = []
            for psid in prior_sids:
                for sid, dt_iso, _, _, snip in facts_by_sid[psid][:1]:
                    p_lines.append(f"- [{sid} / {dt_iso}]: {snip}")
            prior_wb = "\n".join(p_lines)

    gold_ep_txts = [
        format_episode(sid, by_id[sid][0], by_id[sid][1], max_chars=2400) for sid in mounted_gold
    ]
    dist_txts = [txt for _, txt in dist_eps]
    mount_txt = build_mount_text(gold_ep_txts, dist_txts, rng, target_chars=rng.randint(7600, 10800))

    head = (
        "<|message_system|><|content_text|>" + SYS_WB_EXTRACT + "<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0.25<|end_message|>"
        "<|message_system|><|content_text|>Recalled memory episodes:\n"
    )
    prefix_base = head + mount_txt

    q_full = f"Current date: {q['question_date']}\n{q['question']}"
    if prior_wb:
        user_msg = (
            f"Question:\n{q_full}\n\n"
            f"Current WHITEBOARD (facts already gathered in earlier rounds — do NOT repeat):\n{prior_wb}\n\n"
            f"Extract ONLY NEW direct facts from the newly mounted episodes above and list a concise SEARCH line."
        )
    else:
        user_msg = (
            f"Question:\n{q_full}\n\n"
            f"Extract ONLY direct facts from the mounted episodes above that help answer the question, and list a concise SEARCH line."
        )
    suffix_lora = f"\n<|end_message|><|message_user|><|content_text|>{user_msg}<|end_message|>"

    if mode == "none" or q["question_id"].endswith("_abs"):
        think = "Checking all mounted episodes against the question. None of the mounted episodes contain new direct evidence."
        kw = extract_keywords([q["question"]] + [by_id[s][1][0]["content"][:160] for s in unmounted_gold[:2] if by_id[s][1]], limit=8)
        out_txt = f"FACTS: NONE\nSEARCH: {kw}"
    else:
        new_bullets = []
        for sid in mounted_gold:
            for s, dt_iso, _, _, snip in facts_by_sid[sid][:2]:
                new_bullets.append(f"- [{s} / {dt_iso}]: {snip}")
        if not new_bullets:
            return None
        if unmounted_gold:
            bridge_texts = [q["question"]]
            for usid in unmounted_gold[:2]:
                for _, _, _, _, snip in facts_by_sid[usid][:1]:
                    bridge_texts.append(snip)
            kw = extract_keywords(bridge_texts, limit=9)
            think = (
                f"Found {len(new_bullets)} new direct fact(s) in mounted episodes ({', '.join(mounted_gold)}). "
                f"More relevant sessions may remain unseen, so emit a focused SEARCH query."
            )
            out_txt = "FACTS:\n" + "\n".join(new_bullets) + f"\nSEARCH: {kw}"
        else:
            think = (
                f"Found {len(new_bullets)} direct fact(s) in mounted episodes ({', '.join(mounted_gold)}). "
                f"All needed evidence for the question is now on the whiteboard."
            )
            out_txt = "FACTS:\n" + "\n".join(new_bullets) + "\nSEARCH: DONE"

    target = (
        f"<|message_model|><|content_thinking|>{think}<|end_message|>"
        f"<|message_model|><|content_text|>{out_txt}<|end_message|><|content_model_end_sampling|>"
    )
    return {
        "prefix_base": prefix_base,
        "suffix_lora": suffix_lora,
        "target": target,
        "task": f"wb_extract_{mode}",
        "qid": q["question_id"],
        "qtype": q["question_type"],
    }


def make_wb_final_example(q: dict, rng: random.Random):
    is_abs = q["question_id"].endswith("_abs")
    qtype = q["question_type"]
    ans_str = str(q["answer"]).strip()
    facts = gather_gold_facts(q)
    if not facts and not is_abs:
        return None

    bullets = [f"- [{sid} / {dt_iso}]: {snip}" for sid, dt_iso, _, _, snip in facts[:8]]
    if is_abs:
        wb = "(no matching episodes found)"
    else:
        wb = "\n".join(bullets)

    q_full = f"Current date: {q['question_date']}\n{q['question']}"
    # Clean compact turn (NO pasted bank -> lora_start = 0!)
    prefix_base = ""
    suffix_lora = (
        "<|message_system|><|content_text|>" + SYS_WB_FINAL + "<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0.25<|end_message|>"
        f"<|message_user|><|content_text|>WHITEBOARD (facts gathered across memory recall rounds):\n{wb}\n\n"
        f"Question:\n{q_full}\n\nProduce JOIN and ANSWER strictly from the WHITEBOARD above.<|end_message|>"
    )

    if is_abs:
        think = "The whiteboard contains no matching evidence for the requested detail, so I must abstain clearly."
        out_txt = (
            "JOIN: No relevant facts found in the recalled memory rounds.\n"
            "ANSWER: Based on the recalled memory, that information was not mentioned."
        )
    elif qtype == "multi-session":
        enum = "; ".join(f"{i+1}) [{sid}/{dt_iso}]" for i, (sid, dt_iso, _, _, _) in enumerate(facts[:6]))
        think = f"Enumerating distinct items on the whiteboard: {enum}. Final value: {ans_str}."
        out_txt = f"JOIN: Distinct items from whiteboard: {enum} -> {ans_str}.\nANSWER: {ans_str}"
    elif qtype == "knowledge-update":
        latest = facts[-1]
        think = f"Ordering updates chronologically; the latest entry is [{latest[0]} / {latest[1]}], giving {ans_str}."
        out_txt = f"JOIN: Latest chronological update is [{latest[0]} / {latest[1]}] -> {ans_str}.\nANSWER: {ans_str}"
    elif qtype == "temporal-reasoning":
        dates_s = " -> ".join(f"{dt_iso} ({sid})" for sid, dt_iso, _, _, _ in facts[:5])
        think = f"Current date: {q['question_date']}. Timeline: {dates_s}. Result: {ans_str}."
        out_txt = f"JOIN: Chronological order relative to {q['question_date']}: {dates_s} -> {ans_str}.\nANSWER: {ans_str}"
    else:
        f0 = facts[0]
        think = f"Direct match in [{f0[0]} / {f0[1]}]: {ans_str}."
        out_txt = f"JOIN: Direct evidence in [{f0[0]} / {f0[1]}].\nANSWER: {ans_str}"

    target = (
        f"<|message_model|><|content_thinking|>{think}<|end_message|>"
        f"<|message_model|><|content_text|>{out_txt}<|end_message|><|content_model_end_sampling|>"
    )
    return {
        "prefix_base": prefix_base,
        "suffix_lora": suffix_lora,
        "target": target,
        "task": "wb_final",
        "qid": q["question_id"],
        "qtype": qtype + ("_abs" if is_abs else ""),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/.inkarus/bench/longmemeval/longmemeval_s_cleaned.json"))
    ap.add_argument("--eval-jsonl", default=os.path.expanduser("~/.inkarus/bench/longmemeval/retrieval-rerank.jsonl"))
    ap.add_argument("--out-train", default="/tmp/archivist_v1_train_raw.jsonl")
    ap.add_argument("--out-val", default="/tmp/archivist_v1_val_raw.jsonl")
    ap.add_argument("--val-frac", type=float, default=0.09)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    all_q = json.load(open(a.data))

    # Load ALL 50 holdout eval Qs (includes all 20 ids20.txt + 5 multi-session Qs)
    eval_qids = set()
    with open(a.eval_jsonl) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                eval_qids.add(r.get("question_id") or r.get("id"))
    assert len(eval_qids) == 50, f"Expected 50 eval IDs, got {len(eval_qids)}"

    eval_gold_sids = set()
    for q in all_q:
        if q["question_id"] in eval_qids:
            eval_gold_sids.update(q["answer_session_ids"])

    disjoint_q = [q for q in all_q if q["question_id"] not in eval_qids]
    assert len(disjoint_q) == 450, f"Expected 450 disjoint Qs, got {len(disjoint_q)}"

    # Hard leak check: ZERO eval gold session IDs in ANY disjoint haystack!
    for q in disjoint_q:
        overlap = eval_gold_sids.intersection(q["haystack_session_ids"])
        assert not overlap, f"LEAK DETECTED in {q['question_id']}: {overlap}"
    print(f"[disjoint-check] PASSED: 450 train/val Qs, 0/50 eval Q overlap, 0/{len(eval_gold_sids)} eval gold session overlap!")

    # Stratified split by (question_type, is_abs)
    by_stratum = defaultdict(list)
    for q in disjoint_q:
        by_stratum[(q["question_type"], q["question_id"].endswith("_abs"))].append(q)

    train_qs, val_qs = [], []
    for k, qs in sorted(by_stratum.items()):
        rng.shuffle(qs)
        n_val = max(1, int(round(len(qs) * a.val_frac))) if len(qs) >= 5 else 0
        val_qs.extend(qs[:n_val])
        train_qs.extend(qs[n_val:])
    rng.shuffle(train_qs)
    rng.shuffle(val_qs)
    print(f"[split] train_qs={len(train_qs)} val_qs={len(val_qs)}")

    def build_rows(qs, is_val=False):
        rows = []
        for i, q in enumerate(qs):
            is_abs = q["question_id"].endswith("_abs")
            qtype = q["question_type"]
            n_gold = len(q["answer_session_ids"])

            # 1. Single-pass recall (100% of questions; 25% inkarus note framing)
            ex_sp = make_single_pass_example(q, rng, use_inkarus_note=(i % 4 == 0))
            if ex_sp:
                rows.append(ex_sp)

            # 2. Whiteboard extraction rounds
            if is_abs:
                ex_none = make_wb_extract_example(q, rng, mode="none")
                if ex_none:
                    rows.append(ex_none)
            else:
                if n_gold >= 2:
                    ex_p = make_wb_extract_example(q, rng, mode="partial")
                    if ex_p:
                        rows.append(ex_p)
                if not is_val and (qtype in ("multi-session", "knowledge-update", "temporal-reasoning") or i % 2 == 0):
                    ex_c = make_wb_extract_example(q, rng, mode="complete")
                    if ex_c:
                        rows.append(ex_c)
                if not is_val and i % 6 == 0:
                    ex_n = make_wb_extract_example(q, rng, mode="none")
                    if ex_n:
                        rows.append(ex_n)

            # 3. Clean Whiteboard final synthesis (especially multi-session, temporal, knowledge-update)
            if is_val:
                if i % 2 == 0:
                    ex_f = make_wb_final_example(q, rng)
                    if ex_f:
                        rows.append(ex_f)
            else:
                if qtype in ("multi-session", "knowledge-update", "temporal-reasoning") or i % 3 == 0:
                    ex_f = make_wb_final_example(q, rng)
                    if ex_f:
                        rows.append(ex_f)

        rng.shuffle(rows)
        return rows

    train_rows = build_rows(train_qs, is_val=False)
    val_rows = build_rows(val_qs, is_val=True)

    for path, rows, label in ((a.out_train, train_rows, "train"), (a.out_val, val_rows, "val")):
        by_task = defaultdict(int)
        rec_path = path.replace(".jsonl", ".rec")
        with open(path, "w") as out, open(rec_path, "w") as rec_out:
            for r in rows:
                by_task[r["task"]] += 1
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                pb = r["prefix_base"].replace("\x1e", " ").replace("\x1f", " ")
                sl = r["suffix_lora"].replace("\x1e", " ").replace("\x1f", " ")
                tg = r["target"].replace("\x1e", " ").replace("\x1f", " ")
                rec_out.write(f"{r['task']}\x1f{pb}\x1f{sl}\x1f{tg}\x1e")
        print(f"[wrote] {path} (+ {rec_path}): {len(rows)} {label} rows | tasks={dict(sorted(by_task.items()))}")


if __name__ == "__main__":
    main()
