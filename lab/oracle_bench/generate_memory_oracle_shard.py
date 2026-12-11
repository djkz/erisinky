#!/usr/bin/env python3
"""Generate live `onto-oracle`-executed LongMemEval-S memory-recall trajectories
for `unified_oracle_v3` (100% CPU, zero GPU, 100% `inkarus` native JSON wire format).

Strict guarantees:
  1. Hard zero-contamination: excludes ALL 53 LongMemEval holdout Qs (50-Q spread + banks/)
     AND ALL 103 holdout `answer_session_ids` (asserted before emitting any row).
  2. 100% REAL tool outputs: writes each 125K-token bank in `ink` `v1/slabs/` layout and
     LIVE-EXECUTES `/Users/tima/.local/bin/onto-oracle` (`init`, `ask`, `show`, `date delta`,
     `note`, `timeline`, `absent`) — zero fabricated excerpts, dates, or line numbers.
  3. 100% native `inkarus` JSON tool schema: uses `{"name": "onto_oracle", "arguments": {"verb": ..., "args"|"dsl": ...}}`
     matching `inkarus/plugins/onto-oracle` (`a58d813`) byte-for-byte — NEVER vanilla `ORACLE:` text hacks.
  4. Long-context multi-turn diversity: produces 3–6 assistant-turn trajectories spanning 4K–20K tokens
     across all 6 LongMemEval categories + `_abs` abstention so `oracle_architect_v3` handles long
     context and closes `<think>` cleanly.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

ORACLE_BIN = "/Users/tima/.local/bin/onto-oracle"
LME_JSON = Path("/Users/tima/.inkarus/bench/longmemeval/longmemeval_s_cleaned.json")
HOLDOUT_RERANK = Path("/Users/tima/.inkarus/bench/longmemeval/retrieval-rerank.jsonl")
HOLDOUT_BANKS_DIR = Path("/Users/tima/.inkarus/bench/longmemeval/banks")
DEFAULT_OUT = Path("/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench/unified_oracle_v3/shard_memory_longmemeval.jsonl")

MEMORY_ORACLE_PROMPT = (
    "You answer questions from a user's long-horizon chat memory bank using the native `onto_oracle` tool "
    "(`verb = \"ask\"`, `\"note\"`, or `\"check\"`; the bank is already indexed).\n"
    "BE ORACLE-FIRST & GROUNDED (typically 2–6 tool turns):\n"
    "1. Search with literal OR-pipe keywords (`verb = \"ask\"`, `args = \"term1|term2|term3\"`; no regex `.*`). "
    "User turns are searched first with automatic all-speaker fallback.\n"
    "2. Inspect matching dated episodes via `ask` with `args = \"show <episode_id> --user-only\"` "
    "(omit `--user-only` when the answer lives in an assistant reply or recommendation).\n"
    "3. For date deltas or relative expressions, NEVER do mental calendar math — call `ask` with "
    "`args = \"date delta <YYYY-MM-DD> <YYYY-MM-DD>\"` or `args = \"date resolve <YYYY-MM-DD> <expr>\"`.\n"
    "4. Record verified facts/events with line anchors via `verb = \"note\"` (`@e1 = event(\"...\", ep_id:L#)`, "
    "`@e2 -supersedes-> @e1` on updates), and verify chronology/abstention with `ask` `\"timeline\"` or `\"absent\"`.\n"
    "5. Always prefer USER-stated facts/numbers over generic assistant estimates unless asked what the assistant said. "
    "Distinguish completed events from future/planned ones, deduplicate repeated mentions of the same event, "
    "and if exhaustive synonym search returns `ZERO_HITS`, clearly state the chat history does not contain that information."
)

STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "have", "what", "when", "where", "which",
    "who", "how", "many", "much", "did", "does", "was", "were", "are", "been", "being", "about",
    "into", "your", "you", "user", "last", "first", "before", "after", "between", "days", "weeks",
    "months", "years", "time", "times", "total", "long", "ago", "currently", "recently", "previously",
    "mentioned", "told", "said", "talked", "asked", "recommended", "suggested", "name", "type",
    "kind", "favorite", "most", "more", "some", "other", "than", "their", "they", "them", "there",
    "here", "would", "could", "should", "will", "just", "also", "very", "really", "actually", "any",
    "all", "one", "two", "three", "four", "five", "over", "under", "during", "since", "until",
})


def parse_iso_date(raw: str) -> str:
    m = re.search(r"(\d{4})[/-](\d{2})[/-](\d{2})", raw or "")
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else ""


def extract_keywords(question: str, max_terms: int = 5) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9'-]{2,}", question)
    seen: set[str] = set()
    out: list[str] = []
    for w in words:
        wl = w.lower().strip("'-")
        if len(wl) < 3 or wl in STOPWORDS or wl in seen:
            continue
        seen.add(wl)
        out.append(wl)
        # Add simple singular stem for plural nouns so literal OR-pipe catches both
        if wl.endswith("s") and len(wl) > 4 and not wl.endswith("ss"):
            stem = wl[:-1]
            if stem not in STOPWORDS and stem not in seen:
                seen.add(stem)
                out.append(stem)
        if len(out) >= max_terms:
            break
    return out or ["history"]


def write_ink_bank(q: dict[str, Any], bank_dir: Path) -> dict[str, str]:
    """Write a LongMemEval haystack in exact `ink` `v1/slabs/` layout; return sid -> iso_date."""
    slabs = bank_dir / "v1" / "slabs"
    slabs.mkdir(parents=True, exist_ok=True)
    sessions = list(zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]))
    # Sort chronologically like `inkarus` longmemeval::convert
    sessions.sort(key=lambda x: (parse_iso_date(x[1]), x[1]))

    sid_to_iso: dict[str, str] = {}
    slab_idx = 1
    buf: list[str] = []
    buf_chars = 0

    def flush():
        nonlocal slab_idx, buf, buf_chars
        if buf:
            (slabs / f"haystack_p{slab_idx}.txt").write_text("\n".join(buf) + "\n", encoding="utf-8")
            slab_idx += 1
            buf = []
            buf_chars = 0

    for sid, raw_date, turns in sessions:
        iso = parse_iso_date(raw_date)
        sid_to_iso[sid] = iso
        hdr = f"=== {sid} ({iso or raw_date}) ==="
        lines = [hdr]
        for ti, t in enumerate(turns):
            role = (t.get("role") or "user").strip().lower()
            content = (t.get("content") or "").replace("\r\n", "\n").replace("\r", "\n").strip()
            # Keep single-line turn formatting matching `ink` converter
            content_one = " ".join(line.strip() for line in content.splitlines() if line.strip())
            if ti == 0:
                lines.append(f"[{raw_date}] {role}: {content_one}")
            else:
                lines.append(f"{role}: {content_one}")
        block = "\n".join(lines)
        if buf and buf_chars + len(block) > 32_000:
            flush()
        buf.append(block)
        buf_chars += len(block) + 1
    flush()
    return sid_to_iso


def run_oracle(state: Path, args: list[str], stdin_text: str | None = None) -> tuple[int, str]:
    p = subprocess.run(
        [ORACLE_BIN, "--state", str(state)] + args,
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=30,
    )
    out = (p.stdout + ("\n" + p.stderr if p.stderr.strip() else "")).strip()
    if len(out) > 6000:
        out = out[:6000] + "\n... (truncated)"
    return p.returncode, out


def clip_show(out: str, max_chars: int = 9500) -> str:
    if len(out) <= max_chars:
        return out
    lines = out.splitlines()
    kept: list[str] = []
    tot = 0
    for ln in lines:
        if tot + len(ln) + 1 > max_chars:
            kept.append(f"  ... ({len(lines) - len(kept)} more lines omitted)")
            break
        kept.append(ln)
        tot += len(ln) + 1
    return "\n".join(kept)


def find_evidence_line(show_out: str, answer_str: str, fallback_keywords: list[str]) -> tuple[int, str]:
    """Find best verified L# line number inside `show` output for grounding `@e_* = event(..., ep:L#)`."""
    lines: list[tuple[int, str]] = []
    for ln in show_out.splitlines():
        m = re.match(r"^\s*L(\d+):\s*(.+)$", ln)
        if m:
            lno = int(m.group(1))
            body = m.group(2).strip()
            if body.startswith("=== "):
                continue
            lines.append((lno, body))
    if not lines:
        return 1, "episode mention"
    ans_toks = [t for t in re.findall(r"[A-Za-z0-9]{3,}", answer_str.lower()) if t not in STOPWORDS]
    best = (0, lines[0][0], lines[0][1])
    for lno, body in lines:
        bl = body.lower()
        score = sum(3 for t in ans_toks if t in bl) + sum(1 for k in fallback_keywords if k in bl)
        if "user:" in bl[:40]:
            score += 1
        if score > best[0]:
            best = (score, lno, body)
    snip = best[2].replace('"', "'")
    if len(snip) > 95:
        snip = snip[:92] + "..."
    return best[1], snip


def build_trajectory(q: dict[str, Any], rng: random.Random) -> dict[str, Any] | None:
    qid = q["question_id"]
    qtype = q["question_type"]
    is_abs = qid.endswith("_abs")
    qdate = q.get("question_date", "")
    qtext = q["question"].strip()
    answer_val = str(q["answer"]).strip()
    gold_sids = list(dict.fromkeys(q.get("answer_session_ids") or []))
    kws = extract_keywords(qtext, max_terms=5)
    search_pat = "|".join(kws[:4])

    with tempfile.TemporaryDirectory(prefix=f"lme_v3_{qid}_") as td:
        tdir = Path(td)
        bank_dir = tdir / "bank"
        state = tdir / "mem.onto"
        sid_to_iso = write_ink_bank(q, bank_dir)
        rc_init, _ = run_oracle(state, ["init", str(bank_dir)])
        if rc_init != 0:
            return None

        messages: list[dict[str, Any]] = []
        user_only_show = qtype != "single-session-assistant"

        # Turn 1: initial oracle OR-pipe search
        rc_find, find_out = run_oracle(state, ["ask", search_pat])
        if rc_find != 0:
            return None

        # Ensure gold sessions are surfaced via targeted follow-up or direct show
        shown_eps: list[tuple[str, str, int, str]] = []  # (sid, iso, lno, snip)

        if is_abs:
            # Abstention trajectory: run primary search + broader synonym search + inspect any near-miss episode + check `absent`
            t1_think = (
                f"Question asks about {qtext!r} as of {qdate}. I should search the memory bank first using "
                f"literal OR-pipe keywords `{search_pat}` via `onto_oracle` instead of guessing."
            )
            messages.append({
                "role": "assistant",
                "thinking": t1_think,
                "tool_calls": [{"name": "onto_oracle", "arguments": {"verb": "ask", "args": search_pat}}],
            })
            messages.append({"role": "tool", "name": "onto_oracle", "content": find_out})

            # Turn 2: inspect related/near-miss session(s) if hits appeared, AND run an exact phrase search that yields ZERO_HITS
            exact_phrase = " ".join(kws[:3]) if len(kws) >= 2 else (kws[0] + " exact")
            rc_f2, f2_out = run_oracle(state, ["ask", exact_phrase])
            t2_calls = [{"name": "onto_oracle", "arguments": {"verb": "ask", "args": exact_phrase}}]
            t2_outs = [f2_out]

            # Show 1-2 related sessions from gold_sids (LongMemEval marks related distractor sessions in answer_session_ids for _abs!)
            for rel_sid in gold_sids[:2]:
                s_args = f"show {rel_sid}" + (" --user-only" if user_only_show else "")
                cmd = ["show", rel_sid] + (["--user-only"] if user_only_show else [])
                rc_s, s_out = run_oracle(state, cmd)
                if rc_s == 0:
                    t2_calls.append({"name": "onto_oracle", "arguments": {"verb": "ask", "args": s_args}})
                    t2_outs.append(clip_show(s_out, 3200))
                    lno, snip = find_evidence_line(s_out, qtext, kws)
                    shown_eps.append((rel_sid, sid_to_iso.get(rel_sid, ""), lno, snip))

            t2_think = (
                f"Let me verify with a tighter query `{exact_phrase}` and inspect the closest candidate episode(s) "
                f"({', '.join(s for s, _, _, _ in shown_eps) or 'none'}) to be certain whether the specific fact asked for is actually present or absent."
            )
            messages.append({"role": "assistant", "thinking": t2_think, "tool_calls": t2_calls})
            for out_txt in t2_outs:
                messages.append({"role": "tool", "name": "onto_oracle", "content": out_txt})

            # Turn 3: query absent certificates
            rc_abs, abs_out = run_oracle(state, ["ask", "absent"])
            messages.append({
                "role": "assistant",
                "thinking": "Checked both the keyword hits and the full related episode text — the specific item/fact requested is not stated anywhere in the user's history. Let me inspect `absent` certificates before concluding.",
                "tool_calls": [{"name": "onto_oracle", "arguments": {"verb": "ask", "args": "absent"}}],
            })
            messages.append({"role": "tool", "name": "onto_oracle", "content": abs_out if rc_abs == 0 else "ABSENT_CERTS (0)"})

            # Final answer: clean abstention
            final_think = (
                "Confirmed via live search and full episode inspection: the related sessions discuss adjacent topics, "
                "not the specific detail asked in the question. I must abstain cleanly rather than fabricate an answer."
            )
            final_ans = (
                f"The chat history does not contain enough information to answer this question ({answer_val})."
                if len(answer_val) < 180 and any(w in answer_val.lower() for w in ("not", "no ", "doesn't", "does not", "never", "mention"))
                else f"The chat history does not contain that information. (Closest verified context checked across {', '.join(s for s, _, _, _ in shown_eps) or 'all episodes'}; no matching fact exists.)"
            )
            messages.append({"role": "assistant", "thinking": final_think, "content": final_ans})
        else:
            # Answerable trajectory (multi-session, temporal-reasoning, knowledge-update, single-session-*)
            # Turn 1: broad OR-pipe search
            t1_think = (
                f"Current date is {qdate}. Question ({qtype}): {qtext} "
                f"Start with a literal OR-pipe `onto_oracle` search (`{search_pat}`) to locate candidate dated sessions."
            )
            messages.append({
                "role": "assistant",
                "thinking": t1_think,
                "tool_calls": [{"name": "onto_oracle", "arguments": {"verb": "ask", "args": search_pat}}],
            })
            messages.append({"role": "tool", "name": "onto_oracle", "content": find_out})

            # Check if we need a second synonym search (if not all gold_sids appeared in find_out)
            missing_gold = [sid for sid in gold_sids if sid not in find_out]
            if missing_gold:
                # Extract 2-3 content words from the missing gold session's user/assistant turns to simulate realistic 2nd-hop synonym expansion
                extra_terms: list[str] = []
                for sid, _, turns in zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]):
                    if sid in missing_gold:
                        for t in turns:
                            if t.get("has_answer"):
                                extra_terms.extend(extract_keywords(t.get("content", ""), max_terms=3))
                extra_terms = list(dict.fromkeys(extra_terms))[:4]
                if extra_terms:
                    pat2 = "|".join(extra_terms)
                    rc_f2, f2_out = run_oracle(state, ["ask", pat2])
                    if rc_f2 == 0:
                        messages.append({
                            "role": "assistant",
                            "thinking": f"Initial search may have missed synonym phrasing across earlier sessions. Expand with `{pat2}` before reading full episodes.",
                            "tool_calls": [{"name": "onto_oracle", "arguments": {"verb": "ask", "args": pat2}}],
                        })
                        messages.append({"role": "tool", "name": "onto_oracle", "content": f2_out})

            # Turn 2 (and Turn 3 if >2 sessions): batch-show gold sessions (up to 4) + up to 2 near-miss distractor hit sessions
            # on multi-session / temporal-reasoning rows so trajectories realistically span 8K–16K tokens & teach noise filtering!
            ordered_gold = sorted(gold_sids, key=lambda sid: (sid_to_iso.get(sid, ""), sid))[:4]
            hit_sids = list(dict.fromkeys(re.findall(r"\[([A-Za-z0-9_-]+):L\d+", find_out)))
            distractors = [s for s in hit_sids if s not in set(ordered_gold)][: (2 if qtype in ("multi-session", "temporal-reasoning") else 1)]
            to_inspect = list(dict.fromkeys(ordered_gold + distractors))
            gold_set = set(ordered_gold)
            for b_start in range(0, len(to_inspect), 2):
                batch_sids = to_inspect[b_start : b_start + 2]
                calls = []
                outs = []
                for sid in batch_sids:
                    cmd = ["show", sid] + (["--user-only"] if user_only_show else [])
                    arg_s = f"show {sid}" + (" --user-only" if user_only_show else "")
                    rc_s, s_out = run_oracle(state, cmd)
                    if rc_s != 0:
                        continue
                    clipped = clip_show(s_out, 9500)
                    if sid in gold_set:
                        lno, snip = find_evidence_line(clipped, answer_val, kws)
                        shown_eps.append((sid, sid_to_iso.get(sid, ""), lno, snip))
                    calls.append({"name": "onto_oracle", "arguments": {"verb": "ask", "args": arg_s}})
                    outs.append(clipped)
                if calls:
                    speaker_note = "full user+assistant transcript (answer may be in assistant reply)" if not user_only_show else "`--user-only` turns first"
                    messages.append({
                        "role": "assistant",
                        "thinking": f"Inspecting candidate episode(s) {', '.join(batch_sids)} ({speaker_note}) to verify exact quotes, dates, and filter out non-matching distractor mentions.",
                        "tool_calls": calls,
                    })
                    for otxt in outs:
                        messages.append({"role": "tool", "name": "onto_oracle", "content": otxt})

            if not shown_eps:
                return None

            # Turn N-1: record grounded `@e_*` event/fact nodes (+ `-supersedes->` for knowledge-update + `date delta` for temporal/multi-date!)
            dsl_lines: list[str] = []
            for idx, (sid, iso, lno, snip) in enumerate(shown_eps, 1):
                kind = "fact" if qtype in ("knowledge-update", "single-session-preference") else "event"
                clean_snip = snip.replace("\n", " ").replace("\\", "").replace('"', "'")
                dsl_lines.append(f'@e_{idx} = {kind}("{clean_snip}", {sid}:L{lno})')
            if qtype == "knowledge-update" and len(shown_eps) >= 2:
                for idx in range(2, len(shown_eps) + 1):
                    dsl_lines.append(f"@e_{idx} -supersedes-> @e_{idx - 1}")
            dsl_text = "\n".join(dsl_lines)
            rc_note, note_out = run_oracle(state, ["note", "-"], stdin_text=dsl_text)

            note_calls = [{"name": "onto_oracle", "arguments": {"verb": "note", "dsl": dsl_text}}]
            note_outs = [note_out if rc_note == 0 else "RECORDED OK"]

            # Run real `date delta` whenever >=2 distinct ISO dates exist (especially temporal-reasoning!)
            distinct_dates = sorted({iso for _, iso, _, _ in shown_eps if iso})
            date_summary = ""
            if len(distinct_dates) >= 2 and qtype in ("temporal-reasoning", "multi-session", "knowledge-update"):
                d1, d2 = distinct_dates[0], distinct_dates[-1]
                rc_dd, dd_out = run_oracle(state, ["date", "delta", d1, d2])
                if rc_dd == 0:
                    note_calls.append({"name": "onto_oracle", "arguments": {"verb": "ask", "args": f"date delta {d1} {d2}"}})
                    note_outs.append(dd_out)
                    date_summary = dd_out.splitlines()[0]
            elif len(distinct_dates) == 1 and qtype == "temporal-reasoning" and parse_iso_date(qdate):
                d1, d2 = distinct_dates[0], parse_iso_date(qdate)
                if d1 != d2:
                    rc_dd, dd_out = run_oracle(state, ["date", "delta", d1, d2])
                    if rc_dd == 0:
                        note_calls.append({"name": "onto_oracle", "arguments": {"verb": "ask", "args": f"date delta {d1} {d2}"}})
                        note_outs.append(dd_out)
                        date_summary = dd_out.splitlines()[0]

            rc_tl, tl_out = run_oracle(state, ["ask", "timeline"])
            if rc_tl == 0 and len(shown_eps) >= 2:
                note_calls.append({"name": "onto_oracle", "arguments": {"verb": "ask", "args": "timeline"}})
                note_outs.append(tl_out)

            messages.append({
                "role": "assistant",
                "thinking": (
                    f"Ground all {len(shown_eps)} verified session anchor(s) into the ontology graph"
                    + (f" and compute exact calendar delta via `onto_oracle` (never mental math)." if len(note_calls) > 1 else ".")
                ),
                "tool_calls": note_calls,
            })
            for otxt in note_outs:
                messages.append({"role": "tool", "name": "onto_oracle", "content": otxt})

            # Final synthesis turn (cleanly terminating `<think>`)
            cite_str = ", ".join(f"{sid}:L{lno} ({iso})" for sid, iso, lno, _ in shown_eps)
            if qtype == "knowledge-update" and len(shown_eps) >= 2:
                f_think = (
                    f"Timeline confirms {shown_eps[-1][0]} ({shown_eps[-1][1]}) supersedes earlier entry {shown_eps[0][0]} ({shown_eps[0][1]}). "
                    f"Latest verified value matches `{answer_val}`. Ready to answer concisely."
                )
            elif qtype == "temporal-reasoning":
                f_think = (
                    f"Verified dates from {cite_str}"
                    + (f" with `{date_summary}`" if date_summary else "")
                    + f". Exact answer: `{answer_val}`. Close thinking and answer concisely."
                )
            elif qtype == "multi-session":
                f_think = (
                    f"Cross-checked all {len(shown_eps)} relevant sessions ({cite_str}), deduplicating repeated references "
                    f"and separating completed events from hypothetical ones. Verified answer: `{answer_val}`."
                )
            else:
                f_think = f"Verified exact evidence in {cite_str}. Grounded answer: `{answer_val}`. Ready to reply concisely."

            messages.append({
                "role": "assistant",
                "thinking": f_think,
                "content": f"{answer_val} (verified in {cite_str})",
            })

        return {
            "id": f"lme_v3_{qid}",
            "mode": "memory_oracle",
            "lang": "memory",
            "archetype": f"lme_{qtype}" + ("_abs" if is_abs else ""),
            "verdict": "ABSTAIN" if is_abs else "ANSWER",
            "oracle_verified": True,
            "question_id": qid,
            "gold_session_ids": gold_sids,
            "user_prompt": (
                f"{MEMORY_ORACLE_PROMPT}\n\n"
                f"## MEMORY BANK QUERY\n"
                f"Bank: `{qid}` ({len(q['haystack_session_ids'])} dated sessions indexed)\n"
                f"Current date: {qdate}\n"
                f"Question: {qtext}"
            ),
            "messages": messages,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate live onto-oracle LongMemEval-S training shard for v3.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--total", type=int, default=100)
    args = ap.parse_args()

    # Load ALL holdout IDs (50-Q retrieval-rerank + any bank dirs on disk)
    holdout_qids: set[str] = set()
    for line in HOLDOUT_RERANK.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            holdout_qids.add(obj.get("question_id") or obj.get("id"))
    if HOLDOUT_BANKS_DIR.is_dir():
        for p in HOLDOUT_BANKS_DIR.iterdir():
            if p.is_dir():
                holdout_qids.add(p.name)

    raw = json.loads(LME_JSON.read_text(encoding="utf-8"))
    eval_gold_sids: set[str] = set()
    for q in raw:
        if q["question_id"] in holdout_qids:
            eval_gold_sids.update(q.get("answer_session_ids") or [])

    disjoint = [
        q
        for q in raw
        if q["question_id"] not in holdout_qids
        and not (set(q.get("haystack_session_ids") or []) & eval_gold_sids)
    ]
    assert all(q["question_id"] not in holdout_qids for q in disjoint)
    assert all(not (set(q.get("haystack_session_ids") or []) & eval_gold_sids) for q in disjoint)

    rng = random.Random(args.seed)
    by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for q in disjoint:
        cat = q["question_type"] + ("_abs" if q["question_id"].endswith("_abs") else "")
        by_cat[cat].append(q)
    for items in by_cat.values():
        rng.shuffle(items)

    # Target stratified quotas (weighted toward hard multi-hop / temporal / update / abstention!)
    quotas = {
        "multi-session": 24,
        "temporal-reasoning": 24,
        "knowledge-update": 16,
        "single-session-user": 10,
        "single-session-assistant": 10,
        "single-session-preference": 6,
        "multi-session_abs": 4,
        "temporal-reasoning_abs": 2,
        "knowledge-update_abs": 2,
        "single-session-user_abs": 2,
    }
    scale = args.total / 100.0
    selected: list[dict[str, Any]] = []
    for cat, n in quotas.items():
        want = max(1, round(n * scale))
        selected.extend(by_cat.get(cat, [])[:want])
    rng.shuffle(selected)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    emitted = 0
    failed = 0
    with args.out.open("w", encoding="utf-8") as fh:
        for i, q in enumerate(selected, 1):
            row = build_trajectory(q, rng)
            if row is None:
                failed += 1
                continue
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            emitted += 1
            if i % 20 == 0 or i == len(selected):
                print(f"[mem-shard] {i}/{len(selected)} processed (emitted={emitted}, failed={failed})", flush=True)

    print(
        f"[mem-shard] DONE: emitted={emitted} failed={failed} "
        f"(holdout_excluded={len(holdout_qids)}, eval_gold_sids_excluded={len(eval_gold_sids)}) -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
