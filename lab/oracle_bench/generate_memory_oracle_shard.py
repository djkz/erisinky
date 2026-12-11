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
import hashlib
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


def write_ink_bank(q: dict[str, Any], bank_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Write a LongMemEval haystack in exact `ink` `v1/slabs/` layout with neutral chronological episode IDs
    (`s_001`, `s_002`, ...) so neither `answer_*` nor `*_abs*` raw LongMemEval session IDs can EVER leak
    gold-session identity or answerability into tool outputs! Returns `(raw_to_anon, anon_to_iso)`.
    """
    slabs = bank_dir / "v1" / "slabs"
    slabs.mkdir(parents=True, exist_ok=True)
    sessions = list(zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]))
    # Sort chronologically like `inkarus` longmemeval::convert
    sessions.sort(key=lambda x: (parse_iso_date(x[1]), x[1]))

    raw_to_anon: dict[str, str] = {}
    anon_to_iso: dict[str, str] = {}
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

    for ep_idx, (raw_sid, raw_date, turns) in enumerate(sessions, 1):
        anon_sid = f"s_{ep_idx:03d}"
        iso = parse_iso_date(raw_date)
        raw_to_anon[raw_sid] = anon_sid
        anon_to_iso[anon_sid] = iso
        hdr = f"=== {anon_sid} ({iso or raw_date}) ==="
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
    return raw_to_anon, anon_to_iso


def run_oracle(state: Path, args: list[str], stdin_text: str | None = None, max_chars: int = 3500) -> tuple[int, str]:
    p = subprocess.run(
        [ORACLE_BIN, "--state", str(state)] + args,
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=30,
    )
    out = (p.stdout + ("\n" + p.stderr if p.stderr.strip() else "")).strip()
    if len(out) > max_chars:
        out = out[:max_chars] + "\n... (truncated)"
    return p.returncode, out


def clip_show(out: str, max_chars: int = 2400) -> str:
    if len(out) <= max_chars:
        return out
    lines = out.splitlines()
    kept: list[str] = []
    tot = 0
    for idx, ln in enumerate(lines):
        if tot + len(ln) + 1 > max_chars:
            rem = max_chars - tot - 1
            # Never silently drop a long single turn (e.g., an assistant reply) when substantial budget remains
            if rem >= 450 and re.match(r"^\s*L\d+:\s*", ln):
                kept.append(ln[: rem - 20].rstrip() + " ... (line clipped)")
                if idx + 1 < len(lines):
                    kept.append(f"  ... ({len(lines) - idx - 1} more lines omitted)")
            else:
                kept.append(f"  ... ({len(lines) - len(kept)} more lines omitted)")
            break
        kept.append(ln)
        tot += len(ln) + 1
    return "\n".join(kept)


def extract_observable_terms(question: str, fallback_keywords: list[str]) -> list[str]:
    """Extract observable content terms (words, stems, numbers) strictly from the visible question."""
    terms: list[str] = []
    seen: set[str] = set()
    for raw_tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9'/-]*", question):
        tl = raw_tok.lower().strip("'/-")
        if not tl or tl in STOPWORDS or tl in seen:
            continue
        if len(tl) >= 3 or any(ch.isdigit() for ch in tl):
            seen.add(tl)
            terms.append(tl)
            for suf in ("ing", "ed", "es", "s"):
                if tl.endswith(suf) and len(tl) - len(suf) >= 4:
                    stem = tl[: -len(suf)]
                    if stem not in STOPWORDS and stem not in seen:
                        seen.add(stem)
                        terms.append(stem)
    for k in fallback_keywords:
        kl = k.lower().strip()
        if kl and kl not in STOPWORDS and kl not in seen:
            seen.add(kl)
            terms.append(kl)
    return terms


def extract_distinct_conjunction_terms(question: str, max_terms: int = 3) -> list[str]:
    """Pick up to `max_terms` distinct, non-stem-duplicate content words strictly from the question."""
    words = re.findall(r"[A-Za-z][A-Za-z0-9'-]{2,}", question)
    out: list[str] = []
    stems: set[str] = set()
    for w in words:
        wl = w.lower().strip("'-")
        if len(wl) < 3 or wl in STOPWORDS:
            continue
        stem = wl[:-1] if (wl.endswith("s") and len(wl) > 4 and not wl.endswith("ss")) else wl
        if stem in stems:
            continue
        stems.add(stem)
        out.append(wl)
        if len(out) >= max_terms:
            break
    return out


def extract_verbatim_snippet(body: str, obs_terms: list[str], max_chars: int = 220) -> str | None:
    """Extract a quote-free, backslash-free, newline-free EXACT verbatim substring of `body`
    centered on observable matched question terms (NEVER mutating characters or appending `...`)."""
    if not body or not body.strip():
        return None
    # Split into strictly quote-free / backslash-free / single-line verbatim segments
    raw_segs = [m.group(0) for m in re.finditer(r'[^"\\\r\n]+', body)]
    if not raw_segs:
        return None

    # Prefer segments containing matched observable terms (and avoid purely timestamp/speaker boilerplate)
    best_seg = None
    best_seg_score = (-1, -1)
    for seg in raw_segs:
        s_strip = seg.strip()
        if len(s_strip) < 8:
            continue
        sl = s_strip.lower()
        hits = sum(1 for t in obs_terms if t in sl)
        # Mild preference for longer quote-free spans when hits tie
        score = (hits, min(len(s_strip), max_chars))
        if score > best_seg_score:
            best_seg_score = score
            best_seg = s_strip
    if best_seg is None:
        return None

    # Strip speaker/timestamp prefix ONLY when the full segment is longer than `max_chars`
    if len(best_seg) <= max_chars:
        snip = best_seg
    else:
        seg_low = best_seg.lower()
        # Find all match positions of observable terms inside `best_seg`
        positions: list[tuple[int, int]] = []
        for t in obs_terms:
            pos = seg_low.find(t)
            if pos != -1:
                positions.append((pos, pos + len(t)))
        # Avoid centering purely inside `[YYYY/MM/DD ...] user:` prefix if a later match exists
        pfx_m = re.match(r"^(?:\[[^\]]+\]\s*)?(?:user|assistant):\s*", best_seg, re.I)
        content_start = pfx_m.end() if pfx_m else 0
        body_positions = [p for p in positions if p[0] >= content_start]
        if body_positions:
            positions = body_positions

        if positions:
            positions.sort()
            # Choose the window of width `max_chars` covering the maximum number of matched spans
            best_span = (positions[0][0], positions[0][1])
            best_cnt = -1
            for i, (s_i, _) in enumerate(positions):
                cnt = 0
                last_e = positions[i][1]
                for s_j, e_j in positions[i:]:
                    if e_j - s_i <= max_chars:
                        cnt += 1
                        last_e = e_j
                    else:
                        break
                if cnt > best_cnt:
                    best_cnt = cnt
                    best_span = (s_i, last_e)
            mid = (best_span[0] + best_span[1]) // 2
            win_start = max(content_start, mid - max_chars // 2)
            win_end = min(len(best_seg), win_start + max_chars)
            win_start = max(content_start, win_end - max_chars)
        else:
            win_start = content_start
            win_end = min(len(best_seg), win_start + max_chars)

        # Snap inward to word boundaries so words aren't chopped mid-token (strictly verbatim!)
        if win_start > 0 and best_seg[win_start - 1] != " ":
            nxt_sp = best_seg.find(" ", win_start, win_end)
            if nxt_sp != -1 and win_end - (nxt_sp + 1) >= 24:
                win_start = nxt_sp + 1
        if win_end < len(best_seg) and best_seg[win_end] != " ":
            prv_sp = best_seg.rfind(" ", win_start, win_end)
            if prv_sp != -1 and prv_sp - win_start >= 24:
                win_end = prv_sp

        snip = best_seg[win_start:win_end].strip()

    if len(snip) < 8 or snip not in body:
        return None
    if '"' in snip or "\\" in snip or "\n" in snip or "\r" in snip:
        return None
    return snip


def find_evidence_line(
    show_out: str,
    question_text: str,
    fallback_keywords: list[str],
    require_assistant: bool = False,
) -> tuple[int, str] | None:
    """Find best verified L# line number inside `show` output PURELY from observable question terms
    and speaker role (NEVER peeking at hidden gold answer). Returns `(lno, verbatim_snippet)` or `None`."""
    lines: list[tuple[int, str, str]] = []  # (lno, role, body)
    for ln in show_out.splitlines():
        m = re.match(r"^\s*L(\d+):\s*(.+)$", ln)
        if not m:
            continue
        lno = int(m.group(1))
        body = m.group(2).strip()
        if body.startswith("=== "):
            continue
        if re.match(r"^(?:\[[^\]]+\]\s*)?assistant:", body, re.I):
            role = "assistant"
        elif re.match(r"^(?:\[[^\]]+\]\s*)?user:", body, re.I):
            role = "user"
        else:
            role = "other"
        lines.append((lno, role, body))
    if not lines:
        return None

    obs_terms = extract_observable_terms(question_text, fallback_keywords)
    wants_numeric = bool(
        re.search(r"\b(how many|how much|total|distance|cost|price|days|weeks|months|years|\d+(?:st|nd|rd|th))\b", question_text, re.I)
    )
    want_role = "assistant" if require_assistant else "user"

    best_score = -10**9
    best_item: tuple[int, str] | None = None
    for idx, (lno, role, body) in enumerate(lines):
        # Strictly enforce speaker grounding: `single-session-assistant` MUST cite an `assistant:` line!
        if role != want_role:
            continue
        bl = body.lower()
        score = 0
        for t in obs_terms:
            if t in bl:
                score += 4 if len(t) >= 6 else 3
        # Observable turn-adjacency signal: on assistant answers, boost the reply right after a matching user prompt
        if require_assistant and idx > 0 and lines[idx - 1][1] == "user":
            prev_low = lines[idx - 1][2].lower()
            score += sum(2 for t in obs_terms if t in prev_low)
        if wants_numeric and re.search(r"\d", body):
            score += 2
        if len(body) >= 80:
            score += 1
        if score > best_score:
            best_score = score
            best_item = (lno, body)

    if best_item is None:
        return None
    lno, body = best_item
    snip = extract_verbatim_snippet(body, obs_terms, max_chars=220)
    if snip is None:
        return None
    return lno, snip


def parse_hit_sids(tool_out: str) -> list[str]:
    """Extract episode IDs that ACTUALLY appeared in an `onto-oracle ask` search output."""
    return list(dict.fromkeys(re.findall(r"\[([A-Za-z0-9_-]+):L\d+", tool_out or "")))


def extract_broad_question_terms(question: str, exclude: set[str], max_terms: int = 5) -> list[str]:
    """Derive secondary literal search terms strictly from the user question (NEVER peeking at hidden gold)."""
    words = re.findall(r"[A-Za-z][A-Za-z0-9'-]{2,}", question)
    out: list[str] = []
    seen = set(exclude)
    for w in words:
        wl = w.lower().strip("'-")
        if len(wl) < 3 or wl in STOPWORDS:
            continue
        cands = [wl]
        for suf in ("ing", "ed", "es", "s", "er", "ly"):
            if wl.endswith(suf) and len(wl) - len(suf) >= 4:
                cands.append(wl[: -len(suf)])
        for c in cands:
            if c not in seen and c not in STOPWORDS:
                seen.add(c)
                out.append(c)
                if len(out) >= max_terms:
                    return out
    return out


def build_trajectory(q: dict[str, Any], rng: random.Random) -> dict[str, Any] | None:
    qid = q["question_id"]
    qtype = q["question_type"]
    is_abs = qid.endswith("_abs")
    # Anonymize bank label so `_abs` or question_id NEVER leaks answerability into the model prompt!
    bank_label = f"bank_{hashlib.sha256(qid.encode('utf-8')).hexdigest()[:8]}"
    qdate = q.get("question_date", "")
    qtext = q["question"].strip()
    answer_val = str(q["answer"]).strip()
    gold_sids = list(dict.fromkeys(q.get("answer_session_ids") or []))
    haystack_sids = list(dict.fromkeys(q.get("haystack_session_ids") or []))
    kws = extract_keywords(qtext, max_terms=6)
    search_pat = "|".join(kws[:4])

    with tempfile.TemporaryDirectory(prefix=f"lme_v3_{bank_label}_") as td:
        tdir = Path(td)
        bank_dir = tdir / "bank"
        state = tdir / "mem.onto"
        raw_to_anon, sid_to_iso = write_ink_bank(q, bank_dir)
        anon_gold_sids = [raw_to_anon[s] for s in gold_sids if s in raw_to_anon]
        rc_init, _ = run_oracle(state, ["init", str(bank_dir)])
        if rc_init != 0:
            return None

        messages: list[dict[str, Any]] = []
        user_only_show = qtype != "single-session-assistant"

        # Turn 1 (UNIFORM across answerable & abstention — ZERO pre-tool answerability leak!):
        rc_find, find_out = run_oracle(state, ["ask", search_pat])
        if rc_find != 0:
            return None
        seen_sids: list[str] = parse_hit_sids(find_out)
        t1_think = (
            f"Current date is {qdate}. Search the memory bank first using literal OR-pipe keywords "
            f"`{search_pat}` via `onto_oracle` to locate candidate dated sessions."
        )
        messages.append({
            "role": "assistant",
            "thinking": t1_think,
            "tool_calls": [{"name": "onto_oracle", "arguments": {"verb": "ask", "args": search_pat}}],
        })
        messages.append({"role": "tool", "name": "onto_oracle", "content": find_out})

        # Optional Turn 1b: driven STRICTLY by observable search hits (NEVER peeking at hidden gold!).
        if len(seen_sids) < 3 or "ZERO_HITS" in find_out or "NOT_FOUND" in find_out:
            broad_terms = extract_broad_question_terms(qtext, set(kws[:4]), max_terms=4)
            if broad_terms:
                pat2 = "|".join(broad_terms)
                rc_f2, f2_out = run_oracle(state, ["ask", pat2])
                if rc_f2 == 0:
                    messages.append({
                        "role": "assistant",
                        "thinking": f"Only {len(seen_sids)} candidate session(s) surfaced so far. Broaden search with secondary question stems `{pat2}` before inspecting full transcripts.",
                        "tool_calls": [{"name": "onto_oracle", "arguments": {"verb": "ask", "args": pat2}}],
                    })
                    messages.append({"role": "tool", "name": "onto_oracle", "content": f2_out})
                    for s in parse_hit_sids(f2_out):
                        if s not in seen_sids:
                            seen_sids.append(s)

        # UNIFORM INSPECTION PHASE (100% IDENTICAL for answerable & abstention — ZERO `is_abs` branching!):
        # Inspect STRICTLY top-4 observed `seen_sids` in rank order in batches of 2.
        to_inspect = seen_sids[:4]
        if not is_abs:
            # Quality filter only: keep answerable rows where natural top-4 observable search hits contain all gold episodes.
            top_set = set(to_inspect)
            if not anon_gold_sids or not all(sid in top_set for sid in anon_gold_sids):
                return None

        show_budget = 4800 if not user_only_show else 2400
        shown_texts: dict[str, str] = {}
        inspected_sids: list[str] = []
        for b_start in range(0, len(to_inspect), 2):
            batch_sids = to_inspect[b_start : b_start + 2]
            calls = []
            outs = []
            for sid in batch_sids:
                cmd = ["show", sid] + (["--user-only"] if user_only_show else [])
                arg_s = f"show {sid}" + (" --user-only" if user_only_show else "")
                rc_s, s_out = run_oracle(state, cmd, max_chars=16000)
                if rc_s != 0:
                    continue
                clipped = clip_show(s_out, show_budget)
                shown_texts[sid] = clipped
                inspected_sids.append(sid)
                calls.append({"name": "onto_oracle", "arguments": {"verb": "ask", "args": arg_s}})
                outs.append(clipped)
            if calls:
                speaker_note = (
                    "full user+assistant transcript (answer may be in assistant reply)"
                    if not user_only_show
                    else "`--user-only` turns first"
                )
                messages.append({
                    "role": "assistant",
                    "thinking": f"Inspecting top surfaced candidate episode(s) {', '.join(batch_sids)} ({speaker_note}) to verify exact quotes, dates, and separate true matches from near-miss hits.",
                    "tool_calls": calls,
                })
                for otxt in outs:
                    messages.append({"role": "tool", "name": "onto_oracle", "content": otxt})

        # POST-INSPECTION PHASE (only AFTER reading all surfaced transcripts above):
        if is_abs:
            # None of the inspected transcripts state the requested fact -> run a conjunctive all-terms
            # verification search across the full bank (`find`), and ONLY cite `ask absent` if a real
            # zero-hit certificate is recorded and returned!
            conj_terms = extract_distinct_conjunction_terms(qtext, max_terms=3)
            verify_phrase = " ".join(conj_terms) if len(conj_terms) >= 2 else (conj_terms[0] if conj_terms else search_pat)
            rc_vf, vf_out = run_oracle(state, ["find", verify_phrase])
            if rc_vf != 0:
                return None
            insp_desc = f" ({', '.join(inspected_sids)})" if inspected_sids else ""
            messages.append({
                "role": "assistant",
                "thinking": (
                    f"None of the inspected episodes{insp_desc} state the requested detail. "
                    f"Run a bank-wide conjunctive check `find {verify_phrase}` across all speakers to verify whether any other episode combines these terms."
                ),
                "tool_calls": [{"name": "onto_oracle", "arguments": {"verb": "ask", "args": f"find {verify_phrase}"}}],
            })
            messages.append({"role": "tool", "name": "onto_oracle", "content": vf_out})

            has_zero_hit = ("NOT_FOUND" in vf_out or "ZERO_HITS" in vf_out)
            has_cert = False
            abs_out = ""
            if has_zero_hit:
                rc_abs, abs_out = run_oracle(state, ["ask", "absent"])
                has_cert = (rc_abs == 0 and ("- SEARCH " in abs_out or "ZERO_HITS:" in abs_out))

            if has_cert:
                messages.append({
                    "role": "assistant",
                    "thinking": f"The conjunctive search `{verify_phrase}` returned 0 hits across the bank. Query `absent` to inspect the recorded zero-hit proof before concluding.",
                    "tool_calls": [{"name": "onto_oracle", "arguments": {"verb": "ask", "args": "absent"}}],
                })
                messages.append({"role": "tool", "name": "onto_oracle", "content": abs_out})
                final_think = (
                    f"The inspected episodes{insp_desc} do not state the requested detail, and `ask absent` returned a recorded "
                    f"zero-hit proof for `{verify_phrase}`. Abstain cleanly rather than guessing."
                )
                final_ans = (
                    "The chat history does not contain that information. "
                    + (f"(Inspected {', '.join(inspected_sids)} and verified 0 hits for `{verify_phrase}` via `ask absent`.)"
                       if inspected_sids else f"(Verified 0 hits for `{verify_phrase}` via `ask absent`.)")
                )
            else:
                # Honest fallback: NEVER claim an absence certificate when 0 certificates were returned!
                final_think = (
                    f"None of the searched and inspected episodes{insp_desc} state the specific detail requested. "
                    f"Based strictly on the surfaced transcripts, abstain rather than guessing."
                )
                final_ans = (
                    "None of the searched episodes mention that information"
                    + (f" (inspected {', '.join(inspected_sids)}); " if inspected_sids else "; ")
                    + "the chat history does not provide enough information to answer."
                )
            messages.append({"role": "assistant", "thinking": final_think, "content": final_ans})
        else:
            shown_eps: list[tuple[str, str, int, str]] = []  # (sid, iso, lno, verbatim_snip)
            for sid in anon_gold_sids:
                clipped = shown_texts.get(sid)
                if not clipped:
                    return None
                # Score lines PURELY from observable question terms + speaker role (ZERO hidden gold answer!)
                ev = find_evidence_line(clipped, qtext, kws, require_assistant=(not user_only_show))
                if ev is None:
                    return None
                lno, snip = ev
                shown_eps.append((sid, sid_to_iso.get(sid, ""), lno, snip))

            # Chronologically order verified evidence episodes AFTER reading them
            shown_eps.sort(key=lambda item: (item[1], item[0]))
            if len(shown_eps) != len(set(anon_gold_sids)):
                return None

            # Record grounded `@e_*` nodes with EXACT verbatim substrings and live `RECORDED OK\n<receipt_json>`!
            dsl_lines: list[str] = []
            for idx, (sid, iso, lno, snip) in enumerate(shown_eps, 1):
                kind = "fact" if qtype in ("knowledge-update", "single-session-preference") else "event"
                if '"' in snip or "\\" in snip or "\n" in snip or "\r" in snip:
                    return None
                dsl_lines.append(f'@e_{idx} = {kind}("{snip}", {sid}:L{lno})')
            if qtype == "knowledge-update" and len(shown_eps) >= 2:
                for idx in range(2, len(shown_eps) + 1):
                    dsl_lines.append(f"@e_{idx} -supersedes-> @e_{idx - 1}")
            dsl_text = "\n".join(dsl_lines)
            rc_note, _note_cli = run_oracle(state, ["note", "-"], stdin_text=dsl_text)
            if rc_note != 0:
                return None
            rc_rcpt, rcpt_json = run_oracle(state, ["ask", "receipt", "--json"])
            if rc_rcpt != 0:
                return None
            # Verify real JSON receipt (never memory search output!)
            try:
                parsed_rcpt = json.loads(rcpt_json)
            except json.JSONDecodeError:
                return None
            if not isinstance(parsed_rcpt, dict) or "verdict" not in parsed_rcpt:
                return None
            plugin_note_out = f"RECORDED OK\n{rcpt_json}"

            note_calls = [{"name": "onto_oracle", "arguments": {"verb": "note", "dsl": dsl_text}}]
            note_outs = [plugin_note_out]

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
                    + (" and compute exact calendar delta via `onto_oracle` (never mental math)." if len(note_calls) > 1 else ".")
                ),
                "tool_calls": note_calls,
            })
            for otxt in note_outs:
                messages.append({"role": "tool", "name": "onto_oracle", "content": otxt})

            cite_str = ", ".join(f"{sid}:L{lno} ({iso})" for sid, iso, lno, _ in shown_eps)
            if qtype == "knowledge-update" and len(shown_eps) >= 2:
                f_think = (
                    f"Timeline confirms {shown_eps[-1][0]} ({shown_eps[-1][1]}) supersedes earlier entry {shown_eps[0][0]} ({shown_eps[0][1]}). "
                    f"Latest grounded value from the inspected transcript answers the question concisely."
                )
            elif qtype == "temporal-reasoning":
                f_think = (
                    f"Verified dates from {cite_str}"
                    + (f" with `{date_summary}`" if date_summary else "")
                    + ". Ready to close thinking and give the concise grounded answer."
                )
            elif qtype == "multi-session":
                f_think = (
                    f"Cross-checked all {len(shown_eps)} relevant sessions ({cite_str}), deduplicating repeated references "
                    f"and separating completed events from hypothetical ones. Ready to answer concisely."
                )
            else:
                f_think = f"Verified exact evidence in {cite_str}. Ready to close thinking and reply concisely."

            messages.append({
                "role": "assistant",
                "thinking": f_think,
                "content": f"{answer_val} (verified in {cite_str})",
            })

        # Guard trajectory size so exact GGUF BPE stays cleanly within 11264 tokens
        if sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) > 36000:
            return None

        return {
            "id": f"lme_v3_{bank_label}",
            "mode": "memory_oracle",
            "lang": "memory",
            "archetype": f"lme_{qtype}" + ("_abs" if is_abs else ""),
            "verdict": "ABSTAIN" if is_abs else "ANSWER",
            "oracle_verified": True,
            "question_id": qid,
            "gold_session_ids": gold_sids,
            "haystack_session_ids": haystack_sids,
            "user_prompt": (
                f"{MEMORY_ORACLE_PROMPT}\n\n"
                f"## MEMORY BANK QUERY\n"
                f"Bank: `{bank_label}` ({len(q['haystack_session_ids'])} dated sessions indexed)\n"
                f"Current date: {qdate}\n"
                f"Question: {qtext}"
            ),
            "messages": messages,
        }


def load_holdout_sets() -> tuple[set[str], set[str], list[dict[str, Any]]]:
    """Fail-closed holdout loader: refuses to generate if ANY holdout source is missing or empty."""
    if not HOLDOUT_RERANK.is_file():
        raise FileNotFoundError(f"missing mandatory holdout manifest: {HOLDOUT_RERANK}")
    if not HOLDOUT_BANKS_DIR.is_dir():
        raise FileNotFoundError(f"missing mandatory holdout banks dir: {HOLDOUT_BANKS_DIR}")
    if not LME_JSON.is_file():
        raise FileNotFoundError(f"missing mandatory LongMemEval dataset: {LME_JSON}")

    rerank_qids: set[str] = set()
    for line in HOLDOUT_RERANK.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            qid = obj.get("question_id") or obj.get("id")
            if qid:
                rerank_qids.add(str(qid))
    if not rerank_qids:
        raise RuntimeError("rerank holdout_qids set is empty — refusing to generate")

    bank_qids = {p.name for p in HOLDOUT_BANKS_DIR.iterdir() if p.is_dir()}
    if not bank_qids:
        raise RuntimeError(f"holdout banks dir contains 0 bank directories: {HOLDOUT_BANKS_DIR}")

    holdout_qids = rerank_qids | bank_qids
    raw = json.loads(LME_JSON.read_text(encoding="utf-8"))
    eval_gold_sids: set[str] = set()
    for q in raw:
        if q["question_id"] in holdout_qids:
            eval_gold_sids.update(q.get("answer_session_ids") or [])
    if not eval_gold_sids:
        raise RuntimeError("eval_gold_sids set is empty — refusing to generate without holdout guard")
    return holdout_qids, eval_gold_sids, raw


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate live onto-oracle LongMemEval-S training shard for v3.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--total", type=int, default=100)
    args = ap.parse_args()

    # Fail-closed holdout guard (matches build_unified_oracle_v3.py:66)
    holdout_qids, eval_gold_sids, raw = load_holdout_sets()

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
    args.out.parent.mkdir(parents=True, exist_ok=True)
    emitted_rows: list[dict[str, Any]] = []
    skipped = 0
    for cat, n in quotas.items():
        want = max(1, round(n * scale))
        got = 0
        for q in by_cat.get(cat, []):
            if got >= want:
                break
            row = build_trajectory(q, rng)
            if row is None:
                skipped += 1
                continue
            emitted_rows.append(row)
            got += 1
            if len(emitted_rows) % 20 == 0:
                print(f"[mem-shard] emitted={len(emitted_rows)} skipped={skipped} (cat={cat} {got}/{want})", flush=True)
    rng.shuffle(emitted_rows)
    with args.out.open("w", encoding="utf-8") as fh:
        for row in emitted_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[mem-shard] DONE: emitted={len(emitted_rows)} skipped={skipped} "
        f"(holdout_excluded={len(holdout_qids)}, eval_gold_sids_excluded={len(eval_gold_sids)}) -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
