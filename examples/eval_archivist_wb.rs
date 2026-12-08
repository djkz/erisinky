//! Iterative Whiteboard Archivist A/B over real GPU-attention `.zrk` memory banks!
//!
//! Compares two arms on the EXACT same bank, GPU attention scorer (`score_last`, sink=2, lambda=0,
//! budget=16384), zero-prefill KV paste (`paste_ranges`), and 128-token `<think>` warmup:
//!   - Arm A (`single_pass`):  1-round score(Q) -> paste 16K -> 128-tok think warmup -> answer.
//!   - Arm B (`wb_archivist`): Iterative Whiteboard loop:
//!       Round 1:   score(Q) -> paste top-16K unseen episodes -> 128-tok think -> extract direct facts to WHITEBOARD.
//!       Round 2..N: score(Q + WHITEBOARD) -> paste top-16K NEW unseen episodes -> append newly found facts to WHITEBOARD.
//!                  Stops automatically when a round extracts NONE (no new relevant facts) or reaches max_rounds.
//!       Final:     Clean compact session with ONLY (WHITEBOARD + Q) inside the 1,024-tok SWA window -> 128-tok think -> JOIN & ANSWER!
//!
//! Supports:
//!   --zrk-dir <dir>              Use pre-packed *_l1.zrk blocks (e.g. ~/.inkarus/zrk/... for 333K agy bank).
//!   --pack-slabs <dir> --tmp-zrk <dir>  Pack *.txt slabs at 1L into .zrk blocks on the fly (for LongMemEval 125K banks),
//!                                       run all arms on that bank, then clean up --tmp-zrk.
//!   --questions <path>           Record-separated file: id \0 question \x1e

use inkling::api::{bank_keys, BankKeys, BlockRef, Inkling, LoadCfg, Sampling, BANK_PAGE};
use inkling::kv_share::ZeroRopeKvCache;
use inkling::persona::{PersonaAdapter, PersonaHook, PersonaParts};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Instant;

const SYS_SINGLE_PASS: &str = "The memory recalled for a message holds past session episodes or chat sessions, each headed by its id and date. Answer the user's question directly and thoroughly from the recalled memory; \"I\" and \"my\" in chat history refer to the user. Give your best answer from what the memory says.";

const SYS_WB_EXTRACT: &str = "You are the Archivist updating a compact WHITEBOARD from newly mounted memory episodes.\n\
Output ONLY these two short sections (strictly concise, NO meta-commentary about what is missing or unrelated):\n\
FACTS:\n\
- [ep_id / date]: exact atomic fact, item, number, name, or quote that DIRECTLY helps answer the question\n\
(If NO mounted episode contains a new relevant fact, write ONLY: `FACTS: NONE`)\n\
SEARCH: 5-12 specific keywords, entity names, dates, or missing bridge terms to search unseen episodes next (or `SEARCH: DONE` if nothing else is needed).";

const SYS_WB_FINAL: &str = "You are the Archivist producing the final answer from the compact WHITEBOARD gathered across multiple memory recall rounds.\n\
Each bullet's `[ep_id / YYYY-MM-DDTHH:MM]` prefix is the AUTHORITATIVE ground-truth session timestamp — always trust that bracketed timestamp over any conflicting date guessed in prose.\n\
First write one concise JOIN line (deduplicate items, count explicitly 1, 2, 3..., sort events chronologically by the authoritative `[ep_id / timestamp]` dates, compute exact day deltas, or pick the LATEST updated value).\n\
Then write ANSWER: a direct, thorough final answer with all exact numbers, dates, names, and identifiers from the WHITEBOARD.";

#[derive(Clone, Debug)]
struct EpSpan {
    id: String,
    block: BlockRef,
    range: Range<usize>,
}

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn parse_episodes(ink: &Inkling, bank: &BankKeys) -> Vec<EpSpan> {
    let mut eps = Vec::new();
    for bi in 0..bank.len() {
        let b = BlockRef(bi);
        let toks = bank.tokens(b).expect("block tokens");
        // Decode token-by-token to locate line starts matching `=== <ep_id>`
        let mut starts: Vec<(usize, String)> = Vec::new();
        let mut at_line_start = true;
        let mut line_buf = String::new();
        let mut line_start_tok = 0usize;
        let mut scanning_hdr = false;
        for (ti, &t) in toks.iter().enumerate() {
            let s = ink.decode(&[t]);
            for ch in s.chars() {
                if ch == '\n' {
                    if scanning_hdr {
                        let trimmed = line_buf.trim();
                        if let Some(rest) = trimmed.strip_prefix("=== ") {
                            if let Some(ep_id) = rest.split_whitespace().next() {
                                if !ep_id.is_empty() && ep_id != "===" {
                                    starts.push((line_start_tok, ep_id.to_string()));
                                }
                            }
                        }
                    }
                    line_buf.clear();
                    at_line_start = true;
                    scanning_hdr = false;
                } else {
                    if at_line_start {
                        line_start_tok = ti;
                        at_line_start = false;
                        scanning_hdr = ch == '=';
                    }
                    if scanning_hdr && line_buf.len() < 256 {
                        line_buf.push(ch);
                    }
                }
            }
        }
        if starts.is_empty() {
            eps.push(EpSpan { id: format!("block_{bi}"), block: b, range: 0..toks.len() });
        } else {
            for k in 0..starts.len() {
                let st = starts[k].0;
                let en = if k + 1 < starts.len() { starts[k + 1].0 } else { toks.len() };
                if en > st {
                    eps.push(EpSpan { id: starts[k].1.clone(), block: b, range: st..en });
                }
            }
        }
    }
    eps
}

/// Exact `memory-attn` page->episode rollup (sink_pages=2 skipped, majority page ownership, max page score, λ=0).
fn rank_episodes(
    bank: &BankKeys,
    eps: &[EpSpan],
    page_scores: &[f32],
    sink_pages: usize,
    exclude: &HashSet<String>,
    budget_tokens: usize,
) -> Vec<(EpSpan, f32)> {
    // Group episodes by block for fast page ownership lookup
    let mut by_block: Vec<Vec<usize>> = vec![Vec::new(); bank.len()];
    for (ei, ep) in eps.iter().enumerate() {
        by_block[ep.block.0].push(ei);
    }

    let mut best_by_id: HashMap<String, (usize, f32)> = HashMap::new();
    for bi in 0..bank.len() {
        let b = BlockRef(bi);
        let p0 = bank.page0(b);
        let n_toks = bank.tokens(b).unwrap().len();
        let n_pages = n_toks.div_ceil(BANK_PAGE);
        let block_eps = &by_block[bi];
        for lp in sink_pages..n_pages {
            let gp = p0 + lp;
            if gp >= page_scores.len() {
                continue;
            }
            let sc = page_scores[gp];
            let pt0 = lp * BANK_PAGE;
            let pt1 = (pt0 + BANK_PAGE).min(n_toks);
            // Majority owner episode for this page
            let mut best_ei = None;
            let mut best_ov = 0usize;
            for &ei in block_eps {
                let r = &eps[ei].range;
                let ov = r.end.min(pt1).saturating_sub(r.start.max(pt0));
                if ov > best_ov {
                    best_ov = ov;
                    best_ei = Some(ei);
                }
            }
            if let Some(ei) = best_ei {
                let id = &eps[ei].id;
                if exclude.contains(id) {
                    continue;
                }
                match best_by_id.get_mut(id) {
                    Some((cur_ei, cur_sc)) => {
                        if sc > *cur_sc {
                            *cur_ei = ei;
                            *cur_sc = sc;
                        }
                    }
                    None => {
                        best_by_id.insert(id.clone(), (ei, sc));
                    }
                }
            }
        }
    }

    let mut ranked: Vec<(usize, f32)> = best_by_id.into_values().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut picked = Vec::new();
    let mut used = 0usize;
    for (ei, sc) in ranked {
        let ep = &eps[ei];
        let len = ep.range.len();
        if used + len > budget_tokens && !picked.is_empty() {
            continue;
        }
        if len > budget_tokens {
            continue;
        }
        used += len;
        picked.push((ep.clone(), sc));
    }
    picked
}

fn score_query(ink: &mut Inkling, empty_snap: &inkling::api::Snapshot, bank: &BankKeys, query_text: &str) -> Vec<f32> {
    ink.eng.set_persona_blend(0.0, 0.0, PersonaParts::All);
    ink.restore(empty_snap).expect("restore");
    ink.set_waves(0);
    let prefix = ink.encode("<|message_user|><|content_text|>", true);
    let _ = ink.prefill(&prefix).expect("prefill prefix");
    let q_toks = ink.encode(query_text, false);
    // Cap scoring query tokens cleanly if huge
    let q_slice = if q_toks.len() > 1024 { &q_toks[..1024] } else { &q_toks[..] };
    ink.capture_next(q_slice.len()).expect("capture_next");
    let _ = ink.prefill(q_slice).expect("prefill query");
    ink.score_last(q_slice.len(), bank).expect("score_last")
}

/// Generate with exact 128-token `<think>` warmup (matching `inkarus` `think = "cap:128"`):
/// lets the model think up to `think_cap` tokens, then closes thinking cleanly and generates the answer!
fn gen_with_think_cap(
    ink: &mut Inkling,
    anchor: u32,
    think_cap: usize,
    max_ans: usize,
    s: &Sampling,
) -> (String, String, usize, usize, f64) {
    let eos = ink.eos();
    let think_id = ink.special("<|content_thinking|>").unwrap_or(0);
    let text_id = ink.special("<|content_text|>").unwrap_or(0);
    let end_msg = ink.special("<|end_message|>").unwrap_or(0);

    let mut in_think = false;
    let mut saw_text = false;
    let mut think_toks = 0usize;
    let mut hit_cap = false;

    let g1 = ink
        .generate(anchor, think_cap + max_ans + 32, s, &mut |t| {
            if t == eos {
                return false;
            }
            if t == think_id {
                in_think = true;
                return true;
            }
            if t == text_id {
                in_think = false;
                saw_text = true;
                return true;
            }
            if t == end_msg && in_think {
                in_think = false;
                return true;
            }
            if in_think {
                think_toks += 1;
                if think_toks >= think_cap {
                    hit_cap = true;
                    return false;
                }
            }
            true
        })
        .expect("generate phase1");

    let mut total_ms = g1.wall_ms + g1.prefill_ms;
    let full1 = ink.decode(&g1.toks);
    let think_str = if let Some(after) = full1.split("<|content_thinking|>").nth(1) {
        after.split("<|end_message|>").next().unwrap_or("").trim().to_string()
    } else {
        String::new()
    };
    let ans_toks_n: usize;
    let answer = if hit_cap && !saw_text {
        // Close thinking cleanly and open <|content_text|>
        let close = ink.encode("\n<|end_message|><|message_model|><|content_text|>", true);
        // Feed pending token if any
        if let Some(pt) = g1.pending {
            let mut v = vec![pt];
            v.extend_from_slice(&close);
            let fed = ink.prefill(&v).expect("prefill close");
            total_ms += fed.ms;
            let a2 = ink.first_token(&fed, s);
            let g2 = ink.generate(a2, max_ans, s, &mut |t| t != eos && t != end_msg).expect("generate phase2");
            total_ms += g2.wall_ms + g2.prefill_ms;
            ans_toks_n = g2.toks.len();
            let raw = ink.decode(&g2.toks);
            raw.split("<|end_message|>").next().unwrap_or(&raw).split("<|content_model_end_sampling|>").next().unwrap_or(&raw).trim().to_string()
        } else {
            let fed = ink.prefill(&close).expect("prefill close");
            total_ms += fed.ms;
            let a2 = ink.first_token(&fed, s);
            let g2 = ink.generate(a2, max_ans, s, &mut |t| t != eos && t != end_msg).expect("generate phase2");
            total_ms += g2.wall_ms + g2.prefill_ms;
            ans_toks_n = g2.toks.len();
            let raw = ink.decode(&g2.toks);
            raw.split("<|end_message|>").next().unwrap_or(&raw).split("<|content_model_end_sampling|>").next().unwrap_or(&raw).trim().to_string()
        }
    } else {
        let tail = if let Some(idx) = full1.rfind("<|content_text|>") {
            &full1[idx + "<|content_text|>".len()..]
        } else {
            &full1
        };
        ans_toks_n = g1.toks.len().saturating_sub(think_toks);
        tail.split("<|end_message|>").next().unwrap_or(tail).split("<|content_model_end_sampling|>").next().unwrap_or(tail).trim().to_string()
    };
    (think_str, answer, think_toks, ans_toks_n, total_ms)
}

fn run_mounted_turn(
    ink: &mut Inkling,
    empty_snap: &inkling::api::Snapshot,
    bank: &BankKeys,
    mounted: &[(EpSpan, f32)],
    sys: &str,
    user: &str,
    effort: &str,
    think_cap: usize,
    max_ans: usize,
    s: &Sampling,
    seed: u64,
    use_adapter: bool,
) -> (String, String, usize, usize, f64, f64) {
    ink.restore(empty_snap).expect("restore");
    ink.set_waves(0);
    ink.reseed(seed);

    // Deployment-matched lora_start:
    // - When mounted episodes are present, `head` + pasted base KV stay under Base weights (`strength=0.0`),
    //   then the Archivist adapter activates (`strength=1.0`) for the seam, user query, `<think>`, and answer.
    // - When `mounted` is empty (wb_final compact synthesis), `lora_start=0` so adapter is active from token 0.
    let head_strength = if use_adapter && mounted.is_empty() { 1.0 } else { 0.0 };
    ink.eng.set_persona_blend(0.0, head_strength, PersonaParts::All);

    let head = if mounted.is_empty() {
        format!(
            "<|message_system|><|content_text|>{sys}<|end_message|><|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
        )
    } else {
        format!(
            "<|message_system|><|content_text|>{sys}<|end_message|><|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|><|message_system|><|content_text|>Recalled memory episodes:\n"
        )
    };
    let head_toks = ink.encode(&head, true);
    let _ = ink.prefill(&head_toks).expect("prefill head");

    let mut paste_ms = 0.0f64;
    if !mounted.is_empty() {
        let ranges: Vec<(BlockRef, Range<usize>)> = mounted.iter().map(|(e, _)| (e.block, e.range.clone())).collect();
        let pasted = ink.paste_ranges(bank, &ranges).expect("paste_ranges");
        paste_ms = pasted.ms;
    }

    // Activate Archivist adapter for query + `<think>` + answer generation!
    let gen_strength = if use_adapter { 1.0 } else { 0.0 };
    ink.eng.set_persona_blend(0.0, gen_strength, PersonaParts::All);

    let tail = if mounted.is_empty() {
        format!("<|message_user|><|content_text|>{user}<|end_message|>")
    } else {
        format!("\n<|end_message|><|message_user|><|content_text|>{user}<|end_message|>")
    };
    let tail_toks = ink.encode(&tail, true);
    let fed = ink.prefill(&tail_toks).expect("prefill tail");
    let anchor = ink.first_token(&fed, s);

    let (think, ans, th_t, ans_t, gen_ms) = gen_with_think_cap(ink, anchor, think_cap, max_ans, s);
    ink.eng.set_persona_blend(0.0, 0.0, PersonaParts::All);
    (think, ans, th_t, ans_t, paste_ms + fed.ms, gen_ms)
}

fn parse_extract(extracted: &str) -> (Vec<String>, String, bool) {
    let mut facts = Vec::new();
    let mut search = String::new();
    let mut done = false;
    for line in extracted.lines() {
        let t = line.trim();
        let up = t.to_uppercase();
        if let Some(rest) = up.strip_prefix("SEARCH:") {
            let orig = t[7..].trim();
            if rest.trim().starts_with("DONE") || rest.trim().starts_with("NONE") {
                done = true;
            } else if !orig.is_empty() {
                search = orig.to_string();
            }
            continue;
        }
        if (t.starts_with("- ") || t.starts_with("* ")) && !up.contains("NONE") && !up.contains("NO NEW") && !up.contains("NOT GIVEN") && !up.contains("NOT FOUND") {
            facts.push(t.to_string());
        }
    }
    let no_facts = facts.is_empty();
    (facts, search, done || no_facts)
}

/// Mechanical Provenance Date-Stamper: fixes NoPE cross-episode date bleed (<0.1ms CPU).
/// Matches each extracted bullet's content words against ONLY the episodes mounted in the current round,
/// and stamps the winning episode's exact ground-truth `[ep_id / timestamp]` from its header line!
fn stamp_provenance(ink: &Inkling, bank: &BankKeys, mounted: &[(EpSpan, f32)], bullets: &[String]) -> String {
    if bullets.is_empty() {
        return String::new();
    }
    // Decode each mounted episode once & extract its exact ground-truth header timestamp
    let mut ep_docs: Vec<(String, String, String)> = Vec::with_capacity(mounted.len());
    for (ep, _) in mounted {
        let toks = bank.tokens(ep.block).expect("block tokens");
        let txt = ink.decode(&toks[ep.range.clone()]);
        let first_line = txt.lines().next().unwrap_or("");
        // Parse `=== <ep_id> (<timestamp>) ===`
        let stamp = if let (Some(lp), Some(rp)) = (first_line.find('('), first_line.find(')')) {
            if rp > lp + 1 {
                format!("{} / {}", ep.id, &first_line[lp + 1..rp])
            } else {
                ep.id.clone()
            }
        } else {
            ep.id.clone()
        };
        ep_docs.push((ep.id.clone(), stamp, txt.to_lowercase()));
    }

    let stop: HashSet<&str> = [
        "user", "assistant", "that", "this", "with", "from", "have", "been", "were", "they", "their",
        "about", "would", "could", "should", "there", "where", "which", "when", "what", "into", "just",
        "said", "mentions", "mentioned", "stated", "says", "asked", "told", "today", "recent", "recently",
        "also", "some", "more", "than", "then", "them", "very", "will", "your", "been", "after", "before",
    ]
    .into_iter()
    .collect();

    let mut out = Vec::with_capacity(bullets.len());
    for b in bullets {
        // Strip leading `- ` and any model-emitted `[...]:` prefix so we match purely on the fact body
        let body0 = b.trim_start_matches(['-', '*', ' ']).trim();
        let body = if body0.starts_with('[') {
            if let Some(cb) = body0.find("]:") {
                body0[cb + 2..].trim()
            } else if let Some(cb) = body0.find(']') {
                body0[cb + 1..].trim_start_matches([':', ' ']).trim()
            } else {
                body0
            }
        } else {
            body0
        };

        // Collect informative tokens (>=4 chars, non-stopword, excluding date/time tokens so a bled date doesn't bias!)
        let words: Vec<String> = body
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '\'')
            .filter(|w| w.len() >= 4 && !stop.contains(*w) && !w.starts_with("202") && !w.chars().all(|c| c.is_ascii_digit()))
            .map(|w| w.to_string())
            .collect();

        // Also check any quoted phrases inside the bullet (very high-precision anchor!)
        let mut quotes: Vec<String> = Vec::new();
        let mut in_q = false;
        let mut cur_q = String::new();
        for ch in body.chars() {
            if ch == '"' || ch == '“' || ch == '”' {
                if in_q && cur_q.len() >= 10 {
                    quotes.push(cur_q.to_lowercase());
                }
                cur_q.clear();
                in_q = !in_q;
            } else if in_q {
                cur_q.push(ch);
            }
        }

        let mut best_idx: Option<usize> = None;
        let mut best_score: usize = 0;
        let mut best_word_hits: usize = 0;
        let mut best_quote_hit = false;
        for (idx, (_eid, _stamp, low_txt)) in ep_docs.iter().enumerate() {
            let mut q_hit = false;
            for q in &quotes {
                if low_txt.contains(q.as_str()) {
                    q_hit = true;
                }
            }
            let mut w_hits = 0usize;
            for w in &words {
                if low_txt.contains(w.as_str()) {
                    w_hits += 1;
                }
            }
            let sc = (if q_hit { 10 } else { 0 }) + w_hits;
            if sc > best_score {
                best_score = sc;
                best_idx = Some(idx);
                best_word_hits = w_hits;
                best_quote_hit = q_hit;
            }
        }

        // Strict provenance guard: require either a verbatim quote match OR >=45% content-word overlap (>=3 words)
        // against the CURRENT round's newly mounted episodes. Prevents phantom-stamping re-copied prior-WB bullets
        // onto unrelated Round 2/3/4 distractors!
        let min_needed = ((words.len() * 45) / 100).max(3);
        let grounded = best_quote_hit || (best_word_hits >= min_needed && !words.is_empty());
        if let Some(bi) = best_idx {
            if grounded {
                // Scrub any bled YYYY-MM-DD or YYYY/MM/DD date inside `body` that does NOT appear verbatim in the winning episode!
                let ep_low = &ep_docs[bi].2;
                let mut clean_body = body.to_string();
                let bytes = clean_body.as_bytes();
                let mut bad_dates: Vec<String> = Vec::new();
                if bytes.len() >= 10 {
                    for p in 0..=bytes.len() - 10 {
                        if bytes[p] == b'2' && bytes[p + 1] == b'0' && bytes[p + 2].is_ascii_digit() && bytes[p + 3].is_ascii_digit()
                            && (bytes[p + 4] == b'-' || bytes[p + 4] == b'/')
                            && bytes[p + 5].is_ascii_digit() && bytes[p + 6].is_ascii_digit()
                            && bytes[p + 7] == bytes[p + 4]
                            && bytes[p + 8].is_ascii_digit() && bytes[p + 9].is_ascii_digit()
                        {
                            let d = &clean_body[p..p + 10];
                            let d_alt = if d.contains('-') { d.replace('-', "/") } else { d.replace('/', "-") };
                            if !ep_low.contains(&d.to_lowercase()) && !ep_low.contains(&d_alt.to_lowercase()) {
                                bad_dates.push(d.to_string());
                            }
                        }
                    }
                }
                for bd in bad_dates {
                    clean_body = clean_body.replace(&bd, "[session-date]");
                }
                out.push(format!("- [{}]: {}", ep_docs[bi].1, clean_body));
                continue;
            }
        }
        // If ungrounded in current round's newly mounted episodes (e.g. model re-copied a prior WB bullet), drop it!
    }
    out.join("\n")
}

fn collect_zrk_paths(dir: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "zrk"))
        .collect();
    paths.sort();
    paths
}

fn pack_slabs_to_dir(ink: &mut Inkling, empty_snap: &inkling::api::Snapshot, slabs_dir: &Path, tmp_zrk: &Path) -> Vec<PathBuf> {
    ink.eng.set_persona_blend(0.0, 0.0, PersonaParts::All);
    let _ = std::fs::remove_dir_all(tmp_zrk);
    std::fs::create_dir_all(tmp_zrk).expect("mkdir tmp_zrk");
    ink.set_kv_cache(ZeroRopeKvCache::with_disk_dir(128 << 20, tmp_zrk));
    let mut txt_files: Vec<PathBuf> = std::fs::read_dir(slabs_dir)
        .unwrap_or_else(|e| panic!("read_dir {}: {e}", slabs_dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "txt"))
        .collect();
    txt_files.sort();
    for tf in &txt_files {
        let text = std::fs::read_to_string(tf).expect("read slab");
        let mut toks = ink.encode(&text, false);
        toks.push(ink.eos()); // sentinel last token so body = all slab tokens get cached
        ink.restore(empty_snap).expect("restore for pack");
        let _ = ink.prefill_cached(&toks, 1).expect("prefill_cached 1L");
    }
    collect_zrk_paths(tmp_zrk)
}

#[allow(clippy::too_many_arguments)]
fn eval_one_question(
    ink: &mut Inkling,
    empty_snap: &inkling::api::Snapshot,
    bank: &BankKeys,
    eps: &[EpSpan],
    qi: usize,
    total_q: usize,
    qid: &str,
    qdate: &str,
    question: &str,
    arms: &str,
    budget: usize,
    effort: &str,
    think_cap: usize,
    max_rounds: usize,
    use_stamper: bool,
    sampling: &Sampling,
    seed: u64,
    use_adapter: bool,
    adapter_label: &str,
    out_f: &mut BufWriter<File>,
) {
    let prompt_q = if qdate.is_empty() {
        question.to_string()
    } else {
        format!("Current date: {qdate}\n{question}")
    };

    // ---- ARM A: Single-Pass 16K ----
    if arms == "both" || arms == "single" {
        let t0 = Instant::now();
        let scores = score_query(ink, empty_snap, bank, question);
        let picked = rank_episodes(bank, eps, &scores, 2, &HashSet::new(), budget);
        let picked_ids: Vec<String> = picked.iter().map(|(e, _)| e.id.clone()).collect();
        let (think_s, ans, th_t, ans_t, paste_ms, gen_ms) = run_mounted_turn(
            ink, empty_snap, bank, &picked, SYS_SINGLE_PASS, &prompt_q, effort, think_cap, 1024, sampling, seed, use_adapter,
        );
        let wall_s = t0.elapsed().as_secs_f64();
        writeln!(
            out_f,
            "{{\"arm\":\"single_pass\",\"adapter\":{},\"seed\":{},\"id\":{},\"rounds\":1,\"mounted\":{},\"think_toks\":{},\"ans_toks\":{},\"paste_ms\":{:.1},\"gen_ms\":{:.1},\"wall_s\":{:.2},\"debug_thread\":{},\"whiteboard\":\"\",\"answer\":{}}}",
            json_esc(adapter_label),
            seed,
            json_esc(qid),
            json_esc(&picked_ids.join(" ")),
            th_t,
            ans_t,
            paste_ms,
            gen_ms,
            wall_s,
            json_esc(&think_s),
            json_esc(&ans),
        ).unwrap();
        out_f.flush().unwrap();
        eprintln!(
            "[{:2}/{:2}] {:14} s={:<3} | single_pass  | eps={:2} | th={:3} ans={:4} | {:.1}s",
            qi + 1, total_q, qid, seed, picked_ids.len(), th_t, ans_t, wall_s
        );
    }

    // ---- ARM B: Iterative Whiteboard Archivist ----
    if arms == "both" || arms == "wb" {
        let t0 = Instant::now();
        let mut seen: HashSet<String> = HashSet::new();
        let mut all_mounted: Vec<String> = Vec::new();
        let mut whiteboard = String::new();
        let mut next_search = String::new();
        let mut rounds_done = 0usize;
        let mut total_th = 0usize;
        let mut total_ans = 0usize;
        let mut total_paste = 0.0f64;
        let mut total_gen = 0.0f64;
        let mut empty_streak = 0usize;

        let mut debug_thread = String::new();
        for r in 1..=max_rounds {
            let q_score = if r == 1 || next_search.is_empty() {
                question.to_string()
            } else {
                format!("{question}\n{next_search}")
            };
            let scores = score_query(ink, empty_snap, bank, &q_score);
            let picked = rank_episodes(bank, eps, &scores, 2, &seen, budget);
            if picked.is_empty() {
                break;
            }
            for (e, _) in &picked {
                seen.insert(e.id.clone());
                all_mounted.push(e.id.clone());
            }
            rounds_done = r;

            let user_prompt = if whiteboard.is_empty() {
                format!("QUESTION:\n{prompt_q}\n\nWHITEBOARD SO FAR:\n(empty)\n\nExtract direct relevant facts and a crisp SEARCH line.")
            } else {
                format!("QUESTION:\n{prompt_q}\n\nWHITEBOARD SO FAR:\n{whiteboard}\n\nExtract ONLY newly discovered relevant facts (or `FACTS: NONE`) and a crisp SEARCH line (or `SEARCH: DONE`).")
            };
            let (r_think, ext, th_t, ans_t, p_ms, g_ms) = run_mounted_turn(
                ink, empty_snap, bank, &picked, SYS_WB_EXTRACT, &user_prompt, effort, think_cap, 220, sampling, seed + r as u64, use_adapter,
            );
            debug_thread.push_str(&format!("[r{r} think] {r_think}\n[r{r} out] {ext}\n"));
            total_th += th_t;
            total_ans += ans_t;
            total_paste += p_ms;
            total_gen += g_ms;

            let (raw_bullets, srch, stop_sig) = parse_extract(&ext);
            let new_facts = if use_stamper {
                stamp_provenance(ink, bank, &picked, &raw_bullets)
            } else {
                raw_bullets.join("\n")
            };
            if !srch.is_empty() {
                next_search = srch;
            }
            if !new_facts.is_empty() {
                empty_streak = 0;
                if !whiteboard.is_empty() {
                    whiteboard.push('\n');
                }
                whiteboard.push_str(&new_facts);
            } else {
                empty_streak += 1;
            }
            eprintln!(
                "    [wb r={r}] {qid} mounted={} -> {} | srch='{}' ({ans_t}t, {:.1}s)",
                picked.len(),
                if new_facts.is_empty() { "NONE" } else { "ADDED_FACTS" },
                &next_search.chars().take(50).collect::<String>(),
                (p_ms + g_ms) / 1000.0
            );
            if (stop_sig && r >= 2 && !whiteboard.is_empty()) || empty_streak >= 2 {
                break;
            }
        }

        let final_user = format!(
            "WHITEBOARD FACTS:\n{}\n\nQUESTION:\n{}",
            if whiteboard.is_empty() { "(no facts found)" } else { &whiteboard },
            prompt_q
        );
        let (f_think, final_ans, th_t, ans_t, p_ms, g_ms) = run_mounted_turn(
            ink, empty_snap, bank, &[], SYS_WB_FINAL, &final_user, effort, think_cap, 1024, sampling, seed + 99, use_adapter,
        );
        debug_thread.push_str(&format!("[final think] {f_think}\n"));
        total_th += th_t;
        total_ans += ans_t;
        total_paste += p_ms;
        total_gen += g_ms;
        let wall_s = t0.elapsed().as_secs_f64();

        writeln!(
            out_f,
            "{{\"arm\":\"wb_archivist\",\"adapter\":{},\"seed\":{},\"id\":{},\"rounds\":{},\"mounted\":{},\"think_toks\":{},\"ans_toks\":{},\"paste_ms\":{:.1},\"gen_ms\":{:.1},\"wall_s\":{:.2},\"debug_thread\":{},\"whiteboard\":{},\"answer\":{}}}",
            json_esc(adapter_label),
            seed,
            json_esc(qid),
            rounds_done,
            json_esc(&all_mounted.join(" ")),
            total_th,
            total_ans,
            total_paste,
            total_gen,
            wall_s,
            json_esc(&debug_thread),
            json_esc(&whiteboard),
            json_esc(&final_ans),
        ).unwrap();
        out_f.flush().unwrap();
        eprintln!(
            "[{:2}/{:2}] {:14} s={:<3} | wb_archivist | rnd={} eps={:2} | th={:3} ans={:4} | {:.1}s",
            qi + 1, total_q, qid, seed, rounds_done, all_mounted.len(), total_th, total_ans, wall_s
        );
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut model = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf".to_string();
    let mut dspark = "/Users/tima/erisinky-wt/exp-lab/lab/results/varloop-mtp-scale300-best-acc.safetensors".to_string();
    let mut policy = "4L+ws5p+dspark+loopcd:0.25".to_string();
    let mut adapter = String::new();
    let mut zrk_dir = String::new();
    let mut pack_slabs = String::new();
    let mut tmp_zrk = String::new();
    let mut questions_path = String::new();
    let mut batch_path = String::new();
    let mut out_path = String::new();
    let mut ctx: usize = 32768;
    let mut budget: usize = 16384;
    let mut effort = "0.9".to_string();
    let mut think_cap: usize = 512;
    let mut max_rounds: usize = 4;
    let mut seed_list: Vec<u64> = vec![42];
    let mut temp: f32 = 0.6;
    let mut arms = "both".to_string(); // both | single | wb
    let mut ephemeral_zrk = false;
    let mut also_base = false;
    let mut use_stamper = true;

    while let Some(a) = args.next() {
        let mut v = || args.next().expect("missing flag val");
        match a.as_str() {
            "-m" | "--model" => model = v(),
            "--dspark" => dspark = v(),
            "--policy" => policy = v(),
            "--adapter" => adapter = v(),
            "--zrk-dir" => zrk_dir = v(),
            "--pack-slabs" => pack_slabs = v(),
            "--tmp-zrk" => tmp_zrk = v(),
            "--questions" => questions_path = v(),
            "--batch" => batch_path = v(),
            "--out" => out_path = v(),
            "-c" | "--ctx" => ctx = v().parse().expect("ctx"),
            "--budget" => budget = v().parse().expect("budget"),
            "--effort" => effort = v(),
            "--think-cap" => think_cap = v().parse().expect("think-cap"),
            "--max-rounds" => max_rounds = v().parse().expect("max-rounds"),
            "--seed" => seed_list = vec![v().parse().expect("seed")],
            "--seeds" => seed_list = v().split(',').map(|s| s.trim().parse().expect("seed")).collect(),
            "--temp" => temp = v().parse().expect("temp"),
            "--arms" => arms = v(),
            "--ephemeral-zrk" => ephemeral_zrk = true,
            "--also-base" => also_base = true,
            "--no-stamp" => use_stamper = false,
            other => panic!("unknown arg: {other}"),
        }
    }
    let seeds = seed_list;
    assert!(!out_path.is_empty(), "need --out");
    assert!(!batch_path.is_empty() || !questions_path.is_empty(), "need --batch or --questions");

    let cfg = LoadCfg { model, dspark: Some(dspark), ctx, policy };
    let use_adapter = !adapter.is_empty();
    let adapter_label = if use_adapter {
        Path::new(&adapter).file_name().and_then(|s| s.to_str()).unwrap_or(&adapter).to_string()
    } else {
        "base".to_string()
    };
    eprintln!(
        "[eval_archivist_wb] loading model + dspark (ctx={ctx}, adapter={adapter_label}, seeds={seeds:?}, budget={budget}, think_cap={think_cap}, max_rounds={max_rounds})..."
    );
    let (mut ink, _) = Inkling::load(&cfg).expect("Inkling::load");
    ink.set_spec_k(0);
    if use_adapter {
        let ad0 = PersonaAdapter::load(&ink.eng, &adapter).expect("PersonaAdapter::load");
        let ad1 = PersonaAdapter::empty(&ink.eng, "empty");
        let hook = PersonaHook::new(&ink.eng, ad0, ad1);
        ink.eng.attach_persona(hook);
        ink.eng.set_persona_blend(0.0, 0.0, PersonaParts::All);
        eprintln!("[eval_archivist_wb] attached .ilora adapter: {adapter}");
    }
    let empty_snap = ink.snapshot();
    let sampling = Sampling { temp, top_p: 0.95, top_k: 64 };
    let mut out_f = BufWriter::new(File::create(&out_path).expect("create out"));

    if !batch_path.is_empty() {
        // Record-separated: qid \0 qdate \0 question \0 slabs_dir \0 zrk_cache_dir \x1e
        let raw_b = std::fs::read_to_string(&batch_path).expect("read batch");
        let mut items: Vec<(String, String, String, String, String)> = Vec::new();
        for rec in raw_b.split('\x1e') {
            if rec.is_empty() { continue; }
            let p: Vec<&str> = rec.split('\0').collect();
            assert_eq!(p.len(), 5, "expected qid\\0qdate\\0question\\0slabs_dir\\0zrk_cache_dir");
            items.push((p[0].to_string(), p[1].to_string(), p[2].to_string(), p[3].to_string(), p[4].to_string()));
        }
        eprintln!("[eval_archivist_wb] batch mode: {} banks", items.len());
        for (bi, (qid, qdate, question, slabs_dir, zrk_cache)) in items.iter().enumerate() {
            let zpath = Path::new(zrk_cache);
            let existing = if zpath.is_dir() { collect_zrk_paths(zpath) } else { Vec::new() };
            let t_bank = Instant::now();
            let zrk_paths = if !existing.is_empty() {
                existing
            } else {
                eprintln!("[{:2}/{:2}] packing 1L .zrk for {} -> {}...", bi + 1, items.len(), qid, zrk_cache);
                pack_slabs_to_dir(&mut ink, &empty_snap, Path::new(slabs_dir), zpath)
            };
            let bank = bank_keys(&zrk_paths).expect("bank_keys");
            let eps = parse_episodes(&ink, &bank);
            let total_toks: usize = bank.block_lens().iter().sum();
            eprintln!(
                "[{:2}/{:2}] {:14} bank ready ({} slabs, {} tok, {} eps, {:.1}s)",
                bi + 1, items.len(), qid, bank.len(), total_toks, eps.len(), t_bank.elapsed().as_secs_f64()
            );
            for &seed in &seeds {
                if also_base && use_adapter {
                    eval_one_question(
                        &mut ink, &empty_snap, &bank, &eps, bi, items.len(), qid, qdate, question,
                        &arms, budget, &effort, think_cap, max_rounds, use_stamper, &sampling, seed, false, "base", &mut out_f,
                    );
                }
                eval_one_question(
                    &mut ink, &empty_snap, &bank, &eps, bi, items.len(), qid, qdate, question,
                    &arms, budget, &effort, think_cap, max_rounds, use_stamper, &sampling, seed, use_adapter, &adapter_label, &mut out_f,
                );
            }
            drop(bank);
            if ephemeral_zrk {
                let _ = std::fs::remove_dir_all(zpath);
            }
        }
    } else {
        let raw_q = std::fs::read_to_string(&questions_path).expect("read questions");
        let mut qs: Vec<(String, String)> = Vec::new();
        for rec in raw_q.split('\x1e') {
            if rec.is_empty() { continue; }
            let p: Vec<&str> = rec.split('\0').collect();
            assert_eq!(p.len(), 2, "expected id\\0question");
            qs.push((p[0].to_string(), p[1].to_string()));
        }
        let t_bank = Instant::now();
        let zrk_paths = if !zrk_dir.is_empty() {
            collect_zrk_paths(Path::new(&zrk_dir))
        } else {
            assert!(!pack_slabs.is_empty() && !tmp_zrk.is_empty(), "need --zrk-dir or --pack-slabs + --tmp-zrk");
            pack_slabs_to_dir(&mut ink, &empty_snap, Path::new(&pack_slabs), Path::new(&tmp_zrk))
        };
        let bank = bank_keys(&zrk_paths).expect("bank_keys");
        let eps = parse_episodes(&ink, &bank);
        let total_bank_toks: usize = bank.block_lens().iter().sum();
        eprintln!(
            "[eval_archivist_wb] bank mapped: {} slabs, {} tokens, {} episodes in {:.1} ms",
            bank.len(), total_bank_toks, eps.len(), t_bank.elapsed().as_secs_f64() * 1e3
        );
        for &seed in &seeds {
            for (qi, (qid, question)) in qs.iter().enumerate() {
                eval_one_question(
                    &mut ink, &empty_snap, &bank, &eps, qi, qs.len(), qid, "", question,
                    &arms, budget, &effort, think_cap, max_rounds, use_stamper, &sampling, seed, use_adapter, &adapter_label, &mut out_f,
                );
            }
        }
        if !tmp_zrk.is_empty() {
            let _ = std::fs::remove_dir_all(&tmp_zrk);
        }
    }
    eprintln!("[eval_archivist_wb] done -> {out_path}");
}
