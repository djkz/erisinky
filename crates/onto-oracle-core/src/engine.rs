//! `onto-oracle` v0.8 — Language-Agnostic Semantic-Ontology Graph, LSP Ingestion, Vault CRUD & Inline Thought-DSL.
//! Unifies Memory (grounded provenance, calendar math, superseding updates, abstention),
//! Multi-File SWE (universal `ingest-graph` for LSP/TS-7.1/gopls/clangd/pyright, 3-line context-hashed
//! drift/staleness + ambiguous-relocation guard, `assumption` gate, shared multi-node proofs + `reprove` + RED->GREEN,
//! pure-Rust diff-line boundary mutator + `mutate waive`, P2P test-retention & import-diff audit, token-budgeted
//! `query focus`, vault CRUD (`status`/`rm`/`unlink`/`reanchor`/`reset`), inline `dsl` executor, Obsidian export).

use crate::calendar::{resolve_relative, Date};
use crate::store::{Anchor, Edge, Node, OntologyGraph, SearchLog, VaultLock};
use crate::{FsSourceView, SourceView};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn read_anchor_slice_with_source(a: &Anchor, source: Option<&dyn SourceView>) -> Option<(String, usize)> {
    if let Some(view) = source {
        // Never fall back to host disk when an explicit SourceView is provided.
        return view.read_anchor_slice(a).ok();
    }
    read_anchor_slice(&a.path).ok()
}

fn read_anchor_text(a: &Anchor, source: Option<&dyn SourceView>) -> Option<String> {
    read_anchor_slice_with_source(a, source).map(|(txt, _)| txt)
}

fn usage() {
    eprintln!(
        "onto-oracle v0.12.2 — Dual-Profile Semantic-Ontology & Honest Proof Engine\n\n\
PROFILES:\n\
  onto-oracle [--state|-s <file>] <cmd> ...            Simple Coding & Memory (lean 4-verb: init/ask/note/check)\n\
  onto-oracle --research [--state|-s <file>] <cmd> ... Advanced Research (or `onto-research`: hardware/kernel axioms, candidates, theorems, refute, dead-kernel surfacing, idle-GPU guard)\n\n\
LEAN 4-VERB API (default Coding & Memory profile):\n\
  init [--root] <path>             Auto-detect repo / memory bank (`v1/slabs`) / single file; snapshot baseline P2P tests, imports & sync sites; bubble orientation card\n\
  ask <query_or_target> [--budget N] [--word] [--case]\n\
                                   Auto-route: file/symbol -> <600t worker packet + blast; memory -> `--user-only` search; `status` / `plan` / `assumptions` / `diff` / `checklist` / `locks` / `unused` / `research`\n\
  note <dsl_or_stdin>              Record grounded facts/constraints/assumptions/bugs/edits/edges (Research: axiom/candidate/theorem) via inline DSL\n\
  check --falsify [--json]         Run isolated negative controls (no workspace verdict)\n\
  check [--cmd \"<shell>\"] [--id <name>] [--expect-red] [--refute <node>] [--idle-gpu] [--mutate <file>] [--reprove] [--repo <dir>]\n\
                                   Run/re-run proofs, refute dead candidates, or run boundary mutator; auto-rescan disk and print Verification Receipt\n\n\
ADVANCED / PLUMBING COMMANDS:\n\
  status                           1-line vault dashboard (anchors, working, open, stale, assumptions, mutants, proofs)\n\
  ingest-graph <path_or_->         Ingest compiler/LSP graph (TS 7.1, gopls, clangd, pyright, generic LSP) via TSV\n\
  ingest-bank <dir>                Parse `=== <ep_id> (<date>) ===` episodes into verified anchors\n\
  ingest-file <path> [id]          Anchor a single text/problem/source file directly\n\
  ingest-code <dir_or_file>        Fallback lightweight code index + baseline P2P-test & import snapshot + anchor refresh\n\
  find <q1|q2|...> [--file <sub|>] [--user-only] [--all] [--word] [--case]\n\
                                   OR-pipe (|) or --all search with match-centered excerpts (--word prevents substring false hits like pca->TapCaptureArgs)\n\
  show <anchor_id> [--user-only] [--lines <a:b>]\n\
                                   Show header + exact lines of a verified anchor (supports unique suffix match)\n\
  verify <anchor_id> <quote>       Check if verbatim quote exists in <anchor_id> (or report CONFLICT anchor)\n\
  node <id> <kind> <value> [--anchor <id[:L#]>] [--match <sub|>] [--date <YYYY-MM-DD>] [--quote <txt>]\n\
                                   Add/update typed node (coding: fact|assumption|invariant|bug|constraint|plan|edit|lemma|claim|event|entity; research: axiom|candidate|theorem)\n\
  reanchor <id> <anchor[:L#]> [--match <sub|>]\n\
                                   Update ONLY a node's anchor + 3-line hash while preserving kind, value & RED/PROVED provenance\n\
  rm <id>                          Remove node <id> and all incident edges\n\
  edge <src> <rel> <dst> [--anchor <id>] [--note <txt>]\n\
                                   Add deduplicated typed link (implies|contradicts|proves|fixes|touches|blocks|depends_on|guards|supersedes|derived_from|refutes|before|after|member_of|absent_in)\n\
  unlink <src> <rel> <dst>         Remove exact edge <src> --<rel>--> <dst>\n\
  date delta <d1> <d2>             Exact Gregorian day delta, weeks+days, and inclusive count\n\
  date resolve <anchor> <expr>     Resolve 'last Thursday', '3 weeks ago', 'May 15', etc. against <anchor>\n\
  prove <id_or_csv> [--nodes <a,b,c>] [--expect-red] (--py <code> | --py-file <path> | --cmd <shell>) [--timeout <sec>]\n\
                                   Run check ONCE, persist command for `reprove`, track RED_CONFIRMED -> PROVED [RED->GREEN]\n\
  reprove <proof_id> [--timeout <sec>]\n\
                                   Re-run the saved command for <proof_id> and refresh all its target nodes\n\
  mutate <rel_file> --cmd <shell> [--lines <a,b>] [--max <N>] | mutate waive <mutant_id> --reason <txt>\n\
                                   Pure-Rust boundary mutator; auto-closes killed mutants; waive equivalent mutants\n\
  kv-attach <anchor_or_sym> <slab> [--tokens <N>] [--mode zrk2]\n\
                                   Attach a pre-computed ZRK2 KV cache slab to a symbol/file with automatic hash staleness check\n\
  batch                            Execute newline-separated CLI commands from stdin in ONE invocation\n\
  dsl [file]                       Execute native inline Graph-as-Thought DSL (`@id = kind(\"v\", anc)`, `@a -rel-> @b`, `?check`, `?receipt`)\n\
  reset [--working-only]           Clear working nodes/edges (keeping code index with --working-only) or wipe vault\n\
  export-vault <dir>               Export working ontology nodes + [[wikilinks]] as Obsidian Markdown notes with YAML frontmatter\n\
  query receipt [--repo <dir>]     Bounded Review-Surface Receipt: SPEC_SURFACE, TRUST_AUDIT_SURFACE, TAINT & touched-path accounting\n\
  query packet <file_or_id> [--budget <toks>]\n\
                                   One-shot 5K-worker context packet (default 600t): [ROOT_PLAN] + [YOUR_TASK] + [KV_MOUNT]\n\
  query plan [--json]              Bottom-up bisectable commit slices over the ontology DAG + graph-derived token/context estimates\n\
  query unused|research            [Research] Surface uncalled .metal/.cu kernels near hot dispatch paths, axioms, candidates & theorems\n\
  query mount-plan <id> [--depth N] Plan which ZRK2 KV slabs are FRESH_KV / STALE_KV / NO_KV for a symbol or edit target\n\
  query focus <seed_or_open> [--budget <toks>]\n\
                                   Strict token-budgeted (default 300 tok) working card: open/stale/assumptions/mutants + 1-hop + proof\n\
  query files|symbols|locks [pat]  Inspect indexed files, symbols, and concurrency/sync/ordering sites\n\
  query blast <sym_or_file> [--out|--rev|--both] [--depth <N>]\n\
                                   Bidirectional BFS over calls/imports/references/semantic edges\n\
  query links <node_id>            Obsidian-style backlink card: status, anchor freshness, incoming & outgoing links\n\
  query check                      Audit vault: STALE/AMBIGUOUS_RELOC/UNGROUNDED_ASSUMPTION/DISPROVED/mutants/open/dropped P2P/new imports\n\
  query checklist                  Show open vs PROVED constraints, invariants, bugs, mutants, plans, and edits\n\
  query timeline|order|latest|count|absent\n\
                                   Temporal, superseding-update, deduplicated count & zero-hit absence queries\n\
  query render [--all]             Render compact (<300 tok) working-memory ontology graph (collapses proof:* edges unless --all)"
    );
}

fn fnv1a_12(s: &str) -> String {
    fingerprint(s.trim())
}

pub(crate) fn fingerprint(s: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{:012x}", h & 0x0000_ffff_ffff_ffff)
}

/// 3-line context fingerprint: `line_hash:ctx3_hash` so identical lines (e.g. decorators) don't silently mis-relocate.
fn window_hash(lines: &[&str], idx: usize) -> String {
    let cur = lines.get(idx).copied().unwrap_or("").trim();
    let prev = if idx > 0 { lines.get(idx - 1).copied().unwrap_or("").trim() } else { "" };
    let next = lines.get(idx + 1).copied().unwrap_or("").trim();
    let h_line = fnv1a_12(cur);
    let h_ctx = fnv1a_12(&format!("{prev}\n{cur}\n{next}"));
    format!("{h_line}:{h_ctx}")
}

fn hash_matches_line(want: &str, lines: &[&str], idx: usize) -> (bool, bool) {
    // Returns (exact_3line_match, single_line_only_match)
    let cur = lines.get(idx).copied().unwrap_or("").trim();
    if cur.is_empty() {
        return (false, false);
    }
    if let Some((wl, wc)) = want.split_once(':') {
        let cur_l = fnv1a_12(cur);
        if cur_l != wl {
            return (false, false);
        }
        let prev = if idx > 0 { lines.get(idx - 1).copied().unwrap_or("").trim() } else { "" };
        let next = lines.get(idx + 1).copied().unwrap_or("").trim();
        let cur_c = fnv1a_12(&format!("{prev}\n{cur}\n{next}"));
        (cur_c == wc, true)
    } else {
        let m = fnv1a_12(cur) == want;
        (m, m)
    }
}

fn norm_ws_lower(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

fn parse_header_line(first_line: &str, fallback_id: &str) -> (String, String, String) {
    let trimmed = first_line.trim();
    if let Some(rest) = trimmed.strip_prefix("=== ") {
        let ep_id = rest.split_whitespace().next().unwrap_or(fallback_id).to_string();
        if let (Some(lp), Some(rp)) = (rest.find('('), rest.rfind(')')) {
            if rp > lp + 1 {
                let raw = rest[lp + 1..rp].trim().to_string();
                let iso = Date::parse(&raw).map(|d| d.fmt_iso()).unwrap_or_default();
                return (ep_id, raw, iso);
            }
        }
        return (ep_id, String::new(), String::new());
    }
    (fallback_id.to_string(), String::new(), String::new())
}

fn resolve_anchor<'a>(g: &'a OntologyGraph, id: &str) -> Option<&'a Anchor> {
    let norm = crate::native_graph::normalize_anchor_path(id);
    if let Some(a) = g.anchors.get(&norm) {
        return Some(a);
    }
    if let Some(a) = g.anchors.get(id) {
        return Some(a);
    }
    let suffix = format!("/{norm}");
    let mut matches: Vec<&Anchor> = g
        .anchors
        .values()
        .filter(|a| a.id.ends_with(&suffix) || a.id == norm)
        .collect();
    if matches.len() == 1 {
        return matches.pop();
    }
    None
}

fn split_anchor_line_suffix(anchor: &str) -> Option<(&str, &str)> {
    let (aid, spec) = anchor.rsplit_once(':')?;
    // Do not confuse symbol anchors (`file::sym`) or empty/path suffixes with line specs.
    if aid.is_empty() || aid.ends_with(':') || spec.is_empty() || spec.contains('/') || spec.contains('\\') {
        return None;
    }
    Some((aid, spec))
}

fn parse_line_range_checked(anchor: &str) -> Result<(String, Option<(usize, usize)>), String> {
    if let Some((aid, raw_spec)) = split_anchor_line_suffix(anchor) {
        let lspec = raw_spec.strip_prefix('L').unwrap_or(raw_spec);
        let mut parts = lspec.split('-');
        let start_s = parts.next().unwrap_or("");
        let start = start_s
            .parse::<usize>()
            .ok()
            .filter(|&n| n >= 1)
            .ok_or_else(|| format!("invalid line anchor `{anchor}` (line number must be >= 1)"))?;
        let end = if let Some(end_s) = parts.next() {
            let end_s = end_s.strip_prefix('L').unwrap_or(end_s);
            let end = end_s
                .parse::<usize>()
                .ok()
                .filter(|&n| n >= start)
                .ok_or_else(|| format!("invalid line range `{anchor}`"))?;
            if parts.next().is_some() {
                return Err(format!("invalid line range `{anchor}`"));
            }
            end
        } else {
            start
        };
        Ok((aid.to_string(), Some((start, end))))
    } else {
        Ok((anchor.to_string(), None))
    }
}

fn parse_line_anchor_checked(anchor: &str) -> Result<(String, Option<usize>), String> {
    parse_line_range_checked(anchor).map(|(aid, r)| (aid, r.map(|(s, _)| s)))
}

fn parse_line_anchor(anchor: &str) -> (String, Option<usize>) {
    match parse_line_anchor_checked(anchor) {
        Ok(v) => v,
        Err(_) => {
            if let Some((aid, _)) = split_anchor_line_suffix(anchor) {
                (aid.to_string(), None)
            } else {
                (anchor.to_string(), None)
            }
        }
    }
}

/// Resolve symbol-name anchors such as `calendar.rs::is_leap_year` or `::is_leap_year`
/// against indexed `symbol` nodes into their current `file:L#` anchor.
fn resolve_symbol_anchor(g: &OntologyGraph, raw: &str) -> Option<String> {
    let (file_part, sym_part) = raw.split_once("::")?;
    let sym_want = sym_part.trim();
    if sym_want.is_empty() {
        return None;
    }
    let want_file = if file_part.trim().is_empty() {
        None
    } else {
        Some(
            resolve_anchor(g, file_part.trim())
                .map(|a| a.id.clone())
                .unwrap_or_else(|| file_part.trim().to_string()),
        )
    };
    let mut hits: Vec<String> = Vec::new();
    let mut ci_hits: Vec<String> = Vec::new();
    let dot_want = format!(".{sym_want}");
    let dot_want_lc = dot_want.to_ascii_lowercase();
    for n in g.nodes.values().filter(|n| n.kind == "symbol") {
        let sym_name = n.id.rsplit_once("::").map(|(_, s)| s).unwrap_or(&n.id);
        let exact_match = sym_name == sym_want
            || sym_name.ends_with(&dot_want)
            || n.value == sym_want;
        let ci_match = !exact_match
            && (sym_name.eq_ignore_ascii_case(sym_want)
                || sym_name.to_ascii_lowercase().ends_with(&dot_want_lc)
                || n.value.eq_ignore_ascii_case(sym_want));
        if !exact_match && !ci_match {
            continue;
        }
        if let Some(ref wf) = want_file {
            let (base_a, _) = parse_line_anchor(&n.anchor);
            let file_ok = base_a == *wf
                || base_a.ends_with(&format!("/{wf}"))
                || resolve_anchor(g, &base_a).map(|a| a.id == *wf).unwrap_or(false);
            if !file_ok {
                continue;
            }
        }
        if !n.anchor.is_empty() {
            if exact_match {
                hits.push(n.anchor.clone());
            } else {
                ci_hits.push(n.anchor.clone());
            }
        }
    }
    if hits.len() == 1 {
        hits.pop()
    } else if hits.is_empty() && ci_hits.len() == 1 {
        ci_hits.pop()
    } else {
        None
    }
}

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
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

pub(crate) fn json_str_arr(items: &[String]) -> String {
    let mut out = String::from("[");
    for (i, s) in items.iter().enumerate() {
        if i > 0 { out.push(','); }
        out.push_str(&json_esc(s));
    }
    out.push(']');
    out
}

pub fn format_receipt_json(g: &OntologyGraph, r: &ReceiptReport, relocated: usize, staled: usize) -> String {
    let syms = g.nodes.values().filter(|n| n.kind == "symbol").count();
    let syncs = g.nodes.values().filter(|n| n.kind == "sync_site").count();
    let working: Vec<&Node> = g.nodes.values().filter(|n| !is_raw_code_node(n) && n.kind != "proof").collect();
    let proofs = g.nodes.values().filter(|n| n.kind == "proof").count();
    let certified = working.iter().filter(|n| n.status == "CERTIFIED").count();
    let tested_dyn = working.iter().filter(|n| matches!(n.status.as_str(), "TESTED_DYNAMIC" | "KILLED_IN_TEST")).count();
    let stale_n = working.iter().filter(|n| matches!(n.status.as_str(), "STALE" | "STALE_PROOF" | "AMBIGUOUS_RELOC")).count();
    let open_assump = working.iter().filter(|n| n.kind == "assumption" && !matches!(n.status.as_str(), "CERTIFIED" | "REFUTED" | "DISPROVED" | "WAIVED")).count();
    let open_mut = working.iter().filter(|n| n.kind == "mutant" && !matches!(n.status.as_str(), "KILLED_IN_TEST" | "CERTIFIED" | "WAIVED")).count();

    let mut obs = String::from("[");
    let mut first = true;
    for n in &working {
        if !matches!(n.kind.as_str(), "constraint" | "invariant" | "bug" | "edit" | "mutant" | "assumption" | "plan" | "obligation") {
            continue;
        }
        if !first { obs.push(','); }
        first = false;
        let anchor_status = if n.anchor.is_empty() {
            "NONE"
        } else if matches!(n.status.as_str(), "STALE" | "STALE_PROOF" | "AMBIGUOUS_RELOC") {
            n.status.as_str()
        } else if n.status == "UNVERIFIED" {
            "UNVERIFIED"
        } else if !n.hash.is_empty() {
            "ANCHORED_LINE"
        } else {
            "ANCHORED_FILE"
        };
        let evidence_status = match n.status.as_str() {
            "CERTIFIED" => "CERTIFIED",
            "TESTED_DYNAMIC" => "TESTED_DYNAMIC",
            "KILLED_IN_TEST" => "KILLED_IN_TEST",
            "DISPROVED" | "REFUTED" | "RED_CONFIRMED" | "RESOLVED" | "COVERED_BY_WITNESS" | "OPEN" => n.status.as_str(),
            "WAIVED" => "WAIVED",
            "PROVED" => "LEGACY_UNVERIFIED",
            _ => "UNVERIFIED",
        };
        obs.push_str(&format!(
            "{{\"id\":{},\"kind\":{},\"anchor_status\":{},\"evidence_status\":{},\"anchor\":{},\"value\":{}}}",
            json_esc(&n.id),
            json_esc(&n.kind),
            json_esc(anchor_status),
            json_esc(evidence_status),
            json_esc(&n.anchor),
            json_esc(&n.value),
        ));
    }
    obs.push(']');

    let revision: u64 = g
        .meta
        .get("workspace_revision")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    format!(
        "{{\"schema_version\":1,\"oracle_version\":\"0.12.2\",\"receipt_id\":{},\"revision\":{},\"verdict\":{},\"tainted\":{},\"relocated\":{},\"stale\":{},\"unaccounted_files\":{},\"taints\":{},\"unknown_surfaces\":{},\"trust_items\":{},\"scope\":{},\"tcb\":{},\"counts\":{{\"anchors\":{},\"symbols\":{},\"sync_sites\":{},\"working\":{},\"certified\":{},\"tested_dynamic\":{},\"stale\":{},\"open_assumptions\":{},\"open_mutants\":{},\"proofs\":{}}},\"obligations\":{}}}",
        json_esc(&r.receipt_hash),
        revision,
        json_esc(&r.verdict),
        !r.taints.is_empty(),
        relocated,
        staled,
        json_str_arr(&r.unaccounted),
        json_str_arr(&r.taints),
        json_str_arr(&r.unknowns),
        json_str_arr(&r.trust_items),
        crate::audit::SCOPE_JSON,
        crate::audit::TCB_JSON,
        g.anchors.len(),
        syms,
        syncs,
        working.len(),
        certified,
        tested_dyn,
        stale_n,
        open_assump,
        open_mut,
        proofs,
        obs,
    )
}

/// Pre-anchored `.onto` DSL spec scaffolder (`ask draft [file]`).
/// Emits ready-to-edit `@p_*`, `@inv_*`, `@a_*` skeletons grounded to real symbols, boundary hazards, and sync sites.
fn cmd_draft(g: &OntologyGraph, target: Option<&str>) {
    let tl = target.unwrap_or("").to_lowercase();
    let mut anchors: Vec<&Anchor> = g
        .anchors
        .values()
        .filter(|a| tl.is_empty() || a.id.to_lowercase().contains(&tl))
        .collect();
    if tl.is_empty() {
        anchors.truncate(6);
    }
    if anchors.is_empty() {
        println!("# onto-oracle draft: no matching indexed anchors (run `onto-oracle init <repo>` first)");
        return;
    }
    println!("# onto-oracle v0.12.2 pre-anchored DSL draft (pipe edited output to `onto-oracle note -`)");
    for a in anchors {
        let stem: String = Path::new(&a.id)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("file")
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' })
            .collect();
        let syms: Vec<&Node> = g
            .nodes
            .values()
            .filter(|n| n.kind == "symbol" && parse_line_anchor(&n.anchor).0 == a.id)
            .collect();
        let syncs: Vec<&Node> = g
            .nodes
            .values()
            .filter(|n| n.kind == "sync_site" && parse_line_anchor(&n.anchor).0 == a.id)
            .collect();
        let first_anchor = syms
            .first()
            .map(|s| s.anchor.clone())
            .unwrap_or_else(|| format!("{}:L1", a.id));
        println!("\n# --- {} (symbols={}, sync_sites={}) ---", a.id, syms.len(), syncs.len());
        println!("@p_{stem} = plan(\"TODO: per-file contract for {}\", {first_anchor})", a.id);
        for s in syms.iter().take(6) {
            let sname = s.id.rsplit_once("::").map(|(_, nm)| nm).unwrap_or(&s.id);
            let clean_s: String = sname
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' })
                .collect();
            println!(
                "@inv_{stem}_{clean_s} = inv(\"TODO: postcondition/boundary contract for {sname}\", {}::{sname}) # {}",
                a.id, s.anchor
            );
        }
        // Scan source lines for concrete boundary / default / division hazards
        if let Ok(txt) = fs::read_to_string(anchor_file_path(&a.path)) {
            let mut hazards = 0usize;
            for (idx, line) in txt.lines().enumerate() {
                if hazards >= 4 { break; }
                let t = line.trim();
                if t.is_empty() || t.starts_with("//") || t.starts_with('#') || t.starts_with("/*") {
                    continue;
                }
                let kind_tag = if t.contains(" % ") || t.contains(" / ") {
                    Some("divisor_nonzero")
                } else if (t.contains("def ") || t.contains("fn ") || t.contains("constructor"))
                    && (t.contains("= 0") || t.contains("= None") || t.contains("= false"))
                {
                    Some("default_arg_semantics")
                } else {
                    None
                };
                if let Some(tag) = kind_tag {
                    hazards += 1;
                    let lno = idx + 1;
                    let snippet: String = t.chars().take(64).collect();
                    println!(
                        "@c_{stem}_L{lno}_{tag} = constraint(\"TODO ({tag}): {}\", {}:L{lno})",
                        snippet.replace('"', "'"),
                        a.id
                    );
                }
            }
        }
        for (k, sy) in syncs.iter().take(3).enumerate() {
            let snippet: String = sy.value.chars().take(60).collect();
            println!(
                "@a_{stem}_sync_{} = assumption(\"TODO concurrency/ordering invariant around: {}\", {})",
                k + 1,
                snippet.replace('"', "'"),
                sy.anchor
            );
        }
    }
}

/// Re-verify 3-line context hashes of all line-anchored working nodes.
/// Auto-relocates uniquely shifted lines (within ±120 lines); flags multi-match moves as AMBIGUOUS_RELOC
/// and edited lines as STALE / STALE_PROOF.
pub fn refresh_working_anchors(g: &mut OntologyGraph) -> (usize, usize) {
    refresh_working_anchors_with_source(g, None)
}

pub fn refresh_working_anchors_with_source(g: &mut OntologyGraph, source: Option<&dyn SourceView>) -> (usize, usize) {
    let mut relocated = 0usize;
    let mut staled = 0usize;
    let ids: Vec<String> = g
        .nodes
        .values()
        .filter(|n| !is_raw_code_node(n) && n.kind != "proof" && !n.hash.is_empty() && !n.anchor.is_empty())
        .map(|n| n.id.clone())
        .collect();

    for nid in ids {
        let (anchor_str, want_hash, cur_status) = {
            let n = &g.nodes[&nid];
            (n.anchor.clone(), n.hash.clone(), n.status.clone())
        };
        let (base_aid, Some((start_lno, end_lno))) = parse_line_range_checked(&anchor_str).unwrap_or_else(|_| {
            let (b, l) = parse_line_anchor(&anchor_str);
            (b, l.map(|v| (v, v)))
        }) else {
            continue;
        };
        let Some(anc) = resolve_anchor(g, &base_aid).cloned() else {
            if let Some(n) = g.nodes.get_mut(&nid) {
                if cur_status != "STALE" && cur_status != "STALE_PROOF" {
                    n.status = if matches!(cur_status.as_str(), "PROVED" | "TESTED_DYNAMIC" | "CERTIFIED" | "STALE_PROOF") {
                        "STALE_PROOF".into()
                    } else {
                        "STALE".into()
                    };
                }
                staled += 1;
            }
            continue;
        };
        let Some((txt, base_lno)) = read_anchor_slice_with_source(&anc, source) else {
            if let Some(n) = g.nodes.get_mut(&nid) {
                n.status = if matches!(cur_status.as_str(), "PROVED" | "TESTED_DYNAMIC" | "CERTIFIED" | "STALE_PROOF") { "STALE_PROOF".into() } else { "STALE".into() };
                staled += 1;
            }
            continue;
        };
        let lines: Vec<&str> = txt.lines().collect();
        if start_lno < base_lno || end_lno < base_lno || lines.is_empty() {
            if let Some(n) = g.nodes.get_mut(&nid) {
                if cur_status != "STALE" && cur_status != "STALE_PROOF" {
                    n.status = if matches!(cur_status.as_str(), "PROVED" | "TESTED_DYNAMIC" | "CERTIFIED" | "STALE_PROOF") { "STALE_PROOF".into() } else { "STALE".into() };
                }
                staled += 1;
            }
            continue;
        }
        let idx = start_lno - base_lno;
        let end_idx = (end_lno - base_lno).min(lines.len().saturating_sub(1));
        if idx < lines.len() {
            let mut matched_in_range = false;
            for k in idx..=end_idx.max(idx) {
                if k < lines.len() {
                    let (exact3, line1) = hash_matches_line(&want_hash, &lines, k);
                    if exact3 || line1 {
                        matched_in_range = true;
                        break;
                    }
                }
            }
            if matched_in_range {
                continue; // Line still intact at declared position/range!
            }
        }
        // Search within ±120 lines (strictly within this anchor's slice!): prefer unique 3-line context match, else unique 1-line match; >1 match => AMBIGUOUS_RELOC!
        let lo = idx.saturating_sub(120);
        let hi = idx.saturating_add(120).min(lines.len().saturating_sub(1));
        let mut exact3_hits = Vec::new();
        let mut line1_hits = Vec::new();
        for j in lo..=hi {
            if j < lines.len() {
                let (e3, l1) = hash_matches_line(&want_hash, &lines, j);
                if e3 { exact3_hits.push(j); }
                else if l1 { line1_hits.push(j); }
            }
        }
        if exact3_hits.len() == 1 {
            let new_lno = base_lno + exact3_hits[0];
            if let Some(n) = g.nodes.get_mut(&nid) {
                n.anchor = format!("{base_aid}:L{new_lno}");
                relocated += 1;
            }
        } else if exact3_hits.is_empty() && line1_hits.len() == 1 {
            let new_lno = base_lno + line1_hits[0];
            if let Some(n) = g.nodes.get_mut(&nid) {
                n.anchor = format!("{base_aid}:L{new_lno}");
                relocated += 1;
            }
        } else if exact3_hits.len() > 1 || line1_hits.len() > 1 {
            if let Some(n) = g.nodes.get_mut(&nid) {
                n.status = "AMBIGUOUS_RELOC".into();
                staled += 1;
            }
        } else if let Some(n) = g.nodes.get_mut(&nid) {
            if cur_status != "STALE" && cur_status != "STALE_PROOF" {
                n.status = if matches!(cur_status.as_str(), "PROVED" | "TESTED_DYNAMIC" | "CERTIFIED" | "STALE_PROOF") { "STALE_PROOF".into() } else { "STALE".into() };
            }
            staled += 1;
        }
    }
    (relocated, staled)
}

pub(crate) fn anchor_file_path(spec: &str) -> &str {
    spec.rsplit_once("#L").map(|(p, _)| p).unwrap_or(spec)
}

pub(crate) fn read_anchor_slice_from_canon(canon_file: &Path, spec: &str) -> Result<(String, usize), std::io::Error> {
    if let Some((_, range)) = spec.rsplit_once("#L") {
        if let Some((a_s, b_s)) = range.split_once('-') {
            if let (Ok(a), Ok(b)) = (a_s.parse::<usize>(), b_s.parse::<usize>()) {
                let txt = fs::read_to_string(canon_file)?;
                let lines: Vec<&str> = txt.lines().collect();
                if a == 0 || b < a || a > lines.len() || b > lines.len() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        format!("anchor slice out of bounds: {spec}"),
                    ));
                }
                let lo = a - 1;
                let hi = b;
                return Ok((lines[lo..hi].join("\n"), a));
            }
        }
    }
    Ok((fs::read_to_string(canon_file)?, 1))
}

pub(crate) fn read_anchor_slice(spec: &str) -> Result<(String, usize), std::io::Error> {
    read_anchor_slice_from_canon(Path::new(anchor_file_path(spec)), spec)
}

fn detect_speaker_role(line: &str) -> Option<&'static str> {
    let low = line.trim_start().to_lowercase();
    let body = if low.starts_with('[') {
        if let Some(pos) = low.find(']') {
            low[pos + 1..].trim_start()
        } else {
            low.as_str()
        }
    } else {
        low.as_str()
    };
    if body.starts_with("user:") {
        Some("user")
    } else if body.starts_with("assistant:") {
        Some("assistant")
    } else {
        None
    }
}

fn cmd_ingest_bank(g: &mut OntologyGraph, dir: &Path) -> Result<(), String> {
    let summary = ingest_bank_to_string(g, dir)?;
    println!("{summary}");
    Ok(())
}

fn is_excluded_bank_ext(p: &Path) -> bool {
    matches!(
        p.extension().and_then(|s| s.to_str()),
        Some("json" | "zrk" | "zrk2" | "ikv" | "onto" | "lock")
    )
}

/// Canonicalize `bank_dir`, resolve its slabs directory, and collect ONLY episode files whose
/// canonical paths stay strictly inside `canonical_bank_dir` (rejecting/skipping escaping symlinks).
fn collect_contained_bank_files(dir: &Path) -> Result<(PathBuf, PathBuf, Vec<(String, PathBuf)>), String> {
    let canonical_bank_dir = fs::canonicalize(dir)
        .map_err(|e| format!("canonicalize bank_dir {}: {e}", dir.display()))?;
    if !canonical_bank_dir.is_dir() {
        return Err(format!("bank_dir is not a directory: {}", dir.display()));
    }
    let scan_dir_raw = if canonical_bank_dir.join("v1/slabs").is_dir() {
        canonical_bank_dir.join("v1/slabs")
    } else if canonical_bank_dir.join("slabs").is_dir() {
        canonical_bank_dir.join("slabs")
    } else {
        canonical_bank_dir.clone()
    };
    let scan_dir = fs::canonicalize(&scan_dir_raw)
        .map_err(|e| format!("canonicalize scan_dir {}: {e}", scan_dir_raw.display()))?;
    if !scan_dir.starts_with(&canonical_bank_dir) {
        return Err(format!(
            "bank slabs directory escapes bank_dir: {} -> {}",
            scan_dir_raw.display(),
            scan_dir.display()
        ));
    }
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    let rd = fs::read_dir(&scan_dir)
        .map_err(|e| format!("read_dir {}: {e}", scan_dir.display()))?;
    for entry in rd.flatten() {
        let p = entry.path();
        if is_excluded_bank_ext(&p) {
            continue;
        }
        let Ok(canon) = fs::canonicalize(&p) else {
            continue;
        };
        if !canon.starts_with(&canonical_bank_dir) || !canon.is_file() || is_excluded_bank_ext(&canon) {
            continue;
        }
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("ep")
            .to_string();
        files.push((name, canon));
    }
    files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    Ok((canonical_bank_dir, scan_dir, files))
}

/// Deterministic content + path digest of a memory bank directory (canonical root, contained file names,
/// sizes, and raw contents). Guaranteed to differ when switching banks or modifying bank files.
pub fn bank_fingerprint(dir: &Path) -> Result<String, String> {
    let (canonical_bank_dir, scan_dir, files) = collect_contained_bank_files(dir)?;
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x100000001b3);
            h2 ^= (b as u64).wrapping_add(0x9e3779b97f4a7c15);
            h2 = h2.rotate_left(7).wrapping_mul(0x9e3779b185ebca87);
        }
        h1 ^= 0xff;
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 ^= 0xff;
        h2 = h2.wrapping_mul(0x9e3779b185ebca87);
    };
    feed(b"bank_v1");
    feed(canonical_bank_dir.to_string_lossy().as_bytes());
    feed(scan_dir.to_string_lossy().as_bytes());
    for (name, canon) in &files {
        feed(name.as_bytes());
        feed(canon.to_string_lossy().as_bytes());
        let data = fs::read(canon).map_err(|e| format!("read bank file {}: {e}", canon.display()))?;
        feed(&(data.len() as u64).to_le_bytes());
        feed(&data);
    }
    Ok(format!("{h1:016x}{h2:016x}"))
}

/// Ingest a `v1/slabs/` (or flat episode directory) memory bank into `g.anchors` without writing to stdout.
/// Enforces canonical containment inside `dir` (rejecting symlinks escaping `dir`) and never mixes code anchors.
pub fn ingest_bank_to_string(g: &mut OntologyGraph, dir: &Path) -> Result<String, String> {
    let (canonical_bank_dir, _scan_dir, files) = collect_contained_bank_files(dir)?;
    let fp = bank_fingerprint(dir)?;
    let canon_root_s = canonical_bank_dir.to_string_lossy().to_string();
    let switching_vault = g.meta.get("vault_kind").map(String::as_str) != Some("memory_bank")
        || g.meta.get("bank_root").map(String::as_str) != Some(canon_root_s.as_str())
        || g.meta.get("bank_fingerprint").map(String::as_str) != Some(fp.as_str());
    let mut loaded_slabs: Vec<(String, PathBuf, String)> = Vec::with_capacity(files.len());
    for (name, canon) in files {
        let txt = fs::read_to_string(&canon)
            .map_err(|e| format!("failed to read bank slab {}: {e}", canon.display()))?;
        loaded_slabs.push((name, canon, txt));
    }

    if switching_vault {
        g.nodes.clear();
        g.edges.clear();
        g.searches.clear();
    } else {
        g.nodes.retain(|_, n| !is_raw_code_node(n));
        g.edges.retain(|e| !is_raw_code_edge(e));
    }
    g.anchors.clear();
    g.meta.insert("vault_kind".into(), "memory_bank".into());
    g.meta.insert("bank_root".into(), canon_root_s);
    g.meta.insert("bank_fingerprint".into(), fp);

    let alloc_anchor_id = |anchors: &BTreeMap<String, Anchor>, base: String| -> String {
        if !anchors.contains_key(&base) {
            return base;
        }
        let mut part = 2usize;
        loop {
            let cand = format!("{base}#p{part}");
            if !anchors.contains_key(&cand) {
                return cand;
            }
            part += 1;
        }
    };
    let mut min_d = String::new();
    let mut max_d = String::new();
    let mut cnt = 0usize;
    for (name, canon, txt) in loaded_slabs {
        let abs_s = canon.to_string_lossy().to_string();
        let stem = Path::new(&name).file_stem().and_then(|s| s.to_str()).unwrap_or("ep");
        let lines: Vec<&str> = txt.lines().collect();
        let hdrs: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter_map(|(idx, l)| {
                let t = l.trim();
                (t.starts_with("=== ") && t.ends_with(" ===")).then_some(idx)
            })
            .collect();
        if hdrs.len() > 1 {
            for (hi, &start_idx) in hdrs.iter().enumerate() {
                let end_idx = hdrs.get(hi + 1).copied().unwrap_or(lines.len());
                let (raw_id, raw_date, iso_date) = parse_header_line(lines[start_idx], &format!("{stem}_{hi}"));
                let id = alloc_anchor_id(&g.anchors, raw_id);
                if !iso_date.is_empty() {
                    if min_d.is_empty() || iso_date < min_d { min_d = iso_date.clone(); }
                    if max_d.is_empty() || iso_date > max_d { max_d = iso_date.clone(); }
                }
                let sliced = format!("{abs_s}#L{}-{}", start_idx + 1, end_idx);
                g.anchors.insert(id.clone(), Anchor { id, raw_date, iso_date, path: sliced });
                cnt += 1;
            }
        } else {
            let hdr_line = hdrs.first().map(|&idx| lines[idx]).unwrap_or_else(|| lines.first().copied().unwrap_or(""));
            let (raw_id, raw_date, iso_date) = parse_header_line(hdr_line, stem);
            let id = alloc_anchor_id(&g.anchors, raw_id);
            if !iso_date.is_empty() {
                if min_d.is_empty() || iso_date < min_d { min_d = iso_date.clone(); }
                if max_d.is_empty() || iso_date > max_d { max_d = iso_date.clone(); }
            }
            g.anchors.insert(id.clone(), Anchor { id, raw_date, iso_date, path: abs_s });
            cnt += 1;
        }
    }
    Ok(format!("INGESTED {cnt} episodes (date_range: {min_d}..={max_d})"))
}

fn is_code_ext(ext: &str) -> bool {
    matches!(
        ext,
        "py" | "rs" | "go" | "ts" | "tsx" | "js" | "jsx" | "mjs"
            | "c" | "cc" | "cpp" | "cxx" | "h" | "hpp" | "hh"
            | "metal" | "cu" | "cuh" | "wgsl" | "glsl"
    )
}

fn is_anchorable_repo_file(rel: &str, ext: &str) -> bool {
    if is_code_ext(ext) {
        return true;
    }
    if rel.contains(".egg-info/") || rel.contains(".dist-info/") {
        return false;
    }
    let fname = Path::new(rel).file_name().and_then(|s| s.to_str()).unwrap_or("");
    if matches!(
        fname,
        "Cargo.lock" | "uv.lock" | "package-lock.json" | "pnpm-lock.yaml" | "yarn.lock" | "poetry.lock"
    ) {
        return false;
    }
    if matches!(
        ext,
        "sh" | "bash" | "mk" | "cmake" | "sql" | "proto"
            | "html" | "htm" | "jinja" | "jinja2" | "j2" | "css" | "scss"
            | "toml" | "yaml" | "yml" | "txt"
    ) {
        return true;
    }
    matches!(
        fname,
        "Makefile"
            | "GNUmakefile"
            | "Dockerfile"
            | "Justfile"
            | "CMakeLists.txt"
            | "Cargo.toml"
            | "pyproject.toml"
            | "package.json"
            | "tsconfig.json"
            | "go.mod"
    )
}

fn lang_family(ext: &str) -> &'static str {
    match ext {
        "rs" => "rs",
        "py" => "py",
        "go" => "go",
        "ts" | "tsx" | "js" | "jsx" | "mjs" => "js",
        "c" | "cc" | "cpp" | "cxx" | "h" | "hpp" | "hh" => "c",
        "metal" | "cu" | "cuh" | "wgsl" | "glsl" => "gpu",
        _ => "other",
    }
}

fn is_skip_dir(name: &str) -> bool {
    name.starts_with('.')
        || matches!(
            name,
            "target" | "node_modules" | "dist" | "build" | "__pycache__" | "vendor" | "venv" | "coverage" | "third_party" | "out" | "Pods"
        )
}

fn is_ident_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn first_ident(s: &str) -> Option<&str> {
    let trimmed = s.trim_start();
    let end = trimmed.find(|c: char| !is_ident_char(c)).unwrap_or(trimmed.len());
    if end == 0 { None } else { Some(&trimmed[..end]) }
}

fn is_common_kw(s: &str) -> bool {
    matches!(
        s,
        "if" | "for" | "while" | "switch" | "catch" | "return" | "sizeof" | "typeof" | "new" | "delete"
            | "make" | "len" | "cap" | "append" | "close" | "panic" | "recover" | "print" | "println"
            | "printf" | "fprintf" | "assert" | "super" | "range" | "list" | "dict" | "set" | "str"
            | "int" | "float" | "bool" | "tuple" | "None" | "True" | "False" | "function" | "async"
            | "await" | "export" | "import" | "from" | "const" | "let" | "var" | "type" | "struct"
            | "class" | "enum" | "impl" | "trait" | "pub" | "func" | "def" | "static" | "inline"
            | "virtual" | "consteval" | "constexpr" | "template" | "typename" | "namespace" | "using"
            | "public" | "private" | "protected" | "else" | "elif" | "match" | "case" | "default"
            | "get" | "put" | "push" | "pop" | "add" | "sub" | "min" | "max" | "abs" | "err" | "ok"
            | "insert" | "is_empty" | "empty" | "take" | "clone" | "clear" | "contains" | "as_ref"
            | "as_mut" | "unwrap" | "into" | "iter" | "collect" | "entry" | "extend" | "retain"
            | "remove" | "drain" | "split" | "trim" | "open" | "read" | "write" | "drop" | "load"
            | "store" | "fetch_add" | "fetch_sub" | "swap" | "send" | "recv" | "join" | "wait" | "notify_one" | "notify_all"
            | "Some" | "Ok" | "Err" | "Vec" | "String" | "Box" | "Arc" | "Option" | "Result"
            | "std" | "fmt" | "log" | "errors" | "require" | "expect" | "describe" | "it" | "test"
            | "dot" | "exp" | "exp2" | "log2" | "sqrt" | "rsqrt" | "fma" | "clamp" | "fabs" | "ctz"
            | "simd_sum" | "simd_max" | "simd_min" | "simd_shuffle" | "simd_shuffle_xor" | "simd_ballot"
            | "threadgroup_barrier" | "half" | "half4" | "float4" | "char4" | "uchar4" | "uint4" | "ushort4" | "as_type"
    )
}

fn extract_symbol(ext: &str, raw_line: &str) -> Option<(String, bool)> {
    let t = raw_line.trim();
    if t.is_empty() || t.starts_with("//") || t.starts_with('#') || t.starts_with("/*") || t.starts_with('*') {
        return None;
    }
    match ext {
        "py" => {
            if let Some(r) = t.strip_prefix("def ").or_else(|| t.strip_prefix("async def ")) {
                return first_ident(r).map(|s| (s.to_string(), true));
            }
            if let Some(r) = t.strip_prefix("class ") {
                return first_ident(r).map(|s| (s.to_string(), false));
            }
        }
        "rs" => {
            for pref in ["pub(crate) async fn ", "pub async fn ", "async fn ", "pub(crate) fn ", "pub fn ", "fn "] {
                if let Some(r) = t.strip_prefix(pref) {
                    return first_ident(r).map(|s| (s.to_string(), true));
                }
            }
            for pref in ["pub(crate) struct ", "pub struct ", "struct ", "pub enum ", "enum ", "pub trait ", "trait "] {
                if let Some(r) = t.strip_prefix(pref) {
                    return first_ident(r).map(|s| (s.to_string(), false));
                }
            }
        }
        "go" => {
            if let Some(r) = t.strip_prefix("func ") {
                let rest = if r.starts_with('(') {
                    r.find(')').map(|idx| r[idx + 1..].trim_start()).unwrap_or(r)
                } else {
                    r
                };
                return first_ident(rest).map(|s| (s.to_string(), true));
            }
            if let Some(r) = t.strip_prefix("type ") {
                return first_ident(r).map(|s| (s.to_string(), false));
            }
            if !raw_line.starts_with(' ') && !raw_line.starts_with('\t') {
                if let Some(r) = t.strip_prefix("var ").or_else(|| t.strip_prefix("const ")) {
                    if !r.starts_with('(') {
                        if let Some(id) = first_ident(r) {
                            if id != "_" {
                                return Some((id.to_string(), false));
                            }
                        }
                    }
                }
            }
        }
        "ts" | "tsx" | "js" | "jsx" | "mjs" => {
            let s = t
                .strip_prefix("export default ")
                .or_else(|| t.strip_prefix("export "))
                .unwrap_or(t);
            for pref in ["async function ", "function "] {
                if let Some(r) = s.strip_prefix(pref) {
                    return first_ident(r).map(|n| (n.to_string(), true));
                }
            }
            for pref in ["abstract class ", "class ", "interface ", "type ", "enum "] {
                if let Some(r) = s.strip_prefix(pref) {
                    return first_ident(r).map(|n| (n.to_string(), false));
                }
            }
            if let Some(r) = s.strip_prefix("const ") {
                if (r.contains("=>") || r.contains("function(")) && !raw_line.starts_with("  ") {
                    if let Some(n) = first_ident(r) {
                        return Some((n.to_string(), true));
                    }
                }
            }
        }
        "c" | "cc" | "cpp" | "cxx" | "h" | "hpp" | "hh" => {
            if let Some(r) = t.strip_prefix("class ").or_else(|| t.strip_prefix("struct ")) {
                if !t.ends_with(';') {
                    if let Some(n) = first_ident(r) {
                        return Some((n.to_string(), false));
                    }
                }
            }
            let is_header = matches!(ext, "h" | "hpp" | "hh");
            let stripped = crate::native_graph::strip_code_literals_and_comments(t, ext);
            let st = stripped.trim();
            let header_proto_ok = is_header
                && st.ends_with(';')
                && !st.contains('=')
                && !st.starts_with("using ")
                && !st.starts_with("typedef ")
                && !st.starts_with("friend ")
                && !st.starts_with("return ");
            if (!st.ends_with(';') || header_proto_ok)
                && st.contains('(')
                && !st.starts_with("if")
                && !st.starts_with("for")
                && !st.starts_with("while")
                && !st.starts_with("switch")
                && !st.starts_with("return")
            {
                if let Some(lp) = st.find('(') {
                    let before = st[..lp].trim_end();
                    let tok = before
                        .split(|c: char| c.is_whitespace() || c == '*' || c == '&')
                        .next_back()
                        .unwrap_or("");
                    let clean = tok.trim_start_matches('~');
                    let is_c_ctrl_kw = |w: &str| {
                        matches!(
                            w,
                            "if" | "for" | "while" | "switch" | "catch" | "return" | "co_return"
                                | "throw" | "sizeof" | "typeof" | "else" | "case" | "default"
                                | "delete" | "new" | "static_cast" | "reinterpret_cast"
                                | "const_cast" | "dynamic_cast" | "decltype" | "alignof"
                                | "noexcept" | "namespace" | "template"
                        )
                    };
                    let first_before = before.split_whitespace().next().unwrap_or("");
                    // Strip balanced `<...>` template args before checking expression operators like `,` or `>>`,
                    // so `std::pair<int, int> Get() {` and `std::vector<std::vector<int>> Build()` remain valid!
                    let mut before_no_tmpl = String::with_capacity(before.len());
                    let mut ang_depth: i32 = 0;
                    for ch in before.chars() {
                        match ch {
                            '<' => ang_depth += 1,
                            '>' if ang_depth > 0 => ang_depth -= 1,
                            _ if ang_depth == 0 => before_no_tmpl.push(ch),
                            _ => {}
                        }
                    }
                    let has_disallowed_expr = before_no_tmpl.contains('.')
                        || before_no_tmpl.contains("->")
                        || before_no_tmpl.contains('(')
                        || before_no_tmpl.contains(',')
                        || before_no_tmpl.contains('?')
                        || before_no_tmpl.contains('!')
                        || before_no_tmpl.contains("<<")
                        || before_no_tmpl.contains(">>")
                        || (before_no_tmpl.contains('=') && !clean.ends_with("operator="));
                    let before_tokens = before_no_tmpl.split_whitespace().count();
                    let is_ctor_or_dtor = tok.starts_with('~')
                        || clean.rsplit_once("::").is_some_and(|(lhs, rhs)| {
                            let l = lhs.rsplit("::").next().unwrap_or(lhs);
                            let r = rhs.trim_start_matches('~');
                            !l.is_empty() && l == r
                        });
                    // In headers, reject bare indented calls like `    foo();` inside inline method bodies;
                    // allow prototypes with return types (`>= 2` tokens), ctors/dtors, or `{` definitions.
                    let header_bare_call = is_header
                        && before_tokens < 2
                        && !is_ctor_or_dtor
                        && !st.contains('{')
                        && clean.chars().next().is_some_and(|c| c.is_ascii_lowercase());
                    let looks_like_def_head =
                        (is_header && !header_bare_call) || before_tokens >= 2 || is_ctor_or_dtor || st.contains('{');
                    if !has_disallowed_expr
                        && looks_like_def_head
                        && !is_c_ctrl_kw(first_before)
                        && !clean.is_empty()
                        && clean.chars().all(|c| is_ident_char(c) || c == ':')
                        && !is_c_ctrl_kw(clean)
                        && (st.contains('{') || st.ends_with(')') || before.contains("::") || header_proto_ok)
                    {
                        let short = clean.rsplit("::").next().unwrap_or(clean);
                        if !short.is_empty() && !is_c_ctrl_kw(short) {
                            return Some((clean.to_string(), true));
                        }
                    }
                }
            }
        }
        "metal" | "cu" | "cuh" => {
            if let Some(r) = t.strip_prefix("kernel void ").or_else(|| t.strip_prefix("[[kernel]] void ")).or_else(|| t.strip_prefix("__global__ void ")) {
                return first_ident(r).map(|s| (s.to_string(), true));
            }
            if let Some(r) = t.strip_prefix("struct ") {
                return first_ident(r).map(|s| (s.to_string(), false));
            }
        }
        _ => {}
    }
    None
}

fn strip_quoted_literals(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut in_q: Option<char> = None;
    let mut esc = false;
    for c in line.chars() {
        if let Some(q) = in_q {
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == q {
                in_q = None;
            }
        } else if c == '"' {
            in_q = Some('"');
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out
}

fn detect_sync_tag(line: &str) -> Option<&'static str> {
    let trimmed = line.trim_start();
    if trimmed.starts_with('#') || trimmed.starts_with("//") || trimmed.starts_with("use ") || trimmed.starts_with("import ") || trimmed.starts_with("from ") {
        return None;
    }
    let stripped = strip_quoted_literals(trimmed);
    let low = stripped.to_lowercase();
    if low.contains("lock_guard") || low.contains("unique_lock") || low.contains("shared_lock")
        || low.contains(".lock(") || low.contains(".rlock(") || low.contains(".unlock(")
        || low.contains(".acquire(") || low.contains("lock.release(") || low.contains("mutex.release(")
        || low.contains("sem.release(") || low.contains("asyncio.lock")
        || low.contains("rwlock<") || low.contains("rwlock::") || low.contains("::rwlock")
        || low.contains("sync.rwlock") || low.contains("create_new(")
    {
        Some("lock")
    } else if low.contains("std::mutex") || low.contains("std::shared_mutex") || low.contains("pthread_mutex")
        || low.contains("sync.mutex") || low.contains("sync.rwmutex") || low.contains("threading.lock")
        || low.contains("threading.rlock") || low.contains("mutex::new") || low.contains("mutex<")
    {
        Some("mutex")
    } else if low.contains("condition_variable") || low.contains("threading.condition") || low.contains("sync.cond")
        || low.contains("condvar") || low.contains(".notify(") || low.contains(".notify_all(") || low.contains(".wait(")
        || low.contains("threading.event") || low.contains("asyncio.event") || low.contains(".set()")
        || low.contains("sync.waitgroup") || low.contains("asyncio.barrier") || low.contains("sync.once")
    {
        Some("cond/event")
    } else if low.contains("std::atomic") || low.contains("atomic.") || low.contains("memory_order_")
        || low.contains("atomicusize") || low.contains("atomicbool") || low.contains("atomicu64")
        || low.contains("ordering::relaxed") || low.contains("ordering::acquire") || low.contains("ordering::release")
        || low.contains("ordering::acqrel") || low.contains("ordering::seqcst")
    {
        Some("atomic")
    } else if low.contains("fsync(") || low.contains("fdatasync(") || low.contains(".sync()") || low.contains("o_sync")
        || low.contains("o_dsync") || low.contains("f_nocache") || low.contains("read_exact_at(") || low.contains("write_all_at(")
    {
        Some("fsync/durability")
    } else if low.contains("create_task(") || low.contains("asyncio.gather") || low.contains("asyncio.shield")
        || low.contains("all_tasks(") || low.contains("thread::spawn") || low.contains("thread::scope") || low.contains("mpsc::")
    {
        Some("thread/task")
    } else if low.contains("make(chan ") || low.contains("<-chan ") || low.contains("chan<- ") || low.contains("context.withcancel") {
        Some("go/chan")
    } else {
        None
    }
}

fn push_unique_edge(g: &mut OntologyGraph, src: String, rel: String, dst: String, anchor: String, note: String) -> bool {
    if let Some(existing) = g.edges.iter_mut().find(|e| e.src == src && e.rel == rel && e.dst == dst) {
        if !anchor.is_empty() { existing.anchor = anchor; }
        if !note.is_empty() { existing.note = note; }
        return false;
    }
    g.edges.push(Edge { src, rel, dst, anchor, note, raw_code: false });
    true
}

/// Extract `(optional_qualifier, ident)` for each call site `...ident(` on a line.
fn strip_line_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_q: Option<u8> = None;
    let mut esc = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_q {
            if esc { esc = false; }
            else if b == b'\\' { esc = true; }
            else if b == q { in_q = None; }
        } else if b == b'"' || b == b'\'' {
            in_q = Some(b);
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            return &line[..i];
        } else if b == b'#' {
            return &line[..i];
        }
        i += 1;
    }
    line
}

/// E.g., `SnapshotContextBuilder::Build(` -> `(Some("SnapshotContextBuilder"), "Build")`
///       `self.mgr.snapshot(` -> `(Some("mgr"), "snapshot")`
fn extract_called_sites(raw_line: &str) -> Vec<(Option<&str>, &str)> {
    let line = strip_line_comment(raw_line);
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut attr_depth = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'[' && i + 1 < bytes.len() && bytes[i + 1] == b'[' {
            attr_depth += 1;
            i += 2;
            continue;
        }
        if attr_depth > 0 {
            if bytes[i] == b']' && i + 1 < bytes.len() && bytes[i + 1] == b']' {
                attr_depth -= 1;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if bytes[i] == b'(' && i > 0 {
            let mut j = i;
            while j > 0 && bytes[j - 1] == b' ' { j -= 1; }
            let end = j;
            while j > 0 && (bytes[j - 1].is_ascii_alphanumeric() || bytes[j - 1] == b'_') {
                j -= 1;
            }
            if end > j {
                let ident = &line[j..end];
                let is_scope_qual = j >= 2 && &bytes[j - 2..j] == b"::";
                let allow_scoped_ctor = is_scope_qual && matches!(ident, "new" | "open" | "default");
                if ident.len() >= 3
                    && (!is_common_kw(ident) || allow_scoped_ctor)
                    && !ident.as_bytes()[0].is_ascii_digit()
                {
                    // Check for `Qual::ident` or `recv.ident` or `recv->ident`
                    let mut qual: Option<&str> = None;
                    let qend = if j >= 2 && &bytes[j - 2..j] == b"::" {
                        Some(j - 2)
                    } else if j >= 2 && &bytes[j - 2..j] == b"->" {
                        Some(j - 2)
                    } else if j >= 1 && bytes[j - 1] == b'.' {
                        Some(j - 1)
                    } else {
                        None
                    };
                    if let Some(qe) = qend {
                        let mut qs = qe;
                        while qs > 0 && (bytes[qs - 1].is_ascii_alphanumeric() || bytes[qs - 1] == b'_') {
                            qs -= 1;
                        }
                        if qe > qs {
                            let q = &line[qs..qe];
                            if q != "self" && q != "this" && q != "std" {
                                qual = Some(q);
                            }
                        }
                    }
                    out.push((qual, ident));
                }
            }
        }
        i += 1;
    }
    out
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IngestStats {
    pub files: usize,
    pub symbols: usize,
    pub call_edges: usize,
    pub import_edges: usize,
    pub sync_sites: usize,
    pub relocated: usize,
    pub staled: usize,
}

fn path_has_skip_dir(rel: &str) -> bool {
    Path::new(rel)
        .components()
        .any(|c| c.as_os_str().to_str().map(is_skip_dir).unwrap_or(false))
}

pub fn ingest_code_from_source(g: &mut OntologyGraph, view: &dyn SourceView, quiet: bool) -> Result<IngestStats, String> {
    let mut manifest = view.manifest()?;
    manifest.sort();
    manifest.dedup();

    let mut entries: Vec<(String, String, String, String)> = Vec::new();
    let mut skipped_non_code: Vec<String> = Vec::new();
    let mut skipped_non_code_all: Vec<String> = Vec::new();
    let mut skipped_non_code_paths: BTreeSet<String> = BTreeSet::new();
    let mut skipped_non_code_total = 0usize;
    for raw_rel in manifest {
        let rel = raw_rel.replace('\\', "/").trim_start_matches("./").to_string();
        if rel.is_empty() || path_has_skip_dir(&rel) {
            continue;
        }
        let ext = Path::new(&rel).extension().and_then(|s| s.to_str()).unwrap_or("").to_string();
        if !is_anchorable_repo_file(&rel, &ext) {
            continue;
        }
        let txt = if is_code_ext(&ext) {
            match view.read(&rel) {
                Ok(t) => t,
                Err(e) if e.contains("binary file skipped") || e.to_ascii_lowercase().contains("utf-8") => {
                    skipped_non_code_total += 1;
                    skipped_non_code_paths.insert(rel.clone());
                    let entry = format!("{rel}(binary)");
                    skipped_non_code_all.push(entry.clone());
                    if skipped_non_code.len() < 16 {
                        skipped_non_code.push(entry);
                    }
                    continue;
                }
                Err(e) => return Err(e),
            }
        } else {
            match view.read(&rel) {
                Ok(t) if t.len() <= 256 * 1024 => t,
                Ok(t) => {
                    skipped_non_code_total += 1;
                    skipped_non_code_paths.insert(rel.clone());
                    let entry = format!("{rel}(oversized:{}B)", t.len());
                    skipped_non_code_all.push(entry.clone());
                    if skipped_non_code.len() < 16 {
                        skipped_non_code.push(entry);
                    }
                    continue;
                }
                Err(_) => {
                    skipped_non_code_total += 1;
                    skipped_non_code_paths.insert(rel.clone());
                    let entry = format!("{rel}(unreadable)");
                    skipped_non_code_all.push(entry.clone());
                    if skipped_non_code.len() < 16 {
                        skipped_non_code.push(entry);
                    }
                    continue;
                }
            }
        };
        let anchor_path = match view.host_root() {
            Some(hr) if hr.is_file() => hr.to_string_lossy().to_string(),
            Some(hr) => hr.join(&rel).to_string_lossy().to_string(),
            None => rel.clone(),
        };
        entries.push((anchor_path, rel, ext, txt));
    }
    if skipped_non_code.is_empty() {
        g.meta.remove("skipped_non_code");
        g.meta.remove("skipped_non_code_all");
    } else {
        let extra = skipped_non_code_total.saturating_sub(skipped_non_code.len());
        let summary = if extra > 0 {
            format!("{}, ... (+{extra} more)", skipped_non_code.join(", "))
        } else {
            skipped_non_code.join(", ")
        };
        g.meta.insert("skipped_non_code".into(), summary);
        g.meta.insert("skipped_non_code_all".into(), skipped_non_code_all.join("\n"));
    }

    let root_label = view.root_label();
    let is_single_file = view.host_root().map(|p| p.is_file()).unwrap_or(false);
    if !root_label.is_empty() && !is_single_file {
        g.meta.entry("baseline_root".into()).or_insert(root_label);
    }
    if !is_single_file {
        let live_rels: BTreeSet<&str> = entries.iter().map(|(_, rel, _, _)| rel.as_str()).collect();
        let mut deleted_anchors: Vec<String> = Vec::new();
        for (id, a) in &g.anchors {
            if a.iso_date.is_empty()
                && !live_rels.contains(id.as_str())
                && !skipped_non_code_paths.contains(id.as_str())
            {
                deleted_anchors.push(format!("{id}(deleted)"));
            }
        }
        deleted_anchors.sort();
        if deleted_anchors.is_empty() {
            g.meta.remove("pruned_deleted_anchors");
        } else {
            let cap = deleted_anchors.len().min(16);
            let extra = deleted_anchors.len().saturating_sub(cap);
            let mut summary = deleted_anchors[..cap].join(", ");
            if extra > 0 {
                summary.push_str(&format!(", ... (+{extra} more)"));
            }
            g.meta.insert("pruned_deleted_anchors".into(), summary);
        }
        // Prune deleted/stale anchors on full-dir code refresh (never mix code anchors and bank anchors).
        g.anchors.retain(|id, _| live_rels.contains(id.as_str()));
        g.nodes.retain(|_, n| !is_raw_code_node(n));
        g.edges.retain(|e| !is_raw_code_edge(e));
        g.meta.remove("bank_root");
        g.meta.remove("bank_fingerprint");
        g.meta.insert("vault_kind".into(), "code".into());
    }

    ingest_code_entries(g, &entries, Some(view), quiet)
}

fn cmd_ingest_code(g: &mut OntologyGraph, target: &Path) -> Result<(), String> {
    let root = fs::canonicalize(target).unwrap_or_else(|_| target.to_path_buf());
    if root.is_dir() {
        let view = FsSourceView::new(&root);
        ingest_code_from_source(g, &view, false)?;
        return Ok(());
    }
    if !root.is_file() {
        return Err(format!("path not found: {}", target.display()));
    }
    let rel = root.file_name().and_then(|s| s.to_str()).unwrap_or("file").to_string();
    let ext = root.extension().and_then(|s| s.to_str()).unwrap_or("").to_string();
    let txt = fs::read_to_string(&root).map_err(|e| format!("read {}: {e}", root.display()))?;
    let entries = vec![(root.to_string_lossy().to_string(), rel, ext, txt)];
    ingest_code_entries(g, &entries, None, false)?;
    Ok(())
}

fn sym_prefix_for(rel: &str, stem_counts: &HashMap<String, usize>) -> String {
    let p = Path::new(rel);
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("file");
    if stem_counts.get(stem).copied().unwrap_or(0) > 1 {
        let without_ext = match rel.rsplit_once('.') {
            Some((base, _)) if !base.is_empty() => base,
            _ => rel,
        };
        without_ext.to_string()
    } else {
        stem.to_string()
    }
}

fn ingest_code_entries(
    g: &mut OntologyGraph,
    entries: &[(String, String, String, String)],
    source: Option<&dyn SourceView>,
    quiet: bool,
) -> Result<IngestStats, String> {
    let mut syms = 0usize;
    let mut syncs = 0usize;
    let mut import_edges = 0usize;
    let mut bare_to_nids: HashMap<String, Vec<String>> = HashMap::new();
    // Package-level Go var/const symbols for cross-file reference tracking (ident -> Vec<(nid, rel_file)>)
    let mut go_var_nids: HashMap<String, Vec<(String, String)>> = HashMap::new();
    let mut basename_to_rel: HashMap<String, Vec<String>> = HashMap::new();
    let mut stem_to_rel: HashMap<String, Vec<String>> = HashMap::new();
    let mut stem_counts: HashMap<String, usize> = HashMap::new();
    let mut rel_set: HashSet<String> = HashSet::new();
    // Per-file Python alias map: alias_ident -> target bare symbol or stem
    let mut file_aliases: HashMap<String, HashMap<String, (String, Option<String>)>> = HashMap::new();

    for (_, rel, _, _) in entries {
        let rp = Path::new(rel);
        let bname = rp.file_name().and_then(|s| s.to_str()).unwrap_or(rel).to_string();
        let stem = rp.file_stem().and_then(|s| s.to_str()).unwrap_or(rel).to_string();
        basename_to_rel.entry(bname).or_default().push(rel.clone());
        stem_to_rel.entry(stem.clone()).or_default().push(rel.clone());
        *stem_counts.entry(stem).or_insert(0) += 1;
        rel_set.insert(rel.clone());
    }

    // O(1) edge deduplication set during ingestion (avoids O(E^2) linear scans on large repos).
    let mut edge_keys: HashSet<(String, String, String)> = g
        .edges
        .iter()
        .map(|e| (e.src.clone(), e.rel.clone(), e.dst.clone()))
        .collect();
    let mut add_edge_fast = |g: &mut OntologyGraph, src: String, rel: String, dst: String, anchor: String, note: String| -> bool {
        let key = (src.clone(), rel.clone(), dst.clone());
        if edge_keys.insert(key) {
            g.edges.push(Edge { src, rel, dst, anchor, note, raw_code: true });
            true
        } else {
            false
        }
    };

    // Pass 1: Anchors, Symbols, Sync/Lock sites, and Includes/Imports/Aliases
    for (anchor_path, rel, ext, txt) in entries {
        g.anchors.insert(
            rel.clone(),
            Anchor { id: rel.clone(), raw_date: String::new(), iso_date: String::new(), path: anchor_path.clone() },
        );
        if !is_code_ext(ext) {
            continue;
        }
        let spref = sym_prefix_for(rel, &stem_counts);
        let is_c_like = matches!(ext.as_str(), "c" | "cc" | "cpp" | "cxx" | "h" | "hpp" | "hh");
        let mut cur_class: Option<String> = None;
        let mut brace_depth: i32 = 0;
        let mut rust_cfg_test_pending = false;
        let mut rust_test_mod_depth: Option<i32> = None;
        let mut pending_rust_test_attr = false;
        let mut cpp_scopes: Vec<(String, bool, i32)> = Vec::new();
        let mut cpp_pending_type: Option<(String, bool)> = None;
        let mut go_block_paren_depth: i32 = 0;
        let mut go_prev_continued = false;

        let masked = (ext == "rs").then(|| crate::native_graph::rust_code(txt));
        let code = masked.as_deref().unwrap_or(txt);
        for (li, (line, code_line)) in txt.lines().zip(code.lines()).enumerate() {
            let lno = li + 1;
            let t = code_line.trim();
            let stripped_code = crate::native_graph::strip_code_literals_and_comments(code_line, ext);
            let st = stripped_code.trim();
            let opens = st.chars().filter(|&c| c == '{').count() as i32;
            let closes = st.chars().filter(|&c| c == '}').count() as i32;

            // Track Rust inline `#[cfg(test)]` modules & `#[test]` functions so they count as test callers.
            if ext == "rs" {
                if st.contains("#[cfg(test)]") {
                    rust_cfg_test_pending = true;
                }
                if st.contains("#[test]")
                    || st.contains("#[tokio::test]")
                    || st.contains("#[async_std::test]")
                    || st.contains("#[rstest]")
                {
                    pending_rust_test_attr = true;
                }
                if rust_cfg_test_pending && opens > 0 && !st.starts_with('#') {
                    rust_test_mod_depth = Some(brace_depth);
                    rust_cfg_test_pending = false;
                }
            }

            // Track C/C++ class/struct access specifiers (`class` defaults private, `struct` defaults public).
            if is_c_like {
                if let Some((pname, is_pub)) = cpp_pending_type.take() {
                    if opens > 0 {
                        cpp_scopes.push((pname, is_pub, brace_depth));
                    } else if !st.is_empty() && !st.ends_with(';') {
                        cpp_pending_type = Some((pname, is_pub));
                    }
                }
                if st == "public:" || st.starts_with("public:") {
                    if let Some(top) = cpp_scopes.last_mut() {
                        top.1 = true;
                    }
                } else if st == "private:" || st.starts_with("private:") || st == "protected:" || st.starts_with("protected:") {
                    if let Some(top) = cpp_scopes.last_mut() {
                        top.1 = false;
                    }
                }
            }

            // C/C++ #include "..."
            if let Some(rest) = t.strip_prefix("#include \"") {
                if let Some(inc) = rest.split('"').next() {
                    let inc_base = Path::new(inc).file_name().and_then(|s| s.to_str()).unwrap_or(inc);
                    if let Some(targets) = basename_to_rel.get(inc_base) {
                        for dst_rel in targets {
                            if dst_rel != rel && add_edge_fast(g, format!("file:{rel}"), "imports".into(), format!("file:{dst_rel}"), format!("{rel}:L{lno}"), String::new()) {
                                import_edges += 1;
                            }
                        }
                    }
                }
            } else if ext == "py" {
                // Python `from <mod> import <sym> [as <alias>]` or `import <mod> [as <alias>]` (filter to `.py` targets only!)
                let rel_dir = Path::new(rel).parent().and_then(|p| p.to_str()).unwrap_or("");
                if let Some(rest) = t.strip_prefix("from ") {
                    if let Some((mod_part, imp_part)) = rest.split_once(" import ") {
                        let raw_mod = mod_part.trim();
                        let dots = raw_mod.chars().take_while(|&c| c == '.').count();
                        let mod_clean = &raw_mod[dots..];
                        let mod_last = mod_clean.rsplit('.').next().unwrap_or(mod_clean);
                        let mut matched_exact = false;
                        if dots > 0 {
                            let mut parts: Vec<&str> = if rel_dir.is_empty() { vec![] } else { rel_dir.split('/').collect() };
                            let up = dots.saturating_sub(1).min(parts.len());
                            parts.truncate(parts.len() - up);
                            let base_dir = parts.join("/");
                            let mut cands = Vec::new();
                            if !mod_clean.is_empty() {
                                let mp = mod_clean.replace('.', "/");
                                if base_dir.is_empty() {
                                    cands.push(format!("{mp}.py"));
                                    cands.push(format!("{mp}/__init__.py"));
                                } else {
                                    cands.push(format!("{base_dir}/{mp}.py"));
                                    cands.push(format!("{base_dir}/{mp}/__init__.py"));
                                }
                            } else {
                                for item in imp_part.split(',') {
                                    let orig = item.split(" as ").next().unwrap_or(item).trim().trim_matches(|c| c == '(' || c == ')');
                                    if !orig.is_empty() && orig != "*" {
                                        if base_dir.is_empty() {
                                            cands.push(format!("{orig}.py"));
                                            cands.push(format!("{orig}/__init__.py"));
                                        } else {
                                            cands.push(format!("{base_dir}/{orig}.py"));
                                            cands.push(format!("{base_dir}/{orig}/__init__.py"));
                                        }
                                    }
                                }
                            }
                            for cand in cands {
                                if cand != *rel && rel_set.contains(&cand) {
                                    matched_exact = true;
                                    if add_edge_fast(g, format!("file:{rel}"), "imports".into(), format!("file:{cand}"), format!("{rel}:L{lno}"), String::new()) {
                                        import_edges += 1;
                                    }
                                }
                            }
                        } else if !mod_clean.is_empty() {
                            let mp = mod_clean.replace('.', "/");
                            for cand in [format!("{mp}.py"), format!("{mp}/__init__.py")] {
                                if cand != *rel && rel_set.contains(&cand) {
                                    matched_exact = true;
                                    if add_edge_fast(g, format!("file:{rel}"), "imports".into(), format!("file:{cand}"), format!("{rel}:L{lno}"), String::new()) {
                                        import_edges += 1;
                                    }
                                }
                            }
                            for item in imp_part.split(',') {
                                let orig = item.split(" as ").next().unwrap_or(item).trim().trim_matches(|c| c == '(' || c == ')');
                                if !orig.is_empty() && orig != "*" {
                                    for cand in [format!("{mp}/{orig}.py"), format!("{mp}/{orig}/__init__.py")] {
                                        if cand != *rel && rel_set.contains(&cand) {
                                            matched_exact = true;
                                            if add_edge_fast(g, format!("file:{rel}"), "imports".into(), format!("file:{cand}"), format!("{rel}:L{lno}"), String::new()) {
                                                import_edges += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if !matched_exact && !mod_last.is_empty() {
                            if let Some(targets) = stem_to_rel.get(mod_last) {
                                for dst_rel in targets {
                                    if dst_rel != rel
                                        && dst_rel.ends_with(".py")
                                        && add_edge_fast(g, format!("file:{rel}"), "imports".into(), format!("file:{dst_rel}"), format!("{rel}:L{lno}"), String::new())
                                    {
                                        import_edges += 1;
                                    }
                                }
                            }
                        }
                        for item in imp_part.split(',') {
                            let item = item.trim();
                            if let Some((orig, alias)) = item.split_once(" as ") {
                                let o = orig.trim().to_string();
                                let a = alias.trim().to_string();
                                if !a.is_empty() && !o.is_empty() {
                                    file_aliases.entry(rel.clone()).or_default().insert(a, (mod_last.to_string(), Some(o)));
                                }
                            }
                        }
                    }
                } else if let Some(rest) = t.strip_prefix("import ") {
                    for item in rest.split(',') {
                        let item = item.trim();
                        let (mod_p, alias_p) = if let Some((m, a)) = item.split_once(" as ") {
                            (m.trim(), Some(a.trim()))
                        } else {
                            (item, None)
                        };
                        let mp = mod_p.replace('.', "/");
                        let mut matched_exact = false;
                        for cand in [format!("{mp}.py"), format!("{mp}/__init__.py")] {
                            if cand != *rel && rel_set.contains(&cand) {
                                matched_exact = true;
                                if add_edge_fast(g, format!("file:{rel}"), "imports".into(), format!("file:{cand}"), format!("{rel}:L{lno}"), String::new()) {
                                    import_edges += 1;
                                }
                            }
                        }
                        let mod_last = mod_p.rsplit('.').next().unwrap_or(mod_p);
                        if !matched_exact {
                            if let Some(targets) = stem_to_rel.get(mod_last) {
                                for dst_rel in targets {
                                    if dst_rel != rel
                                        && dst_rel.ends_with(".py")
                                        && add_edge_fast(g, format!("file:{rel}"), "imports".into(), format!("file:{dst_rel}"), format!("{rel}:L{lno}"), String::new())
                                    {
                                        import_edges += 1;
                                    }
                                }
                            }
                        }
                        if let Some(a) = alias_p {
                            file_aliases.entry(rel.clone()).or_default().insert(a.to_string(), (mod_last.to_string(), None));
                        }
                    }
                }
            } else if ext == "rs" {
                let mut target_mod: Option<&str> = None;
                let mut is_mod_decl = false;
                if let Some(r) = t.strip_prefix("mod ").or_else(|| t.strip_prefix("pub mod ")).or_else(|| t.strip_prefix("pub(crate) mod ")) {
                    if r.contains(';') {
                        target_mod = first_ident(r);
                        is_mod_decl = true;
                    }
                } else if let Some(r) = t.strip_prefix("use crate::").or_else(|| t.strip_prefix("use super::")).or_else(|| t.strip_prefix("pub use crate::")) {
                    target_mod = first_ident(r);
                }
                if let Some(m) = target_mod {
                    let parent = Path::new(rel).parent().and_then(|p| p.to_str()).unwrap_or("");
                    let cur_stem = Path::new(rel).file_stem().and_then(|s| s.to_str()).unwrap_or("");
                    let mut local_cands = Vec::new();
                    if parent.is_empty() {
                        local_cands.push(format!("{m}.rs"));
                        local_cands.push(format!("{m}/mod.rs"));
                        if cur_stem != "lib" && cur_stem != "main" && cur_stem != "mod" {
                            local_cands.push(format!("{cur_stem}/{m}.rs"));
                            local_cands.push(format!("{cur_stem}/{m}/mod.rs"));
                        }
                    } else {
                        local_cands.push(format!("{parent}/{m}.rs"));
                        local_cands.push(format!("{parent}/{m}/mod.rs"));
                        if cur_stem != "lib" && cur_stem != "main" && cur_stem != "mod" {
                            local_cands.push(format!("{parent}/{cur_stem}/{m}.rs"));
                            local_cands.push(format!("{parent}/{cur_stem}/{m}/mod.rs"));
                        }
                    }
                    let mut matched_local = false;
                    for cand in local_cands {
                        if cand != *rel && rel_set.contains(&cand) {
                            matched_local = true;
                            if add_edge_fast(g, format!("file:{rel}"), "imports".into(), format!("file:{cand}"), format!("{rel}:L{lno}"), String::new()) {
                                import_edges += 1;
                            }
                        }
                    }
                    if !matched_local && !is_mod_decl {
                        let mod_suffix = format!("/{m}/mod.rs");
                        if let Some(targets) = stem_to_rel.get(m) {
                            for dst_rel in targets {
                                if dst_rel != rel
                                    && dst_rel.ends_with(".rs")
                                    && add_edge_fast(g, format!("file:{rel}"), "imports".into(), format!("file:{dst_rel}"), format!("{rel}:L{lno}"), String::new())
                                {
                                    import_edges += 1;
                                }
                            }
                        }
                        if let Some(mod_targets) = basename_to_rel.get("mod.rs") {
                            for dst_rel in mod_targets {
                                if dst_rel != rel
                                    && (dst_rel.ends_with(&mod_suffix) || dst_rel == &format!("{m}/mod.rs"))
                                    && add_edge_fast(g, format!("file:{rel}"), "imports".into(), format!("file:{dst_rel}"), format!("{rel}:L{lno}"), String::new())
                                {
                                    import_edges += 1;
                                }
                            }
                        }
                    }
                }
            } else if (ext == "ts" || ext == "tsx" || ext == "js" || ext == "jsx" || ext == "mjs") && t.starts_with("import ") {
                if let Some(pos) = t.find(" from ") {
                    let spec = t[pos + 6..].trim().trim_end_matches(';').trim_matches(|c| c == '\'' || c == '"');
                    if spec.starts_with('.') {
                        let base_stem = Path::new(spec).file_stem().and_then(|s| s.to_str()).unwrap_or("");
                        for candidate_ext in ["ts", "tsx", "js", "mjs"] {
                            let cand_file = format!("{base_stem}.{candidate_ext}");
                            if let Some(targets) = basename_to_rel.get(&cand_file) {
                                if targets.len() == 1 && &targets[0] != rel {
                                    if add_edge_fast(g, format!("file:{rel}"), "imports".into(), format!("file:{}", targets[0]), format!("{rel}:L{lno}"), String::new()) {
                                        import_edges += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Concurrency / sync / ordering / durability sites (production code only — stripped of strings & comments)
            if !is_test_path(rel) && rust_test_mod_depth.is_none() {
                if let Some(tag) = detect_sync_tag(st) {
                    if syncs < 450 {
                        let sid = format!("sync:{spref}:L{lno}");
                        g.nodes.insert(
                            sid.clone(),
                            Node {
                                id: sid,
                                kind: "sync_site".into(),
                                value: format!("[{tag}] {}", line.trim().chars().take(120).collect::<String>()),
                                anchor: format!("{rel}:L{lno}"),
                                date: String::new(),
                                status: "VERIFIED".into(),
                                proof: String::new(),
                                hash: fnv1a_12(line),
                            },
                        );
                        syncs += 1;
                    }
                }
            }

            // Track Python class scope so methods become `Class::method` for receiver disambiguation
            if ext == "py" {
                if !line.starts_with(' ') && !line.starts_with('\t') {
                    if let Some(r) = t.strip_prefix("class ") {
                        cur_class = first_ident(r).map(|s| s.to_string());
                    } else if t.starts_with("def ") || t.starts_with("async def ") {
                        cur_class = None;
                    }
                }
            }

            let cpp_public_scope = cpp_scopes.last().map(|(_, p, _)| *p).unwrap_or(true);
            let mut extracted = extract_symbol(ext, code_line);
            let mut is_go_pkg_var_const = ext == "go"
                && !line.starts_with(' ')
                && !line.starts_with('\t')
                && (t.starts_with("var ") || t.starts_with("const "))
                && extracted.is_some();
            if ext == "go" {
                let p_opens = st.chars().filter(|&c| c == '(').count() as i32;
                let p_closes = st.chars().filter(|&c| c == ')').count() as i32;
                if go_block_paren_depth > 0 {
                    if brace_depth == 0
                        && go_block_paren_depth == 1
                        && !go_prev_continued
                        && extracted.is_none()
                        && !st.is_empty()
                        && !st.starts_with(')')
                        && !st.starts_with("//")
                    {
                        if let Some(id) = first_ident(st) {
                            let after_id = st[id.len()..].trim_start();
                            let looks_like_decl_rhs = after_id.is_empty()
                                || after_id.starts_with('=')
                                || after_id.starts_with(',')
                                || after_id.starts_with('*')
                                || after_id.starts_with('[')
                                || after_id.starts_with("map[")
                                || after_id.starts_with("func(")
                                || after_id.starts_with("chan ")
                                || after_id.starts_with("struct")
                                || after_id.starts_with("interface")
                                || after_id.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
                            if id != "_" && !is_common_kw(id) && looks_like_decl_rhs {
                                extracted = Some((id.to_string(), false));
                                is_go_pkg_var_const = true;
                            }
                        }
                    }
                    go_block_paren_depth = (go_block_paren_depth + p_opens - p_closes).max(0);
                } else if brace_depth == 0
                    && !line.starts_with(' ')
                    && !line.starts_with('\t')
                    && (st == "var (" || st == "const (" || st.starts_with("var (") || st.starts_with("const ("))
                {
                    go_block_paren_depth = (p_opens - p_closes).max(0);
                    go_prev_continued = false;
                } else if !st.is_empty() {
                    go_prev_continued = st.ends_with('=')
                        || st.ends_with(',')
                        || st.ends_with('+')
                        || st.ends_with('-')
                        || st.ends_with("||")
                        || st.ends_with("&&")
                        || st.ends_with('(')
                        || st.ends_with('[');
                }
                if go_block_paren_depth > 0 && !(st == "var (" || st == "const (" || st.starts_with("var (") || st.starts_with("const (")) && !st.is_empty() {
                    go_prev_continued = st.ends_with('=')
                        || st.ends_with(',')
                        || st.ends_with('+')
                        || st.ends_with('-')
                        || st.ends_with("||")
                        || st.ends_with("&&")
                        || st.ends_with('(')
                        || st.ends_with('[');
                }
            }
            if let Some((mut sym_name, callable)) = extracted {
                if ext == "py" && callable && (line.starts_with("    ") || line.starts_with('\t')) {
                    if let Some(ref cls) = cur_class {
                        sym_name = format!("{cls}::{sym_name}");
                    }
                } else if is_c_like && callable && !sym_name.contains("::") {
                    if let Some((cls, _, _)) = cpp_scopes.last() {
                        sym_name = format!("{cls}::{sym_name}");
                    }
                } else if is_c_like && !callable {
                    let is_struct_decl = st.starts_with("struct ");
                    if opens > 0 {
                        cpp_scopes.push((sym_name.clone(), is_struct_decl, brace_depth));
                    } else if !st.ends_with(';') {
                        cpp_pending_type = Some((sym_name.clone(), is_struct_decl));
                    }
                }
                let bare = sym_name.rsplit("::").next().unwrap_or(&sym_name).to_string();
                let nid = format!("sym:{spref}::{sym_name}");
                let is_inline_test = ext == "rs" && (pending_rust_test_attr || rust_test_mod_depth.is_some());
                if ext == "rs" && callable {
                    pending_rust_test_attr = false;
                }
                if !g.nodes.contains_key(&nid) {
                    let is_py_pub_method = ext == "py"
                        && callable
                        && !is_test_path(rel)
                        && cur_class.as_deref().is_some_and(|c| !c.starts_with('_'))
                        && !bare.starts_with('_');
                    let is_pub = !is_inline_test
                        && (is_py_pub_method
                            || crate::native_graph::is_public_entry_line(rel, ext, line, cpp_public_scope));
                    let proof_tag = if is_inline_test {
                        "TEST_FN".into()
                    } else if is_pub {
                        "PUBLIC_ENTRY".into()
                    } else {
                        String::new()
                    };
                    g.nodes.insert(
                        nid.clone(),
                        Node {
                            id: nid.clone(),
                            kind: "symbol".into(),
                            value: format!("{rel}:L{lno}"),
                            anchor: format!("{rel}:L{lno}"),
                            date: String::new(),
                            status: "VERIFIED".into(),
                            proof: proof_tag,
                            hash: fnv1a_12(line),
                        },
                    );
                    if is_go_pkg_var_const {
                        go_var_nids.entry(bare.clone()).or_default().push((nid.clone(), rel.clone()));
                    }
                    bare_to_nids.entry(bare).or_default().push(nid);
                    syms += 1;
                }
            } else if ext == "rs" && !st.is_empty() && !st.starts_with('#') {
                pending_rust_test_attr = false;
            }

            brace_depth += opens - closes;
            if brace_depth < 0 {
                brace_depth = 0;
            }
            if let Some(td) = rust_test_mod_depth {
                if brace_depth <= td {
                    rust_test_mod_depth = None;
                }
            }
            while cpp_scopes.last().is_some_and(|(_, _, d)| brace_depth <= *d) {
                cpp_scopes.pop();
            }
        }
    }

    // Pass 2: Qualified & alias-aware O(tokens) call-edge scan with ambiguity & inferred notes
    let mut pass1_imports: HashSet<(String, String)> = HashSet::new();
    for e in &g.edges {
        if e.rel == "imports" {
            let sf = e.src.strip_prefix("file:").unwrap_or(&e.src).to_string();
            let df = e.dst.strip_prefix("file:").unwrap_or(&e.dst).to_string();
            pass1_imports.insert((sf, df));
        }
    }
    let mut call_edges = 0usize;
    let mut gpu_edge_idx: HashMap<(String, String), usize> = HashMap::new();
    for (_, rel, ext, txt) in entries {
        let spref = sym_prefix_for(rel, &stem_counts);
        let is_c_like = matches!(ext.as_str(), "c" | "cc" | "cpp" | "cxx" | "h" | "hpp" | "hh");
        let aliases = file_aliases.get(rel);
        let mut cur_class: Option<String> = None;
        let mut cur_fn: Option<String> = None;
        let mut brace_depth: i32 = 0;
        let mut cpp_scopes: Vec<(String, i32)> = Vec::new();
        let mut cpp_pending_type: Option<String> = None;
        let mut go_fn_locals: HashSet<String> = HashSet::new();

        let masked = (ext == "rs").then(|| crate::native_graph::rust_code(txt));
        let code = masked.as_deref().unwrap_or(txt);
        for (li, (line, code_line)) in txt.lines().zip(code.lines()).enumerate() {
            let t = code_line.trim();
            let stripped_code = crate::native_graph::strip_code_literals_and_comments(code_line, ext);
            let st = stripped_code.trim();
            let opens = st.chars().filter(|&c| c == '{').count() as i32;
            let closes = st.chars().filter(|&c| c == '}').count() as i32;

            if is_c_like {
                if let Some(pname) = cpp_pending_type.take() {
                    if opens > 0 {
                        cpp_scopes.push((pname, brace_depth));
                    } else if !st.is_empty() && !st.ends_with(';') {
                        cpp_pending_type = Some(pname);
                    }
                }
            }
            if ext == "py" && !line.starts_with(' ') && !line.starts_with('\t') {
                if let Some(r) = t.strip_prefix("class ") {
                    cur_class = first_ident(r).map(|s| s.to_string());
                } else if t.starts_with("def ") || t.starts_with("async def ") {
                    cur_class = None;
                }
            }
            let mut scan_body_line: Option<&str> = Some(code_line);
            if let Some((mut sym_name, callable)) = extract_symbol(ext, code_line) {
                if callable {
                    if ext == "py" && (line.starts_with("    ") || line.starts_with('\t')) {
                        if let Some(ref cls) = cur_class {
                            sym_name = format!("{cls}::{sym_name}");
                        }
                    } else if is_c_like && !sym_name.contains("::") {
                        if let Some((cls, _)) = cpp_scopes.last() {
                            sym_name = format!("{cls}::{sym_name}");
                        }
                    }
                    cur_fn = Some(format!("sym:{spref}::{sym_name}"));
                    if ext == "go" {
                        go_fn_locals.clear();
                    }
                    // Handle single-line bodies like `fn test_x() { app_id(); }` by scanning after `{` (or `=>`).
                    scan_body_line = code_line
                        .find('{')
                        .map(|p| &code_line[p + 1..])
                        .or_else(|| code_line.find("=>").map(|p| &code_line[p + 2..]));
                } else if is_c_like {
                    if opens > 0 {
                        cpp_scopes.push((sym_name, brace_depth));
                    } else if !st.ends_with(';') {
                        cpp_pending_type = Some(sym_name);
                    }
                    scan_body_line = None;
                } else if ext == "go" && brace_depth == 0 {
                    // Top-level Go `var`/`const`/`type` closes any prior function scope so package initializers
                    // are never misattributed to the preceding function!
                    cur_fn = None;
                    go_fn_locals.clear();
                    scan_body_line = None;
                }
            } else if ext == "go"
                && brace_depth == 0
                && !line.starts_with(' ')
                && !line.starts_with('\t')
                && (t.starts_with("var ") || t.starts_with("const ") || t.starts_with("type "))
            {
                cur_fn = None;
                go_fn_locals.clear();
                scan_body_line = None;
            }
            if let (Some(ref src), Some(body_line)) = (&cur_fn, scan_body_line) {
                // Rust/host -> GPU shader PSO dispatch edge extraction (`pso("k_...")`, `go(..., "k_...", ...)`)
                if ext == "rs" && (body_line.contains("pso(") || body_line.contains(".go(") || body_line.contains(".go_rows(")) {
                    let code_part = strip_line_comment(&line[line.len() - body_line.len()..]);
                    if code_part.contains("pso(\"") || code_part.contains(".go(") || code_part.contains(".go_rows(") {
                        let mut rest = code_part;
                        while let Some(q1) = rest.find('"') {
                            let after = &rest[q1 + 1..];
                            let Some(q2) = after.find('"') else { break; };
                            let lit = &after[..q2];
                            if !lit.is_empty() && lit.chars().all(is_ident_char) {
                                if let Some(targets) = bare_to_nids.get(lit) {
                                    for dst in targets {
                                        if dst != src {
                                            let site_l = format!("L{}", li + 1);
                                            let mut dmeta = String::new();
                                            let tail_same = &after[q2 + 1..];
                                            let mut scan_line = tail_same.to_string();
                                            if !scan_line.contains('(') || !code_part.contains(".go(") {
                                                for nxt in txt.lines().skip(li + 1).take(14) {
                                                    if nxt.contains("pso(\"") { break; }
                                                    if let Some(pos_d) = nxt.find(".dispatch(") {
                                                        scan_line = nxt[pos_d + ".dispatch(".len()..].to_string();
                                                        break;
                                                    }
                                                }
                                            }
                                            if let Some(lp) = scan_line.find('(') {
                                                let mut depth = 0i32;
                                                let mut end_idx = None;
                                                for (ci, ch) in scan_line[lp..].char_indices() {
                                                    if ch == '(' { depth += 1; }
                                                    else if ch == ')' {
                                                        depth -= 1;
                                                        if depth == 0 { end_idx = Some(lp + ci); break; }
                                                    }
                                                }
                                                if let Some(rp) = end_idx {
                                                    let grid_s = scan_line[lp..=rp].trim();
                                                    let after_g = scan_line[rp + 1..].trim_start_matches(|c: char| c == ',' || c.is_whitespace());
                                                    let tg_tok: String = after_g.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
                                                    if grid_s.contains(',') && !tg_tok.is_empty() {
                                                        dmeta = format!("grid={grid_s} tg={tg_tok}");
                                                    }
                                                }
                                            }
                                            let note_val = if dmeta.is_empty() { "gpu_dispatch".into() } else { format!("gpu_dispatch[{dmeta}]") };
                                            let gpu_key = (src.clone(), dst.clone());
                                            if let Some(&eidx) = gpu_edge_idx.get(&gpu_key) {
                                                let ex = &mut g.edges[eidx];
                                                if !ex.anchor.split(',').any(|tok| tok.ends_with(&site_l)) {
                                                    ex.anchor.push(',');
                                                    ex.anchor.push_str(&site_l);
                                                }
                                                if !dmeta.is_empty() && !ex.note.contains(&dmeta) {
                                                    if ex.note.ends_with(']') {
                                                        ex.note.pop();
                                                        ex.note.push_str("; ");
                                                        ex.note.push_str(&dmeta);
                                                        ex.note.push(']');
                                                    } else {
                                                        ex.note = format!("gpu_dispatch[{dmeta}]");
                                                    }
                                                }
                                            } else if add_edge_fast(g, src.clone(), "calls".into(), dst.clone(), format!("{rel}:{site_l}"), note_val) {
                                                gpu_edge_idx.insert(gpu_key, g.edges.len() - 1);
                                                call_edges += 1;
                                            }
                                        }
                                    }
                                }
                            }
                            rest = &after[q2 + 1..];
                        }
                    }
                }
                // Keep literal PSO names above, but never treat a quoted DSL/test example as a call.
                let code = crate::native_graph::strip_code_literals_and_comments(body_line, ext);
                for (qual_opt, ident) in extract_called_sites(&code) {
                    // Check Python alias expansion (`_step_a(...)` -> `_stage_a::_run`)
                    let (lookup_qual, lookup_ident): (Option<String>, String) = if let Some(amap) = aliases {
                        if let Some((target_mod, target_sym)) = amap.get(ident) {
                            (Some(target_mod.clone()), target_sym.clone().unwrap_or_else(|| ident.to_string()))
                        } else if let Some(q) = qual_opt {
                            if let Some((target_mod, _)) = amap.get(q) {
                                (Some(target_mod.clone()), ident.to_string())
                            } else {
                                (Some(q.to_string()), ident.to_string())
                            }
                        } else {
                            (None, ident.to_string())
                        }
                    } else {
                        (qual_opt.map(|s| s.to_string()), ident.to_string())
                    };

                    if let Some(raw_targets) = bare_to_nids.get(&lookup_ident) {
                        let src_fam = lang_family(ext);
                        let targets: Vec<&String> = raw_targets
                            .iter()
                            .filter(|nid| {
                                g.nodes.get(nid.as_str()).is_some_and(|dn| {
                                    let dfile = dn.anchor.split(":L").next().unwrap_or(&dn.anchor);
                                    let dext = Path::new(dfile).extension().and_then(|s| s.to_str()).unwrap_or("");
                                    lang_family(dext) == src_fam
                                })
                            })
                            .collect();
                        if targets.is_empty() {
                            continue;
                        }
                        // Prefer `super::` / unqualified same-file match first, else qualified match (`Class::Method` / `stem::...`).
                        let file_prefix = format!("{rel}:");
                        let (narrowed, matched_by_qual_or_local): (Vec<&String>, bool) = if lookup_qual.as_deref() == Some("super") {
                            let same_file: Vec<&String> = targets
                                .iter()
                                .copied()
                                .filter(|nid| g.nodes.get(nid.as_str()).is_some_and(|dn| dn.anchor.starts_with(&file_prefix)))
                                .collect();
                            if !same_file.is_empty() { (same_file, true) } else { (targets, false) }
                        } else if let Some(ref q) = lookup_qual {
                            let ql = q.to_lowercase();
                            let exact: Vec<&String> = targets
                                .iter()
                                .copied()
                                .filter(|nid| {
                                    let nl = nid.to_lowercase();
                                    nl.contains(&format!("::{ql}::"))
                                        || nl.starts_with(&format!("sym:{ql}::"))
                                        || nl.contains(&format!("/{ql}::"))
                                        || nl.contains(&format!("sym:{ql}/"))
                                })
                                .collect();
                            if !exact.is_empty() {
                                (exact, true)
                            } else {
                                // Same-file Rust `Type::new(...)` / method call ONLY when `q` is actually a type/symbol
                                // declared in that same file (so `Arc::new` / `Vec::new` NEVER falsely credit `AstEditTool::new`!).
                                let same_file_defines_q = ext == "rs"
                                    && g.nodes.values().any(|dn| {
                                        dn.kind == "symbol"
                                            && dn.anchor.starts_with(&file_prefix)
                                            && dn.id.ends_with(&format!("::{q}"))
                                    });
                                let same_file: Vec<&String> = if same_file_defines_q {
                                    targets
                                        .iter()
                                        .copied()
                                        .filter(|nid| g.nodes.get(nid.as_str()).is_some_and(|dn| dn.anchor.starts_with(&file_prefix)))
                                        .collect()
                                } else {
                                    Vec::new()
                                };
                                if same_file.len() == 1 {
                                    (same_file, true)
                                } else if matches!(lookup_ident.as_str(), "new" | "open" | "default") {
                                    // Never fall back to unrelated `fn new()` defs for `Vec::new()` / `Arc::new()`!
                                    (Vec::new(), false)
                                } else {
                                    (targets, false)
                                }
                            }
                        } else {
                            let same_file: Vec<&String> = targets
                                .iter()
                                .copied()
                                .filter(|nid| g.nodes.get(nid.as_str()).is_some_and(|dn| dn.anchor.starts_with(&file_prefix)))
                                .collect();
                            if same_file.len() == 1 { (same_file, true) } else { (targets, false) }
                        };

                        if narrowed.len() <= 3 {
                            let narrowed_len = narrowed.len();
                            for dst in narrowed {
                                if dst == src {
                                    continue;
                                }
                                let dfile = g
                                    .nodes
                                    .get(dst.as_str())
                                    .map(|dn| dn.anchor.split(":L").next().unwrap_or(&dn.anchor))
                                    .unwrap_or("");
                                let same_file_dst = dfile == rel.as_str();
                                let imported_dst = pass1_imports.contains(&(rel.clone(), dfile.to_string()));
                                let same_go_pkg = ext == "go"
                                    && Path::new(rel).parent() == Path::new(dfile).parent();
                                fn rust_pkg_root(p: &str) -> &str {
                                    if let Some((pre, _)) = p.split_once("/src/") {
                                        pre
                                    } else if let Some((pre, _)) = p.split_once("/tests/") {
                                        pre
                                    } else if p.starts_with("src/") || p.starts_with("tests/") {
                                        "."
                                    } else {
                                        ""
                                    }
                                }
                                let same_rust_crate = ext == "rs" && {
                                    let rp = rust_pkg_root(rel);
                                    let dp = rust_pkg_root(dfile);
                                    !rp.is_empty() && rp == dp
                                };
                                let py_unproven_attr = ext == "py"
                                    && lookup_qual.is_some()
                                    && !matched_by_qual_or_local;
                                let note = if narrowed_len > 1 {
                                    format!("ambiguous({} defs)", narrowed_len)
                                } else if py_unproven_attr
                                    || (!same_file_dst && !matched_by_qual_or_local && !imported_dst && !same_go_pkg && !same_rust_crate)
                                {
                                    "inferred:bare_call".to_string()
                                } else {
                                    String::new()
                                };
                                if add_edge_fast(g, src.clone(), "calls".into(), dst.clone(), format!("{rel}:L{}", li + 1), note) {
                                    call_edges += 1;
                                }
                            }
                        }
                    }
                }
                if ext == "go" && !go_var_nids.is_empty() {
                    // Record Go function-local declarations (`a, b := ...`, `var x ...`, `const x ...`)
                    // so subsequent references in the same function are not misattributed to package globals.
                    let trim_code = code.trim();
                    if let Some((lhs, _)) = trim_code.split_once(":=") {
                        for part in lhs.split(',') {
                            if let Some(id) = first_ident(part) {
                                if id != "_" {
                                    go_fn_locals.insert(id.to_string());
                                }
                            }
                        }
                    } else if let Some(rest) = trim_code.strip_prefix("var ").or_else(|| trim_code.strip_prefix("const ")) {
                        if let Some(id) = first_ident(rest) {
                            if id != "_" {
                                go_fn_locals.insert(id.to_string());
                            }
                        }
                    }
                    let src_dir = Path::new(rel).parent();
                    let mut idx = 0usize;
                    let cb = code.as_bytes();
                    while idx < cb.len() {
                        if (cb[idx].is_ascii_alphabetic() || cb[idx] == b'_')
                            && (idx == 0 || !(cb[idx - 1].is_ascii_alphanumeric() || cb[idx - 1] == b'_' || cb[idx - 1] == b'.'))
                        {
                            let start = idx;
                            idx += 1;
                            while idx < cb.len() && (cb[idx].is_ascii_alphanumeric() || cb[idx] == b'_') {
                                idx += 1;
                            }
                            let tok = &code[start..idx];
                            if !go_fn_locals.contains(tok) {
                                if let Some(cands) = go_var_nids.get(tok) {
                                    let same_pkg: Vec<&(String, String)> = cands
                                        .iter()
                                        .filter(|(_, dfile)| dfile != rel && Path::new(dfile).parent() == src_dir)
                                        .collect();
                                    if same_pkg.len() == 1 {
                                        let (dst_nid, _) = same_pkg[0];
                                        if dst_nid != src
                                            && add_edge_fast(
                                                g,
                                                src.clone(),
                                                "references".into(),
                                                dst_nid.clone(),
                                                format!("{rel}:L{}", li + 1),
                                                String::new(),
                                            )
                                        {
                                            call_edges += 1;
                                        }
                                    }
                                }
                            }
                        } else {
                            idx += 1;
                        }
                    }
                }
            }
            brace_depth = (brace_depth + opens - closes).max(0);
            while cpp_scopes.last().is_some_and(|(_, d)| brace_depth <= *d) {
                cpp_scopes.pop();
            }
        }
    }

    // Pass 3: Native compiler/AST toolchain enrichment FIRST (cargo metadata, python ast, go list, operator-pinned ts)
    // so cross-package native import edges are already present before async_boundary pairing!
    if let Some(root) = source.and_then(|v| v.host_root()).filter(|p| p.is_dir()) {
        let existing_files: BTreeSet<String> = entries.iter().map(|(_, rel, _, _)| rel.clone()).collect();
        let tc = crate::native_graph::harvest_native_toolchains(root, &existing_files);
        let (merged_syms, merged_imports, merged_calls) = crate::native_graph::merge_toolchain_facts(g, &tc);
        syms += merged_syms;
        import_edges += merged_imports;
        call_edges += merged_calls;
    } else {
        g.meta.remove("native_toolchains");
        g.meta.remove("adapter_diagnostics");
    }

    // Pass 4: Explicit async/concurrency/channel/lock boundary edges across imported or same-dir sibling files
    let mut connected_files: HashSet<(String, String)> = HashSet::new();
    for e in &g.edges {
        if e.rel == "imports" {
            let sf = e.src.strip_prefix("file:").unwrap_or(&e.src).to_string();
            let df = e.dst.strip_prefix("file:").unwrap_or(&e.dst).to_string();
            if sf != df {
                connected_files.insert((sf.clone(), df.clone()));
                connected_files.insert((df, sf));
            }
        }
    }

    let mut resource_sites: BTreeMap<String, Vec<(String, String, usize)>> = BTreeMap::new();
    for (_, rel, ext, txt) in entries {
        if is_test_path(rel) {
            continue;
        }
        for (tag, res, lno, _) in crate::native_graph::extract_async_interactions(ext, txt) {
            resource_sites.entry(res).or_default().push((rel.clone(), tag, lno));
        }
    }
    let is_generic_local_res = |r: &str| -> bool {
        matches!(
            r.to_ascii_lowercase().as_str(),
            "lock" | "shared_lock" | "shared" | "mutex" | "rwlock" | "guard" | "cpp_mutex" | "py_lock" | "worker_task" | "mu" | "mtx"
        )
    };
    let mut async_seen: HashSet<(String, String, String)> = HashSet::new();
    for (res, sites) in resource_sites {
        // Directional channel payload-type pairing (`Sender<DomainType>` -> `Receiver<DomainType>` across renamed/wrapped endpoints).
        if let Some(domain_ty) = res.strip_prefix("type:") {
            let senders: BTreeSet<&str> = sites
                .iter()
                .filter(|(_, tag, _)| tag == "CHAN_TYPE_SEND")
                .map(|(f, _, _)| f.as_str())
                .collect();
            let recvs: BTreeSet<&str> = sites
                .iter()
                .filter(|(_, tag, _)| tag == "CHAN_TYPE_RECV")
                .map(|(f, _, _)| f.as_str())
                .collect();
            if senders.len() <= 8 && recvs.len() <= 8 {
                for fa in &senders {
                    for fb in &recvs {
                        if fa == fb {
                            continue;
                        }
                        let related = connected_files.contains(&(fa.to_string(), fb.to_string()))
                            || Path::new(fa).parent() == Path::new(fb).parent();
                        if !related {
                            continue;
                        }
                        let lno = sites
                            .iter()
                            .find(|(f, tag, _)| f == fa && tag == "CHAN_TYPE_SEND")
                            .map(|(_, _, l)| *l)
                            .unwrap_or(1);
                        let src_e = format!("file:{fa}");
                        let dst_e = format!("file:{fb}");
                        let note_e = format!("chan_type:{domain_ty}");
                        if async_seen.insert((src_e.clone(), dst_e.clone(), note_e.clone())) {
                            g.edges.push(Edge {
                                src: src_e,
                                rel: "async_boundary".into(),
                                dst: dst_e,
                                anchor: format!("{fa}:L{lno}"),
                                note: note_e,
                                raw_code: true,
                            });
                        }
                    }
                }
            }
            // Undirected Python Queue[DomainType] annotations: pair deterministically (fa < fb) as `inferred_queue_type:<T>`.
            let queues: Vec<&str> = sites
                .iter()
                .filter(|(_, tag, _)| tag == "CHAN_TYPE_QUEUE")
                .map(|(f, _, _)| f.as_str())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            if queues.len() >= 2 && queues.len() <= 8 {
                for i in 0..queues.len() {
                    for j in (i + 1)..queues.len() {
                        let (fa, fb) = (queues[i], queues[j]);
                        let related = connected_files.contains(&(fa.to_string(), fb.to_string()))
                            || Path::new(fa).parent() == Path::new(fb).parent();
                        if !related {
                            continue;
                        }
                        let lno = sites
                            .iter()
                            .find(|(f, tag, _)| f == fa && tag == "CHAN_TYPE_QUEUE")
                            .map(|(_, _, l)| *l)
                            .unwrap_or(1);
                        let src_e = format!("file:{fa}");
                        let dst_e = format!("file:{fb}");
                        let note_e = format!("inferred_queue_type:{domain_ty}");
                        if async_seen.insert((src_e.clone(), dst_e.clone(), note_e.clone())) {
                            g.edges.push(Edge {
                                src: src_e,
                                rel: "async_boundary".into(),
                                dst: dst_e,
                                anchor: format!("{fa}:L{lno}"),
                                note: note_e,
                                raw_code: true,
                            });
                        }
                    }
                }
            }
            continue;
        }
        let distinct_files: BTreeSet<&str> = sites.iter().map(|(f, _, _)| f.as_str()).collect();
        let all_send_only = !sites.is_empty() && sites.iter().all(|(_, t, _)| t == "CHAN_SEND");
        let all_recv_only = !sites.is_empty() && sites.iter().all(|(_, t, _)| t == "CHAN_RECV");
        let mut emitted_cross = false;
        if !is_generic_local_res(&res) && !all_send_only && !all_recv_only && distinct_files.len() >= 2 && distinct_files.len() <= 8 {
            let files_vec: Vec<&str> = distinct_files.into_iter().collect();
            for i in 0..files_vec.len() {
                for j in (i + 1)..files_vec.len() {
                    let fa = files_vec[i];
                    let fb = files_vec[j];
                    // Never emit a peer-to-peer `shared:{res}` edge when BOTH files only send (or both only recv) (Dogfood P2).
                    let fa_tags: Vec<&str> = sites.iter().filter(|(f, _, _)| f == fa).map(|(_, t, _)| t.as_str()).collect();
                    let fb_tags: Vec<&str> = sites.iter().filter(|(f, _, _)| f == fb).map(|(_, t, _)| t.as_str()).collect();
                    let both_send_only = !fa_tags.is_empty()
                        && !fb_tags.is_empty()
                        && fa_tags.iter().all(|t| *t == "CHAN_SEND")
                        && fb_tags.iter().all(|t| *t == "CHAN_SEND");
                    let both_recv_only = !fa_tags.is_empty()
                        && !fb_tags.is_empty()
                        && fa_tags.iter().all(|t| *t == "CHAN_RECV")
                        && fb_tags.iter().all(|t| *t == "CHAN_RECV");
                    if both_send_only || both_recv_only {
                        continue;
                    }
                    let related = connected_files.contains(&(fa.to_string(), fb.to_string()))
                        || Path::new(fa).parent() == Path::new(fb).parent();
                    if !related {
                        continue;
                    }
                    let lno = sites.iter().find(|(f, _, _)| f == fa).map(|(_, _, l)| *l).unwrap_or(1);
                    let src_e = format!("file:{fa}");
                    let dst_e = format!("file:{fb}");
                    let note_e = format!("shared:{res}");
                    if async_seen.insert((src_e.clone(), dst_e.clone(), note_e.clone())) {
                        g.edges.push(Edge {
                            src: src_e,
                            rel: "async_boundary".into(),
                            dst: dst_e,
                            anchor: format!("{fa}:L{lno}"),
                            note: note_e,
                            raw_code: true,
                        });
                        emitted_cross = true;
                    }
                }
            }
        }
        if !emitted_cross {
            // Single-file (or unconnected) spawn/channel/lock site: make explicit per-file async boundaries visible.
            let mut per_file: BTreeMap<&str, Vec<(&str, usize)>> = BTreeMap::new();
            for (f, tag, lno) in &sites {
                per_file.entry(f.as_str()).or_default().push((tag.as_str(), *lno));
            }
            for (fa, fsites) in per_file {
                let has_multi_role = fsites.iter().any(|(t, _)| *t == "SPAWN")
                    || (fsites.iter().any(|(t, _)| *t == "CHAN_SEND")
                        && fsites.iter().any(|(t, _)| *t == "CHAN_RECV"));
                if has_multi_role {
                    let (tag, lno) = fsites[0];
                    let src_e = format!("file:{fa}");
                    let dst_e = format!("async:{res}");
                    let note_e = format!("{tag}:{res}");
                    if async_seen.insert((src_e.clone(), dst_e.clone(), note_e.clone())) {
                        g.edges.push(Edge {
                            src: src_e,
                            rel: "async_boundary".into(),
                            dst: dst_e,
                            anchor: format!("{fa}:L{lno}"),
                            note: note_e,
                            raw_code: true,
                        });
                    }
                }
            }
        }
    }

    // Build an in-memory snapshot of the already-read entries so baseline scanning & anchor refresh
    // operate atomically on the exact same bytes without issuing a second `SourceView::read`.
    let mut snap = crate::MemorySourceView::new(g.meta.get("baseline_root").cloned().unwrap_or_default());
    for (_, rel, _, txt) in entries {
        snap.insert(rel.clone(), txt.clone());
    }
    let snap_ref: Option<&dyn SourceView> = if source.is_some() { Some(&snap) } else { None };
    let allow_host_meta = source.map(|v| v.host_root().is_some()).unwrap_or(true);
    save_baseline_if_absent_with_source(g, snap_ref, allow_host_meta);
    let (relocated, staled) = refresh_working_anchors_with_source(g, snap_ref);
    if !quiet {
        println!(
            "INGESTED_CODE {} files, {} symbols, {} call_edges, {} import_edges, {} sync_sites (anchors: {} relocated, {} stale)",
            entries.len(),
            syms,
            call_edges,
            import_edges,
            syncs,
            relocated,
            staled
        );
    }
    Ok(IngestStats {
        files: entries.len(),
        symbols: syms,
        call_edges,
        import_edges,
        sync_sites: syncs,
        relocated,
        staled,
    })
}

fn centered_excerpt(line: &str, needle: &str, max_chars: usize) -> String {
    let chars: Vec<char> = line.chars().collect();
    if chars.len() <= max_chars {
        return line.to_string();
    }
    let low_chars: Vec<char> = line.to_lowercase().chars().collect();
    let n_chars: Vec<char> = needle.to_lowercase().chars().collect();
    let pos = if !n_chars.is_empty() && low_chars.len() >= n_chars.len() {
        (0..=low_chars.len() - n_chars.len())
            .find(|&i| low_chars[i..i + n_chars.len()] == n_chars[..])
            .unwrap_or(0)
    } else {
        0
    };
    let half = max_chars / 2;
    let start = pos.saturating_sub(half).min(chars.len().saturating_sub(max_chars));
    let end = (start + max_chars).min(chars.len());
    let mut s = String::new();
    if start > 0 { s.push_str("..."); }
    s.extend(&chars[start..end]);
    if end < chars.len() { s.push_str("..."); }
    s
}

fn contains_term(haystack: &str, needle: &str, word_boundary: bool) -> bool {
    if needle.is_empty() {
        return false;
    }
    if !word_boundary {
        return haystack.contains(needle);
    }
    let mut start = 0usize;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let end = abs + needle.len();
        let left_ok = haystack[..abs].chars().next_back().map_or(true, |c| !(c.is_alphanumeric() || c == '_'));
        let right_ok = haystack[end..].chars().next().map_or(true, |c| !(c.is_alphanumeric() || c == '_'));
        if left_ok && right_ok {
            return true;
        }
        let step = haystack[abs..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
        start = abs + step;
        if start >= haystack.len() {
            break;
        }
    }
    false
}

fn cmd_find(g: &mut OntologyGraph, query: &str, match_all: bool, user_only: bool, file_filter: Option<&str>, word_only: bool, case_sensitive: bool) {
    cmd_find_with_source(g, query, match_all, user_only, file_filter, word_only, case_sensitive, None, false);
}

fn cmd_find_with_source(
    g: &mut OntologyGraph,
    query: &str,
    match_all: bool,
    user_only: bool,
    file_filter: Option<&str>,
    word_only: bool,
    case_sensitive: bool,
    source: Option<&dyn SourceView>,
    quiet: bool,
) {
    let norm = |s: &str| if case_sensitive { s.to_string() } else { s.to_lowercase() };
    let alts: Vec<String> = query
        .split('|')
        .map(|s| norm(s.trim()))
        .filter(|s| !s.is_empty())
        .collect();
    let terms: Vec<String> = norm(query)
        .split_whitespace()
        .filter(|t| !t.is_empty())
        .map(|s| s.to_string())
        .collect();
    let ff = file_filter.map(|s| s.to_lowercase());
    let mut hits = Vec::new();
    let mut read_errors: Vec<String> = Vec::new();
    let mut scanned = 0usize;
    for a in g.anchors.values() {
        if let Some(ref fsub) = ff {
            if !a.id.to_lowercase().contains(fsub.as_str()) {
                continue;
            }
        }
        let (txt, base_lno) = if let Some(view) = source {
            match view.read_anchor_slice(a) {
                Ok(pair) => pair,
                Err(e) => {
                    read_errors.push(format!("{} ({e})", a.id));
                    continue;
                }
            }
        } else {
            match read_anchor_slice(&a.path) {
                Ok(pair) => pair,
                Err(e) => {
                    read_errors.push(format!("{} ({e})", a.id));
                    continue;
                }
            }
        };
        scanned += 1;
        let mut cur_role = "user";
        for (li, line) in txt.lines().enumerate() {
            if li == 0 && line.starts_with("=== ") { continue; }
            let hay = norm(line);
            if let Some(r) = detect_speaker_role(line) { cur_role = r; }
            if user_only && cur_role != "user" { continue; }
            let matched_term = if alts.len() > 1 {
                alts.iter().find(|alt| contains_term(&hay, alt.as_str(), word_only)).cloned()
            } else if match_all {
                terms.iter().all(|t| contains_term(&hay, t.as_str(), word_only)).then(|| terms.first().cloned().unwrap_or_default())
            } else if !alts.is_empty() && contains_term(&hay, &alts[0], word_only) {
                Some(alts[0].clone())
            } else if terms.len() > 1 && terms.iter().all(|t| contains_term(&hay, t.as_str(), word_only)) {
                terms.first().cloned()
            } else {
                None
            };
            if let Some(mterm) = matched_term {
                let snip = centered_excerpt(line, &mterm, 220);
                let role_tag = if !a.iso_date.is_empty() {
                    if cur_role == "user" { "USER" } else { "ASST" }
                } else {
                    "CODE"
                };
                hits.push((a.iso_date.clone(), a.id.clone(), a.raw_date.clone(), base_lno + li, role_tag, snip));
            }
        }
    }
    hits.sort_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)).then(x.3.cmp(&y.3)));
    let tag = if user_only { format!("{query} [user-only]") } else { query.to_string() };
    // Never record a zero-hit search certificate when ANY anchor failed to read!
    if read_errors.is_empty() || !hits.is_empty() {
        g.searches.push(SearchLog { query: tag, hits: hits.len() });
    }
    if quiet {
        return;
    }
    if hits.is_empty() {
        if !read_errors.is_empty() {
            let sample = read_errors.iter().take(5).cloned().collect::<Vec<_>>().join(", ");
            println!(
                "INCOMPLETE_SCAN (0 hits for {:?}{} in {}/{} readable anchors; {} unreadable: {}; ZERO_HITS suppressed)",
                query,
                if user_only { " [user-only]" } else { "" },
                scanned,
                scanned + read_errors.len(),
                read_errors.len(),
                sample
            );
        } else {
            println!("NOT_FOUND (0 hits for {:?}{} across {} anchors)", query, if user_only { " [user-only]" } else { "" }, g.anchors.len());
        }
    } else {
        println!("FOUND {} hits for {:?}{}:", hits.len(), query, if user_only { " [user-only]" } else { "" });
        for (iso, eid, raw, lno, role, snip) in hits.iter().take(40) {
            if !iso.is_empty() {
                println!("  [{eid}:L{lno} | {iso} ({raw}) | {role}] {snip}");
            } else {
                println!("  [{eid}:L{lno}] {snip}");
            }
        }
        if hits.len() > 40 {
            println!("  ... ({} more hits omitted)", hits.len() - 40);
        }
        if !read_errors.is_empty() {
            let sample = read_errors.iter().take(5).cloned().collect::<Vec<_>>().join(", ");
            println!("WARNING: INCOMPLETE_SCAN ({} unreadable anchor(s): {})", read_errors.len(), sample);
        }
    }
}

fn cmd_show(g: &OntologyGraph, anchor_id: &str, user_only: bool, lines_spec: Option<&str>, source: Option<&dyn SourceView>) -> Result<(), String> {
    let out = show_anchor_to_string_with_source(g, anchor_id, user_only, lines_spec, source)?;
    print!("{out}");
    Ok(())
}

/// Render an episode or file anchor to a string (zero stdout side effects) for native library callers.
pub fn show_anchor_to_string(
    g: &OntologyGraph,
    anchor_id: &str,
    user_only: bool,
    lines_spec: Option<&str>,
) -> Result<String, String> {
    show_anchor_to_string_with_source(g, anchor_id, user_only, lines_spec, None)
}

/// Render an episode or file anchor using an explicit [`SourceView`] when provided (never bypassing it to host disk).
pub fn show_anchor_to_string_with_source(
    g: &OntologyGraph,
    anchor_id: &str,
    user_only: bool,
    lines_spec: Option<&str>,
    source: Option<&dyn SourceView>,
) -> Result<String, String> {
    let a = resolve_anchor(g, anchor_id).ok_or_else(|| format!("unknown or ambiguous anchor: {anchor_id}"))?;
    let (txt, base_lno) = if let Some(view) = source {
        view.read_anchor_slice(a)?
    } else {
        read_anchor_slice(&a.path).map_err(|e| format!("read {}: {e}", a.path))?
    };
    let (lo, hi) = if let Some(sp) = lines_spec {
        let mut p = sp.split(|c| c == ':' || c == '-');
        let a: usize = p.next().and_then(|s| s.parse().ok()).unwrap_or(base_lno);
        let b: usize = p.next().and_then(|s| s.parse().ok()).unwrap_or(a + 60);
        (a, b)
    } else {
        (base_lno, base_lno + 119)
    };
    let mut out = String::new();
    if !a.iso_date.is_empty() {
        out.push_str(&format!("SHOW [{} | {} ({})]:\n", a.id, a.iso_date, a.raw_date));
    } else {
        out.push_str(&format!("SHOW [{} | lines {}..={}]:\n", a.id, lo, hi));
    }
    let mut cur_role = "user";
    let mut shown = 0usize;
    for (li, line) in txt.lines().enumerate() {
        let lno = base_lno + li;
        if let Some(r) = detect_speaker_role(line) { cur_role = r; }
        if lno < lo || lno > hi { continue; }
        if li > 0 && user_only && cur_role != "user" { continue; }
        out.push_str(&format!("  L{lno}: {line}\n"));
        shown += 1;
        if shown >= 120 { break; }
    }
    Ok(out)
}

/// Compact chronological table of contents across logical memory-bank episodes (`ask outline`).
/// Extracts each episode's `(episode_id, iso_date)` and first user turn snippet (preserving both head
/// and tail when longer than `max_chars` so trailing disclosures like "By the way..." stay visible).
/// Bounded to the newest `limit` logical episodes (default 80) for constant-cost scanning on large banks.
pub fn outline_memory_with_source(
    g: &OntologyGraph,
    source: Option<&dyn SourceView>,
    limit: usize,
    max_chars: usize,
) -> Result<String, String> {
    let eff_limit = if limit == 0 { 80 } else { limit.min(200) };
    let eff_chars = if max_chars == 0 { 220 } else { max_chars.clamp(60, 400) };

    let mut ordered_anchors: Vec<&Anchor> = g.anchors.values().collect();
    ordered_anchors.sort_by(|a, b| {
        let (la, pa) = a
            .id
            .split_once("#p")
            .map(|(l, p)| (l, p.parse::<usize>().unwrap_or(1)))
            .unwrap_or((a.id.as_str(), 1));
        let (lb, pb) = b
            .id
            .split_once("#p")
            .map(|(l, p)| (l, p.parse::<usize>().unwrap_or(1)))
            .unwrap_or((b.id.as_str(), 1));
        a.iso_date.cmp(&b.iso_date).then(la.cmp(lb)).then(pa.cmp(&pb))
    });

    // Keep first part of each logical episode (preserving chronological order).
    let mut logical: Vec<(&str, &Anchor)> = Vec::new();
    let mut seen_logical: HashSet<String> = HashSet::new();
    for a in ordered_anchors {
        let lid = a.id.split_once("#p").map(|(l, _)| l).unwrap_or(a.id.as_str());
        let key = format!("{}|{}", a.iso_date, lid);
        if seen_logical.insert(key) {
            logical.push((lid, a));
        }
    }

    let total = logical.len();
    let start = total.saturating_sub(eff_limit);
    let slice = &logical[start..];

    let clip_head_tail = |s: &str, cap: usize| -> String {
        let chars: Vec<char> = s.chars().collect();
        if chars.len() <= cap {
            return s.to_string();
        }
        let head = (cap * 45) / 100;
        let tail = cap.saturating_sub(head + 5);
        let h: String = chars[..head].iter().collect();
        let t: String = chars[chars.len().saturating_sub(tail)..].iter().collect();
        format!("{} ... {}", h.trim_end(), t.trim_start())
    };

    let strip_user_prefix = |line: &str| -> String {
        let t = line.trim();
        let low = t.to_lowercase();
        if let Some(pos) = low.find("] user:") {
            return t[pos + 7..].trim().to_string();
        }
        if let Some(rest) = t.strip_prefix("user:").or_else(|| t.strip_prefix("USER:")).or_else(|| t.strip_prefix("User:")) {
            return rest.trim().to_string();
        }
        if let Some(pos) = low.find("user]:") {
            return t[pos + 6..].trim().to_string();
        }
        t.to_string()
    };

    let mut out = format!("OUTLINE ({}/{} episodes):\n", slice.len(), total);
    let mut read_errors = 0usize;
    for &(lid, a) in slice {
        let txt = match if let Some(view) = source {
            view.read_anchor_slice(a).map(|(t, _)| t)
        } else {
            read_anchor_slice(&a.path).map(|(t, _)| t).map_err(|e| e.to_string())
        } {
            Ok(t) => t,
            Err(_) => {
                read_errors += 1;
                continue;
            }
        };
        let mut cur_role = "";
        let mut snippet = String::new();
        for line in txt.lines() {
            let t = line.trim();
            if t.is_empty() || (t.starts_with("=== ") && t.ends_with(" ===")) {
                continue;
            }
            if let Some(r) = detect_speaker_role(t) {
                cur_role = r;
                if r == "user" {
                    let body = strip_user_prefix(t);
                    if !body.is_empty() {
                        snippet = body;
                        break;
                    }
                }
                continue;
            }
            if cur_role == "user" || cur_role.is_empty() {
                snippet = t.to_string();
                break;
            }
        }
        let clean = clip_head_tail(&snippet, eff_chars);
        let date_tag = if a.iso_date.is_empty() { "undated" } else { a.iso_date.as_str() };
        out.push_str(&format!("  [{lid} | {date_tag}] {clean}\n"));
    }
    if read_errors > 0 {
        out.push_str(&format!("WARNING: {read_errors} episode(s) unreadable\n"));
    }
    Ok(out)
}

fn parse_swarm_ep_entry<'a>(k: &'a str, v: &'a str) -> Option<(&'a str, &'a str, &'a str, &'a str, &'a str, &'a str, &'a str)> {
    let rest = k.strip_prefix("ep:")?;
    let (seq, ep_id) = rest.split_once(':')?;
    let (hdr, body) = v.split_once('\n').unwrap_or((v, ""));
    let mut parts = hdr.splitn(4, '|');
    let role = parts.next().unwrap_or("swarm");
    let status = parts.next().unwrap_or("LOG");
    let scope = parts.next().unwrap_or("");
    let title = parts.next().unwrap_or("");
    Some((seq, ep_id, role, status, scope, title, body))
}

/// Record a lossless 0-context swarm episode (Architect round, Cold Sheriff critique,
/// Builder `L2Handle` completion/dead-end, or Witness trace) inside `g.meta["ep:<seq>:<id>"]`.
pub fn record_swarm_episode(
    g: &mut OntologyGraph,
    ep_id: &str,
    role: &str,
    status: &str,
    scope: &str,
    title: &str,
    body: &str,
) -> Result<String, String> {
    let clean_id = ep_id.trim().trim_start_matches('@');
    if clean_id.is_empty() {
        return Err("swarm episode id cannot be empty".into());
    }
    let clean_role = if role.trim().is_empty() { "swarm" } else { role.trim() };
    let clean_status = if status.trim().is_empty() { "LOG" } else { status.trim() };
    let clean_scope = scope.trim().replace('|', "/").replace('\n', " ");
    let clean_title = title.trim().replace('|', "/").replace('\n', " ");

    // Idempotent update if an episode with the same `ep_id` already exists; else allocate next seq.
    let existing_key = g
        .meta
        .keys()
        .find(|k| k.starts_with("ep:") && k.rsplit_once(':').map(|(_, id)| id == clean_id).unwrap_or(false))
        .cloned();
    let key = if let Some(k) = existing_key {
        k
    } else {
        let next_seq = g
            .meta
            .get("ep_seq")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0)
            + 1;
        g.meta.insert("ep_seq".into(), next_seq.to_string());
        format!("ep:{next_seq:04}:{clean_id}")
    };
    let val = format!("{clean_role}|{clean_status}|{clean_scope}|{clean_title}\n{body}");
    g.meta.insert(key.clone(), val);

    // Mirror builder / dead-end episodes into `l2:<scope>:<ep_id>` for slice handoff visibility.
    if !clean_scope.is_empty()
        && (clean_role.eq_ignore_ascii_case("builder")
            || clean_status.to_ascii_uppercase().starts_with("DEAD_END"))
    {
        let l2_summary = if clean_title.is_empty() {
            format!("[{clean_status}] {ep_id}")
        } else {
            format!("[{clean_status}] {clean_title}")
        };
        g.meta.insert(format!("l2:{clean_scope}:{clean_id}"), l2_summary);
    }
    Ok(key)
}

/// Apply an explicit mandatory disposition to a Sheriff obligation node (`kind == "obligation"`).
///
/// Honesty Lattice invariant (P0-1): textual dispositions can NEVER manufacture `CERTIFIED` status;
/// only the verifier (`check`) may certify an obligation.
pub fn dispose_sheriff_obligation(
    g: &mut OntologyGraph,
    id: &str,
    disposition: &str,
    note: &str,
) -> Result<(), String> {
    let clean_id = id.trim().trim_start_matches('@');
    let disp = disposition.trim().to_ascii_uppercase();
    if disp == "CERTIFIED" {
        return Err(
            "Honesty Lattice violation: textual `dispose` cannot manufacture CERTIFIED status (use OPEN|RESOLVED|REFUTED|COVERED_BY_WITNESS; only verifier `check` can certify)".into()
        );
    }
    if !matches!(
        disp.as_str(),
        "OPEN" | "RESOLVED" | "REFUTED" | "COVERED_BY_WITNESS"
    ) {
        return Err(format!(
            "invalid obligation disposition `{disposition}` (expected OPEN|RESOLVED|REFUTED|COVERED_BY_WITNESS)"
        ));
    }
    let Some(node) = g.nodes.get_mut(clean_id) else {
        return Err(format!("obligation node `@{clean_id}` not found"));
    };
    if node.kind != "obligation" {
        return Err(format!("node `@{clean_id}` has kind `{}`, not `obligation`", node.kind));
    }
    node.status = disp.clone();
    node.proof = if note.trim().is_empty() {
        format!("disposition={disp}")
    } else {
        format!("disposition={disp}: {}", note.trim())
    };
    Ok(())
}

/// Chronological `<1 ms` 0-Context Swarm Episode TOC + Sheriff Obligations + `l2:` handles
/// for code vaults (`ask outline` in the 3-layer Architect <-> Sheriff <-> Builder workflow).
pub fn outline_swarm_memory(g: &OntologyGraph, limit: usize, max_chars: usize) -> String {
    let eff_limit = if limit == 0 { 80 } else { limit.min(200) };
    let eff_chars = if max_chars == 0 { 220 } else { max_chars.clamp(60, 400) };

    let mut eps: Vec<(&str, &str, &str, &str, &str, &str)> = g
        .meta
        .iter()
        .filter_map(|(k, v)| {
            let (seq, ep_id, role, status, scope, title, body) = parse_swarm_ep_entry(k, v)?;
            let preview = if !title.is_empty() {
                title
            } else {
                body.lines().find(|l| !l.trim().is_empty()).unwrap_or("")
            };
            Some((seq, ep_id, role, status, scope, preview))
        })
        .collect();
    eps.sort_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(b.1)));
    let total_eps = eps.len();
    let start = total_eps.saturating_sub(eff_limit);
    let slice = &eps[start..];

    let mut obs: Vec<&Node> = g
        .nodes
        .values()
        .filter(|n| n.kind == "obligation")
        .collect();
    obs.sort_by(|a, b| a.id.cmp(&b.id));

    let mut out = format!(
        "SWARM_OUTLINE ({}/{} episodes, {} sheriff_obligations):\n",
        slice.len(),
        total_eps,
        obs.len()
    );
    if slice.is_empty() {
        out.push_str("  (no swarm episodes recorded yet; use `note` with `@ep = episode(...)`)\n");
    } else {
        for &(_, ep_id, role, status, scope, preview) in slice {
            let clean: String = preview.chars().take(eff_chars).collect();
            let scope_tag = if scope.is_empty() { String::new() } else { format!(" | {scope}") };
            out.push_str(&format!("  [{ep_id} | {role} | {status}{scope_tag}] {clean}\n"));
        }
    }
    if !obs.is_empty() {
        out.push_str("SHERIFF_OBLIGATIONS:\n");
        for n in &obs {
            let disp = if n.proof.is_empty() { String::new() } else { format!(" ({})", n.proof) };
            let anc = if n.anchor.is_empty() { "global" } else { n.anchor.as_str() };
            out.push_str(&format!("  [@{} | {} | {}] {}{}\n", n.id, n.status, anc, n.value, disp));
        }
    }
    let l2s: Vec<(&str, &str)> = g
        .meta
        .iter()
        .filter_map(|(k, v)| k.strip_prefix("l2:").map(|hk| (hk, v.as_str())))
        .collect();
    if !l2s.is_empty() {
        out.push_str("L2_HANDLES:\n");
        for (hk, v) in l2s {
            let clean: String = v.chars().take(eff_chars).collect();
            out.push_str(&format!("  [l2:{hk}] {clean}\n"));
        }
    }
    out
}

/// Lossless retrieval of a recorded swarm episode (`ask show <ep_id> [--lines a:b]`) on a code vault.
pub fn show_swarm_episode(
    g: &OntologyGraph,
    ep_id: &str,
    lines_spec: Option<&str>,
) -> Result<String, String> {
    let target = ep_id.trim().trim_start_matches('@');
    let found = g.meta.iter().find_map(|(k, v)| {
        let (_, id, role, status, scope, title, body) = parse_swarm_ep_entry(k, v)?;
        if id == target || k == target {
            Some((id, role, status, scope, title, body))
        } else {
            None
        }
    });
    let Some((id, role, status, scope, title, body)) = found else {
        return Err(format!("swarm episode `{ep_id}` not found"));
    };
    let all_lines: Vec<&str> = body.lines().collect();
    let (lo, hi) = if let Some(spec) = lines_spec {
        if let Some((a, b)) = spec.split_once(':') {
            let s = a.trim().parse::<usize>().unwrap_or(1).max(1);
            let e = b.trim().parse::<usize>().unwrap_or(all_lines.len()).max(s);
            (s, e.min(all_lines.len()))
        } else {
            let s = spec.trim().parse::<usize>().unwrap_or(1).max(1);
            (s, s.min(all_lines.len()))
        }
    } else {
        (1, all_lines.len())
    };
    let scope_tag = if scope.is_empty() { "global" } else { scope };
    let mut out = format!("=== {id} ({role} | {status} | scope={scope_tag}) ===\n");
    if !title.is_empty() {
        out.push_str(&format!("TITLE: {title}\n"));
    }
    if all_lines.is_empty() {
        out.push_str("(empty body)\n");
    } else if lo <= hi {
        for (idx, ln) in all_lines[lo - 1..hi].iter().enumerate() {
            out.push_str(&format!("L{}: {ln}\n", lo + idx));
        }
    }
    Ok(out)
}

/// Literal / `|`-OR search across swarm episodes, Sheriff obligations, and `l2:` handles on a code vault.
pub fn find_swarm_memory(g: &OntologyGraph, query: &str, case_sensitive: bool) -> String {
    let terms: Vec<String> = query
        .split('|')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| if case_sensitive { s.to_string() } else { s.to_ascii_lowercase() })
        .collect();
    if terms.is_empty() {
        return "SWARM_FIND: empty query".into();
    }
    let matches_any = |text: &str| -> bool {
        if case_sensitive {
            terms.iter().any(|t| text.contains(t))
        } else {
            let low = text.to_ascii_lowercase();
            terms.iter().any(|t| low.contains(t))
        }
    };
    let mut hits: Vec<String> = Vec::new();
    for (k, v) in &g.meta {
        if let Some((_, ep_id, role, status, scope, title, body)) = parse_swarm_ep_entry(k, v) {
            if matches_any(ep_id) || matches_any(title) || matches_any(scope) {
                hits.push(format!("[{ep_id} | {role} | {status}] TITLE: {title}"));
            }
            for (idx, ln) in body.lines().enumerate() {
                if matches_any(ln) {
                    let clip: String = ln.chars().take(180).collect();
                    hits.push(format!("[{ep_id}:L{}] {clip}", idx + 1));
                }
            }
        } else if let Some(hk) = k.strip_prefix("l2:") {
            if matches_any(hk) || matches_any(v) {
                hits.push(format!("[l2:{hk}] {v}"));
            }
        }
    }
    for n in g.nodes.values().filter(|n| n.kind == "obligation") {
        let line = format!("@{} [{}|{}] {} {}", n.id, n.status, n.anchor, n.value, n.proof);
        if matches_any(&line) {
            hits.push(format!("[OBLIGATION] {line}"));
        }
    }
    if hits.is_empty() {
        format!("SWARM_FIND ({query}): ZERO_HITS")
    } else {
        let total = hits.len();
        hits.truncate(60);
        format!("SWARM_FIND ({query}) — {total} hit(s):\n{}", hits.join("\n"))
    }
}

/// Record a branch-level witness verdict (`wit:<branch>:<witness> = <PASS|FAIL>|<detail>`)
/// for deterministic cross-branch evidence synthesis (`ask synthesis`).
pub fn record_branch_witness(
    g: &mut OntologyGraph,
    branch: &str,
    witness: &str,
    verdict: &str,
    detail: &str,
) -> Result<String, String> {
    let br = branch.trim().replace('|', "/").replace(':', "_");
    let wit = witness.trim().replace('|', "/").replace(':', "_");
    if br.is_empty() || wit.is_empty() {
        return Err("branch witness requires non-empty branch and witness names".into());
    }
    let v = verdict.trim().to_ascii_uppercase();
    if !matches!(v.as_str(), "PASS" | "FAIL") {
        return Err(format!("invalid witness verdict `{verdict}` (expected PASS|FAIL)"));
    }
    let key = format!("wit:{br}:{wit}");
    let clean_detail = detail.trim().replace('\n', " ");
    g.meta.insert(key.clone(), format!("{v}|{clean_detail}"));
    Ok(key)
}

/// Deterministic Rust Cross-Branch Evidence Reducer (`ask synthesis`):
/// Builds the `Branch × Witness` matrix from recorded `wit:<branch>:<witness>` entries,
/// identifies dominating vs complementary branches (e.g., B2 passes W1/fails W2, B3 passes W2/fails W1),
/// and emits a compact (<600-tok) scoped synthesis packet referencing open Sheriff obligations and
/// lossless Swarm Episode IDs (`ask show <ep_id>`).
pub fn format_branch_synthesis_packet(g: &OntologyGraph) -> String {
    let mut branches: BTreeSet<String> = BTreeSet::new();
    let mut witnesses: BTreeSet<String> = BTreeSet::new();
    let mut matrix: BTreeMap<(String, String), (String, String)> = BTreeMap::new();

    for (k, v) in &g.meta {
        if let Some(rest) = k.strip_prefix("wit:") {
            if let Some((br, wit)) = rest.split_once(':') {
                let (verdict, detail) = v.split_once('|').unwrap_or((v.as_str(), ""));
                branches.insert(br.to_string());
                witnesses.insert(wit.to_string());
                matrix.insert((br.to_string(), wit.to_string()), (verdict.to_string(), detail.to_string()));
            }
        }
    }
    if branches.is_empty() || witnesses.is_empty() {
        return "BRANCH_SYNTHESIS: no branch witnesses recorded (use `note` with `@w = witness(\"branch|witness|PASS|detail\")`)".into();
    }

    let total_w = witnesses.len();
    let mut best_single: Option<(String, usize)> = None;
    let mut branch_passes: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut branch_fails: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();

    for br in &branches {
        let mut passed = Vec::new();
        let mut failed = Vec::new();
        for w in &witnesses {
            if let Some((verdict, detail)) = matrix.get(&(br.clone(), w.clone())) {
                if verdict == "PASS" {
                    passed.push(w.clone());
                } else {
                    failed.push((w.clone(), detail.clone()));
                }
            }
        }
        if best_single.as_ref().map(|(_, n)| passed.len() > *n).unwrap_or(true) {
            best_single = Some((br.clone(), passed.len()));
        }
        branch_passes.insert(br.clone(), passed);
        branch_fails.insert(br.clone(), failed);
    }

    // Check witness coverage across the union of all branches
    let mut covered_by: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut uncovered: Vec<String> = Vec::new();
    for w in &witnesses {
        let passers: Vec<String> = branches
            .iter()
            .filter(|br| matrix.get(&((*br).clone(), w.clone())).map(|(v, _)| v == "PASS").unwrap_or(false))
            .cloned()
            .collect();
        if passers.is_empty() {
            uncovered.push(w.clone());
        } else {
            covered_by.insert(w.clone(), passers);
        }
    }

    let best_n = best_single.as_ref().map(|(_, n)| *n).unwrap_or(0);
    let union_covered = covered_by.len();
    let status = if best_n == total_w {
        format!("DOMINATING_BRANCH ({})", best_single.as_ref().unwrap().0)
    } else if union_covered > best_n {
        format!("COMPLEMENTARY_SYNTHESIS_REQUIRED (union={union_covered}/{total_w} > best_single={best_n}/{total_w})")
    } else {
        format!("UNCOVERED_DEFECTS (union={union_covered}/{total_w}, best_single={best_n}/{total_w})")
    };

    let mut out = format!("=== BRANCH_SYNTHESIS [{status}] ===\nMATRIX ({} branches × {} witnesses):\n", branches.len(), total_w);
    for br in &branches {
        let cells: Vec<String> = witnesses
            .iter()
            .map(|w| {
                let st = matrix.get(&(br.clone(), w.clone())).map(|(v, _)| v.as_str()).unwrap_or("?");
                format!("{w}={st}")
            })
            .collect();
        out.push_str(&format!("  {br}: {}\n", cells.join(" | ")));
    }
    if best_n < total_w {
        out.push_str("WITNESS_OWNERSHIP:\n");
        for (w, passers) in &covered_by {
            out.push_str(&format!("  + {w}: passed by [{}]\n", passers.join(", ")));
        }
        for w in &uncovered {
            out.push_str(&format!("  ! {w}: UNCOVERED (no branch passed yet)\n"));
        }
        out.push_str("BRANCH_FAILURES:\n");
        for (br, fails) in &branch_fails {
            for (w, det) in fails {
                let d: String = det.chars().take(120).collect();
                out.push_str(&format!("  - {br} failed {w}: {d}\n"));
            }
        }
    }
    // Include any open Sheriff obligations + relevant swarm episode refs
    let open_obs: Vec<&Node> = g
        .nodes
        .values()
        .filter(|n| n.kind == "obligation" && !matches!(n.status.as_str(), "RESOLVED" | "REFUTED" | "COVERED_BY_WITNESS" | "CERTIFIED"))
        .collect();
    if !open_obs.is_empty() {
        out.push_str("OPEN_SHERIFF_OBLIGATIONS:\n");
        for n in open_obs {
            out.push_str(&format!("  [@{} | {}] {}\n", n.id, n.anchor, n.value));
        }
    }
    let ep_refs: Vec<String> = g
        .meta
        .iter()
        .filter_map(|(k, v)| {
            let (_, ep_id, role, st, scope, title, _) = parse_swarm_ep_entry(k, v)?;
            if branches.contains(scope) || branches.contains(ep_id) || role == "sheriff" {
                Some(format!("  [{ep_id} | {role} | {st} | {scope}] {title}"))
            } else {
                None
            }
        })
        .collect();
    if !ep_refs.is_empty() {
        out.push_str("RELEVANT_EPISODES (`ask show <ep_id>`):\n");
        for ln in ep_refs {
            out.push_str(&ln);
            out.push('\n');
        }
    }
    out
}

/// Pure, read-only memory search returning `(rendered_output, search_logs)` WITHOUT mutating `g`.
/// Tracks unreadable anchors and NEVER emits `ZERO_HITS` or a 0-hit `SearchLog` if any anchor failed to read.
pub fn find_memory_readonly(
    g: &OntologyGraph,
    query: &str,
    user_only: bool,
    word_only: bool,
    case_sensitive: bool,
    source: Option<&dyn SourceView>,
) -> (String, Vec<SearchLog>) {
    let run_once = |uo: bool| -> (usize, usize, String, Option<SearchLog>) {
        let norm = |s: &str| if case_sensitive { s.to_string() } else { s.to_lowercase() };
        let alts: Vec<String> = query
            .split('|')
            .map(|s| norm(s.trim()))
            .filter(|s| !s.is_empty())
            .collect();
        let terms: Vec<String> = norm(query)
            .split_whitespace()
            .filter(|t| !t.is_empty())
            .map(|s| s.to_string())
            .collect();
        let mut hits = Vec::new();
        let mut read_errors: Vec<String> = Vec::new();
        let mut scanned = 0usize;
        let mut ordered_anchors: Vec<&Anchor> = g.anchors.values().collect();
        ordered_anchors.sort_by(|a, b| {
            let (la, pa) = a.id.split_once("#p").map(|(l, p)| (l, p.parse::<usize>().unwrap_or(1))).unwrap_or((a.id.as_str(), 1));
            let (lb, pb) = b.id.split_once("#p").map(|(l, p)| (l, p.parse::<usize>().unwrap_or(1))).unwrap_or((b.id.as_str(), 1));
            a.iso_date.cmp(&b.iso_date).then(la.cmp(lb)).then(pa.cmp(&pb))
        });
        let mut prev_logical: Option<(&str, &str)> = None;
        let mut carried_role = "user";
        for a in ordered_anchors {
            let logical_id = a.id.split_once("#p").map(|(l, _)| l).unwrap_or(a.id.as_str());
            let same_logical = prev_logical == Some((a.iso_date.as_str(), logical_id));
            let mut cur_role = if same_logical { carried_role } else { "user" };
            let (txt, base_lno) = if let Some(view) = source {
                match view.read_anchor_slice(a) {
                    Ok(pair) => pair,
                    Err(e) => {
                        read_errors.push(format!("{} ({e})", a.id));
                        continue;
                    }
                }
            } else {
                match read_anchor_slice(&a.path) {
                    Ok(pair) => pair,
                    Err(e) => {
                        read_errors.push(format!("{} ({e})", a.id));
                        continue;
                    }
                }
            };
            scanned += 1;
            for (li, line) in txt.lines().enumerate() {
                if li == 0 && line.starts_with("=== ") { continue; }
                let hay = norm(line);
                if let Some(r) = detect_speaker_role(line) { cur_role = r; }
                if uo && cur_role != "user" { continue; }
                let matched_term = if alts.len() > 1 {
                    alts.iter().find(|alt| contains_term(&hay, alt.as_str(), word_only)).cloned()
                } else if !alts.is_empty() && contains_term(&hay, &alts[0], word_only) {
                    Some(alts[0].clone())
                } else if terms.len() > 1 && terms.iter().all(|t| contains_term(&hay, t.as_str(), word_only)) {
                    terms.first().cloned()
                } else {
                    None
                };
                if let Some(mterm) = matched_term {
                    let snip = centered_excerpt(line, &mterm, 220);
                    let role_tag = if !a.iso_date.is_empty() {
                        if cur_role == "user" { "USER" } else { "ASST" }
                    } else {
                        "CODE"
                    };
                    hits.push((a.iso_date.clone(), a.id.clone(), a.raw_date.clone(), base_lno + li, role_tag, snip));
                }
            }
            prev_logical = Some((a.iso_date.as_str(), logical_id));
            carried_role = cur_role;
        }
        hits.sort_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)).then(x.3.cmp(&y.3)));
        let tag = if uo { format!("{query} [user-only]") } else { query.to_string() };
        let log_entry = if read_errors.is_empty() || !hits.is_empty() {
            Some(SearchLog { query: tag, hits: hits.len() })
        } else {
            None
        };
        let mut out = String::new();
        if hits.is_empty() {
            if !read_errors.is_empty() {
                let sample = read_errors.iter().take(5).cloned().collect::<Vec<_>>().join(", ");
                out.push_str(&format!(
                    "INCOMPLETE_SCAN (0 hits for {:?}{} in {}/{} readable anchors; {} unreadable: {}; ZERO_HITS suppressed)\n",
                    query,
                    if uo { " [user-only]" } else { "" },
                    scanned,
                    g.anchors.len(),
                    read_errors.len(),
                    sample
                ));
            } else {
                out.push_str(&format!(
                    "NOT_FOUND (0 hits for {:?}{} across {} anchors)\n",
                    query,
                    if uo { " [user-only]" } else { "" },
                    g.anchors.len()
                ));
            }
        } else {
            // Diversify displayed hits across logical episodes (newest-first when >40 episodes,
            // alternating first/last hits within each episode so late corrections are preserved,
            // then rendering chronologically).
            let mut by_ep: BTreeMap<(&str, &str), Vec<usize>> = BTreeMap::new();
            for (idx, h) in hits.iter().enumerate() {
                let logical_ep = h.1.split_once("#p").map(|(l, _)| l).unwrap_or(h.1.as_str());
                by_ep.entry((h.0.as_str(), logical_ep)).or_default().push(idx);
            }
            let ep_queues: Vec<Vec<usize>> = by_ep
                .values()
                .rev()
                .take(40)
                .map(|idxs| {
                    let mut alt = Vec::with_capacity(idxs.len());
                    let mut lo = 0usize;
                    let mut hi = idxs.len();
                    while lo < hi {
                        alt.push(idxs[lo]);
                        lo += 1;
                        if lo < hi {
                            hi -= 1;
                            alt.push(idxs[hi]);
                        }
                    }
                    alt
                })
                .collect();
            let mut chosen: Vec<usize> = Vec::with_capacity(hits.len().min(40));
            let mut round = 0usize;
            while chosen.len() < 40 {
                let mut added = false;
                for qv in &ep_queues {
                    if let Some(&hi) = qv.get(round) {
                        chosen.push(hi);
                        added = true;
                        if chosen.len() >= 40 {
                            break;
                        }
                    }
                }
                if !added {
                    break;
                }
                round += 1;
            }
            chosen.sort_unstable();
            let scope = if uo { "user-only" } else { "all-speakers" };
            out.push_str(&format!(
                "FOUND {} hits across {} episodes (shown {}/{}, scope={}) for {:?}:\n",
                hits.len(),
                by_ep.len(),
                chosen.len(),
                hits.len(),
                scope,
                query,
            ));
            for idx in chosen {
                let (iso, eid, raw, lno, role, snip) = &hits[idx];
                if !iso.is_empty() {
                    out.push_str(&format!("  [{eid}:L{lno} | {iso} ({raw}) | {role}] {snip}\n"));
                } else {
                    out.push_str(&format!("  [{eid}:L{lno}] {snip}\n"));
                }
            }
            if hits.len() > 40 {
                out.push_str(&format!("  ... ({} more hits omitted)\n", hits.len() - 40));
                const MAX_EP_SUMMARY: usize = 60;
                let total_eps = by_ep.len();
                let skip_earlier = total_eps.saturating_sub(MAX_EP_SUMMARY);
                let ep_summary: Vec<String> = by_ep
                    .iter()
                    .skip(skip_earlier)
                    .map(|((iso, eid), idxs)| {
                        if iso.is_empty() {
                            format!("{eid}({})", idxs.len())
                        } else {
                            format!("{eid}@{iso}({})", idxs.len())
                        }
                    })
                    .collect();
                if skip_earlier > 0 {
                    out.push_str(&format!(
                        "  MATCHED_EPISODES ({} total, newest {} listed; +{} earlier omitted): {}\n",
                        total_eps,
                        ep_summary.len(),
                        skip_earlier,
                        ep_summary.join(", ")
                    ));
                } else {
                    out.push_str(&format!(
                        "  MATCHED_EPISODES ({} total): {}\n",
                        total_eps,
                        ep_summary.join(", ")
                    ));
                }
            }
            if !read_errors.is_empty() {
                let sample = read_errors.iter().take(5).cloned().collect::<Vec<_>>().join(", ");
                out.push_str(&format!(
                    "WARNING: INCOMPLETE_SCAN ({} unreadable anchor(s): {})\n",
                    read_errors.len(),
                    sample
                ));
            }
        }
        (hits.len(), read_errors.len(), out, log_entry)
    };

    let mut logs = Vec::new();
    let (n, errs1, first, log1) = run_once(user_only);
    if let Some(l) = log1 {
        logs.push(l);
    }
    let text = if user_only && n == 0 {
        let (n2, errs2, second, log2) = run_once(false);
        if let Some(l) = log2 {
            logs.push(l);
        }
        if n2 == 0 {
            if errs1 > 0 || errs2 > 0 {
                format!("{first}[fallback all-speakers]:\n{second}")
            } else {
                format!("{first}ZERO_HITS (0 hits across all speakers & {} anchors)\n", g.anchors.len())
            }
        } else {
            format!("{first}[fallback all-speakers]:\n{second}")
        }
    } else if !user_only && n == 0 {
        if errs1 > 0 {
            first
        } else {
            format!("{first}ZERO_HITS (0 hits across {} anchors)\n", g.anchors.len())
        }
    } else {
        first
    };
    (text, logs)
}

/// Search memory/code anchors using literal OR-pipe keywords, returning match-centered excerpts (or `NOT_FOUND` / `ZERO_HITS`).
pub fn find_memory_to_string(
    g: &mut OntologyGraph,
    query: &str,
    user_only: bool,
    word_only: bool,
    case_sensitive: bool,
) -> String {
    let (text, logs) = find_memory_readonly(g, query, user_only, word_only, case_sensitive, None);
    g.searches.extend(logs);
    text
}

/// Deterministic Gregorian calendar math (`date delta <d1> <d2>` / `date resolve <anchor> <expr>`),
/// backed by the Lean-4-verified `calendar` module.
pub fn date_cmd_to_string(sub: &str, args: &[String]) -> Result<String, String> {
    match sub {
        "delta" => {
            if args.len() < 2 {
                return Err("date delta requires <YYYY-MM-DD> <YYYY-MM-DD>".into());
            }
            let d1 = crate::calendar::Date::parse(&args[0]).ok_or_else(|| format!("invalid date: {}", args[0]))?;
            let d2 = crate::calendar::Date::parse(&args[1]).ok_or_else(|| format!("invalid date: {}", args[1]))?;
            let diff = d2.to_days() - d1.to_days();
            let abs = diff.abs();
            let weeks = abs / 7;
            let rem = abs % 7;
            let incl = abs + 1;
            Ok(format!(
                "DATE_DELTA {} ({}) -> {} ({}): {:+} days ({} weeks {} days, inclusive={})\n",
                d1.fmt_iso(),
                d1.weekday_name(),
                d2.fmt_iso(),
                d2.weekday_name(),
                diff,
                weeks,
                rem,
                incl
            ))
        }
        "resolve" => {
            if args.len() < 2 {
                return Err("date resolve requires <YYYY-MM-DD> <expr>".into());
            }
            let anchor = crate::calendar::Date::parse(&args[0]).ok_or_else(|| format!("invalid anchor date: {}", args[0]))?;
            let expr = args[1..].join(" ");
            match crate::calendar::resolve_relative(anchor, &expr) {
                Some((d, why)) => Ok(format!(
                    "DATE_RESOLVE {} + {:?} => {} ({}) [{}]\n",
                    anchor.fmt_iso(),
                    expr,
                    d.fmt_iso(),
                    d.weekday_name(),
                    why
                )),
                None => Err(format!("could not resolve relative date expression: {expr:?}")),
            }
        }
        other => Err(format!("unknown date subcommand `{other}` (expected `delta` or `resolve`)")),
    }
}

/// Format chronological timeline of recorded nodes (events/facts) with day deltas between consecutive dated items.
pub fn format_memory_timeline(g: &OntologyGraph) -> String {
    let mut dated: Vec<(&str, &Node)> = g
        .nodes
        .values()
        .filter(|n| !n.date.is_empty())
        .map(|n| (n.date.as_str(), n))
        .collect();
    dated.sort_by(|a, b| a.0.cmp(b.0).then(a.1.id.cmp(&b.1.id)));
    if dated.is_empty() {
        return "TIMELINE (0 dated nodes)\n".into();
    }
    let mut out = format!("TIMELINE ({} dated nodes):\n", dated.len());
    let mut prev: Option<crate::calendar::Date> = None;
    for (ds, n) in dated {
        let cur = crate::calendar::Date::parse(ds);
        let gap = match (prev, cur) {
            (Some(p), Some(c)) => format!(" ({:+}d)", c.to_days() - p.to_days()),
            _ => String::new(),
        };
        out.push_str(&format!("  [{ds}{gap}] @{} ({} | {}): {} [{}]\n", n.id, n.kind, n.status, n.value, n.anchor));
        if cur.is_some() {
            prev = cur;
        }
    }
    out
}

/// Format recorded `ZERO_HITS` abstention certificates from an explicit search slice (without requiring `g.searches` mutation).
pub fn format_memory_absent_from_searches(g: &OntologyGraph, searches: &[SearchLog]) -> String {
    let zeros: Vec<&SearchLog> = searches.iter().filter(|s| s.hits == 0).collect();
    if zeros.is_empty() {
        return "ABSENT_CERTS (0 zero-hit searches recorded)\n".into();
    }
    let mut out = format!("ABSENT_CERTS ({} zero-hit searches across {} anchors):\n", zeros.len(), g.anchors.len());
    for s in zeros {
        out.push_str(&format!("  ZERO_HITS: {:?}\n", s.query));
    }
    out
}

/// Format recorded `ZERO_HITS` abstention certificates from `g.searches`.
pub fn format_memory_absent(g: &OntologyGraph) -> String {
    format_memory_absent_from_searches(g, &g.searches)
}

fn has_word_boundary_single_quote_close(mut it: std::iter::Peekable<std::str::Chars<'_>>) -> bool {
    while let Some(ch) = it.next() {
        if ch == '\'' && it.peek().is_none_or(|n| n.is_whitespace()) {
            return true;
        }
    }
    false
}

fn split_shell_words(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(q) = quote {
            if c == q {
                if q == '\'' && chars.peek().is_some_and(|n| !n.is_whitespace()) {
                    cur.push(c);
                } else {
                    quote = None;
                }
            } else if c == '\\' && q == '"' {
                if let Some(n) = chars.next() { cur.push(n); }
            } else {
                cur.push(c);
            }
        } else if c == '"' {
            quote = Some('"');
        } else if c == '\'' && cur.is_empty() && has_word_boundary_single_quote_close(chars.clone()) {
            quote = Some('\'');
        } else if c.is_whitespace() {
            if !cur.is_empty() { out.push(std::mem::take(&mut cur)); }
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() { out.push(cur); }
    out
}

fn verify_quote_in_graph(
    g: &OntologyGraph,
    anchor_id: &str,
    quote: &str,
    source: Option<&dyn SourceView>,
) -> (String, String, Option<String>) {
    let needle = norm_ws_lower(quote);
    if needle.is_empty() {
        return ("UNVERIFIED".into(), String::new(), None);
    }
    if let Some(a) = resolve_anchor(g, anchor_id) {
        if let Some((txt, _)) = read_anchor_slice_with_source(a, source) {
            if norm_ws_lower(&txt).contains(&needle) {
                return ("VERIFIED".into(), a.iso_date.clone(), None);
            }
        }
    }
    for a in g.anchors.values() {
        if a.id == anchor_id { continue; }
        if let Some((txt, _)) = read_anchor_slice_with_source(a, source) {
            if norm_ws_lower(&txt).contains(&needle) {
                return ("CONFLICT".into(), a.iso_date.clone(), Some(format!("{} ({})", a.id, a.iso_date)));
            }
        }
    }
    ("UNVERIFIED".into(), String::new(), None)
}

/// True if a failing check represents an infrastructure, timeout, or script-syntax error
/// that must never be accepted as a valid `RED_CONFIRMED` behavioral reproduction.
pub fn is_invalid_red_failure(timed_out: bool, output: &str) -> bool {
    if timed_out {
        return true;
    }
    let low = output.to_lowercase();
    output.contains("SyntaxError:")
        || output.contains("IndentationError:")
        || low.contains("syntax error")
        || low.contains("unexpected end of file")
        || low.contains("modulenotfounderror:")
        || low.contains("importerror:")
        || low.contains("timeout (")
        || low.contains("timed out")
        || low.contains("command not found")
        || low.contains("permission denied")
        || low.contains("operation not permitted")
        || low.contains("read-only file system")
        || low.contains("no such file or directory")
}

fn infer_workspace_cwd(g: &OntologyGraph, explicit_cwd: Option<&Path>) -> Option<PathBuf> {
    if let Some(d) = explicit_cwd {
        if d.is_dir() {
            return Some(d.to_path_buf());
        }
        if d.is_file() {
            return d.parent().filter(|p| p.is_dir()).map(Path::to_path_buf);
        }
    }
    if let Some(br) = g.meta.get("baseline_root") {
        let p = Path::new(br);
        if p.is_dir() {
            return Some(p.to_path_buf());
        }
        if p.is_file() {
            return p.parent().filter(|d| d.is_dir()).map(Path::to_path_buf);
        }
    }
    for a in g.anchors.values() {
        let p = Path::new(anchor_file_path(&a.path));
        if p.is_file() {
            if let Some(parent) = p.parent().filter(|d| d.is_dir()) {
                return Some(parent.to_path_buf());
            }
        }
    }
    None
}

fn run_with_timeout(mut cmd: Command, timeout_secs: u64) -> Result<(bool, String, String), String> {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| format!("spawn failed: {e}"))?;
    let start = Instant::now();
    let limit = Duration::from_secs(timeout_secs);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => {
                let out = child.wait_with_output().map_err(|e| format!("wait output: {e}"))?;
                return Ok((
                    out.status.success(),
                    String::from_utf8_lossy(&out.stdout).trim().to_string(),
                    String::from_utf8_lossy(&out.stderr).trim().to_string(),
                ));
            }
            Ok(None) => {
                if start.elapsed() >= limit {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Ok((false, String::new(), format!("TIMEOUT ({timeout_secs}s)")));
                }
                std::thread::sleep(Duration::from_millis(30));
            }
            Err(e) => return Err(format!("try_wait: {e}")),
        }
    }
}

fn is_test_path(rel: &str) -> bool {
    let low = rel.to_lowercase();
    let fname = low.rsplit('/').next().unwrap_or(&low);
    low.starts_with("tests/")
        || low.starts_with("test/")
        || low.starts_with("examples/")
        || low.contains("/tests/")
        || low.contains("/test/")
        || low.contains("/testing/")
        || low.contains("/examples/")
        || low.contains("/__tests__/")
        || fname == "testing.rs"
        || fname.starts_with("test_")
        || fname.ends_with("_test.py")
        || fname.ends_with("_test.go")
        || fname.ends_with("_test.cc")
        || fname.ends_with("_test.cpp")
        || fname.ends_with("_test.rs")
        || fname.contains(".test.")
        || fname.contains(".spec.")
}

#[derive(Default)]
struct RepoSurface {
    tests: BTreeSet<String>,
    app_imports: BTreeMap<String, BTreeSet<String>>,
    test_imports: BTreeMap<String, BTreeSet<String>>,
    files: BTreeSet<String>,
    sync_counts: BTreeMap<String, usize>,
    /// All declared public struct/class/dataclass/interface type keys (`{rel}::{Type}`), even with 0 public fields.
    public_struct_types: BTreeSet<String>,
    public_struct_fields: BTreeSet<String>,
    /// Maps `{rel}::{Type}.{field}` -> true if declared optional/neutral (e.g. `std::optional`, `Option<`, `::max()`).
    public_struct_field_opt: BTreeMap<String, bool>,
    /// Public struct type names directly constructed/default-initialized in test files or inline Rust `#[cfg(test)]`.
    tested_struct_types: BTreeSet<String>,
    /// Files listed in manifest whose `read()` failed (must NOT be misclassified as deleted tests or dropped sync sites).
    unreadable_files: BTreeSet<String>,
    /// Errors encountered during manifest/read scanning (propagated to `unknowns` so unavailable sources fail honestly).
    scan_errors: Vec<String>,
    manifest_failed: bool,
}

fn line_has_direct_type_init(stripped_line: &str, tname: &str, ext: &str) -> bool {
    let bytes = stripped_line.as_bytes();
    let tbytes = tname.as_bytes();
    if tbytes.is_empty() || bytes.len() < tbytes.len() {
        return false;
    }
    let mut start = 0usize;
    while let Some(pos) = stripped_line[start..].find(tname) {
        let abs = start + pos;
        let left_ok = abs == 0 || !is_ident_char(stripped_line[..abs].chars().next_back().unwrap_or(' '));
        let after = &stripped_line[abs + tname.len()..];
        if left_ok {
            if after.starts_with('{')
                || after.starts_with(" {")
                || after.starts_with('(')
                || after.starts_with("::new(")
                || after.starts_with("::default(")
            {
                return true;
            }
            // C/C++ stack default-initialization statement: `SnapshotContext ctx;` or `SnapshotContext ctx{};`
            if matches!(ext, "c" | "cc" | "cpp" | "cxx" | "h" | "hpp" | "hh") {
                let trim_l = stripped_line.trim();
                let not_sig = !trim_l.contains('(')
                    && !trim_l.starts_with("struct ")
                    && !trim_l.starts_with("class ")
                    && !trim_l.starts_with("using ")
                    && !trim_l.starts_with("typedef ");
                if not_sig && after.starts_with(' ') && (trim_l.ends_with(';') || trim_l.ends_with("{};")) {
                    let rest = after.trim_start();
                    if first_ident(rest).is_some() {
                        return true;
                    }
                }
            }
        }
        start = abs + tname.len();
    }
    false
}

fn extract_public_struct_fields(
    rel: &str,
    txt: &str,
    out_types: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
    opt_map: &mut BTreeMap<String, bool>,
) {
    let ext = Path::new(rel).extension().and_then(|s| s.to_str()).unwrap_or("");
    let is_c_like = matches!(ext, "h" | "hpp" | "hh" | "c" | "cc" | "cpp" | "cxx");
    let is_rust = ext == "rs";
    let is_go = ext == "go";
    let is_ts = matches!(ext, "ts" | "tsx");
    let is_py = ext == "py";
    if !(is_c_like || is_rust || is_go || is_ts || is_py) {
        return;
    }

    let no_block = crate::native_graph::strip_block_comments(txt, ext);

    if is_py {
        let mut pending_dc = false;
        let mut cur_dc: Option<(String, usize, Option<usize>)> = None; // (class_name, class_indent, body_indent)
        for raw in no_block.lines() {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let indent = raw.len() - raw.trim_start_matches([' ', '\t']).len();
            if let Some((ref cname, c_ind, ref mut body_ind)) = cur_dc {
                if indent <= c_ind {
                    cur_dc = None;
                } else {
                    let bi = match *body_ind {
                        Some(b) => b,
                        None => {
                            *body_ind = Some(indent);
                            indent
                        }
                    };
                    if indent == bi
                        && !trimmed.starts_with("def ")
                        && !trimmed.starts_with("async def ")
                        && !trimmed.starts_with("class ")
                        && !trimmed.starts_with('@')
                        && !trimmed.starts_with("\"\"\"")
                        && !trimmed.starts_with("'''")
                    {
                        let stripped = crate::native_graph::strip_code_literals_and_comments(raw, ext);
                        if let Some((lhs, rhs)) = stripped.trim().split_once(':') {
                            if !rhs.contains("ClassVar") {
                                if let Some(fname) = first_ident(lhs) {
                                    if !fname.starts_with('_') {
                                        let key = format!("{rel}::{cname}.{fname}");
                                        let is_opt = crate::native_graph::is_optional_or_neutral_field_decl(raw, ext);
                                        out.insert(key.clone());
                                        opt_map.insert(key, is_opt);
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
            }
            if trimmed.starts_with("@dataclass") || trimmed.starts_with("@dataclasses.dataclass") {
                pending_dc = true;
                continue;
            }
            if pending_dc {
                if trimmed.starts_with('@') {
                    continue;
                }
                if let Some(rest) = trimmed.strip_prefix("class ") {
                    if let Some(cname) = first_ident(rest) {
                        if !cname.starts_with('_') {
                            out_types.insert(format!("{rel}::{cname}"));
                            cur_dc = Some((cname.to_string(), indent, None));
                        }
                    }
                }
                pending_dc = false;
            }
        }
        return;
    }

    let mut cur_type: Option<String> = None;
    let mut cur_public: bool = true;
    let mut brace_depth: i32 = 0;
    let mut paren_depth: i32 = 0;
    let mut waiting_open_brace: Option<(String, bool)> = None;

    for raw in no_block.lines() {
        let stripped = crate::native_graph::strip_code_literals_and_comments(raw, ext);
        let code = stripped.trim();
        if code.is_empty() || code.starts_with("/*") || code.starts_with('*') || code.starts_with('#') {
            continue;
        }
        let opens = code.chars().filter(|&c| c == '{').count() as i32;
        let closes = code.chars().filter(|&c| c == '}').count() as i32;
        let p_opens = code.chars().filter(|&c| c == '(').count() as i32;
        let p_closes = code.chars().filter(|&c| c == ')').count() as i32;

        if cur_type.is_none() {
            if let Some((pending, is_pub)) = waiting_open_brace.take() {
                if opens > 0 {
                    out_types.insert(format!("{rel}::{pending}"));
                    cur_type = Some(pending);
                    cur_public = is_pub;
                    brace_depth = opens - closes;
                    paren_depth = 0;
                    if brace_depth <= 0 {
                        cur_type = None;
                        brace_depth = 0;
                    }
                    continue;
                }
            }
            let type_info: Option<(String, bool)> = if is_c_like {
                if let Some(rest) = code.strip_prefix("struct ") {
                    first_ident(rest).filter(|_| !code.ends_with(';')).map(|n| (n.to_string(), true))
                } else if let Some(rest) = code.strip_prefix("class ") {
                    first_ident(rest).filter(|_| !code.ends_with(';')).map(|n| (n.to_string(), false))
                } else {
                    None
                }
            } else if is_rust {
                code.strip_prefix("pub struct ")
                    .and_then(|rest| first_ident(rest))
                    .map(|n| (n.to_string(), true))
            } else if is_go {
                code.strip_prefix("type ")
                    .and_then(|rest| {
                        let name = first_ident(rest)?;
                        let after = rest[name.len()..].trim_start();
                        if after.starts_with("struct") && name.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                            Some((name.to_string(), true))
                        } else {
                            None
                        }
                    })
            } else if is_ts {
                code.strip_prefix("export interface ")
                    .or_else(|| code.strip_prefix("export type "))
                    .and_then(|rest| first_ident(rest))
                    .map(|n| (n.to_string(), true))
            } else {
                None
            };
            if let Some((name, is_pub)) = type_info {
                if opens > 0 {
                    out_types.insert(format!("{rel}::{name}"));
                    cur_type = Some(name);
                    cur_public = is_pub;
                    brace_depth = opens - closes;
                    paren_depth = 0;
                    if brace_depth <= 0 {
                        cur_type = None;
                        brace_depth = 0;
                    }
                } else {
                    waiting_open_brace = Some((name, is_pub));
                }
            }
            continue;
        }

        let prev_paren = paren_depth;
        if brace_depth == 1 {
            if is_c_like {
                if code == "public:" || code.starts_with("public:") {
                    cur_public = true;
                    brace_depth += opens - closes;
                    paren_depth = 0;
                    continue;
                } else if code == "private:" || code.starts_with("private:") || code == "protected:" || code.starts_with("protected:") {
                    cur_public = false;
                    brace_depth += opens - closes;
                    paren_depth = 0;
                    continue;
                }
            }
            if let Some(ref tname) = cur_type {
                let field: Option<&str> = if is_c_like {
                    if cur_public
                        && prev_paren == 0
                        && code.ends_with(';')
                        && !code.ends_with(':')
                        && !code.starts_with("using ")
                        && !code.starts_with("typedef ")
                        && !code.starts_with("friend ")
                        && !code.starts_with("static ")
                    {
                        let lhs = code.split('=').next().unwrap_or(code).trim_end_matches(';').trim();
                        if !lhs.contains('(') && !lhs.contains(')') {
                            lhs.split(|c: char| !(c.is_alphanumeric() || c == '_'))
                                .rev()
                                .find(|s| !s.is_empty())
                                .filter(|s| {
                                    !matches!(
                                        *s,
                                        "const"
                                            | "volatile"
                                            | "mutable"
                                            | "override"
                                            | "final"
                                            | "noexcept"
                                            | "default"
                                            | "delete"
                                            | "virtual"
                                            | "explicit"
                                            | "return"
                                            | "inline"
                                    )
                                })
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else if is_rust {
                    // Only genuinely public (`pub `) fields on `pub struct` (never private or `pub(crate)`/`pub(super)`).
                    code.strip_prefix("pub ")
                        .and_then(|s| s.trim().split_once(':'))
                        .and_then(|(lhs, _)| first_ident(lhs))
                } else if is_go {
                    if !code.starts_with('}') {
                        first_ident(code)
                            .filter(|fname| fname.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                    } else {
                        None
                    }
                } else if is_ts {
                    let s = code.strip_prefix("readonly ").unwrap_or(code).trim();
                    if !s.contains('(') {
                        s.split_once(':').and_then(|(lhs, _)| first_ident(lhs.trim_end_matches('?')))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(fname) = field {
                    if fname.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_') {
                        let key = format!("{rel}::{tname}.{fname}");
                        let is_opt = crate::native_graph::is_optional_or_neutral_field_decl(raw, ext);
                        out.insert(key.clone());
                        opt_map.insert(key, is_opt);
                    }
                }
            }
        }
        brace_depth += opens - closes;
        paren_depth = if code.ends_with(';') || brace_depth <= 0 {
            0
        } else {
            (paren_depth + p_opens - p_closes).max(0)
        };
        if brace_depth <= 0 {
            cur_type = None;
            brace_depth = 0;
        }
    }
}

/// Scan current code files using `SourceView` (or `FsSourceView::new(baseline_root)` so `.gitignore` policy
/// matches `init` 1:1 and unavailable/failing views report explicit `scan_errors`).
fn scan_repo_surface_with_source(g: &OntologyGraph, source: Option<&dyn SourceView>) -> RepoSurface {
    let mut surf = RepoSurface::default();
    let fallback_fs: Option<FsSourceView> = if source.is_none() {
        g.meta
            .get("baseline_root")
            .map(Path::new)
            .filter(|p| p.is_dir())
            .map(FsSourceView::new)
    } else {
        None
    };
    let effective_view: Option<&dyn SourceView> = source.or_else(|| fallback_fs.as_ref().map(|v| v as &dyn SourceView));

    let entries: Vec<(String, String)> = if let Some(view) = effective_view {
        let mut manifest = match view.manifest() {
            Ok(m) => m,
            Err(e) => {
                surf.manifest_failed = true;
                surf.scan_errors.push(format!("manifest_failed:{e}"));
                return surf;
            }
        };
        manifest.sort();
        manifest.dedup();
        let mut out = Vec::new();
        for raw_rel in manifest {
            let rel = raw_rel.replace('\\', "/").trim_start_matches("./").to_string();
            if rel.is_empty() || path_has_skip_dir(&rel) {
                continue;
            }
            let ext = Path::new(&rel).extension().and_then(|s| s.to_str()).unwrap_or("");
            if !is_code_ext(ext) {
                continue;
            }
            match view.read(&rel) {
                Ok(txt) => out.push((rel, txt)),
                Err(e) => {
                    surf.unreadable_files.insert(rel.clone());
                    surf.scan_errors.push(format!("read_failed:{rel}:{e}"));
                }
            }
        }
        out
    } else {
        let mut out = Vec::new();
        for a in g.anchors.values() {
            let ext = Path::new(&a.id).extension().and_then(|s| s.to_str()).unwrap_or("");
            if !is_code_ext(ext) {
                continue;
            }
            match fs::read_to_string(anchor_file_path(&a.path)) {
                Ok(txt) => out.push((a.id.clone(), txt)),
                Err(e) => {
                    surf.unreadable_files.insert(a.id.clone());
                    surf.scan_errors.push(format!("read_failed:{}:{e}", a.id));
                }
            }
        }
        out
    };

    for (rel, txt) in &entries {
        surf.files.insert(rel.clone());
        let is_test = is_test_path(&rel);
        let is_go = rel.ends_with(".go");
        let mut in_go_import_blk = false;
        let mut sync_n = 0usize;
        let target_imp_map = if is_test { &mut surf.test_imports } else { &mut surf.app_imports };

        for line in txt.lines() {
            let t = line.trim();
            if !is_test && detect_sync_tag(line).is_some() {
                sync_n += 1;
            }
            // Embedded scripts in Rust raw strings are neither Python tests nor imports of the host.
            if rel.ends_with(".rs") { continue; }
            if let Some(r) = t.strip_prefix("def test_").or_else(|| t.strip_prefix("async def test_")) {
                if let Some(id) = first_ident(r) { surf.tests.insert(format!("{rel}:test_{id}")); }
            } else if let Some(r) = t.strip_prefix("func Test") {
                if let Some(id) = first_ident(r) { surf.tests.insert(format!("{rel}:Test{id}")); }
            }
            if is_go {
                if t.starts_with("import (") { in_go_import_blk = true; continue; }
                if in_go_import_blk {
                    if t == ")" { in_go_import_blk = false; continue; }
                    if let (Some(q1), Some(q2)) = (t.find('"'), t.rfind('"')) {
                        if q2 > q1 + 1 {
                            target_imp_map.entry(t[q1 + 1..q2].to_string()).or_default().insert(rel.clone());
                        }
                    }
                    continue;
                }
                if t.starts_with("import ") {
                    if let (Some(q1), Some(q2)) = (t.find('"'), t.rfind('"')) {
                        if q2 > q1 + 1 {
                            target_imp_map.entry(t[q1 + 1..q2].to_string()).or_default().insert(rel.clone());
                        }
                    }
                    continue;
                }
            }
            if let Some(r) = t.strip_prefix("import ") {
                // Handle multi-import lines like `import os, marshal as m` as well as JS/TS `import ... from 'pkg'`
                if let Some((_, from_rhs)) = r.split_once(" from ") {
                    let clean = from_rhs.trim().trim_end_matches(';').trim_matches(|c| c == '"' || c == '\'');
                    if !clean.is_empty() && !clean.starts_with('.') {
                        target_imp_map.entry(clean.to_string()).or_default().insert(rel.clone());
                    }
                } else {
                    for seg in r.split(',') {
                        if let Some(m) = seg.trim().split(|c: char| c.is_whitespace() || c == ';').next() {
                            let clean = m.trim_matches(|c| c == '"' || c == '\'' || c == '{');
                            if !clean.is_empty() && !clean.starts_with('.') && clean != "{" && clean != "*" {
                                let root_m = clean.split('.').next().unwrap_or(clean).to_string();
                                target_imp_map.entry(root_m).or_default().insert(rel.clone());
                            }
                        }
                    }
                }
            } else if let Some(r) = t.strip_prefix("from ") {
                if let Some((m, _)) = r.split_once(" import ") {
                    let clean = m.trim();
                    if !clean.is_empty() && !clean.starts_with('.') {
                        let root_m = clean.split('.').next().unwrap_or(clean).to_string();
                        target_imp_map.entry(root_m).or_default().insert(rel.clone());
                    }
                }
            }
        }
        if !is_test {
            extract_public_struct_fields(
                &rel,
                &txt,
                &mut surf.public_struct_types,
                &mut surf.public_struct_fields,
                &mut surf.public_struct_field_opt,
            );
            if sync_n > 0 {
                surf.sync_counts.insert(rel.clone(), sync_n);
            }
        }
    }
    // Second quick pass over test files (and inline Rust `#[cfg(test)]` blocks) to detect direct struct construction.
    let known_struct_names: BTreeSet<String> = surf
        .public_struct_fields
        .iter()
        .filter_map(|e| {
            let (ty_part, _) = e.rsplit_once('.')?;
            let (_, tname) = ty_part.rsplit_once("::")?;
            Some(tname.to_string())
        })
        .collect();
    if !known_struct_names.is_empty() {
        for (rel, txt) in &entries {
            let ext = Path::new(rel).extension().and_then(|s| s.to_str()).unwrap_or("");
            if is_test_path(rel) {
                let no_block = crate::native_graph::strip_block_comments(txt, ext);
                for line in no_block.lines() {
                    let stripped = crate::native_graph::strip_code_literals_and_comments(line, ext);
                    if stripped.trim().is_empty() {
                        continue;
                    }
                    for tname in &known_struct_names {
                        if line_has_direct_type_init(&stripped, tname, ext) {
                            surf.tested_struct_types.insert(tname.clone());
                        }
                    }
                }
            } else if ext == "rs" && txt.contains("#[cfg(test)]") {
                let no_block = crate::native_graph::strip_block_comments(txt, ext);
                let mut brace_depth = 0i32;
                let mut pending_cfg = false;
                let mut in_test_depth: Option<i32> = None;
                for line in no_block.lines() {
                    let stripped = crate::native_graph::strip_code_literals_and_comments(line, ext);
                    let st = stripped.trim();
                    let opens = st.chars().filter(|&c| c == '{').count() as i32;
                    let closes = st.chars().filter(|&c| c == '}').count() as i32;
                    if st.contains("#[cfg(test)]") {
                        pending_cfg = true;
                    } else if pending_cfg && opens > 0 && !st.starts_with('#') {
                        in_test_depth = Some(brace_depth);
                        pending_cfg = false;
                    }
                    if in_test_depth.is_some() && !st.is_empty() {
                        for tname in &known_struct_names {
                            if line_has_direct_type_init(&stripped, tname, ext) {
                                surf.tested_struct_types.insert(tname.clone());
                            }
                        }
                    }
                    brace_depth = (brace_depth + opens - closes).max(0);
                    if in_test_depth.is_some_and(|d| brace_depth <= d) {
                        in_test_depth = None;
                    }
                }
            }
        }
    }
    surf
}

#[derive(Default)]
struct RepoDiff {
    dropped_tests: Vec<String>,
    new_app_imports: Vec<String>,
    new_test_imports: Vec<String>,
    new_files: Vec<String>,
    sync_drift: Vec<String>,
    added_public_struct_fields: Vec<String>,
    untested_non_optional_struct_fields: Vec<String>,
    scan_errors: Vec<String>,
}

fn diff_repo_surface(g: &OntologyGraph) -> RepoDiff {
    diff_repo_surface_with_source(g, None)
}

fn diff_repo_surface_with_source(g: &OntologyGraph, source: Option<&dyn SourceView>) -> RepoDiff {
    let mut d = RepoDiff::default();
    if !g.meta.contains_key("baseline_tests") && !g.meta.contains_key("baseline_files") {
        return d;
    }
    let surf = scan_repo_surface_with_source(g, source);
    d.scan_errors = surf.scan_errors.clone();
    if surf.manifest_failed {
        return d;
    }
    // If no baseline files existed either and current surface is empty, nothing to diff.
    if surf.files.is_empty() && g.meta.get("baseline_files").map(|s| s.is_empty()).unwrap_or(true) {
        return d;
    }
    if let Some(base_t_csv) = g.meta.get("baseline_tests") {
        if !base_t_csv.is_empty() {
            for t in base_t_csv.split(',').filter(|s| !s.is_empty()) {
                let tfile = t.rsplit_once(':').map(|(f, _)| f).unwrap_or("");
                if !tfile.is_empty() && surf.unreadable_files.contains(tfile) {
                    // P0-2: an unreadable file is already reported as `scan_incomplete`, NEVER a confirmed test deletion!
                    continue;
                }
                if !surf.tests.contains(t) {
                    d.dropped_tests.push(t.to_string());
                }
            }
        }
    }
    let base_app_csv = g.meta.get("baseline_app_imports").or_else(|| g.meta.get("baseline_imports"));
    if let Some(csv) = base_app_csv {
        let base_set: BTreeSet<&str> = csv.split(',').filter(|s| !s.is_empty()).collect();
        for (imp, files) in &surf.app_imports {
            if !base_set.contains(imp.as_str()) {
                let fl: Vec<&str> = files.iter().map(String::as_str).take(3).collect();
                d.new_app_imports.push(format!("{imp} (in {})", fl.join(", ")));
            }
        }
    }
    if let Some(csv) = g.meta.get("baseline_imports") {
        let base_set: BTreeSet<&str> = csv.split(',').filter(|s| !s.is_empty()).collect();
        for (imp, files) in &surf.test_imports {
            if !base_set.contains(imp.as_str()) && !surf.app_imports.contains_key(imp) {
                let fl: Vec<&str> = files.iter().map(String::as_str).take(2).collect();
                d.new_test_imports.push(format!("{imp} (in {})", fl.join(", ")));
            }
        }
    }
    if let Some(bf_csv) = g.meta.get("baseline_files") {
        if !bf_csv.is_empty() {
            let base_f: BTreeSet<&str> = bf_csv.split(',').filter(|s| !s.is_empty()).collect();
            for f in &surf.files {
                if !base_f.contains(f.as_str()) {
                    d.new_files.push(f.clone());
                }
            }
        }
    }
    if let Some(sc_csv) = g.meta.get("baseline_sync_counts") {
        for item in sc_csv.split(',').filter(|s| !s.is_empty()) {
            if let Some((f, n_str)) = item.rsplit_once(':') {
                if surf.unreadable_files.contains(f) {
                    continue;
                }
                if let Ok(base_n) = n_str.parse::<usize>() {
                    if base_n >= 2 {
                        let cur_n = surf.sync_counts.get(f).copied().unwrap_or(0);
                        if cur_n == 0 || cur_n * 2 <= base_n {
                            d.sync_drift.push(format!("{f} ({base_n} -> {cur_n} sync/lock sites)"));
                        }
                    }
                }
            }
        }
    }
    if g.meta.contains_key("baseline_public_struct_fields") || g.meta.contains_key("baseline_public_struct_types") {
        let base_fields: BTreeSet<&str> = g
            .meta
            .get("baseline_public_struct_fields")
            .map(|s| s.split(',').filter(|x| !x.is_empty()).collect())
            .unwrap_or_default();
        let mut base_types: BTreeSet<&str> = base_fields
            .iter()
            .filter_map(|e| e.rsplit_once('.').map(|(ty, _)| ty))
            .collect();
        if let Some(pst_csv) = g.meta.get("baseline_public_struct_types") {
            base_types.extend(pst_csv.split(',').filter(|s| !s.is_empty()));
        }
        for cur in &surf.public_struct_fields {
            if let Some((ty, _)) = cur.rsplit_once('.') {
                if base_types.contains(ty) && !base_fields.contains(cur.as_str()) {
                    d.added_public_struct_fields.push(cur.clone());
                    let is_opt = surf.public_struct_field_opt.get(cur).copied().unwrap_or(false);
                    let tname = ty.rsplit_once("::").map(|(_, n)| n).unwrap_or(ty);
                    let directly_tested = surf.tested_struct_types.contains(tname);
                    if !is_opt && !directly_tested {
                        d.untested_non_optional_struct_fields.push(cur.clone());
                    }
                }
            }
        }
    }
    d
}

fn save_baseline_if_absent(g: &mut OntologyGraph) {
    save_baseline_if_absent_with_source(g, None, true);
}

fn save_baseline_if_absent_with_source(
    g: &mut OntologyGraph,
    source: Option<&dyn SourceView>,
    allow_host_meta: bool,
) {
    if !g.meta.contains_key("baseline_tests") {
        let surf = scan_repo_surface_with_source(g, source);
        let mut all_imports: BTreeSet<String> = surf.app_imports.keys().cloned().collect();
        all_imports.extend(surf.test_imports.keys().cloned());
        g.meta.insert("baseline_tests".into(), surf.tests.into_iter().collect::<Vec<_>>().join(","));
        g.meta.insert("baseline_imports".into(), all_imports.into_iter().collect::<Vec<_>>().join(","));
        g.meta.insert("baseline_app_imports".into(), surf.app_imports.keys().cloned().collect::<Vec<_>>().join(","));
        g.meta.insert("baseline_files".into(), surf.files.into_iter().collect::<Vec<_>>().join(","));
        let sc: Vec<String> = surf.sync_counts.iter().map(|(f, n)| format!("{f}:{n}")).collect();
        g.meta.insert("baseline_sync_counts".into(), sc.join(","));
        g.meta.insert(
            "baseline_public_struct_types".into(),
            surf.public_struct_types.into_iter().collect::<Vec<_>>().join(","),
        );
        g.meta.insert(
            "baseline_public_struct_fields".into(),
            surf.public_struct_fields.into_iter().collect::<Vec<_>>().join(","),
        );
    }
    if !allow_host_meta {
        return;
    }
    if !g.meta.contains_key("git_head") {
        if let Some(rd) = infer_repo_dir(g, None) {
            if let Ok(o) = Command::new("git").args(["-C", &rd.to_string_lossy(), "rev-parse", "--short", "HEAD"]).output() {
                if o.status.success() {
                    let sha = String::from_utf8_lossy(&o.stdout).trim().to_string();
                    if !sha.is_empty() { g.meta.insert("git_head".into(), sha); }
                }
            }
        }
    }
    if !g.meta.contains_key("host_chip") {
        if let Ok(o) = Command::new("sysctl").args(["-n", "machdep.cpu.brand_string"]).output() {
            if o.status.success() {
                let chip = String::from_utf8_lossy(&o.stdout).trim().to_string();
                if !chip.is_empty() { g.meta.insert("host_chip".into(), chip); }
            }
        }
    }
}

/// Universal language-agnostic graph ingestion from LSP / TS 7.1 / gopls / clangd / pyright / rust-analyzer.
/// Accepts clean TSV lines (`A\tid\tpath`, `S\tsym_id\tfile:L1-L2\tsig`, `E\tsrc\trel\tdst\tanchor\tnote`, `Y\tsync_id\tfile:L#\tvalue`)
/// so `onto-oracle` stays zero-dependency and compiler-grade without hand-rolled language parsers.
fn cmd_ingest_graph(g: &mut OntologyGraph, src_path: &str) -> Result<(), String> {
    let txt = if src_path == "-" {
        use std::io::Read;
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).map_err(|e| format!("read stdin: {e}"))?;
        s
    } else {
        fs::read_to_string(src_path).map_err(|e| format!("read {src_path}: {e}"))?
    };

    // Cleanly replace raw code index when ingesting a fresh compiler/LSP graph
    g.nodes.retain(|_, n| !is_raw_code_node(n));
    g.edges.retain(|e| !is_raw_code_edge(e));

    let (mut n_a, mut n_s, mut n_e, mut n_y) = (0usize, 0usize, 0usize, 0usize);
    for line in txt.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') { continue; }
        let p: Vec<&str> = t.split('\t').collect();
        match p.first().copied() {
            Some("A") if p.len() >= 3 => {
                let id = p[1].to_string();
                g.anchors.insert(id.clone(), Anchor { id, raw_date: String::new(), iso_date: String::new(), path: p[2].to_string() });
                n_a += 1;
            }
            Some("S") if p.len() >= 3 => {
                let sid = p[1].to_string();
                let loc = p[2].to_string();
                let sig = p.get(3).copied().unwrap_or("");
                let val = if sig.is_empty() { loc.clone() } else { format!("{loc} | {sig}") };
                g.nodes.insert(
                    sid.clone(),
                    Node { id: sid, kind: "symbol".into(), value: val, anchor: loc, date: String::new(), status: "VERIFIED".into(), proof: String::new(), hash: String::new() },
                );
                n_s += 1;
            }
            Some("E") if p.len() >= 4 => {
                let anchor = p.get(4).copied().unwrap_or("").to_string();
                let note = p.get(5).copied().unwrap_or("").to_string();
                if push_unique_edge(g, p[1].to_string(), p[2].to_string(), p[3].to_string(), anchor, note) {
                    n_e += 1;
                }
            }
            Some("Y") if p.len() >= 4 => {
                let yid = p[1].to_string();
                g.nodes.insert(
                    yid.clone(),
                    Node { id: yid, kind: "sync_site".into(), value: p[3].to_string(), anchor: p[2].to_string(), date: String::new(), status: "VERIFIED".into(), proof: String::new(), hash: String::new() },
                );
                n_y += 1;
            }
            _ => {}
        }
    }
    save_baseline_if_absent(g);
    let (relocated, staled) = refresh_working_anchors(g);
    println!("INGESTED_GRAPH {n_a} anchors, {n_s} symbols, {n_e} edges, {n_y} sync_sites (anchors: {relocated} relocated, {staled} stale)");
    Ok(())
}

/// Pure-Rust mechanical diff-line boundary mutator (Sheriff v3 Layer B).
/// Mutates boundary operators (`<=`<->`<`, `>=`<->`>`, `==`<->`!=`, `&&`<->`||`, `== 0`<->`<= 0`, `+ 1`<->`- 1`)
/// one line at a time, runs `<test_cmd>`, ALWAYS restores original file, and records surviving mutants as open `mutant` nodes.
fn cmd_mutate(
    g: &mut OntologyGraph,
    rel_file: &str,
    test_cmd: &str,
    target_lines: &[usize],
    max_mutants: usize,
    timeout_secs: u64,
) -> Result<(), String> {
    let a = resolve_anchor(g, rel_file)
        .ok_or_else(|| format!("unknown anchor {rel_file:?} (ingest-code or ingest-file first)"))?;
    let aid = a.id.clone();
    let fpath = PathBuf::from(&a.path);
    let orig = fs::read_to_string(&fpath).map_err(|e| format!("read {}: {e}", fpath.display()))?;
    let lines: Vec<&str> = orig.lines().collect();

    let swaps: &[(&str, &str)] = &[
        ("<=", "<"),
        (">=", ">"),
        (" < ", " <= "),
        (" > ", " >= "),
        ("==", "!="),
        ("!=", "=="),
        ("&&", "||"),
        ("||", "&&"),
        (" and ", " or "),
        (" or ", " and "),
        ("+ 1", "- 1"),
        ("- 1", "+ 1"),
    ];

    let mut candidates: Vec<(usize, usize, String, String)> = Vec::new(); // (lno, op_idx, desc, mutated_line)
    let mut total_found = 0usize;
    for (idx, line) in lines.iter().enumerate() {
        let lno = idx + 1;
        if !target_lines.is_empty() && !target_lines.contains(&lno) {
            continue;
        }
        let t = line.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with('#') || t.starts_with("/*") || t.starts_with('*') || t.starts_with("import ") || t.starts_with("from ") {
            continue;
        }
        let mut op_idx = 0usize;
        for &(from, to) in swaps {
            if let Some(pos) = line.find(from) {
                total_found += 1;
                if candidates.len() < max_mutants {
                    let mutated = format!("{}{}{}", &line[..pos], to, &line[pos + from.len()..]);
                    candidates.push((lno, op_idx, format!("{from} -> {to}"), mutated));
                }
                op_idx += 1;
            }
        }
    }

    if candidates.is_empty() {
        println!("MUTATE [{aid}]: UNCHECKED (0 boundary mutants generated — never rubber-stamp 0/0!)");
        return Ok(());
    }

    // P0-08: Require a passing baseline BEFORE classifying any mutant so failing suites cannot fake kills.
    let mut base_cmd = Command::new("bash");
    base_cmd.env("PYTHONDONTWRITEBYTECODE", "1").arg("-lc").arg(test_cmd);
    let (base_ok, _, _) = run_with_timeout(base_cmd, timeout_secs)?;
    if !base_ok {
        return Err(format!("MUTATE [{aid}] aborted: baseline test command failed before mutation — cannot classify mutants"));
    }

    struct FileRestoreGuard<'a> {
        path: &'a Path,
        orig: &'a str,
        armed: bool,
    }
    impl<'a> Drop for FileRestoreGuard<'a> {
        fn drop(&mut self) {
            if self.armed {
                let _ = fs::write(self.path, self.orig);
            }
        }
    }

    let mut killed = 0usize;
    let mut survived = 0usize;
    let mut timed_out = 0usize;
    let mut killed_mids: BTreeSet<String> = BTreeSet::new();
    // P1-D: Use canonical path slug (not basename stem) so two same-stem files never share mutant IDs or waivers.
    let canon_slug: String = {
        let p = Path::new(&aid);
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("mut");
        if aid.contains('/') || aid.contains('\\') {
            let parent = p.parent().and_then(|d| d.to_str()).unwrap_or("");
            let slug: String = format!("{parent}_{stem}")
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                .collect();
            slug.trim_matches('_').to_string()
        } else {
            stem.to_string()
        }
    };
    for (lno, op_idx, desc, new_line) in &candidates {
        let mut mod_lines: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
        mod_lines[lno - 1] = new_line.clone();
        let mut patched = mod_lines.join("\n");
        if orig.ends_with('\n') { patched.push('\n'); }
        let mid = if *op_idx == 0 { format!("mutant:{canon_slug}:L{lno}") } else { format!("mutant:{canon_slug}:L{lno}_{op_idx}") };
        let mut guard = FileRestoreGuard { path: &fpath, orig: &orig, armed: true };
        fs::write(&fpath, &patched).map_err(|e| format!("write mutant: {e}"))?;
        let mut cmd = Command::new("bash");
        // CRITICAL: Prevent Python .pyc bytecode poisoning when mutating & restoring within the same integer second!
        cmd.env("PYTHONDONTWRITEBYTECODE", "1").arg("-lc").arg(test_cmd);
        let run_res = run_with_timeout(cmd, timeout_secs);
        // P1-D: Disarm restore guard ONLY AFTER successful restore.
        fs::write(&fpath, &orig).map_err(|e| format!("restore {}: {e}", fpath.display()))?;
        guard.armed = false;
        let (ok, _, stderr) = run_res?;
        let is_timeout = !ok && (stderr.contains("timeout (") || stderr.contains("timed out"));
        if is_timeout {
            timed_out += 1;
            println!("  TIMEOUT  [{mid}] {aid}:L{lno} ({desc}) — execution timed out (not counted as killed)");
        } else if ok {
            survived += 1;
            let h = window_hash(&lines, lno - 1);
            // Respect previously WAIVED equivalent mutants!
            let is_waived = g.nodes.get(&mid).map(|n| n.status == "WAIVED").unwrap_or(false);
            if !is_waived {
                g.nodes.insert(
                    mid.clone(),
                    Node {
                        id: mid.clone(),
                        kind: "mutant".into(),
                        value: format!("SURVIVED ({desc}): {}", lines[lno - 1].trim().chars().take(90).collect::<String>()),
                        anchor: format!("{aid}:L{lno}"),
                        date: String::new(),
                        status: "OPEN".into(),
                        proof: String::new(),
                        hash: h,
                    },
                );
                println!("  SURVIVED [{mid}] {aid}:L{lno} ({desc})");
            } else {
                println!("  WAIVED   [{mid}] {aid}:L{lno} ({desc})");
            }
        } else {
            killed += 1;
            killed_mids.insert(mid);
        }
    }
    let _ = timed_out;
    // P0-08: Update ONLY the exact mutants actually executed and killed, recording dynamic `KILLED_IN_TEST`
    // (never false `PROVED`, and never closing untested mutants just because `survived == 0`).
    let mut auto_closed = 0usize;
    for mid in &killed_mids {
        if let Some(n) = g.nodes.get_mut(mid) {
            if n.kind == "mutant" && !matches!(n.status.as_str(), "KILLED_IN_TEST" | "WAIVED") {
                n.status = "KILLED_IN_TEST".into();
                n.proof = format!("killed dynamically by mutate({aid})");
                auto_closed += 1;
            }
        }
    }
    let skipped = total_found.saturating_sub(candidates.len());
    println!(
        "MUTATE [{aid}]: killed={killed}/{} survived={survived} auto_closed={auto_closed}{}",
        candidates.len(),
        if skipped > 0 { format!(" (capped: {skipped} more operators skipped; raise --max or pass --lines)") } else { String::new() }
    );
    Ok(())
}

pub fn cmd_prove_quiet(
    g: &mut OntologyGraph,
    primary_id: &str,
    extra_nodes: &[String],
    expect_red: bool,
    py_code: Option<&str>,
    py_file: Option<&str>,
    shell_cmd: Option<&str>,
    timeout_secs: u64,
    quiet: bool,
) -> Result<(), String> {
    cmd_prove_in_dir(
        g,
        primary_id,
        extra_nodes,
        expect_red,
        py_code,
        py_file,
        shell_cmd,
        timeout_secs,
        None,
        quiet,
    )
}

pub fn cmd_prove_in_dir(
    g: &mut OntologyGraph,
    primary_id: &str,
    extra_nodes: &[String],
    expect_red: bool,
    py_code: Option<&str>,
    py_file: Option<&str>,
    shell_cmd: Option<&str>,
    timeout_secs: u64,
    explicit_cwd: Option<&Path>,
    quiet: bool,
) -> Result<(), String> {
    let work_dir = infer_workspace_cwd(g, explicit_cwd);
    let (ok, stdout, stderr, anchor_lbl, cmd_desc) = if let Some(sc) = shell_cmd {
        let mut cmd = Command::new("bash");
        cmd.arg("-lc").arg(sc);
        if let Some(ref wd) = work_dir {
            cmd.current_dir(wd);
        }
        let (ok, o, e) = run_with_timeout(cmd, timeout_secs)?;
        (ok, o, e, "cmd", sc.to_string())
    } else {
        let code_str = if let Some(fp) = py_file {
            fs::read_to_string(fp).map_err(|e| format!("read py-file {fp}: {e}"))?
        } else {
            py_code.unwrap_or("").to_string()
        };
        let mut cmd = Command::new("python3");
        cmd.arg("-B").arg("-c").arg(&code_str);
        if let Some(ref wd) = work_dir {
            cmd.current_dir(wd);
        }
        let (ok, o, e) = run_with_timeout(cmd, timeout_secs)?;
        (ok, o, e, py_file.unwrap_or("python3"), py_file.unwrap_or("python3").to_string())
    };

    let tail_lines = |s: &str, n: usize| -> String {
        s.lines()
            .filter(|l| !l.trim().is_empty())
            .rev()
            .take(n)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join(" | ")
    };
    let fail_summary = |out_s: &str, err_s: &str| -> String {
        let mut key_lines: Vec<&str> = Vec::new();
        for src in [out_s, err_s] {
            for l in src.lines() {
                let lt = l.trim();
                if lt.contains("FAILED")
                    || lt.contains("panicked at")
                    || lt.starts_with("error[")
                    || lt.starts_with("error:")
                    || lt.contains("AssertionError")
                    || lt.contains("FAIL:")
                {
                    key_lines.push(lt);
                    if key_lines.len() >= 6 { break; }
                }
            }
            if key_lines.len() >= 6 { break; }
        }
        if !key_lines.is_empty() {
            key_lines.join(" | ")
        } else if !stderr.is_empty() && !stdout.is_empty() {
            format!("{} || {}", tail_lines(out_s, 3), tail_lines(err_s, 3))
        } else if !stderr.is_empty() {
            tail_lines(err_s, 6)
        } else {
            tail_lines(out_s, 6)
        }
    };
    let (status, msg): (String, String) = if expect_red {
        let combined = fail_summary(&stdout, &stderr);
        let timed_out = stderr.starts_with("TIMEOUT (");
        let invalid_red = is_invalid_red_failure(timed_out, &format!("{stderr}\n{combined}"));
        if !ok && !invalid_red {
            ("RED_CONFIRMED".to_string(), combined.chars().take(360).collect())
        } else {
            ("DISPROVED".to_string(), format!("expected RED failure (ok={ok}, invalid_red={invalid_red}): {combined}").chars().take(480).collect())
        }
    } else if ok {
        let m = if stdout.is_empty() { "OK".to_string() } else { tail_lines(&stdout, 3) };
        if !quiet && (stdout.lines().count() > 3 || stdout.len() > 220) {
            let preview: Vec<&str> = stdout.lines().take(36).collect();
            println!("PROOF_STDOUT ({} lines):\n{}", stdout.lines().count(), preview.join("\n"));
        }
        // P0-01 honesty invariant: dynamic process exit 0 is a PROCESS_OBSERVATION (`TESTED_DYNAMIC`),
        // NEVER a universal formal proof (`PROVED`).
        ("TESTED_DYNAMIC".to_string(), m.chars().take(240).collect())
    } else {
        let combined = fail_summary(&stdout, &stderr);
        ("DISPROVED".to_string(), combined.chars().take(520).collect())
    };

    let mut targets: Vec<String> = Vec::new();
    let is_existing_target = !extra_nodes.is_empty() || primary_id.contains(',') || g.nodes.contains_key(primary_id);
    // P0-C: Unscoped `check --cmd` (no `--nodes`, primary_id not an existing obligation) MUST ALWAYS record a
    // `proof:*` node so `compute_receipt` surfaces passing runs as `UNKNOWN` and failing runs as `TAINTED`
    // (never falling through to an uninspected `lemma` node).
    let is_unscoped_proof = !is_existing_target;
    let is_shared = !extra_nodes.is_empty() || primary_id.contains(',') || is_unscoped_proof;
    let proof_nid = if !extra_nodes.is_empty() {
        // Prevent positional-ID footgun: if `primary_id` matches an existing working node not in `--nodes`, auto-include it!
        if g.nodes.get(primary_id).map(|n| !is_raw_code_node(n) && n.kind != "proof").unwrap_or(false)
            && !extra_nodes.iter().any(|x| x == primary_id)
        {
            targets.push(primary_id.to_string());
        }
        targets.extend(extra_nodes.iter().cloned());
        if primary_id.starts_with("proof:") { primary_id.to_string() } else { format!("proof:{primary_id}") }
    } else if primary_id.contains(',') {
        for part in primary_id.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            targets.push(part.to_string());
        }
        format!("proof:{}", fnv1a_12(&cmd_desc)[..6].to_string())
    } else if is_unscoped_proof {
        if primary_id.starts_with("proof:") { primary_id.to_string() } else { format!("proof:{primary_id}") }
    } else {
        targets.push(primary_id.to_string());
        primary_id.to_string()
    };

    // Persist exact command + target list so `onto-oracle reprove <proof_id>` can replay after edits!
    let saved_mode = if shell_cmd.is_some() { "cmd" } else if py_file.is_some() { "py-file" } else { "py" };
    let saved_payload = shell_cmd.or(py_file).or(py_code).unwrap_or("");
    g.meta.insert(format!("proof_mode:{proof_nid}"), saved_mode.to_string());
    g.meta.insert(format!("proof_cmd:{proof_nid}"), saved_payload.to_string());
    g.meta.insert(format!("proof_targets:{proof_nid}"), targets.join(","));

    if is_shared {
        let summary_val = format!("{} => {}", cmd_desc.chars().take(80).collect::<String>(), msg);
        g.nodes.insert(
            proof_nid.clone(),
            Node {
                id: proof_nid.clone(),
                kind: "proof".into(),
                value: summary_val,
                anchor: anchor_lbl.into(),
                date: String::new(),
                status: status.clone(),
                proof: format!("targets={}", targets.join(",")),
                hash: fnv1a_12(&msg),
            },
        );
        for tid in &targets {
            let was_red = g.nodes.get(tid).map(|n| n.status == "RED_CONFIRMED" || n.proof.contains("[RED->GREEN]")).unwrap_or(false);
            let tag = if was_red && matches!(status.as_str(), "PROVED" | "TESTED_DYNAMIC") { format!("via={proof_nid} [RED->GREEN]") } else { format!("via={proof_nid}") };
            let entry = g.nodes.entry(tid.clone()).or_insert_with(|| Node {
                id: tid.clone(),
                kind: "lemma".into(),
                value: msg.clone(),
                anchor: anchor_lbl.into(),
                date: String::new(),
                status: status.clone(),
                proof: tag.clone(),
                hash: String::new(),
            });
            entry.status = status.clone();
            entry.proof = tag;
            push_unique_edge(g, proof_nid.clone(), "observed_by".into(), tid.clone(), String::new(), status.clone());
        }
        if !quiet {
            if targets.is_empty() {
                println!("{status} [{proof_nid} (unscoped)]: {msg}");
            } else {
                println!("{status} [{proof_nid} -> {}]: {msg}", targets.join(","));
            }
        }
    } else {
        let tid = &targets[0];
        let was_red = g.nodes.get(tid).map(|n| n.status == "RED_CONFIRMED" || n.proof.contains("[RED->GREEN]")).unwrap_or(false);
        let pmsg = if was_red && matches!(status.as_str(), "PROVED" | "TESTED_DYNAMIC") { format!("[RED->GREEN] {msg}") } else { msg.clone() };
        let entry = g.nodes.entry(tid.clone()).or_insert_with(|| Node {
            id: tid.clone(),
            kind: "lemma".into(),
            value: msg.clone(),
            anchor: anchor_lbl.into(),
            date: String::new(),
            status: status.clone(),
            proof: pmsg.clone(),
            hash: String::new(),
        });
        entry.status = status.clone();
        entry.proof = pmsg;
        if entry.kind == "lemma" {
            entry.value = msg.clone();
        }
        if !quiet {
            println!("{status} [{tid}]: {msg}");
        }
    }
    Ok(())
}

fn cmd_prove(
    g: &mut OntologyGraph,
    primary_id: &str,
    extra_nodes: &[String],
    expect_red: bool,
    py_code: Option<&str>,
    py_file: Option<&str>,
    shell_cmd: Option<&str>,
    timeout_secs: u64,
) -> Result<(), String> {
    cmd_prove_quiet(g, primary_id, extra_nodes, expect_red, py_code, py_file, shell_cmd, timeout_secs, false)
}

fn cmd_export_vault(g: &OntologyGraph, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    let mut written = 0usize;
    let working: Vec<&Node> = g.nodes.values().filter(|n| !is_raw_code_node(n)).collect();
    let mut index = String::from("# Verified Ontology Vault\n\n");
    for n in &working {
        let safe_name = n.id.replace(['/', ':', ' '], "_");
        let mut md = String::new();
        md.push_str("---\n");
        md.push_str(&format!("id: {}\nkind: {}\nstatus: {}\nanchor: \"{}\"\nhash: \"{}\"\n", n.id, n.kind, n.status, n.anchor, n.hash));
        if !n.date.is_empty() { md.push_str(&format!("date: \"{}\"\n", n.date)); }
        md.push_str("---\n\n");
        md.push_str(&format!("# {} ({})\n\n{}\n", n.id, n.kind, n.value));
        if !n.proof.is_empty() {
            md.push_str(&format!("\n**Proof:** `{}`\n", n.proof));
        }
        let outs: Vec<&Edge> = g.edges.iter().filter(|e| e.src == n.id && !is_raw_code_edge(e)).collect();
        let ins: Vec<&Edge> = g.edges.iter().filter(|e| e.dst == n.id && !is_raw_code_edge(e)).collect();
        if !outs.is_empty() {
            md.push_str("\n## Links\n");
            for e in outs {
                md.push_str(&format!("- `{}` → [[{}]]\n", e.rel, e.dst.replace(['/', ':', ' '], "_")));
            }
        }
        if !ins.is_empty() {
            md.push_str("\n## Backlinks\n");
            for e in ins {
                md.push_str(&format!("- [[{}]] → `{}`\n", e.src.replace(['/', ':', ' '], "_"), e.rel));
            }
        }
        fs::write(out_dir.join(format!("{safe_name}.md")), md).map_err(|e| format!("write note: {e}"))?;
        index.push_str(&format!("- [[{safe_name}]] (`{}` | `{}`): {}\n", n.kind, n.status, n.value));
        written += 1;
    }
    fs::write(out_dir.join("_INDEX.md"), index).map_err(|e| format!("write index: {e}"))?;
    println!("EXPORTED_VAULT {written} notes to {}", out_dir.display());
    Ok(())
}

fn is_raw_code_node(n: &Node) -> bool {
    n.kind == "symbol" || n.kind == "sync_site"
}

pub fn is_raw_code_edge(e: &Edge) -> bool {
    e.raw_code
}

fn compute_target_hash(g: &OntologyGraph, target: &str) -> Option<(String, String)> {
    compute_target_hash_with_source(g, target, None)
}

fn compute_target_hash_with_source(
    g: &OntologyGraph,
    target: &str,
    source: Option<&dyn SourceView>,
) -> Option<(String, String)> {
    // Returns (canonical_target_id, content_hash) for either an anchor file or a code symbol node
    let (base_aid, line_range_opt) = if let Some(n) = g.nodes.get(target) {
        let (b, l) = parse_line_anchor(&n.anchor);
        (b, l)
    } else {
        let (b, l) = parse_line_anchor(target);
        (b, l)
    };
    let a = resolve_anchor(g, &base_aid)?;
    let (txt, base_lno) = read_anchor_slice_with_source(a, source)?;
    let h = if let Some(lno) = line_range_opt {
        let lines: Vec<&str> = txt.lines().collect();
        let lo = lno.saturating_sub(base_lno);
        let hi = (lo + 40).min(lines.len());
        fnv1a_12(&lines[lo.min(hi)..hi].join("\n"))
    } else {
        fnv1a_12(&txt)
    };
    let canonical = if g.nodes.contains_key(target) { target.to_string() } else { a.id.clone() };
    Some((canonical, h))
}

fn cmd_kv_attach(g: &mut OntologyGraph, target: &str, slab_path: &str, tokens: usize, mode: &str) -> Result<(), String> {
    let (canonical, content_hash) = compute_target_hash(g, target)
        .unwrap_or_else(|| (target.to_string(), String::from("unhashed")));
    let rec = format!("{slab_path}|{content_hash}|{tokens}|{mode}");
    g.meta.insert(format!("kv:{canonical}"), rec);
    println!("KV_ATTACHED [{canonical}] -> {slab_path} (hash={content_hash}, tokens={tokens}, mode={mode})");
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReceiptReport {
    pub receipt_hash: String,
    pub verdict: &'static str,
    pub spec_lines: Vec<String>,
    pub proof_lines: Vec<String>,
    pub trust_items: Vec<String>,
    pub unaccounted: Vec<String>,
    pub taints: Vec<String>,
    pub unknowns: Vec<String>,
}

fn infer_repo_dir(g: &OntologyGraph, explicit: Option<&str>) -> Option<PathBuf> {
    if let Some(d) = explicit {
        return Some(PathBuf::from(d));
    }
    for a in g.anchors.values() {
        let p = Path::new(anchor_file_path(&a.path));
        if p.exists() {
            let mut cur = p.parent();
            while let Some(dir) = cur {
                if dir.join(".git").exists() {
                    return Some(dir.to_path_buf());
                }
                cur = dir.parent();
            }
            return None;
        }
    }
    None
}

pub fn compute_receipt(g: &OntologyGraph, explicit_repo: Option<&str>) -> ReceiptReport {
    compute_receipt_with_source(g, explicit_repo, None)
}

pub fn compute_receipt_with_source(
    g: &OntologyGraph,
    explicit_repo: Option<&str>,
    source: Option<&dyn SourceView>,
) -> ReceiptReport {
    let mut spec_nodes: Vec<&Node> = g
        .nodes
        .values()
        .filter(|n| matches!(n.kind.as_str(), "constraint" | "invariant"))
        .collect();
    spec_nodes.sort_by(|a, b| a.id.cmp(&b.id));
    let spec_lines: Vec<String> = spec_nodes
        .iter()
        .map(|n| {
            let p = if n.proof.is_empty() { String::new() } else { format!(" | {}", n.proof) };
            format!("{} ({}) [{}|{}] = {}{}", n.id, n.kind, n.status, n.anchor, n.value, p)
        })
        .collect();

    // RSI-012: include all executed proof nodes AND standalone proved claims/bugs/reproducers not already in SPEC_SURFACE
    let mut proof_nodes: Vec<&Node> = g
        .nodes
        .values()
        .filter(|n| {
            n.kind == "proof"
                || (!is_raw_code_node(n)
                    && !matches!(n.kind.as_str(), "constraint" | "invariant")
                    && matches!(n.status.as_str(), "PROVED" | "TESTED_DYNAMIC" | "RED_CONFIRMED")
                    && !n.proof.is_empty())
        })
        .collect();
    proof_nodes.sort_by(|a, b| a.id.cmp(&b.id));
    let proof_lines: Vec<String> = proof_nodes
        .iter()
        .map(|n| {
            let extra = if n.kind == "proof" {
                n.value.chars().take(110).collect::<String>()
            } else {
                format!("({}) {} | {}", n.kind, n.value.chars().take(80).collect::<String>(), n.proof)
            };
            format!("{} [{}] {}", n.id, n.status, extra)
        })
        .collect();

    let mut trust_items: Vec<String> = Vec::new();
    let mut taints: Vec<String> = Vec::new();
    let mut unknowns: Vec<String> = Vec::new();
    let mut tracked_obligations = 0usize;
    for n in g.nodes.values().filter(|n| !is_raw_code_node(n) && n.kind != "proof") {
        if n.kind == "assumption" {
            tracked_obligations += 1;
            // P0-03: bare `fact` or line-presence `VERIFIED` edges NEVER discharge an assumption;
            // only a formally certified node (`CERTIFIED`) can resolve via edge.
            let resolved_by_edge = g.edges.iter().any(|e| {
                e.dst == n.id
                    && e.rel == "proves"
                    && g.nodes.get(&e.src).map(|s| s.status == "CERTIFIED").unwrap_or(false)
            });
            let eff_status = if resolved_by_edge && !matches!(n.status.as_str(), "CERTIFIED" | "DISPROVED" | "REFUTED" | "WAIVED") {
                "RESOLVED_BY_CERTIFIED_EDGE"
            } else {
                n.status.as_str()
            };
            trust_items.push(format!("ASSUMPTION [{}|{}] {} = {}", eff_status, n.anchor, n.id, n.value));
            if matches!(n.status.as_str(), "STALE" | "STALE_PROOF" | "AMBIGUOUS_RELOC" | "DISPROVED" | "CONFLICT") {
                taints.push(format!("{}:{}", n.status.to_lowercase(), n.id));
            } else if n.status == "TESTED_DYNAMIC" {
                unknowns.push(format!("dynamic_command_only:assumption:{}", n.id));
            } else if n.status == "REFUTED" {
                unknowns.push(format!("dynamic_refutation_only:assumption:{}", n.id));
            } else if n.status == "WAIVED" {
                unknowns.push(format!("waived_assumption:{}", n.id));
            } else if !resolved_by_edge && n.status != "CERTIFIED" {
                taints.push(format!("ungrounded_assumption:{}", n.id));
            }
        } else if matches!(n.kind.as_str(), "candidate" | "theorem") {
            tracked_obligations += 1;
            let eff = n.status.as_str();
            if eff == "REFUTED" {
                trust_items.push(format!("REFUTED [{}] {} = {} ({})", n.anchor, n.id, n.value, n.proof));
                unknowns.push(format!("dynamic_refutation_only:{}:{}", n.kind, n.id));
            } else if eff == "TESTED_DYNAMIC" {
                unknowns.push(format!("dynamic_command_only:{}:{}", n.kind, n.id));
            } else if eff == "WAIVED" {
                unknowns.push(format!("waived_{}:{}", n.kind, n.id));
            } else if eff != "CERTIFIED" {
                taints.push(format!("open_{}:{}", n.kind, n.id));
            }
        } else if n.kind == "axiom" {
            tracked_obligations += 1;
            trust_items.push(format!("AXIOM [{}|{}] {} = {}{}", n.status, n.anchor, n.id, n.value, if n.proof.is_empty() { String::new() } else { format!(" | {}", n.proof) }));
            if matches!(n.status.as_str(), "STALE" | "STALE_PROOF" | "AMBIGUOUS_RELOC" | "UNVERIFIED" | "DISPROVED" | "CONFLICT") {
                taints.push(format!("invalid_axiom:{}:{}", n.status.to_lowercase(), n.id));
            } else if n.status != "CERTIFIED" {
                unknowns.push(format!("unverified_axiom:{}", n.id));
            }
        } else if n.kind == "obligation" {
            tracked_obligations += 1;
            let disp_suffix = if n.proof.is_empty() { String::new() } else { format!(" ({})", n.proof) };
            trust_items.push(format!(
                "SHERIFF_OBLIGATION [{}|{}] {} = {}{}",
                n.status, n.anchor, n.id, n.value, disp_suffix
            ));
            match n.status.as_str() {
                "CERTIFIED" => {}
                "RESOLVED" | "REFUTED" | "COVERED_BY_WITNESS" => {
                    unknowns.push(format!("disposed_sheriff_obligation:{}:{}", n.status.to_lowercase(), n.id));
                }
                _ => {
                    taints.push(format!("open_sheriff_obligation:{}", n.id));
                }
            }
        } else if n.status == "WAIVED" {
            tracked_obligations += 1;
            trust_items.push(format!("WAIVED_OBLIGATION [{}] {} ({})", n.anchor, n.id, n.proof));
            unknowns.push(format!("waived_obligation:{}", n.id));
        } else if matches!(n.status.as_str(), "STALE" | "STALE_PROOF" | "AMBIGUOUS_RELOC" | "DISPROVED" | "CONFLICT" | "UNVERIFIED") {
            tracked_obligations += 1;
            taints.push(format!("{}:{}", n.status.to_lowercase(), n.id));
        } else if matches!(n.kind.as_str(), "constraint" | "invariant" | "bug" | "edit" | "mutant") {
            tracked_obligations += 1;
            match n.status.as_str() {
                "CERTIFIED" => {}
                "TESTED_DYNAMIC" | "KILLED_IN_TEST" => unknowns.push(format!("dynamic_command_only:{}:{}", n.kind, n.id)),
                "PROVED" => unknowns.push(format!("legacy_unverified:{}:{}", n.kind, n.id)),
                _ => unknowns.push(format!("unverified_obligation:{}:{}", n.kind, n.id)),
            }
        }
    }
    for n in g.nodes.values().filter(|n| n.kind == "proof") {
        if n.status == "DISPROVED" {
            taints.push(format!("failed_check:{}", n.id));
        } else if n.status == "TESTED_DYNAMIC" {
            unknowns.push(format!("dynamic_observation_only:{}", n.id));
        }
    }
    if tracked_obligations == 0 {
        unknowns.push("empty_spec_inventory".into());
    }

    let mut accounted_paths: BTreeSet<String> = BTreeSet::new();
    for n in g.nodes.values().filter(|n| matches!(n.kind.as_str(), "edit" | "bug" | "constraint" | "invariant" | "fact")) {
        let (base, _) = parse_line_anchor(&n.anchor);
        let norm = crate::native_graph::normalize_anchor_path(&base);
        if !norm.is_empty() { accounted_paths.insert(norm); }
    }
    let mut unaccounted: Vec<String> = Vec::new();
    let mut unaccounted_set: BTreeSet<String> = BTreeSet::new();
    let is_memory_bank = g.meta.get("vault_kind").map(String::as_str) == Some("memory_bank")
        || g.meta.contains_key("bank_root");
    let allow_host_git = !is_memory_bank
        && (explicit_repo.is_some() || source.map(|v| v.host_root().is_some()).unwrap_or(true));
    if allow_host_git {
    if let Some(repo_dir) = infer_repo_dir(g, explicit_repo) {
        let scope_prefix: Option<String> = g.meta.get("baseline_root").and_then(|br| {
            let br_p = fs::canonicalize(br).unwrap_or_else(|_| PathBuf::from(br));
            let rd_p = fs::canonicalize(&repo_dir).unwrap_or_else(|_| repo_dir.clone());
            br_p.strip_prefix(&rd_p)
                .ok()
                .map(|rel| rel.to_string_lossy().replace('\\', "/"))
                .filter(|s| !s.is_empty())
        });
        if let Ok(out) = Command::new("git")
            .args(["-C", &repo_dir.to_string_lossy(), "status", "--porcelain=v1"])
            .output()
        {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout);
                for line in s.lines() {
                    if line.len() > 3 {
                        let path = line[3..].trim().trim_matches('"');
                        if let Some(ref sp) = scope_prefix {
                            if !path.starts_with(sp) {
                                continue;
                            }
                        }
                        if path.is_empty()
                            || path.ends_with(".onto")
                            || path.ends_with(".onto.lock")
                            || path.ends_with("/Cargo.lock")
                            || path == "Cargo.lock"
                            || path.ends_with("/go.sum")
                            || path == "go.sum"
                            || path.ends_with("/package-lock.json")
                            || path.ends_with("/pnpm-lock.yaml")
                            || path.ends_with("/yarn.lock")
                            || path.contains("/target/")
                            || path.starts_with("target/")
                            || path.contains("__pycache__")
                            || path.contains("node_modules/")
                        {
                            continue;
                        }
                        // Exact normalized repo-relative identity (strip scope_prefix if indexed on subdir), NEVER suffix match (N16)!
                        let rel_norm = if let Some(ref sp) = scope_prefix {
                            path.strip_prefix(sp).unwrap_or(path).trim_start_matches('/')
                        } else {
                            path
                        };
                        let norm_path = crate::native_graph::normalize_anchor_path(rel_norm);
                        let covered = accounted_paths.contains(&norm_path)
                            || accounted_paths.contains(&crate::native_graph::normalize_anchor_path(path));
                        if !covered && unaccounted_set.insert(path.to_string()) {
                            unaccounted.push(path.to_string());
                        }
                    }
                }
            }
        }
    }
    }

    // RSI-011 & RSI-008: works in BOTH git and non-git repos (e.g. Docker /app containers)!
    let rdiff = diff_repo_surface_with_source(g, source);
    for err in &rdiff.scan_errors {
        trust_items.push(format!("WARN|SCAN_INCOMPLETE: {err}"));
        unknowns.push(format!("scan_incomplete:{err}"));
    }
    for nf in &rdiff.new_files {
        if !is_test_path(nf) {
            let norm_nf = crate::native_graph::normalize_anchor_path(nf);
            let covered = accounted_paths.contains(&norm_nf);
            if !covered && unaccounted_set.insert(nf.clone()) {
                unaccounted.push(nf.clone());
            }
        }
    }
    if !rdiff.dropped_tests.is_empty() {
        trust_items.push(format!("DROPPED_P2P_TESTS ({}): {:?}", rdiff.dropped_tests.len(), &rdiff.dropped_tests[..rdiff.dropped_tests.len().min(6)]));
        for dt in &rdiff.dropped_tests {
            taints.push(format!("dropped_p2p_test:{dt}"));
        }
    }
    if !rdiff.new_app_imports.is_empty() {
        trust_items.push(format!(
            "NEW_APP_IMPORTS ({} — reuse baseline repo imports instead of adding new dependencies): {:?}",
            rdiff.new_app_imports.len(),
            &rdiff.new_app_imports[..rdiff.new_app_imports.len().min(10)]
        ));
    }
    if !rdiff.new_test_imports.is_empty() {
        trust_items.push(format!(
            "NEW_TEST_IMPORTS ({} — move scratch test files to /tmp/ or reuse baseline imports): {:?}",
            rdiff.new_test_imports.len(),
            &rdiff.new_test_imports[..rdiff.new_test_imports.len().min(8)]
        ));
    }
    let total_new_imps = rdiff.new_app_imports.len() + rdiff.new_test_imports.len();
    if total_new_imps > 0 {
        taints.push(format!("new_imports_vs_baseline:{total_new_imps}"));
    }
    if !rdiff.sync_drift.is_empty() {
        // P0-05: never suppress sync drift via lexical keyword matching on proof names.
        trust_items.push(format!("WARN|SYNC_TOPOLOGY_DRIFT: {:?}", &rdiff.sync_drift[..rdiff.sync_drift.len().min(6)]));
        taints.push(format!("sync_topology_drift_unproved:{}", rdiff.sync_drift.len()));
    }
    for entry in &rdiff.added_public_struct_fields {
        trust_items.push(format!(
            "WARN|PUBLIC_STRUCT_FIELD_ADDED: {entry} (verify direct default-init callers on BOTH safety and resource/bound invariants)"
        ));
        unknowns.push(format!("public_struct_field_added:{entry}"));
    }
    for entry in &rdiff.untested_non_optional_struct_fields {
        trust_items.push(format!(
            "TAINT|UNTESTED_PUBLIC_STRUCT_FIELD_ADDED: {entry} (non-optional default on existing public struct with 0 direct struct-construction tests — use optional/neutral default OR add direct PublicFn(items, Struct{{}}) test)"
        ));
        taints.push(format!("untested_public_struct_field_added:{entry}"));
    }
    if let Some(contam) = g.meta.get("contaminated_gpu") {
        trust_items.push(format!("CONTAMINATED_GPU_MEASUREMENT: {contam}"));
        taints.push("contaminated_gpu_measurement".into());
    }
    if !unaccounted.is_empty() {
        taints.push(format!("unaccounted_touched_paths:{}", unaccounted.len()));
    }

    // P0-02 honest 3-state verdict lattice:
    //   TAINTED   -> confirmed violation / failure / stale anchor / ungrounded assumption
    //   UNKNOWN   -> zero confirmed violations, but obligations are dynamic-only / unverified / empty
    //   UNTAINTED -> nonempty obligation inventory with complete certified coverage and zero taints
    let verdict = match crate::scalars::compute_verdict_code(taints.len() as u64, unknowns.len() as u64) {
        0 => "UNTAINTED",
        1 => "UNKNOWN",
        _ => "TAINTED",
    };
    let mut digest_in = format!("{}\n{}\n", crate::audit::SCOPE_JSON, crate::audit::TCB_JSON);
    digest_in.push_str(&format!(
        "rev={}|verdict={}\n",
        g.meta.get("workspace_revision").map(String::as_str).unwrap_or("0"),
        verdict
    ));
    for n in g.nodes.values().filter(|n| !is_raw_code_node(n)) {
        digest_in.push_str(&format!(
            "N|{}|{}|{}|{}|{}|{}|{}\n",
            n.id, n.kind, n.status, n.anchor, n.hash, n.value, n.proof
        ));
    }
    let mut working_edges: Vec<_> = g
        .edges
        .iter()
        .filter(|e| !is_raw_code_edge(e))
        .map(|e| (e.src.as_str(), e.rel.as_str(), e.dst.as_str(), e.anchor.as_str(), e.note.as_str()))
        .collect();
    working_edges.sort_unstable();
    for (src, rel, dst, anchor, note) in working_edges {
        digest_in.push_str(&format!("E|{src}|{rel}|{dst}|{anchor}|{note}\n"));
    }
    for pl in &proof_lines {
        digest_in.push_str(&format!("PR|{pl}\n"));
    }
    for ti in &trust_items {
        digest_in.push_str(&format!("TR|{ti}\n"));
    }
    for t in &taints {
        digest_in.push_str(&format!("T|{t}\n"));
    }
    for u in &unknowns {
        digest_in.push_str(&format!("U|{u}\n"));
    }
    for p in &unaccounted {
        digest_in.push_str(&format!("P|{p}\n"));
    }
    // P1-1: include Swarm Bus episodes, branch witnesses, and L2 handles in evidence identity.
    for (k, v) in &g.meta {
        if k.starts_with("ep:") || k.starts_with("wit:") || k.starts_with("l2:") {
            digest_in.push_str(&format!("M|{k}|{v}\n"));
        }
    }
    let receipt_hash = fnv1a_12(&digest_in);
    ReceiptReport { receipt_hash, verdict, spec_lines, proof_lines, trust_items, unaccounted, taints, unknowns }
}

pub fn format_worker_packet(g: &OntologyGraph, target: &str, budget_toks: usize) -> String {
    format_worker_packet_impl(g, target, budget_toks, None, None)
}

pub fn format_worker_packet_with_source(
    g: &OntologyGraph,
    target: &str,
    budget_toks: usize,
    source: Option<&dyn SourceView>,
) -> String {
    format_worker_packet_impl(g, target, budget_toks, None, source)
}

pub fn format_worker_packet_with_counter(
    g: &OntologyGraph,
    target: &str,
    budget_toks: usize,
    count_tokens: &dyn Fn(&str) -> usize,
) -> String {
    format_worker_packet_impl(g, target, budget_toks, Some(count_tokens), None)
}

pub fn format_worker_packet_with_counter_and_source(
    g: &OntologyGraph,
    target: &str,
    budget_toks: usize,
    count_tokens: &dyn Fn(&str) -> usize,
    source: Option<&dyn SourceView>,
) -> String {
    format_worker_packet_impl(g, target, budget_toks, Some(count_tokens), source)
}

fn format_worker_packet_impl(
    g: &OntologyGraph,
    target: &str,
    budget_toks: usize,
    count_tokens: Option<&dyn Fn(&str) -> usize>,
    source: Option<&dyn SourceView>,
) -> String {
    let max_chars = budget_toks.saturating_mul(4);
    let root_cap_chars = (max_chars * 42) / 100;
    let task_cap_chars = (max_chars * 84) / 100;
    let root_cap_toks = (budget_toks * 42) / 100;
    let task_cap_toks = (budget_toks * 84) / 100;
    let mut out = String::new();
    let push_capped = |buf: &mut String, line: &str, cap_chars: usize, cap_toks: usize| -> bool {
        if let Some(counter) = count_tokens {
            let prev_len = buf.len();
            buf.push_str(line);
            buf.push('\n');
            if counter(buf) > cap_toks.min(budget_toks) {
                buf.truncate(prev_len);
                return false;
            }
            true
        } else {
            if buf.len() + line.len() + 1 > cap_chars {
                return false;
            }
            buf.push_str(line);
            buf.push('\n');
            true
        }
    };
    let _ = push_capped(&mut out, &format!("=== WORKER PACKET (target={target} | budget={budget_toks}t) ==="), max_chars, budget_toks);

    // 1. ROOT_PLAN: global constraints, invariants, assumptions, and cross-file edit summary
    let _ = push_capped(&mut out, "[ROOT_PLAN]", max_chars, budget_toks);
    let is_live_work_node = |n: &Node| -> bool {
        !is_raw_code_node(n)
            && n.kind != "proof"
            && !matches!(
                n.status.as_str(),
                "DISPROVED" | "UNVERIFIED" | "STALE" | "STALE_PROOF" | "AMBIGUOUS_RELOC"
            )
    };
    let mut root_nodes: Vec<&Node> = g
        .nodes
        .values()
        .filter(|n| is_live_work_node(n))
        .filter(|n| matches!(n.kind.as_str(), "constraint" | "invariant" | "assumption" | "edit" | "plan"))
        .collect();
    let r_rank = |k: &str| match k { "constraint" => 0u8, "invariant" => 1, "assumption" => 2, "edit" => 3, _ => 4 };
    root_nodes.sort_by(|a, b| r_rank(&a.kind).cmp(&r_rank(&b.kind)).then(a.id.cmp(&b.id)));
    for n in &root_nodes {
        let ln = format!("  - {} ({}) [{}|{}] = {}", n.id, n.kind, n.status, n.anchor, n.value.chars().take(80).collect::<String>());
        if !push_capped(&mut out, &ln, root_cap_chars, root_cap_toks) {
            let _ = push_capped(&mut out, "  ... (root plan capped)", max_chars, budget_toks);
            break;
        }
    }

    // 2. YOUR_TASK: nodes touching <target> + 1-hop neighbors + incident edges
    let _ = push_capped(&mut out, "[YOUR_TASK]", max_chars, budget_toks);
    let tl = target.to_lowercase();
    let mut focal_ids: BTreeSet<String> = BTreeSet::new();
    for n in g.nodes.values().filter(|n| is_live_work_node(n)) {
        if tl.is_empty()
            || n.id.to_lowercase().contains(&tl)
            || n.anchor.to_lowercase().contains(&tl)
            || n.value.to_lowercase().contains(&tl)
        {
            focal_ids.insert(n.id.clone());
        }
    }
    let mut neighbor_ids: BTreeSet<String> = focal_ids.clone();
    for e in &g.edges {
        if e.src.starts_with("proof:") { continue; }
        if focal_ids.contains(&e.src) && g.nodes.get(&e.dst).map(is_live_work_node).unwrap_or(false) {
            neighbor_ids.insert(e.dst.clone());
        } else if focal_ids.contains(&e.dst) && g.nodes.get(&e.src).map(is_live_work_node).unwrap_or(false) {
            neighbor_ids.insert(e.src.clone());
        }
    }
    for id in &neighbor_ids {
        if let Some(n) = g.nodes.get(id) {
            let tag = if focal_ids.contains(id) { "*" } else { "+" };
            let p = if n.proof.is_empty() { String::new() } else { format!(" | {}", n.proof) };
            let ln = format!("  {tag} {} ({}) [{}|{}] = {}{}", n.id, n.kind, n.status, n.anchor, n.value.chars().take(90).collect::<String>(), p);
            if !push_capped(&mut out, &ln, task_cap_chars, task_cap_toks) { break; }
        }
    }
    // Fresh-vault fallback: if no working nodes touch <target> yet, surface its sync sites & top symbols so `ask <file>` is immediately useful!
    if neighbor_ids.is_empty() && !tl.is_empty() {
        let mut sync_hits: Vec<&Node> = g
            .nodes
            .values()
            .filter(|n| n.kind == "sync_site" && (n.anchor.to_lowercase().contains(&tl) || n.id.to_lowercase().contains(&tl)))
            .collect();
        sync_hits.sort_by(|a, b| a.anchor.cmp(&b.anchor));
        for s in sync_hits.iter().take(6) {
            let ln = format!("  S [{}] {}", s.anchor, s.value.chars().take(90).collect::<String>());
            if !push_capped(&mut out, &ln, task_cap_chars, task_cap_toks) { break; }
        }
        let mut sym_hits: Vec<&Node> = g
            .nodes
            .values()
            .filter(|n| n.kind == "symbol" && (n.anchor.to_lowercase().contains(&tl) || n.id.to_lowercase().contains(&tl)))
            .collect();
        sym_hits.sort_by(|a, b| a.id.cmp(&b.id));
        for s in sym_hits.iter().take(8) {
            let ln = format!("  F {} -> {}", s.id, s.value.chars().take(80).collect::<String>());
            if !push_capped(&mut out, &ln, task_cap_chars, task_cap_toks) { break; }
        }
    }
    let mut edge_n = 0usize;
    for e in &g.edges {
        if e.src.starts_with("proof:") { continue; }
        let touches = focal_ids.contains(&e.src) || focal_ids.contains(&e.dst)
            || (!tl.is_empty() && (e.src.to_lowercase().contains(&tl) || e.dst.to_lowercase().contains(&tl)));
        if touches {
            let ln = format!("  E {} --{}--> {}", e.src, e.rel, e.dst);
            if !push_capped(&mut out, &ln, task_cap_chars, task_cap_toks) { break; }
            edge_n += 1;
            if edge_n >= 10 { break; }
        }
    }

    // 3. KV_MOUNT: mountable file/symbol slabs for <target> + 1-hop targets
    let _ = push_capped(&mut out, "[KV_MOUNT]", max_chars, budget_toks);
    let mut mount_targets: BTreeSet<String> = BTreeSet::new();
    for a in g.anchors.values() {
        if !tl.is_empty() && a.id.to_lowercase().contains(&tl) {
            mount_targets.insert(a.id.clone());
        }
    }
    for id in &neighbor_ids {
        if g.meta.contains_key(&format!("kv:{id}")) || g.anchors.contains_key(id) {
            mount_targets.insert(id.clone());
        } else if let Some(n) = g.nodes.get(id) {
            let (base_a, _) = parse_line_anchor(&n.anchor);
            if !base_a.is_empty() {
                if let Some(a) = resolve_anchor(g, &base_a) {
                    mount_targets.insert(a.id.clone());
                } else {
                    mount_targets.insert(base_a);
                }
            }
        }
    }
    for t in &mount_targets {
        let ln = if let Some(val) = g.meta.get(&format!("kv:{t}")) {
            let parts: Vec<&str> = val.split('|').collect();
            let slab = parts.first().copied().unwrap_or("");
            let saved_h = parts.get(1).copied().unwrap_or("");
            let toks: usize = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
            let cur_h = compute_target_hash_with_source(g, t, source).map(|(_, h)| h).unwrap_or_else(|| "missing".into());
            let allow_host_slab_stat = source.map(|v| v.host_root().is_some()).unwrap_or(true);
            let slab_ok = if allow_host_slab_stat {
                Path::new(slab).exists() || saved_h == "unhashed"
            } else {
                !slab.is_empty()
            };
            let ok = (saved_h == cur_h || saved_h == "unhashed") && slab_ok;
            if ok {
                format!("  [FRESH_KV] {t} -> {slab} ({toks}t)")
            } else {
                format!("  [STALE_KV] {t} -> {slab} (re-prefill)")
            }
        } else {
            format!("  [NO_KV]    {t}")
        };
        if !push_capped(&mut out, &ln, max_chars, budget_toks) { break; }
    }
    // 4. FIELD_PROVENANCE: for type/struct/field symbol queries, connect declaration/defaults,
    // writes/builders, discarded parameters, runtime guards, and test assertions in one shot.
    if !target.is_empty()
        && !target.contains('/')
        && !target.contains('\\')
        && !target.contains('.')
        && max_chars.saturating_sub(out.len()) >= 48
    {
        let prov_lines = collect_field_provenance(g, target, source);
        if !prov_lines.is_empty() && push_capped(&mut out, "[FIELD_PROVENANCE]", max_chars, budget_toks) {
            for ln in prov_lines {
                if !push_capped(&mut out, &ln, max_chars, budget_toks) {
                    break;
                }
            }
        }
    }
    // 5. BOUNDARIES: scale-invariant cut around <target> (outside interacting files, untested PUBLIC_ENTRY, async edges)
    if !mount_targets.is_empty() {
        let cut = crate::native_graph::compute_boundary_cut(g, &mount_targets, is_test_path);
        if !cut.outside_boundaries.is_empty() || !cut.untested_public_entries.is_empty() || !cut.async_boundaries.is_empty() {
            if push_capped(&mut out, "[BOUNDARIES]", max_chars, budget_toks) {
                for (f, cnt, why) in cut.outside_boundaries.iter().take(4) {
                    let ln = format!("  +OUTSIDE {f} ({cnt}e: {why})");
                    if !push_capped(&mut out, &ln, max_chars, budget_toks) { break; }
                }
                for pe in cut.untested_public_entries.iter().take(3) {
                    let ln = format!("  !PUBLIC_ENTRY(0_tests) {pe}");
                    if !push_capped(&mut out, &ln, max_chars, budget_toks) { break; }
                }
                for ae in cut.async_boundaries.iter().take(3) {
                    let ln = format!("  ~ASYNC {ae}");
                    if !push_capped(&mut out, &ln, max_chars, budget_toks) { break; }
                }
            }
        }
    }
    out
}

fn contains_whole_ident(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut start = 0usize;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let left_ok = abs == 0 || !is_id(hb[abs - 1]);
        let right = abs + nb.len();
        let right_ok = right == hb.len() || !is_id(hb[right]);
        if left_ok && right_ok {
            return true;
        }
        start = abs + needle.len();
    }
    false
}

fn extract_struct_fields_from_lines(lines: &[&str], start_idx: usize, ext: &str) -> Vec<(String, usize, String)> {
    let mut fields = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut depth: i32 = 0;
    let mut paren_depth: i32 = 0;
    let mut entered = false;
    let is_c_like = matches!(ext, "c" | "cc" | "cpp" | "cxx" | "h" | "hpp" | "hh");
    for (off, raw) in lines.iter().skip(start_idx).take(80).enumerate() {
        let lno = start_idx + off + 1;
        let stripped = crate::native_graph::strip_code_literals_and_comments(raw, ext);
        let st = stripped.trim();
        let opens = st.chars().filter(|&c| c == '{').count() as i32;
        let closes = st.chars().filter(|&c| c == '}').count() as i32;
        let p_opens = st.chars().filter(|&c| c == '(').count() as i32;
        let p_closes = st.chars().filter(|&c| c == ')').count() as i32;
        let prev_depth = depth;
        let prev_paren = paren_depth;
        if opens > 0 {
            entered = true;
        }
        depth += opens - closes;
        paren_depth = if st.ends_with(';') || depth <= 0 {
            0
        } else {
            (paren_depth + p_opens - p_closes).max(0)
        };
        if off > 0 && prev_depth == 1 && prev_paren == 0 && !st.is_empty() && !st.starts_with('}') {
            let trimmed_raw = raw.trim();
            if st.ends_with(':')
                || st.starts_with("using ")
                || st.starts_with("typedef ")
                || st.starts_with("friend ")
                || st.starts_with("static_assert")
                || st.starts_with("return ")
                || st.starts_with("func ")
                || st.starts_with("fn ")
                || st.starts_with("pub fn ")
                || st.starts_with("pub async fn ")
            {
                // skip access specifiers / methods / aliases
            } else {
                let candidate: Option<&str> = if is_c_like {
                    let before_eq = st.split('=').next().unwrap_or(st).trim();
                    let before_semi = before_eq.trim_end_matches(';').trim();
                    if st.ends_with(';')
                        && !before_eq.contains('(')
                        && !before_eq.contains(')')
                        && before_semi.split_whitespace().count() >= 2
                    {
                        before_semi
                            .split(|c: char| !is_ident_char(c))
                            .filter(|t| {
                                !t.is_empty()
                                    && !matches!(
                                        *t,
                                        "const"
                                            | "volatile"
                                            | "mutable"
                                            | "override"
                                            | "final"
                                            | "noexcept"
                                            | "default"
                                            | "delete"
                                            | "virtual"
                                            | "explicit"
                                            | "return"
                                            | "inline"
                                    )
                            })
                            .next_back()
                    } else {
                        None
                    }
                } else if ext == "rs" {
                    let lhs = st.split(':').next().unwrap_or("").trim();
                    let lhs = lhs
                        .strip_prefix("pub(crate) ")
                        .or_else(|| lhs.strip_prefix("pub(super) "))
                        .or_else(|| lhs.strip_prefix("pub "))
                        .unwrap_or(lhs)
                        .trim();
                    if st.contains(':') && !lhs.contains('(') {
                        first_ident(lhs)
                    } else {
                        None
                    }
                } else if ext == "go" {
                    if !st.contains('(') && st.split_whitespace().count() >= 2 {
                        first_ident(st)
                    } else {
                        None
                    }
                } else if matches!(ext, "ts" | "tsx" | "js" | "jsx" | "mjs") {
                    let lhs = st.split(|c| c == ':' || c == '?' || c == '=').next().unwrap_or("").trim();
                    let lhs = lhs
                        .strip_prefix("readonly ")
                        .or_else(|| lhs.strip_prefix("public "))
                        .or_else(|| lhs.strip_prefix("private "))
                        .unwrap_or(lhs)
                        .trim();
                    if (st.contains(':') || st.contains('=')) && !lhs.contains('(') {
                        first_ident(lhs)
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(fname) = candidate {
                    if fname.len() >= 2 && !is_common_kw(fname) && seen.insert(fname.to_string()) {
                        fields.push((fname.to_string(), lno, trimmed_raw.chars().take(100).collect()));
                        if fields.len() >= 6 {
                            break;
                        }
                    }
                }
            }
        }
        if entered && depth <= 0 {
            break;
        }
    }
    fields
}

fn line_writes_field(st: &str, field: &str) -> bool {
    let mut start = 0usize;
    while let Some(pos) = st[start..].find(field) {
        let abs = start + pos;
        let hb = st.as_bytes();
        let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        let left_ok = abs == 0 || !is_id(hb[abs - 1]);
        let right = abs + field.len();
        let right_ok = right == hb.len() || !is_id(hb[right]);
        if left_ok && right_ok {
            let before = st[..abs].trim_end();
            let is_member_access = before.ends_with('.') || before.ends_with("->") || before.is_empty();
            let after = st[right..].trim_start();
            let is_assign_or_mut = (after.starts_with('=') && !after.starts_with("=="))
                || after.starts_with("+=")
                || after.starts_with("-=")
                || after.starts_with("|=")
                || after.starts_with("&=")
                || after.starts_with("++")
                || after.starts_with("--")
                || after.starts_with(".push_back(")
                || after.starts_with(".emplace_back(")
                || after.starts_with(".push(")
                || after.starts_with(".insert(")
                || after.starts_with(".erase(")
                || after.starts_with(".pop_back(")
                || after.starts_with(".append(")
                || after.starts_with(".clear(")
                || after.starts_with(".assign(")
                || after.starts_with(".resize(")
                || after.starts_with(".swap(");
            if is_member_access && is_assign_or_mut {
                return true;
            }
        }
        start = abs + field.len();
    }
    false
}

fn line_declares_field(st: &str, field: &str) -> bool {
    let Some(pos) = st.find(field) else { return false; };
    let before = st[..pos].trim();
    if before.is_empty() || before.ends_with('.') || before.ends_with("->") || before.contains('(') {
        return false;
    }
    let after = st[pos + field.len()..].trim_start();
    (after.starts_with(';') || (after.starts_with('=') && !after.starts_with("==")) || after.starts_with(':'))
        && !before.starts_with("return")
        && !before.starts_with("if")
        && !before.starts_with("const auto")
        && !before.starts_with("auto ")
        && !before.starts_with("let ")
        && !before.starts_with("var ")
}

fn collect_field_provenance(
    g: &OntologyGraph,
    target: &str,
    source: Option<&dyn SourceView>,
) -> Vec<String> {
    let tl = target.to_lowercase();
    let mut decl_lines: Vec<String> = Vec::new();
    let mut decl_locs: BTreeSet<(String, usize)> = BTreeSet::new();
    let mut fields: Vec<String> = Vec::new();
    let mut type_files: BTreeSet<String> = BTreeSet::new();

    // 1. Check if `target` matches a struct/class/type symbol definition.
    let mut type_syms: Vec<(&str, &str)> = Vec::new();
    for n in g.nodes.values() {
        if n.kind != "symbol" {
            continue;
        }
        let bare = n.id.rsplit("::").next().unwrap_or("");
        if bare.eq_ignore_ascii_case(target) {
            type_syms.push((n.id.as_str(), n.anchor.as_str()));
        }
    }
    type_syms.sort_by(|a, b| a.1.cmp(b.1));
    for (_, anc) in type_syms.iter().take(4) {
        let (rel, lno_opt) = parse_line_anchor(anc);
        let Some(lno) = lno_opt else { continue; };
        let Some(a) = g.anchors.get(&rel) else { continue; };
        let ext = Path::new(&rel).extension().and_then(|s| s.to_str()).unwrap_or("");
        if !is_code_ext(ext) {
            continue;
        }
        let Some((txt, _)) = read_anchor_slice_with_source(a, source) else { continue; };
        let lines: Vec<&str> = txt.lines().collect();
        if lno == 0 || lno > lines.len() {
            continue;
        }
        let head = lines[lno - 1].trim();
        let is_type_decl = head.contains("struct ")
            || head.contains("class ")
            || head.contains("interface ")
            || (ext == "go" && head.starts_with("type ") && head.contains("struct"));
        if !is_type_decl {
            continue;
        }
        type_files.insert(rel.clone());
        for (fname, flno, ftxt) in extract_struct_fields_from_lines(&lines, lno - 1, ext) {
            decl_locs.insert((rel.clone(), flno));
            decl_lines.push(format!("  DECL    {rel}:L{flno}  {ftxt}"));
            if !fields.iter().any(|f| f == &fname) {
                fields.push(fname);
            }
        }
    }

    // 2. Fallback: if no struct matched `target`, treat `target` directly as a field name if identifier-like.
    if fields.is_empty()
        && target.len() >= 4
        && target.chars().all(is_ident_char)
        && !is_common_kw(&tl)
    {
        fields.push(target.to_string());
    }
    if fields.is_empty() {
        return Vec::new();
    }

    // 3. Scan code anchors with separate prod/test quotas so large repos never starve test assertions,
    // and check on-disk metadata size before reading when `source` is None.
    let mut prod_files: Vec<(&String, &Anchor)> = Vec::new();
    let mut test_files: Vec<(&String, &Anchor)> = Vec::new();
    for (rel, anc) in &g.anchors {
        let ext = Path::new(rel.as_str()).extension().and_then(|s| s.to_str()).unwrap_or("");
        if !is_code_ext(ext) {
            continue;
        }
        if is_test_path(rel) {
            test_files.push((rel, anc));
        } else {
            prod_files.push((rel, anc));
        }
    }
    let sort_prio = |(a, _): &(&String, &Anchor), (b, _): &(&String, &Anchor)| {
        let a_prio = (!type_files.contains(*a), !a.to_lowercase().contains(&tl));
        let b_prio = (!type_files.contains(*b), !b.to_lowercase().contains(&tl));
        a_prio.cmp(&b_prio).then_with(|| a.cmp(b))
    };
    prod_files.sort_by(sort_prio);
    test_files.sort_by(sort_prio);
    let scan_files: Vec<(&String, &Anchor)> = prod_files
        .into_iter()
        .take(40)
        .chain(test_files.into_iter().take(20))
        .collect();

    let mut writes: Vec<String> = Vec::new();
    let mut discards: Vec<String> = Vec::new();
    let mut guards: Vec<String> = Vec::new();
    let mut reads: Vec<String> = Vec::new();
    let mut tests: Vec<String> = Vec::new();
    let mut seen_sites: BTreeSet<(String, usize)> = decl_locs.clone();
    let direct_field_mode = decl_lines.is_empty();

    for (rel, anc) in scan_files {
        let ext = Path::new(rel.as_str()).extension().and_then(|s| s.to_str()).unwrap_or("");
        if source.is_none() && !type_files.contains(rel) {
            if let Ok(md) = fs::metadata(anchor_file_path(&anc.path)) {
                if md.len() > 192 * 1024 {
                    continue;
                }
            }
        }
        let Some((txt, _)) = read_anchor_slice_with_source(anc, source) else { continue; };
        if txt.len() > 192 * 1024 && !type_files.contains(rel) {
            continue;
        }
        let file_mentions_target = contains_whole_ident(&txt, target);
        let file_mentions_any_field = fields.iter().any(|f| txt.contains(f.as_str()));
        if !file_mentions_target && !file_mentions_any_field {
            continue;
        }
        let is_test = is_test_path(rel);
        for (li, raw_line) in txt.lines().enumerate() {
            let lno = li + 1;
            let stripped = crate::native_graph::strip_code_literals_and_comments(raw_line, ext);
            let st = stripped.trim();
            if st.is_empty() {
                continue;
            }
            if !is_test && file_mentions_target && discards.len() < 2 {
                let is_discard = (st.starts_with("(void)") && st.ends_with(';'))
                    || (st.starts_with("static_cast<void>(") && st.ends_with(';'))
                    || (ext == "go" && st.starts_with("_ = "));
                if is_discard && seen_sites.insert((rel.clone(), lno)) {
                    discards.push(format!(
                        "  DISCARD {rel}:L{lno}  {}",
                        raw_line.trim().chars().take(100).collect::<String>()
                    ));
                    continue;
                }
            }
            let Some(matched_field) = fields.iter().find(|f| contains_whole_ident(st, f)) else {
                continue;
            };
            if !seen_sites.insert((rel.clone(), lno)) {
                continue;
            }
            let snippet: String = raw_line.trim().chars().take(100).collect();
            if is_test {
                if tests.len() < 3 {
                    tests.push(format!("  TEST    {rel}:L{lno}  {snippet}"));
                }
            } else if direct_field_mode && line_declares_field(st, matched_field) {
                if decl_lines.len() < 4 {
                    decl_lines.push(format!("  DECL    {rel}:L{lno}  {snippet}"));
                }
            } else if line_writes_field(st, matched_field) {
                if writes.len() < 4 {
                    writes.push(format!("  WRITE   {rel}:L{lno}  {snippet}"));
                }
            } else if st.starts_with("if ")
                || st.starts_with("if(")
                || st.starts_with("else if")
                || st.starts_with("while ")
                || st.starts_with("while(")
                || st.starts_with("switch ")
                || st.starts_with("return ")
                || st.contains("==")
                || st.contains("!=")
                || st.contains(".empty()")
                || st.contains(".is_empty()")
                || st.contains("len(")
            {
                if guards.len() < 4 {
                    guards.push(format!("  GUARD   {rel}:L{lno}  {snippet}"));
                }
            } else if reads.len() < 2 {
                reads.push(format!("  READ    {rel}:L{lno}  {snippet}"));
            }
        }
    }

    // If fallback direct-field mode found zero real sites, stay silent.
    if decl_lines.is_empty() && writes.is_empty() && guards.is_empty() && reads.is_empty() && tests.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    out.extend(decl_lines);
    out.extend(writes);
    out.extend(discards);
    out.extend(guards);
    out.extend(reads);
    out.extend(tests);
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanSlice {
    pub slice: usize,
    pub wave: usize,
    pub name: String,
    pub depends_on: Vec<String>,
    pub cycle_broken: bool,
    pub editable: Vec<String>,
    pub create: Vec<String>,
    pub readonly_deps: Vec<String>,
    pub nodes: Vec<String>,
    pub sync_sites: usize,
    pub lock_hotspot: bool,
    pub est_prompt_toks: usize,
    pub est_gen_toks: usize,
    pub rec_ctx: usize,
    pub outside_boundaries: Vec<String>,
    pub untested_public_entries: Vec<String>,
    pub async_boundaries: Vec<String>,
}

pub fn compute_plan_slices(g: &OntologyGraph) -> (Vec<PlanSlice>, usize, Vec<String>) {
    compute_plan_slices_with_source(g, None)
}

pub fn compute_plan_slices_with_source(
    g: &OntologyGraph,
    source: Option<&dyn SourceView>,
) -> (Vec<PlanSlice>, usize, Vec<String>) {
    let mut touched_files: BTreeSet<String> = BTreeSet::new();
    let mut file_nodes: BTreeMap<String, Vec<&Node>> = BTreeMap::new();
    let mut valid_working: Vec<&Node> = Vec::new();
    for n in g.nodes.values().filter(|n| {
        !is_raw_code_node(n)
            && n.kind != "proof"
            && !matches!(
                n.status.as_str(),
                "DISPROVED" | "UNVERIFIED" | "STALE" | "STALE_PROOF" | "AMBIGUOUS_RELOC"
            )
    }) {
        if matches!(n.kind.as_str(), "plan" | "bug" | "edit" | "invariant" | "constraint") {
            valid_working.push(n);
        }
    }
    let has_explicit_plan_or_edit = valid_working
        .iter()
        .any(|n| matches!(n.kind.as_str(), "plan" | "edit") && !n.anchor.is_empty());
    let mut evidence_only_files: BTreeSet<String> = BTreeSet::new();
    for n in &valid_working {
        let (base_a, _) = parse_line_anchor(&n.anchor);
        if let Some(a) = resolve_anchor(g, &base_a) {
            if !a.id.is_empty() {
                if !has_explicit_plan_or_edit || matches!(n.kind.as_str(), "plan" | "edit") {
                    touched_files.insert(a.id.clone());
                } else {
                    evidence_only_files.insert(a.id.clone());
                }
                file_nodes.entry(a.id.clone()).or_default().push(n);
            }
        }
    }
    for f in &touched_files {
        evidence_only_files.remove(f);
    }
    let mut sync_counts: BTreeMap<String, usize> = BTreeMap::new();
    for n in g.nodes.values().filter(|n| n.kind == "sync_site") {
        let (base_a, _) = parse_line_anchor(&n.anchor);
        if let Some(a) = resolve_anchor(g, &base_a) {
            if !a.id.is_empty() && !is_test_path(&a.id) {
                *sync_counts.entry(a.id.clone()).or_default() += 1;
            }
        }
    }
    let mut auto_lock_hotspots: BTreeSet<String> = BTreeSet::new();
    if !touched_files.is_empty() {
        let mut connected_to_touched: BTreeSet<String> = BTreeSet::new();
        for e in &g.edges {
            if matches!(e.rel.as_str(), "imports" | "async_boundary") {
                let src_f = e.src.strip_prefix("file:").unwrap_or(&e.src);
                let dst_f = e.dst.strip_prefix("file:").unwrap_or(&e.dst);
                if touched_files.contains(src_f) {
                    connected_to_touched.insert(dst_f.to_string());
                }
                if touched_files.contains(dst_f) {
                    connected_to_touched.insert(src_f.to_string());
                }
            }
        }
        for (f, cnt) in &sync_counts {
            if *cnt >= 3
                && !touched_files.contains(f)
                && !evidence_only_files.contains(f)
                && connected_to_touched.contains(f)
            {
                touched_files.insert(f.clone());
                auto_lock_hotspots.insert(f.clone());
            }
        }
    }
    let mut uncovered_siblings: BTreeSet<String> = BTreeSet::new();
    for e in &g.edges {
        if e.rel == "imports" {
            let src_f = e.src.strip_prefix("file:").unwrap_or(&e.src);
            let dst_f = e.dst.strip_prefix("file:").unwrap_or(&e.dst);
            if touched_files.contains(src_f) && !touched_files.contains(dst_f) && !is_test_path(dst_f) && g.anchors.contains_key(dst_f) {
                uncovered_siblings.insert(dst_f.to_string());
            }
            if touched_files.contains(dst_f) && !touched_files.contains(src_f) && !is_test_path(src_f) && g.anchors.contains_key(src_f) {
                uncovered_siblings.insert(src_f.to_string());
            }
        }
    }
    let stem_of = |rel: &str| -> String {
        Path::new(rel).file_stem().and_then(|s| s.to_str()).unwrap_or(rel).to_string()
    };
    let ext_of = |rel: &str| -> String {
        Path::new(rel).extension().and_then(|s| s.to_str()).unwrap_or("").to_string()
    };
    let mut stem_ext_counts: HashMap<(String, String), usize> = HashMap::new();
    for f in &touched_files {
        *stem_ext_counts.entry((stem_of(f), ext_of(f))).or_insert(0) += 1;
    }
    let is_generic_stem = |st: &str| matches!(st, "lib" | "mod" | "main" | "index" | "__init__");
    let mut slice_files: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for f in &touched_files {
        let st = stem_of(f);
        let ex = ext_of(f);
        let disambig = is_generic_stem(&st)
            || stem_ext_counts.get(&(st.clone(), ex)).copied().unwrap_or(0) > 1;
        let base_key = if disambig {
            match f.rsplit_once('.') {
                Some((b, _)) if !b.is_empty() => b.to_string(),
                _ => f.clone(),
            }
        } else {
            st
        };
        let key = if is_test_path(f) { format!("\x01test:{base_key}") } else { format!("\x00prod:{base_key}") };
        slice_files.entry(key).or_default().push(f.clone());
    }
    let mut file_to_slice: HashMap<String, String> = HashMap::new();
    for (sk, flist) in &slice_files {
        for f in flist { file_to_slice.insert(f.clone(), sk.clone()); }
    }
    // Collapse pre-existing repo import-cycle SCCs (e.g., Python `app.py <-> commands.py`) into a single
    // co-edited slice via Tarjan's SCC algorithm, so real repo circular imports NEVER spuriously set
    // `cycle_broken = true` and abort Turn-0 plans (explicit spec `depends_on` cycles are still rejected!).
    let mut imp_adj: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for sk in slice_files.keys() {
        imp_adj.insert(sk.clone(), BTreeSet::new());
    }
    for e in &g.edges {
        if e.rel == "imports" {
            let src_f = e.src.strip_prefix("file:").unwrap_or(&e.src);
            let dst_f = e.dst.strip_prefix("file:").unwrap_or(&e.dst);
            if let (Some(src_sk), Some(dst_sk)) = (file_to_slice.get(src_f), file_to_slice.get(dst_f)) {
                if src_sk != dst_sk {
                    imp_adj.entry(src_sk.clone()).or_default().insert(dst_sk.clone());
                }
            }
        }
    }
    let sccs = {
        struct Tarjan<'a> {
            adj: &'a BTreeMap<String, BTreeSet<String>>,
            idx: usize,
            index: HashMap<String, usize>,
            lowlink: HashMap<String, usize>,
            stack: Vec<String>,
            on_stack: HashSet<String>,
            out: Vec<Vec<String>>,
        }
        impl<'a> Tarjan<'a> {
            fn visit(&mut self, v: &str) {
                let v_idx = self.idx;
                self.idx += 1;
                self.index.insert(v.to_string(), v_idx);
                self.lowlink.insert(v.to_string(), v_idx);
                self.stack.push(v.to_string());
                self.on_stack.insert(v.to_string());
                if let Some(nbrs) = self.adj.get(v) {
                    for w in nbrs {
                        if !self.index.contains_key(w.as_str()) {
                            self.visit(w);
                            let wl = self.lowlink[w.as_str()];
                            let vl = self.lowlink.get_mut(v).unwrap();
                            if wl < *vl { *vl = wl; }
                        } else if self.on_stack.contains(w.as_str()) {
                            let wi = self.index[w.as_str()];
                            let vl = self.lowlink.get_mut(v).unwrap();
                            if wi < *vl { *vl = wi; }
                        }
                    }
                }
                if self.lowlink[v] == self.index[v] {
                    let mut comp = Vec::new();
                    while let Some(w) = self.stack.pop() {
                        self.on_stack.remove(&w);
                        let done = w == v;
                        comp.push(w);
                        if done { break; }
                    }
                    comp.sort();
                    self.out.push(comp);
                }
            }
        }
        let mut t = Tarjan {
            adj: &imp_adj,
            idx: 0,
            index: HashMap::new(),
            lowlink: HashMap::new(),
            stack: Vec::new(),
            on_stack: HashSet::new(),
            out: Vec::new(),
        };
        for k in imp_adj.keys() {
            if !t.index.contains_key(k.as_str()) {
                t.visit(k);
            }
        }
        t.out
    };
    // Detect explicit working-node `depends_on`/`requires` cycles BEFORE SCC collapse in O(V+E) via Tarjan SCC,
    // so standalone `ask plan --json` ALWAYS flags `cycle_broken = true` even inside an import SCC!
    let explicit_cycle_nodes: HashSet<String> = {
        let mut nadj: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut self_loops: HashSet<String> = HashSet::new();
        for e in &g.edges {
            if matches!(e.rel.as_str(), "depends_on" | "requires") {
                if e.src == e.dst {
                    self_loops.insert(e.src.clone());
                }
                nadj.entry(e.src.clone()).or_default().insert(e.dst.clone());
                nadj.entry(e.dst.clone()).or_default();
            }
        }
        struct NodeTarjan<'a> {
            adj: &'a BTreeMap<String, BTreeSet<String>>,
            idx: usize,
            index: HashMap<String, usize>,
            lowlink: HashMap<String, usize>,
            stack: Vec<String>,
            on_stack: HashSet<String>,
            cyc: HashSet<String>,
        }
        impl<'a> NodeTarjan<'a> {
            fn visit(&mut self, v: &str) {
                let vi = self.idx;
                self.idx += 1;
                self.index.insert(v.to_string(), vi);
                self.lowlink.insert(v.to_string(), vi);
                self.stack.push(v.to_string());
                self.on_stack.insert(v.to_string());
                if let Some(nbrs) = self.adj.get(v) {
                    for w in nbrs {
                        if !self.index.contains_key(w.as_str()) {
                            self.visit(w);
                            let wl = self.lowlink[w.as_str()];
                            let vl = self.lowlink.get_mut(v).unwrap();
                            if wl < *vl { *vl = wl; }
                        } else if self.on_stack.contains(w.as_str()) {
                            let wi = self.index[w.as_str()];
                            let vl = self.lowlink.get_mut(v).unwrap();
                            if wi < *vl { *vl = wi; }
                        }
                    }
                }
                if self.lowlink[v] == self.index[v] {
                    let mut comp = Vec::new();
                    while let Some(w) = self.stack.pop() {
                        self.on_stack.remove(&w);
                        let done = w == v;
                        comp.push(w);
                        if done { break; }
                    }
                    if comp.len() >= 2 {
                        for n in comp {
                            self.cyc.insert(n);
                        }
                    }
                }
            }
        }
        let mut nt = NodeTarjan {
            adj: &nadj,
            idx: 0,
            index: HashMap::new(),
            lowlink: HashMap::new(),
            stack: Vec::new(),
            on_stack: HashSet::new(),
            cyc: self_loops,
        };
        for k in nadj.keys() {
            if !nt.index.contains_key(k.as_str()) {
                nt.visit(k);
            }
        }
        nt.cyc
    };
    if sccs.iter().any(|c| c.len() >= 2) {
        // Pre-compute explicit planner slice adjacency so we NEVER collapse an import SCC `comp`
        // if doing so would create an artificial cycle through an external slice (e.g., imports A<->B
        // while explicit planner ordering is A -> C -> B).
        let mut pre_explicit: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for e in &g.edges {
            if matches!(e.rel.as_str(), "depends_on" | "requires") {
                if let (Some(sn), Some(dn)) = (g.nodes.get(&e.src), g.nodes.get(&e.dst)) {
                    let (sa, _) = parse_line_anchor(&sn.anchor);
                    let (da, _) = parse_line_anchor(&dn.anchor);
                    if let (Some(src_a), Some(dst_a)) = (resolve_anchor(g, &sa), resolve_anchor(g, &da)) {
                        if let (Some(src_sk), Some(dst_sk)) =
                            (file_to_slice.get(&src_a.id), file_to_slice.get(&dst_a.id))
                        {
                            if src_sk != dst_sk {
                                pre_explicit.entry(src_sk.clone()).or_default().insert(dst_sk.clone());
                            }
                        }
                    }
                }
            }
        }
        let scc_would_cycle_explicit = |comp: &[String]| -> bool {
            let members: HashSet<&str> = comp.iter().map(String::as_str).collect();
            // Check if any member can reach an external slice via explicit edges and return to any member.
            for &m in &members {
                let mut seen: HashSet<&str> = HashSet::new();
                let mut stack: Vec<(&str, bool)> = Vec::new();
                if let Some(nbrs) = pre_explicit.get(m) {
                    for n in nbrs {
                        if !members.contains(n.as_str()) {
                            stack.push((n.as_str(), true));
                        }
                    }
                }
                while let Some((cur, left_comp)) = stack.pop() {
                    if !seen.insert(cur) {
                        continue;
                    }
                    if let Some(nbrs) = pre_explicit.get(cur) {
                        for n in nbrs {
                            if left_comp && members.contains(n.as_str()) {
                                return true;
                            }
                            if !seen.contains(n.as_str()) {
                                stack.push((n.as_str(), left_comp || !members.contains(n.as_str())));
                            }
                        }
                    }
                }
            }
            false
        };
        let mut merged_slices: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let existing_singletons: HashSet<String> = sccs
            .iter()
            .filter(|c| c.len() == 1)
            .map(|c| c[0].clone())
            .collect();
        let mut scc_seq = 0usize;
        for comp in sccs {
            if comp.len() == 1 || scc_would_cycle_explicit(&comp) {
                for k in &comp {
                    if let Some(fl) = slice_files.get(k) {
                        merged_slices.insert(k.clone(), fl.clone());
                    }
                }
            } else {
                let all_test = comp.iter().all(|k| k.starts_with("\x01test:"));
                let clean_parts: Vec<&str> = comp
                    .iter()
                    .map(|k| k.strip_prefix("\x00prod:").or_else(|| k.strip_prefix("\x01test:")).unwrap_or(k.as_str()))
                    .collect();
                let base_key = if all_test {
                    format!("\x01test:{}", clean_parts.join("+"))
                } else {
                    format!("\x00prod:{}", clean_parts.join("+"))
                };
                let mut merged_key = base_key.clone();
                while existing_singletons.contains(&merged_key) || merged_slices.contains_key(&merged_key) {
                    scc_seq += 1;
                    merged_key = format!("{base_key}#scc{scc_seq}");
                }
                let mut files = BTreeSet::new();
                for k in &comp {
                    if let Some(fl) = slice_files.get(k) {
                        for f in fl { files.insert(f.clone()); }
                    }
                }
                merged_slices.insert(merged_key, files.into_iter().collect());
            }
        }
        slice_files = merged_slices;
        file_to_slice.clear();
        for (sk, flist) in &slice_files {
            for f in flist { file_to_slice.insert(f.clone(), sk.clone()); }
        }
    }
    let mut deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut ro_deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut slice_evidence_nodes: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    // Track assigned evidence obligations BY NODE ID (never by file!) so linking one obligation on
    // a shared evidence file NEVER drops sibling obligations anchored to that same file.
    let mut assigned_evidence_nodes: BTreeSet<String> = BTreeSet::new();
    for sk in slice_files.keys() {
        deps.insert(sk.clone(), BTreeSet::new());
        ro_deps.insert(sk.clone(), BTreeSet::new());
        slice_evidence_nodes.insert(sk.clone(), BTreeSet::new());
    }
    // Pass 1: Add explicit planner edges (`depends_on`, `requires`, etc.) FIRST so explicit
    // planner cycles remain 100% intact (fail-closed) and planner ordering takes precedence
    // over static barrel-export `imports` edges (e.g., Rust `lib.rs` `mod sub;` vs `@sub -depends_on-> @lib`).
    for e in &g.edges {
        if matches!(e.rel.as_str(), "depends_on" | "requires" | "guards" | "satisfies" | "fixes" | "causes") {
            if let (Some(sn), Some(dn)) = (g.nodes.get(&e.src), g.nodes.get(&e.dst)) {
                let (sa, _) = parse_line_anchor(&sn.anchor);
                let (da, _) = parse_line_anchor(&dn.anchor);
                if let (Some(src_a), Some(dst_a)) = (resolve_anchor(g, &sa), resolve_anchor(g, &da)) {
                    if let Some(src_sk) = file_to_slice.get(&src_a.id) {
                        if matches!(e.rel.as_str(), "depends_on" | "requires") {
                            if let Some(dst_sk) = file_to_slice.get(&dst_a.id) {
                                if src_sk != dst_sk {
                                    deps.entry(src_sk.clone()).or_default().insert(dst_sk.clone());
                                }
                            }
                        }
                        if evidence_only_files.contains(&dst_a.id) {
                            ro_deps.entry(src_sk.clone()).or_default().insert(dst_a.id.clone());
                            slice_evidence_nodes.entry(src_sk.clone()).or_default().insert(dn.id.clone());
                            assigned_evidence_nodes.insert(dn.id.clone());
                        }
                    }
                    // Also handle reverse-linked evidence edges (e.g. `@bug_in_evidence -causes-> @inv_or_plan_in_slice`).
                    if let Some(dst_sk) = file_to_slice.get(&dst_a.id) {
                        if evidence_only_files.contains(&src_a.id) {
                            ro_deps.entry(dst_sk.clone()).or_default().insert(src_a.id.clone());
                            slice_evidence_nodes.entry(dst_sk.clone()).or_default().insert(sn.id.clone());
                            assigned_evidence_nodes.insert(sn.id.clone());
                        }
                    }
                }
            }
        }
    }
    // Pass 2: Add static `imports` ordering edges ONLY when they do not close a cycle against
    // existing ordering edges (always keeping `ro_deps` intact for cross-file read visibility).
    let can_reach = |adj: &BTreeMap<String, BTreeSet<String>>, start: &str, target: &str| -> bool {
        let mut seen: HashSet<&str> = HashSet::new();
        let mut stack: Vec<&str> = vec![start];
        while let Some(cur) = stack.pop() {
            if cur == target {
                return true;
            }
            if !seen.insert(cur) {
                continue;
            }
            if let Some(nbrs) = adj.get(cur) {
                for n in nbrs {
                    if !seen.contains(n.as_str()) {
                        stack.push(n.as_str());
                    }
                }
            }
        }
        false
    };
    let mut candidate_import_deps: BTreeSet<(String, String)> = BTreeSet::new();
    for e in &g.edges {
        if e.rel == "imports" {
            let src_f = e.src.strip_prefix("file:").unwrap_or(&e.src);
            let dst_f = e.dst.strip_prefix("file:").unwrap_or(&e.dst);
            if let Some(src_sk) = file_to_slice.get(src_f) {
                if let Some(dst_sk) = file_to_slice.get(dst_f) {
                    if src_sk != dst_sk {
                        candidate_import_deps.insert((src_sk.clone(), dst_sk.clone()));
                    }
                }
                if !slice_files.get(src_sk).map(|v| v.iter().any(|x| x == dst_f)).unwrap_or(false) {
                    ro_deps.entry(src_sk.clone()).or_default().insert(dst_f.to_string());
                }
            }
        }
    }
    for (src_sk, dst_sk) in candidate_import_deps {
        if !can_reach(&deps, &dst_sk, &src_sk) {
            deps.entry(src_sk).or_default().insert(dst_sk);
        }
    }
    // Preserve EVERY unassigned evidence obligation (even when a sibling obligation on the same file was linked!).
    if let Some(first_sk) = slice_files.keys().next().cloned() {
        for ef in &evidence_only_files {
            if let Some(ns) = file_nodes.get(ef) {
                for n in ns {
                    if !assigned_evidence_nodes.contains(&n.id) {
                        ro_deps.entry(first_sk.clone()).or_default().insert(ef.clone());
                        slice_evidence_nodes.entry(first_sk.clone()).or_default().insert(n.id.clone());
                        assigned_evidence_nodes.insert(n.id.clone());
                    }
                }
            }
        }
    }
    let mut ordered: Vec<(String, usize, bool)> = Vec::new();
    let mut remaining: BTreeSet<String> = slice_files.keys().cloned().collect();
    let mut wave_idx: usize = 0;
    while !remaining.is_empty() {
        let ready: Vec<String> = remaining
            .iter()
            .filter(|sk| deps.get(*sk).map(|ds| ds.iter().all(|d| !remaining.contains(d))).unwrap_or(true))
            .cloned()
            .collect();
        if ready.is_empty() {
            let blocked: Vec<String> = remaining.iter().cloned().collect();
            for b in blocked {
                ordered.push((b.clone(), wave_idx, true));
                remaining.remove(&b);
            }
        } else {
            for r in ready {
                ordered.push((r.clone(), wave_idx, false));
                remaining.remove(&r);
            }
        }
        wave_idx += 1;
    }
    let file_toks = |rel: &str| -> usize {
        g.anchors
            .get(rel)
            .and_then(|a| read_anchor_text(a, source))
            .map(|s| (s.len() + 3) / 4)
            .unwrap_or(200)
    };
    let next_ctx = |tot: usize| -> usize {
        let mut c = 4096usize;
        while c < tot && c < 131_072 { c *= 2; }
        c
    };
    // Build collision-free public slice names from typed internal keys (`\x00prod:` vs `\x01test:`)
    // so production files (even named `src/zzz_test_widget.rs`) can NEVER collide with test slices!
    let mut public_names: HashMap<String, String> = HashMap::new();
    let mut used_public: HashSet<String> = HashSet::new();
    for sk in slice_files.keys() {
        if let Some(base) = sk.strip_prefix("\x00prod:") {
            let mut cand = base.to_string();
            let mut seq = 2usize;
            while used_public.contains(&cand) {
                cand = format!("{base}#{seq}");
                seq += 1;
            }
            public_names.insert(sk.clone(), cand.clone());
            used_public.insert(cand);
        }
    }
    for sk in slice_files.keys() {
        if let Some(stripped) = sk.strip_prefix("\x01test:") {
            let mut cand = if used_public.contains(stripped) {
                format!("test:{stripped}")
            } else {
                stripped.to_string()
            };
            let mut seq = 2usize;
            while used_public.contains(&cand) {
                cand = format!("test:{stripped}#{seq}");
                seq += 1;
            }
            used_public.insert(cand.clone());
            public_names.insert(sk.clone(), cand);
        } else if !public_names.contains_key(sk) {
            public_names.insert(sk.clone(), sk.clone());
            used_public.insert(sk.clone());
        }
    }

    let mut slices = Vec::with_capacity(ordered.len());
    for (idx, (sk, wave, cycle_broken)) in ordered.into_iter().enumerate() {
        let flist = slice_files[&sk].clone();
        let ros: Vec<String> = ro_deps.get(&sk).map(|s| s.iter().cloned().collect()).unwrap_or_default();
        let dep_names: Vec<String> = deps
            .get(&sk)
            .map(|s| {
                s.iter()
                    .map(|d| public_names.get(d).cloned().unwrap_or_else(|| d.clone()))
                    .collect()
            })
            .unwrap_or_default();
        let ed_toks: usize = flist.iter().map(|f| file_toks(f)).sum();
        let ro_toks: usize = ros.iter().map(|f| file_toks(f)).sum();
        let mut bugs = 0usize;
        let mut invs = 0usize;
        let mut spec_bytes = 0usize;
        let mut node_ids: Vec<String> = Vec::new();
        for f in &flist {
            if let Some(ns) = file_nodes.get(f) {
                for n in ns {
                    if n.kind == "bug" { bugs += 1; }
                    if n.kind == "invariant" || n.kind == "constraint" { invs += 1; }
                    spec_bytes += n.value.len() + 40;
                    node_ids.push(n.id.clone());
                }
            }
        }
        if let Some(ev_ns) = slice_evidence_nodes.get(&sk) {
            for nid in ev_ns {
                if !node_ids.contains(nid) {
                    node_ids.push(nid.clone());
                }
            }
        }
        let has_explicit_node_cycle = node_ids.iter().any(|nid| explicit_cycle_nodes.contains(nid));
        let cycle_broken = cycle_broken || has_explicit_node_cycle;
        let sync_n = g.nodes.values().filter(|n| n.kind == "sync_site" && flist.iter().any(|f| n.anchor.starts_with(f))).count();
        let est_prompt = ed_toks + ro_toks + (spec_bytes / 4) + 500;
        let est_gen = (2 * ed_toks + 700 * (bugs + invs).max(1) + 500 * sync_n).max(2048);
        let rec_ctx = next_ctx(est_prompt + est_gen + 1024);
        let is_hotspot = flist.iter().any(|f| auto_lock_hotspots.contains(f));
        let clean_name = public_names.get(&sk).cloned().unwrap_or_else(|| sk.clone());
        let slice_set: BTreeSet<String> = flist.iter().cloned().collect();
        let cut = crate::native_graph::compute_boundary_cut(g, &slice_set, is_test_path);
        let outside_boundaries: Vec<String> = cut
            .outside_boundaries
            .into_iter()
            .take(12)
            .map(|(f, cnt, why)| format!("{f} ({cnt}e:{why})"))
            .collect();
        let create_paths: Vec<String> = {
            let mut cs = BTreeSet::new();
            for (k, owner) in &g.meta {
                if let Some(new_path) = k.strip_prefix("create:") {
                    let norm_owner = crate::native_graph::normalize_anchor_path(owner);
                    if flist.iter().any(|f| f == &norm_owner) && !flist.iter().any(|f| f == new_path) {
                        cs.insert(new_path.to_string());
                    }
                }
            }
            cs.into_iter().collect()
        };
        slices.push(PlanSlice {
            slice: idx + 1,
            wave,
            name: clean_name,
            depends_on: dep_names,
            cycle_broken,
            editable: flist,
            create: create_paths,
            readonly_deps: ros,
            nodes: node_ids,
            sync_sites: sync_n,
            lock_hotspot: is_hotspot,
            est_prompt_toks: est_prompt,
            est_gen_toks: est_gen,
            rec_ctx,
            outside_boundaries,
            untested_public_entries: cut.untested_public_entries,
            async_boundaries: cut.async_boundaries,
        });
    }
    (slices, wave_idx, uncovered_siblings.into_iter().collect())
}

pub fn format_plan_json(slices: &[PlanSlice]) -> String {
    let mut out = String::from("[");
    for (idx, s) in slices.iter().enumerate() {
        if idx > 0 { out.push(','); }
        out.push_str(&format!(
            "{{\"slice\":{},\"wave\":{},\"name\":{},\"depends_on\":{},\"cycle_broken\":{},\"editable\":{},\"create\":{},\"readonly_deps\":{},\"nodes\":{},\"sync_sites\":{},\"lock_hotspot\":{},\"est_prompt_toks\":{},\"est_gen_toks\":{},\"rec_ctx\":{},\"outside_boundaries\":{},\"untested_public_entries\":{},\"async_boundaries\":{}}}",
            s.slice,
            s.wave,
            json_esc(&s.name),
            json_str_arr(&s.depends_on),
            s.cycle_broken,
            json_str_arr(&s.editable),
            json_str_arr(&s.create),
            json_str_arr(&s.readonly_deps),
            json_str_arr(&s.nodes),
            s.sync_sites,
            s.lock_hotspot,
            s.est_prompt_toks,
            s.est_gen_toks,
            s.rec_ctx,
            json_str_arr(&s.outside_boundaries),
            json_str_arr(&s.untested_public_entries),
            json_str_arr(&s.async_boundaries),
        ));
    }
    out.push(']');
    out
}

/// Unified Builder Handoff (`ask plan --output builder [--slice <id>]`):
/// Combines each slice's scoped plan, global root contracts, slice obligations, and revision-bound
/// mountable KV-cache handles (`FRESH_KV` / `STALE_KV` / `NO_KV` + current content digests) + any
/// recorded `l2:` backtrack handles in a single deterministic JSON payload.
pub fn format_builder_handoff_json(
    g: &OntologyGraph,
    slices: &[PlanSlice],
    slice_filter: Option<&str>,
    source: Option<&dyn SourceView>,
) -> String {
    let rev = g.meta.get("workspace_revision").map(String::as_str).unwrap_or("0");
    let is_live_work = |n: &Node| -> bool {
        !is_raw_code_node(n)
            && n.kind != "proof"
            && !matches!(
                n.status.as_str(),
                "DISPROVED" | "UNVERIFIED" | "STALE" | "STALE_PROOF" | "AMBIGUOUS_RELOC"
            )
    };
    let mut root_contracts: Vec<&Node> = g
        .nodes
        .values()
        .filter(|n| is_live_work(n) && matches!(n.kind.as_str(), "constraint" | "invariant" | "assumption"))
        .collect();
    root_contracts.sort_by(|a, b| a.kind.cmp(&b.kind).then_with(|| a.id.cmp(&b.id)));
    let fmt_node = |n: &Node| -> String {
        format!(
            "{{\"id\":{},\"kind\":{},\"status\":{},\"anchor\":{},\"value\":{},\"proof\":{}}}",
            json_esc(&n.id),
            json_esc(&n.kind),
            json_esc(&n.status),
            json_esc(&n.anchor),
            json_esc(&n.value),
            json_esc(&n.proof),
        )
    };
    let root_arr: Vec<String> = root_contracts.iter().map(|n| fmt_node(n)).collect();

    let mut sheriff_obs: Vec<&Node> = g
        .nodes
        .values()
        .filter(|n| n.kind == "obligation")
        .collect();
    sheriff_obs.sort_by(|a, b| a.id.cmp(&b.id));
    let sheriff_obs_arr: Vec<String> = sheriff_obs.iter().map(|n| fmt_node(n)).collect();

    let mut swarm_eps: Vec<(&str, &str, &str, &str, &str, &str)> = g
        .meta
        .iter()
        .filter_map(|(k, v)| {
            let (seq, ep_id, role, status, scope, title, _) = parse_swarm_ep_entry(k, v)?;
            Some((seq, ep_id, role, status, scope, title))
        })
        .collect();
    swarm_eps.sort_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(b.1)));
    let swarm_eps_arr: Vec<String> = swarm_eps
        .iter()
        .map(|(_, ep_id, role, status, scope, title)| {
            format!(
                "{{\"ep_id\":{},\"role\":{},\"status\":{},\"scope\":{},\"title\":{}}}",
                json_esc(ep_id),
                json_esc(role),
                json_esc(status),
                json_esc(scope),
                json_esc(title),
            )
        })
        .collect();

    let allow_host_slab_stat = source.map(|v| v.host_root().is_some()).unwrap_or(true);
    let mut slice_objs = Vec::new();
    for s in slices {
        if let Some(flt) = slice_filter {
            let flt_t = flt.trim();
            if !flt_t.is_empty() && s.name != flt_t && s.slice.to_string() != flt_t {
                continue;
            }
        }
        let mut obligations = Vec::new();
        let mut seen_ob_ids: HashSet<String> = HashSet::new();
        for nid in &s.nodes {
            if let Some(n) = g.nodes.get(nid) {
                if seen_ob_ids.insert(n.id.clone()) {
                    obligations.push(fmt_node(n));
                }
            }
        }
        // Carry Sheriff obligations anchored to this slice's files (or global/unanchored) into slice handoff!
        for n in &sheriff_obs {
            let (base_anc, _) = parse_line_anchor(&n.anchor);
            let norm_anc = crate::native_graph::normalize_anchor_path(&base_anc);
            let applies = norm_anc.is_empty()
                || s.editable.iter().any(|f| f == &norm_anc)
                || s.create.iter().any(|f| f == &norm_anc)
                || s.readonly_deps.iter().any(|f| f == &norm_anc);
            if applies && seen_ob_ids.insert(n.id.clone()) {
                obligations.push(fmt_node(n));
            }
        }
        let mut kv_mounts = Vec::new();
        let mut mount_list: Vec<(&str, &str)> = Vec::new();
        for f in &s.editable {
            mount_list.push((f.as_str(), "rw"));
        }
        for f in &s.create {
            if !s.editable.contains(f) {
                mount_list.push((f.as_str(), "create"));
            }
        }
        for f in &s.readonly_deps {
            if !s.editable.contains(f) && !s.create.contains(f) {
                mount_list.push((f.as_str(), "ro"));
            }
        }
        for (path, access) in mount_list {
            let cur_h = if access == "create" {
                "absent".into()
            } else {
                compute_target_hash_with_source(g, path, source)
                    .map(|(_, h)| h)
                    .unwrap_or_else(|| "missing".into())
            };
            let (kv_status, kv_slab, kv_tokens) = if let Some(val) = g.meta.get(&format!("kv:{path}")) {
                let parts: Vec<&str> = val.split('|').collect();
                let slab = parts.first().copied().unwrap_or("");
                let saved_h = parts.get(1).copied().unwrap_or("");
                let toks: usize = parts.get(2).and_then(|x| x.parse().ok()).unwrap_or(0);
                let slab_ok = if allow_host_slab_stat {
                    Path::new(slab).exists() || saved_h == "unhashed"
                } else {
                    !slab.is_empty()
                };
                let ok = (saved_h == cur_h || saved_h == "unhashed") && slab_ok;
                (if ok { "FRESH_KV" } else { "STALE_KV" }, slab, toks)
            } else {
                ("NO_KV", "", 0usize)
            };
            kv_mounts.push(format!(
                "{{\"path\":{},\"access\":{},\"content_hash\":{},\"kv_status\":{},\"kv_slab\":{},\"kv_tokens\":{}}}",
                json_esc(path),
                json_esc(access),
                json_esc(&cur_h),
                json_esc(kv_status),
                json_esc(kv_slab),
                kv_tokens,
            ));
        }
        let mut l2_handles = Vec::new();
        for (k, v) in &g.meta {
            if let Some(hk) = k.strip_prefix("l2:") {
                let slice_match = hk == s.name || hk.starts_with(&format!("{}:", s.name));
                let node_match = s.nodes.iter().any(|nid| hk == nid.as_str() || hk.starts_with(&format!("{nid}:")));
                let file_match = s.editable.iter().any(|f| hk == f.as_str() || hk.starts_with(&format!("{f}:")))
                    || s.create.iter().any(|f| hk == f.as_str() || hk.starts_with(&format!("{f}:")));
                if slice_match || node_match || file_match {
                    l2_handles.push(format!("{{\"handle\":{},\"summary\":{}}}", json_esc(hk), json_esc(v)));
                }
            }
        }
        slice_objs.push(format!(
            "{{\"slice\":{},\"wave\":{},\"name\":{},\"depends_on\":{},\"editable\":{},\"create\":{},\"readonly_deps\":{},\"obligations\":[{}],\"kv_mounts\":[{}],\"l2_handles\":[{}]}}",
            s.slice,
            s.wave,
            json_esc(&s.name),
            json_str_arr(&s.depends_on),
            json_str_arr(&s.editable),
            json_str_arr(&s.create),
            json_str_arr(&s.readonly_deps),
            obligations.join(","),
            kv_mounts.join(","),
            l2_handles.join(","),
        ));
    }

    format!(
        "{{\"schema_version\":1,\"mode\":\"builder_handoff\",\"workspace_revision\":{},\"root_contracts\":[{}],\"sheriff_obligations\":[{}],\"swarm_episodes\":[{}],\"slices\":[{}]}}",
        json_esc(rev),
        root_arr.join(","),
        sheriff_obs_arr.join(","),
        swarm_eps_arr.join(","),
        slice_objs.join(","),
    )
}

fn compute_boundary_cut_and_unmatched(
    g: &OntologyGraph,
    targets: &[String],
) -> (crate::native_graph::BoundaryCutReport, Vec<String>) {
    let mut core_set: BTreeSet<String> = BTreeSet::new();
    let mut unmatched: Vec<String> = Vec::new();
    for raw in targets {
        if raw.starts_with('-') {
            continue;
        }
        let norm = crate::native_graph::normalize_anchor_path(raw);
        let mut matched_any = false;
        if let Some(a) = resolve_anchor(g, &norm) {
            core_set.insert(a.id.clone());
            matched_any = true;
        } else {
            for k in g.anchors.keys() {
                if k.contains(&norm) {
                    core_set.insert(k.clone());
                    matched_any = true;
                }
            }
            // DX-2: resolve symbols / qualified symbols / working node IDs to their owning files.
            if !matched_any {
                let raw_clean = raw.trim().trim_start_matches('@');
                let suffix = format!("::{raw_clean}");
                let mut sym_files: BTreeSet<String> = BTreeSet::new();
                for n in g.nodes.values() {
                    let is_match = if n.kind == "symbol" {
                        let sym_name = n.id.strip_prefix("sym:").unwrap_or(&n.id);
                        sym_name == raw_clean
                            || sym_name.ends_with(&suffix)
                            || n.id == raw_clean
                    } else {
                        n.id == raw_clean
                    };
                    if is_match && !n.anchor.is_empty() {
                        let (base, _) = parse_line_anchor(&n.anchor);
                        if let Some(a) = resolve_anchor(g, &base) {
                            sym_files.insert(a.id.clone());
                        }
                    }
                }
                for f in sym_files {
                    core_set.insert(f);
                    matched_any = true;
                }
            }
        }
        if !matched_any {
            unmatched.push(raw.clone());
        }
    }
    if core_set.is_empty() && targets.iter().all(|t| t.starts_with('-')) {
        for n in g.nodes.values().filter(|n| !is_raw_code_node(n) && n.kind != "proof" && n.status != "UNVERIFIED") {
            let (base, _) = parse_line_anchor(&n.anchor);
            if let Some(a) = resolve_anchor(g, &base) {
                core_set.insert(a.id.clone());
            }
        }
    }
    let mut rep = crate::native_graph::compute_boundary_cut(g, &core_set, is_test_path);
    rep.unmatched_targets = unmatched.clone();
    (rep, unmatched)
}

pub fn compute_boundary_cut_for_targets(
    g: &OntologyGraph,
    targets: &[String],
) -> crate::native_graph::BoundaryCutReport {
    compute_boundary_cut_and_unmatched(g, targets).0
}

pub fn format_boundary_cut(g: &OntologyGraph, targets: &[String]) -> String {
    format_boundary_cut_bounded(g, targets, usize::MAX)
}

/// Budget-aware boundary cut formatter: strictly enforces `out.len() <= max_bytes` (even for tiny budgets),
/// caps `CORE_FILES` and diagnostics to `<= 25%` of `max_bytes`, and allocates the remaining `>= 75%` fairly across
/// `OUTSIDE_EDGE`, `UNTESTED_PUB`, and `ASYNC_EDGE` (skipping oversized rows instead of aborting the section!).
pub fn format_boundary_cut_bounded(g: &OntologyGraph, targets: &[String], max_bytes: usize) -> String {
    if max_bytes == 0 {
        return String::new();
    }
    let (cut, unmatched) = compute_boundary_cut_and_unmatched(g, targets);
    let tc = g.meta.get("native_toolchains").map(String::as_str).unwrap_or("scanner-only");
    let diag = g.meta.get("adapter_diagnostics").map(String::as_str).unwrap_or("");
    let skipped = g.meta.get("skipped_non_code").map(String::as_str).unwrap_or("");
    let pruned = g.meta.get("pruned_deleted_anchors").map(String::as_str).unwrap_or("");
    let mut out = String::new();
    let header = format!(
        "=== GRAPH BOUNDARY CUT (core={} files | outside={} files | untested_public={} | async={} | toolchains={}) ===\n",
        cut.core_files.len(),
        cut.outside_boundaries.len(),
        cut.untested_public_entries.len(),
        cut.async_boundaries.len(),
        tc
    );
    if max_bytes != usize::MAX && header.len() > max_bytes {
        let mut end = max_bytes;
        while end > 0 && !header.is_char_boundary(end) {
            end -= 1;
        }
        return header[..end].to_string();
    }
    out.push_str(&header);

    let push_capped_line = |buf: &mut String, line: &str, cap: usize| {
        if max_bytes == usize::MAX {
            buf.push_str(line);
            return;
        }
        let avail = cap.min(max_bytes.saturating_sub(buf.len()));
        if avail <= 6 {
            return;
        }
        if line.len() <= avail {
            buf.push_str(line);
        } else {
            let mut end = avail.saturating_sub(5);
            while end > 0 && !line.is_char_boundary(end) {
                end -= 1;
            }
            buf.push_str(&line[..end]);
            buf.push_str("...\n");
        }
    };

    // Reserve at most 25% of `max_bytes` (or unlimited if usize::MAX) for diagnostics + CORE_FILES
    // so findings (`OUTSIDE_EDGE`, `UNTESTED_PUB`, `ASYNC_EDGE`) ALWAYS receive >= 75% of the budget!
    let meta_cap = if max_bytes == usize::MAX { usize::MAX } else { (max_bytes / 4).max(160) };
    let meta_start = out.len();
    let meta_rem = |buf: &String| {
        if max_bytes == usize::MAX {
            usize::MAX
        } else {
            meta_cap.saturating_sub(buf.len().saturating_sub(meta_start))
        }
    };
    // Put UNMATCHED_TARGETS FIRST so verbose diagnostics never starve unmatched-target alerts!
    if !unmatched.is_empty() {
        let cap = meta_rem(&out);
        push_capped_line(&mut out, &format!("  UNMATCHED_TARGETS: {unmatched:?}\n"), cap);
        for hint in infer_proposed_new_file_hints(g, &unmatched) {
            let cap = meta_rem(&out);
            push_capped_line(&mut out, &hint, cap);
        }
    }
    if !diag.is_empty() {
        let cap = meta_rem(&out);
        push_capped_line(&mut out, &format!("  ADAPTER_DIAGNOSTICS: {diag}\n"), cap);
    }
    if !skipped.is_empty() {
        let cap = meta_rem(&out);
        push_capped_line(&mut out, &format!("  SKIPPED_NON_CODE: {skipped}\n"), cap);
    }
    if !pruned.is_empty() {
        let cap = meta_rem(&out);
        push_capped_line(&mut out, &format!("  PRUNED_DELETED: {pruned}\n"), cap);
    }
    let core_budget = meta_rem(&out);
    if max_bytes == usize::MAX {
        out.push_str(&format!("  CORE_FILES: {:?}\n", cut.core_files));
    } else {
        let mut shown_core: Vec<&str> = Vec::new();
        let mut bytes_used = 48usize;
        for f in &cut.core_files {
            if shown_core.len() >= 8 || (bytes_used + f.len() + 4 > core_budget && !shown_core.is_empty()) {
                break;
            }
            shown_core.push(f.as_str());
            bytes_used += f.len() + 4;
        }
        let line = if shown_core.len() == cut.core_files.len() {
            format!("  CORE_FILES: {shown_core:?}\n")
        } else {
            format!(
                "  CORE_FILES ({} total, showing {}): {shown_core:?} (+{} more)\n",
                cut.core_files.len(),
                shown_core.len(),
                cut.core_files.len() - shown_core.len()
            )
        };
        push_capped_line(&mut out, &line, core_budget.max(80));
    }

    let rem = max_bytes.saturating_sub(out.len());
    let outside_budget = if max_bytes == usize::MAX { usize::MAX } else { (rem * 45) / 100 };
    let untested_budget = if max_bytes == usize::MAX { usize::MAX } else { (rem * 30) / 100 };
    let async_budget = if max_bytes == usize::MAX { usize::MAX } else { rem.saturating_sub(outside_budget + untested_budget) };

    let mut append_section = |items: Vec<String>, total: usize, cap_bytes: usize, label: &str| {
        let note_reserve = if max_bytes == usize::MAX { 0 } else { 44 };
        let eff_cap = cap_bytes.saturating_sub(note_reserve);
        let row_cap = if max_bytes == usize::MAX { 60 } else { 25 };
        let mut used = 0usize;
        let mut shown = 0usize;
        for line in items {
            if shown >= row_cap {
                break;
            }
            let fits_cap = max_bytes == usize::MAX || (used + line.len() <= eff_cap) || (shown == 0 && line.len() <= cap_bytes);
            let fits_total = max_bytes == usize::MAX || out.len() + line.len() <= max_bytes;
            if !fits_cap || !fits_total {
                // Skip oversized rows instead of aborting the section so shorter subsequent rows still fit (P1-16).
                continue;
            }
            out.push_str(&line);
            used += line.len();
            shown += 1;
        }
        if total > shown {
            let note = format!("  ... (+{} more {label} omitted)\n", total - shown);
            if max_bytes == usize::MAX || out.len() + note.len() <= max_bytes {
                out.push_str(&note);
            }
        }
    };

    let outside_lines: Vec<String> = cut
        .outside_boundaries
        .iter()
        .map(|(f, cnt, why)| format!("  OUTSIDE_EDGE  [{cnt}e | {why}] {f}\n"))
        .collect();
    append_section(outside_lines, cut.outside_boundaries.len(), outside_budget, "OUTSIDE_EDGE");

    let untested_lines: Vec<String> = cut
        .untested_public_entries
        .iter()
        .map(|pe| format!("  UNTESTED_PUB  {pe}\n"))
        .collect();
    append_section(untested_lines, cut.untested_public_entries.len(), untested_budget, "UNTESTED_PUB");

    let async_lines: Vec<String> = cut
        .async_boundaries
        .iter()
        .map(|ae| format!("  ASYNC_EDGE    {ae}\n"))
        .collect();
    append_section(async_lines, cut.async_boundaries.len(), async_budget, "ASYNC_EDGE");

    out
}

fn infer_proposed_new_file_hints(g: &OntologyGraph, unmatched: &[String]) -> Vec<String> {
    let mut hints = Vec::new();
    let mut sym_file: BTreeMap<&str, String> = BTreeMap::new();
    for n in g.nodes.values() {
        if n.kind == "symbol" {
            let base = n.anchor.split(":L").next().unwrap_or(&n.anchor).to_string();
            sym_file.insert(n.id.as_str(), base);
        }
    }
    for raw in unmatched {
        let norm = crate::native_graph::normalize_anchor_path(raw);
        let p = Path::new(&norm);
        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
        if !is_code_ext(ext) || is_test_path(&norm) {
            continue;
        }
        let parent = p.parent().and_then(|d| d.to_str()).unwrap_or("");
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let parts: Vec<&str> = stem.split(|c| c == '_' || c == '-').filter(|s| !s.is_empty()).collect();
        let first_tok = parts.first().copied().unwrap_or("");
        let last_tok = parts.last().copied().unwrap_or("");

        let same_ext_non_test: Vec<&String> = g
            .anchors
            .keys()
            .filter(|k| {
                !is_test_path(k)
                    && Path::new(k.as_str()).extension().and_then(|s| s.to_str()) == Some(ext)
            })
            .collect();
        let in_same_dir: Vec<&String> = same_ext_non_test
            .iter()
            .copied()
            .filter(|k| Path::new(k.as_str()).parent().and_then(|d| d.to_str()).unwrap_or("") == parent)
            .collect();
        let pool = if !in_same_dir.is_empty() { in_same_dir } else { same_ext_non_test };

        let mut analogs: Vec<String> = pool
            .iter()
            .filter(|k| {
                let kstem = Path::new(k.as_str()).file_stem().and_then(|s| s.to_str()).unwrap_or("");
                let kparts: Vec<&str> = kstem.split(|c| c == '_' || c == '-').filter(|s| !s.is_empty()).collect();
                (first_tok.len() >= 2 && kparts.first().copied() == Some(first_tok))
                    || (last_tok.len() >= 3 && kparts.last().copied() == Some(last_tok))
            })
            .map(|k| (*k).clone())
            .collect();
        if analogs.is_empty() && pool.len() <= 12 {
            analogs = pool.iter().map(|k| (*k).clone()).collect();
        }
        if analogs.is_empty() {
            continue;
        }
        analogs.sort();
        let analog_set: BTreeSet<&str> = analogs.iter().map(String::as_str).collect();

        // Find non-test files wired to multiple analog siblings (registration / dispatch hubs)
        // and test files covering analog siblings.
        let mut hub_hits: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut test_hits: BTreeMap<String, usize> = BTreeMap::new();
        for e in &g.edges {
            let (sf, df) = if matches!(e.rel.as_str(), "imports" | "async_boundary") {
                (
                    e.src.strip_prefix("file:").unwrap_or(&e.src),
                    e.dst.strip_prefix("file:").unwrap_or(&e.dst),
                )
            } else if matches!(e.rel.as_str(), "calls" | "references")
                && !crate::native_graph::speculative_call(e)
            {
                (
                    sym_file.get(e.src.as_str()).map(String::as_str).unwrap_or(""),
                    sym_file.get(e.dst.as_str()).map(String::as_str).unwrap_or(""),
                )
            } else {
                continue;
            };
            if sf.is_empty() || df.is_empty() || sf == df {
                continue;
            }
            let (analog_f, other_f) = if analog_set.contains(sf) && !analog_set.contains(df) {
                (sf, df)
            } else if analog_set.contains(df) && !analog_set.contains(sf) {
                (df, sf)
            } else {
                continue;
            };
            if !g.anchors.contains_key(other_f) {
                continue;
            }
            if is_test_path(other_f) {
                *test_hits.entry(other_f.to_string()).or_default() += 1;
            } else if sf == other_f && df == analog_f {
                // True wiring/registration hubs CALL or IMPORT the analog siblings (`linter.go -> rule_*.go`),
                // whereas shared utility callees (`rule_*.go -> quotes.go`) are dependencies, not wiring hubs.
                hub_hits.entry(other_f.to_string()).or_default().insert(analog_f.to_string());
            }
        }
        // Also pick up direct sibling test files in the same directory and extension (`rule_*_test.go`, `test_rule_*.py`).
        for k in g.anchors.keys().filter(|k| is_test_path(k)) {
            let kp = Path::new(k.as_str());
            let kext = kp.extension().and_then(|s| s.to_str()).unwrap_or("");
            let kparent = kp.parent().and_then(|d| d.to_str()).unwrap_or("");
            if kext != ext || kparent != parent {
                continue;
            }
            let kstem = kp.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            if first_tok.len() >= 2 && (kstem.starts_with(first_tok) || kstem.starts_with(&format!("test_{first_tok}"))) {
                *test_hits.entry(k.clone()).or_default() += 1;
            }
        }

        let mut hubs: Vec<(String, usize)> = hub_hits
            .into_iter()
            .map(|(f, set)| (f, set.len()))
            .collect();
        hubs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top_hubs: Vec<String> = hubs
            .iter()
            .take(4)
            .map(|(f, n)| format!("{f}({n})"))
            .collect();

        let mut tests: Vec<(String, usize)> = test_hits.into_iter().collect();
        tests.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top_tests: Vec<String> = tests.into_iter().take(4).map(|(f, _)| f).collect();
        let top_analogs: Vec<&str> = analogs.iter().take(4).map(String::as_str).collect();
        hints.push(format!(
            "  PROPOSED_NEW_FILE {raw} | analogs({})={top_analogs:?} | wiring_hubs={top_hubs:?} | test_analogs={top_tests:?}\n",
            analogs.len()
        ));
    }
    hints
}

fn matches_pipe_filter(haystack: &str, pat: &str) -> bool {
    if pat.is_empty() {
        return true;
    }
    let h = haystack.to_lowercase();
    pat.split('|').any(|p| {
        let p = p.trim();
        !p.is_empty() && h.contains(p)
    })
}

#[allow(dead_code)]
fn cmd_query(g: &mut OntologyGraph, sub: &str, rest: &[String]) -> bool {
    cmd_query_with_source(g, sub, rest, None, false)
}

fn cmd_query_with_source(
    g: &mut OntologyGraph,
    sub: &str,
    rest: &[String],
    source: Option<&dyn SourceView>,
    quiet: bool,
) -> bool {
    let arg = rest.first().map(String::as_str);
    match sub {
        "draft" => {
            if !quiet {
                cmd_draft(g, arg);
            }
            false
        }
        "packet" => {
            let target = arg.unwrap_or("");
            let budget_toks: usize = rest
                .windows(2)
                .find(|w| w[0] == "--budget")
                .and_then(|w| w[1].parse().ok())
                .unwrap_or(600);
            let pkt = format_worker_packet_with_source(g, target, budget_toks, source);
            if !quiet {
                print!("{pkt}");
            }
            false
        }
        "receipt" => {
            // Anneal-inspired bounded Review-Surface Receipt (100% language-agnostic):
            // Separates (1) SPEC_SURFACE, (2) TRUST_AUDIT_SURFACE, and (3) TOUCHED_PATH_ACCOUNTING.
            let (relocated, staled) = refresh_working_anchors_with_source(g, source);
            let explicit_repo = rest.windows(2).find(|w| w[0] == "--repo").map(|w| w[1].as_str());
            let json_out = rest.iter().any(|a| a == "--json");
            let r = compute_receipt_with_source(g, explicit_repo, source);
            if json_out {
                if !quiet {
                    println!("{}", format_receipt_json(g, &r, relocated, staled));
                }
                return relocated > 0 || staled > 0;
            }
            if quiet {
                return relocated > 0 || staled > 0;
            }
            let live_sha = infer_repo_dir(g, explicit_repo).and_then(|rd| {
                Command::new("git").args(["-C", &rd.to_string_lossy(), "rev-parse", "--short", "HEAD"]).output().ok()
                    .filter(|o| o.status.success())
                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                    .filter(|s| !s.is_empty())
            });
            let live_chip = Command::new("sysctl").args(["-n", "machdep.cpu.brand_string"]).output().ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .filter(|s| !s.is_empty());
            let prov = match (live_sha.as_deref(), live_chip.as_deref()) {
                (Some(sha), Some(chip)) => format!(" | commit={sha} host={chip}"),
                (Some(sha), None) => format!(" | commit={sha}"),
                (None, Some(chip)) => format!(" | host={chip}"),
                (None, None) => String::new(),
            };
            println!("=== VERIFICATION RECEIPT (id={} | verdict={} | relocated={relocated} stale={staled}{prov}) ===", r.receipt_hash, r.verdict);
            println!("SPEC_SURFACE ({}):", r.spec_lines.len());
            for line in &r.spec_lines {
                println!("  - {line}");
            }
            if !r.proof_lines.is_empty() {
                println!("PROOF_SURFACE ({}):", r.proof_lines.len());
                for line in &r.proof_lines {
                    println!("  - {line}");
                }
            }
            println!("TRUST_AUDIT_SURFACE ({} items):", r.trust_items.len());
            if r.trust_items.is_empty() {
                println!("  (none)");
            } else {
                for item in &r.trust_items {
                    println!("  - {item}");
                }
            }
            if !r.unaccounted.is_empty() {
                println!("UNACCOUNTED_TOUCHED_PATHS ({}): {:?}", r.unaccounted.len(), &r.unaccounted[..r.unaccounted.len().min(12)]);
            }
            if r.taints.is_empty() {
                println!("TAINT: NONE");
            } else {
                println!("TAINT ({}): {}", r.taints.len(), r.taints.join(", "));
            }
            if !r.unknowns.is_empty() {
                println!("UNKNOWN_SURFACES ({}): {}", r.unknowns.len(), r.unknowns.join(", "));
            }
            // Read-only audit: never mutate the vault file on disk when rendering a receipt.
            false
        }
        "mount-plan" => {
            let start = arg.unwrap_or("");
            let max_depth: usize = rest
                .windows(2)
                .find(|w| w[0] == "--depth")
                .and_then(|w| w[1].parse().ok())
                .unwrap_or(1);
            // Collect <start> + 1..max_depth neighbors (depends_on/touches/fixes/guards/calls/imports)
            let mut seen: BTreeSet<String> = BTreeSet::new();
            let mut q: VecDeque<(String, usize)> = VecDeque::new();
            if !start.is_empty() {
                seen.insert(start.to_string());
                q.push_back((start.to_string(), 0));
            }
            while let Some((cur, d)) = q.pop_front() {
                if d >= max_depth { continue; }
                for e in &g.edges {
                    if e.src == cur && !e.src.starts_with("proof:") && seen.insert(e.dst.clone()) {
                        q.push_back((e.dst.clone(), d + 1));
                    } else if e.dst == cur && !e.src.starts_with("proof:") && matches!(e.rel.as_str(), "guards" | "implies" | "blocks") && seen.insert(e.src.clone()) {
                        q.push_back((e.src.clone(), d + 1));
                    }
                }
            }
            // Resolve each collected node into unique mountable targets (symbol or file anchor)
            let mut targets: BTreeSet<String> = BTreeSet::new();
            for id in &seen {
                if g.meta.contains_key(&format!("kv:{id}")) || g.anchors.contains_key(id) {
                    targets.insert(id.clone());
                } else if let Some(n) = g.nodes.get(id) {
                    if !n.anchor.is_empty() {
                        let (base_a, _) = parse_line_anchor(&n.anchor);
                        if let Some(a) = resolve_anchor(g, &base_a) {
                            targets.insert(a.id.clone());
                        } else if !base_a.is_empty() {
                            targets.insert(base_a);
                        }
                    }
                }
            }
            println!("MOUNT_PLAN(root={start}, depth={max_depth}, targets={}):", targets.len());
            let (mut fresh, mut stale, mut missing, mut tot_tok) = (0usize, 0usize, 0usize, 0usize);
            for t in &targets {
                if let Some(val) = g.meta.get(&format!("kv:{t}")) {
                    let parts: Vec<&str> = val.split('|').collect();
                    let slab = parts.first().copied().unwrap_or("");
                    let saved_h = parts.get(1).copied().unwrap_or("");
                    let toks: usize = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
                    let mode = parts.get(3).copied().unwrap_or("zrk2");
                    let cur_h = compute_target_hash(g, t).map(|(_, h)| h).unwrap_or_else(|| "missing".into());
                    let slab_exists = Path::new(slab).exists() || saved_h == "unhashed";
                    if (saved_h == cur_h || saved_h == "unhashed") && slab_exists {
                        fresh += 1;
                        tot_tok += toks;
                        println!("  [FRESH_KV] {t} -> {slab} (tokens={toks}, mode={mode})");
                    } else {
                        stale += 1;
                        let why = if saved_h != cur_h { "source hash changed" } else { "slab file missing" };
                        println!("  [STALE_KV] {t} -> {slab} ({why} -> re-prefill required)");
                    }
                } else {
                    missing += 1;
                    println!("  [NO_KV]    {t} (not yet captured — prefill & kv-attach)");
                }
            }
            println!("MOUNT_SUMMARY: fresh={fresh} stale={stale} missing={missing} est_fresh_tokens={tot_tok}");
            false
        }
        "files" => {
            let pat = arg.unwrap_or("").to_lowercase();
            let mut sym_counts: BTreeMap<String, usize> = BTreeMap::new();
            for n in g.nodes.values().filter(|n| n.kind == "symbol") {
                if let Some((f, _)) = n.anchor.rsplit_once(":L") {
                    *sym_counts.entry(f.to_string()).or_default() += 1;
                }
            }
            let matched: Vec<&Anchor> = g
                .anchors
                .values()
                .filter(|a| matches_pipe_filter(&a.id, &pat))
                .collect();
            println!("FILES ({} matching):", matched.len());
            for a in matched.iter().take(100) {
                let sc = sym_counts.get(&a.id).copied().unwrap_or(0);
                println!("  {} (symbols={})", a.id, sc);
            }
            if matched.len() > 100 {
                println!("  ... ({} more files omitted)", matched.len() - 100);
            }
            if !pat.is_empty() {
                if let Some(all_skipped) = g.meta.get("skipped_non_code_all") {
                    let hits: Vec<&str> = all_skipped
                        .lines()
                        .filter(|l| matches_pipe_filter(l, &pat))
                        .collect();
                    if !hits.is_empty() {
                        println!("SKIPPED_NON_CODE (matching): {}", hits.join(", "));
                    }
                }
            } else if let Some(skipped) = g.meta.get("skipped_non_code") {
                println!("SKIPPED_NON_CODE: {skipped}");
            }
            if let Some(pruned) = g.meta.get("pruned_deleted_anchors") {
                println!("PRUNED_DELETED: {pruned}");
            }
            false
        }
        "symbols" => {
            let pat = arg.unwrap_or("").to_lowercase();
            let matched: Vec<&Node> = g
                .nodes
                .values()
                .filter(|n| n.kind == "symbol")
                .filter(|n| matches_pipe_filter(&n.id, &pat) || matches_pipe_filter(&n.value, &pat))
                .collect();
            println!("SYMBOLS ({} matching):", matched.len());
            for n in matched.iter().take(80) {
                println!("  {} -> {}", n.id, n.value);
            }
            if matched.len() > 80 {
                println!("  ... ({} more symbols omitted)", matched.len() - 80);
            }
            false
        }
        "locks" => {
            let pat = arg.unwrap_or("").to_lowercase();
            let matched: Vec<&Node> = g
                .nodes
                .values()
                .filter(|n| n.kind == "sync_site")
                .filter(|n| matches_pipe_filter(&n.anchor, &pat) || matches_pipe_filter(&n.value, &pat))
                .collect();
            println!("SYNC/LOCK SITES ({} matching):", matched.len());
            for n in matched.iter().take(80) {
                println!("  [{}] {}", n.anchor, n.value);
            }
            if matched.len() > 80 {
                println!("  ... ({} more omitted)", matched.len() - 80);
            }
            false
        }
        "links" => {
            let nid = arg.unwrap_or("");
            if let Some(n) = g.nodes.get(nid) {
                println!("CARD [[{}]] ({}) [{} | {} | hash={}]", n.id, n.kind, n.status, n.anchor, n.hash);
                println!("  VAL: {}", n.value);
                if !n.proof.is_empty() {
                    println!("  PROOF: {}", n.proof);
                }
                let outs: Vec<&Edge> = g.edges.iter().filter(|e| e.src == nid).collect();
                let ins: Vec<&Edge> = g.edges.iter().filter(|e| e.dst == nid).collect();
                println!("  OUT ({}):", outs.len());
                for e in outs.iter().take(20) {
                    let nt = if e.note.is_empty() { String::new() } else { format!(" ({})", e.note) };
                    println!("    --{}--> [[{}]] [{}]{}", e.rel, e.dst, e.anchor, nt);
                }
                println!("  BACKLINKS ({}):", ins.len());
                for e in ins.iter().take(20) {
                    let nt = if e.note.is_empty() { String::new() } else { format!(" ({})", e.note) };
                    println!("    <--{}-- [[{}]] [{}]{}", e.rel, e.src, e.anchor, nt);
                }
            } else {
                println!("CARD: node {:?} not found", nid);
            }
            false
        }
        "focus" => {
            let seed = arg.unwrap_or("open");
            let budget_toks: usize = rest
                .windows(2)
                .find(|w| w[0] == "--budget")
                .and_then(|w| w[1].parse().ok())
                .unwrap_or(300);
            let max_chars = budget_toks.saturating_mul(4);
            let mut out = String::new();
            let push_line = |buf: &mut String, line: &str| -> bool {
                if buf.len() + line.len() + 1 > max_chars {
                    return false;
                }
                buf.push_str(line);
                buf.push('\n');
                true
            };
            push_line(&mut out, &format!("=== FOCUS({seed}, budget={budget_toks}t) ==="));
            for n in g.nodes.values().filter(|n| !is_raw_code_node(n) && n.kind != "proof") {
                let urgent = matches!(n.status.as_str(), "STALE" | "STALE_PROOF" | "AMBIGUOUS_RELOC" | "DISPROVED" | "CONFLICT" | "OPEN")
                    || (n.kind == "assumption" && !matches!(n.status.as_str(), "PROVED" | "DISPROVED" | "REFUTED" | "WAIVED"))
                    || (matches!(n.kind.as_str(), "candidate" | "theorem") && !matches!(n.status.as_str(), "PROVED" | "REFUTED" | "WAIVED"))
                    || (matches!(n.kind.as_str(), "constraint" | "invariant" | "bug" | "edit" | "mutant") && !matches!(n.status.as_str(), "PROVED" | "WAIVED"));
                if urgent {
                    let ln = format!("  ! {} ({}) [{}|{}] = {}", n.id, n.kind, n.status, n.anchor, n.value.chars().take(90).collect::<String>());
                    if !push_line(&mut out, &ln) { break; }
                }
            }
            if seed != "open" && seed != "all" {
                let sl = seed.to_lowercase();
                let mut focal: Vec<&Node> = g
                    .nodes
                    .values()
                    .filter(|n| !is_raw_code_node(n))
                    .filter(|n| n.id.to_lowercase().contains(&sl) || n.anchor.to_lowercase().contains(&sl) || n.value.to_lowercase().contains(&sl))
                    .collect();
                focal.sort_by(|a, b| a.id.cmp(&b.id));
                let mut focal_ids: BTreeSet<&str> = BTreeSet::new();
                for n in focal.iter().take(8) {
                    focal_ids.insert(n.id.as_str());
                    let p = if n.proof.is_empty() { String::new() } else { format!(" | {}", n.proof) };
                    let ln = format!("  * {} ({}) [{}|{}] = {}{}", n.id, n.kind, n.status, n.anchor, n.value.chars().take(90).collect::<String>(), p);
                    if !push_line(&mut out, &ln) { break; }
                }
                for e in g.edges.iter().filter(|e| !is_raw_code_edge(e) && !e.src.starts_with("proof:")) {
                    if focal_ids.contains(e.src.as_str()) || focal_ids.contains(e.dst.as_str()) {
                        let ln = format!("  E {} --{}--> {}", e.src, e.rel, e.dst);
                        if !push_line(&mut out, &ln) { break; }
                    }
                }
            }
            let ruled: Vec<&Node> = g.nodes.values().filter(|n| n.status == "DISPROVED").collect();
            if !ruled.is_empty() {
                let ids: Vec<&str> = ruled.iter().map(|n| n.id.as_str()).collect();
                let _ = push_line(&mut out, &format!("  RULED_OUT: {}", ids.join(", ")));
            }
            for p in g.nodes.values().filter(|n| n.kind == "proof") {
                let ln = format!("  P {} [{}] {}", p.id, p.status, p.value.chars().take(100).collect::<String>());
                if !push_line(&mut out, &ln) { break; }
            }
            print!("{out}");
            false
        }
        "check" => {
            let (relocated, staled) = refresh_working_anchors(g);
            let mut issues = 0usize;
            println!("VAULT_CHECK (anchors_relocated={relocated}, newly_stale={staled}):");
            for n in g.nodes.values().filter(|n| !is_raw_code_node(n)) {
                if matches!(n.status.as_str(), "STALE" | "STALE_PROOF" | "AMBIGUOUS_RELOC" | "DISPROVED" | "CONFLICT" | "UNVERIFIED") {
                    println!("  [ISSUE|{}] {} ({}) [{}] = {}", n.status, n.id, n.kind, n.anchor, n.value);
                    issues += 1;
                } else if n.kind == "assumption" && !matches!(n.status.as_str(), "PROVED" | "DISPROVED" | "REFUTED" | "WAIVED") {
                    println!("  [UNGROUNDED_ASSUMPTION|{}] {} [{}] = {} (prove via check --cmd, refute via check --refute, or link -proves->/-contradicts->!)", n.status, n.id, n.anchor, n.value);
                    issues += 1;
                } else if matches!(n.kind.as_str(), "candidate" | "theorem") && !matches!(n.status.as_str(), "PROVED" | "REFUTED" | "WAIVED") {
                    println!("  [OPEN_CANDIDATE|{}] {} ({}) [{}] = {}", n.status, n.id, n.kind, n.anchor, n.value);
                    issues += 1;
                } else if n.kind == "obligation" && !matches!(n.status.as_str(), "CERTIFIED" | "RESOLVED" | "REFUTED" | "COVERED_BY_WITNESS") {
                    println!("  [OPEN_OBLIGATION|{}] {} (obligation) [{}] = {}", n.status, n.id, n.anchor, n.value);
                    issues += 1;
                } else if matches!(n.kind.as_str(), "constraint" | "invariant" | "bug" | "edit" | "mutant") && !matches!(n.status.as_str(), "PROVED" | "WAIVED") {
                    println!("  [OPEN|{}] {} ({}) [{}] = {}", n.status, n.id, n.kind, n.anchor, n.value);
                    issues += 1;
                }
            }
            for e in g.edges.iter().filter(|e| e.rel == "contradicts") {
                let src_done = g.nodes.get(&e.src).map(|n| n.status == "PROVED").unwrap_or(false);
                if !src_done {
                    println!("  [CONTRADICTION] {} --contradicts--> {}", e.src, e.dst);
                    issues += 1;
                }
            }
            let rdiff = diff_repo_surface(g);
            if !rdiff.dropped_tests.is_empty() {
                println!("  [DROPPED_P2P_TESTS] {} existing test(s) missing: {:?}", rdiff.dropped_tests.len(), &rdiff.dropped_tests[..rdiff.dropped_tests.len().min(8)]);
                issues += rdiff.dropped_tests.len();
            }
            if !rdiff.new_app_imports.is_empty() {
                println!("  [TAINT|NEW_APP_IMPORTS] {} new app import(s) vs baseline (verify against constraints): {:?}", rdiff.new_app_imports.len(), &rdiff.new_app_imports[..rdiff.new_app_imports.len().min(12)]);
                issues += rdiff.new_app_imports.len();
            }
            if !rdiff.new_test_imports.is_empty() {
                println!("  [INFO|NEW_TEST_IMPORTS] {} new test-only import(s): {:?}", rdiff.new_test_imports.len(), &rdiff.new_test_imports[..rdiff.new_test_imports.len().min(8)]);
            }
            if !rdiff.new_files.is_empty() {
                println!("  [INFO|NEW_FILES] {} new code file(s) vs baseline: {:?}", rdiff.new_files.len(), &rdiff.new_files[..rdiff.new_files.len().min(8)]);
            }
            let live_rec = compute_receipt(g, None);
            if !rdiff.sync_drift.is_empty() {
                println!("  [UNKNOWN|SYNC_TOPOLOGY_DRIFT] sync/lock sites changed (requires concurrency verification): {:?}", &rdiff.sync_drift[..rdiff.sync_drift.len().min(6)]);
                issues += rdiff.sync_drift.len();
            }
            if !live_rec.taints.is_empty() && issues == 0 {
                issues += live_rec.taints.len();
            }
            match live_rec.verdict {
                "TAINTED" => println!("  VERDICT: TAINTED (taints={:?}, unknowns={:?})", live_rec.taints, live_rec.unknowns),
                "UNKNOWN" => println!("  VERDICT: UNKNOWN (TAINT: NONE, unknowns={:?})", live_rec.unknowns),
                _ => println!("  VERDICT: UNTAINTED (TAINT: NONE)"),
            }
            if issues == 0 && live_rec.verdict == "UNTAINTED" {
                println!("  ALL_CLEAR (0 stale/ambiguous anchors, 0 open obligations/mutants, 0 dropped P2P tests, 0 conflicts)");
            } else {
                println!("  TOTAL_ITEMS_REQUIRING_ATTENTION: {} (unknown_surfaces={})", issues, live_rec.unknowns.len());
            }
            relocated > 0 || staled > 0
        }
        "checklist" => {
            let track_kinds = |k: &str| matches!(k, "invariant" | "bug" | "constraint" | "plan" | "edit" | "lemma" | "mutant" | "obligation");
            let mut open = Vec::new();
            let mut proved = Vec::new();
            for n in g.nodes.values().filter(|n| track_kinds(&n.kind)) {
                if matches!(n.status.as_str(), "PROVED" | "CERTIFIED" | "TESTED_DYNAMIC" | "KILLED_IN_TEST" | "WAIVED" | "RESOLVED" | "REFUTED" | "COVERED_BY_WITNESS") {
                    proved.push(n);
                } else {
                    open.push(n);
                }
            }
            println!("CHECKLIST (open={}, proved={}):", open.len(), proved.len());
            for n in open {
                let p = if n.proof.is_empty() { String::new() } else { format!(" | {}", n.proof) };
                println!("  [OPEN|{}] {} ({}) [{}] = {}{}", n.status, n.id, n.kind, n.anchor, n.value, p);
            }
            for n in proved {
                println!("  [DONE|PROVED] {} ({}) [{}] = {} | {}", n.id, n.kind, n.anchor, n.value, n.proof);
            }
            false
        }
        "assumptions" => {
            // Lean `#print axioms`-style audit: classify every assumption/axiom/candidate/theorem/invariant/bug/constraint
            // into PROVED | REFUTED | WAIVED | STALE | SORRY (unproved) so hidden guesses are never invisible.
            let audit_kinds = |k: &str| {
                matches!(
                    k,
                    "assumption" | "axiom" | "candidate" | "hypothesis" | "theorem" | "invariant" | "bug" | "constraint" | "lemma"
                )
            };
            let mut n_certified = 0usize;
            let mut n_dynamic = 0usize;
            let mut n_refuted = 0usize;
            let mut n_waived = 0usize;
            let mut n_stale = 0usize;
            let mut n_sorry = 0usize;
            let items: Vec<&Node> = g.nodes.values().filter(|n| audit_kinds(&n.kind)).collect();
            println!("=== ASSUMPTIONS & AXIOM AUDIT ({} items) ===", items.len());
            for n in &items {
                let tag = match n.status.as_str() {
                    "CERTIFIED" => { n_certified += 1; "CERTIFIED" }
                    "TESTED_DYNAMIC" | "PROVED" => { n_dynamic += 1; "TESTED_DYNAMIC" }
                    "REFUTED" | "DISPROVED" | "RED_CONFIRMED" => { n_refuted += 1; "REFUTED" }
                    "WAIVED" => { n_waived += 1; "WAIVED" }
                    "STALE" | "STALE_PROOF" | "AMBIGUOUS_RELOC" => { n_stale += 1; "STALE" }
                    _ => { n_sorry += 1; "SORRY" }
                };
                let p = if n.proof.is_empty() { String::new() } else { format!(" | {}", n.proof) };
                println!("  [{tag}] {} ({}) [raw={}|{}] = {}{}", n.id, n.kind, n.status, n.anchor, n.value, p);
            }
            if items.is_empty() {
                println!("  (none recorded — encode key spec invariants/assumptions via `onto-oracle note`)");
            }
            let open_total = n_sorry + n_stale;
            let audit_state = if items.is_empty() {
                "UNKNOWN (empty inventory)"
            } else if n_refuted > 0 {
                "TAINTED (refuted obligations present)"
            } else if open_total > 0 {
                "OPEN_SORRY_PRESENT"
            } else if n_dynamic > 0 || n_waived > 0 {
                "UNKNOWN_DYNAMIC_ONLY (requires formal cert or Sheriff review)"
            } else if n_certified > 0 {
                "CLEAN (all certified)"
            } else {
                "UNKNOWN (no certified evidence)"
            };
            println!(
                "ASSUMPTIONS_AUDIT: total={} certified={} tested_dynamic={} refuted={} waived={} stale={} sorry={} -> {}",
                items.len(),
                n_certified,
                n_dynamic,
                n_refuted,
                n_waived,
                n_stale,
                n_sorry,
                audit_state
            );
            false
        }
        "timeline" => {
            let mut dated: Vec<(Date, &Node)> = g
                .nodes
                .values()
                .filter_map(|n| Date::parse(&n.date).map(|d| (d, n)))
                .collect();
            dated.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.id.cmp(&b.1.id)));
            if dated.is_empty() {
                println!("TIMELINE: (no dated nodes)");
                return false;
            }
            println!("TIMELINE ({} events):", dated.len());
            for (i, (d, n)) in dated.iter().enumerate() {
                let delta = if i == 0 {
                    String::new()
                } else {
                    let dd = d.to_days() - dated[i - 1].0.to_days();
                    format!("  (+{dd}d from prev)")
                };
                println!(
                    "  {}. {} ({}) | {} [{} | {}]: {}{}",
                    i + 1,
                    d.fmt_iso(),
                    d.weekday_name(),
                    n.id,
                    n.anchor,
                    n.status,
                    n.value,
                    delta
                );
            }
            false
        }
        "latest" => {
            let pat = arg.unwrap_or("").to_lowercase();
            let superseded: BTreeSet<&str> = g
                .edges
                .iter()
                .filter(|e| e.rel == "supersedes")
                .map(|e| e.dst.as_str())
                .collect();
            let mut cands: Vec<&Node> = g
                .nodes
                .values()
                .filter(|n| !is_raw_code_node(n))
                .filter(|n| {
                    pat.is_empty()
                        || n.id.to_lowercase().contains(&pat)
                        || n.kind.to_lowercase() == pat
                        || n.value.to_lowercase().contains(&pat)
                })
                .filter(|n| !superseded.contains(n.id.as_str()))
                .collect();
            cands.sort_by(|a, b| a.date.cmp(&b.date).then(a.id.cmp(&b.id)));
            println!("LATEST (active non-superseded matches={}):", cands.len());
            for n in &cands {
                println!("  {} [{} | {} | {}]: {}", n.id, n.date, n.anchor, n.status, n.value);
            }
            if let Some(last) = cands.last() {
                println!("  ==> WINNER: {} [{}] = {}", last.id, last.date, last.value);
            }
            false
        }
        "count" => {
            let target = arg.unwrap_or("");
            let members: BTreeSet<&str> = g
                .edges
                .iter()
                .filter(|e| e.rel == "member_of" && (target.is_empty() || e.dst == target))
                .map(|e| e.src.as_str())
                .collect();
            let mut items: Vec<&Node> = if !members.is_empty() {
                members.iter().filter_map(|id| g.nodes.get(*id)).collect()
            } else {
                g.nodes.values().filter(|n| target.is_empty() || n.kind == target).collect()
            };
            items.sort_by(|a, b| a.id.cmp(&b.id));
            println!("COUNT({target}) = {}", items.len());
            for n in items {
                println!("  - {} [{} | {} | {}]: {}", n.id, n.date, n.anchor, n.status, n.value);
            }
            false
        }
        "absent" => {
            println!("ABSENCE / ZERO-HIT PROOFS:");
            for s in g.searches.iter().filter(|s| s.hits == 0) {
                println!("  - SEARCH {:?} => 0 hits across {} anchors", s.query, g.anchors.len());
            }
            for n in g.nodes.values().filter(|n| n.kind == "absent") {
                println!("  - NODE {} [{}]: {}", n.id, n.status, n.value);
            }
            false
        }
        "blast" => {
            let start_pat = arg.unwrap_or("");
            let want_out = !rest.iter().any(|f| f == "--rev");
            let want_rev = !rest.iter().any(|f| f == "--out");
            let max_depth: usize = rest
                .windows(2)
                .find(|w| w[0] == "--depth")
                .and_then(|w| w[1].parse().ok())
                .unwrap_or(2);

            let mut seeds: Vec<String> = Vec::new();
            let all_endpoints: BTreeSet<String> = g
                .edges
                .iter()
                .flat_map(|e| [e.src.clone(), e.dst.clone()])
                .chain(g.nodes.keys().cloned())
                .collect();
            if all_endpoints.contains(start_pat) {
                seeds.push(start_pat.to_string());
            } else {
                let low = start_pat.to_lowercase();
                for ep in &all_endpoints {
                    if ep.to_lowercase().contains(&low) {
                        seeds.push(ep.clone());
                        if seeds.len() >= 5 { break; }
                    }
                }
            }
            if seeds.is_empty() {
                println!("BLAST_RADIUS({start_pat}): (no matching symbol/file/node in graph)");
                return false;
            }
            println!("BLAST_RADIUS(seeds={:?}, depth={max_depth}):", seeds);
            let mut printed = 0usize;
            if want_out {
                let mut seen: BTreeSet<String> = seeds.iter().cloned().collect();
                let mut q: VecDeque<(String, usize)> = seeds.iter().cloned().map(|s| (s, 0)).collect();
                while let Some((cur, depth)) = q.pop_front() {
                    if depth >= max_depth { continue; }
                    for e in &g.edges {
                        if e.src == cur && seen.insert(e.dst.clone()) {
                            let nt = if e.note.is_empty() { String::new() } else { format!(" ({})", e.note) };
                            println!("  OUT d={} {} --{}--> {} [{}]{}", depth + 1, cur, e.rel, e.dst, e.anchor, nt);
                            printed += 1;
                            if printed >= 50 { break; }
                            q.push_back((e.dst.clone(), depth + 1));
                        }
                    }
                    if printed >= 50 { break; }
                }
            }
            if want_rev && printed < 60 {
                let mut seen: BTreeSet<String> = seeds.iter().cloned().collect();
                let mut q: VecDeque<(String, usize)> = seeds.iter().cloned().map(|s| (s, 0)).collect();
                while let Some((cur, depth)) = q.pop_front() {
                    if depth >= max_depth { continue; }
                    for e in &g.edges {
                        if e.dst == cur && seen.insert(e.src.clone()) {
                            let nt = if e.note.is_empty() { String::new() } else { format!(" ({})", e.note) };
                            println!("  IN  d={} {} <--{}-- {} [{}]{}", depth + 1, cur, e.rel, e.src, e.anchor, nt);
                            printed += 1;
                            if printed >= 80 { break; }
                            q.push_back((e.src.clone(), depth + 1));
                        }
                    }
                    if printed >= 80 { break; }
                }
            }
            if printed == 0 {
                println!("  (0 connected edges)");
            }
            false
        }
        "render" => {
            let show_all = rest.iter().any(|f| f == "--all");
            let kind_rank = |k: &str| match k {
                "constraint" | "fact" | "entity" | "event" | "symbol" | "sync_site" => 0u8,
                "invariant" | "bug" | "lemma" => 1u8,
                "plan" | "edit" | "claim" => 2u8,
                "proof" => 3u8,
                _ => 4u8,
            };
            let code_syms = g.nodes.values().filter(|n| n.kind == "symbol").count();
            let code_syncs = g.nodes.values().filter(|n| n.kind == "sync_site").count();
            let code_edges = g.edges.iter().filter(|e| is_raw_code_edge(e)).count();

            let mut nodes: Vec<&Node> = g
                .nodes
                .values()
                .filter(|n| show_all || !is_raw_code_node(n))
                .collect();
            nodes.sort_by(|a, b| kind_rank(&a.kind).cmp(&kind_rank(&b.kind)).then(a.date.cmp(&b.date)).then(a.id.cmp(&b.id)));
            let edges: Vec<&Edge> = g
                .edges
                .iter()
                .filter(|e| show_all || (!is_raw_code_edge(e) && !(e.rel == "proves" && e.src.starts_with("proof:"))))
                .collect();

            println!(
                "=== ONTOLOGY GRAPH ({} anchors, {} working_nodes, {} working_edges) ===",
                g.anchors.len(),
                nodes.len(),
                edges.len()
            );
            if !show_all && (code_syms > 0 || code_syncs > 0 || code_edges > 0) {
                println!(
                    "  CODE_INDEX: {} files, {} symbols, {} sync_sites, {} call/import edges (use `query symbols|locks|blast`)",
                    g.anchors.len(),
                    code_syms,
                    code_syncs,
                    code_edges
                );
            }
            for n in nodes {
                let d = if n.date.is_empty() { String::new() } else { format!(" @{}", n.date) };
                let p = if n.proof.is_empty() { String::new() } else { format!(" | proof={}", n.proof) };
                println!("  N {} ({}) [{}|{}{}] = {}{}", n.id, n.kind, n.status, n.anchor, d, n.value, p);
            }
            for e in edges {
                let nt = if e.note.is_empty() { String::new() } else { format!(" ({})", e.note) };
                println!("  E {} --{}--> {} [{}]{}", e.src, e.rel, e.dst, e.anchor, nt);
            }
            let zero_q: Vec<&str> = g.searches.iter().filter(|s| s.hits == 0).map(|s| s.query.as_str()).collect();
            if !zero_q.is_empty() {
                println!("  ZERO_HITS (across {} anchors): {:?}", g.anchors.len(), zero_q);
            }
            false
        }
        "plan" => {
            let as_json = rest.iter().any(|f| f == "--json");
            let output_mode = rest
                .windows(2)
                .find(|w| w[0] == "--output")
                .map(|w| w[1].as_str());
            let slice_filter = rest
                .windows(2)
                .find(|w| w[0] == "--slice")
                .map(|w| w[1].as_str());
            let (slices, wave_idx, uncovered_siblings) = compute_plan_slices_with_source(g, source);
            if output_mode == Some("builder") {
                if !quiet {
                    println!("{}", format_builder_handoff_json(g, &slices, slice_filter, source));
                }
            } else if as_json {
                if !quiet {
                    println!("{}", format_plan_json(&slices));
                }
            } else {
                println!("=== BISECTABLE COMMIT PLAN ({} atomic slices, {} topological waves) ===", slices.len(), wave_idx);
                for s in &slices {
                    let mut bugs = 0usize;
                    let mut invs = 0usize;
                    let mut spec_lines: Vec<String> = Vec::new();
                    for nid in &s.nodes {
                        if let Some(n) = g.nodes.get(nid) {
                            if n.kind == "bug" { bugs += 1; }
                            if n.kind == "invariant" || n.kind == "constraint" { invs += 1; }
                            spec_lines.push(format!("    * {} ({}) [{}]: {}", n.id, n.kind, n.anchor, n.value));
                        }
                    }
                    let hs_tag = if s.lock_hotspot { " [AUTO-LOCK-HOTSPOT]" } else { "" };
                    let cyc_tag = if s.cycle_broken { " [DEPENDENCY_CYCLE]" } else { "" };
                    println!(
                        "  S{} (W{}). [{}]{}{} editable={:?} | ro_deps={:?} | est_prompt~{}t est_gen~{}t rec_ctx={} (bugs={} inv/c={} sync={})",
                        s.slice, s.wave, s.name, hs_tag, cyc_tag, s.editable, s.readonly_deps, s.est_prompt_toks, s.est_gen_toks, s.rec_ctx, bugs, invs, s.sync_sites
                    );
                    for sl in spec_lines { println!("{sl}"); }
                }
                if !uncovered_siblings.is_empty() {
                    println!("  UNCOVERED_IMPORT_SIBLINGS ({}): {:?}", uncovered_siblings.len(), uncovered_siblings);
                }
                let core_set: BTreeSet<String> = slices.iter().flat_map(|s| s.editable.iter().cloned()).collect();
                let cut = crate::native_graph::compute_boundary_cut(g, &core_set, is_test_path);
                if !cut.outside_boundaries.is_empty() {
                    let preview: Vec<String> = cut
                        .outside_boundaries
                        .iter()
                        .take(12)
                        .map(|(f, c, w)| format!("{f} ({c}e:{w})"))
                        .collect();
                    println!("  HIDDEN_BOUNDARIES ({} outside files): {:?}", cut.outside_boundaries.len(), preview);
                }
                if !cut.untested_public_entries.is_empty() {
                    println!(
                        "  UNTESTED_PUBLIC_ENTRIES ({}): {:?}",
                        cut.untested_public_entries.len(),
                        &cut.untested_public_entries[..cut.untested_public_entries.len().min(10)]
                    );
                }
                if !cut.async_boundaries.is_empty() {
                    println!(
                        "  ASYNC_BOUNDARIES ({}): {:?}",
                        cut.async_boundaries.len(),
                        &cut.async_boundaries[..cut.async_boundaries.len().min(10)]
                    );
                }
            }
            false
        }
        "boundaries" => {
            if !quiet {
                print!("{}", format_boundary_cut(g, rest));
            }
            false
        }
        "diff" => {
            // Native balanced per-file diff + UNTOUCHED_CORE_FILES surface (replaces Python diff glue).
            let base_ref = rest.windows(2).find(|w| w[0] == "--base").map(|w| w[1].as_str()).unwrap_or("HEAD");
            let budget: usize = rest.windows(2).find(|w| w[0] == "--budget").and_then(|w| w[1].parse().ok()).unwrap_or(18_000);
            let repo_root = g.meta.get("baseline_root").or_else(|| g.meta.get("code_root")).cloned().unwrap_or_else(|| ".".to_string());
            let is_git = Command::new("git")
                .args(["-C", &repo_root, "rev-parse", "--is-inside-work-tree"])
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            let mut changed_files: Vec<String> = Vec::new();
            let mut per_file_chunks: Vec<(String, String)> = Vec::new();
            if is_git {
                if let Ok(out) = Command::new("git").args(["-C", &repo_root, "diff", "--name-only", base_ref]).output() {
                    for ln in String::from_utf8_lossy(&out.stdout).lines() {
                        let f = ln.trim().to_string();
                        if !f.is_empty() && !changed_files.contains(&f) { changed_files.push(f); }
                    }
                }
                if let Ok(out) = Command::new("git").args(["-C", &repo_root, "ls-files", "--others", "--exclude-standard"]).output() {
                    for ln in String::from_utf8_lossy(&out.stdout).lines() {
                        let f = ln.trim().to_string();
                        if !f.is_empty() && !changed_files.contains(&f) { changed_files.push(f); }
                    }
                }
                let per_cap = (budget / changed_files.len().max(1)).max(1200);
                for f in &changed_files {
                    let d = Command::new("git").args(["-C", &repo_root, "diff", base_ref, "--", f]).output();
                    let body = match d {
                        Ok(o) if !o.stdout.is_empty() => String::from_utf8_lossy(&o.stdout).to_string(),
                        _ => fs::read_to_string(Path::new(&repo_root).join(f))
                            .map(|s| format!("+++ NEW FILE {f}\n{s}"))
                            .unwrap_or_default(),
                    };
                    if !body.is_empty() {
                        let trimmed: String = body.chars().take(per_cap).collect();
                        let suffix = if body.chars().count() > per_cap { "\n... [truncated]" } else { "" };
                        per_file_chunks.push((f.clone(), format!("{trimmed}{suffix}")));
                    }
                }
            } else {
                // Non-git repo (e.g., TB4 /app): compare current disk files against baseline `file:*` FNV-1a hashes!
                let mut modified: Vec<String> = Vec::new();
                for (aid, a) in &g.anchors {
                    if !a.iso_date.is_empty() || is_test_path(aid) { continue; }
                    if let Ok(txt) = fs::read_to_string(anchor_file_path(&a.path)) {
                        let base_h = g.nodes.get(&format!("file:{aid}")).map(|n| n.hash.as_str()).unwrap_or("");
                        if base_h.is_empty() || fnv1a_12(&txt) != base_h {
                            modified.push(aid.clone());
                        }
                    }
                }
                modified.sort();
                changed_files = modified.clone();
                let per_cap = (budget / changed_files.len().max(1)).max(1200);
                for f in &changed_files {
                    if let Some(a) = g.anchors.get(f) {
                        if let Ok(txt) = fs::read_to_string(anchor_file_path(&a.path)) {
                            let trimmed: String = txt.chars().take(per_cap).collect();
                            let suffix = if txt.chars().count() > per_cap { "\n... [truncated]" } else { "" };
                            per_file_chunks.push((f.clone(), format!("=== MODIFIED {f} ===\n{trimmed}{suffix}")));
                        }
                    }
                }
            }
            let changed_set: BTreeSet<String> = changed_files.iter().cloned().collect();
            let mut untouched: Vec<String> = g.anchors.values()
                .filter(|a| a.iso_date.is_empty() && !is_test_path(&a.id) && !changed_set.contains(&a.id))
                .map(|a| a.id.clone())
                .collect();
            untouched.sort();
            println!("=== BALANCED DIFF SURFACE (base={base_ref}, modified={}, untouched_core={}) ===", changed_files.len(), untouched.len());
            println!("MODIFIED_FILES: {:?}", changed_files);
            println!("UNTOUCHED_CORE_FILES: {:?}", untouched);
            for (f, chunk) in per_file_chunks {
                println!("\n--- DIFF: {f} ---\n{chunk}");
            }
            false
        }
        "unused" | "research" => {
            print_research_surface(g, sub == "research");
            false
        }
        other => {
            eprintln!("unknown query subcommand: {other}");
            false
        }
    }
}

/// Execute native inline Graph-as-Thought DSL lines:
///   @id = kind("value", anchor)   or   @id = kind("value")
///   @src -rel-> @dst
///   ?find("q") | ?blast("sym") | ?focus("seed") | ?check | ?order(a, b) | ?status | ?reprove(id)
pub fn cmd_dsl(g: &mut OntologyGraph, input: &str) -> Result<bool, String> {
    cmd_dsl_with_source(g, input, None, false)
}

pub fn cmd_dsl_with_source(
    g: &mut OntologyGraph,
    input: &str,
    source: Option<&dyn SourceView>,
    quiet: bool,
) -> Result<bool, String> {
    let mut dirty = false;
    for raw in input.lines() {
        let t = raw.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with("<=") || t == "<think>" || t == "</think>" {
            continue;
        }
        if let Some(rest) = t.strip_prefix("dispose ") {
            let rest = rest.trim();
            let mut parts = rest.splitn(3, char::is_whitespace);
            let ob_id = parts.next().unwrap_or("").trim();
            let disp = parts.next().unwrap_or("").trim();
            let note = parts.next().unwrap_or("").trim().trim_matches(&['"', '\''][..]);
            if ob_id.is_empty() || disp.is_empty() {
                return Err(format!("could not parse dispose statement (expected `dispose @ob_id <RESOLVED|REFUTED|COVERED_BY_WITNESS|OPEN> \"note\"`): {t}"));
            }
            dispose_sheriff_obligation(g, ob_id, disp, note)?;
            dirty = true;
            if !quiet {
                println!("<= DISPOSED({ob_id} -> {disp})");
            }
            continue;
        }
        if let Some(rest) = t.strip_prefix('@') {
            // Edge syntax: `@src -rel-> @dst` (ONLY when `->` occurs outside quotes and not after `=` node assignment!)
            let unquoted = strip_quoted_literals(rest);
            let is_node_assign = unquoted.find('=').map(|eq_i| unquoted.find("->").map(|ar_i| eq_i < ar_i).unwrap_or(true)).unwrap_or(false);
            if !is_node_assign {
                if let Some((lhs, rhs)) = rest.split_once("->") {
                    if let Some((src_s, rel_s)) = lhs.rsplit_once('-') {
                        let src = src_s.trim().trim_start_matches('@').to_string();
                        let rel = rel_s.trim().trim_start_matches('-').to_string();
                        let dst = rhs.trim().trim_start_matches('@').to_string();
                        if !src.is_empty() && !rel.is_empty() && !dst.is_empty() {
                            push_unique_edge(g, src.clone(), rel.clone(), dst.clone(), String::new(), String::new());
                            dirty = true;
                            if !quiet {
                                println!("<= LINKED({src} -{rel}-> {dst})");
                            }
                            continue;
                        }
                    }
                }
            }
            // Node syntax: `@id = kind("value"[, anchor])`
            if let Some((id_s, rhs)) = rest.split_once('=') {
                let id = id_s.trim().to_string();
                let rhs = rhs.trim();
                if let (Some(lp), Some(rp)) = (rhs.find('('), rhs.rfind(')')) {
                    let kind = match rhs[..lp].trim() {
                        "inv" => "invariant",
                        "constr" | "req" => "constraint",
                        "assume" => "assumption",
                        "ob" | "sheriff" => "obligation",
                        "ep" => "episode",
                        "wit" => "witness",
                        other => other,
                    }
                    .to_string();
                    let inside = rhs[lp + 1..rp].trim();
                    // Split `"value"` or `'value'`[, anchor[, "match"]] using an escape-aware quote scanner
                    // so single quotes work cleanly inside JSON tool calls with zero double-quote escaping!
                    let (val, anc, msub) = if let Some(qch) = inside.chars().next().filter(|&c| c == '"' || c == '\'') {
                        let s = &inside[qch.len_utf8()..];
                        let mut escaped = false;
                        let mut endq = None;
                        let mut unescaped = String::new();
                        for (idx, ch) in s.char_indices() {
                            if escaped {
                                match ch {
                                    '"' | '\'' | '\\' => unescaped.push(ch),
                                    'n' => unescaped.push('\n'),
                                    't' => unescaped.push('\t'),
                                    other => {
                                        unescaped.push('\\');
                                        unescaped.push(other);
                                    }
                                }
                                escaped = false;
                            } else if ch == '\\' {
                                escaped = true;
                            } else if ch == qch {
                                endq = Some(idx);
                                break;
                            } else {
                                unescaped.push(ch);
                            }
                        }
                        if let Some(endq) = endq {
                            let after = s[endq + 1..].trim();
                            if !after.is_empty() && !after.starts_with(',') {
                                return Err(format!("could not parse DSL statement (expected ',' after quoted value): {t}"));
                            }
                            let after = after.trim_start_matches(',').trim();
                            if let Some((a_part, m_part)) = after.split_once(',') {
                                (unescaped, a_part.trim().to_string(), m_part.trim().trim_matches(&['"', '\''][..]).to_string())
                            } else {
                                (unescaped, after.to_string(), String::new())
                            }
                        } else {
                            return Err(format!("could not parse DSL statement (unterminated string): {t}"));
                        }
                    } else if let Some((v, a)) = inside.rsplit_once(',') {
                        (v.trim().to_string(), a.trim().to_string(), String::new())
                    } else {
                        (inside.to_string(), String::new(), String::new())
                    };
                    if kind == "episode" {
                        // Format: `@ep_id = episode("role|status|scope|title|body")` (or 3/4 pipe-separated parts)
                        let parts: Vec<&str> = val.splitn(5, '|').collect();
                        let (role, status, scope, title, body) = match parts.as_slice() {
                            [r, st, sc, ti, bo] => (*r, *st, *sc, *ti, *bo),
                            [r, st, ti, bo] => (*r, *st, anc.as_str(), *ti, *bo),
                            [r, ti, bo] => (*r, "LOG", anc.as_str(), *ti, *bo),
                            [ti, bo] => ("swarm", "LOG", anc.as_str(), *ti, *bo),
                            _ => ("swarm", "LOG", anc.as_str(), val.as_str(), ""),
                        };
                        let ep_key = record_swarm_episode(g, &id, role, status, scope, title, body)?;
                        dirty = true;
                        if !quiet {
                            println!("<= EPISODE({ep_key})");
                        }
                        continue;
                    }
                    if kind == "witness" {
                        // Format: `@w = witness("branch|witness_name|PASS|detail")` (or `branch=b2|witness=W1|verdict=PASS|detail=...`)
                        let parts: Vec<&str> = val.splitn(4, '|').collect();
                        fn strip_named_kv<'a>(s: &'a str, key: &str) -> &'a str {
                            let t = s.trim();
                            if let Some((k, v)) = t.split_once('=') {
                                if k.trim().eq_ignore_ascii_case(key) {
                                    return v.trim();
                                }
                            }
                            t
                        }
                        let (br, wit, verdict, detail) = match parts.as_slice() {
                            [b, w, v, d] => (
                                strip_named_kv(b, "branch"),
                                strip_named_kv(w, "witness"),
                                strip_named_kv(v, "verdict"),
                                strip_named_kv(d, "detail"),
                            ),
                            [b, w, v] => (
                                strip_named_kv(b, "branch"),
                                strip_named_kv(w, "witness"),
                                strip_named_kv(v, "verdict"),
                                "",
                            ),
                            _ => return Err(format!("could not parse witness (expected `branch|witness|PASS/FAIL|detail`): {t}")),
                        };
                        let wkey = record_branch_witness(g, br, wit, verdict, detail)?;
                        dirty = true;
                        if !quiet {
                            println!("<= WITNESS({wkey}={verdict})");
                        }
                        continue;
                    }
                    let mut argv = vec!["node".into(), id.clone(), kind, val];
                    if !anc.is_empty() {
                        argv.push("--anchor".into());
                        argv.push(anc);
                    }
                    if !msub.is_empty() {
                        argv.push("--match".into());
                        argv.push(msub);
                    }
                    if dispatch_with_source(g, &argv, source, quiet)? { dirty = true; }
                    continue;
                }
            }
            return Err(format!("could not parse DSL statement: {t}"));
        } else if let Some(q) = t.strip_prefix('?') {
            let q = q.trim();
            if q == "check" {
                if dispatch_with_source(g, &["query".into(), "check".into()], source, quiet)? { dirty = true; }
            } else if q == "receipt" {
                if dispatch_with_source(g, &["query".into(), "receipt".into()], source, quiet)? { dirty = true; }
            } else if q == "status" {
                let _ = dispatch_with_source(g, &["status".into()], source, quiet)?;
            } else if q == "render" {
                let _ = dispatch_with_source(g, &["query".into(), "render".into()], source, quiet)?;
            } else if let (Some(lp), Some(rp)) = (q.find('('), q.rfind(')')) {
                let op = q[..lp].trim();
                let inner = q[lp + 1..rp].trim();
                let arg_clean = inner.trim_matches(|c| c == '"' || c == '\'');
                match op {
                    "find" => { if dispatch_with_source(g, &["find".into(), arg_clean.into()], source, quiet)? { dirty = true; } }
                    "blast" => { let _ = dispatch_with_source(g, &["query".into(), "blast".into(), arg_clean.into()], source, quiet)?; }
                    "focus" => { let _ = dispatch_with_source(g, &["query".into(), "focus".into(), arg_clean.into(), "--budget".into(), "300".into()], source, quiet)?; }
                    "draft" => { if !quiet { cmd_draft(g, if arg_clean.is_empty() { None } else { Some(arg_clean) }); } }
                    "packet" => { let _ = dispatch_with_source(g, &["query".into(), "packet".into(), arg_clean.into(), "--budget".into(), "600".into()], source, quiet)?; }
                    "links" => { let _ = dispatch_with_source(g, &["query".into(), "links".into(), arg_clean.into()], source, quiet)?; }
                    "reprove" => { if dispatch_with_source(g, &["reprove".into(), arg_clean.into()], source, quiet)? { dirty = true; } }
                    "order" => {
                        let parts: Vec<&str> = inner.split(',').map(|s| s.trim().trim_matches(|c| c == '"' || c == '\'' || c == '@')).collect();
                        if parts.len() >= 2 {
                            let _ = dispatch_with_source(g, &["query".into(), "order".into(), parts[0].into(), parts[1].into()], source, quiet)?;
                        }
                    }
                    _ => return Err(format!("unknown DSL query: ?{op}")),
                }
            } else {
                return Err(format!("could not parse DSL query: {t}"));
            }
        } else {
            return Err(format!("unrecognized DSL line: {t}"));
        }
    }
    Ok(dirty)
}

fn detect_competing_gpu_procs() -> Result<Vec<String>, String> {
    let out = Command::new("pgrep")
        .args(["-fl", "bench-verify|bench-spec|kv-probe|inkling run"])
        .output()
        .map_err(|e| format!("pgrep unavailable: {e}"))?;
    // pgrep exits 1 when no processes match (that's idle); exit >= 2 is a real error
    if !out.status.success() && out.status.code() != Some(1) {
        return Err(format!("pgrep failed with status {:?}", out.status.code()));
    }
    let my_pid = std::process::id().to_string();
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with(&my_pid))
        .map(|l| l.chars().take(120).collect::<String>())
        .collect())
}

fn print_research_surface(g: &OntologyGraph, full: bool) {
    // 1. Identify active GPU shader files (files that have at least one incoming `gpu_dispatch` edge)
    //    and surface co-located `.metal`/`.cu` kernels with ZERO incoming callers (e.g. `k_gemm_u_4l`!).
    let mut called_syms: HashMap<&str, Vec<&str>> = HashMap::new();
    for e in &g.edges {
        if matches!(e.rel.as_str(), "gpu_dispatch" | "calls") {
            called_syms.entry(e.dst.as_str()).or_default().push(e.src.as_str());
        }
    }
    let mut file_active_kernels: HashMap<String, usize> = HashMap::new();
    let mut gpu_kernels: Vec<(&Node, String, usize)> = Vec::new();
    for n in g.nodes.values().filter(|n| n.kind == "symbol") {
        let (f, _) = parse_line_anchor(&n.anchor);
        let is_gpu_file = f.ends_with(".metal") || f.ends_with(".cu");
        let is_kernel = n.value.contains("kernel ") || n.value.contains("__global__") || n.id.contains("::k_");
        if is_gpu_file && is_kernel {
            let callers = called_syms.get(n.id.as_str()).map(|v| v.len()).unwrap_or(0);
            if callers > 0 {
                *file_active_kernels.entry(f.clone()).or_insert(0) += 1;
            }
            gpu_kernels.push((n, f, callers));
        }
    }
    let mut uncalled_near_hot: Vec<(&Node, String, usize)> = gpu_kernels
        .iter()
        .filter(|(_, f, callers)| *callers == 0 && file_active_kernels.get(f).copied().unwrap_or(0) > 0)
        .map(|(n, f, _)| (*n, f.clone(), file_active_kernels.get(f).copied().unwrap_or(0)))
        .collect();
    uncalled_near_hot.sort_by(|a, b| a.0.anchor.cmp(&b.0.anchor));
    println!("=== RESEARCH SURFACE: UNCALLED GPU KERNELS BESIDE HOT PATHS ({}) ===", uncalled_near_hot.len());
    if uncalled_near_hot.is_empty() {
        println!("  (none)");
    } else {
        for (n, f, active) in uncalled_near_hot.iter().take(24) {
            println!("  * {} [{} | 0 callers; co-located with {} active kernels in {}]", n.id, n.anchor, active, f);
        }
        if uncalled_near_hot.len() > 24 {
            println!("  ... (+{} more)", uncalled_near_hot.len() - 24);
        }
    }
    if full {
        let axioms: Vec<&Node> = g.nodes.values().filter(|n| n.kind == "axiom").collect();
        let cands: Vec<&Node> = g.nodes.values().filter(|n| matches!(n.kind.as_str(), "candidate" | "theorem")).collect();
        println!("AXIOMS ({}):", axioms.len());
        for a in &axioms {
            println!("  - {} [{}|{}] = {}{}", a.id, a.status, a.anchor, a.value, if a.proof.is_empty() { String::new() } else { format!(" | {}", a.proof) });
        }
        println!("CANDIDATES / THEOREMS ({}):", cands.len());
        for c in &cands {
            println!("  - {} ({}) [{}|{}] = {}{}", c.id, c.kind, c.status, c.anchor, c.value, if c.proof.is_empty() { String::new() } else { format!(" | {}", c.proof) });
        }
    }
}

pub fn run_cli(args: &[String]) -> Result<(), String> {
    if args.len() < 2 || args[1] == "-h" || args[1] == "--help" {
        usage();
        return Ok(());
    }
    let mut state_path = std::env::var("ONTO_STATE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("ONTO_VAULT").ok().filter(|s| !s.trim().is_empty()))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("graph.onto"));
    let mut research_mode = args.first().map(|s| s.to_lowercase().contains("research")).unwrap_or(false)
        || std::env::var("ONTO_PROFILE").ok().as_deref() == Some("research");
    let mut explicit_profile: Option<String> = None;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--state" | "-s" => {
                state_path = PathBuf::from(args.get(i + 1).ok_or("--state requires path")?);
                i += 2;
            }
            "--research" => {
                research_mode = true;
                explicit_profile = Some("research".into());
                i += 1;
            }
            "--profile" => {
                let prof = args.get(i + 1).ok_or("--profile requires coding|research")?;
                research_mode = prof == "research";
                explicit_profile = Some(if research_mode { "research" } else { "coding" }.into());
                i += 2;
            }
            _ => break,
        }
    }
    let cmd_name = args.get(i).map(String::as_str).unwrap_or("");
    if cmd_name == "check" && args[i + 1..].iter().any(|a| a == "--falsify") {
        println!("{}", crate::audit::falsify(&args[i + 1..])?);
        return Ok(());
    }
    let is_read_only = matches!(cmd_name, "" | "ask" | "query" | "status" | "help" | "-h" | "--help");
    // P0-11: read-only commands (`ask`, `query`, `status`) never acquire write locks or write to disk.
    // P0-09: mutating commands fail closed on lock errors or contention.
    let _lock = if is_read_only {
        None
    } else {
        Some(VaultLock::acquire(&state_path)?)
    };
    // P0-10: fail closed on unreadable or malformed vault state; never silently replace corrupted state.
    let mut g = OntologyGraph::load_strict(&state_path)?;
    g.meta.insert("_state_path".into(), state_path.to_string_lossy().to_string());
    let mut profile_dirty = false;
    if !is_read_only {
        if let Some(ref prof) = explicit_profile {
            if g.meta.get("profile").map(String::as_str) != Some(prof.as_str()) {
                g.meta.insert("profile".into(), prof.clone());
                profile_dirty = true;
            }
        } else if research_mode && g.meta.get("profile").map(String::as_str) != Some("research") {
            g.meta.insert("profile".into(), "research".into());
            profile_dirty = true;
        }
    }
    let dirty = dispatch(&mut g, &args[i..])? || profile_dirty;
    g.meta.remove("_state_path");
    if dirty && !is_read_only {
        g.save(&state_path)?;
    }
    Ok(())
}

fn parse_line_spec(spec: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        let p = part.trim();
        if p.is_empty() { continue; }
        if let Some((a_s, b_s)) = p.split_once(':').or_else(|| p.split_once('-')) {
            if let (Ok(a), Ok(b)) = (a_s.trim().parse::<usize>(), b_s.trim().parse::<usize>()) {
                let lo = a.min(b);
                let hi = a.max(b).min(lo + 400);
                for n in lo..=hi { out.push(n); }
                continue;
            }
        }
        if let Ok(n) = p.parse::<usize>() {
            out.push(n);
        }
    }
    out
}

pub fn dispatch(g: &mut OntologyGraph, args: &[String]) -> Result<bool, String> {
    dispatch_with_source(g, args, None, false)
}

pub fn dispatch_with_source(
    g: &mut OntologyGraph,
    args: &[String],
    source: Option<&dyn SourceView>,
    quiet: bool,
) -> Result<bool, String> {
    let Some(cmd) = args.first().map(String::as_str) else {
        return Ok(false);
    };
    if cmd == "-h" || cmd == "--help" || cmd == "help" {
        usage();
        return Ok(false);
    }
    let i = 1usize;
    let mut dirty = false;

    match cmd {
        "init" => {
            let mut target_idx = i;
            if args.get(target_idx).map(String::as_str) == Some("--root") {
                target_idx += 1;
            }
            let target_s = args.get(target_idx).map(String::as_str).unwrap_or(".");
            let p = Path::new(target_s);
            if p.is_file() {
                let mut fv = vec!["ingest-file".into(), target_s.to_string()];
                if let Some(id_arg) = args.get(target_idx + 1) { fv.push(id_arg.clone()); }
                if dispatch(g, &fv)? { dirty = true; }
            } else if p.is_dir() {
                let is_bank = p.join("v1/slabs").is_dir()
                    || p.join("slabs").is_dir()
                    || fs::read_dir(p)
                        .ok()
                        .into_iter()
                        .flatten()
                        .flatten()
                        .filter(|e| e.path().is_file())
                        .take(5)
                        .any(|e| {
                            matches!(e.path().extension().and_then(|s| s.to_str()), Some("txt" | "md"))
                                && fs::read_to_string(e.path())
                                    .map(|s| s.lines().take(5).any(|l| l.starts_with("=== ") && l.ends_with(" ===")))
                                    .unwrap_or(false)
                        });
                if is_bank {
                    cmd_ingest_bank(g, p)?;
                    dirty = true;
                } else {
                    cmd_ingest_code(g, p)?;
                    dirty = true;
                    // Bubble a compact orientation card (<200 tok): top sync/lock sites + key files
                    let syncs: Vec<&Node> = g.nodes.values().filter(|n| n.kind == "sync_site").take(8).collect();
                    if !syncs.is_empty() {
                        println!("ORIENT_SYNC_SITES (showing {}/{}):", syncs.len(), g.nodes.values().filter(|n| n.kind == "sync_site").count());
                        for s in syncs {
                            println!("  [{}] {}", s.anchor, s.value.chars().take(90).collect::<String>());
                        }
                    }
                    if g.meta.get("profile").map(String::as_str) == Some("research") {
                        print_research_surface(g, false);
                    }
                }
            } else {
                return Err(format!("path not found: {target_s}"));
            }
            Ok(())
        }
        "ask" => {
            let q = args.get(i).map(String::as_str).unwrap_or("");
            let budget: usize = args
                .windows(2)
                .find(|w| w[0] == "--budget")
                .and_then(|w| w[1].parse().ok())
                .unwrap_or(600);
            let word_only = args[i..].iter().any(|a| a == "--word");
            let case_sens = args[i..].iter().any(|a| a == "--case");
            let is_memory = g.meta.get("vault_kind").map(String::as_str) == Some("memory_bank")
                || g.meta.contains_key("bank_root")
                || g.anchors.values().any(|a| !a.iso_date.is_empty());
            if q.is_empty() || q == "status" {
                if args[i..].iter().any(|a| a == "--json") {
                    let mut r_args = vec!["query".into(), "receipt".into(), "--json".into()];
                    if let Some(w) = args[i..].windows(2).find(|w| w[0] == "--repo") {
                        r_args.push("--repo".into());
                        r_args.push(w[1].clone());
                    }
                    let _ = dispatch_with_source(g, &r_args, source, quiet)?;
                } else {
                    let _ = dispatch_with_source(g, &["status".into()], source, quiet)?;
                    if dispatch_with_source(g, &["query".into(), "check".into()], source, quiet)? { dirty = true; }
                }
            } else if q == "receipt" {
                let mut r_args = vec!["query".into(), "receipt".into()];
                let mut k = i + 1;
                while k < args.len() {
                    if args[k] == "--repo" {
                        if k + 1 >= args.len() {
                            return Err("ask: --repo requires a directory path".into());
                        }
                        r_args.push("--repo".into());
                        r_args.push(args[k + 1].clone());
                        k += 2;
                        continue;
                    }
                    r_args.push(args[k].clone());
                    k += 1;
                }
                if dispatch_with_source(g, &r_args, source, quiet)? { dirty = true; }
            } else if matches!(q, "outline" | "show" | "synthesis" | "date") {
                if q == "synthesis" && is_memory {
                    return Err("onto-oracle `ask synthesis` is only available on code vaults".into());
                }
                if q == "date" && !is_memory {
                    return Err("onto-oracle `ask date` is only available on memory-bank vaults".into());
                }
                let mut sub_args: Vec<String> = Vec::new();
                let mut k = i;
                while k < args.len() {
                    if args[k] == "--repo" {
                        if k + 1 >= args.len() {
                            return Err("ask: --repo requires a directory path".into());
                        }
                        k += 2;
                        continue;
                    }
                    sub_args.push(args[k].clone());
                    k += 1;
                }
                if dispatch_with_source(g, &sub_args, source, quiet)? { dirty = true; }
            } else if q == "find" {
                let mut q_parts: Vec<String> = Vec::new();
                let mut find_args: Vec<String> = vec!["find".into()];
                let mut k = i + 1;
                while k < args.len() {
                    if args[k] == "--repo" {
                        if k + 1 >= args.len() {
                            return Err("ask: --repo requires a directory path".into());
                        }
                        k += 2;
                        continue;
                    }
                    let tok = &args[k];
                    find_args.push(tok.clone());
                    if !matches!(tok.as_str(), "--user-only" | "--all" | "--word" | "--case") {
                        q_parts.push(tok.clone());
                    }
                    k += 1;
                }
                if q_parts.is_empty() {
                    return Err("ask find requires a literal or OR-pipe pattern".into());
                }
                if !is_memory {
                    let out = find_swarm_memory(g, &q_parts.join(" "), case_sens);
                    if !quiet {
                        print!("{out}");
                    }
                } else if dispatch_with_source(g, &find_args, source, quiet)? {
                    dirty = true;
                }
            } else if matches!(q, "locks" | "files" | "symbols" | "timeline" | "latest" | "absent" | "checklist" | "assumptions" | "render" | "plan" | "diff" | "unused" | "research" | "draft" | "boundaries" | "blast" | "receipt" | "links") {
                if matches!(q, "timeline" | "absent") && !is_memory {
                    return Err(format!("onto-oracle `ask {q}` is only available on memory-bank vaults"));
                }
                // Consume `--repo <dir>` if supplied on `ask <subcommand>` instead of leaking it as a filter/target (N13).
                let mut sub_args: Vec<String> = Vec::new();
                let mut k = i;
                while k < args.len() {
                    if args[k] == "--repo" {
                        if k + 1 >= args.len() {
                            return Err("ask: --repo requires a directory path".into());
                        }
                        k += 2;
                        continue;
                    }
                    sub_args.push(args[k].clone());
                    k += 1;
                }
                let mut qv = vec!["query".into()];
                qv.extend(sub_args);
                if dispatch_with_source(g, &qv, source, quiet)? { dirty = true; }
            } else if is_memory {
                // Memory bank auto-route: user-only search first; if 0 hits, check all speakers so nothing is missed silently
                let prev_len = g.searches.len();
                cmd_find(g, q, false, true, None, word_only, case_sens);
                dirty = true;
                if g.searches.get(prev_len).map(|s| s.hits).unwrap_or(0) == 0 {
                    println!("(0 user-only hits; checking all speakers...)");
                    cmd_find(g, q, false, false, None, word_only, case_sens);
                }
            } else {
                // Code vault auto-route: if q matches an anchor, symbol, working node, or field provenance -> 1-shot worker packet; else source-aware text search
                let ql = q.to_lowercase();
                let ident_candidate = !q.contains('|')
                    && !word_only
                    && !case_sens
                    && q.len() >= 4
                    && q.chars().all(is_ident_char)
                    && !is_common_kw(&ql);
                let matches_graph = !q.contains('|') && !word_only && !case_sens
                    && (g.anchors.keys().any(|k| k.to_lowercase().contains(&ql))
                        || g.nodes.keys().any(|k| k.to_lowercase().contains(&ql)));
                let matches_field_prov = !matches_graph
                    && ident_candidate
                    && !collect_field_provenance(g, q, source).is_empty();
                if matches_graph || matches_field_prov {
                    let explicit_budget = args[i..].iter().any(|a| a == "--budget");
                    let pkt = format_worker_packet_with_source(g, q, budget, source);
                    if !quiet {
                        print!("{pkt}");
                    }
                    // When `--budget` is explicitly specified, NEVER append an unbudgeted blast trailer!
                    if !explicit_budget && matches_graph && !quiet {
                        let _ = cmd_query_with_source(g, "blast", &[q.to_string(), "--depth".into(), "1".into()], source, quiet);
                    }
                } else {
                    cmd_find_with_source(g, q, false, false, None, word_only, case_sens, source, quiet);
                    dirty = true;
                }
            }
            Ok(())
        }
        "note" => {
            let rest_args = &args[i..];
            let script = if rest_args.is_empty() || rest_args[0] == "-" {
                use std::io::Read;
                let mut s = String::new();
                std::io::stdin().read_to_string(&mut s).map_err(|e| format!("read stdin: {e}"))?;
                s
            } else {
                rest_args.join(" ")
            };
            let mut staged = g.clone();
            if cmd_dsl_with_source(&mut staged, &script, source, quiet)? {
                *g = staged;
                dirty = true;
            }
            Ok(())
        }
        "check" if args[i..].iter().any(|a| a == "--falsify") => {
            let report = crate::audit::falsify(&args[i..])?;
            if !quiet { println!("{report}"); }
            Ok(())
        }
        "check" => {
            let mut cmd_str: Option<String> = None;
            let mut mut_file: Option<String> = None;
            let mut proof_id = "suite".to_string();
            let mut id_explicit = false;
            let mut nodes_csv = String::new();
            let mut lines_csv = String::new();
            let mut expect_red = false;
            let mut do_reprove = false;
            let mut refute_node: Option<String> = None;
            let mut idle_gpu = false;
            let mut timeout_s: u64 = 120;
            let mut explicit_repo: Option<String> = None;
            let mut json_out = false;
            let mut j = i;
            while j < args.len() {
                match args[j].as_str() {
                    "--cmd" if j + 1 < args.len() => { cmd_str = Some(args[j + 1].clone()); j += 2; }
                    "--mutate" if j + 1 < args.len() => { mut_file = Some(args[j + 1].clone()); j += 2; }
                    "--id" if j + 1 < args.len() => { proof_id = args[j + 1].clone(); id_explicit = true; j += 2; }
                    "--nodes" if j + 1 < args.len() => { nodes_csv = args[j + 1].clone(); j += 2; }
                    "--lines" if j + 1 < args.len() => { lines_csv = args[j + 1].clone(); j += 2; }
                    "--refute" if j + 1 < args.len() => { refute_node = Some(args[j + 1].trim_start_matches('@').to_string()); j += 2; }
                    "--repo" if j + 1 < args.len() => { explicit_repo = Some(args[j + 1].clone()); j += 2; }
                    "--timeout" if j + 1 < args.len() => { timeout_s = args[j + 1].parse().unwrap_or(120); j += 2; }
                    "--expect-red" => { expect_red = true; j += 1; }
                    "--idle-gpu" => { idle_gpu = true; j += 1; }
                    "--reprove" => { do_reprove = true; j += 1; }
                    "--json" => { json_out = true; j += 1; }
                    other if cmd_str.is_none() && !other.starts_with("--") => { cmd_str = Some(other.to_string()); j += 1; }
                    _ => { j += 1; }
                }
            }
            let mut idle_gpu_ok = false;
            if idle_gpu {
                match detect_competing_gpu_procs() {
                    Ok(competing) if !competing.is_empty() => {
                        g.meta.insert("contaminated_gpu".into(), competing.join(" | "));
                        dirty = true;
                    }
                    Ok(_) => {
                        idle_gpu_ok = true;
                    }
                    Err(err) => {
                        g.meta.insert("contaminated_gpu".into(), format!("idle_check_failed:{err}"));
                        dirty = true;
                    }
                }
            }
            if let Some(ref rnode) = refute_node {
                let reason = if let Some(ref c) = cmd_str {
                    let mut cmd = Command::new("bash");
                    cmd.arg("-lc").arg(c);
                    if let Some(wd) = infer_workspace_cwd(g, explicit_repo.as_deref().map(Path::new)) {
                        cmd.current_dir(wd);
                    }
                    let (ok, stdout, stderr) = run_with_timeout(cmd, timeout_s)?;
                    let err_low = stderr.to_lowercase();
                    if !ok && (err_low.contains("command not found") || err_low.contains("timeout (") || err_low.contains("timed out") || err_low.contains("permission denied")) {
                        return Err(format!("refute probe errored (not a valid refutation): {}", stderr.trim()));
                    }
                    let summary = if ok {
                        let t: String = stdout.lines().rev().take(2).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join(" | ");
                        if t.is_empty() { "kill-probe exit 0".into() } else { t }
                    } else {
                        let combined = if !stderr.trim().is_empty() { stderr.trim() } else { stdout.trim() };
                        combined.lines().rev().take(2).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join(" | ")
                    };
                    format!("refuted via `{}` => {}", c.chars().take(60).collect::<String>(), summary.chars().take(220).collect::<String>())
                } else {
                    "refuted manually".into()
                };
                if idle_gpu_ok && cmd_str.is_some() {
                    g.meta.remove("contaminated_gpu");
                }
                let entry = g.nodes.entry(rnode.clone()).or_insert_with(|| Node {
                    id: rnode.clone(),
                    kind: "candidate".into(),
                    value: rnode.clone(),
                    anchor: String::new(),
                    date: String::new(),
                    status: "REFUTED".into(),
                    proof: reason.clone(),
                    hash: String::new(),
                });
                entry.status = "REFUTED".into();
                entry.proof = reason.clone();
                println!("REFUTED [{rnode}]: {reason}");
                dirty = true;
            } else if let Some(ref mf) = mut_file {
                if source.is_some() {
                    return Err("host check --mutate is disabled on mounted SourceView".into());
                }
                let test_cmd = cmd_str.as_deref().ok_or("check --mutate <file> requires --cmd \"<test>\"")?;
                let target_lines = parse_line_spec(&lines_csv);
                cmd_mutate(g, mf, test_cmd, &target_lines, 8, timeout_s)?;
                dirty = true;
            } else if let Some(ref c) = cmd_str {
                if source.is_some() {
                    return Err("host check --cmd is disabled on mounted SourceView; run via mounted backend".into());
                }
                let targets: Vec<String> = if !nodes_csv.is_empty() {
                    nodes_csv.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect()
                } else if id_explicit {
                    // Explicit `--id <node>`: associate observation ONLY with that node if present.
                    if g.nodes.contains_key(&proof_id) { vec![proof_id.clone()] } else { Vec::new() }
                } else {
                    // P0-01: unscoped `check --cmd` records a receipt-level process observation ONLY;
                    // never fan out `TESTED_DYNAMIC` or `PROVED` across arbitrary open obligations!
                    Vec::new()
                };
                cmd_prove_in_dir(
                    g,
                    &proof_id,
                    &targets,
                    expect_red,
                    None,
                    None,
                    Some(c),
                    timeout_s,
                    explicit_repo.as_deref().map(Path::new),
                    json_out,
                )?;
                if idle_gpu_ok && g.nodes.get(&proof_id).map(|n| matches!(n.status.as_str(), "PROVED" | "TESTED_DYNAMIC" | "RED_CONFIRMED")).unwrap_or(false) {
                    g.meta.remove("contaminated_gpu");
                }
                dirty = true;
            }
            if do_reprove {
                if source.is_some() {
                    return Err("host check --reprove is disabled on mounted SourceView".into());
                }
                let pids: Vec<String> = g
                    .meta
                    .keys()
                    .filter_map(|k| k.strip_prefix("proof_cmd:").map(str::to_string))
                    .collect();
                for pid in pids {
                    if dispatch(g, &["reprove".into(), pid])? { dirty = true; }
                }
            }
            let mut r_args: Vec<String> = Vec::new();
            if let Some(ref rd) = explicit_repo {
                r_args.push("--repo".into());
                r_args.push(rd.clone());
            }
            if json_out {
                r_args.push("--json".into());
            }
            dirty |= cmd_query_with_source(g, "receipt", &r_args, source, quiet);
            Ok(())
        }
        "status" => {
            let sp = g.meta.get("_state_path").map(String::as_str).unwrap_or("graph.onto");
            let syms = g.nodes.values().filter(|n| n.kind == "symbol").count();
            let syncs = g.nodes.values().filter(|n| n.kind == "sync_site").count();
            let working: Vec<&Node> = g.nodes.values().filter(|n| !is_raw_code_node(n) && n.kind != "proof").collect();
            let proofs = g.nodes.values().filter(|n| n.kind == "proof").count();
            let proved = working.iter().filter(|n| n.status == "PROVED" || n.status == "WAIVED").count();
            let stale = working.iter().filter(|n| matches!(n.status.as_str(), "STALE" | "STALE_PROOF" | "AMBIGUOUS_RELOC")).count();
            let open_assump = working.iter().filter(|n| n.kind == "assumption" && !matches!(n.status.as_str(), "PROVED" | "DISPROVED" | "REFUTED" | "WAIVED")).count();
            let open_mut = working.iter().filter(|n| n.kind == "mutant" && !matches!(n.status.as_str(), "PROVED" | "WAIVED")).count();
            let w_edges = g.edges.iter().filter(|e| !is_raw_code_edge(e) && !(e.rel == "proves" && e.src.starts_with("proof:"))).count();
            println!(
                "STATUS [{sp}] anchors={} code=(syms:{syms}, sync:{syncs}) working={} (proved={proved}, stale={stale}, open_assumptions={open_assump}, open_mutants={open_mut}) edges={w_edges} proofs={proofs}",
                g.anchors.len(),
                working.len()
            );
            Ok(())
        }
        "rm" => {
            let nid = args.get(i).ok_or("rm requires <node_id>")?;
            if g.nodes.remove(nid).is_none() {
                return Err(format!("node not found: {nid}"));
            }
            let before = g.edges.len();
            g.edges.retain(|e| e.src != *nid && e.dst != *nid);
            let removed_e = before - g.edges.len();
            dirty = true;
            println!("REMOVED {nid} (cleaned {removed_e} incident edges)");
            Ok(())
        }
        "unlink" => {
            let src = args.get(i).ok_or("unlink requires <src> <rel> <dst>")?;
            let rel = args.get(i + 1).ok_or("unlink requires <src> <rel> <dst>")?;
            let dst = args.get(i + 2).ok_or("unlink requires <src> <rel> <dst>")?;
            let before = g.edges.len();
            g.edges.retain(|e| !(&e.src == src && &e.rel == rel && &e.dst == dst));
            let n = before - g.edges.len();
            dirty = n > 0;
            println!("UNLINKED {n} edge(s): {src} --{rel}--> {dst}");
            Ok(())
        }
        "reanchor" => {
            let nid = args.get(i).ok_or("reanchor requires <node_id> <anchor[:L#]> [--match <sub|>]")?;
            let new_anchor = args.get(i + 1).ok_or("reanchor requires <anchor[:L#]>")?;
            let must_match = args.windows(2).find(|w| w[0] == "--match").map(|w| w[1].as_str()).unwrap_or("");
            if !must_match.is_empty() && parse_line_anchor(new_anchor).1.is_none() {
                return Err(format!("reanchor --match requires explicit line anchor <file:L#>, got {new_anchor:?}"));
            }
            let existing = g.nodes.get(nid).cloned().ok_or_else(|| format!("node not found: {nid}"))?;
            let mut argv = vec!["node".into(), existing.id.clone(), existing.kind, existing.value, "--anchor".into(), new_anchor.clone()];
            if !existing.date.is_empty() { argv.push("--date".into()); argv.push(existing.date); }
            if !must_match.is_empty() { argv.push("--match".into()); argv.push(must_match.into()); }
            if dispatch(g, &argv)? { dirty = true; }
            if !must_match.is_empty() && g.nodes.get(&existing.id).map(|n| n.status == "UNVERIFIED").unwrap_or(false) {
                return Err(format!("reanchor --match {:?} failed on {}", must_match, new_anchor));
            }
            Ok(())
        }
        "reprove" => {
            if source.is_some() {
                return Err("host saved-proof replay is disabled on mounted SourceView; run via mounted backend check --cmd".into());
            }
            let raw_id = args.get(i).ok_or("reprove requires <proof_id>")?;
            let pid = if g.meta.contains_key(&format!("proof_cmd:{raw_id}")) {
                raw_id.clone()
            } else if g.meta.contains_key(&format!("proof_cmd:proof:{raw_id}")) {
                format!("proof:{raw_id}")
            } else {
                return Err(format!("no saved command for proof {raw_id:?} (run `prove` first)"));
            };
            let mode = g.meta.get(&format!("proof_mode:{pid}")).cloned().unwrap_or_else(|| "cmd".into());
            let payload = g.meta.get(&format!("proof_cmd:{pid}")).cloned().unwrap_or_default();
            let targets_csv = g.meta.get(&format!("proof_targets:{pid}")).cloned().unwrap_or_default();
            let extra: Vec<String> = targets_csv.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect();
            let t_sec = args.windows(2).find(|w| w[0] == "--timeout").and_then(|w| w[1].parse().ok()).unwrap_or(60);
            dirty = true;
            match mode.as_str() {
                "cmd" => cmd_prove(g, &pid, &extra, false, None, None, Some(&payload), t_sec),
                "py-file" => cmd_prove(g, &pid, &extra, false, None, Some(&payload), None, t_sec),
                _ => cmd_prove(g, &pid, &extra, false, Some(&payload), None, None, t_sec),
            }
        }
        "kv-attach" => {
            let target = args.get(i).ok_or("kv-attach requires <anchor_or_sym> <slab_path>")?;
            let slab = args.get(i + 1).ok_or("kv-attach requires <slab_path>")?;
            let tokens: usize = args.windows(2).find(|w| w[0] == "--tokens").and_then(|w| w[1].parse().ok()).unwrap_or(0);
            let mode = args.windows(2).find(|w| w[0] == "--mode").map(|w| w[1].as_str()).unwrap_or("zrk2");
            dirty = true;
            cmd_kv_attach(g, target, slab, tokens, mode)
        }
        "reset" => {
            let working_only = args.iter().any(|a| a == "--working-only");
            if working_only {
                g.nodes.retain(|_, n| is_raw_code_node(n));
                g.edges.retain(|e| is_raw_code_edge(e));
                g.searches.clear();
                println!("RESET working nodes/edges cleared (code index preserved: {} anchors)", g.anchors.len());
            } else {
                g.anchors.clear();
                g.nodes.clear();
                g.edges.clear();
                g.searches.clear();
                g.meta.retain(|k, _| k == "_state_path");
                println!("RESET entire vault cleared");
            }
            dirty = true;
            Ok(())
        }
        "dsl" => {
            let input = if let Some(fp) = args.get(i) {
                fs::read_to_string(fp).map_err(|e| format!("read {fp}: {e}"))?
            } else {
                use std::io::Read;
                let mut s = String::new();
                std::io::stdin().read_to_string(&mut s).map_err(|e| format!("read stdin: {e}"))?;
                s
            };
            if cmd_dsl(g, &input)? { dirty = true; }
            Ok(())
        }
        "batch" => {
            use std::io::Read;
            let mut input = String::new();
            std::io::stdin().read_to_string(&mut input).map_err(|e| format!("read stdin: {e}"))?;
            for line in input.lines() {
                let t = line.trim();
                if t.is_empty() || t.starts_with('#') { continue; }
                let words = split_shell_words(t);
                if !words.is_empty() {
                    if dispatch(g, &words)? { dirty = true; }
                }
            }
            Ok(())
        }
        "ingest-bank" => {
            let dir = args.get(i).ok_or("ingest-bank requires <dir>")?;
            dirty = true;
            cmd_ingest_bank(g, Path::new(dir))
        }
        "ingest-file" => {
            let p = Path::new(args.get(i).ok_or("ingest-file requires <path> [id]")?);
            let txt = fs::read_to_string(p).map_err(|e| format!("read {}: {e}", p.display()))?;
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("file");
            let first = txt.lines().next().unwrap_or("");
            let (parsed_id, raw_date, iso_date) = parse_header_line(first, stem);
            let id = args.get(i + 1).cloned().unwrap_or(parsed_id);
            let abs = fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
            g.anchors.insert(id.clone(), Anchor { id: id.clone(), raw_date, iso_date: iso_date.clone(), path: abs.to_string_lossy().to_string() });
            dirty = true;
            println!("INGESTED_FILE {id} (date={iso_date})");
            Ok(())
        }
        "ingest-graph" => {
            let p = args.get(i).ok_or("ingest-graph requires <path_or_->")?;
            dirty = true;
            cmd_ingest_graph(g, p)
        }
        "ingest-code" => {
            let p = args.get(i).ok_or("ingest-code requires <path>")?;
            dirty = true;
            cmd_ingest_code(g, Path::new(p))
        }
        "mutate" => {
            let first = args.get(i).ok_or("mutate requires <rel_file> --cmd <shell> | waive <mutant_id> --reason <txt>")?;
            if first == "waive" {
                let mid = args.get(i + 1).ok_or("mutate waive requires <mutant_id> --reason <txt>")?;
                let mut reason = String::new();
                let mut j = i + 2;
                while j + 1 < args.len() {
                    if args[j] == "--reason" { reason = args[j + 1].clone(); }
                    j += 2;
                }
                if reason.is_empty() {
                    return Err("mutate waive requires --reason \"<proof of equivalence>\"".into());
                }
                let entry = g.nodes.get_mut(mid).ok_or_else(|| format!("unknown mutant node: {mid}"))?;
                if entry.kind != "mutant" {
                    return Err(format!("mutate waive only accepts mutant nodes (got kind='{}' for '{mid}')", entry.kind));
                }
                entry.status = "WAIVED".into();
                entry.proof = format!("waived: {reason}");
                dirty = true;
                println!("WAIVED [{mid}]: {reason}");
                Ok(())
            } else {
                if source.is_some() {
                    return Err("host mutate execution is disabled on mounted SourceView".into());
                }
                let rel_file = first;
                let mut shell_cmd: Option<&str> = None;
                let mut lines: Vec<usize> = Vec::new();
                let mut max_m: usize = 12;
                let mut t_sec: u64 = 60;
                let mut j = i + 1;
                while j < args.len() {
                    match args[j].as_str() {
                        "--cmd" => { shell_cmd = args.get(j + 1).map(String::as_str); j += 2; }
                        "--lines" => {
                            if let Some(csv) = args.get(j + 1) {
                                for p in csv.split(',') {
                                    if let Ok(n) = p.trim().parse::<usize>() { lines.push(n); }
                                }
                            }
                            j += 2;
                        }
                        "--max" => { max_m = args.get(j + 1).and_then(|s| s.parse().ok()).unwrap_or(12); j += 2; }
                        "--timeout" => { t_sec = args.get(j + 1).and_then(|s| s.parse().ok()).unwrap_or(60); j += 2; }
                        _ => { j += 1; }
                    }
                }
                let sc = shell_cmd.ok_or("mutate requires --cmd <shell>")?;
                dirty = true;
                cmd_mutate(g, rel_file, sc, &lines, max_m, t_sec)
            }
        }
        "export-vault" => {
            let dir = args.get(i).ok_or("export-vault requires <dir>")?;
            cmd_export_vault(g, Path::new(dir))
        }
        "find" => {
            let q = args.get(i).ok_or("find requires <query>")?;
            let mut all = false;
            let mut user_only = false;
            let mut word_only = false;
            let mut case_sens = false;
            let mut file_filter: Option<String> = None;
            let mut j = i + 1;
            while j < args.len() {
                match args[j].as_str() {
                    "--all" => { all = true; j += 1; }
                    "--user-only" => { user_only = true; j += 1; }
                    "--word" => { word_only = true; j += 1; }
                    "--case" => { case_sens = true; j += 1; }
                    "--file" => { file_filter = args.get(j + 1).cloned(); j += 2; }
                    _ => { j += 1; }
                }
            }
            dirty = true;
            cmd_find_with_source(g, q, all, user_only, file_filter.as_deref(), word_only, case_sens, source, quiet);
            Ok(())
        }
        "outline" => {
            let rest = &args[i..];
            let lim = rest
                .windows(2)
                .find(|w| w[0] == "--limit")
                .and_then(|w| w[1].parse::<usize>().ok())
                .unwrap_or(80);
            let chars = rest
                .windows(2)
                .find(|w| w[0] == "--chars")
                .and_then(|w| w[1].parse::<usize>().ok())
                .unwrap_or(220);
            let is_mem_bank = g.meta.get("vault_kind").map(String::as_str) == Some("memory_bank")
                || g.meta.contains_key("bank_root");
            let out = if is_mem_bank {
                outline_memory_with_source(g, source, lim, chars)?
            } else {
                outline_swarm_memory(g, lim, chars)
            };
            if !quiet {
                print!("{out}");
            }
            Ok(())
        }
        "synthesis" => {
            let out = format_branch_synthesis_packet(g);
            if !quiet {
                print!("{out}");
            }
            Ok(())
        }
        "show" => {
            let aid = args.get(i).ok_or("show requires <anchor_id>")?;
            let mut user_only = false;
            let mut lines_spec: Option<&str> = None;
            let mut j = i + 1;
            while j < args.len() {
                match args[j].as_str() {
                    "--user-only" => { user_only = true; j += 1; }
                    "--lines" => { lines_spec = args.get(j + 1).map(String::as_str); j += 2; }
                    _ => { j += 1; }
                }
            }
            let is_mem_bank = g.meta.get("vault_kind").map(String::as_str) == Some("memory_bank")
                || g.meta.contains_key("bank_root");
            if !is_mem_bank {
                if let Ok(out) = show_swarm_episode(g, aid, lines_spec) {
                    if !quiet {
                        print!("{out}");
                    }
                    return Ok(false);
                }
            }
            cmd_show(g, aid, user_only, lines_spec, source)
        }
        "verify" => {
            let aid = args.get(i).ok_or("verify requires <anchor_id> <quote>")?;
            let quote = args.get(i + 1).ok_or("verify requires <quote>")?;
            let (st, dt, conflict) = verify_quote_in_graph(g, aid, quote, source);
            if let Some(other) = conflict {
                println!("CONFLICT: quote not in {aid}; found in [{other}]");
            } else {
                println!("{st} [{aid} | {dt}]");
            }
            Ok(())
        }
        "node" => {
            let id = args.get(i).ok_or("node requires <id> <kind> <value>")?.clone();
            let kind = args.get(i + 1).ok_or("node requires <kind>")?.clone();
            let value = args.get(i + 2).ok_or("node requires <value>")?.clone();
            let mut anchor = String::new();
            let mut date = String::new();
            let mut quote = String::new();
            let mut must_match = String::new();
            let mut j = i + 3;
            while j + 1 < args.len() {
                match args[j].as_str() {
                    "--anchor" => anchor = args[j + 1].clone(),
                    "--date" => date = args[j + 1].clone(),
                    "--quote" => quote = args[j + 1].clone(),
                    "--match" => must_match = args[j + 1].clone(),
                    _ => {}
                }
                j += 2;
            }
            // Canonicalize mount/leading prefixes (`/app/`, `/workspace/`, `./`, `/`) on anchors.
            if !anchor.is_empty() {
                anchor = crate::native_graph::normalize_anchor_path(&anchor);
            }
            // Support symbol-name anchoring (`calendar.rs::is_leap_year` or `::is_leap_year`) -> resolved `file:L#`.
            if anchor.contains("::") {
                if let Some(resolved) = resolve_symbol_anchor(g, &anchor) {
                    anchor = resolved;
                }
            }
            let parsed_anchor = parse_line_range_checked(&anchor);
            let mut line_preview = String::new();
            let mut line_hash = String::new();
            let (base_anchor, (status, verified_date, conflict)) = match parsed_anchor {
                Err(msg) => (
                    split_anchor_line_suffix(&anchor).map(|(a, _)| a.to_string()).unwrap_or_else(|| anchor.clone()),
                    ("UNVERIFIED".into(), String::new(), Some(msg)),
                ),
                Ok((base_anchor, range_opt)) => {
                    let res = if let Some((start_lno, end_lno)) = range_opt {
                        if let Some(a) = resolve_anchor(g, &base_anchor) {
                            if let Some((txt, base_lno)) = read_anchor_slice_with_source(a, source) {
                                let lines_vec: Vec<&str> = txt.lines().collect();
                                let max_lno = if lines_vec.is_empty() { 0 } else { base_lno + lines_vec.len() - 1 };
                                if !lines_vec.is_empty()
                                    && start_lno >= base_lno
                                    && end_lno >= base_lno
                                    && start_lno <= max_lno
                                    && end_lno <= max_lno
                                {
                                    let start_idx = start_lno - base_lno;
                                    let end_idx = end_lno - base_lno;
                                    let low_m = must_match.to_lowercase();
                                    let chosen_idx = if !must_match.is_empty() {
                                        (start_idx..=end_idx)
                                            .find(|&k| lines_vec[k].to_lowercase().contains(&low_m))
                                    } else {
                                        (start_idx..=end_idx)
                                            .find(|&k| !lines_vec[k].trim().is_empty())
                                    };
                                    if let Some(idx) = chosen_idx {
                                        let trimmed = lines_vec[idx].trim();
                                        line_preview = trimmed.chars().take(100).collect();
                                        line_hash = window_hash(&lines_vec, idx);
                                        ("ANCHORED_LINE".into(), a.iso_date.clone(), None)
                                    } else if !must_match.is_empty() {
                                        let trimmed = lines_vec[start_idx].trim();
                                        line_preview = trimmed.chars().take(100).collect();
                                        let lo = start_idx.saturating_sub(8);
                                        let hi = (end_idx + 8).min(lines_vec.len().saturating_sub(1));
                                        let hint = (lo..=hi)
                                            .find(|&k| lines_vec[k].to_lowercase().contains(&low_m))
                                            .map(|k| format!(" (hint: matched at L{})", base_lno + k))
                                            .unwrap_or_default();
                                        ("UNVERIFIED".into(), a.iso_date.clone(), Some(format!("--match {:?} not found on L{}{hint}", must_match, start_lno)))
                                    } else {
                                        ("UNVERIFIED".into(), a.iso_date.clone(), Some("blank line cannot be verified anchor".into()))
                                    }
                                } else {
                                    let msg = if lines_vec.is_empty() {
                                        format!("anchor {} has no readable lines", a.id)
                                    } else {
                                        format!("line L{}..=L{} outside anchor {} slice L{}..=L{}", start_lno, end_lno, a.id, base_lno, max_lno)
                                    };
                                    ("UNVERIFIED".into(), String::new(), Some(msg))
                                }
                            } else {
                                ("UNVERIFIED".into(), String::new(), None)
                            }
                        } else {
                            ("UNVERIFIED".into(), String::new(), None)
                        }
                    } else if !quote.is_empty() && !base_anchor.is_empty() {
                        line_hash = fnv1a_12(&quote);
                        verify_quote_in_graph(g, &base_anchor, &quote, source)
                    } else if !base_anchor.is_empty() {
                        if let Some(a) = resolve_anchor(g, &base_anchor) {
                            ("ANCHORED".into(), a.iso_date.clone(), None)
                        } else {
                            ("UNVERIFIED".into(), String::new(), None)
                        }
                    } else {
                        ("ASSERTED".into(), String::new(), None)
                    };
                    (base_anchor, res)
                }
            };
            if date.is_empty() {
                date = verified_date;
            } else if let Some(d) = Date::parse(&date) {
                date = d.fmt_iso();
            }
            // Preserve prior RED_CONFIRMED status when re-anchoring a verified bug node after editing!
            // v0.11.0 (Fable fix): `assumption`, `candidate`, and `theorem` nodes NEVER auto-become `VERIFIED`
            // merely because an anchor line exists — they stay `ASSERTED` (preserving `open_assumptions` & taint)
            // until proved, refuted, waived, or edge-resolved! `axiom` records file hash provenance.
            let mut axiom_meta = String::new();
            let is_anchored_line = matches!(status.as_str(), "ANCHORED_LINE" | "VERIFIED");
            let final_status = if kind == "obligation" {
                "OPEN".to_string()
            } else if is_anchored_line && g.nodes.get(&id).map(|n| n.status == "RED_CONFIRMED").unwrap_or(false) {
                "RED_CONFIRMED".to_string()
            } else if is_anchored_line && matches!(kind.as_str(), "assumption" | "candidate" | "theorem") {
                "ASSERTED".to_string()
            } else if kind == "axiom" && is_anchored_line {
                let fhash = resolve_anchor(g, &base_anchor)
                    .and_then(|a| read_anchor_text(a, source))
                    .map(|s| fnv1a_12(&s))
                    .unwrap_or_default();
                let git_sha = if source.map_or(true, |sv| sv.host_root().is_some()) {
                    infer_repo_dir(g, None)
                        .and_then(|rd| Command::new("git").args(["-C", &rd.to_string_lossy(), "rev-parse", "--short", "HEAD"]).output().ok())
                        .filter(|o| o.status.success())
                        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                        .unwrap_or_default()
                } else {
                    String::new()
                };
                axiom_meta = format!("file_hash={fhash}{}", if git_sha.is_empty() { String::new() } else { format!(" commit={git_sha}") });
                if !must_match.is_empty() { "MEASURED".to_string() } else { "ANCHORED_UNHASHED".to_string() }
            } else {
                status.clone()
            };
            let proof = conflict.clone().unwrap_or_else(|| {
                if !axiom_meta.is_empty() {
                    axiom_meta
                } else if final_status == "RED_CONFIRMED" {
                    g.nodes.get(&id).map(|n| n.proof.clone()).unwrap_or_default()
                } else {
                    String::new()
                }
            });
            if id.starts_with("proof:") || kind == "proof" || g.nodes.get(&id).is_some_and(|n| n.kind == "proof") {
                return Err(format!("cannot declare or overwrite proof node `{id}` via note/node (proofs are minted only by verifier)"));
            }
            g.nodes.insert(
                id.clone(),
                Node { id: id.clone(), kind, value, anchor: anchor.clone(), date: date.clone(), status: final_status.clone(), proof, hash: line_hash.clone() },
            );
            dirty = true;
            if !quiet {
                if let Some(c) = conflict {
                    println!("NODE {id} => CONFLICT (quote found in {c}, NOT {anchor})");
                } else if !line_preview.is_empty() {
                    println!("NODE {id} => {final_status} [anchor={anchor} hash={line_hash}] | `{line_preview}`");
                } else {
                    println!("NODE {id} => {final_status} [anchor={anchor} date={date}]");
                }
            }
            Ok(())
        }
        "edge" => {
            let src = args.get(i).ok_or("edge requires <src> <rel> <dst>")?.clone();
            let rel = args.get(i + 1).ok_or("edge requires <rel>")?.clone();
            let dst = args.get(i + 2).ok_or("edge requires <dst>")?.clone();
            let mut anchor = String::new();
            let mut note = String::new();
            let mut j = i + 3;
            while j + 1 < args.len() {
                match args[j].as_str() {
                    "--anchor" => anchor = args[j + 1].clone(),
                    "--note" => note = args[j + 1].clone(),
                    _ => {}
                }
                j += 2;
            }
            push_unique_edge(g, src.clone(), rel.clone(), dst.clone(), anchor.clone(), note);
            dirty = true;
            println!("EDGE {src} --{rel}--> {dst} [{anchor}]");
            Ok(())
        }
        "date" => {
            let op = args.get(i).map(String::as_str).ok_or("date requires delta|resolve")?;
            match op {
                "delta" => {
                    let d1 = Date::parse(args.get(i + 1).ok_or("date delta <d1> <d2>")?).ok_or("invalid d1")?;
                    let d2 = Date::parse(args.get(i + 2).ok_or("date delta <d1> <d2>")?).ok_or("invalid d2")?;
                    let diff = d2.to_days() - d1.to_days();
                    let ad = diff.abs();
                    println!(
                        "DELTA {} ({}) -> {} ({}) = {:+} days (abs={}d, {}w+{}d, inclusive={}d)",
                        d1.fmt_iso(), d1.weekday_name(), d2.fmt_iso(), d2.weekday_name(),
                        diff, ad, ad / 7, ad % 7, ad + 1
                    );
                    Ok(())
                }
                "resolve" => {
                    let anchor = Date::parse(args.get(i + 1).ok_or("date resolve <anchor> <expr>")?).ok_or("invalid anchor")?;
                    let expr = args[i + 2..].join(" ");
                    let (d, why) = resolve_relative(anchor, &expr).ok_or_else(|| format!("could not resolve date expr: {expr:?}"))?;
                    println!("RESOLVED {} ({}) [{why}]", d.fmt_iso(), d.weekday_name());
                    Ok(())
                }
                _ => Err(format!("unknown date op: {op}")),
            }
        }
        "prove" => {
            if source.is_some() {
                return Err("host prove execution is disabled on mounted SourceView; run via mounted backend check --cmd".into());
            }
            let nid = args.get(i).ok_or("prove requires <id_or_csv> [--nodes a,b] [--expect-red] (--py|--py-file|--cmd) <arg>")?;
            let mut py: Option<&str> = None;
            let mut py_file: Option<&str> = None;
            let mut shell_cmd: Option<&str> = None;
            let mut timeout_secs: Option<u64> = None;
            let mut expect_red = false;
            let mut extra_nodes: Vec<String> = Vec::new();
            let mut j = i + 1;
            while j < args.len() {
                match args[j].as_str() {
                    "--py" => { py = args.get(j + 1).map(String::as_str); j += 2; }
                    "--py-file" => { py_file = args.get(j + 1).map(String::as_str); j += 2; }
                    "--cmd" => { shell_cmd = args.get(j + 1).map(String::as_str); j += 2; }
                    "--timeout" => { timeout_secs = args.get(j + 1).and_then(|s| s.parse().ok()); j += 2; }
                    "--expect-red" => { expect_red = true; j += 1; }
                    "--nodes" => {
                        if let Some(csv) = args.get(j + 1) {
                            extra_nodes.extend(csv.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string));
                        }
                        j += 2;
                    }
                    s if py.is_none() && py_file.is_none() && shell_cmd.is_none() => { py = Some(s); j += 1; }
                    _ => { j += 1; }
                }
            }
            if py.is_none() && py_file.is_none() && shell_cmd.is_none() {
                return Err("prove requires --py <code>, --py-file <path>, or --cmd <shell>".into());
            }
            let t_sec = timeout_secs.unwrap_or(if shell_cmd.is_some() { 60 } else { 10 });
            dirty = true;
            cmd_prove(g, nid, &extra_nodes, expect_red, py, py_file, shell_cmd, t_sec)
        }
        "query" => {
            let sub = args.get(i).map(String::as_str).ok_or("query requires subcommand")?;
            if sub == "order" {
                let a_id = args.get(i + 1).ok_or("query order requires <a> <b>")?;
                let b_id = args.get(i + 2).ok_or("query order requires <a> <b>")?;
                let da = g.nodes.get(a_id).and_then(|n| Date::parse(&n.date));
                let db = g.nodes.get(b_id).and_then(|n| Date::parse(&n.date));
                match (da, db) {
                    (Some(x), Some(y)) => {
                        let diff = y.to_days() - x.to_days();
                        let rel = if diff > 0 { "BEFORE" } else if diff < 0 { "AFTER" } else { "SAME_DAY" };
                        println!("ORDER: {a_id} ({}) {rel} {b_id} ({}) [delta={diff:+}d]", x.fmt_iso(), y.fmt_iso());
                    }
                    (None, Some(_)) => println!("ORDER: UNKNOWN (node {a_id:?} has no verified date)"),
                    (Some(_), None) => println!("ORDER: UNKNOWN (node {b_id:?} has no verified date)"),
                    (None, None) => println!("ORDER: UNKNOWN (neither {a_id:?} nor {b_id:?} has a verified date)"),
                }
            } else if cmd_query_with_source(g, sub, &args[i + 1..], source, quiet) {
                dirty = true;
            }
            Ok(())
        }
        other => Err(format!("unknown command: {other}")),
    }?;
    Ok(dirty)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calendar_exact_deltas_and_relative_dates() {
        let a = Date::parse("2023/05/25 (Thu) 08:03").unwrap();
        assert_eq!(a.fmt_iso(), "2023-05-25");
        assert_eq!(a.weekday_name(), "Thu");
        let (last_thu, _) = resolve_relative(a, "last Thursday").unwrap();
        assert_eq!(last_thu.fmt_iso(), "2023-05-18");
        let (w3, _) = resolve_relative(Date::parse("2023-08-05").unwrap(), "3 weeks ago").unwrap();
        assert_eq!(w3.fmt_iso(), "2023-07-15");
        let d1 = Date::parse("2023-01-10").unwrap();
        let d2 = Date::parse("2023-01-17").unwrap();
        assert_eq!(d2.to_days() - d1.to_days(), 7);
    }

    #[test]
    fn header_parser_handles_nested_weekday_parens() {
        let (id, raw, iso) = parse_header_line("=== answer_581ab834_1 (2023/07/15 (Sat) 08:13) ===", "fb");
        assert_eq!(id, "answer_581ab834_1");
        assert_eq!(raw, "2023/07/15 (Sat) 08:13");
        assert_eq!(iso, "2023-07-15");
    }

    #[test]
    fn v05_staleness_relocation_shared_proof_and_qualified_calls() {
        let td = std::env::temp_dir().join("onto_oracle_test_v05");
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(td.join("src")).unwrap();
        fs::write(
            td.join("src/flush.cc"),
            "#include \"wal.h\"\nclass FlushBuilder {};\nvoid FlushBuilder::Build() {\n  std::lock_guard<std::mutex> g(mu_);\n  WriteWal();\n}\n",
        )
        .unwrap();
        fs::write(
            td.join("src/ctx.cc"),
            "class CtxBuilder {};\nvoid CtxBuilder::Build() {\n  CtxBuilder::Build();\n}\n",
        )
        .unwrap();
        fs::write(td.join("src/wal.h"), "void WriteWal() {\n  fdatasync(fd_);\n}\n").unwrap();

        let mut g = OntologyGraph::default();
        cmd_ingest_code(&mut g, &td).unwrap();

        // Anchor a fact at line 5 (`WriteWal();`) and a bug at line 4 (`lock_guard`)
        dispatch(&mut g, &["node".into(), "f1".into(), "fact".into(), "Calls WriteWal".into(), "--anchor".into(), "src/flush.cc:L5".into()]).unwrap();
        dispatch(&mut g, &["node".into(), "b1".into(), "bug".into(), "Old lock".into(), "--anchor".into(), "src/flush.cc:L4".into()]).unwrap();
        assert_eq!(g.nodes["f1"].status, "ANCHORED_LINE");

        // Shared dynamic check across two nodes (P0-01: emits TESTED_DYNAMIC, never false formal PROVED)
        cmd_prove(&mut g, "reg", &["f1".into(), "b1".into()], false, None, None, Some("echo ALL_OK"), 10).unwrap();
        assert!(g.nodes.contains_key("proof:reg"));
        assert_eq!(g.nodes["f1"].status, "TESTED_DYNAMIC");
        assert_eq!(g.nodes["f1"].proof, "via=proof:reg");

        // Now edit src/flush.cc: insert 2 lines at top and replace lock line -> f1 should relocate L5->L7, b1 should become STALE_PROOF!
        fs::write(
            td.join("src/flush.cc"),
            "// added 1\n// added 2\n#include \"wal.h\"\nclass FlushBuilder {};\nvoid FlushBuilder::Build() {\n  // lock removed\n  WriteWal();\n}\n",
        )
        .unwrap();
        cmd_ingest_code(&mut g, &td).unwrap();
        assert_eq!(g.nodes["f1"].anchor, "src/flush.cc:L7");
        assert_eq!(g.nodes["f1"].status, "TESTED_DYNAMIC");
        assert_eq!(g.nodes["b1"].status, "STALE_PROOF");
        assert!(!g.nodes.values().any(|n| n.kind == "sync_site" && n.anchor.starts_with("src/flush.cc")));

        // Export Obsidian vault
        let vdir = td.join("vault");
        cmd_export_vault(&g, &vdir).unwrap();
        assert!(vdir.join("_INDEX.md").exists());
        assert!(vdir.join("f1.md").exists());
        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn v06_lsp_ingest_red_green_mutate_and_blank_guard() {
        let td = std::env::temp_dir().join("onto_oracle_test_v06");
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(&td).unwrap();
        let src_py = td.join("calc.py");
        fs::write(&src_py, "def clamp(x):\n\n    if x <= 0:\n        return 0\n    return x\n").unwrap();
        let gfile = td.join("lsp.tsv");
        fs::write(
            &gfile,
            format!(
                "A\tcalc.py\t{}\nS\tsym:calc::clamp\tcalc.py:L1-5\t(x: int) -> int\nE\tsym:main::run\tcalls\tsym:calc::clamp\tmain.py:L9\tlsp\n",
                src_py.display()
            ),
        )
        .unwrap();

        let mut g = OntologyGraph::default();
        cmd_ingest_graph(&mut g, gfile.to_str().unwrap()).unwrap();
        assert!(g.nodes.contains_key("sym:calc::clamp"));
        assert!(g.edges.iter().any(|e| e.dst == "sym:calc::clamp" && e.note == "lsp"));

        // Blank line L2 must be rejected as UNVERIFIED!
        dispatch(&mut g, &["node".into(), "blank".into(), "fact".into(), "bad".into(), "--anchor".into(), "calc.py:L2".into()]).unwrap();
        assert_eq!(g.nodes["blank"].status, "UNVERIFIED");

        // --match rejects wrong line, accepts right line
        dispatch(&mut g, &["node".into(), "ok".into(), "fact".into(), "zero guard".into(), "--anchor".into(), "calc.py:L3".into(), "--match".into(), "<= 0".into()]).unwrap();
        assert_eq!(g.nodes["ok"].status, "ANCHORED_LINE");

        // RED -> GREEN dynamic transition on an existing bug obligation (P0-01: TESTED_DYNAMIC with [RED->GREEN] tag)
        dispatch(&mut g, &["node".into(), "bug1".into(), "bug".into(), "clamp fails on negative".into(), "--anchor".into(), "calc.py:L3".into()]).unwrap();
        cmd_prove(&mut g, "bug1", &[], true, None, None, Some("exit 1"), 10).unwrap();
        assert_eq!(g.nodes["bug1"].status, "RED_CONFIRMED");
        cmd_prove(&mut g, "bug1", &[], false, None, None, Some("echo fixed"), 10).unwrap();
        assert_eq!(g.nodes["bug1"].status, "TESTED_DYNAMIC");
        assert!(g.nodes["bug1"].proof.contains("[RED->GREEN]"));

        // Pure-Rust diff-line boundary mutator: `echo pass` always passes -> `<=` -> `<` survives & creates open mutant node, and restores file!
        cmd_mutate(&mut g, "calc.py", "echo pass", &[3], 4, 10).unwrap();
        assert!(g.nodes.contains_key("mutant:calc:L3"));
        assert!(fs::read_to_string(&src_py).unwrap().contains("x <= 0"));

        // v0.7: mutate waive marks equivalent mutant WAIVED; re-running mutate auto-closes killed mutants!
        dispatch(&mut g, &["mutate".into(), "waive".into(), "mutant:calc:L3".into(), "--reason".into(), "equivalent guard".into()]).unwrap();
        assert_eq!(g.nodes["mutant:calc:L3"].status, "WAIVED");

        // P0-04: mutate waive must reject non-mutant nodes!
        assert!(dispatch(&mut g, &["mutate".into(), "waive".into(), "bug1".into(), "--reason".into(), "nope".into()]).is_err());

        // P0-08: Re-create an open mutant: failing baseline (`exit 1`) must abort, while a real baseline-passing
        // test that kills the mutant records `KILLED_IN_TEST` (dynamic evidence, never false `PROVED`).
        g.nodes.get_mut("mutant:calc:L3").unwrap().status = "OPEN".into();
        assert!(cmd_mutate(&mut g, "calc.py", "exit 1", &[3], 4, 10).is_err(), "P0-08: failing baseline must abort mutate");
        let real_kill_cmd = format!("grep -q 'x <= 0' '{}'", src_py.display());
        cmd_mutate(&mut g, "calc.py", &real_kill_cmd, &[3], 4, 10).unwrap();
        assert_eq!(g.nodes["mutant:calc:L3"].status, "KILLED_IN_TEST");

        // v0.7: ungrounded assumption node stays ASSERTED (blocks query check until grounded or disproved)
        dispatch(&mut g, &["node".into(), "a1".into(), "assumption".into(), "single writer only".into()]).unwrap();
        assert_eq!(g.nodes["a1"].status, "ASSERTED");

        // v0.8: inline Graph-as-Thought DSL + rm + reanchor + reprove
        let dsl_script = "@d1 = fact(\"clamp zero\", calc.py:L3)\n@d2 = inv(\"non-negative\")\n@d1 -implies-> @d2\n?status\n";
        cmd_dsl(&mut g, dsl_script).unwrap();
        assert_eq!(g.nodes["d1"].status, "ANCHORED_LINE");
        assert!(g.edges.iter().any(|e| e.src == "d1" && e.rel == "implies" && e.dst == "d2"));
        dispatch(&mut g, &["rm".into(), "a1".into()]).unwrap();
        assert!(!g.nodes.contains_key("a1"));
        dispatch(&mut g, &["reprove".into(), "bug1".into()]).unwrap();
        assert_eq!(g.nodes["bug1"].status, "TESTED_DYNAMIC");
        assert!(g.nodes["bug1"].proof.contains("[RED->GREEN]"));

        // v0.9: kv-attach + automatic hash invalidation on edit + mount-plan
        let slab = td.join("calc.zrk2");
        fs::write(&slab, b"ZRK2").unwrap();
        cmd_kv_attach(&mut g, "calc.py", slab.to_str().unwrap(), 1200, "zrk2").unwrap();
        let saved_h = g.meta["kv:calc.py"].split('|').nth(1).unwrap().to_string();
        assert_eq!(compute_target_hash(&g, "calc.py").unwrap().1, saved_h);
        fs::write(&src_py, "def clamp(x):\n    if x < 0:\n        return 0\n    return x\n").unwrap();
        assert_ne!(compute_target_hash(&g, "calc.py").unwrap().1, saved_h);

        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn v091_verification_receipt_taint_and_surface() {
        let mut g = OntologyGraph::default();
        dispatch(&mut g, &["node".into(), "c1".into(), "constraint".into(), "no data loss".into()]).unwrap();
        dispatch(&mut g, &["node".into(), "a1".into(), "assumption".into(), "single writer".into()]).unwrap();
        let r1 = compute_receipt(&g, None);
        assert_eq!(r1.verdict, "TAINTED");
        assert_eq!(r1.spec_lines.len(), 1);
        assert_eq!(r1.trust_items.len(), 1);
        assert!(r1.taints.iter().any(|t| t == "ungrounded_assumption:a1"));
        assert!(r1.unknowns.iter().any(|u| u == "unverified_obligation:constraint:c1"));

        // Dynamic check on c1 + dynamic assumption -> UNKNOWN (never false-green UNTAINTED from `echo ok`)
        cmd_prove(&mut g, "p1", &["c1".into()], false, None, None, Some("echo ok"), 10).unwrap();
        g.nodes.get_mut("a1").unwrap().status = "TESTED_DYNAMIC".into();
        let r2 = compute_receipt(&g, None);
        assert_eq!(r2.verdict, "UNKNOWN");
        assert!(r2.taints.is_empty());
        assert!(r2.unknowns.iter().any(|u| u == "dynamic_command_only:constraint:c1"));
        assert_eq!(r2.trust_items.len(), 1);
        assert_ne!(r1.receipt_hash, r2.receipt_hash);

        // Only formally CERTIFIED obligations with zero dynamic-only proof nodes yield UNTAINTED
        g.nodes.get_mut("c1").unwrap().status = "CERTIFIED".into();
        g.nodes.get_mut("a1").unwrap().status = "CERTIFIED".into();
        g.nodes.remove("proof:p1");
        let r3 = compute_receipt(&g, None);
        assert_eq!(r3.verdict, "UNTAINTED");
    }

    #[test]
    fn v0110_dual_profile_assumption_refute_word_find_and_unused_kernels() {
        let td = std::env::temp_dir().join("onto_oracle_test_v0110");
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(td.join("src")).unwrap();
        fs::write(
            td.join("src/engine.rs"),
            "fn run() {\n    e.pso(&self.gpu.pso(\"k_hot_gemm\"));\n    let tap = TapCaptureArgs {};\n}\n",
        )
        .unwrap();
        fs::write(
            td.join("src/verify.metal"),
            "kernel void k_hot_gemm() {}\nkernel void k_unused_direct() {}\n",
        )
        .unwrap();
        let mut g = OntologyGraph::default();
        g.meta.insert("profile".into(), "research".into());
        dispatch(&mut g, &["init".into(), td.to_string_lossy().to_string()]).unwrap();

        // 1. Anchored assumption MUST stay ASSERTED (NOT VERIFIED) and taint the receipt!
        dispatch(
            &mut g,
            &["note".into(), "@a_anc = assumption(\"unproven perf guess\", src/engine.rs:L2)".into()],
        )
        .unwrap();
        assert_eq!(g.nodes["a_anc"].status, "ASSERTED");
        let r1 = compute_receipt(&g, None);
        assert_eq!(r1.verdict, "TAINTED");
        assert!(r1.taints.iter().any(|t| t == "ungrounded_assumption:a_anc"));

        // 2. First-class candidate + check --refute -> REFUTED (cleanly closes taint, distinct from RED_CONFIRMED!)
        dispatch(
            &mut g,
            &["note".into(), "@cand_dead = candidate(\"pack lanes 8..31\", src/verify.metal:L2)".into()],
        )
        .unwrap();
        assert_eq!(g.nodes["cand_dead"].status, "ASSERTED");
        dispatch(
            &mut g,
            &["check".into(), "--refute".into(), "@cand_dead".into(), "--cmd".into(), "echo 'BW saturated at 680 GB/s'".into()],
        )
        .unwrap();
        assert_eq!(g.nodes["cand_dead"].status, "REFUTED");
        dispatch(
            &mut g,
            &["check".into(), "--refute".into(), "@a_anc".into(), "--cmd".into(), "echo 'refuted'".into()],
        )
        .unwrap();
        let r2 = compute_receipt(&g, None);
        // P0-04: dynamic `check --refute` clears TAINTED but stays honest UNKNOWN (never false formal UNTAINTED)
        assert_eq!(r2.verdict, "UNKNOWN");
        assert!(r2.taints.is_empty());

        // 3. Word-boundary find: `pca` MUST NOT match `TapCaptureArgs`!
        let prev = g.searches.len();
        cmd_find(&mut g, "pca", false, false, None, true, false);
        assert_eq!(g.searches[prev].hits, 0);

        // 4. Scoped `--id <node>` in `check` MUST NOT rubber-stamp unrelated open bugs!
        dispatch(&mut g, &["note".into(), "@recovery = bug(\"rec\", src/engine.rs:L2)".into()]).unwrap();
        dispatch(&mut g, &["note".into(), "@publication = bug(\"pub\", src/engine.rs:L3)".into()]).unwrap();
        dispatch(&mut g, &["check".into(), "--id".into(), "recovery".into(), "--cmd".into(), "echo ok".into()]).unwrap();
        assert_eq!(g.nodes["recovery"].status, "TESTED_DYNAMIC");
        assert_ne!(g.nodes["publication"].status, "TESTED_DYNAMIC");

        // 5. Research surface finds `k_unused_direct` co-located with active `k_hot_gemm`!
        assert!(g.edges.iter().any(|e| matches!(e.rel.as_str(), "gpu_dispatch" | "calls") && e.dst.ends_with("::k_hot_gemm")));
        assert!(!g.edges.iter().any(|e| matches!(e.rel.as_str(), "gpu_dispatch" | "calls") && e.dst.ends_with("::k_unused_direct")));
        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn v092_worker_packet_bounded_and_scoped() {
        let mut src = crate::MemorySourceView::new("mem://v092");
        src.insert("src/flush.cc", "void flush() {\n  // line 2\n}\n");
        src.insert("src/wal.cc", "void wal() {\n  // line 2\n}\n");
        let mut g = OntologyGraph::default();
        ingest_code_from_source(&mut g, &src, true).unwrap();
        dispatch_with_source(&mut g, &["node".into(), "c1".into(), "constraint".into(), "preserve API".into()], Some(&src), true).unwrap();
        dispatch_with_source(&mut g, &["node".into(), "b1".into(), "bug".into(), "drops live seq".into(), "--anchor".into(), "src/flush.cc:L1".into()], Some(&src), true).unwrap();
        dispatch_with_source(&mut g, &["node".into(), "e1".into(), "edit".into(), "fix flush boundary".into(), "--anchor".into(), "src/flush.cc:L1".into()], Some(&src), true).unwrap();
        dispatch_with_source(&mut g, &["node".into(), "e2".into(), "edit".into(), "unrelated wal edit".into(), "--anchor".into(), "src/wal.cc:L1".into()], Some(&src), true).unwrap();
        dispatch(&mut g, &["edge".into(), "e1".into(), "fixes".into(), "b1".into()]).unwrap();
        let pkt = format_worker_packet_with_source(&g, "flush.cc", 400, Some(&src));
        assert!(pkt.contains("[ROOT_PLAN]"));
        assert!(pkt.contains("[YOUR_TASK]"));
        assert!(pkt.contains("[KV_MOUNT]"));
        assert!(pkt.contains("c1 (constraint)"));
        assert!(pkt.contains("* e1 (edit)"));
        assert!(pkt.contains("E e1 --fixes--> b1"));
        assert!(pkt.contains("[NO_KV]    src/flush.cc"));
        assert!(pkt.len() <= 400 * 4);
    }

    #[test]
    fn v093_receipt_non_git_imports_proof_surface_and_sync_drift() {
        let td = std::env::temp_dir().join("onto_oracle_test_v093");
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(td.join("tests")).unwrap();
        fs::write(
            td.join("wal.py"),
            "import threading\nlock = threading.Lock()\ncond = threading.Condition()\ndef flush():\n    with lock:\n        cond.wait()\n",
        )
        .unwrap();
        fs::write(td.join("tests/test_wal.py"), "import unittest\ndef test_basic():\n    pass\n").unwrap();

        let mut g = OntologyGraph::default();
        cmd_ingest_code(&mut g, &td).unwrap();

        // Add a separately proved reproducer, add a new non-git app file with forbidden `marshal` + multi-import,
        // add a test-only import (must stay separate!), and strip locks from wal.py -> receipt must catch ALL of them!
        cmd_prove(&mut g, "repro_crash", &[], false, None, None, Some("echo ok"), 10).unwrap();
        fs::write(td.join("_stage_c.py"), "import os, marshal\ndef enc(x):\n    return marshal.dumps(x)\n").unwrap();
        fs::write(td.join("tests/test_wal.py"), "import unittest\nimport pytest\ndef test_basic():\n    pass\n").unwrap();
        fs::write(td.join("wal.py"), "def flush():\n    return None\n").unwrap();

        let r = compute_receipt(&g, None);
        assert_eq!(r.verdict, "TAINTED");
        assert!(r.proof_lines.iter().any(|l| l.contains("repro_crash")));
        assert!(r.unaccounted.iter().any(|p| p == "_stage_c.py"));
        assert!(r.trust_items.iter().any(|t| t.contains("NEW_APP_IMPORTS") && t.contains("marshal (in _stage_c.py)") && !t.contains("pytest")));
        assert!(r.trust_items.iter().any(|t| t.contains("SYNC_TOPOLOGY_DRIFT") && t.contains("wal.py")));

        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn v0100_lean_four_verb_api_init_ask_note_check() {
        let td = std::env::temp_dir().join("onto_oracle_test_v0100");
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(&td).unwrap();
        fs::write(td.join("app.py"), "import threading\nlock = threading.Lock()\ndef run(x):\n    return x + 1\n").unwrap();

        let mut g = OntologyGraph::default();
        // 1. init auto-detects code dir
        dispatch(&mut g, &["init".into(), td.to_string_lossy().to_string()]).unwrap();
        assert!(g.anchors.contains_key("app.py"));
        // 2. note records constraint + edit via inline DSL
        dispatch(&mut g, &["note".into(), "@c1 = constraint(\"no new imports\", app.py:L1)\n@e1 = edit(\"fix run\", app.py:L3)\n@c1 -guards-> @e1".into()]).unwrap();
        assert_eq!(g.nodes["c1"].status, "ANCHORED_LINE");
        assert_eq!(g.nodes["e1"].status, "ANCHORED_LINE");
        // 3. ask auto-routes to packet+blast for code file
        dispatch(&mut g, &["ask".into(), "app.py".into()]).unwrap();
        // 4. Unscoped `check --cmd` records a `proof:suite` observation ONLY — NEVER fans out to open nodes!
        dispatch(&mut g, &["check".into(), "--cmd".into(), "echo ok".into()]).unwrap();
        assert_eq!(g.nodes["c1"].status, "ANCHORED_LINE");
        assert_eq!(g.nodes["e1"].status, "ANCHORED_LINE");
        assert_eq!(g.nodes["proof:suite"].kind, "proof");
        assert_eq!(g.nodes["proof:suite"].status, "TESTED_DYNAMIC");
        let rec = compute_receipt(&g, None);
        assert_eq!(rec.verdict, "UNKNOWN");

        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn v0101_store_roundtrip_and_vault_lock_mutation_guard() {
        let td = std::env::temp_dir().join("onto_oracle_test_v0101_store");
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(&td).unwrap();
        let st = td.join("vault.onto");

        // Exercise fail-closed OS flock VaultLock acquire + contention + drop release (P0-09)
        {
            let _lk = VaultLock::acquire_with_timeout(&st, Duration::from_millis(50)).unwrap();
            assert!(td.join("vault.onto.lock").exists());
            let busy = VaultLock::acquire_with_timeout(&st, Duration::from_millis(40));
            assert!(busy.is_err(), "P0-09: competing lock holder must fail closed");
        }
        // Re-acquiring after Drop must succeed immediately on the stable lock inode
        {
            let _lk2 = VaultLock::acquire_with_timeout(&st, Duration::from_millis(50)).unwrap();
        }

        // Exercise full OntologyGraph save -> load_strict round-trip across A, N, E, S, M records with escaping
        let mut g = OntologyGraph::default();
        g.anchors.insert("a1".into(), Anchor { id: "a1".into(), raw_date: "2023/05/01".into(), iso_date: "2023-05-01".into(), path: "/tmp/a1.txt".into() });
        g.nodes.insert("n1".into(), Node {
            id: "n1".into(), kind: "fact".into(), value: "line1\nline2\ttab\\slash".into(),
            anchor: "a1:L1".into(), date: "2023-05-01".into(), status: "VERIFIED".into(),
            proof: "ok".into(), hash: "abcd:1234".into(),
        });
        g.edges.push(Edge { src: "n1".into(), rel: "implies".into(), dst: "n2".into(), anchor: "a1:L1".into(), note: "note\t1".into(), raw_code: false });
        g.searches.push(SearchLog { query: "foo|bar".into(), hits: 0 });
        g.meta.insert("kv:a1".into(), "/tmp/a1.zrk2|abcd|512|zrk2".into());
        g.save(&st).unwrap();

        let g2 = OntologyGraph::load_strict(&st).unwrap();
        assert_eq!(g2.anchors.len(), 1);
        assert_eq!(g2.anchors["a1"].iso_date, "2023-05-01");
        assert_eq!(g2.nodes["n1"].value, "line1\nline2\ttab\\slash");
        assert_eq!(g2.nodes["n1"].hash, "abcd:1234");
        assert_eq!(g2.edges.len(), 1);
        assert_eq!(g2.edges[0].note, "note\t1");
        assert_eq!(g2.searches.len(), 1);
        assert_eq!(g2.searches[0].query, "foo|bar");
        assert_eq!(g2.meta["kv:a1"], "/tmp/a1.zrk2|abcd|512|zrk2");

        // P0-10: Malformed vault record must fail closed with line number (never silent empty graph)
        let bad_st = td.join("corrupt.onto");
        fs::write(&bad_st, "N\ttruncated_only_two_fields\n").unwrap();
        let bad_res = OntologyGraph::load_strict(&bad_st);
        assert!(bad_res.is_err(), "P0-10: malformed vault must return Err");
        assert!(bad_res.unwrap_err().contains("line 1"));

        // Non-AlreadyExists lock path (unwritable /dev/null/sub) must fail-closed & fail-fast (<1s)
        let t0 = Instant::now();
        let bad = VaultLock::acquire(Path::new("/dev/null/impossible/v.onto"));
        assert!(bad.is_err(), "P0-09: unwritable lock path must fail closed");
        assert!(t0.elapsed() < Duration::from_secs(1));

        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn v0103_metal_pso_dispatch_comment_strip_quoted_dsl_and_assumption_resolve() {
        let td = std::env::temp_dir().join("onto_oracle_test_v0103");
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(&td).unwrap();
        fs::write(
            td.join("engine.rs"),
            "fn run_step() {\n    // comment mentions fake_kernel(123)\n    e.pso(\"k_my_attn\");\n}\nfn fake_kernel() {}\n",
        )
        .unwrap();
        fs::write(
            td.join("kernels.metal"),
            "kernel void k_my_attn() {\n    float x = dot(a, b);\n}\n",
        )
        .unwrap();
        fs::write(td.join("bank.rs"), "fn dot() {}\n").unwrap();

        let mut g = OntologyGraph::default();
        dispatch(&mut g, &["init".into(), td.to_string_lossy().to_string()]).unwrap();
        // 1. Rust pso("k_my_attn") -> .metal kernel dispatch edge exists
        assert!(g.edges.iter().any(|e| e.src == "sym:engine::run_step" && e.dst == "sym:kernels::k_my_attn" && e.note == "gpu_dispatch"));
        // 2. Commented call `// comment mentions fake_kernel(123)` must NOT produce a call edge
        assert!(!g.edges.iter().any(|e| e.src == "sym:engine::run_step" && e.dst == "sym:engine::fake_kernel"));
        // 3. Metal intrinsic `dot(...)` must NOT link to Rust `bank::dot`
        assert!(!g.edges.iter().any(|e| e.src == "sym:kernels::k_my_attn" && e.dst == "sym:bank::dot"));
        // 4. Quoted `->` inside `note` value must parse as a node, NOT an edge
        dispatch(&mut g, &["note".into(), "@cw = fact(\"cycles c->9->e->8->c\")\n@h1 = assumption(\"portal guess\")\n@cw -contradicts-> @h1".into()]).unwrap();
        assert_eq!(g.nodes["cw"].kind, "fact");
        assert_eq!(g.nodes["cw"].value, "cycles c->9->e->8->c");
        // 5. P0-03: Unchecked `fact -contradicts-> assumption` MUST NOT erase ungrounded_assumption taint!
        let r = compute_receipt(&g, None);
        assert_eq!(r.verdict, "TAINTED", "expected TAINTED for ungrounded assumption, got {:?}", r.verdict);
        assert!(r.taints.iter().any(|t| t == "ungrounded_assumption:h1"));

        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn v0111_under_the_hood_sync_taint_and_gpu_dispatch_meta() {
        let td = std::env::temp_dir().join("onto_oracle_test_v0111");
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(&td).unwrap();
        fs::write(
            td.join("engine.rs"),
            "fn run_step() {\n    self.go(e, C_ATTN, \"k_fast_attn\", &a, (nsp, NKV, 1), 128);\n}\n",
        ).unwrap();
        fs::write(td.join("kernels.metal"), "kernel void k_fast_attn() {}\n").unwrap();
        fs::write(
            td.join("wal.py"),
            "import threading\nl1 = threading.Lock()\nl2 = threading.Lock()\ndef flush():\n    with l1:\n        with l2:\n            pass\n",
        ).unwrap();

        let mut g = OntologyGraph::default();
        dispatch(&mut g, &["init".into(), td.to_string_lossy().to_string()]).unwrap();
        // 1. GPU dispatch edge automatically carries grid & tg metadata under the hood
        let ge = g.edges.iter().find(|e| e.src == "sym:engine::run_step" && e.dst == "sym:kernels::k_fast_attn").expect("gpu edge");
        assert!(ge.note.contains("grid=(nsp, NKV, 1)") && ge.note.contains("tg=128"), "got note={}", ge.note);

        // 2. Dropping locks in wal.py triggers sync_topology_drift_unproved TAINT until a sync/concurrency proof passes
        fs::write(td.join("wal.py"), "def flush():\n    return None\n").unwrap();
        dispatch(&mut g, &["note".into(), "@e1 = edit(\"simplify flush\", wal.py:L1)".into()]).unwrap();
        dispatch(&mut g, &["check".into(), "--cmd".into(), "echo unit_ok".into()]).unwrap();
        let r1 = compute_receipt(&g, None);
        assert_eq!(r1.verdict, "TAINTED");
        assert!(r1.taints.iter().any(|t| t.starts_with("sync_topology_drift_unproved:")), "taints={:?}", r1.taints);

        // 3. P0-05: A lexical keyword check (`--id lock_concurrency_stress --cmd "echo ok"`) MUST NOT suppress sync drift!
        dispatch(&mut g, &["check".into(), "--id".into(), "lock_concurrency_stress".into(), "--cmd".into(), "echo ok".into()]).unwrap();
        let r2 = compute_receipt(&g, None);
        assert_eq!(r2.verdict, "TAINTED", "echo ok keyword match must NEVER clear sync drift");
        assert!(r2.taints.iter().any(|t| t.starts_with("sync_topology_drift_unproved:")), "taints={:?}", r2.taints);

        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn v0114_self_proof_init_root_status_assumptions_and_lock() {
        let td = std::env::temp_dir().join("onto_oracle_test_v0114");
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(&td).unwrap();
        fs::write(td.join("app.py"), "def run(x):\n    return x + 1\n").unwrap();

        // 1. init --root <dir> must work identically to init <dir>
        let mut g = OntologyGraph::default();
        dispatch(&mut g, &["init".into(), "--root".into(), td.to_string_lossy().to_string()]).unwrap();
        assert_eq!(g.anchors.len(), 1, "init --root must ingest repo files");

        // 2. ask status must auto-run live receipt check (no silent ALL_CLEAR when tainted)
        dispatch(&mut g, &["note".into(), "@a1 = assumption(\"unproven guess\", app.py:L1)".into()]).unwrap();
        dispatch(&mut g, &["ask".into(), "status".into()]).unwrap();
        let rec_open = compute_receipt(&g, None);
        assert_eq!(rec_open.verdict, "TAINTED", "open assumption must keep verdict TAINTED");

        // 3. ask assumptions must run cleanly without error and classify open/refuted/proved items
        dispatch(&mut g, &["ask".into(), "assumptions".into()]).unwrap();
        dispatch(&mut g, &["check".into(), "--refute".into(), "@a1".into(), "--cmd".into(), "echo refuted".into()]).unwrap();
        assert_eq!(g.nodes["a1"].status, "REFUTED");
        dispatch(&mut g, &["ask".into(), "assumptions".into()]).unwrap();

        // 4. VaultLock acquires OS flock cleanly even if lock file already holds a stale PID, and releases on Drop
        let state_f = td.join("test.onto");
        let lock_f = td.join("test.onto.lock");
        fs::write(&lock_f, "99999999\n").unwrap(); // stale PID content with no active flock
        {
            let _lk = crate::store::VaultLock::acquire_with_timeout(&state_f, Duration::from_millis(50)).unwrap();
            let txt = fs::read_to_string(&lock_f).unwrap();
            assert_eq!(txt.trim(), std::process::id().to_string());
        }
        assert!(
            crate::store::VaultLock::acquire_with_timeout(&state_f, Duration::from_millis(50)).is_ok(),
            "VaultLock must release OS flock on Drop"
        );

        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn v0115_plan_lock_hotspot_and_diff_surface() {
        let td = std::env::temp_dir().join("onto_oracle_test_v0115");
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(&td).unwrap();
        fs::write(
            td.join("writer.py"),
            "import threading\nclass W:\n    def __init__(self):\n        self.a = threading.Lock()\n        self.b = threading.Lock()\n        self.c = threading.Condition()\n",
        ).unwrap();
        fs::write(
            td.join("engine.py"),
            "import writer\ndef run():\n    return 1\n",
        ).unwrap();

        let mut g = OntologyGraph::default();
        dispatch(&mut g, &["init".into(), "--root".into(), td.to_string_lossy().to_string()]).unwrap();
        // Annotate only engine.py; writer.py has 3 sync sites and MUST auto-surface in `ask plan`
        dispatch(&mut g, &["note".into(), "@inv1 = invariant(\"engine ordering\", engine.py:L2)".into()]).unwrap();
        dispatch(&mut g, &["ask".into(), "plan".into(), "--json".into()]).unwrap();
        dispatch(&mut g, &["ask".into(), "diff".into()]).unwrap();
        let sync_n = g.nodes.values().filter(|n| n.kind == "sync_site" && n.anchor.starts_with("writer.py")).count();
        assert!(sync_n >= 3, "writer.py must have >=3 sync sites, got {sync_n}");

        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn v0116_plan_topological_waves_and_depends_on() {
        let td = std::env::temp_dir().join("onto_oracle_test_v0116");
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(&td).unwrap();
        fs::write(td.join("base.py"), "def base_fn():\n    return 1\n").unwrap();
        fs::write(td.join("top.py"), "def top_fn():\n    return 2\n").unwrap();

        let mut g = OntologyGraph::default();
        dispatch(&mut g, &["init".into(), "--root".into(), td.to_string_lossy().to_string()]).unwrap();
        dispatch(
            &mut g,
            &[
                "note".into(),
                "@p_base = plan(\"base contract\", base.py:L1)\n@p_top = plan(\"top contract\", top.py:L1)\n@p_top -depends_on-> @p_base".into(),
            ],
        ).unwrap();
        // Verify explicit depends_on edge is preserved and ask plan --json executes cleanly.
        assert!(g.edges.iter().any(|e| e.src == "p_top" && e.rel == "depends_on" && e.dst == "p_base"));
        dispatch(&mut g, &["ask".into(), "plan".into(), "--json".into()]).unwrap();
        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn v0117_p0_honesty_lattice_and_three_blind_spots() {
        // 1. Empty vault MUST NEVER be UNTAINTED (P0-02 vacuous green guard)
        let empty = OntologyGraph::default();
        let r_empty = compute_receipt(&empty, None);
        assert_eq!(r_empty.verdict, "UNKNOWN");
        assert!(r_empty.unknowns.iter().any(|u| u == "empty_spec_inventory"));

        // 2. All 3 live blind-spot fixtures (SPEC_OMISSION, DYNAMIC_ORDERING, SEMANTIC_INCOMPLETENESS)
        //    with passing dynamic local tests MUST emit UNKNOWN (NEVER UNTAINTED!)
        let fixtures = [
            ("spec_omission", "lib.py", "def ring_push(buf, cap, idx, val):\n    return idx % cap\n", "@inv1 = invariant(\"ring_push wraps mod cap\", lib.py:L1)"),
            ("dynamic_ordering", "cache.py", "class Counter:\n    def inc(self):\n        self.val += 1\n", "@inv1 = invariant(\"Counter.inc increments\", cache.py:L2)"),
            ("semantic_incompleteness", "store.py", "class RetainStore:\n    def compact(self, seqs):\n        return seqs\n", "@inv1 = invariant(\"compact retains above floor\", store.py:L2)"),
        ];
        for (name, fname, code, dsl) in fixtures {
            let td = std::env::temp_dir().join(format!("onto_oracle_test_v0117_{name}"));
            let _ = fs::remove_dir_all(&td);
            fs::create_dir_all(&td).unwrap();
            fs::write(td.join(fname), code).unwrap();
            let mut g = OntologyGraph::default();
            dispatch(&mut g, &["init".into(), "--root".into(), td.to_string_lossy().to_string()]).unwrap();
            dispatch(&mut g, &["note".into(), dsl.into()]).unwrap();
            // Both unscoped and scoped dynamic checks must remain UNKNOWN, never UNTAINTED.
            dispatch(&mut g, &["check".into(), "--cmd".into(), "echo local_ok".into()]).unwrap();
            let r_unscoped = compute_receipt(&g, None);
            assert_eq!(r_unscoped.verdict, "UNKNOWN", "{name} unscoped must be UNKNOWN");
            assert!(r_unscoped.taints.is_empty());
            assert!(!r_unscoped.unknowns.is_empty());

            dispatch(&mut g, &["check".into(), "--nodes".into(), "inv1".into(), "--cmd".into(), "echo local_ok".into()]).unwrap();
            let r_scoped = compute_receipt(&g, None);
            assert_eq!(r_scoped.verdict, "UNKNOWN", "{name} scoped dynamic check must be UNKNOWN");
            assert!(r_scoped.unknowns.iter().any(|u| u == "dynamic_command_only:invariant:inv1"));
            let _ = fs::remove_dir_all(&td);
        }
    }

    #[test]
    fn v0119_dx_symbol_anchor_json_receipt_and_draft_scaffold() {
        let td = std::env::temp_dir().join("onto_oracle_test_v0119_dx");
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(&td).unwrap();
        fs::write(
            td.join("ring.py"),
            "def ring_push(buf, cap=0, idx=0, val=None):\n    return idx % cap\n",
        )
        .unwrap();
        let mut g = OntologyGraph::default();
        dispatch(&mut g, &["init".into(), "--root".into(), td.to_string_lossy().to_string()]).unwrap();

        // 1. Symbol-name anchor (`ring.py::ring_push`) resolves directly to `ring.py:L1` and emits `ANCHORED_LINE` (never misleading `VERIFIED`).
        dispatch(
            &mut g,
            &["note".into(), "@inv_ring = inv(\"cap must be > 0\", ring.py::ring_push)".into()],
        )
        .unwrap();
        assert_eq!(g.nodes["inv_ring"].anchor, "ring.py:L1");
        assert_eq!(g.nodes["inv_ring"].status, "ANCHORED_LINE");
        assert!(!g.nodes["inv_ring"].hash.is_empty());

        // 2. Structured JSON receipt (P0-14 / P1-A) emits separate `anchor_status` and `evidence_status`.
        let r = compute_receipt(&g, None);
        let js = format_receipt_json(&g, &r, 0, 0);
        assert!(js.starts_with("{\"schema_version\":1,\"oracle_version\":\"0.12.2\","), "got: {js}");
        assert!(js.contains("\"verdict\":\"UNKNOWN\""), "got: {js}");
        assert!(js.contains("\"anchor_status\":\"ANCHORED_LINE\""), "got: {js}");
        assert!(js.contains("\"evidence_status\":\"UNVERIFIED\""), "got: {js}");
        assert!(js.contains("unverified_obligation:invariant:inv_ring"), "got: {js}");
        assert!(js.contains("\"id\":\"inv_ring\""), "got: {js}");

        // 3. P0-C: Even when every obligation is `CERTIFIED`, an unscoped passing `check --cmd` yields `UNKNOWN`,
        //    and an unscoped failing `check --cmd` yields `TAINTED` (stored as a `proof:*` record, never a lemma).
        g.nodes.get_mut("inv_ring").unwrap().status = "CERTIFIED".into();
        dispatch(&mut g, &["check".into(), "--cmd".into(), "echo ok".into(), "--json".into()]).unwrap();
        assert_eq!(compute_receipt(&g, None).verdict, "UNKNOWN");
        dispatch(&mut g, &["check".into(), "--cmd".into(), "exit 1".into(), "--json".into()]).unwrap();
        assert_eq!(compute_receipt(&g, None).verdict, "TAINTED");

        // 4. P1-D: Calendar saturates full date at i32::MAX/MIN instead of wrapping Dec 31 -> Jan 1.
        let max_d = crate::calendar::Date { y: i32::MAX, m: 12, d: 31 };
        assert_eq!(max_d.add_days(1), max_d);
        assert_eq!(max_d.add_months(1), max_d);
        let min_d = crate::calendar::Date { y: i32::MIN, m: 1, d: 1 };
        assert_eq!(min_d.add_days(-1), min_d);
        assert_eq!(min_d.add_months(-1), min_d);

        // 5. `ask draft ring.py`, `ask status --json`, and `check --json` all execute cleanly.
        dispatch(&mut g, &["ask".into(), "draft".into(), "ring.py".into()]).unwrap();
        dispatch(&mut g, &["ask".into(), "status".into(), "--json".into()]).unwrap();
        dispatch(&mut g, &["check".into(), "--json".into()]).unwrap();

        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn v013_astra_oracle_friction_closures() {
        // 1. C++ call-site misclassification fix + [FIELD_PROVENANCE] card on struct & field queries.
        let mut cpp_src = crate::MemorySourceView::new("mem://cpp_prov");
        cpp_src.insert(
            "include/snapshot_context.h",
            "namespace mvcc {\nstruct SnapshotContext {\n  std::vector<uint64_t> snapshot_boundaries;\n  uint64_t published_frontier = 0;\n};\nclass SnapshotContextBuilder {\npublic:\n  static SnapshotContext Build(uint64_t last_sequence, uint64_t last_published);\n};\n}\n",
        );
        cpp_src.insert(
            "src/snapshot_context.cc",
            "#include \"snapshot_context.h\"\nnamespace mvcc {\nSnapshotContext SnapshotContextBuilder::Build(uint64_t last_sequence, uint64_t last_published) {\n  (void)last_sequence;\n  SnapshotContext context;\n  context.published_frontier = last_published;\n  return context;\n}\n}\n",
        );
        cpp_src.insert(
            "src/flush_builder.cc",
            "#include \"snapshot_context.h\"\nvoid Flush(const mvcc::SnapshotContext& ctx) {\n  if (ctx.published_frontier == 0) {\n    return;\n  }\n}\n",
        );
        cpp_src.insert(
            "tests/regression_test.cc",
            "#include \"snapshot_context.h\"\nvoid TestZero() {\n  const auto context = mvcc::SnapshotContextBuilder::Build(\n      0, 0);\n  Require(context.published_frontier == 0);\n}\n",
        );
        let mut g_cpp = OntologyGraph::default();
        ingest_code_from_source(&mut g_cpp, &cpp_src, true).unwrap();
        // Regression check: tests/regression_test.cc call site must NOT be indexed as a Build definition!
        assert!(
            !g_cpp.nodes.keys().any(|k| k.contains("regression_test") && k.contains("Build")),
            "call site misclassified as definition: {:?}",
            g_cpp.nodes.keys().filter(|k| k.contains("regression_test")).collect::<Vec<_>>()
        );
        let pkt = format_worker_packet_with_source(&g_cpp, "SnapshotContext", 600, Some(&cpp_src));
        assert!(pkt.contains("[FIELD_PROVENANCE]"), "missing provenance card:\n{pkt}");
        assert!(pkt.contains("DECL    include/snapshot_context.h:L4"), "missing default decl:\n{pkt}");
        assert!(pkt.contains("WRITE   src/snapshot_context.cc:L6"), "missing writer:\n{pkt}");
        assert!(pkt.contains("DISCARD src/snapshot_context.cc:L4"), "missing discarded param:\n{pkt}");
        assert!(pkt.contains("GUARD   src/flush_builder.cc:L3"), "missing flush guard:\n{pkt}");
        assert!(pkt.contains("TEST    tests/regression_test.cc:L5"), "missing test assert:\n{pkt}");

        // 2. Go package-level var/const indexing + cross-file reference edges + proposed new-file wiring closure.
        let mut go_src = crate::MemorySourceView::new("mem://go_prov");
        go_src.insert(
            "popular_actions.go",
            "package actionlint\n\nvar PopularActions = map[string]int{\n\t\"a\": 1,\n}\n",
        );
        go_src.insert(
            "linter.go",
            "package actionlint\n\nfunc NewLinter() {\n\tNewRuleAction()\n\tNewRuleCron()\n}\n",
        );
        go_src.insert(
            "rule_action.go",
            "package actionlint\n\nfunc NewRuleAction() int {\n\treturn PopularActions[\"a\"]\n}\n",
        );
        go_src.insert(
            "rule_cron.go",
            "package actionlint\n\nfunc NewRuleCron() int {\n\treturn 1\n}\n",
        );
        go_src.insert(
            "rule_action_test.go",
            "package actionlint\n\nfunc TestRuleAction() {\n\t_ = NewRuleAction()\n}\n",
        );
        let mut g_go = OntologyGraph::default();
        ingest_code_from_source(&mut g_go, &go_src, true).unwrap();
        assert!(
            g_go.nodes.contains_key("sym:popular_actions::PopularActions"),
            "Go package var not indexed"
        );
        assert!(
            g_go.edges
                .iter()
                .any(|e| e.rel == "references" && e.dst == "sym:popular_actions::PopularActions"),
            "missing Go package var reference edge"
        );
        let cut_txt = format_boundary_cut(&g_go, &["linter.go".into(), "rule_action_pinning.go".into()]);
        assert!(cut_txt.contains("PROPOSED_NEW_FILE rule_action_pinning.go"), "missing new-file hint:\n{cut_txt}");
        assert!(cut_txt.contains("wiring_hubs=[\"linter.go(2)\"]"), "utility callee leaked into wiring_hubs:\n{cut_txt}");
        assert!(cut_txt.contains("rule_action_test.go"), "missing test analog:\n{cut_txt}");

        // 3. Astra P1 regressions: UTF-8 safety, C++ template return types, direct-field DECL vs WRITE, .erase(), Go var(...) blocks.
        assert!(!contains_whole_ident("café_foo", "foo"));
        assert!(contains_whole_ident("café foo", "foo"));
        assert!(!line_writes_field("café_foo = 1", "foo"));
        assert!(line_writes_field("ctx.snapshot_boundaries.erase(it);", "snapshot_boundaries"));
        assert_eq!(
            extract_symbol("cc", "std::pair<int, int> GetPair(int a) {"),
            Some(("GetPair".into(), true))
        );
        assert_eq!(
            extract_symbol("cc", "std::vector<std::vector<int>> BuildMatrix() {"),
            Some(("BuildMatrix".into(), true))
        );
        let direct_pkt = format_worker_packet_with_source(&g_cpp, "published_frontier", 600, Some(&cpp_src));
        assert!(direct_pkt.contains("DECL    include/snapshot_context.h:L4"), "direct field decl mislabeled:\n{direct_pkt}");
        assert!(direct_pkt.contains("WRITE   src/snapshot_context.cc:L6"), "direct field write missing:\n{direct_pkt}");

        // 4. Astra v2 P1 regressions: Go grouped var(...) first entry + function-scoped local shadowing.
        let mut go_blk = crate::MemorySourceView::new("mem://go_blk");
        go_blk.insert(
            "globals.go",
            "package p\n\nvar (\n\tFirstGlobal = 1\n\tSecondGlobal = 2\n)\n",
        );
        go_blk.insert(
            "shadow.go",
            "package p\n\nfunc UsesShadow() int {\n\tFirstGlobal := 42\n\treturn FirstGlobal\n}\nfunc UsesReal() int {\n\treturn SecondGlobal\n}\n",
        );
        let mut g_blk = OntologyGraph::default();
        ingest_code_from_source(&mut g_blk, &go_blk, true).unwrap();
        assert!(g_blk.nodes.contains_key("sym:globals::FirstGlobal"), "first var in var(...) skipped");
        assert!(g_blk.nodes.contains_key("sym:globals::SecondGlobal"), "second var in var(...) skipped");
        assert!(
            !g_blk.edges.iter().any(|e| e.src == "sym:shadow::UsesShadow" && e.dst == "sym:globals::FirstGlobal"),
            "shadowed local created false package reference"
        );
        assert!(
            g_blk.edges.iter().any(|e| e.src == "sym:shadow::UsesReal" && e.dst == "sym:globals::SecondGlobal"),
            "real package global reference missing"
        );

        // 5. Builder Handoff mode (`ask plan --output builder --slice ...`) combines scoped plan + KV mount digests + L2 handles.
        let mut g_h = OntologyGraph::default();
        ingest_code_from_source(&mut g_h, &cpp_src, true).unwrap();
        dispatch_with_source(&mut g_h, &["note".into(), "@inv_1 = invariant(\"neutral default compacts\", include/snapshot_context.h:L1)\n@p_1 = plan(\"update flush guard\", src/flush_builder.cc:L1)\n@p_1 -satisfies-> @inv_1".into()], Some(&cpp_src), true).unwrap();
        let (_, cur_h) = compute_target_hash_with_source(&g_h, "src/flush_builder.cc", Some(&cpp_src)).unwrap();
        g_h.meta.insert("kv:src/flush_builder.cc".into(), format!("/kv/flush.slab|{cur_h}|320"));
        g_h.meta.insert("l2:flush_builder".into(), "dead_end:tried_zero_guard".into());
        let (slices, _, _) = compute_plan_slices_with_source(&g_h, Some(&cpp_src));
        let hj = format_builder_handoff_json(&g_h, &slices, Some("flush_builder"), Some(&cpp_src));
        assert!(hj.contains("\"mode\":\"builder_handoff\""), "missing mode:\n{hj}");
        assert!(hj.contains("\"kv_status\":\"FRESH_KV\""), "missing FRESH_KV:\n{hj}");
        assert!(hj.contains("\"kv_tokens\":320"), "missing kv_tokens:\n{hj}");
        assert!(hj.contains("dead_end:tried_zero_guard"), "missing l2_handle:\n{hj}");

        // 6. Case-insensitive unique symbol anchor fallback (catches Drizzle SQLiteSelectQueryBuilderBase vs SqliteSelectQueryBuilderBase).
        let mut ts_src = crate::MemorySourceView::new("mem://ts_ci");
        ts_src.insert("select.ts", "export class SQLiteSelectQueryBuilderBase {\n  limit() {}\n}\n");
        let mut g_ts = OntologyGraph::default();
        ingest_code_from_source(&mut g_ts, &ts_src, true).unwrap();
        assert_eq!(
            resolve_symbol_anchor(&g_ts, "select.ts::SqliteSelectQueryBuilderBase"),
            Some("select.ts:L1".into())
        );

        // 7. Builder handoff emits explicit `create` grants + exact `l2:` scoping (no substring leakage).
        g_h.meta.insert("create:src/new_witness.cc".into(), "src/flush_builder.cc".into());
        g_h.meta.insert("l2:other_flush_builder".into(), "should_not_leak".into());
        let (slices2, _, _) = compute_plan_slices_with_source(&g_h, Some(&cpp_src));
        let hj2 = format_builder_handoff_json(&g_h, &slices2, Some("flush_builder"), Some(&cpp_src));
        assert!(hj2.contains("\"create\":[\"src/new_witness.cc\"]"), "missing create grant:\n{hj2}");
        assert!(hj2.contains("\"access\":\"create\""), "missing create kv_mount:\n{hj2}");
        assert!(!hj2.contains("should_not_leak"), "substring l2 leakage:\n{hj2}");

        // 8. Receipt JSON explicitly exposes `unaccounted_files` (negative-control test for unauthorized edits).
        let rr_neg = ReceiptReport {
            receipt_hash: "rcpt_neg".into(),
            verdict: "TAINTED".into(),
            spec_lines: Vec::new(),
            proof_lines: Vec::new(),
            trust_items: Vec::new(),
            unaccounted: vec!["src/unauthorized.cc".into()],
            taints: vec!["unaccounted_touched_paths:1".into()],
            unknowns: Vec::new(),
        };
        let rj_neg = format_receipt_json(&g_h, &rr_neg, 0, 0);
        assert!(
            rj_neg.contains("\"unaccounted_files\":[\"src/unauthorized.cc\"]"),
            "receipt JSON missing unaccounted_files:\n{rj_neg}"
        );
        assert!(rj_neg.contains("\"tainted\":true"), "receipt JSON should be tainted:\n{rj_neg}");
    }

    #[test]
    fn stateful_ontology_graph_property_fuzzer_invariants() {
        // Zero-dep deterministic xorshift64 state-machine property test hammering OntologyGraph
        // across 150 transitions and checking Honesty Lattice, DAG acyclicity, atomic rollback,
        // and store save/load round-trip invariants at every step.
        let mut seed: u64 = 0x5eed_cafe_1234_5678;
        let mut next_u64 = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let files = ["src/a.py", "src/b.py", "src/c.py"];
        let mut src = crate::MemorySourceView::new("mem://fuzz_repo");
        src.insert("src/a.py", "def fa(x):\n    return x + 1\n");
        src.insert("src/b.py", "from a import fa\ndef fb(x):\n    return fa(x) * 2\n");
        src.insert("src/c.py", "def fc(x):\n    return x - 1\n");

        let mut g = OntologyGraph::default();
        ingest_code_from_source(&mut g, &src, true).unwrap();
        let td = std::env::temp_dir().join(format!("onto_fuzz_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&td);
        std::fs::create_dir_all(&td).unwrap();
        let store_path = td.join("graph.onto");

        let mut seq = 0usize;
        for step in 0..150usize {
            let op = (next_u64() % 7) as usize;
            let f = files[(next_u64() as usize) % files.len()];
            match op {
                0 => {
                    // Add valid grounded plan node
                    seq += 1;
                    let dsl = format!("@p_{seq} = plan(\"edit {f} step {step}\", {f}:L1)");
                    let _ = dispatch_with_source(&mut g, &["note".into(), dsl], Some(&src), true);
                }
                1 => {
                    // Add bug or assumption node
                    seq += 1;
                    let kind = if step % 2 == 0 { "bug" } else { "assumption" };
                    let dsl = format!("@w_{seq} = {kind}(\"issue {step}\", {f}:L2)");
                    let _ = dispatch_with_source(&mut g, &["note".into(), dsl], Some(&src), true);
                }
                2 => {
                    // Add random depends_on edge between two existing plan nodes (may form cycle!)
                    let plans: Vec<String> = g
                        .nodes
                        .values()
                        .filter(|n| n.kind == "plan")
                        .map(|n| n.id.clone())
                        .collect();
                    if plans.len() >= 2 {
                        let a = &plans[(next_u64() as usize) % plans.len()];
                        let b = &plans[(next_u64() as usize) % plans.len()];
                        if a != b {
                            let dsl = format!("@{a} -depends_on-> @{b}");
                            let _ = dispatch_with_source(&mut g, &["note".into(), dsl], Some(&src), true);
                        }
                    }
                }
                3 => {
                    // Atomic rollback invariant: syntax/parse error mid-block must NEVER leak earlier lines
                    let before_n = g.nodes.len();
                    let before_e = g.edges.len();
                    let bad = format!("@ok_{step} = plan(\"partial\", {f}:L1)\n@bad_{step} = plan(\"unclosed");
                    let res = dispatch_with_source(&mut g, &["note".into(), bad], Some(&src), true);
                    assert!(res.is_err(), "step {step}: malformed DSL must fail atomically");
                    assert_eq!(g.nodes.len(), before_n, "step {step}: failed note leaked node");
                    assert_eq!(g.edges.len(), before_e, "step {step}: failed note leaked edge");
                }
                4 => {
                    // Mutate source file and re-ingest (relocate / stale check)
                    let body = format!("# v{step}\ndef f_{step}(x):\n    return x + {step}\n");
                    src.insert(f, &body);
                    let _ = ingest_code_from_source(&mut g, &src, true);
                }
                5 => {
                    // Remove a random working node if any exist
                    let work: Vec<String> = g
                        .nodes
                        .values()
                        .filter(|n| matches!(n.kind.as_str(), "plan" | "bug" | "assumption"))
                        .map(|n| n.id.clone())
                        .collect();
                    if !work.is_empty() {
                        let victim = &work[(next_u64() as usize) % work.len()];
                        let _ = dispatch_with_source(&mut g, &["note".into(), "rm".into(), victim.clone()], Some(&src), true);
                    }
                }
                _ => {
                    // Store save/load round-trip invariant
                    g.save(&store_path).unwrap();
                    let reloaded = OntologyGraph::load_strict(&store_path).unwrap();
                    assert_eq!(reloaded.nodes.len(), g.nodes.len(), "step {step}: node count drift after reload");
                    assert_eq!(reloaded.edges.len(), g.edges.len(), "step {step}: edge count drift after reload");
                    for (id, n) in &g.nodes {
                        let rn = reloaded.nodes.get(id).expect("reloaded node missing");
                        assert_eq!(rn.status, n.status, "step {step}: status drift on {id}");
                        assert_eq!(rn.anchor, n.anchor, "step {step}: anchor drift on {id}");
                    }
                }
            }

            // Invariant A: DAG acyclicity for every non-cycle-broken slice set
            let (slices, _, _) = compute_plan_slices_with_source(&g, Some(&src));
            if slices.iter().all(|s| !s.cycle_broken) {
                let wave_of: HashMap<&str, usize> = slices.iter().map(|s| (s.name.as_str(), s.wave)).collect();
                for s in &slices {
                    for dep in &s.depends_on {
                        if let Some(&dw) = wave_of.get(dep.as_str()) {
                            assert!(
                                dw < s.wave,
                                "step {step}: non-cyclic slice {} (wave {}) depends on {} (wave {})",
                                s.name, s.wave, dep, dw
                            );
                        }
                    }
                }
            }

            // Invariant B: Honesty Lattice — open bug / assumption / stale working node can NEVER be UNTAINTED
            let has_open_defect = g.nodes.values().any(|n| {
                !is_raw_code_node(n)
                    && n.kind != "proof"
                    && (n.kind == "bug"
                        || (n.kind == "assumption"
                            && !matches!(n.status.as_str(), "CERTIFIED" | "REFUTED" | "DISPROVED" | "WAIVED"))
                        || matches!(n.status.as_str(), "STALE" | "STALE_PROOF" | "AMBIGUOUS_RELOC" | "UNVERIFIED"))
            });
            let rr = compute_receipt_with_source(&g, None, Some(&src));
            if has_open_defect {
                assert_ne!(
                    rr.verdict, "UNTAINTED",
                    "step {step}: honesty lattice violated — UNTAINTED with open defect/assumption/stale node!"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&td);
    }

    #[test]
    fn memory_outline_extracts_chronological_head_and_tail_of_user_opening() {
        let td = std::env::temp_dir().join(format!("onto_outline_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&td);
        let slabs = td.join("slabs");
        std::fs::create_dir_all(&slabs).unwrap();
        let long_u1 = "I'm looking for some new breakfast recipes because I'm bored with oatmeal and eggs and pancakes every single morning during the busy workweek. By the way, I recently got a fancy espresso machine from my sister!";
        let slab = format!(
            "=== s02 (2023-05-30T03:52) ===\n[2023/05/30 (Tue) 03:52] user: {long_u1}\nassistant: Try espresso granola!\n\n\
             === s01 (2023-05-22T04:35) ===\n[2023/05/22 (Mon) 04:35] user: I'm thinking of selling my old 5-piece Pearl Export drum set.\nassistant: Check Reverb!\n"
        );
        std::fs::write(slabs.join("haystack_p1.txt"), slab).unwrap();
        let mut g = OntologyGraph::default();
        ingest_bank_to_string(&mut g, &td).unwrap();
        let bview = crate::BankSourceView::new(&td, &g).unwrap();
        let out = outline_memory_with_source(&g, Some(&bview), 80, 140).unwrap();
        assert!(out.contains("OUTLINE (2/2 episodes):"), "bad header:\n{out}");
        let pos_s01 = out.find("[s01 | 2023-05-22]").expect("missing s01");
        let pos_s02 = out.find("[s02 | 2023-05-30]").expect("missing s02");
        assert!(pos_s01 < pos_s02, "outline must be chronological:\n{out}");
        assert!(out.contains("Pearl Export drum set"), "missing s01 topic:\n{out}");
        assert!(out.contains("breakfast recipes"), "missing s02 head:\n{out}");
        assert!(out.contains("espresso machine"), "missing s02 trailing disclosure:\n{out}");
        let _ = std::fs::remove_dir_all(&td);
    }

    #[test]
    fn swarm_memory_bus_and_sheriff_obligation_carry_roundtrip() {
        let td = std::env::temp_dir().join(format!("onto_swarm_bus_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&td);
        std::fs::create_dir_all(td.join("src")).unwrap();
        std::fs::create_dir_all(td.join("tests")).unwrap();
        std::fs::write(td.join("src/flush.cc"), "void flush() {\n  int frontier = 0;\n}\n").unwrap();
        std::fs::write(td.join("tests/test.cc"), "int main() { return 0; }\n").unwrap();
        let src = crate::FsSourceView::new(&td);
        let mut g = OntologyGraph::default();
        ingest_code_from_source(&mut g, &src, true).unwrap();

        // 1. Record Architect plan + Cold Sheriff obligation + Builder L2 dead-end episode via 4-verb DSL
        let dsl = r#"
@p_flush = plan("Fix MVCC compaction frontier", src/flush.cc:1)
@ob_c09 = obligation("Preserve nonzero frontier snapshot visibility after compaction", src/flush.cc:2)
@ep_sheriff_r1 = episode("sheriff|REJECT|src/flush.cc|Missing nonzero-frontier guard|Counterexample: snapshot seq=10 with frontier=5 drops key on flush.")
@ep_b1_deadend = episode("builder|DEAD_END|p_flush|Tried keeping all versions|Failed storage budget test: 720 > 16 entries.")
"#;
        cmd_dsl_with_source(&mut g, dsl, Some(&src), true).unwrap();

        // 2. Honesty Lattice: OPEN Sheriff obligation MUST taint receipt!
        let r_open = compute_receipt_with_source(&g, None, Some(&src));
        assert_eq!(r_open.verdict, "TAINTED", "OPEN sheriff obligation must taint receipt");
        assert!(
            r_open.taints.iter().any(|t| t == "open_sheriff_obligation:ob_c09"),
            "missing open_sheriff_obligation taint: {:?}",
            r_open.taints
        );

        // 3. 0-Context Swarm Outline / Show / Find work on code vaults!
        let outline = outline_swarm_memory(&g, 80, 200);
        assert!(outline.contains("[ep_sheriff_r1 | sheriff | REJECT | src/flush.cc] Missing nonzero-frontier guard"), "bad outline:\n{outline}");
        assert!(outline.contains("[ep_b1_deadend | builder | DEAD_END | p_flush] Tried keeping all versions"), "missing dead-end:\n{outline}");
        assert!(outline.contains("[@ob_c09 | OPEN | src/flush.cc:2]"), "missing obligation:\n{outline}");
        assert!(outline.contains("[l2:p_flush:ep_b1_deadend]"), "builder dead-end must auto-mirror l2 handle:\n{outline}");

        let shown = show_swarm_episode(&g, "ep_sheriff_r1", None).unwrap();
        assert!(shown.contains("snapshot seq=10 with frontier=5 drops key on flush."), "bad show:\n{shown}");

        let found = find_swarm_memory(&g, "720|frontier", false);
        assert!(found.contains("ep_sheriff_r1") && found.contains("ep_b1_deadend") && found.contains("ob_c09"), "bad find:\n{found}");

        // 4. Builder handoff JSON carries BOTH sheriff_obligations AND swarm_episodes TOC + l2_handles!
        let (slices, _, _) = compute_plan_slices_with_source(&g, Some(&src));
        let handoff = format_builder_handoff_json(&g, &slices, None, Some(&src));
        assert!(handoff.contains("\"sheriff_obligations\":["), "missing sheriff_obligations:\n{handoff}");
        assert!(handoff.contains("\"id\":\"ob_c09\""), "missing ob_c09 in handoff:\n{handoff}");
        assert!(handoff.contains("\"swarm_episodes\":["), "missing swarm_episodes:\n{handoff}");
        assert!(handoff.contains("\"ep_id\":\"ep_sheriff_r1\""), "missing ep_sheriff_r1 in handoff:\n{handoff}");
        assert!(handoff.contains("p_flush:ep_b1_deadend"), "missing mirrored l2 handle in handoff:\n{handoff}");

        // 5. Disposing Sheriff obligation via single-quoted DSL clears open_sheriff_obligation taint!
        cmd_dsl_with_source(
            &mut g,
            "dispose @ob_c09 COVERED_BY_WITNESS 'verified by test_nonzero_frontier'\n@ob_sq = obligation('Single quoted JSON-safe obligation')",
            Some(&src),
            true,
        )
        .unwrap();
        assert_eq!(g.nodes.get("ob_sq").map(|n| n.status.as_str()), Some("OPEN"));
        cmd_dsl_with_source(&mut g, "dispose @ob_sq RESOLVED 'closed cleanly'", Some(&src), true).unwrap();
        let r_disp = compute_receipt_with_source(&g, None, Some(&src));
        assert!(
            !r_disp.taints.iter().any(|t| t.contains("open_sheriff_obligation")),
            "disposed obligation should clear taint: {:?}",
            r_disp.taints
        );
        assert!(
            r_disp.unknowns.iter().any(|u| u == "disposed_sheriff_obligation:covered_by_witness:ob_c09"),
            "expected non-taint disposed unknown: {:?}",
            r_disp.unknowns
        );
        let _ = std::fs::remove_dir_all(&td);
    }

    #[test]
    fn cross_branch_witness_matrix_detects_complementary_and_dominating_branches() {
        let mut g = OntologyGraph::default();
        // MVCC B2/B3 complementary defect fixture:
        // B2 passes W1_repro (nonzero frontier) but fails W2_budget (720 > 16);
        // B3 passes W2_budget (8 <= 16) but fails W1_repro (key not found).
        let dsl = r#"
@ep_b2 = episode("builder|COMPLETED|b2|Fixed visibility by disabling drop|Retained all versions; passes repro.")
@ep_b3 = episode("builder|COMPLETED|b3|Kept compaction budget|Compacted to 8 entries but dropped frontier key.")
@w1 = witness("b2|W1_repro|PASS|post-flush visibility ok")
@w2 = witness("b2|W2_budget|FAIL|total_versions=720 > 16")
@w3 = witness("b3|W1_repro|FAIL|key not found on nonzero frontier")
@w4 = witness("b3|W2_budget|PASS|total_versions=8 <= 16")
"#;
        cmd_dsl(&mut g, dsl).unwrap();
        let pkt = format_branch_synthesis_packet(&g);
        assert!(pkt.contains("COMPLEMENTARY_SYNTHESIS_REQUIRED (union=2/2 > best_single=1/2)"), "bad pkt:\n{pkt}");
        assert!(pkt.contains("+ W1_repro: passed by [b2]"), "missing W1 owner:\n{pkt}");
        assert!(pkt.contains("+ W2_budget: passed by [b3]"), "missing W2 owner:\n{pkt}");
        assert!(pkt.contains("[ep_b2 | builder | COMPLETED | b2]"), "missing b2 episode ref:\n{pkt}");

        // Once fresh synthesis child `b4_synth` passes BOTH W1 and W2 -> DOMINATING_BRANCH!
        cmd_dsl(&mut g, "@w5 = witness(\"b4_synth|W1_repro|PASS|ok\")\n@w6 = witness(\"b4_synth|W2_budget|PASS|total_versions=8\")").unwrap();
        let dom = format_branch_synthesis_packet(&g);
        assert!(dom.contains("DOMINATING_BRANCH (b4_synth)"), "expected dominating branch:\n{dom}");
    }

    #[test]
    fn p0_honesty_lattice_dx1_ask_router_dx2_symbol_boundary_and_p1_fixes() {
        let td = std::env::temp_dir().join(format!("onto_p0_rsi_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&td);
        std::fs::create_dir_all(td.join("src")).unwrap();
        std::fs::write(
            td.join("src/coord.rs"),
            "pub struct ForkJoinCoordinator {\n    pub count: usize,\n}\nimpl ForkJoinCoordinator {\n    pub fn step(&mut self) { self.count += 1; }\n}\n",
        )
        .unwrap();
        let src = crate::FsSourceView::new(&td);
        let mut g = OntologyGraph::default();
        ingest_code_from_source(&mut g, &src, true).unwrap();

        // P0-1: textual `dispose` must NEVER manufacture CERTIFIED status.
        cmd_dsl_with_source(&mut g, "@ob_sec = obligation('Must verify nonce', src/coord.rs:1)", Some(&src), true).unwrap();
        let err = dispose_sheriff_obligation(&mut g, "ob_sec", "CERTIFIED", "trust me").unwrap_err();
        assert!(err.contains("Honesty Lattice"), "expected Honesty Lattice error, got: {err}");
        assert_eq!(g.nodes["ob_sec"].status, "OPEN");

        // P1-2: Receipt JSON `obligations` array must include `obligation` nodes.
        let r_before = compute_receipt_with_source(&g, None, Some(&src));
        let rjson = format_receipt_json(&g, &r_before, 0, 0);
        assert!(rjson.contains("\"id\":\"ob_sec\""), "Receipt JSON missing obligation:\n{rjson}");
        assert!(rjson.contains("\"kind\":\"obligation\""), "Receipt JSON missing kind=obligation:\n{rjson}");

        // P1-1: Recording an episode or witness must change receipt_hash.
        cmd_dsl_with_source(
            &mut g,
            "@ep_1 = episode('sheriff|REJECT|src/coord.rs|Check overflow|count += 1')\n@w_eq = witness('b2|W_eq|PASS|total_versions=8 <= 16')",
            Some(&src),
            true,
        )
        .unwrap();
        let r_after = compute_receipt_with_source(&g, None, Some(&src));
        assert_ne!(r_before.receipt_hash, r_after.receipt_hash, "Swarm Bus / witness changes must alter receipt_hash");

        // P1-6: Witness positional detail containing `=` must NOT be truncated!
        let wit_val = g.meta.get("wit:b2:W_eq").expect("missing witness entry");
        assert!(wit_val.contains("total_versions=8 <= 16"), "witness detail truncated around '=': {wit_val}");

        // DX-1: `dispatch_with_source` `ask outline|show|find|synthesis` must route properly (not text-search "outline"!).
        dispatch_with_source(&mut g, &["ask".into(), "outline".into()], Some(&src), true).unwrap();
        dispatch_with_source(&mut g, &["ask".into(), "show".into(), "ep_1".into()], Some(&src), true).unwrap();
        dispatch_with_source(&mut g, &["ask".into(), "find".into(), "overflow".into()], Some(&src), true).unwrap();
        dispatch_with_source(&mut g, &["ask".into(), "synthesis".into()], Some(&src), true).unwrap();
        assert!(g.searches.is_empty(), "ask outline/show/find/synthesis should not fall through to raw search");

        // DX-2: `ask boundaries ForkJoinCoordinator` must resolve symbol -> owning file `src/coord.rs`!
        let (rep, unmatched) = compute_boundary_cut_and_unmatched(&g, &["ForkJoinCoordinator".into()]);
        assert!(unmatched.is_empty(), "expected symbol to resolve cleanly, unmatched={unmatched:?}");
        assert!(rep.core_files.iter().any(|f| f == "src/coord.rs"), "expected src/coord.rs in core_files: {:?}", rep.core_files);

        let _ = std::fs::remove_dir_all(&td);
    }
}
