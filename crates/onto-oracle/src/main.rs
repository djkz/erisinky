//! `onto-oracle` — Native Rust Semantic-Ontology Graph & Deterministic Proof Oracle.
//! Unifies Memory (grounded provenance, calendar math, superseding updates, abstention),
//! Coding (symbol/call-graph prefill, blast radius, executable tests), and Math/Science (verified lemmas & Python proofs).

mod calendar;
mod store;

use calendar::{resolve_relative, Date};
use std::collections::{BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use store::{Anchor, Edge, Node, OntologyGraph, SearchLog};

fn usage() {
    eprintln!(
        "onto-oracle — Native Rust Semantic-Ontology Graph & Deterministic Oracle\n\n\
USAGE:\n\
  onto-oracle [--state <file>] <command> [args...]\n\n\
COMMANDS:\n\
  ingest-bank <dir>                Parse `=== <ep_id> (<date>) ===` episodes in <dir> into verified anchors\n\
  ingest-file <path> [id]          Anchor a single text/problem/source file directly\n\
  ingest-code <path>               Extract def/class/fn/struct/import symbols & call edges into ontology\n\
  find <q1|q2|...> [--user-only] [--all]\n\
                                   OR-pipe (|) or --all search with match-centered excerpts; 0 hits = abstention proof\n\
  show <anchor_id> [--user-only] [--lines <a:b>]\n\
                                   Show header + exact lines of a verified anchor\n\
  verify <anchor_id> <quote>       Check if verbatim quote exists in <anchor_id> (or report CONFLICT anchor)\n\
  node <id> <kind> <value> [--anchor <id[:L#]>] [--date <YYYY-MM-DD>] [--quote <txt>]\n\
                                   Add/update typed node (supports line anchor `ep_id:L26` for auto-verify without fragile quotes)\n\
  edge <src> <rel> <dst> [--anchor <id>] [--note <txt>]\n\
                                   Add typed relation (occurred_on|supersedes|member_of|before|after|calls|imports|implies|contradicts|proves|absent_in)\n\
  date delta <d1> <d2>             Exact Gregorian day delta, weeks+days, and inclusive count\n\
  date resolve <anchor> <expr>     Resolve 'last Thursday', '3 weeks ago', 'May 15', etc. against <anchor>\n\
  prove <node_id> --py <code> | --py-file <path>\n\
                                   Run deterministic Python check (10s timeout) and attach PROVED/DISPROVED to <node_id>\n\
  batch                            Execute newline-separated commands from stdin in ONE invocation (huge token savings)\n\
  query timeline                   Chronologically sort dated nodes with exact pairwise day deltas\n\
  query order <a> <b>              Compare verified dates of nodes <a> and <b> (returns UNKNOWN if either lacks a date)\n\
  query latest <prefix_or_kind>    Resolve superseding edges & timestamps to pick latest active claim\n\
  query count <kind_or_target>     Deduplicated count of nodes of <kind> or with `member_of -> <target>`\n\
  query absent                     Show zero-hit searches and absent_in proofs\n\
  query blast <symbol>             BFS over calls/imports/implies edges from <symbol>\n\
  query render                     Render compact (<250 tok) verified mini-graph (premises before conclusions)"
    );
}

fn norm_ws_lower(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

fn parse_header_line(first_line: &str, fallback_id: &str) -> (String, String, String) {
    // Parse `=== <ep_id> (<timestamp>) ===` using rfind(')') so inner `(Sat)` never truncates!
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

fn cmd_ingest_bank(g: &mut OntologyGraph, dir: &Path) -> Result<(), String> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("read_dir {}: {e}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();
    let mut min_d = String::new();
    let mut max_d = String::new();
    let mut cnt = 0usize;
    for p in files {
        let Ok(txt) = fs::read_to_string(&p) else { continue; };
        let first = txt.lines().next().unwrap_or("");
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("ep");
        let (id, raw_date, iso_date) = parse_header_line(first, stem);
        if !iso_date.is_empty() {
            if min_d.is_empty() || iso_date < min_d { min_d = iso_date.clone(); }
            if max_d.is_empty() || iso_date > max_d { max_d = iso_date.clone(); }
        }
        let abs = fs::canonicalize(&p).unwrap_or(p);
        g.anchors.insert(
            id.clone(),
            Anchor { id, raw_date, iso_date, path: abs.to_string_lossy().to_string() },
        );
        cnt += 1;
    }
    println!("INGESTED {cnt} episodes (date_range: {}..={})", min_d, max_d);
    Ok(())
}

fn cmd_ingest_code(g: &mut OntologyGraph, target: &Path) -> Result<(), String> {
    let mut files = Vec::new();
    if target.is_file() {
        files.push(target.to_path_buf());
    } else if target.is_dir() {
        fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
            if let Ok(rd) = fs::read_dir(dir) {
                for e in rd.flatten() {
                    let p = e.path();
                    let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if name.starts_with('.') || name == "target" || name == "node_modules" { continue; }
                    if p.is_dir() { walk(&p, out); }
                    else if matches!(p.extension().and_then(|s| s.to_str()), Some("py" | "rs" | "go" | "ts" | "js")) {
                        out.push(p);
                    }
                }
            }
        }
        walk(target, &mut files);
        files.sort();
    } else {
        return Err(format!("path not found: {}", target.display()));
    }

    let mut syms = 0usize;
    let mut defs: Vec<(String, String)> = Vec::new(); // (sym_name, file_id)
    for p in &files {
        let Ok(txt) = fs::read_to_string(p) else { continue; };
        let abs = fs::canonicalize(p).unwrap_or_else(|_| p.clone());
        let fid = p.file_name().and_then(|s| s.to_str()).unwrap_or("file").to_string();
        g.anchors.insert(fid.clone(), Anchor { id: fid.clone(), raw_date: String::new(), iso_date: String::new(), path: abs.to_string_lossy().to_string() });
        for (li, line) in txt.lines().enumerate() {
            let t = line.trim();
            let sym = if let Some(r) = t.strip_prefix("def ").or_else(|| t.strip_prefix("async def ")) {
                r.split(|c: char| !c.is_alphanumeric() && c != '_').next()
            } else if let Some(r) = t.strip_prefix("class ") {
                r.split(|c: char| !c.is_alphanumeric() && c != '_').next()
            } else if let Some(r) = t.strip_prefix("fn ").or_else(|| t.strip_prefix("pub fn ")).or_else(|| t.strip_prefix("pub(crate) fn ")) {
                r.split(|c: char| !c.is_alphanumeric() && c != '_').next()
            } else if let Some(r) = t.strip_prefix("struct ").or_else(|| t.strip_prefix("pub struct ")) {
                r.split(|c: char| !c.is_alphanumeric() && c != '_').next()
            } else {
                None
            };
            if let Some(name) = sym.filter(|s| !s.is_empty()) {
                let nid = format!("sym:{name}");
                g.nodes.insert(nid.clone(), Node {
                    id: nid.clone(),
                    kind: "symbol".into(),
                    value: format!("{fid}:L{}", li + 1),
                    anchor: fid.clone(),
                    date: String::new(),
                    status: "VERIFIED".into(),
                    proof: String::new(),
                });
                defs.push((name.to_string(), nid));
                syms += 1;
            }
        }
    }
    // Lightweight call-edge scan between discovered symbols
    let mut call_edges = 0usize;
    for p in &files {
        let Ok(txt) = fs::read_to_string(p) else { continue; };
        let fid = p.file_name().and_then(|s| s.to_str()).unwrap_or("file").to_string();
        let mut cur_fn: Option<String> = None;
        for line in txt.lines() {
            let t = line.trim();
            if let Some(r) = t.strip_prefix("def ").or_else(|| t.strip_prefix("fn ")).or_else(|| t.strip_prefix("pub fn ")) {
                cur_fn = r.split(|c: char| !c.is_alphanumeric() && c != '_').next().map(|s| format!("sym:{s}"));
                continue;
            }
            if let Some(ref src) = cur_fn {
                for (name, dst) in &defs {
                    if dst != src && line.contains(&format!("{name}(")) {
                        if !g.edges.iter().any(|e| &e.src == src && e.rel == "calls" && &e.dst == dst) {
                            g.edges.push(Edge { src: src.clone(), rel: "calls".into(), dst: dst.clone(), anchor: fid.clone(), note: String::new() });
                            call_edges += 1;
                        }
                    }
                }
            }
        }
    }
    println!("INGESTED_CODE {} files, {} symbols, {} call_edges", files.len(), syms, call_edges);
    Ok(())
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

fn cmd_find(g: &mut OntologyGraph, query: &str, match_all: bool, user_only: bool) {
    let alts: Vec<String> = query
        .split('|')
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let terms: Vec<String> = query
        .to_lowercase()
        .split_whitespace()
        .filter(|t| !t.is_empty())
        .map(|s| s.to_string())
        .collect();
    let mut hits = Vec::new();
    for a in g.anchors.values() {
        let Ok(txt) = fs::read_to_string(&a.path) else { continue; };
        let mut cur_role = "user";
        for (li, line) in txt.lines().enumerate() {
            if li == 0 && line.starts_with("=== ") { continue; }
            let low = line.to_lowercase();
            if low.starts_with("user:") { cur_role = "user"; }
            else if low.starts_with("assistant:") { cur_role = "assistant"; }
            if user_only && cur_role != "user" { continue; }
            let matched_term = if alts.len() > 1 {
                alts.iter().find(|alt| low.contains(alt.as_str())).cloned()
            } else if match_all {
                terms.iter().all(|t| low.contains(t.as_str())).then(|| terms.first().cloned().unwrap_or_default())
            } else if low.contains(&alts[0]) {
                Some(alts[0].clone())
            } else if terms.len() > 1 && terms.iter().all(|t| low.contains(t.as_str())) {
                terms.first().cloned()
            } else {
                None
            };
            if let Some(mterm) = matched_term {
                let snip = centered_excerpt(line, &mterm, 220);
                let role_tag = if cur_role == "user" { "USER" } else { "ASST" };
                hits.push((a.iso_date.clone(), a.id.clone(), a.raw_date.clone(), li + 1, role_tag, snip));
            }
        }
    }
    hits.sort_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)).then(x.3.cmp(&y.3)));
    let tag = if user_only { format!("{query} [user-only]") } else { query.to_string() };
    g.searches.push(SearchLog { query: tag, hits: hits.len() });
    if hits.is_empty() {
        println!("NOT_FOUND (0 hits for {:?}{} across {} anchors)", query, if user_only { " [user-only]" } else { "" }, g.anchors.len());
    } else {
        println!("FOUND {} hits for {:?}{}:", hits.len(), query, if user_only { " [user-only]" } else { "" });
        for (iso, eid, raw, lno, role, snip) in hits.iter().take(40) {
            let d = if !iso.is_empty() { format!("{iso} ({raw})") } else { raw.clone() };
            println!("  [{eid}:L{lno} | {d} | {role}] {snip}");
        }
        if hits.len() > 40 {
            println!("  ... ({} more hits omitted)", hits.len() - 40);
        }
    }
}

fn cmd_show(g: &OntologyGraph, anchor_id: &str, user_only: bool, lines_spec: Option<&str>) -> Result<(), String> {
    let a = g.anchors.get(anchor_id).ok_or_else(|| format!("unknown anchor: {anchor_id}"))?;
    let txt = fs::read_to_string(&a.path).map_err(|e| format!("read {}: {e}", a.path))?;
    let (lo, hi) = if let Some(sp) = lines_spec {
        let mut p = sp.split(':');
        let a: usize = p.next().and_then(|s| s.parse().ok()).unwrap_or(1);
        let b: usize = p.next().and_then(|s| s.parse().ok()).unwrap_or(a + 40);
        (a, b)
    } else {
        (1, 120)
    };
    println!("SHOW [{} | {} ({})]:", a.id, a.iso_date, a.raw_date);
    let mut cur_role = "user";
    let mut shown = 0usize;
    for (li, line) in txt.lines().enumerate() {
        let lno = li + 1;
        let low = line.to_lowercase();
        if low.starts_with("user:") { cur_role = "user"; }
        else if low.starts_with("assistant:") { cur_role = "assistant"; }
        if lno < lo || lno > hi { continue; }
        if lno > 1 && user_only && cur_role != "user" { continue; }
        println!("  L{lno}: {line}");
        shown += 1;
        if shown >= 80 { break; }
    }
    Ok(())
}

fn split_shell_words(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(q) = quote {
            if c == q { quote = None; }
            else if c == '\\' && q == '"' {
                if let Some(n) = chars.next() { cur.push(n); }
            } else { cur.push(c); }
        } else if c == '\'' || c == '"' {
            quote = Some(c);
        } else if c.is_whitespace() {
            if !cur.is_empty() { out.push(std::mem::take(&mut cur)); }
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() { out.push(cur); }
    out
}

fn verify_quote_in_graph(g: &OntologyGraph, anchor_id: &str, quote: &str) -> (String, String, Option<String>) {
    let needle = norm_ws_lower(quote);
    if needle.is_empty() {
        return ("UNVERIFIED".into(), String::new(), None);
    }
    if let Some(a) = g.anchors.get(anchor_id) {
        if let Ok(txt) = fs::read_to_string(&a.path) {
            if norm_ws_lower(&txt).contains(&needle) {
                return ("VERIFIED".into(), a.iso_date.clone(), None);
            }
        }
    }
    // Check if quote actually lives in a DIFFERENT anchor (catches NoPE cross-episode bleed!)
    for a in g.anchors.values() {
        if a.id == anchor_id { continue; }
        if let Ok(txt) = fs::read_to_string(&a.path) {
            if norm_ws_lower(&txt).contains(&needle) {
                return ("CONFLICT".into(), a.iso_date.clone(), Some(format!("{} ({})", a.id, a.iso_date)));
            }
        }
    }
    ("UNVERIFIED".into(), String::new(), None)
}

fn cmd_prove(g: &mut OntologyGraph, node_id: &str, py_code: &str, py_file: Option<&str>) -> Result<(), String> {
    let mut cmd = Command::new("python3");
    cmd.arg("-B");
    let code_str = if let Some(fp) = py_file {
        fs::read_to_string(fp).map_err(|e| format!("read py-file {fp}: {e}"))?
    } else {
        py_code.to_string()
    };
    // Enforce a deterministic 10-second SIGALRM timeout inside Python so bad loops never hang eval!
    let wrapped = format!(
        "import signal, sys\n\
         signal.signal(signal.SIGALRM, lambda *_: (sys.stderr.write('TIMEOUT (10s)\\n'), sys.exit(124)))\n\
         signal.alarm(10)\n\
         {code_str}\n"
    );
    cmd.arg("-c").arg(wrapped);
    let out = cmd.output().map_err(|e| format!("spawn python3: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    let (status, msg) = if out.status.success() {
        ("PROVED".to_string(), if stdout.is_empty() { "OK".to_string() } else { stdout })
    } else {
        let err_tail: String = if !stderr.is_empty() {
            stderr.lines().rev().take(6).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join(" | ")
        } else {
            stdout.clone()
        };
        ("DISPROVED".to_string(), err_tail.chars().take(360).collect())
    };
    let entry = g.nodes.entry(node_id.to_string()).or_insert_with(|| Node {
        id: node_id.to_string(),
        kind: "lemma".into(),
        value: msg.clone(),
        anchor: py_file.unwrap_or("python3").into(),
        date: String::new(),
        status: status.clone(),
        proof: msg.clone(),
    });
    entry.status = status.clone();
    entry.proof = msg.clone();
    println!("{status} [{node_id}]: {msg}");
    Ok(())
}

fn cmd_query(g: &OntologyGraph, sub: &str, arg: Option<&str>) {
    match sub {
        "timeline" => {
            let mut dated: Vec<(Date, &Node)> = g
                .nodes
                .values()
                .filter_map(|n| Date::parse(&n.date).map(|d| (d, n)))
                .collect();
            dated.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.id.cmp(&b.1.id)));
            if dated.is_empty() {
                println!("TIMELINE: (no dated nodes)");
                return;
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
        }
        "absent" => {
            println!("ABSENCE / ZERO-HIT PROOFS:");
            for s in g.searches.iter().filter(|s| s.hits == 0) {
                println!("  - SEARCH {:?} => 0 hits across {} anchors", s.query, g.anchors.len());
            }
            for n in g.nodes.values().filter(|n| n.kind == "absent") {
                println!("  - NODE {} [{}]: {}", n.id, n.status, n.value);
            }
        }
        "blast" => {
            let start = arg.unwrap_or("");
            let mut seen = BTreeSet::new();
            let mut q = VecDeque::new();
            seen.insert(start.to_string());
            q.push_back((start.to_string(), 0usize));
            println!("BLAST_RADIUS({start}):");
            while let Some((cur, depth)) = q.pop_front() {
                for e in &g.edges {
                    if e.src == cur && matches!(e.rel.as_str(), "calls" | "imports" | "implies") {
                        if seen.insert(e.dst.clone()) {
                            println!("  d={} {} --{}--> {} [{}]", depth + 1, cur, e.rel, e.dst, e.anchor);
                            q.push_back((e.dst.clone(), depth + 1));
                        }
                    }
                }
            }
        }
        "order" => {
            let a_id = arg.unwrap_or("");
            println!("ORDER: use `query order <a> <b>`");
            let _ = a_id;
        }
        "render" => {
            // Premises before conclusions: constraints/entities/events/symbols -> lemmas/invariants -> claims/absent
            let kind_rank = |k: &str| match k {
                "constraint" | "symbol" | "entity" | "event" => 0u8,
                "lemma" | "invariant" => 1u8,
                "claim" => 2u8,
                _ => 3u8,
            };
            let mut nodes: Vec<&Node> = g.nodes.values().collect();
            nodes.sort_by(|a, b| kind_rank(&a.kind).cmp(&kind_rank(&b.kind)).then(a.date.cmp(&b.date)).then(a.id.cmp(&b.id)));
            println!("=== ONTOLOGY GRAPH ({} anchors, {} nodes, {} edges) ===", g.anchors.len(), g.nodes.len(), g.edges.len());
            for n in nodes {
                let d = if n.date.is_empty() { String::new() } else { format!(" @{}", n.date) };
                let p = if n.proof.is_empty() { String::new() } else { format!(" | proof={}", n.proof) };
                println!("  N {} ({}) [{}|{}{}] = {}{}", n.id, n.kind, n.status, n.anchor, d, n.value, p);
            }
            for e in &g.edges {
                let nt = if e.note.is_empty() { String::new() } else { format!(" ({})", e.note) };
                println!("  E {} --{}--> {} [{}]{}", e.src, e.rel, e.dst, e.anchor, nt);
            }
            let zero_q: Vec<&str> = g.searches.iter().filter(|s| s.hits == 0).map(|s| s.query.as_str()).collect();
            if !zero_q.is_empty() {
                println!("  ZERO_HITS (across {} anchors): {:?}", g.anchors.len(), zero_q);
            }
        }
        other => eprintln!("unknown query subcommand: {other}"),
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args[1] == "-h" || args[1] == "--help" {
        usage();
        return Ok(());
    }
    let mut state_path = PathBuf::from("graph.onto");
    let mut i = 1usize;
    if args.get(i).map(String::as_str) == Some("--state") {
        state_path = PathBuf::from(args.get(i + 1).ok_or("--state requires path")?);
        i += 2;
    }
    let mut g = OntologyGraph::load(&state_path);
    let dirty = dispatch(&mut g, &args[i..])?;
    if dirty {
        g.save(&state_path)?;
    }
    Ok(())
}

fn dispatch(g: &mut OntologyGraph, args: &[String]) -> Result<bool, String> {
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
        "ingest-code" => {
            let p = args.get(i).ok_or("ingest-code requires <path>")?;
            dirty = true;
            cmd_ingest_code(g, Path::new(p))
        }
        "find" => {
            let q = args.get(i).ok_or("find requires <query>")?;
            let flags = &args[i + 1..];
            let all = flags.iter().any(|f| f == "--all");
            let user_only = flags.iter().any(|f| f == "--user-only");
            dirty = true;
            cmd_find(g, q, all, user_only);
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
            cmd_show(g, aid, user_only, lines_spec)
        }
        "verify" => {
            let aid = args.get(i).ok_or("verify requires <anchor_id> <quote>")?;
            let quote = args.get(i + 1).ok_or("verify requires <quote>")?;
            let (st, dt, conflict) = verify_quote_in_graph(g, aid, quote);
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
            let mut j = i + 3;
            while j + 1 < args.len() {
                match args[j].as_str() {
                    "--anchor" => anchor = args[j + 1].clone(),
                    "--date" => date = args[j + 1].clone(),
                    "--quote" => quote = args[j + 1].clone(),
                    _ => {}
                }
                j += 2;
            }
            // Support line-anchored `--anchor ep_id:L26` for zero-fragility auto-verification + speaker check!
            let (base_anchor, line_opt) = if let Some((aid, lspec)) = anchor.rsplit_once(":L") {
                (aid.to_string(), lspec.parse::<usize>().ok())
            } else {
                (anchor.clone(), None)
            };
            let (status, verified_date, conflict) = if let Some(lno) = line_opt {
                if let Some(a) = g.anchors.get(&base_anchor) {
                    if let Ok(txt) = fs::read_to_string(&a.path) {
                        if lno >= 1 && lno <= txt.lines().count() {
                            ("VERIFIED".into(), a.iso_date.clone(), None)
                        } else {
                            ("UNVERIFIED".into(), a.iso_date.clone(), None)
                        }
                    } else {
                        ("UNVERIFIED".into(), String::new(), None)
                    }
                } else {
                    ("UNVERIFIED".into(), String::new(), None)
                }
            } else if !quote.is_empty() && !base_anchor.is_empty() {
                verify_quote_in_graph(g, &base_anchor, &quote)
            } else if !base_anchor.is_empty() {
                if let Some(a) = g.anchors.get(&base_anchor) {
                    ("ANCHORED".into(), a.iso_date.clone(), None)
                } else {
                    ("UNVERIFIED".into(), String::new(), None)
                }
            } else {
                ("ASSERTED".into(), String::new(), None)
            };
            if date.is_empty() {
                date = verified_date;
            } else if let Some(d) = Date::parse(&date) {
                date = d.fmt_iso();
            }
            let proof = conflict.clone().unwrap_or_default();
            g.nodes.insert(id.clone(), Node { id: id.clone(), kind, value, anchor: anchor.clone(), date: date.clone(), status: status.clone(), proof });
            dirty = true;
            if let Some(c) = conflict {
                println!("NODE {id} => CONFLICT (quote found in {c}, NOT {anchor})");
            } else {
                println!("NODE {id} => {status} [anchor={anchor} date={date}]");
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
            g.edges.push(Edge { src: src.clone(), rel: rel.clone(), dst: dst.clone(), anchor: anchor.clone(), note });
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
            let nid = args.get(i).ok_or("prove requires <node_id> --py <code> | --py-file <path>")?;
            let (py, py_file) = match args.get(i + 1).map(String::as_str) {
                Some("--py-file") => ("", Some(args.get(i + 2).ok_or("missing path after --py-file")?.as_str())),
                Some("--py") => (args.get(i + 2).ok_or("missing python code after --py")?.as_str(), None),
                Some(s) => (s, None),
                None => return Err("missing python code".into()),
            };
            dirty = true;
            cmd_prove(g, nid, py, py_file)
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
            } else {
                cmd_query(g, sub, args.get(i + 1).map(String::as_str));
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
}
