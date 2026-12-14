//! Native toolchain AST/graph adapters + scale-invariant hidden-boundary, public-entry,
//! non-optional struct-field optionality, and explicit async/concurrency boundary extraction.
//!
//! Zero external crate dependencies: compiles into the single ~1.6 MB static `onto-oracle` binary.
//! Uses a structural JSON parser for `cargo metadata`, exact-directory package matching for Go,
//! stdlib `ast` for Python, and refuses to execute untrusted JS compilers from inside audited repos.

use crate::store::{Edge, Node, OntologyGraph};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// Structured facts harvested from native toolchain adapters (optional enrichment layer).
#[derive(Default, Debug)]
pub struct ToolchainFacts {
    pub toolchains_used: Vec<String>,
    pub adapter_diagnostics: Vec<String>,
    /// `(src_file_rel, dst_file_rel, anchor, note)`
    pub import_edges: Vec<(String, String, String, String)>,
    /// `(sym_id, rel_file, line, is_public, sig)`
    pub symbols: Vec<(String, String, usize, bool, String)>,
    /// `(src_sym_or_file, rel, dst_sym_or_file, anchor, note)`
    pub extra_edges: Vec<(String, String, String, String, String)>,
}

/// Summary of a scale-invariant graph cut around a core file set (e.g., 3-file builder slice
/// or 9-file planner/Sheriff core): outside interacting files, untested public entry points,
/// and async/concurrency boundaries crossing the cut.
#[derive(Default, Debug, Clone)]
pub struct BoundaryCutReport {
    pub core_files: Vec<String>,
    /// Target arguments that matched zero indexed anchors.
    pub unmatched_targets: Vec<String>,
    /// `(outside_file, edge_count, reasons_summary)`
    pub outside_boundaries: Vec<(String, usize, String)>,
    /// Public entry symbols inside `core_files` with `direct_test_callers == 0`.
    pub untested_public_entries: Vec<String>,
    /// Async/thread/channel/lock boundary edges touching `core_files`.
    pub async_boundaries: Vec<String>,
}

/// Normalize mount/leading prefixes (`path:`, `file:`, `/app/`, `/workspace/`, `/work/`, `./`, `/`) on an anchor path.
pub fn normalize_anchor_path(raw: &str) -> String {
    let mut s = raw.trim();
    loop {
        let before = s;
        for prefix in ["path:", "file:", "/app/", "/workspace/", "/work/", "./"] {
            if let Some(rest) = s.strip_prefix(prefix) {
                s = rest.trim();
            }
        }
        if s == before {
            break;
        }
    }
    s.trim_start_matches('/').to_string()
}

/// Strip C-style block comments (`/* ... */`) while preserving line count (`\n`) and respecting
/// string literals and `//` line comments. No-op for hash-comment languages (`py`, `sh`, etc.).
pub fn strip_block_comments(txt: &str, ext: &str) -> String {
    if matches!(ext, "py" | "sh" | "bash" | "toml" | "yaml" | "yml") || !txt.contains("/*") {
        return txt.to_string();
    }
    let bytes = txt.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    let mut in_block = false;
    let mut in_line = false;
    let mut in_quote: Option<u8> = None;
    let allow_single_q = matches!(ext, "ts" | "tsx" | "js" | "jsx" | "mjs");
    while i < bytes.len() {
        let b = bytes[i];
        if in_block {
            if b == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                in_block = false;
                out.push(b' ');
                out.push(b' ');
                i += 2;
            } else {
                out.push(if b == b'\n' { b'\n' } else { b' ' });
                i += 1;
            }
            continue;
        }
        if in_line {
            out.push(b);
            if b == b'\n' {
                in_line = false;
            }
            i += 1;
            continue;
        }
        if let Some(q) = in_quote {
            out.push(b);
            if b == b'\\' && i + 1 < bytes.len() {
                out.push(bytes[i + 1]);
                i += 2;
                continue;
            }
            if b == q || b == b'\n' {
                in_quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            in_block = true;
            out.push(b' ');
            out.push(b' ');
            i += 2;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            in_line = true;
            out.push(b);
            i += 1;
            continue;
        }
        if b == b'"' || (allow_single_q && b == b'\'') {
            in_quote = Some(b);
            out.push(b);
            i += 1;
            continue;
        }
        out.push(b);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| txt.to_string())
}

/// Blank Rust comments and string bodies while retaining byte offsets into the original
/// source for PSO dispatch literals. A line-only quote matcher misses continued prompts.
pub(crate) fn rust_code(text: &str) -> String {
    let b = text.as_bytes();
    let mut out = b.to_vec();
    let mut i = 0;
    while i < b.len() {
        let start = i;
        if b[i..].starts_with(b"//") {
            i += b[i..].iter().position(|&c| c == b'\n').unwrap_or(b.len() - i);
        } else if b[i..].starts_with(b"/*") {
            let mut depth = 1;
            i += 2;
            while i < b.len() && depth != 0 {
                if b[i..].starts_with(b"/*") { depth += 1; i += 2; }
                else if b[i..].starts_with(b"*/") { depth -= 1; i += 2; }
                else { i += 1; }
            }
        } else if b[i] == b'\'' && b.get(i + 1) == Some(&b'\\') && b.get(i + 3) == Some(&b'\'') {
            i += 4;
        } else if b[i] == b'\'' && b.get(i + 2) == Some(&b'\'') {
            i += 3;
        } else if b[i] == b'"' {
            i += 1;
            while i < b.len() {
                let c = b[i];
                i += 1;
                if c == b'\\' && i < b.len() { i += 1; }
                else if c == b'"' { break; }
            }
        } else if b[i] == b'r' {
            i += 1;
            while b.get(i) == Some(&b'#') { i += 1; }
            if b.get(i) != Some(&b'"') { continue; }
            let hashes = &b[start + 1..i];
            i += 1;
            while i < b.len() {
                let c = b[i];
                i += 1;
                if c == b'"' && b[i..].starts_with(hashes) { i += hashes.len(); break; }
            }
        } else {
            i += 1;
            continue;
        }
        for c in &mut out[start..i] {
            if !matches!(*c, b'\r' | b'\n') { *c = b' '; }
        }
    }
    String::from_utf8(out).expect("blanked whole literals")
}

/// Strip double/single-quoted string literals and line comments (`//`, `#`) from code text
/// before lexical heuristic scanning (prevents string literals like `"thread::spawn"` from triggering edges).
pub fn strip_code_literals_and_comments(line: &str, ext: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0usize;
    let hash_comment = matches!(ext, "py" | "sh" | "bash" | "toml" | "yaml" | "yml");
    let slash_comment = !hash_comment;
    while i < chars.len() {
        let c = chars[i];
        if slash_comment && c == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            break;
        }
        if hash_comment && c == '#' {
            break;
        }
        if c == '"' || (c == '\'' && (hash_comment || matches!(ext, "ts" | "tsx" | "js" | "jsx" | "mjs"))) {
            let q = c;
            out.push(' ');
            i += 1;
            while i < chars.len() {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 2;
                    continue;
                }
                if chars[i] == q {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

/// True if a struct field declaration line (comments stripped!) uses an optional or neutral sentinel
/// type/default (`std::optional<T>`, `Option<T>`, `Optional[T]`, `| undefined`, `| null`, `?:`, `= None`,
/// `= nullptr`, `= null`, `::max()`, `MAX`).
pub fn is_optional_or_neutral_field_decl(line: &str, ext: &str) -> bool {
    let clean = strip_code_literals_and_comments(line, ext);
    let low = clean.to_ascii_lowercase();
    low.contains("std::optional")
        || low.contains("optional<")
        || low.contains("optional[")
        || low.contains("option<")
        || low.contains("| undefined")
        || low.contains("| null")
        || low.contains("?:")
        || low.contains("= none")
        || low.contains("= null")
        || low.contains("= nullptr")
        || low.contains("= std::nullopt")
        || low.contains("::max()")
        || low.contains("u64::max")
        || low.contains("usize::max")
        || low.contains("u32::max")
        || low.contains("i64::max")
        || low.contains("int64_max")
        || low.contains("uint64_max")
}

/// Detect whether a symbol declaration line in `rel` (with extension `ext`) is a public callable/API entry point.
/// `cpp_public_scope` indicates whether we are currently in a `public:` access region (true for top-level / `struct`,
/// false inside `class` until `public:`).
pub fn is_public_entry_line(rel: &str, ext: &str, line: &str, cpp_public_scope: bool) -> bool {
    let clean = strip_code_literals_and_comments(line, ext);
    let t = clean.trim();
    if t.is_empty() || t.starts_with('*') || t.starts_with("/*") {
        return false;
    }
    match ext {
        "rs" => {
            (t.starts_with("pub fn ")
                || t.starts_with("pub async fn ")
                || t.starts_with("pub unsafe fn ")
                || t.starts_with("pub const fn "))
                && !t.starts_with("pub(crate)")
                && !t.starts_with("pub(super)")
        }
        "h" | "hpp" | "hh" => {
            if !cpp_public_scope {
                return false;
            }
            if t.starts_with("struct ") || t.starts_with("class ") || t.starts_with("namespace ") {
                return false;
            }
            t.contains('(')
                && !t.starts_with("if ")
                && !t.starts_with("for ")
                && !t.starts_with("while ")
                && !t.starts_with("return ")
                && !t.starts_with("using ")
                && !t.starts_with("typedef ")
                && !t.starts_with("friend ")
        }
        "go" => {
            if let Some(rest) = t.strip_prefix("func ") {
                let name_start = if rest.starts_with('(') {
                    rest.find(')').map(|i| rest[i + 1..].trim_start()).unwrap_or("")
                } else {
                    rest.trim_start()
                };
                name_start.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            } else {
                false
            }
        }
        "ts" | "tsx" | "js" | "jsx" | "mjs" => {
            t.starts_with("export function ")
                || t.starts_with("export async function ")
                || t.starts_with("export class ")
                || t.starts_with("export const ")
        }
        "py" => {
            if line.starts_with(' ') || line.starts_with('\t') {
                return false;
            }
            let rest = t
                .strip_prefix("async def ")
                .or_else(|| t.strip_prefix("def "))
                .or_else(|| t.strip_prefix("class "));
            rest.is_some_and(|r| !r.starts_with('_')) && !rel.starts_with("tests/")
        }
        _ => false,
    }
}

/// Extract async/concurrency/channel/lock boundary interactions from a single file.
/// Strips string literals & comments first so scanner/test strings never invent edges.
/// Returns `(tag, resource_key, line_no, snippet)`.
pub fn extract_async_interactions(ext: &str, txt: &str) -> Vec<(String, String, usize, String)> {
    let mut out = Vec::new();
    let has_rust_rwlock = ext == "rs" && txt.contains("RwLock");
    let has_rust_mutex = ext == "rs" && txt.contains("Mutex");
    let mut rs_brace_depth: i32 = 0;
    let mut rs_pending_cfg_test = false;
    let mut rs_test_mod_depth: Option<i32> = None;

    for (idx, line) in txt.lines().enumerate() {
        let stripped = strip_code_literals_and_comments(line, ext);
        let t = stripped.trim();
        let opens = if ext == "rs" { t.chars().filter(|&c| c == '{').count() as i32 } else { 0 };
        let closes = if ext == "rs" { t.chars().filter(|&c| c == '}').count() as i32 } else { 0 };
        if ext == "rs" {
            if t.starts_with("#[cfg(test)]") {
                rs_pending_cfg_test = true;
            } else if rs_pending_cfg_test && t.contains("mod ") && opens > 0 {
                rs_test_mod_depth = Some(rs_brace_depth);
                rs_pending_cfg_test = false;
            } else if !t.is_empty() && !t.starts_with('#') {
                rs_pending_cfg_test = false;
            }
            if rs_test_mod_depth.is_some() {
                rs_brace_depth = (rs_brace_depth + opens - closes).max(0);
                if let Some(td) = rs_test_mod_depth {
                    if rs_brace_depth <= td {
                        rs_test_mod_depth = None;
                    }
                }
                continue;
            }
            rs_brace_depth = (rs_brace_depth + opens - closes).max(0);
        }
        if t.is_empty() || t.starts_with('*') || t.starts_with("/*") {
            continue;
        }
        let lno = idx + 1;
        let snip: String = line.trim().chars().take(100).collect();

        // 1. Thread / task / goroutine spawn
        let spawn = match ext {
            "rs" => t.contains("thread::spawn") || t.contains("tokio::spawn") || t.contains("spawn_blocking") || t.contains("thread::scope"),
            "go" => t.starts_with("go ") || t.contains(" go func("),
            "py" => t.contains("create_task(") || t.contains("threading.Thread(") || t.contains("run_in_executor("),
            "c" | "cc" | "cpp" | "cxx" | "h" | "hpp" => t.contains("std::thread") || t.contains("std::async"),
            "ts" | "tsx" | "js" | "jsx" | "mjs" => t.contains("new Worker(") || t.contains("Promise.all("),
            _ => false,
        };
        if spawn {
            let res = infer_resource_ident(t).unwrap_or_else(|| "worker_task".into());
            out.push(("SPAWN".into(), res, lno, snip.clone()));
        }

        // 2. Channel / queue send & receive
        if ext == "go" {
            if let Some(pos) = t.find("<-") {
                let lhs = t[..pos].trim();
                let rhs = t[pos + 2..].trim();
                if let Some(ch) = extract_trailing_ident(lhs) {
                    if !matches!(ch.as_str(), "chan" | "return" | "case" | "if" | "for" | "var" | "range") && !lhs.ends_with(":=") && !lhs.ends_with('=') {
                        out.push(("CHAN_SEND".into(), ch, lno, snip.clone()));
                    } else if let Some(rch) = extract_leading_ident(rhs) {
                        out.push(("CHAN_RECV".into(), rch, lno, snip.clone()));
                    }
                } else if let Some(rch) = extract_leading_ident(rhs) {
                    out.push(("CHAN_RECV".into(), rch, lno, snip.clone()));
                }
            }
        } else {
            let send_pats: &[&str] = match ext {
                "rs" => &[".send(", ".try_send(", ".send_timeout("],
                "py" => &[".put(", ".put_nowait("],
                _ => &[],
            };
            let recv_pats: &[&str] = match ext {
                "rs" => &[".recv(", ".try_recv(", ".recv_timeout(", ".try_iter("],
                "py" => &[".get(", ".get_nowait("],
                _ => &[],
            };
            if let Some(res) = extract_receiver_ident(t, send_pats) {
                if ext != "py" || ((txt.contains("Queue") || txt.contains("queue")) && !is_generic_py_dict_ident(&res)) {
                    out.push(("CHAN_SEND".into(), res, lno, snip.clone()));
                }
            }
            if let Some(res) = extract_receiver_ident(t, recv_pats) {
                if ext != "py" || ((txt.contains("Queue") || txt.contains("queue")) && !is_generic_py_dict_ident(&res)) {
                    out.push(("CHAN_RECV".into(), res, lno, snip.clone()));
                }
            }
        }

        // 2b. Channel payload-type endpoints (`Sender<DomainType>` <-> `Receiver<DomainType>`, `chan<- T` <-> `<-chan T`, `Queue[T]`)
        //     Links producer & consumer even across renamed `(tx, rx)` variables and wrapper structs!
        extract_chan_payload_types(ext, t, lno, &snip, &mut out);

        // 3. Shared lock / Arc<Mutex> / Arc<RwLock> / atomic state access
        if ext == "rs" {
            if t.contains("Arc<Mutex<") || t.contains("Arc<RwLock<") || t.contains("Mutex::new(") || t.contains("RwLock::new(") {
                let res = extract_binding_ident(t)
                    .or_else(|| infer_resource_ident(t))
                    .unwrap_or_else(|| "shared_lock".into());
                out.push(("LOCK".into(), res, lno, snip.clone()));
            } else if t.contains(".lock()") && (has_rust_mutex || t.contains("Mutex")) {
                if let Some(res) = extract_receiver_ident(t, &[".lock()"]) {
                    out.push(("LOCK".into(), res, lno, snip.clone()));
                }
            } else if (t.contains(".read()") || t.contains(".write()")) && has_rust_rwlock {
                if let Some(res) = extract_receiver_ident(t, &[".read()", ".write()"]) {
                    out.push(("LOCK".into(), res, lno, snip.clone()));
                }
            }
        } else if matches!(ext, "c" | "cc" | "cpp" | "cxx" | "h" | "hpp") {
            if t.contains("lock_guard") || t.contains("unique_lock") || t.contains("shared_lock") || t.contains(".lock()") {
                let res = extract_receiver_ident(t, &[".lock()"])
                    .or_else(|| infer_resource_ident(t))
                    .unwrap_or_else(|| "cpp_mutex".into());
                out.push(("LOCK".into(), res, lno, snip.clone()));
            }
        } else if ext == "go" {
            if t.contains(".Lock()") || t.contains(".RLock()") {
                if let Some(res) = extract_receiver_ident(t, &[".Lock()", ".RLock()"]) {
                    out.push(("LOCK".into(), res, lno, snip.clone()));
                }
            }
        } else if ext == "py" {
            if (t.contains("asyncio.Lock(") || t.contains("threading.Lock(") || t.contains("threading.RLock("))
                || (t.contains("async with ") && (txt.contains("Lock(") || t.contains("lock")))
            {
                let res = extract_binding_ident(t)
                    .or_else(|| infer_resource_ident(t))
                    .unwrap_or_else(|| "py_lock".into());
                out.push(("LOCK".into(), res, lno, snip));
            }
        }
    }
    out
}

fn is_domain_payload_type(ty: &str) -> bool {
    ty.len() >= 3
        && ty.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        && !matches!(
            ty,
            "String" | "Vec" | "Option" | "Result" | "Box" | "Arc" | "Rc" | "Value" | "Bytes"
                | "PathBuf" | "Path" | "Any" | "Self" | "Error" | "Mutex" | "RwLock"
                | "HashMap" | "BTreeMap" | "HashSet" | "BTreeSet" | "Duration" | "Instant"
                | "None" | "True" | "False" | "Dict" | "List" | "Tuple" | "Set" | "Optional"
        )
}

fn extract_angle_inner_type(s: &str) -> Option<String> {
    let end = s.find(['>', ',', ' ', '\t', ')', ';'])?;
    let inner = s[..end].trim().trim_start_matches('&').trim_start_matches("mut ").trim();
    let last = inner.rsplit("::").next().unwrap_or(inner).trim();
    if is_domain_payload_type(last) && last.chars().all(|c| c.is_alphanumeric() || c == '_') {
        Some(last.to_string())
    } else {
        None
    }
}

fn extract_chan_payload_types(
    ext: &str,
    t: &str,
    lno: usize,
    snip: &str,
    out: &mut Vec<(String, String, usize, String)>,
) {
    match ext {
        "rs" => {
            for pat in ["UnboundedSender<", "SyncSender<", "Sender<"] {
                let mut rest = t;
                while let Some(pos) = rest.find(pat) {
                    let after = &rest[pos + pat.len()..];
                    if let Some(ty) = extract_angle_inner_type(after) {
                        out.push(("CHAN_TYPE_SEND".into(), format!("type:{ty}"), lno, snip.to_string()));
                    }
                    rest = after;
                }
            }
            for pat in ["UnboundedReceiver<", "Receiver<"] {
                let mut rest = t;
                while let Some(pos) = rest.find(pat) {
                    let after = &rest[pos + pat.len()..];
                    if let Some(ty) = extract_angle_inner_type(after) {
                        out.push(("CHAN_TYPE_RECV".into(), format!("type:{ty}"), lno, snip.to_string()));
                    }
                    rest = after;
                }
            }
        }
        "go" => {
            for (pat, tag) in [("chan<- ", "CHAN_TYPE_SEND"), ("<-chan ", "CHAN_TYPE_RECV")] {
                let mut rest = t;
                while let Some(pos) = rest.find(pat) {
                    let after = rest[pos + pat.len()..].trim_start().trim_start_matches('*');
                    let last = after
                        .split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.'))
                        .next()
                        .unwrap_or("")
                        .rsplit('.')
                        .next()
                        .unwrap_or("");
                    if is_domain_payload_type(last) {
                        out.push((tag.into(), format!("type:{last}"), lno, snip.to_string()));
                    }
                    rest = after;
                }
            }
        }
        "py" => {
            for pat in ["Queue[", "SimpleQueue["] {
                if let Some(pos) = t.find(pat) {
                    let after = &t[pos + pat.len()..];
                    if let Some(end) = after.find(']') {
                        let ty = after[..end].trim().rsplit('.').next().unwrap_or("");
                        if is_domain_payload_type(ty) && ty.chars().all(|c| c.is_alphanumeric() || c == '_') {
                            // Queue[T] annotation alone does not observe send vs receive direction; record undirected queue role.
                            out.push(("CHAN_TYPE_QUEUE".into(), format!("type:{ty}"), lno, snip.to_string()));
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

fn extract_leading_ident(s: &str) -> Option<String> {
    let trimmed = s.trim_start();
    let id: String = trimmed.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
    if id.len() >= 2 && id.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_') {
        Some(id)
    } else {
        None
    }
}

fn extract_trailing_ident(s: &str) -> Option<String> {
    let trimmed = s.trim_end();
    let id: String = trimmed
        .chars()
        .rev()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    if id.len() >= 2 && id.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_') {
        Some(id)
    } else {
        None
    }
}

fn is_generic_py_dict_ident(ident: &str) -> bool {
    matches!(
        ident.to_ascii_lowercase().as_str(),
        "cfg" | "config" | "opts" | "options" | "env" | "environ" | "meta" | "headers"
            | "params" | "kwargs" | "args" | "data" | "row" | "obj" | "item" | "node"
            | "map" | "dict" | "cache" | "store" | "json" | "payload" | "result"
            | "response" | "req" | "request" | "attrs" | "fields" | "props" | "record"
    )
}

fn is_type_not_resource(ident: &str) -> bool {
    matches!(
        ident,
        "Mutex" | "RwLock" | "Arc" | "Rc" | "Box" | "Cell" | "RefCell" | "Condvar"
            | "OnceLock" | "LazyLock" | "Self" | "Option" | "Result" | "Vec" | "String"
    )
}

fn extract_binding_ident(line: &str) -> Option<String> {
    let t = line.trim();
    if let Some(rest) = t.strip_prefix("let mut ").or_else(|| t.strip_prefix("let ")) {
        return extract_leading_ident(rest).filter(|id| !is_type_not_resource(id));
    }
    if let Some((lhs, rhs)) = t.split_once(':') {
        // Never split `Mutex::new(...)` on the first `:` of `::`!
        if !rhs.starts_with(':') {
            let lhs = lhs.trim().strip_prefix("pub ").unwrap_or(lhs.trim());
            if let Some(id) = extract_leading_ident(lhs) {
                if lhs == id && !is_type_not_resource(&id) {
                    return Some(id);
                }
            }
        }
    }
    if let Some((lhs, _)) = t.split_once('=') {
        return extract_trailing_ident(lhs).filter(|id| !is_type_not_resource(id));
    }
    None
}

fn extract_receiver_ident(line: &str, patterns: &[&str]) -> Option<String> {
    for pat in patterns {
        if let Some(pos) = line.find(pat) {
            let before = line[..pos].trim_end();
            let ident: String = before
                .chars()
                .rev()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            if ident.len() >= 2
                && !is_type_not_resource(&ident)
                && !matches!(
                    ident.as_str(),
                    "self" | "this" | "let" | "mut" | "return" | "file" | "stream" | "reader" | "writer" | "buf" | "fp" | "fh"
                )
            {
                return Some(ident);
            }
        }
    }
    None
}

fn infer_resource_ident(line: &str) -> Option<String> {
    for kw in ["inbox", "stash", "queue", "events", "inputs", "channel", "mutex", "rwlock", "lock", "state", "shared", "jobs"] {
        if line.to_ascii_lowercase().contains(kw) {
            return Some(kw.to_string());
        }
    }
    None
}

/// Run a child command with a hard wall-clock deadline covering BOTH process exit AND stdout/stderr
/// pipe draining (so escaped grandchildren holding pipes open NEVER stall `init` past `timeout`).
fn run_cmd_bounded_with_stdin(
    mut cmd: Command,
    stdin_payload: Option<&str>,
    timeout: Duration,
) -> Result<(i32, String), String> {
    use std::io::{Read, Write};
    if stdin_payload.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| format!("spawn_failed:{e}"))?;
    if let (Some(payload), Some(mut stdin)) = (stdin_payload, child.stdin.take()) {
        let bytes = payload.as_bytes().to_vec();
        std::thread::spawn(move || {
            let _ = stdin.write_all(&bytes);
        });
    }
    let out_rx = child.stdout.take().map(|mut r| {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = r.read_to_end(&mut buf);
            let _ = tx.send(buf);
        });
        rx
    });
    let err_rx = child.stderr.take().map(|mut r| {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = r.read_to_end(&mut buf);
            let _ = tx.send(buf);
        });
        rx
    });
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let rem1 = timeout.saturating_sub(start.elapsed());
                let stdout_bytes = match out_rx {
                    Some(rx) => match rx.recv_timeout(rem1) {
                        Ok(b) => b,
                        Err(_) => return Err(format!("timeout={}s", timeout.as_secs())),
                    },
                    None => Vec::new(),
                };
                let rem2 = timeout.saturating_sub(start.elapsed());
                let stderr_bytes = match err_rx {
                    Some(rx) => match rx.recv_timeout(rem2) {
                        Ok(b) => b,
                        Err(_) => return Err(format!("timeout={}s", timeout.as_secs())),
                    },
                    None => Vec::new(),
                };
                let code = status.code().unwrap_or(-1);
                let stdout = String::from_utf8_lossy(&stdout_bytes).to_string();
                if code != 0 {
                    let stderr_snip: String = String::from_utf8_lossy(&stderr_bytes)
                        .trim()
                        .chars()
                        .take(120)
                        .collect();
                    return Err(format!("exit={code}({stderr_snip})"));
                }
                return Ok((code, stdout));
            }
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("timeout={}s", timeout.as_secs()));
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("poll_failed:{e}"));
            }
        }
    }
}

fn run_cmd_bounded(cmd: Command, timeout: Duration) -> Result<(i32, String), String> {
    run_cmd_bounded_with_stdin(cmd, None, timeout)
}

// ---- Minimal zero-dependency JSON parser for structural `cargo metadata` parsing ----

#[derive(Debug)]
enum JsonVal {
    Null,
    Bool,
    Num,
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_str(&self) -> Option<&str> {
        if let JsonVal::Str(s) = self { Some(s.as_str()) } else { None }
    }
    fn as_arr(&self) -> Option<&[JsonVal]> {
        if let JsonVal::Arr(v) = self { Some(v.as_slice()) } else { None }
    }
    fn get(&self, key: &str) -> Option<&JsonVal> {
        if let JsonVal::Obj(m) = self { m.get(key) } else { None }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { bytes: s.as_bytes(), i: 0 }
    }
    fn skip_ws(&mut self) {
        while self.i < self.bytes.len() && matches!(self.bytes[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }
    fn parse_val(&mut self) -> Option<JsonVal> {
        self.skip_ws();
        let b = *self.bytes.get(self.i)?;
        match b {
            b'"' => self.parse_str().map(JsonVal::Str),
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b't' => {
                if self.bytes.get(self.i..self.i + 4) == Some(b"true") {
                    self.i += 4;
                    Some(JsonVal::Bool)
                } else {
                    None
                }
            }
            b'f' => {
                if self.bytes.get(self.i..self.i + 5) == Some(b"false") {
                    self.i += 5;
                    Some(JsonVal::Bool)
                } else {
                    None
                }
            }
            b'n' => {
                if self.bytes.get(self.i..self.i + 4) == Some(b"null") {
                    self.i += 4;
                    Some(JsonVal::Null)
                } else {
                    None
                }
            }
            b'-' | b'0'..=b'9' => {
                while self.i < self.bytes.len()
                    && matches!(self.bytes[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
                {
                    self.i += 1;
                }
                Some(JsonVal::Num)
            }
            _ => None,
        }
    }
    fn parse_str(&mut self) -> Option<String> {
        if *self.bytes.get(self.i)? != b'"' {
            return None;
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.bytes.len() {
            let b = self.bytes[self.i];
            if b == b'"' {
                self.i += 1;
                return Some(out);
            }
            if b == b'\\' {
                self.i += 1;
                let esc = *self.bytes.get(self.i)?;
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'u' => {
                        let hex = std::str::from_utf8(self.bytes.get(self.i..self.i + 4)?).ok()?;
                        self.i += 4;
                        if let Ok(cp) = u32::from_str_radix(hex, 16) {
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                        }
                    }
                    other => out.push(other as char),
                }
            } else {
                let rest = std::str::from_utf8(&self.bytes[self.i..]).ok()?;
                let ch = rest.chars().next()?;
                out.push(ch);
                self.i += ch.len_utf8();
            }
        }
        None
    }
    fn parse_arr(&mut self) -> Option<JsonVal> {
        self.i += 1; // '['
        let mut out = Vec::new();
        loop {
            self.skip_ws();
            if *self.bytes.get(self.i)? == b']' {
                self.i += 1;
                return Some(JsonVal::Arr(out));
            }
            out.push(self.parse_val()?);
            self.skip_ws();
            match *self.bytes.get(self.i)? {
                b',' => self.i += 1,
                b']' => {
                    self.i += 1;
                    return Some(JsonVal::Arr(out));
                }
                _ => return None,
            }
        }
    }
    fn parse_obj(&mut self) -> Option<JsonVal> {
        self.i += 1; // '{'
        let mut out = BTreeMap::new();
        loop {
            self.skip_ws();
            if *self.bytes.get(self.i)? == b'}' {
                self.i += 1;
                return Some(JsonVal::Obj(out));
            }
            let k = self.parse_str()?;
            self.skip_ws();
            if *self.bytes.get(self.i)? != b':' {
                return None;
            }
            self.i += 1;
            let v = self.parse_val()?;
            out.insert(k, v);
            self.skip_ws();
            match *self.bytes.get(self.i)? {
                b',' => self.i += 1,
                b'}' => {
                    self.i += 1;
                    return Some(JsonVal::Obj(out));
                }
                _ => return None,
            }
        }
    }
}

/// Harvest native toolchain graph facts when running on a local filesystem workspace.
/// Bounded by timeouts; records explicit adapter status (never silently pretends an errored adapter succeeded).
pub fn harvest_native_toolchains(root: &Path, existing_files: &BTreeSet<String>) -> ToolchainFacts {
    let mut facts = ToolchainFacts::default();
    if !root.is_dir() {
        return facts;
    }

    // 1. Rust workspace crate-dependency graph via structural `cargo metadata --no-deps --format-version 1`
    if root.join("Cargo.toml").exists() {
        harvest_rust_cargo_metadata(root, existing_files, &mut facts);
    }

    // 2. Python exact stdlib `ast` extraction via `python3` (only if repo contains `.py` files)
    let py_files: Vec<&String> = existing_files.iter().filter(|f| f.ends_with(".py")).collect();
    if !py_files.is_empty() {
        if py_files.len() <= 400 {
            harvest_python_ast(root, existing_files, &mut facts);
        } else {
            facts
                .adapter_diagnostics
                .push(format!("python:ast(skipped:file_count={}>400)", py_files.len()));
        }
    }

    // 3. Go exact package import graph via `go list`
    if root.join("go.mod").exists() {
        harvest_go_packages(root, existing_files, &mut facts);
    }

    // 4. TypeScript: NEVER load untrusted JS from inside the audited repo (P0-4 trust boundary!).
    //    Only run if the operator explicitly pins an external TS compiler via `ONTO_TS_COMPILER`.
    if root.join("tsconfig.json").exists() || root.join("package.json").exists() {
        if let Ok(pinned) = std::env::var("ONTO_TS_COMPILER") {
            let pinned = pinned.trim();
            if !pinned.is_empty() {
                harvest_ts_pinned_compiler(root, pinned, existing_files, &mut facts);
            }
        } else {
            facts.adapter_diagnostics.push("ts:skipped(no_ONTO_TS_COMPILER)".into());
        }
    }

    facts
}

fn harvest_rust_cargo_metadata(root: &Path, existing_files: &BTreeSet<String>, facts: &mut ToolchainFacts) {
    let mut cmd = Command::new("cargo");
    cmd.args(["metadata", "--no-deps", "--format-version", "1"]).current_dir(root);
    let text = match run_cmd_bounded(cmd, Duration::from_secs(15)) {
        Ok((_, out)) => out,
        Err(e) => {
            facts.adapter_diagnostics.push(format!("rust:cargo-metadata(failed:{e})"));
            return;
        }
    };
    let Some(doc) = JsonParser::new(&text).parse_val() else {
        facts.adapter_diagnostics.push("rust:cargo-metadata(failed:json_parse)".into());
        return;
    };
    let Some(pkgs) = doc.get("packages").and_then(JsonVal::as_arr) else {
        facts.adapter_diagnostics.push("rust:cargo-metadata(failed:missing_packages)".into());
        return;
    };

    let canon_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let root_str = canon_root.to_string_lossy().to_string();

    let to_rel = |abs_path: &str| -> Option<String> {
        let p = Path::new(abs_path);
        let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        let s = canon.to_string_lossy();
        let rel = s
            .strip_prefix(&root_str)
            .or_else(|| abs_path.strip_prefix(&root.to_string_lossy().as_ref()))?
            .trim_start_matches('/')
            .replace('\\', "/");
        if existing_files.contains(&rel) { Some(rel) } else { None }
    };

    let mut pkg_entry_by_name: BTreeMap<String, String> = BTreeMap::new();
    let mut pkg_entry_by_dir: BTreeMap<String, String> = BTreeMap::new();
    let mut raw_deps: Vec<(String, String, Option<String>)> = Vec::new();

    for pkg in pkgs {
        let Some(name) = pkg.get("name").and_then(JsonVal::as_str) else { continue };
        let Some(mpath) = pkg.get("manifest_path").and_then(JsonVal::as_str) else { continue };
        let pkg_dir = Path::new(mpath)
            .parent()
            .map(|p| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()))
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default();

        // Pick primary entry target from `targets[].src_path` (prefer `lib` / `proc-macro`, else `bin`).
        let mut lib_entry: Option<String> = None;
        let mut bin_entry: Option<String> = None;
        if let Some(targets) = pkg.get("targets").and_then(JsonVal::as_arr) {
            for t in targets {
                let Some(src_p) = t.get("src_path").and_then(JsonVal::as_str) else { continue };
                let Some(rel) = to_rel(src_p) else { continue };
                let kinds: Vec<&str> = t
                    .get("kind")
                    .and_then(JsonVal::as_arr)
                    .map(|a| a.iter().filter_map(JsonVal::as_str).collect())
                    .unwrap_or_default();
                if kinds.iter().any(|k| matches!(*k, "lib" | "rlib" | "proc-macro" | "cdylib" | "staticlib")) {
                    if lib_entry.is_none() {
                        lib_entry = Some(rel);
                    }
                } else if kinds.iter().any(|k| *k == "bin") && bin_entry.is_none() {
                    bin_entry = Some(rel);
                }
            }
        }
        let Some(entry) = lib_entry.or(bin_entry) else { continue };
        pkg_entry_by_name.insert(name.to_string(), entry.clone());
        if !pkg_dir.is_empty() {
            pkg_entry_by_dir.insert(pkg_dir, entry.clone());
        }
        if let Some(deps) = pkg.get("dependencies").and_then(JsonVal::as_arr) {
            for dep in deps {
                let Some(dname) = dep.get("name").and_then(JsonVal::as_str) else { continue };
                let dpath = dep.get("path").and_then(JsonVal::as_str).map(|p| {
                    std::fs::canonicalize(p)
                        .unwrap_or_else(|_| Path::new(p).to_path_buf())
                        .to_string_lossy()
                        .to_string()
                });
                if dpath.is_some() {
                    raw_deps.push((name.to_string(), dname.to_string(), dpath));
                }
            }
        }
    }

    let mut edges_added = 0usize;
    for (src_pkg, dst_pkg, dst_dir_opt) in raw_deps {
        let Some(sf) = pkg_entry_by_name.get(&src_pkg) else { continue };
        let df_opt = dst_dir_opt
            .as_deref()
            .and_then(|d| pkg_entry_by_dir.get(d))
            .or_else(|| pkg_entry_by_name.get(&dst_pkg));
        if let Some(df) = df_opt {
            if sf != df {
                facts.import_edges.push((
                    sf.clone(),
                    df.clone(),
                    format!("{sf}:L1"),
                    format!("cargo_dep:{src_pkg}->{dst_pkg}"),
                ));
                edges_added += 1;
            }
        }
    }
    if !pkg_entry_by_name.is_empty() {
        facts.toolchains_used.push(format!(
            "rust:cargo-metadata(pkgs={},deps={edges_added})",
            pkg_entry_by_name.len()
        ));
    }
}

fn harvest_python_ast(root: &Path, existing_files: &BTreeSet<String>, facts: &mut ToolchainFacts) {
    let py_rels: Vec<&str> = existing_files
        .iter()
        .filter(|f| f.ends_with(".py"))
        .map(String::as_str)
        .collect();
    if py_rels.is_empty() {
        return;
    }
    let stdin_list = py_rels.join("\n");
    let script = r#"
import ast, collections, os, sys
root = sys.argv[1]
rels = [l.strip() for l in sys.stdin.read().splitlines() if l.strip()]
py_mod = {}
stem_counts = collections.Counter(os.path.splitext(os.path.basename(r))[0] for r in rels)
for rel in rels:
    mod = rel[:-3].replace('/', '.')
    if mod.endswith('.__init__'): mod = mod[:-9]
    py_mod[mod] = rel
parsed = []
bare_syms = collections.defaultdict(list)
file_imports = collections.defaultdict(set)
for rel in rels:
    full = os.path.join(root, rel)
    try:
        src = open(full, 'r', encoding='utf-8', errors='ignore').read()
        tree = ast.parse(src, filename=rel)
    except Exception:
        continue
    stem = os.path.splitext(os.path.basename(rel))[0]
    spref = rel[:-3] if stem_counts[stem] > 1 else stem
    rel_dir = os.path.dirname(rel)
    parsed.append((rel, spref, tree))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            pub = '1' if not node.name.startswith('_') else '0'
            kind = 'class' if isinstance(node, ast.ClassDef) else ('async_def' if isinstance(node, ast.AsyncFunctionDef) else 'def')
            sid = f"sym:{spref}::{node.name}"
            print(f"S\t{sid}\t{rel}\t{node.lineno}\t{pub}\t{kind} {node.name}")
            bare_syms[node.name].append((rel, sid))
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        spub = '1' if (pub == '1' and not sub.name.startswith('_')) else '0'
                        msid = f"sym:{spref}::{node.name}::{sub.name}"
                        print(f"S\t{msid}\t{rel}\t{sub.lineno}\t{spub}\tmethod {node.name}.{sub.name}")
                        bare_syms[sub.name].append((rel, msid))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                dst = py_mod.get(a.name)
                if dst and dst != rel:
                    file_imports[rel].add(dst)
                    print(f"I\t{rel}\t{dst}\t{rel}:L{node.lineno}\tpy_ast")
        elif isinstance(node, ast.ImportFrom):
            dst = None
            if node.level and node.level > 0:
                base_parts = rel_dir.split('/') if rel_dir else []
                up = max(0, len(base_parts) - (node.level - 1))
                prefix = '.'.join(base_parts[:up])
                full_mod = (prefix + '.' + node.module) if (prefix and node.module) else (node.module or prefix)
                dst = py_mod.get(full_mod)
            elif node.module:
                dst = py_mod.get(node.module)
            if dst and dst != rel:
                file_imports[rel].add(dst)
                print(f"I\t{rel}\t{dst}\t{rel}:L{node.lineno}\tpy_ast")
            elif node.level and node.level > 0 and not node.module:
                base_parts = rel_dir.split('/') if rel_dir else []
                up = max(0, len(base_parts) - (node.level - 1))
                prefix = '.'.join(base_parts[:up])
                for a in node.names:
                    cand = (prefix + '.' + a.name) if prefix else a.name
                    d2 = py_mod.get(cand)
                    if d2 and d2 != rel:
                        file_imports[rel].add(d2)
                        print(f"I\t{rel}\t{d2}\t{rel}:L{node.lineno}\tpy_ast")

# Pass 2: exact AST call edges (require receiver/alias/class proof for attribute calls so importing
# an unrelated constant from a module NEVER turns `dummy.ping()` into exact test coverage!)
file_imported_names = {}
for rel, spref, tree in parsed:
    inames = {}  # local_name -> (dst_file, orig_name_or_None)
    rel_dir = os.path.dirname(rel)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                dst = py_mod.get(a.name)
                if dst and dst != rel:
                    local = a.asname or a.name.split('.')[0]
                    inames[local] = (dst, None)
        elif isinstance(node, ast.ImportFrom):
            dst = None
            if node.level and node.level > 0:
                base_parts = rel_dir.split('/') if rel_dir else []
                up = max(0, len(base_parts) - (node.level - 1))
                prefix = '.'.join(base_parts[:up])
                full_mod = (prefix + '.' + node.module) if (prefix and node.module) else (node.module or prefix)
                dst = py_mod.get(full_mod)
            elif node.module:
                dst = py_mod.get(node.module)
            if dst and dst != rel:
                for a in node.names:
                    local = a.asname or a.name
                    inames[local] = (dst, a.name)
    file_imported_names[rel] = inames

seen_calls = set()
def emit_calls(rel, src_sid, fn_node, cls_name, spref):
    imps = file_imports.get(rel, set())
    inames = file_imported_names.get(rel, {})
    # Track local variable -> class name bindings (`c = Calc()`, `c: Calc = ...`, `def f(c: Calc)`)
    var_cls = {}
    for arg in getattr(fn_node.args, 'args', []):
        if isinstance(arg.annotation, ast.Name):
            var_cls[arg.arg] = arg.annotation.id
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
            cname = None
            if isinstance(sub.value.func, ast.Name):
                cname = sub.value.func.id
            elif isinstance(sub.value.func, ast.Attribute):
                cname = sub.value.func.attr
            if cname:
                for tgt in sub.targets:
                    if isinstance(tgt, ast.Name):
                        var_cls[tgt.id] = cname
        elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
            if isinstance(sub.annotation, ast.Name):
                var_cls[sub.target.id] = sub.annotation.id

    for sub in ast.walk(fn_node):
        if not isinstance(sub, ast.Call): continue
        callee = None
        is_self = False
        recv_name = None
        if isinstance(sub.func, ast.Name):
            callee = sub.func.id
        elif isinstance(sub.func, ast.Attribute):
            callee = sub.func.attr
            if isinstance(sub.func.value, ast.Name):
                recv_name = sub.func.value.id
                is_self = recv_name in ('self', 'cls')
            elif isinstance(sub.func.value, ast.Call):
                if isinstance(sub.func.value.func, ast.Name):
                    recv_name = sub.func.value.func.id
                elif isinstance(sub.func.value.func, ast.Attribute):
                    recv_name = sub.func.value.func.attr
        if not callee or callee not in bare_syms: continue
        cands = bare_syms[callee]
        chosen = None
        conf = "exact"
        if is_self and cls_name:
            want = f"sym:{spref}::{cls_name}::{callee}"
            for r, sid in cands:
                if sid == want:
                    chosen = [sid]; break
        elif recv_name is not None:
            # Attribute call: require class/module proof (`Class().m()`, `c = Class(); c.m()`, `mod.fn()`)
            bound_cls = var_cls.get(recv_name, recv_name)
            # Check imported module or imported class match
            imp_info = inames.get(bound_cls) or inames.get(recv_name)
            matched = []
            if imp_info:
                dst_f, orig_n = imp_info
                dst_spref = dst_f.rsplit(".", 1)[0]
                for r, sid in cands:
                    if r != dst_f: continue
                    if orig_n is None:
                        if sid == f"sym:{dst_spref}::{callee}":
                            matched.append(sid)
                    elif f"::{orig_n}::{callee}" in sid:
                        matched.append(sid)
            else:
                for r, sid in cands:
                    if (r == rel or r in imps) and f"::{bound_cls}::{callee}" in sid:
                        matched.append(sid)
            if len(matched) == 1:
                chosen = matched
            else:
                # Unknown/unrelated receiver (e.g. `dummy.ping()` even if file imported a constant from dst)
                imp_hits = [sid for r, sid in cands if r in imps]
                if len(imp_hits) == 1:
                    chosen = imp_hits
                    conf = "inferred"
                elif len(cands) == 1:
                    chosen = [cands[0][1]]
                    conf = "inferred"
        else:
            # Direct function call `foo(...)`: exact if same-file or explicitly imported by name/module
            same = [sid for r, sid in cands if r == rel]
            if len(same) == 1:
                chosen = same
            else:
                imp_info = inames.get(callee)
                if imp_info:
                    dst_f, orig_n = imp_info
                    hits = [sid for r, sid in cands if r == dst_f and (orig_n is None or sid.endswith(f"::{orig_n}"))]
                    if len(hits) == 1:
                        chosen = hits
                if chosen is None:
                    imp_hits = [sid for r, sid in cands if r in imps]
                    if len(imp_hits) == 1:
                        chosen = imp_hits
                        conf = "inferred"
                    elif len(cands) == 1:
                        chosen = [cands[0][1]]
                        conf = "inferred"
        if chosen:
            for dst_sid in chosen:
                if dst_sid != src_sid and (src_sid, dst_sid) not in seen_calls:
                    seen_calls.add((src_sid, dst_sid))
                    print(f"C\t{src_sid}\t{rel}\t{dst_sid}\t{next((r for r, s in cands if s == dst_sid), rel)}\t{rel}:L{sub.lineno}\t{conf}")

for rel, spref, tree in parsed:
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            emit_calls(rel, f"sym:{spref}::{node.name}", node, None, spref)
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    emit_calls(rel, f"sym:{spref}::{node.name}::{sub.name}", sub, node.name, spref)
"#;
    let mut cmd = Command::new("python3");
    cmd.args(["-c", script, &root.to_string_lossy()]);
    let stdout = match run_cmd_bounded_with_stdin(cmd, Some(&stdin_list), Duration::from_secs(15)) {
        Ok((_, out)) => out,
        Err(e) => {
            facts.adapter_diagnostics.push(format!("python:ast(failed:{e})"));
            return;
        }
    };
    let mut added = 0usize;
    for line in stdout.lines() {
        let p: Vec<&str> = line.split('\t').collect();
        if p.first() == Some(&"S") && p.len() >= 6 {
            let rel = p[2];
            if existing_files.contains(rel) {
                let lno = p[3].parse::<usize>().unwrap_or(1);
                let is_pub = p[4] == "1";
                let cid = canonicalize_adapter_sym_id(p[1], rel, existing_files);
                facts.symbols.push((cid, rel.into(), lno, is_pub, p[5].into()));
                added += 1;
            }
        } else if p.first() == Some(&"I") && p.len() >= 5 {
            if existing_files.contains(p[1]) && existing_files.contains(p[2]) {
                facts.import_edges.push((p[1].into(), p[2].into(), p[3].into(), p[4].into()));
                added += 1;
            }
        } else if p.first() == Some(&"C") && p.len() >= 6 {
            if existing_files.contains(p[2]) && existing_files.contains(p[4]) {
                let src_id = canonicalize_adapter_sym_id(p[1], p[2], existing_files);
                let dst_id = canonicalize_adapter_sym_id(p[3], p[4], existing_files);
                let note = if p.get(6).copied() == Some("inferred") {
                    "inferred:py_ast_call".into()
                } else {
                    "py_ast_call".into()
                };
                facts.extra_edges.push((src_id, "calls".into(), dst_id, p[5].into(), note));
                added += 1;
            }
        }
    }
    if added > 0 {
        facts.toolchains_used.push(format!("python:ast(facts={added})"));
    }
}

fn harvest_go_packages(root: &Path, existing_files: &BTreeSet<String>, facts: &mut ToolchainFacts) {
    let mut cmd = Command::new("go");
    cmd.args([
        "list",
        "-f",
        "{{.ImportPath}}\t{{.Dir}}\t{{join .GoFiles \",\"}}\t{{join .Imports \",\"}}\t{{join .TestImports \",\"}}\t{{join .XTestImports \",\"}}",
        "./...",
    ])
    .current_dir(root);
    let stdout = match run_cmd_bounded(cmd, Duration::from_secs(15)) {
        Ok((_, out)) => out,
        Err(e) => {
            facts.adapter_diagnostics.push(format!("go:list(failed:{e})"));
            return;
        }
    };
    let canon_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let root_str = canon_root.to_string_lossy().to_string();
    let mut pkg_rep_file: BTreeMap<String, String> = BTreeMap::new();
    let mut raw_deps: Vec<(String, Vec<String>)> = Vec::new();

    for line in stdout.lines() {
        let p: Vec<&str> = line.split('\t').collect();
        if p.len() < 6 {
            continue;
        }
        let imp_path = p[0].to_string();
        let dir = p[1];
        let canon_dir = std::fs::canonicalize(dir).unwrap_or_else(|_| Path::new(dir).to_path_buf());
        let rel_dir = canon_dir
            .to_string_lossy()
            .strip_prefix(&root_str)
            .map(|s| s.trim_start_matches('/').replace('\\', "/"))
            .unwrap_or_default();
        // Exact package directory membership using GoFiles (never prefix-match child packages like `api/detail`!).
        let rep = p[2]
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|gf| if rel_dir.is_empty() { gf.to_string() } else { format!("{rel_dir}/{gf}") })
            .find(|cand| existing_files.contains(cand))
            .or_else(|| {
                existing_files
                    .iter()
                    .find(|f| {
                        f.ends_with(".go")
                            && !f.ends_with("_test.go")
                            && Path::new(f.as_str()).parent().map(|d| d.to_string_lossy().replace('\\', "/")).unwrap_or_default() == rel_dir
                    })
                    .cloned()
            });
        if let Some(rf) = rep {
            pkg_rep_file.insert(imp_path.clone(), rf);
            let mut imps: Vec<String> = Vec::new();
            for col in [p[3], p[4], p[5]] {
                imps.extend(col.split(',').filter(|s| !s.is_empty()).map(str::to_string));
            }
            raw_deps.push((imp_path, imps));
        }
    }
    let mut edges_added = 0usize;
    if !pkg_rep_file.is_empty() {
        for (src_pkg, imps) in raw_deps {
            if let Some(sf) = pkg_rep_file.get(&src_pkg) {
                for dst_pkg in imps {
                    if let Some(df) = pkg_rep_file.get(&dst_pkg) {
                        if sf != df {
                            facts.import_edges.push((
                                sf.clone(),
                                df.clone(),
                                format!("{sf}:L1"),
                                format!("go_pkg:{dst_pkg}"),
                            ));
                            edges_added += 1;
                        }
                    }
                }
            }
        }
        facts.toolchains_used.push(format!("go:list(pkgs={},deps={edges_added})", pkg_rep_file.len()));
    }
}

fn global_sym_prefix(rel: &str, existing_files: &BTreeSet<String>) -> String {
    let p = Path::new(rel);
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("file");
    let count = existing_files
        .iter()
        .filter(|f| Path::new(f.as_str()).file_stem().and_then(|s| s.to_str()) == Some(stem))
        .count();
    if count > 1 {
        match rel.rsplit_once('.') {
            Some((base, _)) if !base.is_empty() => base.to_string(),
            _ => rel.to_string(),
        }
    } else {
        stem.to_string()
    }
}

fn canonicalize_adapter_sym_id(raw_id: &str, rel: &str, existing_files: &BTreeSet<String>) -> String {
    let suffix = raw_id
        .strip_prefix("sym:")
        .and_then(|rest| rest.split_once("::").map(|(_, s)| s))
        .unwrap_or(raw_id);
    let spref = global_sym_prefix(rel, existing_files);
    format!("sym:{spref}::{suffix}")
}

fn harvest_ts_pinned_compiler(root: &Path, pinned_ts_path: &str, existing_files: &BTreeSet<String>, facts: &mut ToolchainFacts) {
    let script = r#"
const fs = require('fs'), path = require('path');
let ts;
try { ts = require(process.argv[2]); } catch (e) { process.stderr.write(String(e)); process.exit(2); }
if (!ts || !ts.sys || typeof ts.findConfigFile !== 'function') { process.stderr.write('incompatible_ts_api'); process.exit(3); }
const root = process.argv[1];
const indexed = new Set(fs.readFileSync(0, 'utf8').split('\n'));
let unreadable = 0, parseErrors = 0;
const cfgPath = ts.findConfigFile(root, ts.sys.fileExists, 'tsconfig.json');
if (!cfgPath) process.exit(0);
const cfg = ts.readConfigFile(cfgPath, ts.sys.readFile);
const parsed = ts.parseJsonConfigFileContent(cfg.config, ts.sys, path.dirname(cfgPath));
const host = ts.createCompilerHost(parsed.options);
// Stay within the scanned tree. Never silently lose late-sorting packages.
for (const file of parsed.fileNames || []) {
  const rel = path.relative(root, file).replace(/\\/g, '/');
  if (!indexed.has(rel) || rel.startsWith('..') || rel.includes('node_modules')) continue;
  let txt;
  try { txt = fs.readFileSync(file, 'utf8'); } catch { unreadable++; continue; }
  const sf = ts.createSourceFile(file, txt, ts.ScriptTarget.Latest, true);
  if (sf.parseDiagnostics.length) { parseErrors++; continue; }
  const stem = path.basename(rel, path.extname(rel));
  // Preserve existing top-level anchors. When overloads share an ID,
  // index the implementation separately instead of moving old anchors.
  const has = (n, kind) => !!n.modifiers?.some(m => m.kind === kind);
  function collect(node, prefix, visible) {
    const isExp = visible && has(node, ts.SyntaxKind.ExportKeyword);
    if (!node.name || !ts.isIdentifier(node.name)) return;
    const name = node.name.text;
    const key = prefix + name;
    const at = n => sf.getLineAndCharacterOfPosition(n.name.getStart()).line + 1;
    const emit = (k, n, pub) => console.log(`S\tsym:${stem}::${k}\t${rel}\t${at(n)}\t${pub ? 1 : 0}\t${k}`);
    if (isExp) {
      if (!prefix) {
        const lno = sf.getLineAndCharacterOfPosition(node.getStart()).line + 1;
        console.log(`S\tsym:${stem}::${name}\t${rel}\t${lno}\t1\texport ${name}`);
      } else if (!ts.isFunctionDeclaration(node) || node.body) {
        emit(key, node, true);
      }
      if (!prefix && ts.isFunctionDeclaration(node) && node.body) {
        console.log(`S\tsym:${stem}::${key}\t${rel}\t${at(node)}\t1\tts_implementation`);
      }
    }
    if (ts.isClassDeclaration(node)) {
      for (const m of node.members) {
        if (!ts.isMethodDeclaration(m) || !m.body || !ts.isIdentifier(m.name)) continue;
        const pub = isExp && !has(m, ts.SyntaxKind.PrivateKeyword) && !has(m, ts.SyntaxKind.ProtectedKeyword);
        const owner = has(m, ts.SyntaxKind.StaticKeyword) ? 'static::' : '';
        emit(key + '::' + owner + m.name.text, m, pub);
      }
    } else if (ts.isModuleDeclaration(node) && node.body && ts.isModuleBlock(node.body)) {
      for (const stmt of node.body.statements) collect(stmt, key + '::', isExp);
    }
  }
  sf.forEachChild(node => {
    collect(node, '', true);
    const lno = sf.getLineAndCharacterOfPosition(node.getStart()).line + 1;
    const spec = (ts.isImportDeclaration(node) || ts.isExportDeclaration(node)) && node.moduleSpecifier && ts.isStringLiteral(node.moduleSpecifier)
      ? node.moduleSpecifier.text : null;
    if (spec) {
      const resolved = ts.resolveModuleName(spec, file, parsed.options, host);
      const rf = resolved && resolved.resolvedModule && resolved.resolvedModule.resolvedFileName;
      if (rf && !rf.includes('node_modules')) {
        const drel = path.relative(root, rf).replace(/\\/g, '/');
        if (!drel.startsWith('..') && drel !== rel) {
          console.log(`I\t${rel}\t${drel}\t${rel}:L${lno}\tts_ast`);
        }
      }
    }
  });
}
if (unreadable || parseErrors) console.log(`D\t${unreadable}\t${parseErrors}`);
"#;
    let mut cmd = Command::new("node");
    cmd.args(["-e", script, &root.to_string_lossy(), pinned_ts_path]);
    let mut indexed = String::new();
    for rel in existing_files {
        if !rel.contains(['\n', '\r', '\t']) {
            indexed.push_str(rel);
            indexed.push('\n');
        }
    }
    let stdout = match run_cmd_bounded_with_stdin(cmd, Some(&indexed), Duration::from_secs(15)) {
        Ok((_, out)) => out,
        Err(e) => {
            facts.adapter_diagnostics.push(format!("ts:pinned(failed:{e})"));
            return;
        }
    };
    let mut added = 0usize;
    for line in stdout.lines() {
        let p: Vec<&str> = line.split('\t').collect();
        if let ["D", unreadable, errors] = p.as_slice() {
            facts.adapter_diagnostics.push(format!("ts:partial(unreadable={unreadable},parse_errors={errors})"));
        } else if p.first() == Some(&"S") && p.len() >= 6 && existing_files.contains(p[2]) {
            let lno = p[3].parse::<usize>().unwrap_or(1);
            let cid = canonicalize_adapter_sym_id(p[1], p[2], existing_files);
            facts.symbols.push((cid, p[2].into(), lno, p[4] == "1", p[5].into()));
            added += 1;
        } else if p.first() == Some(&"I") && p.len() >= 5 && existing_files.contains(p[1]) && existing_files.contains(p[2]) {
            facts.import_edges.push((p[1].into(), p[2].into(), p[3].into(), p[4].into()));
            added += 1;
        }
    }
    if added > 0 {
        facts.toolchains_used.push(format!("ts:pinned(facts={added})"));
    }
}

/// Apply harvested native toolchain facts cleanly into `g` (deduplicating edges and promoting public symbols).
/// Returns `(merged_syms, merged_imports, merged_calls)`.
pub fn merge_toolchain_facts(g: &mut OntologyGraph, facts: &ToolchainFacts) -> (usize, usize, usize) {
    let mut merged_syms = 0usize;
    let mut merged_imports = 0usize;
    let mut merged_calls = 0usize;
    if facts.toolchains_used.is_empty() {
        g.meta.remove("native_toolchains");
    } else {
        g.meta.insert("native_toolchains".into(), facts.toolchains_used.join(","));
    }
    if facts.adapter_diagnostics.is_empty() {
        g.meta.remove("adapter_diagnostics");
    } else {
        g.meta.insert("adapter_diagnostics".into(), facts.adapter_diagnostics.join("; "));
    }
    for (sym_id, rel, lno, is_pub, sig) in &facts.symbols {
        // The scanner can already have an overload signature or a
        // same-named namespace function under the unqualified key.
        let implementation;
        let sym_id = if sig == "ts_implementation" {
            let Some(existing) = g.nodes.get(sym_id) else { continue };
            if existing.anchor == format!("{rel}:L{lno}") { continue; }
            let Some((owner, name)) = sym_id.rsplit_once("::") else { continue };
            implementation = format!("{owner}::implementation::{name}");
            &implementation
        } else {
            sym_id
        };
        let existed = g.nodes.contains_key(sym_id);
        let entry = g.nodes.entry(sym_id.clone()).or_insert_with(|| Node {
            id: sym_id.clone(),
            kind: "symbol".into(),
            value: format!("{rel}:L{lno}"),
            anchor: format!("{rel}:L{lno}"),
            date: String::new(),
            status: "VERIFIED".into(),
            proof: if *is_pub { "PUBLIC_ENTRY".into() } else { String::new() },
            hash: String::new(),
        });
        if !existed {
            merged_syms += 1;
        }
        if *is_pub && !entry.proof.contains("PUBLIC_ENTRY") {
            entry.proof = if entry.proof.is_empty() {
                "PUBLIC_ENTRY".into()
            } else {
                format!("{}|PUBLIC_ENTRY", entry.proof)
            };
        }
        if entry.value.is_empty() {
            entry.value = format!("{rel}:L{lno} ({sig})");
        }
    }
    let mut existing_edge_idx: std::collections::HashMap<(String, String, String), usize> = g
        .edges
        .iter()
        .enumerate()
        .map(|(idx, e)| ((e.src.clone(), e.rel.clone(), e.dst.clone()), idx))
        .collect();
    for (sf, df, anchor, note) in &facts.import_edges {
        let key = (format!("file:{sf}"), "imports".into(), format!("file:{df}"));
        if !existing_edge_idx.contains_key(&key) {
            let idx = g.edges.len();
            g.edges.push(Edge {
                src: key.0.clone(),
                rel: key.1.clone(),
                dst: key.2.clone(),
                anchor: anchor.clone(),
                note: note.clone(),
                raw_code: true,
            });
            existing_edge_idx.insert(key, idx);
            merged_imports += 1;
        }
    }
    for (src, rel, dst, anchor, note) in &facts.extra_edges {
        let key = (src.clone(), rel.clone(), dst.clone());
        if let Some(&idx) = existing_edge_idx.get(&key) {
            // If Pass 2 scanner emitted an `inferred:` or `ambiguous(...)` edge and native AST proved it exact, upgrade the edge!
            if (g.edges[idx].note.starts_with("inferred:") || g.edges[idx].note.starts_with("ambiguous("))
                && !note.starts_with("inferred:")
            {
                g.edges[idx].note = note.clone();
                g.edges[idx].anchor = anchor.clone();
            }
        } else {
            if key.1 == "calls" {
                merged_calls += 1;
            }
            let idx = g.edges.len();
            g.edges.push(Edge {
                src: key.0.clone(),
                rel: key.1.clone(),
                dst: key.2.clone(),
                anchor: anchor.clone(),
                note: note.clone(),
                raw_code: true,
            });
            existing_edge_idx.insert(key, idx);
        }
    }
    (merged_syms, merged_imports, merged_calls)
}

/// Speculative links aid exploration but are neither call coverage nor priority dependencies.
pub fn speculative_call(e: &crate::Edge) -> bool {
    e.rel == "calls" && (e.note.starts_with("ambiguous(") || e.note.starts_with("inferred:"))
}

/// Compute scale-invariant graph cut around `core_files`:
/// - `outside_boundaries`: files OUTSIDE `core_files` connected by `imports`, `calls`, or `async_boundary`
/// - `untested_public_entries`: `PUBLIC_ENTRY` symbols in `core_files` with 0 observed test callers
///   (including BOTH `tests/*` files AND inline `#[cfg(test)]`/`#[test]` symbols in the same file!)
/// - `async_boundaries`: `async_boundary` edges touching `core_files`
pub fn compute_boundary_cut(g: &OntologyGraph, core_files: &BTreeSet<String>, is_test_fn: impl Fn(&str) -> bool) -> BoundaryCutReport {
    let mut rep = BoundaryCutReport {
        core_files: core_files.iter().cloned().collect(),
        ..Default::default()
    };
    if core_files.is_empty() {
        return rep;
    }

    let mut sym_file: BTreeMap<&str, String> = BTreeMap::new();
    let mut test_syms: BTreeSet<&str> = BTreeSet::new();
    let mut pub_syms_in_core: Vec<(&str, String)> = Vec::new();
    for n in g.nodes.values() {
        if n.kind == "symbol" {
            let base = n.anchor.split(":L").next().unwrap_or(&n.anchor).to_string();
            sym_file.insert(n.id.as_str(), base.clone());
            if is_test_fn(&base) || n.proof.contains("TEST_FN") {
                test_syms.insert(n.id.as_str());
            }
            if core_files.contains(&base)
                && !is_test_fn(&base)
                && !n.proof.contains("TEST_FN")
                && n.proof.contains("PUBLIC_ENTRY")
            {
                pub_syms_in_core.push((n.id.as_str(), n.anchor.clone()));
            }
        }
    }

    let mut test_called_syms: BTreeSet<&str> = BTreeSet::new();
    for e in &g.edges {
        if e.rel == "calls" && !speculative_call(e) {
            let src_is_test = test_syms.contains(e.src.as_str())
                || is_test_fn(
                    sym_file
                        .get(e.src.as_str())
                        .map(String::as_str)
                        .unwrap_or_else(|| e.anchor.split(":L").next().unwrap_or("")),
                );
            if src_is_test {
                test_called_syms.insert(e.dst.as_str());
            }
        }
    }
    for (sid, anc) in pub_syms_in_core {
        if !test_called_syms.contains(sid) {
            rep.untested_public_entries.push(format!("{sid} ({anc})"));
        }
    }
    rep.untested_public_entries.sort();

    let mut outside_reasons: BTreeMap<String, (usize, BTreeSet<String>)> = BTreeMap::new();
    let mut async_seen: BTreeSet<String> = BTreeSet::new();
    let mut tentative = BTreeMap::<String, usize>::new();

    for e in &g.edges {
        if e.rel == "imports" {
            let sf = e.src.strip_prefix("file:").unwrap_or(&e.src);
            let df = e.dst.strip_prefix("file:").unwrap_or(&e.dst);
            if core_files.contains(sf) && !core_files.contains(df) && g.anchors.contains_key(df) {
                let entry = outside_reasons.entry(df.to_string()).or_default();
                entry.0 += 1;
                entry.1.insert(format!("imported_by:{sf}"));
            } else if core_files.contains(df) && !core_files.contains(sf) && g.anchors.contains_key(sf) {
                let entry = outside_reasons.entry(sf.to_string()).or_default();
                entry.0 += 1;
                entry.1.insert(format!("imports:{df}"));
            }
        } else if e.rel == "calls" {
            let sf = sym_file.get(e.src.as_str()).map(String::as_str).unwrap_or("");
            let df = sym_file.get(e.dst.as_str()).map(String::as_str).unwrap_or("");
            if !sf.is_empty() && !df.is_empty() && sf != df {
                if speculative_call(e) {
                    if core_files.contains(sf) != core_files.contains(df) {
                        let other = if core_files.contains(sf) { df } else { sf };
                        *tentative.entry(other.to_string()).or_default() += 1;
                    }
                    continue;
                }
                if core_files.contains(sf) && !core_files.contains(df) {
                    let entry = outside_reasons.entry(df.to_string()).or_default();
                    entry.0 += 1;
                    entry.1.insert("callee".into());
                } else if core_files.contains(df) && !core_files.contains(sf) {
                    let entry = outside_reasons.entry(sf.to_string()).or_default();
                    entry.0 += 1;
                    entry.1.insert("caller".into());
                }
            }
        } else if e.rel == "references" {
            let sf = sym_file.get(e.src.as_str()).map(String::as_str).unwrap_or("");
            let df = sym_file.get(e.dst.as_str()).map(String::as_str).unwrap_or("");
            if !sf.is_empty() && !df.is_empty() && sf != df {
                if core_files.contains(sf) && !core_files.contains(df) {
                    let entry = outside_reasons.entry(df.to_string()).or_default();
                    entry.0 += 1;
                    entry.1.insert("ref".into());
                } else if core_files.contains(df) && !core_files.contains(sf) {
                    let entry = outside_reasons.entry(sf.to_string()).or_default();
                    entry.0 += 1;
                    entry.1.insert("ref_by".into());
                }
            }
        } else if e.rel == "async_boundary" {
            let sf = e.src.strip_prefix("file:").unwrap_or(&e.src);
            let df = e.dst.strip_prefix("file:").unwrap_or(&e.dst);
            let touches = core_files.contains(sf) || core_files.contains(df);
            if touches {
                let desc = format!("{} --async_boundary({})--> {} [{}]", sf, e.note, df, e.anchor);
                if async_seen.insert(desc.clone()) {
                    rep.async_boundaries.push(desc);
                }
                if core_files.contains(sf) && !core_files.contains(df) && g.anchors.contains_key(df) {
                    let entry = outside_reasons.entry(df.to_string()).or_default();
                    entry.0 += 1;
                    entry.1.insert(format!("async:{}", e.note));
                } else if core_files.contains(df) && !core_files.contains(sf) && g.anchors.contains_key(sf) {
                    let entry = outside_reasons.entry(sf.to_string()).or_default();
                    entry.0 += 1;
                    entry.1.insert(format!("async:{}", e.note));
                }
            }
        }
    }

    // Crystal #16: deterministic bounded 2-hop shared-hub expansion (core -> hub <- outside_sibling).
    // Only traverse specific hubs (fan-out <= 12) so ubiquitous utility/type hubs don't flood the cut.
    let one_hop_files: BTreeSet<String> = outside_reasons.keys().cloned().collect();
    if !one_hop_files.is_empty() {
        let mut hub_neighbors: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for e in &g.edges {
            let (sf, df) = if e.rel == "imports" || e.rel == "async_boundary" {
                (
                    e.src.strip_prefix("file:").unwrap_or(&e.src),
                    e.dst.strip_prefix("file:").unwrap_or(&e.dst),
                )
            } else if (e.rel == "calls" && !speculative_call(e)) || e.rel == "references" {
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
            if one_hop_files.contains(sf) && !core_files.contains(df) && !one_hop_files.contains(df) && g.anchors.contains_key(df) {
                hub_neighbors.entry(sf.to_string()).or_default().insert(df.to_string());
            } else if one_hop_files.contains(df) && !core_files.contains(sf) && !one_hop_files.contains(sf) && g.anchors.contains_key(sf) {
                hub_neighbors.entry(df.to_string()).or_default().insert(sf.to_string());
            }
        }
        let mut two_hop_added: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for (hub, sibs) in hub_neighbors {
            if sibs.len() > 12 {
                continue;
            }
            for sib in sibs {
                two_hop_added.entry(sib).or_default().insert(hub.clone());
            }
        }
        for (sib, hubs) in two_hop_added {
            let entry = outside_reasons.entry(sib).or_default();
            entry.0 += 1;
            for h in hubs.into_iter().take(2) {
                entry.1.insert(format!("2hop_via:{h}"));
            }
        }
    }

    let mut outside: Vec<(String, usize, String)> = outside_reasons
        .into_iter()
        .map(|(f, (cnt, rs))| {
            let summary = rs.into_iter().take(3).collect::<Vec<_>>().join(",");
            (f, cnt, summary)
        })
        .collect();
    outside.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    // Never let frequency of ambiguous names outrank even a single concrete dependency.
    let confirmed: BTreeSet<_> = outside.iter().map(|entry| &entry.0).collect();
    let mut tail: Vec<_> = tentative.into_iter()
        .filter(|(path, _)| !confirmed.contains(path))
        .map(|(path, count)| (path, count, "possible_call".into()))
        .collect();
    tail.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    outside.extend(tail);
    rep.outside_boundaries = outside;
    rep
}

#[cfg(test)]
mod ts_index_tests {
    use super::*;

    #[test]
    fn retain_existing_anchor_when_implementation_is_later() {
        let mut graph = OntologyGraph::default();
        let mut facts = ToolchainFacts::default();
        for (line, source) in [(3, "export api"), (7, "ts_implementation")] {
            facts.symbols.push(("sym:foo::api".into(), "foo.ts".into(), line, true, source.into()));
        }
        assert_eq!(merge_toolchain_facts(&mut graph, &facts).0, 2);
        assert_eq!(graph.nodes["sym:foo::api"].anchor, "foo.ts:L3");
        assert_eq!(graph.nodes["sym:foo::implementation::api"].anchor, "foo.ts:L7");
        assert_eq!(merge_toolchain_facts(&mut graph, &facts).0, 0);
    }

    #[test]
    #[ignore = "requires ONTO_TS_COMPILER pointing at a trusted external TypeScript compiler"]
    fn pinned_compiler_indexes_late_files_and_scoped_methods() {
        let ts = std::env::var("ONTO_TS_COMPILER").unwrap();
        let root = std::env::temp_dir().join(format!("onto-ts-late-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir(&root).unwrap();
        std::fs::write(root.join("tsconfig.json"), "{}").unwrap();
        std::fs::write(root.join("hidden.ts"), "export class Hidden {}").unwrap();
        let mut files = BTreeSet::new();
        for i in 0..405 {
            let file = format!("a{i}.ts");
            std::fs::write(root.join(&file), "export {};").unwrap();
            files.insert(file);
        }
        std::fs::write(root.join("z.ts"), concat!(
            "export class View {\n",
            "  show() {}\n",
            "  private helper() {}\n",
            "  protected compute() {}\n",
            "}\n",
            "export namespace Api { export function show() {} }\n",
            "export function call(x: number): number;\n",
            "export function call(x: number) { return x; }\n",
        )).unwrap();
        files.insert("z.ts".into());
        let mut facts = ToolchainFacts::default();
        harvest_ts_pinned_compiler(&root, &ts, &files, &mut facts);
        std::fs::remove_dir_all(root).unwrap();
        assert!(facts.adapter_diagnostics.is_empty(), "{facts:?}");
        let mut graph = OntologyGraph::default();
        merge_toolchain_facts(&mut graph, &facts);
        assert!(graph.nodes.values().all(|n| n.anchor.starts_with("z.ts:L")));
        for (name, line, public) in [
            ("View::show", 2, true), ("View::helper", 3, false), ("View::compute", 4, false),
            ("Api::show", 6, true), ("call", 7, true), ("implementation::call", 8, true),
        ] {
            let n = &graph.nodes[&format!("sym:z::{name}")];
            assert_eq!(n.anchor, format!("z.ts:L{line}"));
            assert_eq!(n.proof.contains("PUBLIC_ENTRY"), public);
        }
    }

    #[test]
    fn compute_boundary_cut_expands_bounded_two_hop_shared_hubs() {
        let mut g = OntologyGraph::default();
        for f in ["campaign.ts", "account.ts", "tag.ts"] {
            g.anchors.insert(f.into(), crate::store::Anchor {
                id: f.into(),
                path: f.into(),
                raw_date: String::new(),
                iso_date: String::new(),
            });
        }
        g.edges.push(crate::store::Edge {
            src: "file:campaign.ts".into(),
            rel: "imports".into(),
            dst: "file:account.ts".into(),
            anchor: "campaign.ts:L1".into(),
            note: String::new(),
            raw_code: false,
        });
        g.edges.push(crate::store::Edge {
            src: "file:tag.ts".into(),
            rel: "imports".into(),
            dst: "file:account.ts".into(),
            anchor: "tag.ts:L1".into(),
            note: String::new(),
            raw_code: false,
        });
        let core: BTreeSet<String> = ["campaign.ts".into()].into_iter().collect();
        let rep = compute_boundary_cut(&g, &core, |_| false);
        assert!(rep.outside_boundaries.iter().any(|(f, _, r)| f == "account.ts" && r.contains("imported_by:campaign.ts")));
        assert!(
            rep.outside_boundaries.iter().any(|(f, _, r)| f == "tag.ts" && r.contains("2hop_via:account.ts")),
            "2-hop shared hub sibling tag.ts must appear in boundary cut: {:?}",
            rep.outside_boundaries
        );
    }
}
