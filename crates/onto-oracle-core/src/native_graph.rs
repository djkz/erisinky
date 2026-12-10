//! Native toolchain AST/graph adapters + scale-invariant hidden-boundary, public-entry,
//! non-optional struct-field taint, and explicit async/concurrency boundary extraction.
//!
//! Zero external crate dependencies: compiles into the single 1.5 MB static `onto-oracle` binary.
//! When running on a local workspace directory (`SourceView::host_root() == Some(root)`),
//! automatically invokes available native language tools (`cargo metadata`, `python3 -c 'import ast'`,
//! `go list -json`, `node`+`typescript`) to enrich the ontology graph with compiler-grade facts,
//! while remaining 100% deterministic and self-contained on Docker / in-memory `SourceView`s.

use crate::store::{Edge, Node, OntologyGraph};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

/// Structured facts harvested from native toolchain adapters (optional enrichment layer).
#[derive(Default, Debug)]
pub struct ToolchainFacts {
    pub toolchains_used: Vec<String>,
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
    /// `(outside_file, edge_count, reasons_summary)`
    pub outside_boundaries: Vec<(String, usize, String)>,
    /// Public entry symbols inside `core_files` with `direct_test_callers == 0`.
    pub untested_public_entries: Vec<String>,
    /// Async/thread/channel/lock boundary edges touching `core_files`.
    pub async_boundaries: Vec<String>,
}

/// Normalize mount/leading prefixes (`/app/`, `/workspace/`, `/work/`, `./`, `/`) on an anchor path.
pub fn normalize_anchor_path(raw: &str) -> String {
    let mut s = raw.trim();
    for prefix in ["/app/", "/workspace/", "/work/", "./"] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
        }
    }
    s.trim_start_matches('/').to_string()
}

/// True if a struct field declaration line uses an optional or neutral sentinel type/default
/// (e.g. `std::optional<T>`, `Option<T>`, `Optional[T]`, `| undefined`, `| null`, `= None`,
/// `= nullptr`, `= null`, `::max()`, `MAX`).
pub fn is_optional_or_neutral_field_decl(line: &str) -> bool {
    let low = line.to_ascii_lowercase();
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
        || low.contains("_max")
        || low.contains("u64::max")
        || low.contains("usize::max")
        || low.contains("int64_max")
        || low.contains("uint64_max")
}

/// Detect whether a symbol declaration line in `rel` (with extension `ext`) is a public API entry point.
pub fn is_public_entry_line(rel: &str, ext: &str, line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() || t.starts_with("//") || t.starts_with('#') || t.starts_with('*') {
        return false;
    }
    match ext {
        "rs" => {
            (t.starts_with("pub fn ")
                || t.starts_with("pub async fn ")
                || t.starts_with("pub unsafe fn ")
                || t.starts_with("pub struct ")
                || t.starts_with("pub enum ")
                || t.starts_with("pub trait "))
                && !t.starts_with("pub(crate)")
                && !t.starts_with("pub(super)")
        }
        "h" | "hpp" | "hh" => {
            // Public C/C++ header declarations: structs, classes, and non-static functions/methods.
            if t.starts_with("struct ") || t.starts_with("class ") {
                !t.ends_with(';')
            } else if t.contains('(') && !t.starts_with("if ") && !t.starts_with("for ") && !t.starts_with("while ") {
                !t.starts_with("private:") && !t.starts_with("protected:")
            } else {
                false
            }
        }
        "go" => {
            if let Some(rest) = t.strip_prefix("func ") {
                // Method receiver: `func (r *Recv) ExportedName(` or free `func ExportedName(`
                let name_start = if rest.starts_with('(') {
                    rest.find(')').map(|i| rest[i + 1..].trim_start()).unwrap_or("")
                } else {
                    rest.trim_start()
                };
                name_start.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            } else if let Some(rest) = t.strip_prefix("type ") {
                rest.trim_start().chars().next().is_some_and(|c| c.is_ascii_uppercase())
            } else {
                false
            }
        }
        "ts" | "tsx" | "js" | "jsx" | "mjs" => {
            t.starts_with("export function ")
                || t.starts_with("export async function ")
                || t.starts_with("export class ")
                || t.starts_with("export interface ")
                || t.starts_with("export type ")
                || t.starts_with("export const ")
        }
        "py" => {
            // Top-level non-underscore functions/classes in non-test Python modules.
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
/// Returns `(tag, resource_key, line_no, snippet)` where `resource_key` names the shared
/// channel, mutex, thread/task handle, or queue so producer/consumer sides link across files.
pub fn extract_async_interactions(ext: &str, txt: &str) -> Vec<(String, String, usize, String)> {
    let mut out = Vec::new();
    for (idx, line) in txt.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with('#') || t.starts_with('*') {
            continue;
        }
        let lno = idx + 1;
        let snip: String = t.chars().take(100).collect();

        // 1. Thread / task / goroutine spawn
        let spawn = match ext {
            "rs" => t.contains("thread::spawn") || t.contains("tokio::spawn") || t.contains("spawn_blocking"),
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

        // 2. Channel / queue send & receive (explicit producer <-> consumer edges!)
        let is_send = t.contains(".send(") || t.contains(".try_send(") || t.contains(".put_nowait(") || t.contains(".push_back(");
        let is_recv = t.contains(".recv(")
            || t.contains(".try_recv(")
            || t.contains(".recv_timeout(")
            || t.contains(".try_iter(")
            || t.contains(".get_nowait(")
            || (ext == "go" && t.contains("<-"));
        if is_send {
            if let Some(res) = extract_receiver_ident(t, &[".send(", ".try_send(", ".put_nowait(", ".push_back("]) {
                out.push(("CHAN_SEND".into(), res, lno, snip.clone()));
            }
        }
        if is_recv {
            if let Some(res) = extract_receiver_ident(
                t,
                &[".recv(", ".try_recv(", ".recv_timeout(", ".try_iter(", ".get_nowait("],
            ) {
                out.push(("CHAN_RECV".into(), res, lno, snip.clone()));
            }
        }

        // 3. Shared lock / atomic state access
        let is_lock = t.contains(".lock()")
            || t.contains(".read()")
            || t.contains(".write()")
            || t.contains("lock_guard")
            || t.contains("unique_lock")
            || t.contains(".Lock()")
            || t.contains(".RLock()")
            || t.contains("async with ")
            || t.contains("AtomicBool")
            || t.contains("AtomicU64")
            || t.contains("AtomicUsize");
        if is_lock {
            if let Some(res) = extract_receiver_ident(t, &[".lock()", ".read()", ".write()", ".Lock()", ".RLock()"]) {
                out.push(("LOCK".into(), res, lno, snip));
            } else if t.contains("lock_guard") || t.contains("unique_lock") {
                if let Some(res) = infer_resource_ident(t) {
                    out.push(("LOCK".into(), res, lno, snip));
                }
            }
        }
    }
    out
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
            if ident.len() >= 2 && !matches!(ident.as_str(), "self" | "this" | "let" | "mut" | "return") {
                return Some(ident);
            }
        }
    }
    None
}

fn infer_resource_ident(line: &str) -> Option<String> {
    for kw in ["inbox", "stash", "queue", "events", "inputs", "channel", "mutex", "lock", "state", "shared", "jobs"] {
        if line.to_ascii_lowercase().contains(kw) {
            return Some(kw.to_string());
        }
    }
    None
}

/// Harvest native toolchain graph facts when running on a local filesystem workspace.
/// Fast, fail-soft: if a compiler/runtime isn't installed or returns nonzero, silently skips it.
pub fn harvest_native_toolchains(root: &Path, existing_files: &BTreeSet<String>) -> ToolchainFacts {
    let mut facts = ToolchainFacts::default();
    if !root.is_dir() {
        return facts;
    }

    // 1. Rust workspace crate-dependency graph via `cargo metadata --no-deps --format-version 1`
    if root.join("Cargo.toml").exists() {
        harvest_rust_cargo_metadata(root, existing_files, &mut facts);
    }

    // 2. Python exact stdlib `ast` extraction via `python3` (only if repo contains `.py` files)
    let py_files: Vec<&String> = existing_files.iter().filter(|f| f.ends_with(".py")).collect();
    if !py_files.is_empty() && py_files.len() <= 250 {
        harvest_python_ast(root, existing_files, &mut facts);
    }

    // 3. Go exact package import graph via `go list -json ./...`
    if root.join("go.mod").exists() {
        harvest_go_packages(root, existing_files, &mut facts);
    }

    // 4. TypeScript compiler API (`require('typescript')`) if installed locally in node_modules
    if root.join("tsconfig.json").exists() || root.join("package.json").exists() {
        harvest_ts_compiler_api(root, existing_files, &mut facts);
    }

    facts
}

fn harvest_rust_cargo_metadata(root: &Path, existing_files: &BTreeSet<String>, facts: &mut ToolchainFacts) {
    let Ok(out) = Command::new("cargo")
        .args(["metadata", "--no-deps", "--format-version", "1"])
        .current_dir(root)
        .output()
    else {
        return;
    };
    if !out.status.success() {
        return;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    // Zero-dep lightweight extraction of workspace package names -> manifest_path & local path deps.
    let canon_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let root_str = canon_root.to_string_lossy().to_string();

    // Map crate name -> crate entry file relative to root (e.g. `crates/kernel/src/lib.rs`).
    let mut pkg_entry: BTreeMap<String, String> = BTreeMap::new();
    let mut pkg_deps: Vec<(String, String)> = Vec::new();

    // Split on `"manifest_path":` blocks (each package in `packages` array has one).
    let chunks: Vec<&str> = text.split("\"manifest_path\":").collect();
    for ch in chunks.iter().skip(1) {
        let Some(mpath) = extract_first_json_str(ch) else { continue };
        let Some(rel_manifest) = mpath
            .strip_prefix(&root_str)
            .map(|s| s.trim_start_matches('/').to_string())
        else {
            continue;
        };
        let pkg_dir = Path::new(&rel_manifest)
            .parent()
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default();
        let cand_lib = if pkg_dir.is_empty() { "src/lib.rs".into() } else { format!("{pkg_dir}/src/lib.rs") };
        let cand_main = if pkg_dir.is_empty() { "src/main.rs".into() } else { format!("{pkg_dir}/src/main.rs") };
        let entry = if existing_files.contains(&cand_lib) {
            cand_lib
        } else if existing_files.contains(&cand_main) {
            cand_main
        } else {
            continue;
        };
        // Package name appears right before `"manifest_path"` in the previous chunk; also in `"targets"` `"name"`.
        let prev = chunks[chunks.iter().position(|x| std::ptr::eq(*x, *ch)).unwrap_or(1) - 1];
        let pkg_name = prev
            .rsplit("\"name\":")
            .next()
            .and_then(extract_first_json_str)
            .unwrap_or_default();
        if pkg_name.is_empty() {
            continue;
        }
        pkg_entry.insert(pkg_name.clone(), entry);
        // Local path dependencies inside `"dependencies":[...]` mention `"path":"<root>/..."`
        if let Some(deps_start) = ch.find("\"dependencies\":[") {
            let deps_slice = &ch[deps_start..];
            if let Some(deps_end) = deps_slice.find("],\"targets\"") {
                let block = &deps_slice[..deps_end];
                for dep_piece in block.split("\"name\":").skip(1) {
                    if let Some(dname) = extract_first_json_str(dep_piece) {
                        if dep_piece.contains("\"path\":\"") {
                            pkg_deps.push((pkg_name.clone(), dname));
                        }
                    }
                }
            }
        }
    }

    if !pkg_entry.is_empty() {
        facts.toolchains_used.push("rust:cargo-metadata".into());
        for (src_pkg, dst_pkg) in pkg_deps {
            if let (Some(sf), Some(df)) = (pkg_entry.get(&src_pkg), pkg_entry.get(&dst_pkg)) {
                if sf != df {
                    facts.import_edges.push((
                        sf.clone(),
                        df.clone(),
                        format!("{sf}:L1"),
                        format!("cargo_dep:{src_pkg}->{dst_pkg}"),
                    ));
                }
            }
        }
    }
}

fn extract_first_json_str(s: &str) -> Option<String> {
    let trimmed = s.trim_start();
    let rest = trimmed.strip_prefix('"')?;
    let mut out = String::new();
    let mut esc = false;
    for c in rest.chars() {
        if esc {
            out.push(c);
            esc = false;
        } else if c == '\\' {
            esc = true;
        } else if c == '"' {
            return Some(out);
        } else {
            out.push(c);
        }
    }
    None
}

fn harvest_python_ast(root: &Path, existing_files: &BTreeSet<String>, facts: &mut ToolchainFacts) {
    let script = r#"
import ast, os, sys
root = sys.argv[1]
skip = {'.git','target','node_modules','__pycache__','.venv','venv','dist','build','.mypy_cache','.pytest_cache'}
py_mod = {}
files = []
for dp, dns, fns in os.walk(root):
    dns[:] = [d for d in dns if d not in skip and not d.startswith('.')]
    for fn in sorted(fns):
        if fn.endswith('.py'):
            full = os.path.join(dp, fn)
            rel = os.path.relpath(full, root).replace(os.sep, '/')
            files.append((rel, full))
            mod = rel[:-3].replace('/', '.')
            if mod.endswith('.__init__'): mod = mod[:-9]
            py_mod[mod] = rel
            py_mod[mod.rsplit('.', 1)[-1]] = rel
for rel, full in files:
    try:
        src = open(full, 'r', encoding='utf-8', errors='ignore').read()
        tree = ast.parse(src, filename=rel)
    except Exception:
        continue
    stem = os.path.splitext(os.path.basename(rel))[0]
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            pub = '1' if not node.name.startswith('_') else '0'
            kind = 'class' if isinstance(node, ast.ClassDef) else ('async_def' if isinstance(node, ast.AsyncFunctionDef) else 'def')
            print(f"S\tsym:{stem}::{node.name}\t{rel}\t{node.lineno}\t{pub}\t{kind} {node.name}")
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        spub = '1' if (pub == '1' and not sub.name.startswith('_')) else '0'
                        print(f"S\tsym:{stem}::{node.name}::{sub.name}\t{rel}\t{sub.lineno}\t{spub}\tmethod {node.name}.{sub.name}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                dst = py_mod.get(a.name) or py_mod.get(a.name.rsplit('.', 1)[-1])
                if dst and dst != rel:
                    print(f"I\t{rel}\t{dst}\t{rel}:L{node.lineno}\tpy_ast")
        elif isinstance(node, ast.ImportFrom) and node.module:
            dst = py_mod.get(node.module) or py_mod.get(node.module.rsplit('.', 1)[-1])
            if dst and dst != rel:
                print(f"I\t{rel}\t{dst}\t{rel}:L{node.lineno}\tpy_ast")
"#;
    let Ok(out) = Command::new("python3").args(["-c", script, &root.to_string_lossy()]).output() else {
        return;
    };
    if !out.status.success() {
        return;
    }
    let mut added = 0usize;
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let p: Vec<&str> = line.split('\t').collect();
        if p.first() == Some(&"S") && p.len() >= 6 {
            let rel = p[2];
            if existing_files.contains(rel) {
                let lno = p[3].parse::<usize>().unwrap_or(1);
                let is_pub = p[4] == "1";
                facts.symbols.push((p[1].into(), rel.into(), lno, is_pub, p[5].into()));
                added += 1;
            }
        } else if p.first() == Some(&"I") && p.len() >= 5 {
            if existing_files.contains(p[1]) && existing_files.contains(p[2]) {
                facts.import_edges.push((p[1].into(), p[2].into(), p[3].into(), p[4].into()));
                added += 1;
            }
        }
    }
    if added > 0 {
        facts.toolchains_used.push("python:ast".into());
    }
}

fn harvest_go_packages(root: &Path, existing_files: &BTreeSet<String>, facts: &mut ToolchainFacts) {
    let Ok(out) = Command::new("go")
        .args(["list", "-f", "{{.ImportPath}}\t{{.Dir}}\t{{join .Imports \",\"}}\t{{join .TestImports \",\"}}", "./..."])
        .current_dir(root)
        .output()
    else {
        return;
    };
    if !out.status.success() {
        return;
    }
    let canon_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let root_str = canon_root.to_string_lossy().to_string();
    let mut pkg_rep_file: BTreeMap<String, String> = BTreeMap::new();
    let mut raw_deps: Vec<(String, Vec<String>)> = Vec::new();

    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let p: Vec<&str> = line.split('\t').collect();
        if p.len() < 4 {
            continue;
        }
        let imp_path = p[0].to_string();
        let dir = p[1];
        let rel_dir = dir
            .strip_prefix(&root_str)
            .map(|s| s.trim_start_matches('/').replace('\\', "/"))
            .unwrap_or_default();
        let rep = existing_files.iter().find(|f| {
            f.ends_with(".go")
                && !f.ends_with("_test.go")
                && (if rel_dir.is_empty() { !f.contains('/') } else { f.starts_with(&format!("{rel_dir}/")) })
        });
        if let Some(rf) = rep {
            pkg_rep_file.insert(imp_path.clone(), rf.clone());
            let mut imps: Vec<String> = p[2].split(',').filter(|s| !s.is_empty()).map(str::to_string).collect();
            imps.extend(p[3].split(',').filter(|s| !s.is_empty()).map(str::to_string));
            raw_deps.push((imp_path, imps));
        }
    }
    if !pkg_rep_file.is_empty() {
        facts.toolchains_used.push("go:list".into());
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
                        }
                    }
                }
            }
        }
    }
}

fn harvest_ts_compiler_api(root: &Path, existing_files: &BTreeSet<String>, facts: &mut ToolchainFacts) {
    let script = r#"
const fs = require('fs'), path = require('path');
let ts;
try { ts = require(require.resolve('typescript', { paths: [process.argv[1]] })); } catch { process.exit(0); }
const root = process.argv[1];
const cfgPath = ts.findConfigFile(root, ts.sys.fileExists, 'tsconfig.json');
if (!cfgPath) process.exit(0);
const cfg = ts.readConfigFile(cfgPath, ts.sys.readFile);
const parsed = ts.parseJsonConfigFileContent(cfg.config, ts.sys, path.dirname(cfgPath));
for (const file of (parsed.fileNames || []).slice(0, 300)) {
  const rel = path.relative(root, file).replace(/\\/g, '/');
  if (rel.startsWith('..') || rel.includes('node_modules')) continue;
  let txt; try { txt = fs.readFileSync(file, 'utf8'); } catch { continue; }
  const sf = ts.createSourceFile(file, txt, ts.ScriptTarget.Latest, true);
  const stem = path.basename(rel, path.extname(rel));
  sf.forEachChild(node => {
    const isExp = node.modifiers && node.modifiers.some(m => m.kind === ts.SyntaxKind.ExportKeyword);
    const lno = sf.getLineAndCharacterOfPosition(node.getStart()).line + 1;
    if (isExp && node.name && node.name.text) {
      console.log(`S\tsym:${stem}::${node.name.text}\t${rel}\t${lno}\t1\texport ${node.name.text}`);
    }
    if (ts.isImportDeclaration(node) && node.moduleSpecifier && ts.isStringLiteral(node.moduleSpecifier)) {
      const spec = node.moduleSpecifier.text;
      if (spec.startsWith('.')) {
        const base = path.resolve(path.dirname(file), spec);
        for (const ext of ['.ts', '.tsx', '.js', '/index.ts', '/index.tsx']) {
          const cand = base + ext;
          if (fs.existsSync(cand)) {
            const drel = path.relative(root, cand).replace(/\\/g, '/');
            console.log(`I\t${rel}\t${drel}\t${rel}:L${lno}\tts_ast`);
            break;
          }
        }
      }
    }
  });
}
"#;
    let Ok(out) = Command::new("node").args(["-e", script, &root.to_string_lossy()]).output() else {
        return;
    };
    if !out.status.success() {
        return;
    }
    let mut added = 0usize;
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let p: Vec<&str> = line.split('\t').collect();
        if p.first() == Some(&"S") && p.len() >= 6 && existing_files.contains(p[2]) {
            let lno = p[3].parse::<usize>().unwrap_or(1);
            facts.symbols.push((p[1].into(), p[2].into(), lno, p[4] == "1", p[5].into()));
            added += 1;
        } else if p.first() == Some(&"I") && p.len() >= 5 && existing_files.contains(p[1]) && existing_files.contains(p[2]) {
            facts.import_edges.push((p[1].into(), p[2].into(), p[3].into(), p[4].into()));
            added += 1;
        }
    }
    if added > 0 {
        facts.toolchains_used.push("ts:compiler-api".into());
    }
}

/// Apply harvested native toolchain facts cleanly into `g` (deduplicating edges and promoting public symbols).
pub fn merge_toolchain_facts(g: &mut OntologyGraph, facts: &ToolchainFacts) {
    if !facts.toolchains_used.is_empty() {
        g.meta.insert("native_toolchains".into(), facts.toolchains_used.join(","));
    }
    for (sym_id, rel, lno, is_pub, sig) in &facts.symbols {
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
    let mut existing_edges: BTreeSet<(String, String, String)> = g
        .edges
        .iter()
        .map(|e| (e.src.clone(), e.rel.clone(), e.dst.clone()))
        .collect();
    for (sf, df, anchor, note) in &facts.import_edges {
        let key = (format!("file:{sf}"), "imports".into(), format!("file:{df}"));
        if existing_edges.insert(key.clone()) {
            g.edges.push(Edge {
                src: key.0,
                rel: key.1,
                dst: key.2,
                anchor: anchor.clone(),
                note: note.clone(),
            });
        }
    }
    for (src, rel, dst, anchor, note) in &facts.extra_edges {
        let key = (src.clone(), rel.clone(), dst.clone());
        if existing_edges.insert(key.clone()) {
            g.edges.push(Edge {
                src: key.0,
                rel: key.1,
                dst: key.2,
                anchor: anchor.clone(),
                note: note.clone(),
            });
        }
    }
}

/// Compute scale-invariant graph cut around `core_files`:
/// - `outside_boundaries`: files OUTSIDE `core_files` connected by `imports`, `calls`, or `async_boundary`
/// - `untested_public_entries`: `PUBLIC_ENTRY` symbols in `core_files` with 0 test callers
/// - `async_boundaries`: `async_boundary` edges touching `core_files`
pub fn compute_boundary_cut(g: &OntologyGraph, core_files: &BTreeSet<String>, is_test_fn: impl Fn(&str) -> bool) -> BoundaryCutReport {
    let mut rep = BoundaryCutReport {
        core_files: core_files.iter().cloned().collect(),
        ..Default::default()
    };
    if core_files.is_empty() {
        return rep;
    }

    // Map symbol ID -> base file path
    let mut sym_file: BTreeMap<&str, String> = BTreeMap::new();
    let mut pub_syms_in_core: Vec<(&str, String)> = Vec::new();
    for n in g.nodes.values() {
        if n.kind == "symbol" {
            let base = n.anchor.split(":L").next().unwrap_or(&n.anchor).to_string();
            sym_file.insert(n.id.as_str(), base.clone());
            if core_files.contains(&base) && !is_test_fn(&base) && n.proof.contains("PUBLIC_ENTRY") {
                pub_syms_in_core.push((n.id.as_str(), n.anchor.clone()));
            }
        }
    }

    // Count direct test callers for every symbol
    let mut test_called_syms: BTreeSet<&str> = BTreeSet::new();
    for e in &g.edges {
        if e.rel == "calls" {
            let src_f = sym_file
                .get(e.src.as_str())
                .map(String::as_str)
                .unwrap_or_else(|| e.anchor.split(":L").next().unwrap_or(""));
            if is_test_fn(src_f) {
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

    // Outside interacting files & async boundaries crossing the cut
    let mut outside_reasons: BTreeMap<String, (usize, BTreeSet<String>)> = BTreeMap::new();
    let mut async_seen: BTreeSet<String> = BTreeSet::new();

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

    let mut outside: Vec<(String, usize, String)> = outside_reasons
        .into_iter()
        .map(|(f, (cnt, rs))| {
            let summary = rs.into_iter().take(3).collect::<Vec<_>>().join(",");
            (f, cnt, summary)
        })
        .collect();
    outside.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    rep.outside_boundaries = outside;
    rep
}
