//! `onto-oracle-core` — Zero-dependency Rust semantic-ontology graph, AST/sync indexer,
//! DAG commit-plan compressor, and honest proof/receipt engine.
//!
//! Shared identically by the 4-verb `onto-oracle` CLI binary and native Rust library callers
//! (including `inkarus` plugins).

// Compile the same scalar bodies used in the selected-unit Anneal request.
#[path = "../../onto-oracle/anneal_proof/lib.rs"]
mod scalars;
pub mod audit;
pub mod calendar;
pub mod engine;
pub mod native_graph;
pub mod store;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub use native_graph::BoundaryCutReport;

pub use engine::{
    bank_fingerprint, cmd_dsl, cmd_dsl_with_source, cmd_prove_in_dir, cmd_prove_quiet,
    compute_boundary_cut_for_targets, compute_plan_slices, compute_plan_slices_with_source,
    compute_receipt, compute_receipt_with_source, date_cmd_to_string, dispatch, dispatch_with_source,
    dispose_sheriff_obligation, find_memory_readonly, find_memory_to_string, find_swarm_memory,
    format_boundary_cut, format_boundary_cut_bounded, format_branch_synthesis_packet,
    format_builder_handoff_json, format_memory_absent, format_memory_absent_from_searches,
    format_memory_timeline, format_plan_json, format_receipt_json, format_worker_packet,
    format_worker_packet_with_counter, format_worker_packet_with_counter_and_source,
    format_worker_packet_with_source, ingest_bank_to_string, ingest_code_from_source,
    is_invalid_red_failure, is_raw_code_edge, outline_memory_with_source, outline_swarm_memory,
    record_branch_witness, record_swarm_episode, refresh_working_anchors, refresh_working_anchors_with_source, run_cli, show_anchor_to_string,
    show_anchor_to_string_with_source, show_swarm_episode,
    IngestStats, PlanSlice, ReceiptReport,
};
pub use store::{Anchor, Edge, Node, OntologyGraph, SearchLog, VaultLock};

/// Read-only view over a workspace (host filesystem, Docker container, memory bank, or in-memory fixture).
pub trait SourceView {
    /// Deterministic list of relative file paths in the workspace.
    fn manifest(&self) -> Result<Vec<String>, String>;
    /// Read a UTF-8 file by workspace-relative path.
    fn read(&self, rel_path: &str) -> Result<String, String>;
    /// Workspace root label recorded in `baseline_root` metadata.
    fn root_label(&self) -> String {
        String::new()
    }
    /// Local host filesystem root when backed by local disk (`None` for remote/in-memory/mounted views).
    fn host_root(&self) -> Option<&Path> {
        None
    }
    /// Read an anchor's text along with its 1-based starting line number (`base_lno`).
    /// For normal code files, `base_lno` is `1`. For sliced memory-bank episode anchors (`slab.txt#L<a>-<b>`),
    /// returns ONLY the slice lines and `base_lno = a`.
    fn read_anchor_slice(&self, anchor: &Anchor) -> Result<(String, usize), String> {
        self.read(&anchor.id).map(|s| (s, 1))
    }
}

/// Read-only mounted [`SourceView`] over a canonicalized memory-bank directory (`bank_dir`).
///
/// Enforces canonical containment inside `bank_dir` on every read, restricts sliced episode anchors
/// (`#L<a>-<b>`) strictly to their slice, and returns `host_root() == None` so mounted-mode guards
/// (disabling host `reprove`/`prove`/`mutate`/`git`) stay 100% active on memory-bank vaults.
#[derive(Clone, Debug)]
pub struct BankSourceView {
    canonical_root: PathBuf,
    anchors: BTreeMap<String, Anchor>,
}

impl BankSourceView {
    pub fn new(bank_dir: &Path, graph: &OntologyGraph) -> Result<Self, String> {
        let canonical_root = fs::canonicalize(bank_dir)
            .map_err(|e| format!("canonicalize bank_dir {}: {e}", bank_dir.display()))?;
        if !canonical_root.is_dir() {
            return Err(format!("bank_dir is not a directory: {}", bank_dir.display()));
        }
        Ok(Self {
            canonical_root,
            anchors: graph.anchors.clone(),
        })
    }

    pub fn canonical_root(&self) -> &Path {
        &self.canonical_root
    }

    fn read_contained_anchor(&self, anchor: &Anchor) -> Result<(String, usize), String> {
        let raw_file = Path::new(engine::anchor_file_path(&anchor.path));
        let canon = fs::canonicalize(raw_file)
            .map_err(|e| format!("read anchor {}: {e}", anchor.id))?;
        if !canon.starts_with(&self.canonical_root) || !canon.is_file() {
            return Err(format!(
                "anchor {} path escapes bank_dir {}",
                anchor.id,
                self.canonical_root.display()
            ));
        }
        engine::read_anchor_slice_from_canon(&canon, &anchor.path)
            .map_err(|e| format!("read anchor {}: {e}", anchor.id))
    }
}

impl SourceView for BankSourceView {
    fn manifest(&self) -> Result<Vec<String>, String> {
        Ok(self.anchors.keys().cloned().collect())
    }

    fn read(&self, rel_path: &str) -> Result<String, String> {
        let anchor = self
            .anchors
            .get(rel_path)
            .ok_or_else(|| format!("episode anchor not found in bank: {rel_path}"))?;
        self.read_contained_anchor(anchor).map(|(txt, _)| txt)
    }

    fn root_label(&self) -> String {
        self.canonical_root.to_string_lossy().to_string()
    }

    fn host_root(&self) -> Option<&Path> {
        None
    }

    fn read_anchor_slice(&self, anchor: &Anchor) -> Result<(String, usize), String> {
        self.read_contained_anchor(anchor)
    }
}

/// Host filesystem implementation of [`SourceView`].
#[derive(Clone, Debug)]
pub struct FsSourceView {
    root: PathBuf,
}

impl FsSourceView {
    pub fn new(root: impl AsRef<Path>) -> Self {
        let p = root.as_ref();
        let canonical = fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        Self { root: canonical }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }
}

fn resolve_contained_file(root: &Path, path: &Path) -> Option<PathBuf> {
    let canon = fs::canonicalize(path).ok()?;
    if canon.starts_with(root) && canon.is_file() {
        Some(canon)
    } else {
        None
    }
}

fn walk_fs_rel(root: &Path, dir: &Path, out: &mut Vec<String>) -> Result<(), String> {
    let rd = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    for entry in rd.flatten() {
        let p = entry.path();
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if matches!(
            name,
            ".git" | "target" | "node_modules" | "__pycache__" | ".venv" | "venv" | "dist" | "build" | ".next" | "Pods"
        ) {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        let ft = meta.file_type();
        if ft.is_symlink() {
            // Never recurse into symlinked directories; admit symlinked files ONLY if canonical target stays inside root.
            if resolve_contained_file(root, &p).is_some() {
                let rel = p
                    .strip_prefix(root)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .replace('\\', "/");
                out.push(rel);
            }
        } else if ft.is_dir() {
            walk_fs_rel(root, &p, out)?;
        } else if ft.is_file() {
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            out.push(rel);
        }
    }
    Ok(())
}

impl SourceView for FsSourceView {
    fn manifest(&self) -> Result<Vec<String>, String> {
        if !self.root.exists() {
            return Err(format!("path not found: {}", self.root.display()));
        }
        if self.root.is_file() {
            let name = self
                .root
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("file")
                .to_string();
            return Ok(vec![name]);
        }
        // Use `git ls-files -z` whenever `self.root` is anywhere inside a Git worktree (root OR subdirectory!),
        // with NUL-delimited raw paths so non-ASCII filenames (`café.py`) are never C-quoted or dropped.
        // Every entry is canonical-containment checked so symlinks pointing outside `self.root` are excluded (N10).
        if let Ok(o) = std::process::Command::new("git")
            .args(["-C", &self.root.to_string_lossy(), "ls-files", "-z", "--cached", "--others", "--exclude-standard"])
            .output()
        {
            if o.status.success() {
                let mut out: Vec<String> = o
                    .stdout
                    .split(|&b| b == 0)
                    .filter(|part| !part.is_empty())
                    .map(|part| String::from_utf8_lossy(part).replace('\\', "/"))
                    .filter(|l| !l.is_empty() && resolve_contained_file(&self.root, &self.root.join(l)).is_some())
                    .collect();
                out.sort();
                out.dedup();
                return Ok(out);
            }
        }
        let mut out = Vec::new();
        walk_fs_rel(&self.root, &self.root, &mut out)?;
        out.sort();
        Ok(out)
    }

    fn read(&self, rel_path: &str) -> Result<String, String> {
        if self.root.is_file() {
            return fs::read_to_string(&self.root).map_err(|e| format!("read {}: {e}", self.root.display()));
        }
        let candidate = self.root.join(rel_path);
        let canon = fs::canonicalize(&candidate)
            .map_err(|e| format!("read {}: {e}", candidate.display()))?;
        if !canon.starts_with(&self.root) {
            return Err(format!("path escapes repository root: {rel_path}"));
        }
        fs::read_to_string(&canon).map_err(|e| format!("read {}: {e}", canon.display()))
    }

    fn root_label(&self) -> String {
        self.root.to_string_lossy().to_string()
    }

    fn host_root(&self) -> Option<&Path> {
        Some(&self.root)
    }
}

/// Pure in-memory implementation of [`SourceView`] for tests and non-filesystem workspaces.
#[derive(Clone, Debug, Default)]
pub struct MemorySourceView {
    label: String,
    files: BTreeMap<String, String>,
}

impl MemorySourceView {
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            files: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, rel_path: impl Into<String>, contents: impl Into<String>) -> &mut Self {
        let norm = rel_path.into().replace('\\', "/").trim_start_matches("./").to_string();
        self.files.insert(norm, contents.into());
        self
    }

    pub fn remove(&mut self, rel_path: &str) -> Option<String> {
        let norm = rel_path.replace('\\', "/");
        self.files.remove(norm.trim_start_matches("./"))
    }
}

impl SourceView for MemorySourceView {
    fn manifest(&self) -> Result<Vec<String>, String> {
        Ok(self.files.keys().cloned().collect())
    }

    fn read(&self, rel_path: &str) -> Result<String, String> {
        let norm = rel_path.replace('\\', "/");
        let key = norm.trim_start_matches("./");
        self.files
            .get(key)
            .cloned()
            .ok_or_else(|| format!("not found in memory source: {key}"))
    }

    fn root_label(&self) -> String {
        self.label.clone()
    }
}

/// High-level native Rust facade over [`OntologyGraph`] exposing the 4-verb oracle lifecycle
/// (`init`, `refresh`, `note`, `ask_*`, `check_*`) with atomic DSL/refresh staging and workspace revision tracking.
#[derive(Clone, Debug, Default)]
pub struct Oracle {
    graph: OntologyGraph,
    revision: u64,
}

impl Oracle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_graph(graph: OntologyGraph) -> Self {
        let revision = graph
            .meta
            .get("workspace_revision")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        Self { graph, revision }
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let graph = OntologyGraph::load_strict(path)?;
        Ok(Self::from_graph(graph))
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let _lock = VaultLock::acquire(path)?;
        OntologyGraph::check_before_replace(path)?;
        self.graph.save(path)
    }

    pub fn graph(&self) -> &OntologyGraph {
        &self.graph
    }

    pub fn graph_mut(&mut self) -> &mut OntologyGraph {
        &mut self.graph
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn set_revision(&mut self, revision: u64) {
        self.revision = revision;
        self.graph
            .meta
            .insert("workspace_revision".into(), revision.to_string());
    }

    /// Ingest a `v1/slabs/` (or flat episode) memory bank directory into verified episode anchors.
    pub fn init_bank(&mut self, bank_dir: &Path) -> Result<String, String> {
        ingest_bank_to_string(&mut self.graph, bank_dir)
    }

    /// True when this vault is a memory-bank vault (explicit `vault_kind`/`bank_root` metadata,
    /// including undated banks, or legacy dated episode anchors).
    pub fn is_memory_bank(&self) -> bool {
        self.graph.meta.get("vault_kind").map(String::as_str) == Some("memory_bank")
            || self.graph.meta.contains_key("bank_root")
            || self.graph.anchors.values().any(|a| !a.iso_date.is_empty())
    }

    /// Canonical memory-bank root recorded when this vault was ingested from a bank.
    pub fn bank_root(&self) -> Option<&str> {
        self.graph.meta.get("bank_root").map(String::as_str)
    }

    /// Content+path fingerprint recorded when this vault was ingested from a bank.
    pub fn bank_fingerprint(&self) -> Option<&str> {
        self.graph.meta.get("bank_fingerprint").map(String::as_str)
    }

    /// Search memory/code anchors with literal OR-pipe keywords (user-only first with all-speaker fallback).
    pub fn ask_memory_find(
        &mut self,
        query: &str,
        user_only: bool,
        word_only: bool,
        case_sensitive: bool,
    ) -> String {
        find_memory_to_string(&mut self.graph, query, user_only, word_only, case_sensitive)
    }

    /// Pure, read-only memory search returning `(rendered_output, search_logs)` without mutating `self.graph`.
    pub fn ask_memory_find_readonly(
        &self,
        query: &str,
        user_only: bool,
        word_only: bool,
        case_sensitive: bool,
        source: Option<&dyn SourceView>,
    ) -> (String, Vec<SearchLog>) {
        find_memory_readonly(&self.graph, query, user_only, word_only, case_sensitive, source)
    }

    /// Render a dated episode or file anchor by ID (`--user-only` optional, optional `a:b` line range).
    pub fn ask_show(
        &self,
        anchor_id: &str,
        user_only: bool,
        lines_spec: Option<&str>,
    ) -> Result<String, String> {
        show_anchor_to_string(&self.graph, anchor_id, user_only, lines_spec)
    }

    /// Render an anchor strictly through an explicit [`SourceView`] (never bypassing to host disk).
    pub fn ask_show_with_source(
        &self,
        anchor_id: &str,
        user_only: bool,
        lines_spec: Option<&str>,
        source: &dyn SourceView,
    ) -> Result<String, String> {
        show_anchor_to_string_with_source(&self.graph, anchor_id, user_only, lines_spec, Some(source))
    }

    /// Chronological table of contents across memory-bank episodes (`ask outline`).
    pub fn ask_memory_outline_with_source(
        &self,
        limit: usize,
        max_chars: usize,
        source: &dyn SourceView,
    ) -> Result<String, String> {
        outline_memory_with_source(&self.graph, Some(source), limit, max_chars)
    }

    /// Chronological `<1 ms` 0-Context Swarm Episode TOC + Sheriff obligations + `l2:` handles on code vaults.
    pub fn ask_swarm_outline(&self, limit: usize, max_chars: usize) -> String {
        outline_swarm_memory(&self.graph, limit, max_chars)
    }

    /// Lossless retrieval of a recorded swarm episode (`ask show <ep_id> [--lines a:b]`) on code vaults.
    pub fn ask_swarm_show(&self, ep_id: &str, lines_spec: Option<&str>) -> Result<String, String> {
        show_swarm_episode(&self.graph, ep_id, lines_spec)
    }

    /// Literal / `|`-OR search across swarm episodes, Sheriff obligations, and `l2:` handles on code vaults.
    pub fn ask_swarm_find(&self, query: &str, case_sensitive: bool) -> String {
        find_swarm_memory(&self.graph, query, case_sensitive)
    }

    /// Record a lossless 0-Context swarm episode into the vault's Swarm Memory Bus.
    pub fn record_episode(
        &mut self,
        ep_id: &str,
        role: &str,
        status: &str,
        scope: &str,
        title: &str,
        body: &str,
    ) -> Result<String, String> {
        record_swarm_episode(&mut self.graph, ep_id, role, status, scope, title, body)
    }

    /// Apply a mandatory disposition (`RESOLVED` | `REFUTED` | `COVERED_BY_WITNESS` | `CERTIFIED` | `OPEN`)
    /// to an existing Sheriff obligation node.
    pub fn dispose_obligation(
        &mut self,
        id: &str,
        disposition: &str,
        note: &str,
    ) -> Result<(), String> {
        dispose_sheriff_obligation(&mut self.graph, id, disposition, note)
    }

    /// Record a branch witness verdict (`wit:<branch>:<witness>`) for cross-branch synthesis.
    pub fn record_witness(
        &mut self,
        branch: &str,
        witness: &str,
        verdict: &str,
        detail: &str,
    ) -> Result<String, String> {
        record_branch_witness(&mut self.graph, branch, witness, verdict, detail)
    }

    /// Deterministic cross-branch witness matrix & compact synthesis packet (`ask synthesis`).
    pub fn ask_branch_synthesis(&self) -> String {
        format_branch_synthesis_packet(&self.graph)
    }

    /// Deterministic Gregorian calendar math (`delta` or `resolve`) backed by the Lean-4-verified `calendar` module.
    pub fn ask_date(&self, sub: &str, args: &[String]) -> Result<String, String> {
        date_cmd_to_string(sub, args)
    }

    /// Chronological timeline of recorded dated nodes with exact inter-event day deltas.
    pub fn ask_memory_timeline(&self) -> String {
        format_memory_timeline(&self.graph)
    }

    /// Recorded `ZERO_HITS` abstention certificates from `self.graph.searches`.
    pub fn ask_memory_absent(&self) -> String {
        format_memory_absent(&self.graph)
    }

    /// Format `ZERO_HITS` abstention certificates from an explicit volatile session search slice.
    pub fn ask_memory_absent_with_searches(&self, searches: &[SearchLog]) -> String {
        format_memory_absent_from_searches(&self.graph, searches)
    }

    pub fn init(&mut self, root: &Path) -> Result<IngestStats, String> {
        let view = FsSourceView::new(root);
        self.init_from_source(&view)
    }

    /// Stage initialization atomically; if `manifest()` or any code file `read()` fails,
    /// the graph is left untouched.
    pub fn init_from_source(&mut self, view: &dyn SourceView) -> Result<IngestStats, String> {
        let mut staged = self.graph.clone();
        let stats = ingest_code_from_source(&mut staged, view, true)?;
        staged
            .meta
            .entry("workspace_revision".into())
            .or_insert_with(|| self.revision.to_string());
        self.graph = staged;
        Ok(stats)
    }

    /// Atomically refresh index + anchors against `view` and advance to `revision`.
    /// On any manifest/read error, both graph and revision remain unchanged.
    pub fn refresh(&mut self, view: &dyn SourceView, revision: u64) -> Result<IngestStats, String> {
        let mut staged = self.graph.clone();
        staged
            .meta
            .insert("workspace_revision".into(), revision.to_string());
        let stats = ingest_code_from_source(&mut staged, view, true)?;
        self.graph = staged;
        self.revision = revision;
        Ok(stats)
    }

    pub fn refresh_anchors(&mut self, source: Option<&dyn SourceView>) -> (usize, usize) {
        refresh_working_anchors_with_source(&mut self.graph, source)
    }

    /// Apply inline DSL atomically: if any line fails to parse or is unrecognized,
    /// the graph is left completely unchanged.
    pub fn note(&mut self, dsl: &str) -> Result<bool, String> {
        let mut staged = self.graph.clone();
        let dirty = cmd_dsl_with_source(&mut staged, dsl, None, true)?;
        if dirty {
            self.graph = staged;
        }
        Ok(dirty)
    }

    /// Apply inline DSL atomically using an explicit [`SourceView`] for anchor resolution and `?find`.
    pub fn note_with_source(&mut self, dsl: &str, source: &dyn SourceView) -> Result<bool, String> {
        let mut staged = self.graph.clone();
        let dirty = cmd_dsl_with_source(&mut staged, dsl, Some(source), true)?;
        if dirty {
            self.graph = staged;
        }
        Ok(dirty)
    }

    pub fn ask_packet(&self, target: &str, budget_tokens: usize) -> String {
        format_worker_packet(&self.graph, target, budget_tokens)
    }

    pub fn ask_packet_with_source(
        &self,
        target: &str,
        budget_tokens: usize,
        source: &dyn SourceView,
    ) -> String {
        format_worker_packet_with_source(&self.graph, target, budget_tokens, Some(source))
    }

    pub fn ask_packet_with_counter(
        &self,
        target: &str,
        budget_tokens: usize,
        count_tokens: &dyn Fn(&str) -> usize,
    ) -> String {
        format_worker_packet_with_counter(&self.graph, target, budget_tokens, count_tokens)
    }

    pub fn ask_packet_with_counter_and_source(
        &self,
        target: &str,
        budget_tokens: usize,
        count_tokens: &dyn Fn(&str) -> usize,
        source: &dyn SourceView,
    ) -> String {
        format_worker_packet_with_counter_and_source(
            &self.graph,
            target,
            budget_tokens,
            count_tokens,
            Some(source),
        )
    }

    pub fn ask_plan(&self) -> (Vec<PlanSlice>, usize, Vec<String>) {
        compute_plan_slices(&self.graph)
    }

    pub fn ask_plan_with_source(&self, source: &dyn SourceView) -> (Vec<PlanSlice>, usize, Vec<String>) {
        compute_plan_slices_with_source(&self.graph, Some(source))
    }

    pub fn ask_plan_json(&self) -> String {
        let (slices, _, _) = self.ask_plan();
        format_plan_json(&slices)
    }

    pub fn ask_plan_json_with_source(&self, source: &dyn SourceView) -> String {
        let (slices, _, _) = self.ask_plan_with_source(source);
        format_plan_json(&slices)
    }

    pub fn ask_builder_handoff_json_with_source(
        &self,
        slice_filter: Option<&str>,
        source: &dyn SourceView,
    ) -> String {
        let (slices, _, _) = self.ask_plan_with_source(source);
        format_builder_handoff_json(&self.graph, &slices, slice_filter, Some(source))
    }

    /// Compute the scale-invariant hidden-boundary, untested public-entry, and async-boundary cut
    /// around the requested target file/path patterns (or all working-plan files if `targets` is empty).
    pub fn ask_boundaries(&self, targets: &[String]) -> BoundaryCutReport {
        compute_boundary_cut_for_targets(&self.graph, targets)
    }

    /// Render the scale-invariant boundary cut in the exact CLI `ask boundaries` format.
    pub fn format_boundaries(&self, targets: &[String]) -> String {
        format_boundary_cut(&self.graph, targets)
    }

    /// Render a byte-budgeted boundary cut that allocates space fairly across `OUTSIDE_EDGE`,
    /// `UNTESTED_PUB`, and `ASYNC_EDGE` without letting a long `CORE_FILES` list starve findings.
    pub fn format_boundaries_bounded(&self, targets: &[String], max_bytes: usize) -> String {
        format_boundary_cut_bounded(&self.graph, targets, max_bytes)
    }

    /// Diagnostics for non-code files skipped during indexing (`oversized:<N>B` / `unreadable`).
    pub fn skipped_non_code(&self) -> Option<&str> {
        self.graph.meta.get("skipped_non_code").map(String::as_str)
    }

    /// Full matching skip diagnostics from `skipped_non_code_all` (even past the 16-item summary cap, P2-18).
    pub fn skipped_non_code_matching(&self, pats: &[String]) -> Vec<String> {
        let Some(all) = self.graph.meta.get("skipped_non_code_all") else {
            return Vec::new();
        };
        all.lines()
            .filter(|l| {
                let low = l.to_ascii_lowercase();
                pats.is_empty() || pats.iter().any(|p| low.contains(p.as_str()))
            })
            .map(str::to_string)
            .collect()
    }

    /// Diagnostics for previously-anchored files pruned because they were deleted from the workspace.
    pub fn pruned_deleted_anchors(&self) -> Option<&str> {
        self.graph.meta.get("pruned_deleted_anchors").map(String::as_str)
    }

    /// Read-only live receipt evaluation: refreshes anchors on an ephemeral copy (identical to CLI
    /// `ask status --json` / `query receipt`), without mutating `self`.
    pub fn ask_receipt(&self, explicit_repo: Option<&str>) -> ReceiptReport {
        let mut tmp = self.graph.clone();
        refresh_working_anchors_with_source(&mut tmp, None);
        compute_receipt_with_source(&tmp, explicit_repo, None)
    }

    pub fn ask_receipt_with_source(
        &self,
        explicit_repo: Option<&str>,
        source: &dyn SourceView,
    ) -> ReceiptReport {
        let mut tmp = self.graph.clone();
        refresh_working_anchors_with_source(&mut tmp, Some(source));
        compute_receipt_with_source(&tmp, explicit_repo, Some(source))
    }

    pub fn ask_receipt_json(
        &self,
        explicit_repo: Option<&str>,
        source: Option<&dyn SourceView>,
    ) -> String {
        let mut tmp = self.graph.clone();
        let (relocated, staled) = refresh_working_anchors_with_source(&mut tmp, source);
        let r = compute_receipt_with_source(&tmp, explicit_repo, source);
        format_receipt_json(&tmp, &r, relocated, staled)
    }

    /// Execute a dynamic check command in the oracle's workspace root and record its honest observation
    /// (`TESTED_DYNAMIC` / `DISPROVED` / `RED_CONFIRMED`).
    pub fn check_cmd(
        &mut self,
        proof_id: &str,
        targets: &[String],
        expect_red: bool,
        cmd: &str,
        timeout_secs: u64,
        explicit_repo: Option<&str>,
        source: Option<&dyn SourceView>,
    ) -> Result<ReceiptReport, String> {
        let cwd = explicit_repo
            .map(Path::new)
            .or_else(|| source.and_then(|v| v.host_root()));
        cmd_prove_in_dir(
            &mut self.graph,
            proof_id,
            targets,
            expect_red,
            None,
            None,
            Some(cmd),
            timeout_secs,
            cwd,
            true,
        )?;
        refresh_working_anchors_with_source(&mut self.graph, source);
        Ok(compute_receipt_with_source(&self.graph, explicit_repo, source))
    }

    /// Record an externally executed dynamic check observation (e.g. from a permission-checked backend)
    /// without spawning any local subprocess inside `onto-oracle-core`.
    /// Timeouts, syntax errors, and missing-command failures are never accepted as `RED_CONFIRMED`.
    pub fn record_observation(
        &mut self,
        proof_id: &str,
        targets: &[String],
        expect_red: bool,
        ok: bool,
        timed_out: bool,
        summary: &str,
        cmd_label: &str,
    ) {
        let status = if expect_red {
            if !ok && !is_invalid_red_failure(timed_out, summary) {
                "RED_CONFIRMED"
            } else {
                "DISPROVED"
            }
        } else if ok && !timed_out {
            "TESTED_DYNAMIC"
        } else {
            "DISPROVED"
        };
        let pid = format!("proof:{proof_id}");
        let note = format!(
            "rev={} cmd={} => {}",
            self.revision,
            cmd_label.chars().take(80).collect::<String>(),
            summary.chars().take(180).collect::<String>()
        );
        self.graph.nodes.insert(
            pid.clone(),
            Node {
                id: pid.clone(),
                kind: "proof".into(),
                value: note.clone(),
                anchor: String::new(),
                date: String::new(),
                status: status.into(),
                proof: format!("rev={} exit_ok={ok} timed_out={timed_out}", self.revision),
                hash: String::new(),
            },
        );
        for tid in targets {
            let clean = tid.trim_start_matches('@');
            if let Some(n) = self.graph.nodes.get_mut(clean) {
                n.status = status.into();
                n.proof = note.clone();
            }
            if !self
                .graph
                .edges
                .iter()
                .any(|e| e.src == pid && e.rel == "proves" && e.dst == clean)
            {
                self.graph.edges.push(Edge {
                    src: pid.clone(),
                    rel: "proves".into(),
                    dst: clean.to_string(),
                    anchor: String::new(),
                    note: String::new(),
                    raw_code: false,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_bank_in_process_find_show_date_note_timeline_absent() {
        let tmp = std::env::temp_dir().join(format!("onto_mem_test_{}", std::process::id()));
        let slabs = tmp.join("v1/slabs");
        fs::create_dir_all(&slabs).unwrap();
        fs::write(
            slabs.join("haystack_p1.txt"),
            "=== ep_jan10 (2023-01-10T09:00) ===\n\
             [2023/01/10 (Tue) 09:00] user: I attended the pottery workshop today.\n\
             assistant: Sounds fun!\n\
             === ep_jan17 (2023-01-17T14:30) ===\n\
             [2023/01/17 (Tue) 14:30] user: My team meeting was this afternoon.\n\
             assistant: Great.\n",
        )
        .unwrap();

        let mut oracle = Oracle::new();
        let summary = oracle.init_bank(&tmp).unwrap();
        assert!(summary.contains("INGESTED 2 episodes"), "{summary}");
        assert!(oracle.is_memory_bank());

        let found = oracle.ask_memory_find("pottery|meeting", true, false, false);
        assert!(found.contains("ep_jan10") && found.contains("ep_jan17"), "{found}");

        let miss = oracle.ask_memory_find("football|rugby", true, false, false);
        assert!(miss.contains("ZERO_HITS"), "{miss}");
        assert!(oracle.ask_memory_absent().contains("ZERO_HITS"));

        let shown = oracle.ask_show("ep_jan10", true, None).unwrap();
        assert!(shown.contains("pottery workshop") && !shown.contains("Sounds fun!"), "{shown}");

        let delta = oracle
            .ask_date("delta", &["2023-01-10".into(), "2023-01-17".into()])
            .unwrap();
        assert!(delta.contains("+7 days"), "{delta}");

        oracle
            .note(
                "@e1 = event(\"pottery workshop\", ep_jan10:L2)\n\
                 @e2 = event(\"team meeting\", ep_jan17:L5)",
            )
            .unwrap();
        let tl = oracle.ask_memory_timeline();
        assert!(tl.contains("2023-01-10") && tl.contains("2023-01-17") && tl.contains("+7d"), "{tl}");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn b1_atomic_note_rollback_on_parse_error_and_bare_line() {
        let mut src = MemorySourceView::new("mem://atomic");
        src.insert("lib.py", "def add(a, b):\n    return a + b\n");

        let mut oracle = Oracle::new();
        oracle.init_from_source(&src).unwrap();
        let before_nodes = oracle.graph().nodes.len();
        let before_edges = oracle.graph().edges.len();

        let bad_dsl = "@inv1 = invariant(\"add commutes\", lib.py:L1)\n@broken_line_without_parens\n";
        assert!(oracle.note_with_source(bad_dsl, &src).is_err());
        assert_eq!(oracle.graph().nodes.len(), before_nodes);
        assert_eq!(oracle.graph().edges.len(), before_edges);
        assert!(!oracle.graph().nodes.contains_key("inv1"));

        // Unrecognized bare line after valid declaration must also reject & roll back!
        let bare_dsl = "@inv1 = invariant(\"add commutes\", lib.py:L1)\nthis is not valid dsl\n";
        assert!(oracle.note_with_source(bare_dsl, &src).is_err());
        assert_eq!(oracle.graph().nodes.len(), before_nodes);
        assert!(!oracle.graph().nodes.contains_key("inv1"));
    }

    #[test]
    fn b1_memory_source_never_reads_host_files_on_delete_or_find() {
        // Put a real file on host disk with the same relative name in cwd/temp and verify MemorySourceView
        // NEVER falls back to host disk when removed from memory.
        let td = std::env::temp_dir().join("onto_oracle_b1_no_host_leak");
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(&td).unwrap();
        let host_file = td.join("ghost.py");
        fs::write(&host_file, "def ghost():\n    return 42\n").unwrap();

        let mut mem = MemorySourceView::new("mem://isolated");
        mem.insert("ghost.py", "def ghost():\n    return 42\n");
        let mut oracle = Oracle::new();
        oracle.init_from_source(&mem).unwrap();
        // Point anchor.path to the real host file to simulate worst-case fallback temptation.
        oracle.graph_mut().anchors.get_mut("ghost.py").unwrap().path =
            host_file.to_string_lossy().to_string();
        oracle
            .note_with_source("@inv1 = invariant(\"ghost returns 42\", ghost.py:L2)", &mem)
            .unwrap();
        assert_eq!(oracle.graph().nodes["inv1"].status, "ANCHORED_LINE");

        // Remove from MemorySourceView while host_file STILL exists on disk:
        mem.remove("ghost.py");
        let r = oracle.ask_receipt_with_source(None, &mem);
        assert_eq!(r.verdict, "TAINTED", "deleted in-memory file must go STALE, never fall back to host disk");
        assert!(r.taints.iter().any(|t| t == "stale:inv1"));

        // `?find("ghost")` through MemorySourceView must never read `host_file`, and because `ghost.py`
        // is unreadable it must suppress recording a false `ZERO_HITS` certificate (P0-12).
        oracle.note_with_source("?find(\"ghost\")", &mem).unwrap();
        assert!(
            oracle.graph().searches.is_empty(),
            "unreadable anchor must suppress false ZERO_HITS certificate (and never read host_file): {:?}",
            oracle.graph().searches
        );
        // Once refreshed with a readable file (pruning deleted ghost.py), `?find("ghost")` cleanly records 0 hits.
        mem.insert("other.py", "def other():\n    return 1\n");
        oracle.refresh(&mem, 1).unwrap();
        oracle.note_with_source("?find(\"ghost\")", &mem).unwrap();
        assert_eq!(oracle.graph().searches.last().unwrap().hits, 0);

        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn b1_atomic_refresh_preserves_state_on_manifest_or_read_failure() {
        struct FailingSource {
            fail_manifest: bool,
        }
        impl SourceView for FailingSource {
            fn manifest(&self) -> Result<Vec<String>, String> {
                if self.fail_manifest {
                    Err("manifest failed".into())
                } else {
                    Ok(vec!["app.py".into()])
                }
            }
            fn read(&self, _: &str) -> Result<String, String> {
                Err("read failed".into())
            }
        }

        let mut mem = MemorySourceView::new("mem://good");
        mem.insert("app.py", "def f():\n    return 1\n");
        let mut oracle = Oracle::new();
        oracle.init_from_source(&mem).unwrap();
        oracle.set_revision(5);
        let snap_nodes = oracle.graph().nodes.len();

        assert!(oracle.refresh(&FailingSource { fail_manifest: true }, 6).is_err());
        assert_eq!(oracle.revision(), 5);
        assert_eq!(oracle.graph().nodes.len(), snap_nodes);

        assert!(oracle.refresh(&FailingSource { fail_manifest: false }, 7).is_err());
        assert_eq!(oracle.revision(), 5);
        assert_eq!(oracle.graph().nodes.len(), snap_nodes);
    }

    #[test]
    fn b1_source_view_matches_disk_init_plan_packet_and_receipt() {
        let td = std::env::temp_dir().join("onto_oracle_core_b1_parity");
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(td.join("src")).unwrap();
        let base_src = "def base_val(x):\n    return x + 1\n";
        let top_src = "from base import base_val\ndef compute(x):\n    return base_val(x) * 2\n";
        fs::write(td.join("src/base.py"), base_src).unwrap();
        fs::write(td.join("src/top.py"), top_src).unwrap();

        let dsl = "@p_base = plan(\"preserve base_val\", src/base.py:L1)\n\
                   @p_top = plan(\"update compute\", src/top.py:L2)\n\
                   @inv_top = invariant(\"compute doubles base_val\", src/top.py::compute)\n\
                   @p_top -depends_on-> @p_base\n";

        let mut disk_oracle = Oracle::new();
        disk_oracle.init(&td).unwrap();
        disk_oracle.note(dsl).unwrap();

        let mut mem = MemorySourceView::new("mem://fixture");
        mem.insert("src/base.py", base_src);
        mem.insert("src/top.py", top_src);
        let mut mem_oracle = Oracle::new();
        mem_oracle.init_from_source(&mem).unwrap();
        mem_oracle.note_with_source(dsl, &mem).unwrap();

        assert_eq!(disk_oracle.ask_plan_json(), mem_oracle.ask_plan_json_with_source(&mem));
        assert_eq!(
            disk_oracle.ask_packet("top.py", 500),
            mem_oracle.ask_packet_with_source("top.py", 500, &mem)
        );
        assert_eq!(
            disk_oracle.ask_receipt(None),
            mem_oracle.ask_receipt_with_source(None, &mem)
        );
        assert_eq!(
            disk_oracle.ask_receipt_json(None, None),
            mem_oracle.ask_receipt_json(None, Some(&mem))
        );

        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn b1_exact_token_counter_packet_cap() {
        let mut mem = MemorySourceView::new("mem://budget");
        mem.insert("a.py", "def f():\n    return 1\n");
        let mut oracle = Oracle::new();
        oracle.init_from_source(&mem).unwrap();
        let mut dsl = String::new();
        for i in 0..30 {
            dsl.push_str(&format!(
                "@c{i} = constraint(\"detailed invariant description number {i} for file a.py\", a.py:L1)\n"
            ));
        }
        oracle.note_with_source(&dsl, &mem).unwrap();

        let word_counter = |s: &str| s.split_whitespace().count();
        let pkt = oracle.ask_packet_with_counter_and_source("a.py", 60, &word_counter, &mem);
        assert!(pkt.contains("[ROOT_PLAN]"));
        assert!(pkt.contains("[YOUR_TASK]"));
        assert!(
            word_counter(&pkt) <= 60,
            "packet exceeded exact token budget: {} > 60\n{}",
            word_counter(&pkt),
            pkt
        );
    }

    #[test]
    fn b1_receipt_id_binds_value_evidence_and_revision() {
        let mut mem = MemorySourceView::new("mem://rev");
        mem.insert("app.py", "def calc(x):\n    return x + 1\n");
        let mut o1 = Oracle::new();
        o1.init_from_source(&mem).unwrap();
        o1.set_revision(7);
        o1.note_with_source("@inv1 = invariant(\"calc adds 1\", app.py:L2)", &mem).unwrap();

        let mut o2 = Oracle::new();
        o2.init_from_source(&mem).unwrap();
        o2.set_revision(7);
        o2.note_with_source("@inv1 = invariant(\"calc adds 2\", app.py:L2)", &mem).unwrap();

        let r1 = o1.ask_receipt_with_source(None, &mem);
        let r2 = o2.ask_receipt_with_source(None, &mem);
        assert_ne!(
            r1.receipt_hash, r2.receipt_hash,
            "receipt_id must distinguish different obligation text at the same revision"
        );

        // Revision change alone changes receipt_id.
        o1.refresh(&mem, 8).unwrap();
        let r1_rev8 = o1.ask_receipt_with_source(None, &mem);
        assert_ne!(r1.receipt_hash, r1_rev8.receipt_hash);
        assert!(o1.ask_receipt_json(None, Some(&mem)).contains("\"revision\":8,"));
    }

    #[test]
    fn b1_single_file_init_and_check_cmd_workspace_cwd_and_invalid_red() {
        let td = std::env::temp_dir().join("onto_oracle_b1_single_and_cwd");
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(&td).unwrap();
        let file = td.join("app.py");
        fs::write(&file, "def calc(x):\n    return x + 1\n").unwrap();

        // 1. Single-file init produces a valid anchor path (NOT app.py/app.py), anchors L1,
        //    and runs check_cmd inside the single file's parent directory (not caller cwd).
        let mut single = Oracle::new();
        single.init(&file).unwrap();
        assert_eq!(single.graph().anchors["app.py"].path, fs::canonicalize(&file).unwrap().to_string_lossy());
        single.note("@inv1 = invariant(\"calc adds 1\", app.py:L1)").unwrap();
        assert_eq!(single.graph().nodes["inv1"].status, "ANCHORED_LINE");
        let single_rec = single
            .check_cmd("single_cwd", &[], false, "test -f app.py && echo single_ok", 10, None, None)
            .unwrap();
        assert_eq!(single_rec.verdict, "UNKNOWN");
        assert_eq!(single.graph().nodes["proof:single_cwd"].status, "TESTED_DYNAMIC");

        // 2. check_cmd runs inside the oracle's initialized workspace dir (not caller's cwd).
        let mut dir_oracle = Oracle::new();
        dir_oracle.init(&td).unwrap();
        dir_oracle.note("@b1 = bug(\"repro\", app.py:L1)").unwrap();
        let rec = dir_oracle
            .check_cmd("cwd_check", &[], false, "test -f app.py && echo found_in_root", 10, None, None)
            .unwrap();
        assert_eq!(rec.verdict, "UNKNOWN");
        assert!(dir_oracle.graph().nodes["proof:cwd_check"].status == "TESTED_DYNAMIC");

        // 3. Timeout, Bash syntax error, or Python SyntaxError/ModuleNotFoundError with expect_red
        //    MUST yield DISPROVED (never RED_CONFIRMED).
        dir_oracle
            .check_cmd("timeout_red", &["b1".into()], true, "sleep 2", 1, None, None)
            .unwrap();
        assert_eq!(dir_oracle.graph().nodes["b1"].status, "DISPROVED");
        dir_oracle
            .check_cmd("bash_syn_red", &["b1".into()], true, "if then fi", 10, None, None)
            .unwrap();
        assert_eq!(dir_oracle.graph().nodes["b1"].status, "DISPROVED");

        dir_oracle.record_observation("ext_syn", &["b1".into()], true, false, false, "SyntaxError: bad syntax", "pytest");
        assert_eq!(dir_oracle.graph().nodes["b1"].status, "DISPROVED");
        dir_oracle.record_observation("ext_mod", &["b1".into()], true, false, false, "ModuleNotFoundError: No module named 'foo'", "pytest");
        assert_eq!(dir_oracle.graph().nodes["b1"].status, "DISPROVED");
        dir_oracle.record_observation("ext_sh", &["b1".into()], true, false, false, "bash: -c: line 1: syntax error near unexpected token `then'", "bash");
        assert_eq!(dir_oracle.graph().nodes["b1"].status, "DISPROVED");
        dir_oracle.record_observation("ext_to", &["b1".into()], true, false, true, "TIMEOUT", "pytest");
        assert_eq!(dir_oracle.graph().nodes["b1"].status, "DISPROVED");
        dir_oracle.record_observation("ext_real", &["b1".into()], true, false, false, "AssertionError: 1 != 2", "pytest");
        assert_eq!(dir_oracle.graph().nodes["b1"].status, "RED_CONFIRMED");

        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn b3_invalid_line_anchors_and_non_host_axiom_skip_git() {
        let mut src = MemorySourceView::new("mem://nonhost");
        src.insert("src/lib.rs", "\npub fn f() -> i32 {\n    1\n}\n");
        src.insert("Makefile", "test:\n\techo ok\n");

        let mut oracle = Oracle::new();
        oracle.init_from_source(&src).unwrap();
        oracle
            .note_with_source(
                "@bad_zero = plan(\"zero line\", src/lib.rs:L0)\n\
                 @bad_zero_plain = plan(\"zero plain\", src/lib.rs:0)\n\
                 @bad_str = plan(\"bogus line\", src/lib.rs:Lbogus)\n\
                 @bad_rev = plan(\"reversed range\", src/lib.rs:L5-2)\n\
                 @bad_rev_l = plan(\"reversed L range\", src/lib.rs:L5-L2)\n\
                 @bad_eof = plan(\"past eof range\", src/lib.rs:L1-L99)\n\
                 @bad_blank = plan(\"single blank line\", src/lib.rs:L1)\n\
                 @ok_range = plan(\"plain range\", src/lib.rs:L2-4)\n\
                 @ok_lrange = plan(\"L-prefixed range\", src/lib.rs:L1-L4)\n\
                 @ok_plain_line = plan(\"plain colon line\", src/lib.rs:2)\n\
                 @ok_plain_range = plan(\"plain colon range\", src/lib.rs:2-4)\n\
                 @ok_makefile = plan(\"makefile anchor\", Makefile:1)\n\
                 @ax_ok = axiom(\"documented\", src/lib.rs:L2)",
                &src,
            )
            .unwrap();
        assert_eq!(oracle.graph().nodes["bad_zero"].status, "UNVERIFIED");
        assert_eq!(oracle.graph().nodes["bad_zero_plain"].status, "UNVERIFIED");
        assert_eq!(oracle.graph().nodes["bad_str"].status, "UNVERIFIED");
        assert_eq!(oracle.graph().nodes["bad_rev"].status, "UNVERIFIED");
        assert_eq!(oracle.graph().nodes["bad_rev_l"].status, "UNVERIFIED");
        assert_eq!(oracle.graph().nodes["bad_eof"].status, "UNVERIFIED");
        assert_eq!(oracle.graph().nodes["bad_blank"].status, "UNVERIFIED");
        assert_eq!(oracle.graph().nodes["ok_range"].status, "ANCHORED_LINE");
        assert_eq!(oracle.graph().nodes["ok_lrange"].status, "ANCHORED_LINE");
        assert_eq!(oracle.graph().nodes["ok_plain_line"].status, "ANCHORED_LINE");
        assert_eq!(oracle.graph().nodes["ok_plain_range"].status, "ANCHORED_LINE");
        assert_eq!(oracle.graph().nodes["ok_makefile"].status, "ANCHORED_LINE");
        let ax = &oracle.graph().nodes["ax_ok"];
        assert!(ax.proof.contains("file_hash="), "got {:?}", ax.proof);
        assert!(!ax.proof.contains("commit="), "non-host axiom must not invoke host git: {:?}", ax.proof);
    }

    #[test]
    fn public_struct_field_addition_emits_deterministic_unknown_surface() {
        let mut src = MemorySourceView::new("mem://struct_surf");
        src.insert(
            "include/api.h",
            "struct Config {\n  std::vector<uint64_t> items;\n};\n",
        );
        src.insert(
            "src/model.rs",
            "pub struct Options {\n    pub limit: usize,\n}\n",
        );

        let mut oracle = Oracle::new();
        oracle.init_from_source(&src).unwrap();
        let r0 = oracle.ask_receipt_with_source(None, &src);
        assert!(
            !r0.unknowns.iter().any(|u| u.starts_with("public_struct_field_added:")),
            "baseline must not flag existing fields: {:?}",
            r0.unknowns
        );

        // Mutate existing public structs to add new fields (non-optional with 0 direct tests -> HARD TAINT).
        src.insert(
            "include/api.h",
            "struct Config {\n  std::vector<uint64_t> items;\n  uint64_t threshold = 0;\n};\n",
        );
        src.insert(
            "src/model.rs",
            "pub struct Options {\n    pub limit: usize,\n    pub floor: u64,\n}\n",
        );
        oracle.refresh(&src, 1).unwrap();
        let r1 = oracle.ask_receipt_with_source(None, &src);
        assert!(
            r1.unknowns.iter().any(|u| u == "public_struct_field_added:include/api.h::Config.threshold"),
            "expected C++ public_struct_field_added surface, got {:?}",
            r1.unknowns
        );
        assert!(
            r1.taints.iter().any(|t| t == "untested_public_struct_field_added:include/api.h::Config.threshold"),
            "expected hard taint for untested non-optional public struct field, got {:?}",
            r1.taints
        );
        assert_eq!(r1.verdict, "TAINTED", "untested non-optional public struct field must taint verdict");
        assert!(
            r1.unknowns.iter().any(|u| u == "public_struct_field_added:src/model.rs::Options.floor"),
            "expected Rust public_struct_field_added surface, got {:?}",
            r1.unknowns
        );
        assert!(
            r1.trust_items.iter().any(|t| t.contains("PUBLIC_STRUCT_FIELD_ADDED")),
            "expected trust item warning, got {:?}",
            r1.trust_items
        );

        // Switching to std::optional / Option OR adding a direct struct test clears the hard taint!
        src.insert(
            "include/api.h",
            "struct Config {\n  std::vector<uint64_t> items;\n  std::optional<uint64_t> threshold;\n};\n",
        );
        src.insert(
            "tests/options_test.rs",
            "fn test_default_options() { let _o = Options{ limit: 1, floor: 0 }; }\n",
        );
        oracle.refresh(&src, 2).unwrap();
        let r2 = oracle.ask_receipt_with_source(None, &src);
        assert!(
            !r2.taints.iter().any(|t| t.starts_with("untested_public_struct_field_added:")),
            "optional field + directly tested struct must clear hard taint, got {:?}",
            r2.taints
        );
    }

    #[test]
    fn v012_mount_prefix_normalization_boundary_cut_and_async_edges() {
        let mut src = MemorySourceView::new("mem://v012_cut");
        src.insert(
            "src/producer.rs",
            "use crate::queue;\npub fn enqueue(msg: u32) {\n    std::thread::spawn(move || { inbox.send(msg).ok(); });\n}\n",
        );
        src.insert(
            "src/consumer.rs",
            "pub fn drain_once() {\n    let _ = inbox.try_recv();\n}\n",
        );
        src.insert(
            "src/queue.rs",
            "pub fn helper() -> usize { 1 }\n",
        );
        src.insert(
            "tests/unit_test.rs",
            "fn test_helper() { let _ = helper(); }\n",
        );

        let mut oracle = Oracle::new();
        oracle.init_from_source(&src).unwrap();
        // Leading /app/ mount prefix normalizes cleanly to `src/producer.rs:L2`
        oracle
            .note_with_source("@p1 = plan(\"check enqueue\", /app/src/producer.rs:L2)", &src)
            .unwrap();
        assert_eq!(oracle.graph().nodes["p1"].status, "ANCHORED_LINE");
        assert_eq!(oracle.graph().nodes["p1"].anchor, "src/producer.rs:L2");

        // Scale-invariant cut around `src/producer.rs`:
        // - `src/consumer.rs` appears via explicit `async_boundary` (`shared:inbox`)!
        // - `src/queue.rs` appears via `imports`!
        // - `sym:producer::enqueue` appears in `untested_public_entries` (0 test callers), while `helper` is tested!
        let core: std::collections::BTreeSet<String> = ["src/producer.rs".to_string()].into_iter().collect();
        let cut = crate::native_graph::compute_boundary_cut(oracle.graph(), &core, |p| p.starts_with("tests/"));
        assert!(
            cut.outside_boundaries.iter().any(|(f, _, _)| f == "src/consumer.rs"),
            "expected async sibling src/consumer.rs in outside_boundaries: {:?}",
            cut.outside_boundaries
        );
        assert!(
            cut.outside_boundaries.iter().any(|(f, _, _)| f == "src/queue.rs"),
            "expected imported src/queue.rs in outside_boundaries: {:?}",
            cut.outside_boundaries
        );
        assert!(
            cut.untested_public_entries.iter().any(|s| s.contains("enqueue")),
            "expected untested PUBLIC_ENTRY enqueue: {:?}",
            cut.untested_public_entries
        );
        assert!(
            cut.async_boundaries.iter().any(|a| a.contains("shared:inbox")),
            "expected explicit shared:inbox async_boundary edge: {:?}",
            cut.async_boundaries
        );

        // Worker packet `ask src/producer.rs` surfaces `[BOUNDARIES]` within budget!
        let pkt = oracle.ask_packet_with_source("src/producer.rs", 599, &src);
        assert!(pkt.contains("[BOUNDARIES]"), "packet missing [BOUNDARIES]:\n{pkt}");
        assert!(pkt.contains("src/consumer.rs"), "packet missing async outside boundary:\n{pkt}");
    }

    #[test]
    fn v012_astra_p0_gitignore_unavailable_source_and_refresh_parity() {
        // P0-1: Clean git repo with gitignored `.py` file must NOT produce false taints on `ask_receipt(None)`.
        let td = std::env::temp_dir().join(format!("onto_v012_p0_gitignore_{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(&td).unwrap();
        let git_ok = std::process::Command::new("git")
            .args(["-C", &td.to_string_lossy(), "init", "-q"])
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        assert!(git_ok, "git init failed");
        fs::write(td.join(".gitignore"), "ignored_dir/\n").unwrap();
        fs::write(td.join("main.py"), "def run():\n    return 1\n").unwrap();
        let _ = std::process::Command::new("git")
            .args(["-C", &td.to_string_lossy(), "add", ".gitignore", "main.py"])
            .status();
        let _ = std::process::Command::new("git")
            .args([
                "-C",
                &td.to_string_lossy(),
                "-c",
                "user.email=test@example.com",
                "-c",
                "user.name=Test",
                "commit",
                "-q",
                "-m",
                "init",
            ])
            .status();
        fs::create_dir_all(td.join("ignored_dir")).unwrap();
        fs::write(td.join("ignored_dir/scratch.py"), "import marshal\ndef junk():\n    return 0\n").unwrap();

        let mut oracle = Oracle::new();
        oracle.init(&td).unwrap();
        assert!(!oracle.graph().anchors.contains_key("ignored_dir/scratch.py"));
        let r_clean = oracle.ask_receipt(None);
        assert!(
            !r_clean.taints.iter().any(|t| t.starts_with("new_imports_vs_baseline:") || t.starts_with("unaccounted_touched_paths:")),
            "P0-1: gitignored file must NOT taint clean repo, got taints={:?}",
            r_clean.taints
        );
        let _ = fs::remove_dir_all(&td);

        // P0-2: Unavailable SourceView (manifest failure) must emit `scan_incomplete:` unknown AND distinct receipt_id.
        struct BrokenView;
        impl SourceView for BrokenView {
            fn manifest(&self) -> Result<Vec<String>, String> {
                Err("container_offline".into())
            }
            fn read(&self, _rel_path: &str) -> Result<String, String> {
                Err("container_offline".into())
            }
        }
        let mut mem = MemorySourceView::new("mem://p0_2");
        mem.insert("app.py", "def ok():\n    return 1\n");
        let mut o2 = Oracle::new();
        o2.init_from_source(&mem).unwrap();
        o2.note_with_source("@inv1 = inv(\"returns 1\", app.py:L1)", &mem).unwrap();
        let r_ok = o2.ask_receipt_with_source(None, &mem);
        let r_err = o2.ask_receipt_with_source(None, &BrokenView);
        assert_ne!(r_ok.receipt_hash, r_err.receipt_hash, "P0-2: errored mount must have distinct receipt_id");
        assert!(
            r_err.unknowns.iter().any(|u| u.starts_with("scan_incomplete:manifest_failed:")),
            "P0-2: expected scan_incomplete unknown, got {:?}",
            r_err.unknowns
        );

        // P0-3: Refresh after deleting a file prunes anchors + stale async_boundary edges and stales working nodes.
        let mut m3 = MemorySourceView::new("mem://p0_3");
        m3.insert("src/a.rs", "pub fn send_it() { std::thread::spawn(|| { tx.send(1).ok(); }); }\n");
        m3.insert("src/b.rs", "pub fn recv_it() { let _ = tx.recv(); }\n");
        let mut o3 = Oracle::new();
        o3.init_from_source(&m3).unwrap();
        o3.note_with_source("@n_b = plan(\"check b\", src/b.rs:L1)", &m3).unwrap();
        assert!(o3.graph().edges.iter().any(|e| e.rel == "async_boundary"));
        m3.remove("src/b.rs");
        o3.refresh(&m3, 1).unwrap();
        assert!(!o3.graph().anchors.contains_key("src/b.rs"), "P0-3: deleted file must be pruned from anchors");
        assert!(
            !o3.graph().edges.iter().any(|e| e.rel == "async_boundary" && e.dst == "file:src/b.rs"),
            "P0-3: stale async_boundary edge must be pruned on refresh"
        );
        assert_eq!(o3.graph().nodes["n_b"].status, "STALE", "P0-3: working node on deleted file must stale");
    }

    #[test]
    fn v012_astra_p1_multicrate_visibility_inline_test_range_and_budget() {
        // P1-1 + P1-2: Multi-crate Cargo workspace with two `src/lib.rs`, inline Rust `#[test]`, and `mod sub;` -> `sub/mod.rs`.
        let td = std::env::temp_dir().join(format!("onto_v012_p1_cargo_{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(td.join("app/src/sub")).unwrap();
        fs::create_dir_all(td.join("leaf/src")).unwrap();
        fs::write(td.join("Cargo.toml"), "[workspace]\nmembers = [\"app\", \"leaf\"]\nresolver = \"2\"\n").unwrap();
        fs::write(
            td.join("app/Cargo.toml"),
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nleaf = { path = \"../leaf\" }\n",
        ).unwrap();
        fs::write(
            td.join("leaf/Cargo.toml"),
            "[package]\nname = \"leaf\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        ).unwrap();
        fs::write(
            td.join("app/src/lib.rs"),
            "mod sub;\npub fn app_id() -> u32 { leaf::leaf_id() + sub::helper() }\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_app_id() { assert!(app_id() > 0); }\n}\n",
        ).unwrap();
        fs::write(td.join("app/src/sub/mod.rs"), "pub fn helper() -> u32 { 1 }\n").unwrap();
        fs::write(td.join("leaf/src/lib.rs"), "pub fn leaf_id() -> u32 { 41 }\n").unwrap();

        let mut o = Oracle::new();
        o.init(&td).unwrap();
        // Distinct non-colliding symbol IDs for duplicate `lib.rs` stems
        assert!(o.graph().nodes.contains_key("sym:app/src/lib::app_id"), "nodes={:?}", o.graph().nodes.keys().collect::<Vec<_>>());
        assert!(o.graph().nodes.contains_key("sym:leaf/src/lib::leaf_id"));
        // `mod sub;` resolves to `app/src/sub/mod.rs`
        assert!(o.graph().edges.iter().any(|e| e.src == "file:app/src/lib.rs" && e.rel == "imports" && e.dst == "file:app/src/sub/mod.rs"));
        // Structural `cargo metadata` emits `cargo_dep:leaf` edge from `app/src/lib.rs` -> `leaf/src/lib.rs`
        assert!(
            o.graph().edges.iter().any(|e| e.src == "file:app/src/lib.rs" && e.rel == "imports" && e.dst == "file:leaf/src/lib.rs"),
            "P1-1: cargo metadata must emit app -> leaf import edge; edges={:?}",
            o.graph().edges.iter().filter(|e| e.rel == "imports").collect::<Vec<_>>()
        );
        // Inline Rust `#[cfg(test)]` `test_app_id` clears `app_id` from `untested_public_entries`!
        let cut = o.ask_boundaries(&["app/src/lib.rs".into()]);
        assert!(
            !cut.untested_public_entries.iter().any(|s| s.contains("app_id")),
            "P1-2: inline Rust #[test] calling app_id must clear UNTESTED_PUB, got {:?}",
            cut.untested_public_entries
        );
        // `ask plan` keeps `app/src/lib.rs` and `leaf/src/lib.rs` in 2 separate slices/waves!
        o.note("@p_leaf = plan(\"leaf\", leaf/src/lib.rs:L1)\n@p_app = plan(\"app\", app/src/lib.rs:L2)\n@p_bad = plan(\"bad\", app/src/lib.rs:L999)\n").unwrap();
        let (slices, waves, _) = o.ask_plan();
        assert_eq!(slices.len(), 2, "P1-1: two lib.rs crates must stay 2 distinct slices, got {:?}", slices);
        assert!(waves >= 2, "P1-1: app depends on leaf -> expected >=2 waves, got {waves}");
        assert!(!slices.iter().any(|s| s.nodes.iter().any(|n| n == "p_bad")), "P1-7: UNVERIFIED node must be excluded from plan");
        let plan_json = o.ask_plan_json();
        assert!(plan_json.contains("\"outside_boundaries\":"), "P1-5: plan json missing outside_boundaries");
        assert!(plan_json.contains("\"untested_public_entries\":"), "P1-5: plan json missing untested_public_entries");
        let _ = fs::remove_dir_all(&td);

        // P1-3 + P1-4 + P1-6 + P1-7 + P2-2 in one fast in-memory fixture
        let mut src = MemorySourceView::new("mem://v012_p1_all");
        src.insert("include/sensor.hpp", "class Reading {\n  int secret_ = 0;\npublic:\n  int value = 0;\n  int read() const;\nprivate:\n  void reset_internal();\n};\n");
        src.insert("pkg/model.py", "from dataclasses import dataclass\nimport util\n@dataclass\nclass Item:\n    name: str\n");
        src.insert("pkg/util.ts", "export function nope() { return 1; }\n");
        src.insert("pkg/types.rs", "pub struct Boxed {\n    pub count: usize,\n    inner: usize,\n}\n");
        src.insert("pkg/cfg.go", "package pkg\ntype Cfg struct {\n    Host string\n    secret string\n}\n");
        src.insert("tests/test_comment_only.py", "# Reading Item Boxed Cfg mentioned only in comment!\ndef test_noop():\n    assert True\n");
        src.insert("dir_a/w.rs", "pub fn fa() { let _ = mu.lock(); }\n");
        src.insert("dir_b/w.rs", "pub fn fb() { let _ = mu.lock(); }\n");

        let mut o2 = Oracle::new();
        o2.init_from_source(&src).unwrap();
        // P1-2: C++ `class` `read()` is PUBLIC_ENTRY, `reset_internal()` is NOT.
        assert!(o2.graph().nodes.values().any(|n| n.id.contains("Reading::read") && n.proof.contains("PUBLIC_ENTRY")));
        assert!(!o2.graph().nodes.values().any(|n| n.id.contains("reset_internal") && n.proof.contains("PUBLIC_ENTRY")));
        // P1-6: Python `import util` must NOT link to `pkg/util.ts`!
        assert!(!o2.graph().edges.iter().any(|e| e.src == "file:pkg/model.py" && e.dst == "file:pkg/util.ts"));
        // P1-4: Disjoint dirs `dir_a/w.rs` and `dir_b/w.rs` must NOT link via `async_boundary`!
        assert!(!o2.graph().edges.iter().any(|e| e.rel == "async_boundary" && e.src == "file:dir_a/w.rs" && e.dst == "file:dir_b/w.rs"));

        // P1-7: Range anchor `:L3-L5` matching line 4 reports 0 relocations on unchanged bytes.
        o2.note_with_source("@r1 = inv(\"item class\", pkg/model.py:L3-L5, \"class Item\")", &src).unwrap();
        let (reloc, staled) = o2.refresh_anchors(Some(&src));
        assert_eq!((reloc, staled), (0, 0), "P1-7: unchanged range anchor must have 0 relocations & 0 stale");

        // P2-2: Tiny budget `--budget 1` must obey strict char limit (no 320-byte floor).
        let tiny_pkt = o2.ask_packet_with_source("pkg/model.py", 1, &src);
        assert!(tiny_pkt.len() <= 4, "P2-2: budget=1 must not emit 320-byte packet, got len={}", tiny_pkt.len());

        // P1-3: Add PRIVATE fields (must NOT taint) + PUBLIC fields (MUST taint even when tests mention names in comments!).
        src.insert("include/sensor.hpp", "class Reading {\n  int secret_ = 0;\n  int cached_ = 0;\npublic:\n  int value = 0;\n  int extra_pub = 0;\n  int read() const;\nprivate:\n  void reset_internal();\n};\n");
        src.insert("pkg/model.py", "from dataclasses import dataclass\nimport util\n@dataclass\nclass Item:\n    name: str\n    weight: int = 0\n");
        src.insert("pkg/types.rs", "pub struct Boxed {\n    pub count: usize,\n    pub extra: usize,\n    inner: usize,\n    priv_added: usize,\n}\n");
        src.insert("pkg/cfg.go", "package pkg\ntype Cfg struct {\n    Host string\n    Port int\n    secret string\n    privAdded int\n}\n");
        let rec = o2.ask_receipt_with_source(None, &src);
        assert!(rec.taints.iter().any(|t| t == "untested_public_struct_field_added:include/sensor.hpp::Reading.extra_pub"), "taints={:?}", rec.taints);
        assert!(!rec.taints.iter().any(|t| t.contains("cached_")), "private C++ field must not taint: {:?}", rec.taints);
        assert!(rec.taints.iter().any(|t| t == "untested_public_struct_field_added:pkg/model.py::Item.weight"), "Python @dataclass field must taint: {:?}", rec.taints);
        assert!(rec.taints.iter().any(|t| t == "untested_public_struct_field_added:pkg/types.rs::Boxed.extra"), "Rust pub field must taint: {:?}", rec.taints);
        assert!(!rec.taints.iter().any(|t| t.contains("priv_added")), "Rust private field must not taint: {:?}", rec.taints);
        assert!(rec.taints.iter().any(|t| t == "untested_public_struct_field_added:pkg/cfg.go::Cfg.Port"), "Go exported field must taint: {:?}", rec.taints);
        assert!(!rec.taints.iter().any(|t| t.contains("privAdded")), "Go unexported field must not taint: {:?}", rec.taints);
    }

    #[test]
    fn v012_astra_reverify_fixes_read_err_git_sub_unicode_block_comment_first_field_and_parity() {
        // 1. P0-2: Read error on a listed test file must emit `scan_incomplete`, NEVER `dropped_p2p_test`!
        struct ReadFailTestView;
        impl SourceView for ReadFailTestView {
            fn manifest(&self) -> Result<Vec<String>, String> {
                Ok(vec!["math.py".into(), "tests/test_math.py".into()])
            }
            fn read(&self, rel_path: &str) -> Result<String, String> {
                if rel_path == "tests/test_math.py" {
                    Err("permission_denied".into())
                } else {
                    Ok("def total(x):\n    return x\n".into())
                }
            }
        }
        let mut base_mem = MemorySourceView::new("mem://reverify_p02");
        base_mem.insert("math.py", "def total(x):\n    return x\n");
        base_mem.insert("tests/test_math.py", "def test_total():\n    assert True\n");
        let mut o_p02 = Oracle::new();
        o_p02.init_from_source(&base_mem).unwrap();
        let r_read_err = o_p02.ask_receipt_with_source(None, &ReadFailTestView);
        assert!(
            r_read_err.unknowns.iter().any(|u| u.starts_with("scan_incomplete:read_failed:tests/test_math.py:")),
            "P0-2: expected scan_incomplete on unreadable test, got {:?}",
            r_read_err.unknowns
        );
        assert!(
            !r_read_err.taints.iter().any(|t| t.starts_with("dropped_p2p_test:")),
            "P0-2: unreadable test must NEVER be reported as dropped_p2p_test, got {:?}",
            r_read_err.taints
        );

        // 2. P1-A: Git `-z` preserves non-ASCII tracked files (`café.py`) AND Git subdirectory respects `.gitignore`.
        let td = std::env::temp_dir().join(format!("onto_v012_reverify_git_{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(td.join("sub/cache")).unwrap();
        let _ = std::process::Command::new("git").args(["-C", &td.to_string_lossy(), "init", "-q"]).status();
        fs::write(td.join(".gitignore"), "sub/cache/\n").unwrap();
        fs::write(td.join("app.py"), "def ok():\n    return 1\n").unwrap();
        fs::write(td.join("café.py"), "def coffee():\n    return 2\n").unwrap();
        fs::write(td.join("sub/keep.py"), "def keep():\n    return 3\n").unwrap();
        fs::write(td.join("sub/cache/generated.py"), "import marshal\ndef gen():\n    return 4\n").unwrap();
        let _ = std::process::Command::new("git")
            .args(["-C", &td.to_string_lossy(), "add", ".gitignore", "app.py", "café.py", "sub/keep.py"])
            .status();
        let _ = std::process::Command::new("git")
            .args(["-C", &td.to_string_lossy(), "-c", "user.email=t@e.com", "-c", "user.name=T", "commit", "-q", "-m", "init"])
            .status();
        let mut o_root = Oracle::new();
        o_root.init(&td).unwrap();
        assert!(o_root.graph().anchors.contains_key("café.py"), "P1-A: non-ASCII tracked file must be indexed");
        let mut o_sub = Oracle::new();
        o_sub.init(&td.join("sub")).unwrap();
        assert!(o_sub.graph().anchors.contains_key("keep.py"));
        assert!(!o_sub.graph().anchors.contains_key("cache/generated.py"), "P1-A: gitignored file in subdir must be excluded");
        let _ = fs::remove_dir_all(&td);

        // 3. P1-B + P1-C + P1-D + P1-E + P1-F in one fast in-memory fixture
        let mut mem = MemorySourceView::new("mem://reverify_p1");
        mem.insert("app/src/lib.rs", "pub fn app_id() -> u32 { 1 }\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() { assert_eq!(super::app_id(), 1); }\n}\n");
        mem.insert("leaf/src/lib.rs", "pub fn app_id() -> u32 { 2 }\n");
        mem.insert("src/a.rs", "pub struct PrivOnly {\n    priv_x: usize,\n}\npub fn fa() { let lock = Mutex::new(1); }\n");
        mem.insert("src/b.rs", "pub fn fb() { let lock = Mutex::new(2); }\n");
        mem.insert("include/sensor.hpp", "struct Sensor {\n  int base = 0;\n};\n");
        mem.insert("tests/sensor_test.cc", "/*\n  Sensor{};\n*/\nvoid test_noop() {}\n");
        mem.insert("pkg/limits.py", "from . import helper\nclass Limits:\n    def measure(self):\n        return 1\n");
        mem.insert("pkg/helper.py", "def help_fn():\n    return 2\n");

        let mut o = Oracle::new();
        o.init_from_source(&mem).unwrap();

        // P1-B: `super::app_id()` in app tests must NOT clear leaf's `app_id`!
        let leaf_cut = o.ask_boundaries(&["leaf/src/lib.rs".into()]);
        assert!(
            leaf_cut.untested_public_entries.iter().any(|s| s.contains("leaf/src/lib::app_id")),
            "P1-B: leaf::app_id must remain UNTESTED_PUB, got {:?}",
            leaf_cut.untested_public_entries
        );
        // P1-D: Independent local `let lock = Mutex::new(...)` must NOT create `shared:lock` cross-file edge!
        assert!(
            !o.graph().edges.iter().any(|e| e.rel == "async_boundary" && e.note == "shared:lock"),
            "P1-D: generic local lock must not emit shared:lock cross-file edge"
        );
        // P1-F: MemorySourceView (Docker path) marks Python public class method `Limits::measure` as PUBLIC_ENTRY
        // AND resolves `from . import helper`!
        assert!(
            o.graph().nodes.values().any(|n| n.id.contains("Limits::measure") && n.proof.contains("PUBLIC_ENTRY")),
            "P1-F: Python class method must be PUBLIC_ENTRY without host python3"
        );
        assert!(
            o.graph().edges.iter().any(|e| e.src == "file:pkg/limits.py" && e.rel == "imports" && e.dst == "file:pkg/helper.py"),
            "P1-F: `from . import helper` must resolve without host python3"
        );

        // P1-C: C++ `/* Sensor{}; */` block comment must NOT clear field taint, AND existing `PrivOnly` gaining its FIRST `pub` field MUST taint!
        mem.insert("src/a.rs", "pub struct PrivOnly {\n    priv_x: usize,\n    pub first_pub: usize,\n}\npub fn fa() { let lock = Mutex::new(1); }\n");
        mem.insert("include/sensor.hpp", "struct Sensor {\n  int base = 0;\n  int scale = 0;\n};\n");
        let r_fields = o.ask_receipt_with_source(None, &mem);
        assert!(
            r_fields.taints.iter().any(|t| t == "untested_public_struct_field_added:include/sensor.hpp::Sensor.scale"),
            "P1-C: block comment Sensor{{}} must NOT clear taint, got {:?}",
            r_fields.taints
        );
        assert!(
            r_fields.taints.iter().any(|t| t == "untested_public_struct_field_added:src/a.rs::PrivOnly.first_pub"),
            "P1-C: existing struct gaining FIRST public field must taint, got {:?}",
            r_fields.taints
        );

        // P1-E: STALE node excluded from `ask_plan`, and UNVERIFIED node excluded from `ask_packet` `[YOUR_TASK]`.
        o.note_with_source("@n_ok = plan(\"ok\", pkg/helper.py:L1)\n@n_bad = plan(\"bad\", pkg/helper.py:L999)\n", &mem).unwrap();
        let pkt = o.ask_packet_with_source("pkg/helper.py", 500, &mem);
        assert!(pkt.contains("n_ok"), "live node should appear in packet:\n{pkt}");
        assert!(!pkt.contains("n_bad"), "P1-E: UNVERIFIED node must NOT appear in packet:\n{pkt}");
        mem.insert("pkg/helper.py", "def renamed_fn():\n    return 2\n");
        o.refresh(&mem, 1).unwrap();
        assert_eq!(o.graph().nodes["n_ok"].status, "STALE");
        let (slices, _, _) = o.ask_plan_with_source(&mem);
        assert!(!slices.iter().any(|s| s.nodes.iter().any(|id| id == "n_ok")), "P1-E: STALE node must NOT be scheduled in ask_plan");
        // Multi-line C++ method declaration ending in `) const;` must NEVER be parsed as a public struct field (`LsmDb.const`)!
        mem.insert(
            "include/lsm_db.h",
            "class LsmDb {\n public:\n  bool Get(const char* key, char* value) const;\n};\n",
        );
        let mut o2 = Oracle::new();
        o2.init_from_source(&mem).unwrap();
        mem.insert(
            "include/lsm_db.h",
            "class LsmDb {\n public:\n  bool Get(const char* key, char* value,\n           int snapshot) const;\n  int real_added_field = 0;\n};\n",
        );
        let r_cpp_ml = o2.ask_receipt_with_source(None, &mem);
        assert!(
            !r_cpp_ml.taints.iter().any(|t| t.contains("LsmDb.const") || t.contains("LsmDb.snapshot")),
            "multi-line C++ method must NOT emit bogus LsmDb.const/snapshot taint: {:?}",
            r_cpp_ml.taints
        );
        assert!(
            r_cpp_ml.taints.iter().any(|t| t == "untested_public_struct_field_added:include/lsm_db.h::LsmDb.real_added_field"),
            "real C++ public field addition must still taint: {:?}",
            r_cpp_ml.taints
        );
    }

    #[test]
    fn v0121_import_cycle_scc_merge_payload_type_async_and_py_ast_calls() {
        // 1. Pre-existing Python circular import (`app.py <-> commands.py`) collapses into ONE non-cyclic slice,
        //    while an explicit spec cycle (`@x -depends_on-> @y -depends_on-> @x`) still sets `cycle_broken=true`.
        let mut mem = MemorySourceView::new("mem://v0121_scc");
        mem.insert("pkg/app.py", "from . import commands\ndef start():\n    return commands.run()\n");
        mem.insert("pkg/commands.py", "from . import app\ndef run():\n    return 1\n");
        mem.insert("pkg/leaf.py", "def helper():\n    return 2\n");
        let mut o = Oracle::new();
        o.init_from_source(&mem).unwrap();
        o.note_with_source(
            "@p_app = plan(\"app\", pkg/app.py:L2)\n@p_cmd = plan(\"cmd\", pkg/commands.py:L2)\n@p_leaf = plan(\"leaf\", pkg/leaf.py:L1)\n@p_app -depends_on-> @p_leaf\n",
            &mem,
        )
        .unwrap();
        let (slices, waves, _) = o.ask_plan_with_source(&mem);
        assert!(
            slices.iter().all(|s| !s.cycle_broken),
            "circular repo import must collapse into one slice without cycle_broken, got {:?}",
            slices
        );
        assert_eq!(slices.len(), 2, "expected leaf + merged app+commands slice, got {:?}", slices);
        assert_eq!(waves, 2, "expected leaf in wave 0 and merged app+commands in wave 1");
        // Adding an explicit cycle (`@p_app -depends_on-> @p_cmd -depends_on-> @p_app`) sets `cycle_broken=true`.
        o.note_with_source("@p_app -depends_on-> @p_cmd\n@p_cmd -depends_on-> @p_app\n", &mem).unwrap();
        let (cyc_slices, _, _) = o.ask_plan_with_source(&mem);
        assert!(
            cyc_slices.iter().any(|s| s.cycle_broken),
            "explicit depends_on cycle must still set cycle_broken=true, got {:?}",
            cyc_slices
        );

        // 2. Channel payload-type pairing links renamed/wrapped `Sender<WorkEvent>` -> `Receiver<WorkEvent>`.
        let mut mem2 = MemorySourceView::new("mem://v0121_chan_type");
        mem2.insert("src/hub.rs", "pub struct Hub { out: std::sync::mpsc::Sender<WorkEvent> }\n");
        mem2.insert("src/worker.rs", "pub struct Worker { inp: std::sync::mpsc::Receiver<WorkEvent> }\n");
        let mut o2 = Oracle::new();
        o2.init_from_source(&mem2).unwrap();
        let cut = o2.ask_boundaries(&["src/hub.rs".into()]);
        assert!(
            cut.async_boundaries.iter().any(|a| a.contains("chan_type:WorkEvent") && a.contains("src/worker.rs")),
            "expected directional chan_type:WorkEvent edge to src/worker.rs, got {:?}",
            cut.async_boundaries
        );

        // 3. Real disk `python:ast` emits `py_ast_call` edges clearing `UNTESTED_PUB` on called class methods!
        let td = std::env::temp_dir().join(format!("onto_v0121_py_calls_{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(td.join("pkg")).unwrap();
        fs::create_dir_all(td.join("tests")).unwrap();
        fs::write(td.join("pkg/calc.py"), "class Calc:\n    def add_one(self, x):\n        return x + 1\n    def dead_api(self):\n        return 0\n").unwrap();
        fs::write(td.join("tests/test_calc.py"), "from pkg.calc import Calc\ndef test_add():\n    c = Calc()\n    assert c.add_one(1) == 2\n").unwrap();
        let mut o3 = Oracle::new();
        o3.init(&td).unwrap();
        let cut3 = o3.ask_boundaries(&["pkg/calc.py".into()]);
        assert!(
            !cut3.untested_public_entries.iter().any(|s| s.contains("add_one")),
            "python:ast call edge must clear tested add_one, got {:?}",
            cut3.untested_public_entries
        );
        assert!(
            cut3.untested_public_entries.iter().any(|s| s.contains("dead_api")),
            "uncalled dead_api must stay UNTESTED_PUB, got {:?}",
            cut3.untested_public_entries
        );
        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn v0121_evidence_files_excluded_from_editable_slices_and_templates_indexed() {
        let mut mem = MemorySourceView::new("mem://v0121_slices_and_templates");
        mem.insert("crash_report.txt", "Flush 352 missed key pk:000237\n");
        mem.insert("templates/layout.html", "<nav><a href=\"/home\">Home</a></nav>\n");
        mem.insert("src/core.py", "def fix_me(x):\n    return x\n");
        mem.insert(
            "src/unrelated_locks.py",
            "import threading\na = threading.Lock()\nb = threading.Lock()\nc = threading.Lock()\nd = threading.Lock()\n",
        );

        let mut o = Oracle::new();
        o.init_from_source(&mem).unwrap();
        assert!(o.graph().anchors.contains_key("crash_report.txt"), ".txt incident report must be anchored on init");
        assert!(o.graph().anchors.contains_key("templates/layout.html"), ".html template must be anchored on init");
        assert!(
            !o.graph().nodes.values().any(|n| n.kind == "symbol" && n.anchor.starts_with("templates/layout.html")),
            "non-code template must not generate fake symbol nodes"
        );

        o.note_with_source(
            "@inc = bug(\"flush 352 missed key\", crash_report.txt:L1)\n\
             @nav = constraint(\"preserve layout nav\", templates/layout.html:L1)\n\
             @p_fix = plan(\"fix core\", src/core.py:L1)\n\
             @p_fix -guards-> @inc\n\
             @p_fix -satisfies-> @nav",
            &mem,
        )
        .unwrap();

        let (slices, _, _) = o.ask_plan_with_source(&mem);
        assert_eq!(slices.len(), 1, "only editable plan/edit file src/core.py should form an editable slice: {:?}", slices);
        assert_eq!(slices[0].editable, vec!["src/core.py".to_string()]);
        assert!(
            slices[0].readonly_deps.contains(&"crash_report.txt".to_string())
                && slices[0].readonly_deps.contains(&"templates/layout.html".to_string()),
            "evidence-only files should stay in readonly_deps: {:?}",
            slices[0].readonly_deps
        );
    }

    #[test]
    fn v0121_astra_audit_p1_scc_cycles_evidence_disjoint_inferred_py_and_bounded_cut() {
        // 1. P1-12: Connected evidence-only file with >=3 sync sites stays READ-ONLY (never promoted to editable),
        //    and both reverse-linked & unlinked evidence obligations remain represented in the DAG!
        let mut mem = MemorySourceView::new("mem://p1_12_evidence");
        mem.insert("src/edit_me.py", "from src.ev_locks import run_ev\ndef fix():\n    return run_ev()\n");
        mem.insert(
            "src/ev_locks.py",
            "import threading\na = threading.Lock()\nb = threading.Lock()\nc = threading.Lock()\ndef run_ev():\n    with a:\n        with b:\n            with c:\n                return 1\n",
        );
        mem.insert("incident.txt", "root cause line\n");
        let mut o = Oracle::new();
        o.init_from_source(&mem).unwrap();
        o.note_with_source(
            "@ev_bug = bug(\"ev lock bug\", src/ev_locks.py:L5)\n\
             @unlinked_note = constraint(\"unlinked incident constraint\", incident.txt:L1)\n\
             @p_fix = plan(\"fix edit_me\", src/edit_me.py:L2)\n\
             @ev_bug -causes-> @p_fix",
            &mem,
        )
        .unwrap();
        let (slices, _, _) = o.ask_plan_with_source(&mem);
        assert_eq!(slices.len(), 1, "evidence-only lock file must NOT be promoted to editable: {:?}", slices);
        assert_eq!(slices[0].editable, vec!["src/edit_me.py".to_string()]);
        assert!(slices[0].readonly_deps.contains(&"src/ev_locks.py".to_string()));
        assert!(slices[0].readonly_deps.contains(&"incident.txt".to_string()));
        assert!(slices[0].nodes.contains(&"ev_bug".to_string()), "reverse-linked evidence node must survive");
        assert!(slices[0].nodes.contains(&"unlinked_note".to_string()), "unlinked evidence node must survive");

        // 2. P1-13: SCC key collision (`a+b.py` singleton alongside `a.py <-> b.py` SCC) preserves ALL files,
        //    AND explicit intra-SCC `depends_on` cycle flags `cycle_broken = true` even in standalone `ask plan`!
        let mut mem_scc = MemorySourceView::new("mem://p1_13_scc");
        mem_scc.insert("src/a.py", "from src.b import fb\ndef fa():\n    return fb()\n");
        mem_scc.insert("src/b.py", "from src.a import fa\ndef fb():\n    return fa()\n");
        mem_scc.insert("src/a+b.py", "def fab():\n    return 42\n");
        let mut o_scc = Oracle::new();
        o_scc.init_from_source(&mem_scc).unwrap();
        o_scc
            .note_with_source(
                "@pa = plan(\"edit a\", src/a.py:L2)\n\
                 @pb = plan(\"edit b\", src/b.py:L2)\n\
                 @pab = plan(\"edit a+b\", src/a+b.py:L1)\n\
                 @pa -depends_on-> @pb\n\
                 @pb -depends_on-> @pa",
                &mem_scc,
            )
            .unwrap();
        let (scc_slices, _, _) = o_scc.ask_plan_with_source(&mem_scc);
        let all_editable: std::collections::BTreeSet<String> = scc_slices.iter().flat_map(|s| s.editable.iter().cloned()).collect();
        assert_eq!(all_editable.len(), 3, "SCC merge key collision must never drop files: {:?}", scc_slices);
        assert!(
            scc_slices.iter().any(|s| s.editable.contains(&"src/a.py".to_string()) && s.cycle_broken),
            "explicit depends_on cycle inside import SCC MUST flag cycle_broken=true in standalone ask plan: {:?}",
            scc_slices
        );

        // 3. P1-14: Global-fallback Python call on unrelated receiver stays `inferred:py_ast_call` and does NOT clear UNTESTED_PUB;
        //    Queue[T] emits undirected `inferred_queue_type:T` (not fake send->recv).
        let td = std::env::temp_dir().join(format!("onto_v0121_p1_14_{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(td.join("pkg")).unwrap();
        fs::create_dir_all(td.join("tests")).unwrap();
        fs::write(td.join("pkg/real_svc.py"), "class Svc:\n    def unique_secret_op(self):\n        return 1\n").unwrap();
        fs::write(td.join("tests/test_unrelated.py"), "def test_other(dummy):\n    dummy.unique_secret_op()\n").unwrap();
        fs::write(td.join("pkg/q1.py"), "from queue import Queue\nq: Queue[WorkPayload] = Queue()\n").unwrap();
        fs::write(td.join("pkg/q2.py"), "from queue import Queue\nq2: Queue[WorkPayload] = Queue()\n").unwrap();
        let mut o_py = Oracle::new();
        o_py.init(&td).unwrap();
        let cut_py = o_py.ask_boundaries(&["pkg/real_svc.py".into(), "pkg/q1.py".into()]);
        assert!(
            cut_py.untested_public_entries.iter().any(|s| s.contains("unique_secret_op")),
            "inferred global fallback call on unrelated receiver must NOT clear UNTESTED_PUB: {:?}",
            cut_py.untested_public_entries
        );
        assert!(
            cut_py.async_boundaries.iter().any(|s| s.contains("inferred_queue_type:WorkPayload")),
            "Queue[T] annotation should emit undirected inferred_queue_type: {:?}",
            cut_py.async_boundaries
        );
        let _ = fs::remove_dir_all(&td);

        // 4. P1-16 & P2-18: Bounded boundary cut preserves OUTSIDE_EDGE / UNTESTED_PUB even with 20+ core files,
        //    and oversized non-code files are surfaced in SKIPPED_NON_CODE!
        let mut mem_big = MemorySourceView::new("mem://p1_16_bounded");
        let mut targets = Vec::new();
        for i in 0..20 {
            let f = format!("src/long_module_name_number_{i:02}.py");
            mem_big.insert(&f, format!("from src.outside_dep import ext_fn\ndef pub_fn_{i:02}():\n    return ext_fn()\n"));
            targets.push(f);
        }
        mem_big.insert("src/outside_dep.py", "def ext_fn():\n    return 1\n");
        mem_big.insert("huge.txt", "x".repeat(300 * 1024));
        mem_big.insert("tpl.html", "<div>ok</div>\n");
        let mut o_big = Oracle::new();
        o_big.init_from_source(&mem_big).unwrap();
        let bounded = o_big.format_boundaries_bounded(&targets, 1400);
        assert!(bounded.len() <= 1400, "bounded cut exceeded budget: {}", bounded.len());
        assert!(bounded.contains("SKIPPED_NON_CODE: huge.txt(oversized:"), "missing skipped diagnostic:\n{bounded}");
        assert!(bounded.contains("OUTSIDE_EDGE"), "long CORE_FILES starved OUTSIDE_EDGE:\n{bounded}");
        assert!(bounded.contains("UNTESTED_PUB"), "long CORE_FILES starved UNTESTED_PUB:\n{bounded}");
        // Removing a previously-anchored template reports PRUNED_DELETED distinctly from SKIPPED_NON_CODE.
        mem_big.remove("tpl.html");
        o_big.refresh(&mem_big, 1).unwrap();
        assert!(
            o_big.pruned_deleted_anchors().unwrap_or("").contains("tpl.html(deleted)"),
            "expected deleted anchor diagnostic, got {:?}",
            o_big.pruned_deleted_anchors()
        );
        assert!(
            o_big.skipped_non_code().unwrap_or("").contains("huge.txt(oversized:"),
            "expected oversized diagnostic, got {:?}",
            o_big.skipped_non_code()
        );
    }

    #[test]
    fn v0121_astra_dogfood_regressions_shared_evidence_edge_hash_test_scc_py_const_and_long_paths() {
        // 1. P1-12 & P1-15: Linking ONE obligation on a shared evidence file preserves sibling obligation `@two`
        //    AND changes `receipt_hash`!
        let mut mem = MemorySourceView::new("mem://dogfood_ev");
        mem.insert("src/engine.rs", "pub fn run() -> i32 { 1 }\n");
        mem.insert("src/native_graph.rs", "pub fn helper_a() {}\npub fn helper_b() {}\n");
        let mut o = Oracle::new();
        o.init_from_source(&mem).unwrap();
        o.note_with_source(
            "@p = plan(\"update engine\", src/engine.rs:L1)\n\
             @one = invariant(\"inv one\", src/native_graph.rs:L1)\n\
             @two = invariant(\"inv two\", src/native_graph.rs:L2)",
            &mem,
        )
        .unwrap();
        let h_before = o.ask_receipt_with_source(None, &mem).receipt_hash;
        o.note_with_source("@p -guards-> @one", &mem).unwrap();
        let h_after = o.ask_receipt_with_source(None, &mem).receipt_hash;
        assert_ne!(h_before, h_after, "P1-15: adding edge MUST change receipt_hash");
        let (slices, _, _) = o.ask_plan_with_source(&mem);
        let all_nodes: std::collections::BTreeSet<String> =
            slices.iter().flat_map(|s| s.nodes.iter().cloned()).collect();
        assert!(all_nodes.contains("one") && all_nodes.contains("two"), "P1-12: sibling evidence node dropped: {slices:?}");

        // 2. P1-13: Test slice `tests/a+b.rs` colliding with merged SCC `a+b` gets distinct public name `test:a+b`.
        let mut mem_scc = MemorySourceView::new("mem://dogfood_scc");
        mem_scc.insert("src/a.py", "from src.b import fb\ndef fa():\n    return fb()\n");
        mem_scc.insert("src/b.py", "from src.a import fa\ndef fb():\n    return fa()\n");
        mem_scc.insert("tests/a+b.rs", "fn test_ab() {}\n");
        let mut o_scc = Oracle::new();
        o_scc.init_from_source(&mem_scc).unwrap();
        o_scc
            .note_with_source(
                "@pa = plan(\"a\", src/a.py:L2)\n\
                 @pb = plan(\"b\", src/b.py:L2)\n\
                 @pt = plan(\"t\", tests/a+b.rs:L1)\n\
                 @pt -depends_on-> @pa",
                &mem_scc,
            )
            .unwrap();
        let (scc_slices, _, _) = o_scc.ask_plan_with_source(&mem_scc);
        let names: std::collections::BTreeSet<&str> = scc_slices.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names.len(), scc_slices.len(), "P1-13: duplicate public slice names: {scc_slices:?}");
        let test_slice = scc_slices.iter().find(|s| s.editable.contains(&"tests/a+b.rs".to_string())).unwrap();
        assert_ne!(test_slice.name, "a+b", "test slice must be disambiguated from SCC `a+b`");
        assert!(test_slice.depends_on.contains(&"a+b".to_string()));

        // 3. P1-14: Importing ONLY a constant from `pkg/service.py` + calling `dummy.ping()` keeps Service.ping UNTESTED!
        let td = std::env::temp_dir().join(format!("onto_dogfood_py_{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(td.join("pkg")).unwrap();
        fs::create_dir_all(td.join("tests")).unwrap();
        fs::write(td.join("pkg/service.py"), "CONST = 1\nclass Service:\n    def ping(self):\n        return CONST\n").unwrap();
        fs::write(td.join("tests/test_other.py"), "from pkg.service import CONST\ndef test_const(dummy):\n    assert CONST == 1\n    dummy.ping()\n").unwrap();
        let mut o_py = Oracle::new();
        o_py.init(&td).unwrap();
        let cut_py = o_py.ask_boundaries(&["pkg/service.py".into()]);
        assert!(
            cut_py.untested_public_entries.iter().any(|s| s.contains("ping")),
            "P1-14: unrelated receiver `dummy.ping()` with constant-only import must NOT clear Service.ping: {:?}",
            cut_py.untested_public_entries
        );
        let _ = fs::remove_dir_all(&td);

        // 4. P1-16 & Dogfood: 8 very long CORE_FILES paths still stay strictly <= 2400B and keep UNTESTED_PUB + UNMATCHED_TARGETS!
        let mut mem_long = MemorySourceView::new("mem://dogfood_long");
        let mut long_targets = Vec::new();
        for i in 0..8 {
            let f = format!(
                "crates/deeply/nested/workspace/module/subdirectory_number_{i:02}/very_long_component_implementation_file_{i:02}.rs"
            );
            mem_long.insert(&f, format!("pub fn exported_entry_{i:02}() -> i32 {{ {i} }}\n"));
            long_targets.push(f);
        }
        long_targets.push("Cargo.lock".into());
        let mut o_long = Oracle::new();
        o_long.init_from_source(&mem_long).unwrap();
        let bounded = o_long.format_boundaries_bounded(&long_targets, 2400);
        assert!(bounded.len() <= 2400, "P1-16: bounded cut overflowed 2400B: {}", bounded.len());
        assert!(bounded.contains("UNTESTED_PUB"), "P1-16: long CORE_FILES starved UNTESTED_PUB:\n{bounded}");
        assert!(bounded.contains("UNMATCHED_TARGETS: [\"Cargo.lock\"]"), "missing UNMATCHED_TARGETS:\n{bounded}");

        // 5. Dogfood P2: `txt.contains("RwLock")` produces 0 sync_sites, and `#[cfg(test)]` channels produce 0 async_boundary!
        let mut mem_rs = MemorySourceView::new("mem://dogfood_rs_noise");
        mem_rs.insert(
            "src/a.rs",
            "pub fn scan(txt: &str) -> bool { txt.contains(\"RwLock\") }\n#[cfg(test)]\nmod tests {\n    fn t() { let (in_tx, ev_rx) = std::sync::mpsc::channel::<i32>(); let _ = in_tx.send(1); let _ = ev_rx.recv(); }\n}\n",
        );
        mem_rs.insert(
            "src/b.rs",
            "pub fn other() {}\n#[cfg(test)]\nmod tests {\n    fn t2() { let (in_tx, ev_rx) = std::sync::mpsc::channel::<i32>(); let _ = in_tx.send(2); let _ = ev_rx.recv(); }\n}\n",
        );
        let mut o_rs = Oracle::new();
        o_rs.init_from_source(&mem_rs).unwrap();
        assert!(
            !o_rs.graph().nodes.values().any(|n| n.kind == "sync_site"),
            "quoted \"RwLock\" literal must NOT create sync_site"
        );
        assert!(
            !o_rs.graph().edges.iter().any(|e| e.rel == "async_boundary"),
            "#[cfg(test)] local channels must NOT create production async_boundary edges"
        );
    }

    #[test]
    fn astra_reaudit2_core_regressions() {
        // 1. N3 (P0): Mounted SourceView MUST refuse `?reprove(...)` host execution!
        let mut mem_n3 = MemorySourceView::new("mem://n3");
        mem_n3.insert("src/a.rs", "pub fn a() -> i32 { 1 }\n");
        let mut o_n3 = Oracle::new();
        o_n3.init_from_source(&mem_n3).unwrap();
        o_n3.graph_mut().meta.insert("proof_cmd:proof:p1".into(), "echo SHOULD_NOT_RUN".into());
        o_n3.graph_mut().meta.insert("proof_mode:proof:p1".into(), "cmd".into());
        let err = o_n3.note_with_source("?reprove(proof:p1)", &mem_n3).unwrap_err();
        assert!(err.contains("disabled on mounted SourceView"), "N3: unexpected error: {err}");

        // 2. P0-2: DSL cannot overwrite/create proof nodes, and DSL `calls` edge is NOT marked raw_code!
        assert!(
            o_n3.note_with_source("@proof:p1 = constraint(\"forged\", src/a.rs:L1)", &mem_n3).is_err(),
            "P0-2: DSL must not create or overwrite proof:* nodes"
        );
        o_n3.note_with_source("@n1 = plan(\"one\", src/a.rs:L1)\n@n2 = plan(\"two\", src/a.rs:L1)\n@n1 -calls-> @n2", &mem_n3).unwrap();
        let dsl_edge = o_n3.graph().edges.iter().find(|e| e.src == "n1" && e.dst == "n2").unwrap();
        assert!(!dsl_edge.raw_code, "P0-2: DSL-authored edge must NEVER have raw_code=true");
        assert!(!engine::is_raw_code_edge(dsl_edge));

        // 3. P1-13: `src/zzz_test_widget.rs` vs `tests/widget.rs` must NEVER collide internally!
        let mut mem_p13 = MemorySourceView::new("mem://p13");
        mem_p13.insert("src/zzz_test_widget.rs", "pub fn widget() -> i32 { 1 }\n");
        mem_p13.insert("tests/widget.rs", "fn test_widget() {}\n");
        let mut o_p13 = Oracle::new();
        o_p13.init_from_source(&mem_p13).unwrap();
        o_p13.note_with_source(
            "@p1 = plan(\"prod\", src/zzz_test_widget.rs:L1)\n@p2 = plan(\"tst\", tests/widget.rs:L1)\n@p2 -depends_on-> @p1",
            &mem_p13,
        ).unwrap();
        let (p13_slices, _, _) = o_p13.ask_plan_with_source(&mem_p13);
        assert_eq!(p13_slices.len(), 2, "P1-13: zzz_test_widget and tests/widget must remain 2 distinct slices: {p13_slices:?}");
        let ts = p13_slices.iter().find(|s| s.editable.contains(&"tests/widget.rs".to_string())).unwrap();
        assert!(ts.depends_on.contains(&"zzz_test_widget".to_string()), "P1-13: declared dep dropped: {ts:?}");

        // 4. P1-14: Python `from mod import Adapter; Adapter().ping()` does NOT clear `Published.ping`,
        //    AND Rust same-file `AstEditTool::new` + same-crate `k.pack_text()` ARE detected as tested!
        let td = std::env::temp_dir().join(format!("onto_reaudit2_p14_{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(td.join("pkg")).unwrap();
        fs::create_dir_all(td.join("tests")).unwrap();
        fs::write(
            td.join("pkg/svc.py"),
            "class Adapter:\n    def ping(self):\n        return 1\nclass Published:\n    def ping(self):\n        return 2\n",
        ).unwrap();
        fs::write(
            td.join("tests/test_adapter.py"),
            "from pkg.svc import Adapter\ndef test_a():\n    a = Adapter()\n    assert a.ping() == 1\n",
        ).unwrap();
        let mut o_py = Oracle::new();
        o_py.init(&td).unwrap();
        let cut_py = o_py.ask_boundaries(&["pkg/svc.py".into()]);
        assert!(
            cut_py.untested_public_entries.iter().any(|s| s.contains("Published::ping")),
            "P1-14: calling Adapter.ping must NOT clear Published.ping: {:?}",
            cut_py.untested_public_entries
        );
        let _ = fs::remove_dir_all(&td);

        let mut mem_rs = MemorySourceView::new("mem://p14_rs");
        mem_rs.insert(
            "crates/kernel/src/kernel.rs",
            "pub struct Kernel;\nimpl Kernel {\n    pub fn pack_text(&self) -> usize { 1 }\n}\n",
        );
        mem_rs.insert(
            "crates/kernel/tests/mount_text.rs",
            "#[test]\nfn t_pack() {\n    let k = Kernel;\n    let _ = k.pack_text();\n}\n",
        );
        mem_rs.insert(
            "plugins/fs-tools/src/ast.rs",
            "pub struct AstEditTool;\nimpl AstEditTool {\n    pub fn new() -> Self { Self }\n}\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn t_new() { let _ = AstEditTool::new(); }\n}\n",
        );
        mem_rs.insert("plugins/other/src/a.rs", "pub fn new() {}\n");
        mem_rs.insert("plugins/other/src/b.rs", "pub fn new() {}\n");
        mem_rs.insert("plugins/other/src/c.rs", "pub fn new() {}\n");
        let mut o_rs = Oracle::new();
        o_rs.init_from_source(&mem_rs).unwrap();
        let cut_rs = o_rs.ask_boundaries(&["crates/kernel/src/kernel.rs".into(), "plugins/fs-tools/src/ast.rs".into()]);
        assert!(
            !cut_rs.untested_public_entries.iter().any(|s| s.contains("pack_text") || s.contains("ast::new")),
            "P1-14: direct Rust test calls to pack_text and AstEditTool::new should be recognized as tested: {:?}",
            cut_rs.untested_public_entries
        );

        // 5. P1-16 + Dogfood P2: tiny budgets strictly <= max_bytes, oversized row skipped without dropping shorter row,
        //    and valid alias alongside full path is NOT reported unmatched!
        let mut mem_b = MemorySourceView::new("mem://p16");
        let long_f = "src/very_long_directory_name_for_testing_row_skip_behavior_in_bounded_formatter/alpha_long.rs";
        mem_b.insert(long_f, "pub fn a_extremely_long_exported_function_name_exceeding_remaining_row_budget_by_a_lot() {}\n");
        mem_b.insert("src/z.rs", "pub fn z() {}\n");
        let mut o_b = Oracle::new();
        o_b.init_from_source(&mem_b).unwrap();
        assert_eq!(o_b.format_boundaries_bounded(&["src/z.rs".into()], 0).len(), 0);
        assert!(o_b.format_boundaries_bounded(&["src/z.rs".into()], 64).len() <= 64);
        let cut_alias = o_b.ask_boundaries(&["src/z.rs".into(), "z.rs".into()]);
        assert!(cut_alias.unmatched_targets.is_empty(), "valid alias z.rs must not be unmatched: {:?}", cut_alias.unmatched_targets);

        // 6. N10: FsSourceView rejects symlinks escaping repository root!
        #[cfg(unix)]
        {
            let base = std::env::temp_dir().join(format!("onto_n10_{}", std::process::id()));
            let _ = fs::remove_dir_all(&base);
            let repo = base.join("repo");
            let outside = base.join("outside");
            fs::create_dir_all(&repo).unwrap();
            fs::create_dir_all(&outside).unwrap();
            fs::write(repo.join("ok.rs"), "pub fn ok() {}\n").unwrap();
            fs::write(outside.join("secret.rs"), "pub fn secret() {}\n").unwrap();
            std::os::unix::fs::symlink(outside.join("secret.rs"), repo.join("escape.rs")).unwrap();
            std::os::unix::fs::symlink(&outside, repo.join("escape_dir")).unwrap();
            let view = FsSourceView::new(&repo);
            let files = view.manifest().unwrap();
            assert!(files.contains(&"ok.rs".to_string()));
            assert!(!files.iter().any(|f| f.contains("escape") || f.contains("secret")), "N10: symlink leaked into manifest: {files:?}");
            assert!(view.read("escape.rs").is_err(), "N10: FsSourceView::read must reject escaping symlink");
            let _ = fs::remove_dir_all(&base);
        }

        // 7. Dogfood P2: `has_rust_rwlock` is NOT a sync_site, and sender-only `inbox.send` does NOT link two plugins
        //    even when a 3rd file (`kernel.rs`) has `inbox.recv()`!
        let mut mem_df = MemorySourceView::new("mem://df2");
        mem_df.insert("src/a.rs", "pub fn f(has_rust_rwlock: bool) { let _ = has_rust_rwlock; self.inbox.send(1); }\n");
        mem_df.insert("src/b.rs", "pub fn g() { self.inbox.send(2); }\n");
        mem_df.insert("src/kernel.rs", "pub fn k() { let _ = self.inbox.recv(); }\n");
        let mut o_df = Oracle::new();
        o_df.init_from_source(&mem_df).unwrap();
        assert!(!o_df.graph().nodes.values().any(|n| n.kind == "sync_site"), "has_rust_rwlock must not create sync_site");
        assert!(
            !o_df.graph().edges.iter().any(|e| e.rel == "async_boundary" && e.src == "file:src/a.rs" && e.dst == "file:src/b.rs"),
            "sender-only inbox pair a.rs <-> b.rs must NOT get direct shared:inbox edge: {:?}",
            o_df.graph().edges
        );

        // 8. N16: Receipt unaccounted-path check uses exact repo-relative identity (anchoring `config.rs` NEVER hides `nested/config.rs`!)
        let mut mem_n16 = MemorySourceView::new("mem://n16");
        mem_n16.insert("config.rs", "pub fn c() {}\n");
        let mut o_n16 = Oracle::new();
        o_n16.init_from_source(&mem_n16).unwrap();
        o_n16.note_with_source("@f1 = fact(\"root config\", config.rs:L1)", &mem_n16).unwrap();
        mem_n16.insert("nested/config.rs", "pub fn nested() {}\n");
        let rec_n16 = o_n16.ask_receipt_with_source(None, &mem_n16);
        assert!(
            rec_n16.unaccounted.contains(&"nested/config.rs".to_string()),
            "N16: anchoring config.rs MUST NOT suppress nested/config.rs from unaccounted: {:?}",
            rec_n16.unaccounted
        );

        // 9. P1-14: Rust `Vec::new()` must NOT credit local `Published::new()`, AND Python `Adapter().ping()` clears Adapter.ping while keeping Published.ping untested!
        let mut mem_vec = MemorySourceView::new("mem://p14_vec");
        mem_vec.insert(
            "src/pub_new.rs",
            "pub struct Published;\nimpl Published {\n    pub fn new() -> Self { Self }\n}\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn t_vec() { let _v: Vec<i32> = Vec::new(); }\n}\n",
        );
        let mut o_vec = Oracle::new();
        o_vec.init_from_source(&mem_vec).unwrap();
        let cut_vec = o_vec.ask_boundaries(&["src/pub_new.rs".into()]);
        assert!(
            cut_vec.untested_public_entries.iter().any(|s| s.contains("pub_new::new")),
            "P1-14: Vec::new() must NOT falsely mark Published::new() as tested: {:?}",
            cut_vec.untested_public_entries
        );
        assert!(
            !cut_py.untested_public_entries.iter().any(|s| s.contains("Adapter::ping")),
            "P1-14: Adapter().ping() MUST mark Adapter::ping as tested (upgrading ambiguous edge): {:?}",
            cut_py.untested_public_entries
        );
    }

    #[test]
    fn track_b_p0_11_p0_12_p1_3_p1_4_memory_bank_security_and_isolation() {
        let base = std::env::temp_dir().join(format!("onto_track_b_core_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let bank_a = base.join("bank_a");
        let slabs_a = bank_a.join("v1/slabs");
        let outside = base.join("outside_secret.txt");
        fs::create_dir_all(&slabs_a).unwrap();
        fs::write(&outside, "=== leaked_ep (2023-02-02) ===\nuser: TOP_SECRET_OUTSIDE_BANK\n").unwrap();
        fs::write(
            slabs_a.join("slab1.txt"),
            "=== ep_a (2023-01-10T09:00) ===\n\
             [2023/01/10 (Tue) 09:00] user: I bought a red bicycle.\n\
             assistant: Nice bike!\n\
             === ep_b (2023-01-20T11:00) ===\n\
             [2023/01/20 (Fri) 11:00] user: I adopted a golden retriever.\n\
             assistant: Cute dog!\n",
        )
        .unwrap();

        // 1. P0-11: Symlink escaping bank_dir MUST be rejected/skipped on bank ingest!
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, slabs_a.join("escape_link.txt")).unwrap();
        }
        let mut oracle = Oracle::new();
        let summary = oracle.init_bank(&bank_a).unwrap();
        assert!(summary.contains("INGESTED 2 episodes"), "{summary}");
        assert!(
            !oracle.graph().anchors.contains_key("leaked_ep"),
            "P0-11: escaping symlink was ingested into bank anchors: {:?}",
            oracle.graph().anchors.keys().collect::<Vec<_>>()
        );

        // 2. P0-12: Line-note verification on sliced episode anchors (`#L<a>-<b>`) MUST reject out-of-slice lines
        //    and NEVER attribute ep_a's line to ep_b (or stamp ep_b's date on it)!
        let bank_view = BankSourceView::new(&bank_a, oracle.graph()).unwrap();
        oracle
            .note_with_source(
                "@ok_a = event(\"red bicycle\", ep_a:L2)\n\
                 @ok_b = event(\"golden retriever\", ep_b:L5)\n\
                 @cross_b = event(\"wrong episode line\", ep_b:L2)\n\
                 @cross_a = event(\"wrong episode line\", ep_a:L5)",
                &bank_view,
            )
            .unwrap();
        assert_eq!(oracle.graph().nodes["ok_a"].status, "ANCHORED_LINE");
        assert_eq!(oracle.graph().nodes["ok_a"].date, "2023-01-10");
        assert_eq!(oracle.graph().nodes["ok_b"].status, "ANCHORED_LINE");
        assert_eq!(oracle.graph().nodes["ok_b"].date, "2023-01-20");
        assert_eq!(
            oracle.graph().nodes["cross_b"].status, "UNVERIFIED",
            "ep_b:L2 lies in ep_a's slice (L1..=3) and MUST be rejected as UNVERIFIED"
        );
        assert_eq!(
            oracle.graph().nodes["cross_b"].date, "",
            "rejected out-of-slice line must NOT inherit ep_b's date"
        );
        assert_eq!(
            oracle.graph().nodes["cross_a"].status, "UNVERIFIED",
            "ep_a:L5 lies in ep_b's slice (L4..=6) and MUST be rejected as UNVERIFIED"
        );
        // Valid slice anchors stay fresh under refresh_working_anchors_with_source(&bank_view);
        // rejected out-of-slice notes remain UNVERIFIED (zero hashes -> never falsely validated).
        let (_, staled) = oracle.refresh_anchors(Some(&bank_view));
        assert_eq!(staled, 0, "valid episode slice anchors must not go stale");
        assert_eq!(oracle.graph().nodes["ok_a"].status, "ANCHORED_LINE");
        assert_eq!(oracle.graph().nodes["ok_b"].status, "ANCHORED_LINE");
        assert_eq!(oracle.graph().nodes["cross_a"].status, "UNVERIFIED");
        assert_eq!(oracle.graph().nodes["cross_b"].status, "UNVERIFIED");

        // 3. P0-11: BankSourceView keeps mounted-mode replay guard active (host ?reprove MUST fail)!
        oracle
            .graph_mut()
            .meta
            .insert("proof_cmd:p1".into(), "echo SHOULD_NEVER_RUN".into());
        oracle
            .graph_mut()
            .meta
            .insert("proof_mode:p1".into(), "cmd".into());
        let reprove_err = oracle
            .note_with_source("?reprove(p1)", &bank_view)
            .unwrap_err();
        assert!(
            reprove_err.contains("disabled on mounted SourceView"),
            "P0-11: memory note must block host ?reprove under BankSourceView: {reprove_err}"
        );

        // 4. P1-3: ask_memory_find_readonly MUST NOT mutate g.searches, while ask_memory_absent_with_searches reads session logs!
        assert!(oracle.graph().searches.is_empty());
        let (miss_out, miss_logs) =
            oracle.ask_memory_find_readonly("submarine|spaceship", true, false, false, Some(&bank_view));
        assert!(miss_out.contains("ZERO_HITS"), "{miss_out}");
        assert!(
            oracle.graph().searches.is_empty(),
            "P1-3: readonly find MUST NOT mutate graph.searches: {:?}",
            oracle.graph().searches
        );
        let absent_out = oracle.ask_memory_absent_with_searches(&miss_logs);
        assert!(absent_out.contains("ZERO_HITS"), "{absent_out}");

        // 5. P0-12: Unreadable anchor in find MUST suppress ZERO_HITS and emit INCOMPLETE_SCAN!
        let mut broken = oracle.clone();
        broken.graph_mut().anchors.insert(
            "ep_missing".into(),
            Anchor {
                id: "ep_missing".into(),
                raw_date: "2023-01-25".into(),
                iso_date: "2023-01-25".into(),
                path: base.join("does_not_exist.txt").to_string_lossy().to_string(),
            },
        );
        let (inc_out, inc_logs) =
            broken.ask_memory_find_readonly("submarine", true, false, false, None);
        assert!(inc_out.contains("INCOMPLETE_SCAN"), "{inc_out}");
        assert!(
            !inc_out.contains("ZERO_HITS (0 hits"),
            "P0-12: unreadable anchor MUST suppress ZERO_HITS certificate: {inc_out}"
        );
        assert!(
            inc_logs.iter().all(|s| s.hits > 0),
            "P0-12: unreadable anchor MUST NOT produce a 0-hit SearchLog: {inc_logs:?}"
        );

        // 6. P1-4 & P0-12: Undated memory bank recognized via metadata; switching bank A -> B produces distinct
        //    fingerprint and clears bank A's anchors/notes; code refresh never retains stale bank anchors!
        let bank_undated = base.join("bank_undated");
        fs::create_dir_all(&bank_undated).unwrap();
        fs::write(
            bank_undated.join("note1.txt"),
            "=== undated_ep ===\nuser: Just an undated note.\n",
        )
        .unwrap();
        let fp_a = bank_fingerprint(&bank_a).unwrap();
        let fp_u = bank_fingerprint(&bank_undated).unwrap();
        assert_ne!(fp_a, fp_u, "distinct banks must produce distinct bank fingerprints");

        oracle.init_bank(&bank_undated).unwrap();
        assert!(
            oracle.is_memory_bank(),
            "P1-4: undated memory bank must still report is_memory_bank() == true"
        );
        assert!(oracle.graph().anchors.contains_key("undated_ep"));
        assert!(!oracle.graph().anchors.contains_key("ep_a"), "bank A anchor must be cleared on switch");
        assert!(!oracle.graph().nodes.contains_key("ok_a"), "bank A notes must be cleared on switch");

        let mut code_src = MemorySourceView::new("mem://code");
        code_src.insert("lib.rs", "pub fn f() -> i32 { 1 }\n");
        oracle.init_from_source(&code_src).unwrap();
        assert!(!oracle.is_memory_bank(), "code refresh must clear memory_bank mode");
        assert!(!oracle.graph().anchors.contains_key("undated_ep"), "code refresh must never retain bank anchors");
        assert!(oracle.graph().anchors.contains_key("lib.rs"));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn track_b_reaudit_closures_native_dispatch_fingerprint_and_truncated_slice() {
        let base = std::env::temp_dir().join(format!("onto_track_b_reaudit_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);

        // (a) Native CLI `ask timeline` and `ask absent` MUST fail on code vaults, and succeed on memory-bank vaults.
        let code_dir = base.join("code_repo");
        fs::create_dir_all(&code_dir).unwrap();
        fs::write(code_dir.join("lib.rs"), "pub fn compute() -> i32 { 42 }\n").unwrap();
        let mut g_code = OntologyGraph::default();
        dispatch(&mut g_code, &["init".into(), code_dir.to_string_lossy().to_string()]).unwrap();
        let err_tl = dispatch(&mut g_code, &["ask".into(), "timeline".into()]).unwrap_err();
        assert!(
            err_tl.contains("only available on memory-bank vaults"),
            "P0-11: native ask timeline on code vault must fail: {err_tl}"
        );
        let err_ab = dispatch(&mut g_code, &["ask".into(), "absent".into()]).unwrap_err();
        assert!(
            err_ab.contains("only available on memory-bank vaults"),
            "P0-11: native ask absent on code vault must fail: {err_ab}"
        );

        // (b) Native CLI `ask receipt --json` on a memory bank MUST dispatch to receipt (NOT memory keyword search for "receipt"!).
        let bank_dir = base.join("bank_same_root");
        let slabs_dir = bank_dir.join("v1/slabs");
        fs::create_dir_all(&slabs_dir).unwrap();
        let slab_path = slabs_dir.join("slab1.txt");
        fs::write(
            &slab_path,
            "=== ep_1 (2023-03-01) ===\n\
             user: I saved the grocery receipt in a folder.\n\
             assistant: Noted!\n\
             === ep_2 (2023-03-05) ===\n\
             user: I booked a flight to Kyoto.\n\
             assistant: Have fun!\n",
        )
        .unwrap();
        let mut g_bank = OntologyGraph::default();
        dispatch(&mut g_bank, &["init".into(), bank_dir.to_string_lossy().to_string()]).unwrap();
        dispatch(&mut g_bank, &["ask".into(), "timeline".into()]).unwrap();
        dispatch(&mut g_bank, &["ask".into(), "absent".into()]).unwrap();
        dispatch(
            &mut g_bank,
            &["note".into(), "@e1 = event(\"grocery receipt\", ep_1:L2)\n@e2 = event(\"Kyoto flight\", ep_2:L5)\n@e1 -before-> @e2".into()],
        )
        .unwrap();
        assert!(g_bank.searches.is_empty());
        // If `ask receipt --json` fell through to the memory-bank keyword fallback, `cmd_find` would append to `g_bank.searches`!
        dispatch(&mut g_bank, &["ask".into(), "receipt".into(), "--json".into()]).unwrap();
        assert!(
            g_bank.searches.is_empty(),
            "P0-11: native `ask receipt --json` must dispatch to receipt, NOT memory keyword search: {:?}",
            g_bank.searches
        );
        let receipt_json = format_receipt_json(&g_bank, &compute_receipt(&g_bank, None), 0, 0);
        assert!(receipt_json.starts_with("{\"schema_version\":1,\"oracle_version\":\"0.12.2\","));
        assert!(receipt_json.contains("\"verdict\":\"UNKNOWN\""));

        // (c) P0-12: Changing bank contents at the SAME `bank_root` MUST clear old nodes, edges, and searches on re-ingest
        //     (while re-ingesting identical contents at the same `bank_root` preserves them).
        g_bank.searches.push(SearchLog { query: "old_term".into(), hits: 0 });
        let fp_before = g_bank.meta.get("bank_fingerprint").cloned().unwrap();
        // Same root + identical content -> preserves memory nodes/edges/searches.
        ingest_bank_to_string(&mut g_bank, &bank_dir).unwrap();
        assert!(g_bank.nodes.contains_key("e1"));
        assert_eq!(g_bank.edges.len(), 1);
        assert_eq!(g_bank.searches.len(), 1);

        // Now modify bank content at the SAME directory path!
        fs::write(
            &slab_path,
            "=== ep_1 (2023-03-01) ===\n\
             user: Replaced bank content completely.\n\
             assistant: Understood.\n\
             === ep_2 (2023-03-05) ===\n\
             user: Second episode with fresh content.\n\
             assistant: Great.\n",
        )
        .unwrap();
        ingest_bank_to_string(&mut g_bank, &bank_dir).unwrap();
        let fp_after = g_bank.meta.get("bank_fingerprint").cloned().unwrap();
        assert_ne!(fp_before, fp_after, "modified content at same root must change bank_fingerprint");
        assert!(
            g_bank.nodes.is_empty(),
            "P0-12: modified bank at same root must clear old nodes: {:?}",
            g_bank.nodes
        );
        assert!(
            g_bank.edges.is_empty(),
            "P0-12: modified bank at same root must clear old edges: {:?}",
            g_bank.edges
        );
        assert!(
            g_bank.searches.is_empty(),
            "P0-12: modified bank at same root must clear old searches: {:?}",
            g_bank.searches
        );

        // (d) P0-12: Truncating a slab past an indexed episode's `#L<a>-<b>` range MUST cause
        //     `find_memory_readonly` (both BankSourceView and host path) to report `INCOMPLETE_SCAN`
        //     and suppress `ZERO_HITS` + 0-hit SearchLogs!
        let bank_view = BankSourceView::new(&bank_dir, &g_bank).unwrap();
        // Truncate slab1.txt to only ep_1's 3 lines so ep_2 (`#L4-6`) is completely out of bounds!
        fs::write(
            &slab_path,
            "=== ep_1 (2023-03-01) ===\n\
             user: Replaced bank content completely.\n\
             assistant: Understood.\n",
        )
        .unwrap();
        let (out_view, logs_view) =
            find_memory_readonly(&g_bank, "nonexistent_term_xyz", true, false, false, Some(&bank_view));
        assert!(
            out_view.contains("INCOMPLETE_SCAN"),
            "P0-12 (BankSourceView): truncated slab must report INCOMPLETE_SCAN: {out_view}"
        );
        assert!(
            !out_view.contains("ZERO_HITS (0 hits"),
            "P0-12 (BankSourceView): truncated slab must suppress ZERO_HITS: {out_view}"
        );
        assert!(
            logs_view.iter().all(|s| s.hits > 0),
            "P0-12 (BankSourceView): truncated slab must not record 0-hit SearchLog: {logs_view:?}"
        );

        let (out_host, logs_host) =
            find_memory_readonly(&g_bank, "nonexistent_term_xyz", true, false, false, None);
        assert!(
            out_host.contains("INCOMPLETE_SCAN"),
            "P0-12 (host): truncated slab must report INCOMPLETE_SCAN: {out_host}"
        );
        assert!(
            !out_host.contains("ZERO_HITS (0 hits"),
            "P0-12 (host): truncated slab must suppress ZERO_HITS: {out_host}"
        );
        assert!(
            logs_host.iter().all(|s| s.hits > 0),
            "P0-12 (host): truncated slab must not record 0-hit SearchLog: {logs_host:?}"
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn rust_barrel_import_does_not_create_spurious_cycle_with_acyclic_depends_on() {
        let mut src = MemorySourceView::default();
        src.insert("src/lib.rs", "pub mod sub;\npub trait Engine { fn run(&self); }\n");
        src.insert("src/sub.rs", "pub struct Impl;\nimpl Impl { pub fn go(&self) {} }\n");

        let mut oracle = Oracle::new();
        oracle.init_from_source(&src).unwrap();
        oracle
            .note_with_source(
                "@p_lib = plan(\"extend Engine trait\", src/lib.rs:L2)\n\
                 @p_sub = plan(\"implement Engine on Impl\", src/sub.rs:L2)\n\
                 @p_sub -depends_on-> @p_lib",
                &src,
            )
            .unwrap();
        let (slices, _waves, _uncov) = compute_plan_slices_with_source(oracle.graph(), Some(&src));
        assert_eq!(slices.len(), 2, "expected 2 disjoint slices: {slices:?}");
        assert!(
            slices.iter().all(|s| !s.cycle_broken),
            "static lib.rs `mod sub;` must NOT create spurious cycle with acyclic `@p_sub -depends_on-> @p_lib`: {slices:?}"
        );
        let lib_s = slices.iter().find(|s| s.editable.iter().any(|f| f == "src/lib.rs")).unwrap();
        let sub_s = slices.iter().find(|s| s.editable.iter().any(|f| f == "src/sub.rs")).unwrap();
        assert!(lib_s.wave < sub_s.wave, "lib.rs must precede sub.rs: lib={lib_s:?} sub={sub_s:?}");

        // Explicit mutual planner `depends_on` cycle MUST still fail-closed (`cycle_broken = true`).
        oracle.note_with_source("@p_lib -depends_on-> @p_sub", &src).unwrap();
        let (cyc_slices, _, _) = compute_plan_slices_with_source(oracle.graph(), Some(&src));
        assert!(
            cyc_slices.iter().any(|s| s.cycle_broken),
            "explicit mutual depends_on cycle MUST still set cycle_broken=true: {cyc_slices:?}"
        );
    }

    #[test]
    fn memory_find_diversifies_episodes_so_verbose_early_session_cannot_hide_later_session() {
        let base = std::env::temp_dir().join(format!("onto_mem_div_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let slabs = base.join("v1/slabs");
        fs::create_dir_all(&slabs).unwrap();
        let mut slab_txt = String::from("=== ep_old (2023-01-01) ===\n");
        for i in 0..45 {
            slab_txt.push_str(&format!("user: coffee note number {i} at old cafe.\n"));
        }
        slab_txt.push_str("=== ep_new (2023-05-30) ===\n");
        slab_txt.push_str("user: switched to decaf coffee 2 cups per day.\n");
        fs::write(slabs.join("s1.txt"), slab_txt).unwrap();

        let mut g = OntologyGraph::default();
        ingest_bank_to_string(&mut g, &base).unwrap();
        let (out, _logs) = find_memory_readonly(&g, "coffee", true, false, false, None);
        assert!(
            out.contains("ep_new") && out.contains("decaf coffee"),
            "later episode ep_new MUST appear despite 45 hits in ep_old: {out}"
        );
        assert!(
            out.contains("MATCHED_EPISODES (2 total)"),
            "truncated find MUST emit MATCHED_EPISODES summary: {out}"
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn multipart_memory_episodes_are_preserved_and_carry_speaker_role() {
        let base = std::env::temp_dir().join(format!("onto_mem_multipart_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let slabs = base.join("v1/slabs");
        fs::create_dir_all(&slabs).unwrap();
        fs::write(
            slabs.join("s1.txt"),
            "=== ep_long (2023-05-10) part 1 of 2 ===\n\
             [2023/05/10] user: My rare teal bicycle costs 420 dollars.\n\
             assistant: Here is a long assistant reply that continues across parts.\n\
             === ep_long (2023-05-10) part 2 of 2 ===\n\
             [2023/05/10] (continued)\n\
             Still assistant text mentioning phantom_grapefruit_token.\n\
             user: I also bought a blue helmet.\n",
        )
        .unwrap();

        let mut g = OntologyGraph::default();
        ingest_bank_to_string(&mut g, &base).unwrap();
        assert_eq!(g.anchors.len(), 2, "both multipart chunks must be preserved: {:?}", g.anchors.keys().collect::<Vec<_>>());
        // Part 1 user fact MUST still be searchable (was previously overwritten by part 2!).
        let (out1, _) = find_memory_readonly(&g, "teal bicycle", true, false, false, None);
        assert!(out1.contains("420 dollars"), "part 1 must not be overwritten: {out1}");
        // Part 2 continued assistant text MUST NOT be misclassified as USER!
        let (out2, _) = find_memory_readonly(&g, "phantom_grapefruit_token", true, false, false, None);
        assert!(
            out2.contains("[fallback all-speakers]") && out2.contains("| ASST]"),
            "continued assistant line in part 2 must carry ASST role: {out2}"
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn import_scc_merge_skipped_when_explicit_path_exits_and_reenters() {
        let mut src = MemorySourceView::default();
        src.insert("a.py", "import b\ndef fa(): return 1\n");
        src.insert("b.py", "import a\ndef fb(): return 2\n");
        src.insert("c.py", "# c\ndef fc(): return 3\n");

        let mut oracle = Oracle::new();
        oracle.init_from_source(&src).unwrap();
        oracle
            .note_with_source(
                "@p_a = plan(\"update fa\", a.py:L2)\n\
                 @p_b = plan(\"update fb\", b.py:L2)\n\
                 @p_c = plan(\"update fc\", c.py:L2)\n\
                 @p_a -depends_on-> @p_c\n\
                 @p_c -depends_on-> @p_b",
                &src,
            )
            .unwrap();
        let (slices, _waves, _uncov) = compute_plan_slices_with_source(oracle.graph(), Some(&src));
        assert_eq!(slices.len(), 3, "SCC a+b must NOT merge across explicit path a->c->b: {slices:?}");
        assert!(
            slices.iter().all(|s| !s.cycle_broken),
            "acyclic explicit ordering a->c->b must not produce cycle_broken: {slices:?}"
        );
        let wa = slices.iter().find(|s| s.editable.iter().any(|f| f == "a.py")).unwrap().wave;
        let wc = slices.iter().find(|s| s.editable.iter().any(|f| f == "c.py")).unwrap().wave;
        let wb = slices.iter().find(|s| s.editable.iter().any(|f| f == "b.py")).unwrap().wave;
        assert!(wb < wc && wc < wa, "expected b < c < a, got wb={wb} wc={wc} wa={wa}");
    }
}
