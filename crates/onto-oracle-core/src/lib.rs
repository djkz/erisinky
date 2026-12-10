//! `onto-oracle-core` — Zero-dependency Rust semantic-ontology graph, AST/sync indexer,
//! DAG commit-plan compressor, and honest proof/receipt engine.
//!
//! Shared identically by the 4-verb `onto-oracle` CLI binary and native Rust library callers
//! (including `inkarus` plugins).

pub mod calendar;
pub mod engine;
pub mod native_graph;
pub mod store;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub use native_graph::BoundaryCutReport;

pub use engine::{
    cmd_dsl, cmd_dsl_with_source, cmd_prove_in_dir, cmd_prove_quiet, compute_plan_slices,
    compute_plan_slices_with_source, compute_receipt, compute_receipt_with_source, dispatch,
    dispatch_with_source, format_plan_json, format_receipt_json, format_worker_packet,
    format_worker_packet_with_counter, format_worker_packet_with_counter_and_source,
    format_worker_packet_with_source, ingest_code_from_source, is_invalid_red_failure,
    refresh_working_anchors, refresh_working_anchors_with_source, run_cli, IngestStats, PlanSlice,
    ReceiptReport,
};
pub use store::{Anchor, Edge, Node, OntologyGraph, SearchLog, VaultLock};

/// Read-only view over a workspace (host filesystem, Docker container, or in-memory fixture).
pub trait SourceView {
    /// Deterministic list of relative file paths in the workspace.
    fn manifest(&self) -> Result<Vec<String>, String>;
    /// Read a UTF-8 file by workspace-relative path.
    fn read(&self, rel_path: &str) -> Result<String, String>;
    /// Workspace root label recorded in `baseline_root` metadata.
    fn root_label(&self) -> String {
        String::new()
    }
    /// Local host filesystem root when backed by local disk (`None` for remote/in-memory views).
    fn host_root(&self) -> Option<&Path> {
        None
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
        if p.is_dir() {
            walk_fs_rel(root, &p, out)?;
        } else if p.is_file() {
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
        if self.root.join(".git").exists() {
            if let Ok(o) = std::process::Command::new("git")
                .args(["-C", &self.root.to_string_lossy(), "ls-files", "--cached", "--others", "--exclude-standard"])
                .output()
            {
                if o.status.success() {
                    let mut out: Vec<String> = String::from_utf8_lossy(&o.stdout)
                        .lines()
                        .map(|l| l.trim().replace('\\', "/"))
                        .filter(|l| !l.is_empty() && self.root.join(l).is_file())
                        .collect();
                    out.sort();
                    out.dedup();
                    if !out.is_empty() {
                        return Ok(out);
                    }
                }
            }
        }
        let mut out = Vec::new();
        walk_fs_rel(&self.root, &self.root, &mut out)?;
        out.sort();
        Ok(out)
    }

    fn read(&self, rel_path: &str) -> Result<String, String> {
        let path = if self.root.is_file() {
            self.root.clone()
        } else {
            self.root.join(rel_path)
        };
        fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))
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
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

        // `?find("ghost")` through MemorySourceView must also see 0 hits (never read host_file).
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
}
