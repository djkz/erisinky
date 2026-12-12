//! Receipt boundaries and executable negative controls shared by both front ends.
use crate::{MemorySourceView, OntologyGraph, Oracle, SourceView};
use std::path::Path;

// These describe the *archived* verification, not a live Lean invocation.
pub const SCOPE_JSON: &str = r#"{"kind":"review_surface","full_proof":false,"lean_replayed":false,"selected_unit":["compute_verdict_code","is_leap_year","days_in_month"],"excluded":["graph completeness","obligation selection","test adequacy","workspace correctness","model and GPU execution"]}"#;
pub const TCB_JSON: &str = r#"{"runtime":["trusted in-process caller","vault writer and source view","indexers and test runner"],"receipt_id":"drift detection only","anneal":{"target":"x86_64-unknown-linux-gnu","assumptions":["faithful pinned compiler capture","experimental pointer-free MIR semantics","Lean kernel and admitted foundation","intact compiler and verification environment"],"axioms":["Classical.choice","Quot.sound","propext"]}}"#;

const FILE: &str = "math.rs";
const LINE: &str = "pub fn sum(a: i32, b: i32) -> i32 { a + b }";

struct Unavailable {
    manifest_failed: bool,
}

impl SourceView for Unavailable {
    fn manifest(&self) -> Result<Vec<String>, String> {
        if self.manifest_failed {
            Err("fixture".into())
        } else {
            Ok(vec![FILE.into()])
        }
    }
    fn read(&self, _: &str) -> Result<String, String> {
        Err("fixture".into())
    }
}

/// Independent expectations, including precedence. No user state, subprocesses or writes.
pub fn falsify(args: &[String]) -> Result<String, String> {
    if !args.iter().any(|s| s == "--falsify")
        || args
            .iter()
            .any(|s| !matches!(s.as_str(), "--falsify" | "--json"))
    {
        return Err("use check --falsify [--json] alone".into());
    }
    let mut passed = Vec::new();
    let mut expect = |name: &str, ok: bool| -> Result<(), String> {
        if !ok {
            return Err(format!("falsification control failed: {name}"));
        }
        passed.push(name.to_owned());
        Ok(())
    };

    for (name, t, u, code) in [
        ("clear_counts", 0, 0, 0),
        ("unknown_counts", 0, 1, 1),
        ("taint_counts", 1, 0, 2),
        ("taint_precedence", u64::MAX, u64::MAX, 2),
    ] {
        expect(name, crate::scalars::compute_verdict_code(t, u) == code)?;
    }
    let parse = |s: &str| OntologyGraph::parse(Path::new("fixture"), s);
    let valid = "N\tinv\tinvariant\tsum\tmath.rs:L1\t\tANCHORED_LINE\t\tabcd:1234\n";
    expect("valid_legacy", parse(valid).is_ok())?;
    for (name, text) in [
        (
            "forged_certificate",
            valid.replace("ANCHORED_LINE", "CERTIFIED"),
        ),
        ("duplicate_node", valid.repeat(2)),
        ("missing_hash", valid.replace("abcd:1234", "")),
        ("truncated", "N\tinv\n".into()),
        ("invalid_edge_origin", "E\ta\tproves\tb\t\t\t2\n".into()),
        ("invalid_revision", "M\tworkspace_revision\t-1\n".into()),
        ("checksum_mismatch", format!("V1\t000000000000\n{valid}")),
    ] {
        expect(name, parse(&text).is_err())?;
    }
    let mut view = MemorySourceView::new("control");
    view.insert(FILE, LINE);
    let mut o = Oracle::new();
    o.init_from_source(&view)?;
    let r = o.ask_receipt_with_source(None, &view);
    expect(
        "empty_spec",
        r.verdict == "UNKNOWN" && r.unknowns.iter().any(|u| u == "empty_spec_inventory"),
    )?;
    o.note_with_source("@inv = invariant(\"sum\", math.rs:L1)", &view)?;
    let r = o.ask_receipt_with_source(None, &view);
    expect(
        "anchored_only",
        r.verdict == "UNKNOWN"
            && r.unknowns
                .iter()
                .any(|u| u == "unverified_obligation:invariant:inv"),
    )?;
    for (name, manifest_failed, prefix) in [
        ("unreadable", false, "scan_incomplete:read_failed:"),
        ("manifest", true, "scan_incomplete:manifest_failed:"),
    ] {
        let r = o.ask_receipt_with_source(None, &Unavailable { manifest_failed });
        expect(
            name,
            r.verdict == "TAINTED"
                && r.unknowns.iter().any(|u| u.starts_with(prefix))
                && !r.taints.iter().any(|t| t.starts_with("dropped_p2p_test:")),
        )?;
    }
    o.record_observation(
        "unit",
        &["inv".into()],
        false,
        true,
        false,
        "1 passed",
        "fixture",
    );
    let r = o.ask_receipt_with_source(None, &view);
    expect(
        "dynamic_only",
        r.verdict == "UNKNOWN"
            && r.unknowns
                .iter()
                .any(|u| u == "dynamic_command_only:invariant:inv"),
    )?;
    for (name, content, reason) in [
        ("edited", Some("fn changed() {}".into()), "stale_proof:inv"),
        ("deleted", None, "stale_proof:inv"),
        (
            "ambiguous",
            Some(format!("// moved\n{LINE}\n{LINE}")),
            "ambiguous_reloc:inv",
        ),
    ] {
        view.remove(FILE);
        if let Some(s) = content {
            view.insert(FILE, s);
        }
        let r = o.ask_receipt_with_source(None, &view);
        expect(
            name,
            r.verdict == "TAINTED" && r.taints.iter().any(|t| t == reason),
        )?;
    }
    view.insert(FILE, LINE);
    o.record_observation(
        "unit",
        &["inv".into()],
        false,
        false,
        false,
        "1 failed",
        "fixture",
    );
    let r = o.ask_receipt_with_source(None, &view);
    expect(
        "failed_observation",
        r.verdict == "TAINTED" && r.taints.iter().any(|t| t == "disproved:inv"),
    )?;
    for (name, diagnostic) in [
        ("sandbox_denied", "Operation not permitted (os error 1)"),
        ("read_only", "Read-only file system (os error 30)"),
    ] {
        o.record_observation(
            "red",
            &["inv".into()],
            true,
            false,
            false,
            diagnostic,
            "fixture",
        );
        let r = o.ask_receipt_with_source(None, &view);
        expect(
            name,
            r.verdict == "TAINTED" && o.graph().nodes["inv"].status != "RED_CONFIRMED",
        )?;
    }
    Ok(format!(
        r#"{{"kind":"oracle_self_test","workspace_checked":false,"passed":{},"controls":{}}}"#,
        passed.len(),
        crate::engine::json_str_arr(&passed)
    ))
}

#[cfg(test)]
mod tests {
    #[test]
    fn negative_controls() {
        let report = super::falsify(&["--falsify".into()]).unwrap();
        assert!(report.contains("\"workspace_checked\":false"));
    }
}

#[cfg(test)]
#[test]
fn quoted_dsl_is_not_a_call_or_test_coverage_but_gpu_dispatch_survives() {
    let mut view = MemorySourceView::new("calls");
    view.insert(
        "src/lib.rs",
        concat!(
            "pub fn plan() {}\n",
            "pub fn real() {}\n",
            "#[test]\nfn fixture() { let _ = \"plan(\\\"abc\\\")\"; real(); }\n",
            "fn continued() { let _ = \"one\\\nplan(1)\"; }\n",
            "fn raw() { let _ = r#\"abc\nplan(\"xyz\")\n\"#; }\n",
            "fn dispatch() { e.pso(&gpu.pso(\"k_example\")); }\n",
        ),
    );
    view.insert("shader.metal", "kernel void k_example() {}\n");
    let mut o = Oracle::new();
    o.init_from_source(&view).unwrap();
    assert!(!o.graph().edges.iter().any(|e| e.dst.ends_with("::plan")));
    let cut = o.ask_boundaries(&["src/lib.rs".into()]);
    assert!(cut
        .untested_public_entries
        .iter()
        .any(|s| s.contains("::plan ")));
    assert!(!cut
        .untested_public_entries
        .iter()
        .any(|s| s.contains("::real ")));
    assert!(o
        .graph()
        .edges
        .iter()
        .any(|e| e.dst.ends_with("::k_example") && e.rel == "calls"));
}
