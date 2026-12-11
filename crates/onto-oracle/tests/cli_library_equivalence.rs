use onto_oracle_core::{BankSourceView, Oracle};
use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_onto-oracle")
}

#[test]
fn cli_and_library_produce_equivalent_packets_dags_and_receipts_including_after_edits() {
    let td = std::env::temp_dir().join("onto_oracle_b1_cli_lib_equiv");
    let _ = fs::remove_dir_all(&td);
    fs::create_dir_all(td.join("src")).unwrap();

    fs::write(
        td.join("src/base.py"),
        "def base_fn(x):\n    return x + 1\n",
    )
    .unwrap();
    fs::write(
        td.join("src/top.py"),
        "from base import base_fn\ndef top_fn(x):\n    return base_fn(x) * 2\n",
    )
    .unwrap();

    let dsl = "@p_base = plan(\"keep base_fn exact\", src/base.py:L1)\n\
               @p_top = plan(\"update top_fn\", src/top.py:L2)\n\
               @inv_top = invariant(\"top_fn doubles base_fn\", src/top.py::top_fn)\n\
               @p_top -depends_on-> @p_base\n";

    // 1. Run real CLI binary (4-verb interface: init, note, ask, check)
    let vault = td.join("cli.onto");
    let st = Command::new(bin())
        .args(["--state", vault.to_str().unwrap(), "init", td.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(st.status.success(), "cli init failed: {}", String::from_utf8_lossy(&st.stderr));

    let mut note_child = Command::new(bin())
        .args(["--state", vault.to_str().unwrap(), "note", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    note_child.stdin.as_mut().unwrap().write_all(dsl.as_bytes()).unwrap();
    let note_out = note_child.wait_with_output().unwrap();
    assert!(note_out.status.success(), "cli note failed: {}", String::from_utf8_lossy(&note_out.stderr));

    let cli_plan = Command::new(bin())
        .args(["--state", vault.to_str().unwrap(), "ask", "plan", "--json"])
        .output()
        .unwrap();
    assert!(cli_plan.status.success());
    let cli_plan_json = String::from_utf8(cli_plan.stdout).unwrap().trim().to_string();

    let cli_pkt = Command::new(bin())
        .args(["--state", vault.to_str().unwrap(), "query", "packet", "top.py", "--budget", "500"])
        .output()
        .unwrap();
    assert!(cli_pkt.status.success());
    let cli_pkt_out = String::from_utf8(cli_pkt.stdout).unwrap();

    let cli_check = Command::new(bin())
        .args(["--state", vault.to_str().unwrap(), "check", "--cmd", "echo ok", "--json"])
        .output()
        .unwrap();
    assert!(cli_check.status.success());
    let cli_receipt_json = String::from_utf8(cli_check.stdout).unwrap().trim().to_string();

    // 2. Run native Rust library API on the exact same fixture
    let mut lib = Oracle::new();
    lib.init(&td).unwrap();
    lib.note(dsl).unwrap();

    let lib_plan_json = lib.ask_plan_json();
    let lib_pkt = lib.ask_packet("top.py", 500);
    let lib_rec = lib
        .check_cmd("suite", &[], false, "echo ok", 30, None, None)
        .unwrap();
    let lib_receipt_json = lib.ask_receipt_json(None, None);

    // 3. Assert EXACT equivalence across DAG JSON, worker packet, receipt JSON, and honest UNKNOWN verdict
    assert_eq!(cli_plan_json, lib_plan_json, "DAG plan JSON must match CLI 1:1");
    assert_eq!(cli_pkt_out, lib_pkt, "CLI packet must match library `ask_packet` byte-for-byte");
    assert_eq!(lib_rec.verdict, "UNKNOWN", "dynamic check must remain UNKNOWN");
    assert_eq!(
        cli_receipt_json, lib_receipt_json,
        "CLI `check --json` receipt must match library `ask_receipt_json` 1:1"
    );
    assert!(cli_receipt_json.starts_with('{') && cli_receipt_json.ends_with('}'));
    assert!(cli_receipt_json.contains("\"verdict\":\"UNKNOWN\""));

    // 4. Edit an anchored line on disk: BOTH CLI (`ask status --json`) and library (`ask_receipt_json`)
    //    must refresh anchors identically and report TAINTED with identical stale count and receipt_id!
    fs::write(
        td.join("src/top.py"),
        "from base import base_fn\ndef renamed_top_fn(x):\n    return base_fn(x) * 3\n",
    )
    .unwrap();
    let cli_after = Command::new(bin())
        .args(["--state", vault.to_str().unwrap(), "ask", "status", "--json"])
        .output()
        .unwrap();
    assert!(cli_after.status.success());
    let cli_after_json = String::from_utf8(cli_after.stdout).unwrap().trim().to_string();
    let lib_after_json = lib.ask_receipt_json(None, None);
    assert_eq!(
        cli_after_json, lib_after_json,
        "CLI and library receipts must remain identical after source edits"
    );
    assert!(lib_after_json.contains("\"verdict\":\"TAINTED\""));
    assert!(lib_after_json.contains("\"stale\":2"));

    let _ = fs::remove_dir_all(&td);
}

#[test]
fn cycle_with_downstream_dependent_stays_blocked_in_plan_dag() {
    let td = std::env::temp_dir().join("onto_oracle_b1_cycle_dep");
    let _ = fs::remove_dir_all(&td);
    fs::create_dir_all(&td).unwrap();
    fs::write(td.join("a.py"), "def fa():\n    return 1\n").unwrap();
    fs::write(td.join("b.py"), "def fb():\n    return 2\n").unwrap();
    fs::write(td.join("c.py"), "def fc():\n    return 3\n").unwrap();

    let mut lib = Oracle::new();
    lib.init(&td).unwrap();
    lib.note(
        "@pa = plan(\"a\", a.py:L1)\n\
         @pb = plan(\"b\", b.py:L1)\n\
         @pc = plan(\"c\", c.py:L1)\n\
         @pa -depends_on-> @pb\n\
         @pb -depends_on-> @pa\n\
         @pc -depends_on-> @pa\n",
    )
    .unwrap();
    let (slices, _, _) = lib.ask_plan();
    assert_eq!(slices.len(), 3);
    assert!(
        slices.iter().all(|s| s.cycle_broken),
        "cycle (a<->b) and downstream dependent (c->a) must all be marked cycle_broken, got: {slices:?}"
    );

    let _ = fs::remove_dir_all(&td);
}

#[test]
fn cli_memory_bank_ask_receipt_json_and_code_vault_timeline_absent_gates() {
    let base = std::env::temp_dir().join(format!("onto_oracle_cli_p011_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let bank = base.join("bank");
    let slabs = bank.join("v1/slabs");
    let code = base.join("code");
    fs::create_dir_all(&slabs).unwrap();
    fs::create_dir_all(&code).unwrap();

    fs::write(
        slabs.join("slab1.txt"),
        "=== ep_rec (2023-04-12) ===\nuser: Here is my expense receipt for $42.\nassistant: Saved your receipt.\n",
    )
    .unwrap();
    fs::write(code.join("main.rs"), "pub fn main() {}\n").unwrap();

    // 1. Memory bank: `onto-oracle ask receipt --json` returns real JSON receipt matching Oracle::ask_receipt_json,
    //    NOT memory search results for literal word "receipt"!
    let bank_vault = base.join("bank.onto");
    let st = Command::new(bin())
        .args(["--state", bank_vault.to_str().unwrap(), "init", bank.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(st.status.success(), "bank init failed: {}", String::from_utf8_lossy(&st.stderr));

    let note_out = Command::new(bin())
        .args([
            "--state",
            bank_vault.to_str().unwrap(),
            "note",
            "@e1 = event(\"expense receipt $42\", ep_rec:L2)",
        ])
        .output()
        .unwrap();
    assert!(note_out.status.success(), "bank note failed: {}", String::from_utf8_lossy(&note_out.stderr));

    let cli_rec = Command::new(bin())
        .args(["--state", bank_vault.to_str().unwrap(), "ask", "receipt", "--json"])
        .output()
        .unwrap();
    assert!(cli_rec.status.success(), "ask receipt --json failed: {}", String::from_utf8_lossy(&cli_rec.stderr));
    let cli_rec_stdout = String::from_utf8(cli_rec.stdout).unwrap().trim().to_string();
    assert!(
        cli_rec_stdout.starts_with("{\"schema_version\":1,") && cli_rec_stdout.ends_with('}'),
        "CLI `ask receipt --json` on memory bank must return JSON receipt, got: {cli_rec_stdout}"
    );
    assert!(
        !cli_rec_stdout.contains("FOUND"),
        "CLI `ask receipt --json` must NOT fall through to memory search: {cli_rec_stdout}"
    );

    let lib = Oracle::load(&bank_vault).unwrap();
    let bview = BankSourceView::new(&bank, lib.graph()).unwrap();
    let lib_rec_json = lib.ask_receipt_json(None, Some(&bview));
    assert_eq!(
        cli_rec_stdout, lib_rec_json,
        "CLI `ask receipt --json` on memory bank must match Oracle::ask_receipt_json 1:1"
    );

    // 2. Code vault: `onto-oracle ask timeline` and `onto-oracle ask absent` MUST exit non-zero!
    let code_vault = base.join("code.onto");
    let st_c = Command::new(bin())
        .args(["--state", code_vault.to_str().unwrap(), "init", code.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(st_c.status.success(), "code init failed: {}", String::from_utf8_lossy(&st_c.stderr));

    for sub in ["timeline", "absent"] {
        let out = Command::new(bin())
            .args(["--state", code_vault.to_str().unwrap(), "ask", sub])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "CLI `ask {sub}` on code vault MUST fail, stdout={}",
            String::from_utf8_lossy(&out.stdout)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("only available on memory-bank vaults"),
            "CLI `ask {sub}` error must state memory-bank restriction, got: {stderr}"
        );
    }

    let _ = fs::remove_dir_all(&base);
}
