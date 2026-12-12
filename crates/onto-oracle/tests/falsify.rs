use onto_oracle_core::{audit, Oracle};
use std::{fs, process::Command};

#[test]
fn isolated_controls_are_identical_and_cannot_run_commands() {
    let args = ["--falsify".to_string(), "--json".to_string()];
    let out = Command::new(env!("CARGO_BIN_EXE_onto-oracle"))
        .args(["-s", "/dev/null/cannot-open", "check"])
        .args(&args)
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8(out.stdout).unwrap().trim(),
        audit::falsify(&args).unwrap()
    );
    assert!(!Command::new(env!("CARGO_BIN_EXE_onto-oracle"))
        .args(["check", "--cmd", "true", "--falsify"])
        .output()
        .unwrap()
        .status
        .success());
}

#[test]
fn cli_and_library_reject_bad_vaults_without_replacing_evidence() {
    let root = std::env::temp_dir().join(format!("negative-vault-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let vault = root.join("proof.onto");
    let mut oracle = Oracle::new();
    oracle.note("@inv = invariant(\"preserve rows\")").unwrap();
    oracle.save(&vault).unwrap();
    let original = fs::read_to_string(&vault).unwrap();
    let record = "N\tinv\tinvariant\trows\tlib.rs:L1\t\tANCHORED_LINE\t\tabcd:1234\n";
    for bytes in [
        original
            .replace("preserve rows", "discard rows")
            .into_bytes(),
        original[..original.len() - 1].as_bytes().to_vec(),
        record.replace("ANCHORED_LINE", "CERTIFIED").into_bytes(),
        record.repeat(2).into_bytes(),
        b"N\tbroken".to_vec(),
        b" \n".to_vec(),
        vec![0xff],
        vec![],
    ] {
        fs::write(&vault, &bytes).unwrap();
        assert!(Oracle::load(&vault).is_err());
        assert!(oracle.save(&vault).is_err());
        let result = Command::new(env!("CARGO_BIN_EXE_onto-oracle"))
            .arg("-s")
            .arg(&vault)
            .args(["check", "--json"])
            .output()
            .unwrap();
        assert!(!result.status.success() && result.stdout.is_empty());
        assert_eq!(fs::read(&vault).unwrap(), bytes);
    }
    fs::remove_dir_all(root).unwrap();
}
