//! `onto-oracle` — Thin 4-verb CLI wrapper (`init`, `ask`, `note`, `check`) over `onto-oracle-core`.

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Err(e) = onto_oracle_core::run_cli(&args) {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
