//! Exp 4 Go/No-Go Diagnostic: Measure per-layer MoE expert routing concentration & mass coverage
//! across Code, Math, Domain (Rust/Systems), and General prompts at 4L (60 visits).
//!
//! Run:
//!   cargo run --release --example expert_hist -- \
//!     -m /Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf \
//!     --prompts lab/broad_holdout.txt -n 128

use inkling::engine::{Engine, LOOP_END, LOOP_START, NEXP, N_PHYS, TOPK};
use inkling::session::Session;
use inkling::tokenizer::Tokenizer;
use objc2_metal::MTLCommandBuffer;
use std::env;
use std::fs;

fn visit_to_phys(visit: usize, n_pass: usize) -> usize {
    if visit < LOOP_START {
        visit
    } else {
        let loop_len = LOOP_END - LOOP_START;
        let loop_tot = n_pass * loop_len;
        if visit < LOOP_START + loop_tot {
            LOOP_START + (visit - LOOP_START) % loop_len
        } else {
            LOOP_END + (visit - LOOP_START - loop_tot)
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut model = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf".to_string();
    let mut prompts_path = "lab/broad_holdout.txt".to_string();
    let mut max_new = 96usize;
    let mut n_pass = 4usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--model" => { i += 1; model = args[i].clone(); }
            "--prompts" => { i += 1; prompts_path = args[i].clone(); }
            "-n" => { i += 1; max_new = args[i].parse().unwrap(); }
            "--loops" => { i += 1; n_pass = args[i].parse().unwrap(); }
            _ => {}
        }
        i += 1;
    }

    let eng = Engine::load_with_passes(&model, 4096, false, Some(5));
    eng.set_loops(n_pass);
    eng.reserve(4096, false);
    let tk = Tokenizer::load(&eng.g);
    let n_visits = N_PHYS + (n_pass - 1) * (LOOP_END - LOOP_START);

    let prompts: Vec<String> = fs::read_to_string(&prompts_path)
        .expect("read prompts")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.to_string())
        .collect();

    // Per physical layer [24][128] routing weight mass & slot count, for All and Coding(0..4, 8..10)
    let mut mass_all = [[0.0f64; NEXP]; N_PHYS];
    let mut cnt_all = [[0u64; NEXP]; N_PHYS];
    let mut mass_code = [[0.0f64; NEXP]; N_PHYS];
    let mut mass_math = [[0.0f64; NEXP]; N_PHYS];
    let mut tot_tokens = 0usize;

    for (pi, line) in prompts.iter().enumerate() {
        let is_code = pi < 4 || pi == 8 || pi == 9;
        let is_math = (4..8).contains(&pi);
        let chat = format!(
            "<|message_system|><|content_text|>Thinking effort level: 0.50<|end_message|><|message_user|><|content_text|>{line}<|end_message|><|message_model|><|content_thinking|>"
        );
        let ptoks = tk.encode(&chat, true);
        let mut sess = Session::new(&eng, &tk);
        let mut pos = ptoks.len();
        let mut tok = sess.prefill(&ptoks);
        for _ in 0..max_new {
            if tok == tk.eos { break; }
            eng.set_tokens(pos, &[tok]);
            let cb = eng.step(pos, true, true);
            cb.waitUntilCompleted();
            let next = eng.token_at(pos + 1);
            let raw = eng.arena(eng.ar.sel_log, n_visits * 16);
            for v in 0..n_visits {
                let ip = visit_to_phys(v, n_pass);
                for k in 0..TOPK {
                    let eid = raw[v * 16 + k] as usize;
                    let w = raw[v * 16 + 8 + k] as f64;
                    if eid < NEXP && w > 0.0 {
                        mass_all[ip][eid] += w;
                        cnt_all[ip][eid] += 1;
                        if is_code { mass_code[ip][eid] += w; }
                        if is_math { mass_math[ip][eid] += w; }
                    }
                }
            }
            tot_tokens += 1;
            pos += 1;
            tok = next;
        }
        eprintln!("prompt {pi:2}/{} done ({tot_tokens} total decode tokens)", prompts.len());
    }

    let report = |label: &str, m: &[[f64; NEXP]; N_PHYS]| {
        println!("\n=== {label} (across {N_PHYS} physical layers, {n_pass}L, {tot_tokens} tok) ===");
        let mut sums = [0.0f64; 5]; // top 8, 16, 24, 32, 64
        let ks = [8usize, 16, 24, 32, 64];
        let mut min8 = 1.0f64;
        let mut max8 = 0.0f64;
        for ip in 0..N_PHYS {
            let mut vals: Vec<f64> = m[ip].to_vec();
            vals.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let tot: f64 = vals.iter().sum();
            if tot <= 0.0 { continue; }
            let fracs: Vec<f64> = ks.iter().map(|&k| vals[..k].iter().sum::<f64>() / tot).collect();
            for j in 0..ks.len() { sums[j] += fracs[j]; }
            min8 = min8.min(fracs[0]);
            max8 = max8.max(fracs[0]);
            if ip % 4 == 0 || ip == 6 || ip == 17 || ip == 23 {
                println!(
                    "  blk.{ip:02}: top8={:5.1}%  top16={:5.1}%  top24={:5.1}%  top32={:5.1}%  top64={:5.1}%",
                    fracs[0] * 100.0, fracs[1] * 100.0, fracs[2] * 100.0, fracs[3] * 100.0, fracs[4] * 100.0
                );
            }
        }
        println!(
            "  MEAN : top8={:5.1}% (min {:4.1}% / max {:4.1}%)  top16={:5.1}%  top24={:5.1}%  top32={:5.1}%  top64={:5.1}%",
            sums[0] / N_PHYS as f64 * 100.0, min8 * 100.0, max8 * 100.0,
            sums[1] / N_PHYS as f64 * 100.0, sums[2] / N_PHYS as f64 * 100.0,
            sums[3] / N_PHYS as f64 * 100.0, sums[4] / N_PHYS as f64 * 100.0,
        );
    };

    report("ALL 12 HOLDOUT PROMPTS", &mass_all);
    report("CODE + DOMAIN ONLY (6 prompts)", &mass_code);
    report("MATH ONLY (4 prompts)", &mass_math);

    // Cross-domain check: how much of Math mass lands in Code's Top-8 / Top-16?
    let mut x8 = 0.0;
    let mut x16 = 0.0;
    for ip in 0..N_PHYS {
        let mut order: Vec<usize> = (0..NEXP).collect();
        order.sort_by(|&a, &b| mass_code[ip][b].partial_cmp(&mass_code[ip][a]).unwrap());
        let mtot: f64 = mass_math[ip].iter().sum();
        if mtot > 0.0 {
            x8 += order[..8].iter().map(|&e| mass_math[ip][e]).sum::<f64>() / mtot;
            x16 += order[..16].iter().map(|&e| mass_math[ip][e]).sum::<f64>() / mtot;
        }
    }
    println!(
        "\n=== CROSS-DOMAIN (Code Top-K applied to Math) ===\n  Code Top-8 on Math: {:5.1}%  |  Code Top-16 on Math: {:5.1}%",
        x8 / N_PHYS as f64 * 100.0, x16 / N_PHYS as f64 * 100.0
    );
}
