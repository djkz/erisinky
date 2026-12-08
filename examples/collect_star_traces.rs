//! Fast On-Policy STaR / RFT trace collector for Inkling 2 Mini (Base 4L weights).
//!
//! Reads record-separated prompts (`id \0 prompt_text \x1e`), runs Base `Inkling 2 Mini` with
//! `think_cap=128` (matching `inkarus` recall deployment), and writes exact verbatim `<think>` + answer
//! traces to JSONL for strict rejection sampling + context distillation.

use inkling::api::{Inkling, LoadCfg, Sampling};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn gen_trace(
    ink: &mut Inkling,
    anchor: u32,
    think_cap: usize,
    max_ans: usize,
    s: &Sampling,
) -> (String, String, usize, usize, f64) {
    let eos = ink.eos();
    let think_id = ink.special("<|content_thinking|>").unwrap_or(0);
    let text_id = ink.special("<|content_text|>").unwrap_or(0);
    let end_msg = ink.special("<|end_message|>").unwrap_or(0);

    let mut in_think = false;
    let mut saw_text = false;
    let mut think_toks = 0usize;
    let mut hit_cap = false;

    let g1 = ink
        .generate(anchor, think_cap + max_ans + 32, s, &mut |t| {
            if t == eos {
                return false;
            }
            if t == think_id {
                in_think = true;
                return true;
            }
            if t == text_id {
                in_think = false;
                saw_text = true;
                return true;
            }
            if t == end_msg && in_think {
                in_think = false;
                return true;
            }
            if in_think {
                think_toks += 1;
                if think_toks >= think_cap {
                    hit_cap = true;
                    return false;
                }
            }
            true
        })
        .expect("generate phase1");

    let mut total_ms = g1.wall_ms + g1.prefill_ms;
    let full1 = ink.decode(&g1.toks);

    if hit_cap && !saw_text {
        let close = ink.encode("\n<|end_message|><|message_model|><|content_text|>", true);
        let a2 = if let Some(pt) = g1.pending {
            let mut v = vec![pt];
            v.extend_from_slice(&close);
            let fed = ink.prefill(&v).expect("prefill close");
            total_ms += fed.ms;
            ink.first_token(&fed, s)
        } else {
            let fed = ink.prefill(&close).expect("prefill close");
            total_ms += fed.ms;
            ink.first_token(&fed, s)
        };
        let g2 = ink.generate(a2, max_ans, s, &mut |t| t != eos && t != end_msg).expect("generate phase2");
        total_ms += g2.wall_ms + g2.prefill_ms;
        let raw_ans = ink.decode(&g2.toks);
        let ans = raw_ans
            .split("<|end_message|>")
            .next()
            .unwrap_or(&raw_ans)
            .split("<|content_model_end_sampling|>")
            .next()
            .unwrap_or(&raw_ans)
            .trim()
            .to_string();
        let think = full1
            .split("<|content_thinking|>")
            .nth(1)
            .unwrap_or(&full1)
            .split("<|end_message|>")
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        (think, ans, think_toks, g2.toks.len(), total_ms)
    } else {
        let think = if let Some(after) = full1.split("<|content_thinking|>").nth(1) {
            after.split("<|end_message|>").next().unwrap_or("").trim().to_string()
        } else {
            String::new()
        };
        let tail = if let Some(idx) = full1.rfind("<|content_text|>") {
            &full1[idx + "<|content_text|>".len()..]
        } else {
            &full1
        };
        let ans = tail
            .split("<|end_message|>")
            .next()
            .unwrap_or(tail)
            .split("<|content_model_end_sampling|>")
            .next()
            .unwrap_or(tail)
            .trim()
            .to_string();
        let ans_t = g1.toks.len().saturating_sub(think_toks);
        (think, ans, think_toks, ans_t, total_ms)
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut model = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf".to_string();
    let mut dspark = "/Users/tima/erisinky-wt/exp-lab/lab/results/varloop-mtp-scale300-best-acc.safetensors".to_string();
    let mut policy = "4L+ws5p+dspark+loopcd:0.25".to_string();
    let mut in_path = String::new();
    let mut out_path = String::new();
    let mut ctx: usize = 8192;
    let mut think_cap: usize = 128;
    let mut max_ans: usize = 384;
    let mut seed: u64 = 42;
    let mut temp: f32 = 0.6;

    while let Some(a) = args.next() {
        let mut v = || args.next().expect("missing flag val");
        match a.as_str() {
            "-m" | "--model" => model = v(),
            "--dspark" => dspark = v(),
            "--policy" => policy = v(),
            "--in" => in_path = v(),
            "--out" => out_path = v(),
            "-c" | "--ctx" => ctx = v().parse().expect("ctx"),
            "--think-cap" => think_cap = v().parse().expect("think-cap"),
            "--max-ans" => max_ans = v().parse().expect("max-ans"),
            "--seed" => seed = v().parse().expect("seed"),
            "--temp" => temp = v().parse().expect("temp"),
            other => panic!("unknown arg: {other}"),
        }
    }
    assert!(!in_path.is_empty() && !out_path.is_empty(), "need --in and --out");

    let raw = std::fs::read_to_string(&in_path).expect("read in");
    let mut items: Vec<(String, String)> = Vec::new();
    for rec in raw.split('\x1e') {
        if rec.is_empty() { continue; }
        let p: Vec<&str> = rec.splitn(2, '\0').collect();
        assert_eq!(p.len(), 2, "expected id\\0prompt");
        items.push((p[0].to_string(), p[1].to_string()));
    }

    let cfg = LoadCfg { model, dspark: Some(dspark), ctx, policy };
    eprintln!("[collect_star_traces] loading model (ctx={ctx}, items={})...", items.len());
    let (mut ink, _) = Inkling::load(&cfg).expect("Inkling::load");
    ink.set_spec_k(0);
    let empty_snap = ink.snapshot();
    let sampling = Sampling { temp, top_p: 0.95, top_k: 64 };
    let mut out_f = BufWriter::new(File::create(&out_path).expect("create out"));

    let t_all = Instant::now();
    for (i, (id, prompt)) in items.iter().enumerate() {
        let t0 = Instant::now();
        ink.restore(&empty_snap).expect("restore");
        ink.set_waves(0);
        ink.reseed(seed + i as u64);
        let toks = ink.encode(prompt, true);
        if toks.len() + think_cap + max_ans + 64 > ctx {
            eprintln!("[{:3}/{:3}] {} SKIP (len={} > ctx)", i + 1, items.len(), id, toks.len());
            continue;
        }
        let fed = ink.prefill(&toks).expect("prefill");
        let anchor = ink.first_token(&fed, &sampling);
        let (think, ans, th_t, ans_t, gen_ms) = gen_trace(&mut ink, anchor, think_cap, max_ans, &sampling);
        writeln!(
            out_f,
            "{{\"id\":{},\"prompt_toks\":{},\"think_toks\":{},\"ans_toks\":{},\"wall_s\":{:.2},\"think\":{},\"answer\":{}}}",
            json_esc(id),
            toks.len(),
            th_t,
            ans_t,
            t0.elapsed().as_secs_f64(),
            json_esc(&think),
            json_esc(&ans),
        )
        .unwrap();
        out_f.flush().unwrap();
        if (i + 1) % 25 == 0 || i + 1 == items.len() {
            eprintln!(
                "[{:3}/{:3}] {} | p={} th={} ans={} | {:.1}s (elapsed {:.0}s)",
                i + 1,
                items.len(),
                id,
                toks.len(),
                th_t,
                ans_t,
                gen_ms / 1000.0,
                t_all.elapsed().as_secs_f64()
            );
        }
    }
    eprintln!("[collect_star_traces] done -> {out_path} in {:.1}s", t_all.elapsed().as_secs_f64());
}
