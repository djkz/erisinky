//! Exact Metal Speed + Held-Out Perplexity + Downstream Decode Benchmark for 4L vs 2L vs 2L+`.ilora`!
//!
//! Measures:
//!   1. Exact decode throughput (`tok/s`) & prefill latency on 256-token greedy generation across 5 diverse prompts.
//!   2. Exact held-out next-token NLL / Perplexity on a record-separated corpus (`id \0 text \x1e`),
//!      evaluating the EXACT same sequences under `4L`, `2L`, and `2L + distill_4to2.ilora`!

use inkling::api::{Inkling, LoadCfg, Sampling};
use inkling::persona::{PersonaAdapter, PersonaHook, PersonaParts};
use std::time::Instant;

fn log_softmax_nll(logits: &[f32], softcap: f32, target: u32) -> f64 {
    let mut mx = f32::NEG_INFINITY;
    let mut vals = Vec::with_capacity(logits.len());
    for &x in logits {
        let v = if softcap > 0.0 { softcap * (x / softcap).tanh() } else { x };
        if v > mx {
            mx = v;
        }
        vals.push(v);
    }
    let mut sum_exp = 0.0f64;
    for &v in &vals {
        sum_exp += ((v - mx) as f64).exp();
    }
    let lse = mx as f64 + sum_exp.ln();
    lse - vals[target as usize] as f64
}

fn eval_config(
    model: &str,
    dspark: Option<String>,
    policy: &str,
    adapter: &str,
    label: &str,
    docs: &[(String, String)],
    max_toks_per_doc: usize,
) {
    let cfg = LoadCfg {
        model: model.to_string(),
        dspark,
        ctx: 4096,
        policy: policy.to_string(),
    };
    let (mut ink, _) = Inkling::load(&cfg).expect("Inkling::load");
    ink.set_spec_k(0);
    if !adapter.is_empty() {
        let ad0 = PersonaAdapter::load(&ink.eng, adapter).expect("PersonaAdapter::load");
        let ad1 = PersonaAdapter::empty(&ink.eng, "empty");
        let hook = PersonaHook::new(&ink.eng, ad0, ad1);
        ink.eng.attach_persona(hook);
        ink.eng.set_persona_blend(0.0, 1.0, PersonaParts::All);
    }
    let empty_snap = ink.snapshot();
    let nv = ink.eng.n_vocab;
    let sc = ink.eng.softcap;

    // 1. Decode speed benchmark (3 diverse prompts, 192 tokens each, greedy)
    let speed_prompts = [
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Write a concise Rust function that implements a lock-free ring buffer with power-of-two capacity and explain memory ordering.<|end_message|><|message_model|><|content_text|>",
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Explain the tradeoffs between NoPE sliding-window attention and full-attention layers in looped transformer architectures.<|end_message|><|message_model|><|content_text|>",
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Summarize the key differences between QLoRA on attention projections versus recurrent loop controllers in a 4-pass model.<|end_message|><|message_model|><|content_text|>",
    ];
    let greedy = Sampling { temp: 0.0, top_p: 1.0, top_k: 1 };
    let eos = ink.eos();
    let mut tot_gen_toks = 0usize;
    let mut tot_gen_ms = 0.0f64;
    for (pi, sp) in speed_prompts.iter().enumerate() {
        ink.restore(&empty_snap).expect("restore");
        ink.set_waves(0);
        ink.reseed(42 + pi as u64);
        let toks = ink.encode(sp, true);
        let fed = ink.prefill(&toks).expect("prefill");
        let anchor = ink.first_token(&fed, &greedy);
        let g = ink.generate(anchor, 192, &greedy, &mut |t| t != eos).expect("gen");
        tot_gen_toks += g.toks.len();
        tot_gen_ms += g.wall_ms;
    }
    let dec_tps = tot_gen_toks as f64 / (tot_gen_ms / 1000.0);

    // 2. Exact step-by-step held-out NLL / Perplexity on the last 64 tokens of each held-out doc
    let mut nll_sum = 0.0f64;
    let mut nll_cnt = 0usize;
    let t_ppl = Instant::now();
    for (_id, txt) in docs {
        let mut toks = ink.encode(txt, true);
        if toks.len() > max_toks_per_doc {
            toks.truncate(max_toks_per_doc);
        }
        if toks.len() < 96 {
            continue;
        }
        let split = toks.len() - 64;
        ink.restore(&empty_snap).expect("restore");
        ink.set_waves(0);
        let mut fed = ink.prefill(&toks[..split]).expect("prefill ctx");
        for &target in &toks[split..] {
            nll_sum += log_softmax_nll(&fed.logits[..nv], sc, target);
            nll_cnt += 1;
            fed = ink.prefill(&[target]).expect("step1");
        }
    }
    let avg_nll = nll_sum / nll_cnt.max(1) as f64;
    let ppl = avg_nll.exp();

    println!(
        "RESULT | {label:<26} | policy={policy:<26} | dec={dec_tps:6.1} tok/s ({tot_gen_toks}t) | heldout_nll={avg_nll:.4} ppl={ppl:.3} (n={nll_cnt}, {:.1}s)",
        t_ppl.elapsed().as_secs_f64()
    );
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut model = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf".to_string();
    let mut dspark = "/Users/tima/erisinky-wt/exp-lab/lab/results/varloop-mtp-scale300-best-acc.safetensors".to_string();
    let mut docs_path = String::new();
    let mut adapter = String::new();
    let mut mode = "base".to_string(); // base | adapter | all

    while let Some(a) = args.next() {
        let mut v = || args.next().expect("missing flag");
        match a.as_str() {
            "-m" | "--model" => model = v(),
            "--dspark" => dspark = v(),
            "--docs" => docs_path = v(),
            "--adapter" => adapter = v(),
            "--mode" => mode = v(),
            other => panic!("unknown arg: {other}"),
        }
    }
    assert!(!docs_path.is_empty(), "need --docs");

    let raw = std::fs::read_to_string(&docs_path).expect("read docs");
    let mut docs = Vec::new();
    for rec in raw.split('\x1e') {
        if rec.is_empty() { continue; }
        let p: Vec<&str> = rec.splitn(2, '\0').collect();
        if p.len() == 2 {
            docs.push((p[0].to_string(), p[1].to_string()));
        }
    }
    eprintln!("[bench_distill_4to2] loaded {} held-out docs", docs.len());

    if mode == "base" || mode == "all" {
        eval_config(&model, Some(dspark.clone()), "4L+ws5p+dspark+loopcd:0.25", "", "base_4L", &docs, 512);
        eval_config(&model, Some(dspark.clone()), "2L+ws5p+dspark", "", "base_2L", &docs, 512);
    }
    if (mode == "adapter" || mode == "all") && !adapter.is_empty() {
        eval_config(&model, Some(dspark), "2L+ws5p+dspark", &adapter, "2L+distill_4to2_v1", &docs, 512);
    }
}
