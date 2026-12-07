//! Single-load batch evaluator over `inkling::api::Inkling`.
//! Loads the model + DSpark once, then runs a record-separated job file (`\x1e` between records, `\0` between fields):
//!   id \0 policy \0 effort \0 seed \0 temp \0 max_new \0 system \0 user \x1e
//! Writes one flushed JSONL record per completed job to `--out`.

use inkling::api::{Inkling, LoadCfg, Sampling};
use std::fs::File;
use std::io::{BufWriter, Write};

fn effort_str(e: &str) -> String {
    let v = match e.trim() {
        "none" => 0.0,
        "minimal" => 0.1,
        "low" => 0.2,
        "medium" => 0.7,
        "high" => 0.9,
        "xhigh" | "max" => 0.99,
        x => x.parse::<f64>().unwrap_or(0.9).clamp(0.0, 0.99),
    };
    if v == 0.0 { "0".into() } else { format!("{v}") }
}

fn format_prompt(sys: &str, effort: &str, user: &str) -> (String, bool) {
    let nothink = effort.trim().eq_ignore_ascii_case("nothink");
    let mut s = String::new();
    if !sys.is_empty() {
        s += &format!("<|message_system|><|content_text|>{sys}<|end_message|>");
    }
    let eff = if nothink { "0".to_string() } else { effort_str(effort) };
    s += &format!("<|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|>");
    s += &format!("<|message_user|><|content_text|>{user}<|end_message|>");
    if nothink {
        s += "<|message_model|><|content_text|>";
    }
    (s, nothink)
}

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

fn extract_answer(full: &str, nothink: bool) -> String {
    let s = if nothink {
        full
    } else if let Some(idx) = full.rfind("<|content_text|>") {
        &full[idx + "<|content_text|>".len()..]
    } else {
        return String::new();
    };
    let s = s.split("<|end_message|>").next().unwrap_or(s);
    let s = s.split("<|content_model_end_sampling|>").next().unwrap_or(s);
    s.trim().to_string()
}

struct Job {
    id: String,
    policy: String,
    effort: String,
    seed: u64,
    temp: f32,
    max_new: usize,
    system: String,
    user: String,
}

fn parse_jobs(path: &str) -> Vec<Job> {
    let raw = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut jobs = Vec::new();
    for rec in raw.split('\x1e') {
        if rec.is_empty() {
            continue;
        }
        let fields: Vec<&str> = rec.split('\0').collect();
        assert_eq!(fields.len(), 8, "expected 8 NUL-separated fields, got {}", fields.len());
        jobs.push(Job {
            id: fields[0].to_string(),
            policy: fields[1].to_string(),
            effort: fields[2].to_string(),
            seed: fields[3].parse().expect("seed"),
            temp: fields[4].parse().expect("temp"),
            max_new: fields[5].parse().expect("max_new"),
            system: fields[6].to_string(),
            user: fields[7].to_string(),
        });
    }
    jobs
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut model = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf".to_string();
    let mut dspark = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut ctx: usize = 16384;
    let mut spec_k: usize = 0;
    let mut top_p: f32 = 0.95;
    let mut top_k: usize = 64;

    while let Some(a) = args.next() {
        let mut v = || args.next().expect("missing flag value");
        match a.as_str() {
            "-m" | "--model" => model = v(),
            "--dspark" => dspark = v(),
            "--jobs" => jobs_path = v(),
            "--out" => out_path = v(),
            "-c" | "--ctx" => ctx = v().parse().expect("ctx"),
            "--spec-k" => spec_k = v().parse().expect("spec-k"),
            "--top-p" => top_p = v().parse().expect("top-p"),
            "--top-k" => top_k = v().parse().expect("top-k"),
            other => panic!("unknown arg: {other}"),
        }
    }
    assert!(!jobs_path.is_empty() && !out_path.is_empty(), "need --jobs and --out");

    let jobs = parse_jobs(&jobs_path);
    assert!(!jobs.is_empty(), "no jobs in {jobs_path}");

    let init_policy = jobs[0].policy.clone();
    let cfg = LoadCfg {
        model,
        dspark: if dspark.is_empty() { None } else { Some(dspark) },
        ctx,
        policy: init_policy,
    };
    eprintln!("[eval_batch_api] loading model + dspark (ctx={ctx}, jobs={})...", jobs.len());
    let (mut ink, pinfo) = Inkling::load(&cfg).expect("Inkling::load");
    eprintln!(
        "[eval_batch_api] loaded: init_loops={} (base={}) dspark={} applied={:?} ignored={:?}",
        ink.loops(),
        pinfo.loops,
        pinfo.dspark,
        pinfo.applied,
        pinfo.ignored
    );

    let empty_snap = ink.snapshot();
    let eos = ink.eos();
    let end_msg = ink.special("<|end_message|>");
    let mut out_f = BufWriter::new(File::create(&out_path).expect("create out"));

    for (idx, job) in jobs.iter().enumerate() {
        ink.restore(&empty_snap).expect("restore empty_snap");
        ink.set_waves(0);
        ink.apply_policy(&job.policy).expect("apply_policy");
        ink.set_spec_k(spec_k);
        ink.reseed(job.seed);

        let (prompt_str, nothink) = format_prompt(&job.system, &job.effort, &job.user);
        let ptoks = ink.encode(&prompt_str, true);
        let sampling = Sampling { temp: job.temp, top_p, top_k };
        let fed = ink.prefill(&ptoks).expect("prefill");
        let anchor = ink.first_token(&fed, &sampling);

        let gen = ink
            .generate(anchor, job.max_new, &sampling, &mut |t| {
                t != eos && (!nothink || Some(t) != end_msg)
            })
            .expect("generate");

        let full_text = ink.decode(&gen.toks);
        let answer = extract_answer(&full_text, nothink);
        let n_gen = gen.toks.len();
        let avg_l = if n_gen > 0 { gen.loop_toks as f64 / n_gen as f64 } else { 0.0 };
        let tps = if gen.wall_ms > 0.0 { n_gen as f64 / (gen.wall_ms / 1000.0) } else { 0.0 };
        let lc = ink.l17_counts();

        writeln!(
            out_f,
            "{{\"id\":{},\"policy\":{},\"seed\":{},\"prompt_toks\":{},\"gen_toks\":{},\"steps\":{},\"prefill_ms\":{:.2},\"gen_ms\":{:.2},\"re_prefill_ms\":{:.2},\"tps\":{:.2},\"avg_loops\":{:.4},\"drops\":{},\"spikes\":{},\"hb_started\":{},\"hb_ret\":{},\"hb_pro\":{},\"answer\":{},\"full_text\":{}}}",
            json_esc(&job.id),
            json_esc(&job.policy),
            job.seed,
            ptoks.len(),
            n_gen,
            gen.steps,
            fed.ms,
            gen.wall_ms,
            gen.prefill_ms,
            tps,
            avg_l,
            lc.drops,
            lc.spikes,
            lc.hb_started,
            lc.hb_ret,
            lc.hb_pro,
            json_esc(&answer),
            json_esc(&full_text),
        )
        .expect("write jsonl");
        out_f.flush().expect("flush");

        eprintln!(
            "[{:3}/{:3}] {:36} | {:44} | seed={} | pf={:4} gen={:4} @ {:5.1} t/s | avgL={:.2} (d={} s={} hb={}/{}/{})",
            idx + 1,
            jobs.len(),
            job.id,
            job.policy,
            job.seed,
            ptoks.len(),
            n_gen,
            tps,
            avg_l,
            lc.drops,
            lc.spikes,
            lc.hb_started,
            lc.hb_ret,
            lc.hb_pro
        );
    }
    eprintln!("[eval_batch_api] done -> {out_path}");
}
