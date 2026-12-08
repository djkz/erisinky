//! Pure-CPU exact Inkling 2 BPE tokenizer for QLoRA datasets (zero GPU usage, zero external crates!).
//!
//! Input record format (`.rec`): records separated by `\x1e`, fields separated by `\x1f`:
//!   `task \x1f prefix_base \x1f suffix_lora \x1f target`
//! Output JSONL line:
//!   `{"input_ids":[...],"labels":[...],"lora_start":N,"task":"..."}`

use inkling::gguf::Gguf;
use inkling::tokenizer::Tokenizer;
use std::fs::File;
use std::io::{BufWriter, Read, Write};

fn main() {
    let mut args = std::env::args().skip(1);
    let mut model = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf".to_string();
    let mut in_path = String::new();
    let mut out_path = String::new();
    let mut max_len: usize = 3840;

    while let Some(a) = args.next() {
        let mut v = || args.next().expect("flag value");
        match a.as_str() {
            "-m" | "--model" => model = v(),
            "--in" => in_path = v(),
            "--out" => out_path = v(),
            "--max-len" => max_len = v().parse().expect("max-len"),
            other => panic!("unknown arg: {other}"),
        }
    }
    assert!(!in_path.is_empty() && !out_path.is_empty(), "Pass --in and --out");

    let g = Gguf::open(&model).expect("open gguf");
    let tk = Tokenizer::load(&g);

    let mut raw = String::new();
    File::open(&in_path).expect("open in").read_to_string(&mut raw).expect("read");
    let mut writer = BufWriter::new(File::create(&out_path).expect("create out"));

    let mut kept = 0usize;
    let mut dropped = 0usize;
    let mut sum_len = 0usize;
    let mut max_seen = 0usize;
    let mut sum_sup = 0usize;

    for rec in raw.split('\x1e') {
        if rec.is_empty() {
            continue;
        }
        let mut parts = rec.splitn(4, '\x1f');
        let task = parts.next().expect("task");
        let prefix_base = parts.next().expect("prefix_base");
        let suffix_lora = parts.next().expect("suffix_lora");
        let target = parts.next().expect("target");

        let mut ids: Vec<u32> = Vec::new();
        let lora_start = if !prefix_base.is_empty() {
            let p = tk.encode(prefix_base, true);
            ids.extend_from_slice(&p);
            p.len()
        } else {
            0
        };
        let s = tk.encode(suffix_lora, true);
        ids.extend_from_slice(&s);
        let prompt_len = ids.len();

        let t = tk.encode(target, true);
        if t.is_empty() {
            dropped += 1;
            continue;
        }
        ids.extend_from_slice(&t);
        if ids.len() > max_len {
            dropped += 1;
            continue;
        }

        write!(writer, "{{\"input_ids\":[").unwrap();
        for (i, &id) in ids.iter().enumerate() {
            if i > 0 { write!(writer, ",").unwrap(); }
            write!(writer, "{id}").unwrap();
        }
        write!(writer, "],\"labels\":[").unwrap();
        for i in 0..prompt_len {
            if i > 0 { write!(writer, ",").unwrap(); }
            write!(writer, "-100").unwrap();
        }
        for (j, &id) in t.iter().enumerate() {
            if prompt_len > 0 || j > 0 { write!(writer, ",").unwrap(); }
            write!(writer, "{id}").unwrap();
        }
        writeln!(writer, "],\"lora_start\":{lora_start},\"task\":\"{task}\"}}").unwrap();

        kept += 1;
        sum_len += ids.len();
        sum_sup += t.len();
        if ids.len() > max_seen {
            max_seen = ids.len();
        }
    }
    writer.flush().expect("flush");
    let avg_len = if kept > 0 { sum_len as f64 / kept as f64 } else { 0.0 };
    let avg_sup = if kept > 0 { sum_sup as f64 / kept as f64 } else { 0.0 };
    eprintln!(
        "[tokenize_qlora] {} -> {} | kept={} dropped={} | avg_len={:.0} max_len={} avg_sup={:.0}",
        in_path, out_path, kept, dropped, avg_len, max_seen, avg_sup
    );
}
