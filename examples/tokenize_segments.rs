//! Pure-CPU exact Inkling 2 BPE tokenizer for multi-turn `segments` JSONL datasets
//! (zero GPU usage, zero external crates!).
//!
//! Input JSONL line: `{"id": "...", "mode": "...", "segments": [{"role": "...", "train": bool, "text": "..."}, ...]}`
//! Output JSONL line: `{"input_ids":[...],"labels":[...],"lora_start":0,"task":"<id>"}`
//!
//! Strict invariants enforced on EVERY row:
//!   - `train: false` segments -> `labels = -100`
//!   - `train: true` segments (including `<|content_thinking|>` `200008`!) -> exact token IDs (UNMASKED!)
//!   - `input_ids[-2:] == [200010, 200006]` (`<|end_message|><|content_model_end_sampling|>`)
//!   - `labels[-2:] == [200010, 200006]`
//!   - Every row has at least one supervised `<|content_thinking|>` (`200008`) token!

use inkling::gguf::Gguf;
use inkling::tokenizer::Tokenizer;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};

fn parse_json_str(s: &str, mut i: usize) -> Option<(String, usize)> {
    let bytes = s.as_bytes();
    if bytes.get(i) != Some(&b'"') {
        return None;
    }
    i += 1;
    let mut out = String::new();
    while i < bytes.len() {
        let ch = s[i..].chars().next()?;
        i += ch.len_utf8();
        match ch {
            '"' => return Some((out, i)),
            '\\' => {
                let esc = s[i..].chars().next()?;
                i += esc.len_utf8();
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'b' => out.push('\x08'),
                    'f' => out.push('\x0c'),
                    'u' => {
                        let hex = s.get(i..i + 4)?;
                        i += 4;
                        let code = u16::from_str_radix(hex, 16).ok()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // Surrogate pair
                            if s.get(i..i + 2) != Some("\\u") {
                                return None;
                            }
                            i += 2;
                            let hex2 = s.get(i..i + 4)?;
                            i += 4;
                            let low = u16::from_str_radix(hex2, 16).ok()?;
                            let cp = 0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            out.push(char::from_u32(cp)?);
                        } else {
                            out.push(char::from_u32(code as u32)?);
                        }
                    }
                    other => out.push(other),
                }
            }
            other => out.push(other),
        }
    }
    None
}

fn extract_row(line: &str) -> (String, Vec<(bool, String)>) {
    // Extract top-level `"id":"..."` and `"segments":[{...}, ...]`
    let id = if let Some(pos) = line.find("\"id\":") {
        let rest = &line[pos + 5..];
        let trimmed = rest.trim_start();
        parse_json_str(trimmed, 0).map(|(v, _)| v).unwrap_or_else(|| "row".into())
    } else {
        "row".into()
    };

    let seg_start = line.find("\"segments\":").expect("missing segments field");
    let rest = &line[seg_start + "\"segments\":".len()..];
    let arr_start = rest.find('[').expect("missing segments [");
    let s = &rest[arr_start + 1..];

    let mut segs: Vec<(bool, String)> = Vec::new();
    let mut i = 0usize;
    let bytes = s.as_bytes();
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b']' {
            break;
        }
        if bytes[i] == b',' {
            i += 1;
            continue;
        }
        if bytes[i] != b'{' {
            panic!("unexpected char in segments at {i}: {:?}", &s[i..s.len().min(i + 20)]);
        }
        i += 1;
        let mut train_flag: Option<bool> = None;
        let mut text_val: Option<String> = None;
        while i < bytes.len() {
            while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'}' {
                i += 1;
                break;
            }
            let (key, next_i) = parse_json_str(s, i).expect("seg key");
            i = next_i;
            while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b':') {
                i += 1;
            }
            match key.as_str() {
                "train" => {
                    if s[i..].starts_with("true") {
                        train_flag = Some(true);
                        i += 4;
                    } else if s[i..].starts_with("false") {
                        train_flag = Some(false);
                        i += 5;
                    } else {
                        panic!("bad train bool at {i}");
                    }
                }
                "text" => {
                    let (val, ni) = parse_json_str(s, i).expect("seg text");
                    text_val = Some(val);
                    i = ni;
                }
                _ => {
                    // Skip string value (e.g., "role")
                    let (_, ni) = parse_json_str(s, i).expect("seg other str");
                    i = ni;
                }
            }
        }
        segs.push((train_flag.expect("missing train"), text_val.expect("missing text")));
    }
    (id, segs)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut model = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf".to_string();
    let mut in_path = String::new();
    let mut out_path = String::new();
    let mut max_len: usize = 8192;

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

    let reader = BufReader::new(File::open(&in_path).expect("open in"));
    let mut writer = BufWriter::new(File::create(&out_path).expect("create out"));

    let mut kept = 0usize;
    let mut dropped_len = 0usize;
    let mut lens: Vec<usize> = Vec::new();
    let mut sups: Vec<usize> = Vec::new();

    for line_res in reader.lines() {
        let line = line_res.expect("read line");
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (id, segs) = extract_row(trimmed);
        let mut ids: Vec<u32> = Vec::new();
        let mut labels: Vec<i64> = Vec::new();
        let mut sup_count = 0usize;
        let mut has_unmasked_think = false;

        for (train, text) in segs {
            let toks = tk.encode(&text, true);
            for &t in &toks {
                ids.push(t);
                if train {
                    labels.push(t as i64);
                    sup_count += 1;
                    if t == 200008 {
                        has_unmasked_think = true;
                    }
                } else {
                    labels.push(-100);
                }
            }
        }
        assert!(
            ids.len() >= 2 && ids[ids.len() - 2] == 200010 && ids[ids.len() - 1] == 200006,
            "row `{id}` EOS mismatch: tail={:?}",
            &ids[ids.len().saturating_sub(4)..]
        );
        assert!(
            labels[labels.len() - 2] == 200010 && labels[labels.len() - 1] == 200006,
            "row `{id}` EOS label mismatch"
        );
        assert!(has_unmasked_think, "row `{id}` missing unmasked <|content_thinking|> (200008)");

        if ids.len() > max_len {
            dropped_len += 1;
            eprintln!("[tokenize_segments] DROP >max_len ({} > {max_len}): {id}", ids.len());
            continue;
        }

        write!(writer, "{{\"input_ids\":[").unwrap();
        for (i, &t) in ids.iter().enumerate() {
            if i > 0 { write!(writer, ",").unwrap(); }
            write!(writer, "{t}").unwrap();
        }
        write!(writer, "],\"labels\":[").unwrap();
        for (i, &l) in labels.iter().enumerate() {
            if i > 0 { write!(writer, ",").unwrap(); }
            write!(writer, "{l}").unwrap();
        }
        writeln!(writer, "],\"lora_start\":0,\"task\":\"{}\"}}", id.replace('"', "")).unwrap();

        kept += 1;
        lens.push(ids.len());
        sups.push(sup_count);
    }
    writer.flush().expect("flush");
    lens.sort_unstable();
    sups.sort_unstable();
    let p50 = lens.get(lens.len() / 2).copied().unwrap_or(0);
    let p95 = lens.get((lens.len() * 95) / 100).copied().unwrap_or(0);
    let max_seen = lens.last().copied().unwrap_or(0);
    let avg_len = if kept > 0 { lens.iter().sum::<usize>() as f64 / kept as f64 } else { 0.0 };
    let avg_sup = if kept > 0 { sups.iter().sum::<usize>() as f64 / kept as f64 } else { 0.0 };
    eprintln!(
        "[tokenize_segments] {} -> {} | kept={} dropped_len={} | avg_len={:.0} p50={} p95={} max_len={} | avg_sup={:.0}",
        in_path, out_path, kept, dropped_len, avg_len, p50, p95, max_seen, avg_sup
    );
}
