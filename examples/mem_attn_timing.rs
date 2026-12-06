//! Timing of the attention-routed memory calls on a real bank: `bank_keys`, `score_last` (GPU against the CPU path)
//! and `paste_ranges`. Loads the model (GPU): run by hand, never in tests.
//!
//! cargo run --release --example mem_attn_timing -- [--zrk DIR] [--pins agy] [--bank DIR] [--ctx 65536]
//!     [--policy P] [--model PATH] [--dspark PATH] [--budget 8192] [--check-episodes]
//!
//! `--check-episodes` loads only the tokenizer (no model, no GPU) and checks what the `memory-attn` plugin assumes of
//! every slab: the block's tokens are the slab text's tokens less the last, and the token offset of each episode
//! (`=== <id> (20..` line) equals the sum of the token counts of the text pieces before it (the plugin counts pieces
//! with the session's tokenizer; it never sees tokens).
//!
//! Otherwise, per probe question: the question is read in a fresh context after a system message, its content tokens
//! with the query capture on (`capture_next`), then scored (`score_last_both`: GPU then CPU, each timed; the first GPU
//! call includes compiling the kernels and making the key buffers). Then the best pages, merged into ranges, up to
//! `--budget` tokens are pasted (`paste_ranges`), timed, and `<|end_message|>` fed live after them. `paste_ranges` mounts
//! by its plan of copies from the mapped files; `ERISINKY_PASTE_HOST=1` times the old row-by-row paste instead, and
//! `ERISINKY_PASTE_TIMING=1` splits each plan mount's time (`examples/mount_check.rs` checks the two paths agree).

use inkling::api::{bank_keys, BlockRef, Inkling, LoadCfg, BANK_PAGE};
use inkling::gguf::Gguf;
use inkling::tokenizer::Tokenizer;
use std::path::PathBuf;
use std::time::Instant;

const ZRK: &str = "/Users/tima/.inkarus/zrk/TML-d24-varloop-research-Q8_HYBRID-19666372288-1796359616810234859";
const BANK: &str = "/Users/tima/.inkarus/banks/agy/v1";

const QUESTIONS: [&str; 8] = [
    "is it possible to have 10M token memory and what is the technique to achieve that",
    "tell me about our memory system changes",
    "what was the mvcc-lsm-compaction result and why did it fail",
    "what is scratch sprawl",
    "why was the graphics chip only a quarter busy during the run",
    "how many throwaway python scripts did the builder write in tmp",
    "did the extra loop after pasting files flip any hidden tests",
    "what did we conclude about running the next layer ahead of the current one",
];

fn arg(name: &str, dflt: &str) -> String {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned()).unwrap_or_else(|| dflt.to_string())
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn rss_mb() -> u64 {
    let out = std::process::Command::new("ps").args(["-o", "rss=", "-p", &std::process::id().to_string()]).output();
    out.ok().and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().ok()).map_or(0, |kb| kb >> 10)
}

/// Slab ids in index order (`index.json`'s `"id": "..."` fields).
fn slab_ids(bank: &std::path::Path) -> Vec<String> {
    let index = std::fs::read_to_string(bank.join("index.json")).expect("index.json");
    index
        .match_indices("\"id\": \"")
        .map(|(i, m)| {
            let s = &index[i + m.len()..];
            s[..s.find('"').unwrap()].to_string()
        })
        .collect()
}

/// Byte offsets of the episode header lines (`=== <id> (20..`) of a slab text.
fn episode_starts(text: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut at = 0;
    for line in text.split_inclusive('\n') {
        let mut w = line.split(' ');
        if w.next() == Some("===") && w.next().is_some() && w.next().is_some_and(|t| t.starts_with("(20")) {
            out.push(at);
        }
        at += line.len();
    }
    out
}

fn main() {
    let zrk = PathBuf::from(arg("--zrk", ZRK));
    let pins = arg("--pins", "agy");
    let bank = PathBuf::from(arg("--bank", BANK));
    let model = arg("--model", "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf");
    let budget: usize = arg("--budget", "8192").parse().unwrap();

    // ------------------------------------------------------------------ bank_keys
    let hashes: Vec<String> = std::fs::read_to_string(zrk.join(format!("{pins}.pins")))
        .expect("pins file")
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    let paths: Vec<PathBuf> = hashes.iter().map(|h| zrk.join(format!("{h}_s72_l1.zrk"))).collect();
    let t = Instant::now();
    let keys = bank_keys(&paths).expect("bank_keys");
    let open_ms = ms(t);
    let lens = keys.block_lens();
    println!(
        "[bank_keys] {} blocks, {} tokens, {} pages in {open_ms:.1} ms; slot-0 keys {:.0} MB mapped (not copied), rss {} MB",
        keys.len(),
        lens.iter().sum::<usize>(),
        keys.pages(),
        keys.key_bytes() as f64 / 1e6,
        rss_mb()
    );
    let ids = slab_ids(&bank);
    assert_eq!(ids.len(), keys.len(), "index.json slabs vs {pins}.pins blocks");

    // ------------------------------------------------------------------ --check-episodes (tokenizer only)
    if std::env::args().any(|a| a == "--check-episodes") {
        let tk = Tokenizer::load(&Gguf::open(&model).expect("gguf"));
        let mut bad = 0;
        for (i, id) in ids.iter().enumerate() {
            let text = std::fs::read_to_string(bank.join(format!("slabs/{id}.txt"))).expect("slab text");
            let body = tk.encode(&text, false);
            let blk = keys.tokens(BlockRef(i)).unwrap();
            let same_block = body.len() == blk.len() + 1 && body[..blk.len()] == *blk;
            // Token offsets by tokens: the token holding each header's first byte.
            let mut offs = vec![0usize];
            let mut nbytes = 0;
            for &t in &body {
                nbytes += tk.decode_bytes(t).len();
                offs.push(nbytes);
            }
            let starts = episode_starts(&text);
            let by_tokens: Vec<usize> = starts.iter().map(|&b| offs.partition_point(|&o| o <= b) - 1).collect();
            // Token offsets by counting pieces, as the plugin does.
            let mut by_count = Vec::new();
            let mut acc = 0;
            let mut prev = 0;
            for &b in &starts {
                acc += tk.encode(&text[prev..b], false).len();
                by_count.push(acc);
                prev = b;
            }
            let total = acc + tk.encode(&text[prev..], false).len();
            let off: Vec<(usize, usize)> =
                by_tokens.iter().zip(&by_count).filter(|(a, b)| a != b).map(|(a, b)| (*a, *b)).collect();
            let ok = same_block && off.is_empty() && total == body.len();
            bad += !ok as usize;
            println!(
                "[episodes] {id:<34} {:>3} episodes, {:>6} tokens, block {}, piece counts {} (total {total} vs {}){}",
                starts.len(),
                body.len(),
                if same_block { "= text less its last token" } else { "DIFFERS from the text" },
                if off.is_empty() { "match".to_string() } else { format!("{} OFF", off.len()) },
                body.len(),
                if off.is_empty() { String::new() } else { format!(" first (tokens, counted) {:?}", &off[..off.len().min(3)]) }
            );
        }
        println!("[episodes] {} of {} slabs differ", bad, ids.len());
        return;
    }

    // ------------------------------------------------------------------ model
    let cfg = LoadCfg {
        model,
        dspark: Some(arg("--dspark", "/Users/tima/erisinky/models/varloop-mtp.safetensors")),
        ctx: arg("--ctx", "65536").parse().unwrap(),
        policy: arg("--policy", "4L+ws5p+dspark+loopcd:0.25+dyn_think"),
    };
    let t = Instant::now();
    let (mut ink, _) = Inkling::load(&cfg).expect("load");
    println!("[load] {:.1} s, rss {} MB", t.elapsed().as_secs_f64(), rss_mb());
    let sp = |ink: &Inkling, lit: &str| ink.special(lit).unwrap_or_else(|| panic!("no special {lit}"));
    let (msys, muser, ctext, endm) =
        (sp(&ink, "<|message_system|>"), sp(&ink, "<|message_user|>"), sp(&ink, "<|content_text|>"), sp(&ink, "<|end_message|>"));
    let mut system = vec![msys, ctext];
    system.extend(ink.encode("Thinking effort level: 0", false));
    system.push(endm);
    ink.prefill(&system).unwrap();
    let base = ink.snapshot();

    println!("q  toks  gpu_ms   cpu_ms  max_rel_diff  top10_same  paste_tok paste_ms  end_ms  rss_mb  top pages (slab:page)");
    for (qi, q) in QUESTIONS.iter().enumerate() {
        ink.restore(&base).unwrap();
        ink.prefill(&[muser, ctext]).unwrap();
        let content = ink.encode(q, false);
        ink.capture_next(content.len()).unwrap();
        ink.prefill(&content).unwrap();
        let (gpu, gpu_ms, cpu, cpu_ms) = ink.score_last_both(content.len(), &keys).expect("score");
        let rel = gpu
            .iter()
            .zip(&cpu)
            .map(|(g, c)| ((g - c).abs() / c.abs().max(1e-3)) as f64)
            .fold(0f64, f64::max);
        let order = |v: &[f32]| {
            let mut o: Vec<usize> = (0..v.len()).collect();
            o.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
            o
        };
        let (og, oc) = (order(&gpu), order(&cpu));
        let same = og[..10].iter().filter(|p| oc[..10].contains(p)).count();
        // The page's block and page within it.
        let where_ = |p: usize| {
            let b = (0..keys.len()).rev().find(|&b| keys.page0(BlockRef(b)) <= p).unwrap();
            (b, p - keys.page0(BlockRef(b)))
        };
        let top: Vec<String> = og[..5].iter().map(|&p| where_(p)).map(|(b, lp)| format!("{}:{lp}", ids[b].replace("topic_", ""))).collect();

        // Best pages up to the budget, merged into ranges in bank order, then pasted after the question.
        let mut picked: Vec<(usize, usize)> = Vec::new();
        let mut used = 0;
        for &p in &og {
            let (b, lp) = where_(p);
            let (a, e) = (lp * BANK_PAGE, ((lp + 1) * BANK_PAGE).min(lens[b]));
            if used + (e - a) > budget {
                break;
            }
            used += e - a;
            picked.push((b, lp));
        }
        picked.sort_unstable();
        let mut ranges: Vec<(BlockRef, std::ops::Range<usize>)> = Vec::new();
        for (b, lp) in picked {
            let (a, e) = (lp * BANK_PAGE, ((lp + 1) * BANK_PAGE).min(lens[b]));
            match ranges.last_mut() {
                Some((rb, r)) if rb.0 == b && r.end == a => r.end = e,
                _ => ranges.push((BlockRef(b), a..e)),
            }
        }
        ink.restore(&base).unwrap();
        ink.prefill(&[msys, ctext]).unwrap();
        let pasted = ink.paste_ranges(&keys, &ranges).expect("paste_ranges");
        let t = Instant::now();
        ink.prefill(&[endm]).unwrap();
        let end_ms = ms(t);
        println!(
            "{qi}  {:>4}  {gpu_ms:>6.1}  {cpu_ms:>7.1}  {rel:>12.2e}  {same:>10}  {:>9} {:>8.1}  {end_ms:>6.1}  {:>6}  {}",
            content.len(),
            pasted.toks.len(),
            pasted.ms,
            rss_mb(),
            top.join(" ")
        );
    }
    println!(
        "[ram] slot-0 keys {:.0} MB mapped from the .zrk files, {:.0} MB copied into resident GPU buffers (0: every block was a no-copy buffer)",
        keys.key_bytes() as f64 / 1e6,
        keys.resident_bytes() as f64 / 1e6
    );
}
