//! A/B check of `paste_ranges`' two paths on a real bank. Loads the model (GPU): run by hand, never in tests.
//!
//! cargo run --release --example mount_check -- [--zrk DIR] [--pins agy] [--ctx 65536] [--policy P]
//!     [--model PATH] [--dspark PATH] [--budget 8192] [--q 0,1,2]
//!
//! Per probe question: its best pages up to `--budget` tokens, merged into ranges (as `mem_attn_timing` picks them),
//! are mounted twice, each time in a fresh context from the same snapshot (after a system message and
//! `<|message_system|><|content_text|>`): by the mount's plan (`paste_ranges_by(.., false)`), then row by row
//! (`.., true`, the old paste).
//! Before each, the full-attention rows to be compared are filled with a sentinel (a restore leaves them as they were).
//! Right after each mount, compared by position (a difference names the position and the slots, by index among their
//! kind):
//! - full-attention K/V of every slot over the pasted positions;
//! - the ring's rows of every sliding-window slot over the last positions it keeps;
//! - the conv state;
//! - DSpark's context K/V over the pasted positions.
//!
//! Then `<|end_message|>`, the question as a user message, `<|end_message|>` are fed live and the greedy token and a
//! hash of the logits compared. Prints both paths' times (skewed by the order: the second mount finds the pages the
//! first read; time each path in its own process with `mem_attn_timing`). With `ERISINKY_PASTE_TIMING=1` each plan
//! mount also prints its `[paste-timing] mount` line.

use inkling::api::{bank_keys, BankKeys, BlockRef, Inkling, LoadCfg, BANK_PAGE};
use inkling::engine::{Engine, HD, NKV};
use objc2_metal::MTLBuffer;
use std::ops::Range;
use std::path::PathBuf;

const ZRK: &str = "/Users/tima/.inkarus/zrk/TML-d24-varloop-research-Q8_HYBRID-19666372288-1796359616810234859";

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

fn fnv(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h = (*h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
}

/// Per position of `pos`, per slot of one kind (sliding-window when `swa`), in slot order: a hash of its K and V rows,
/// each group, read at `pos % cap`.
fn row_hashes(eng: &Engine, swa: bool, pos: Range<usize>) -> Vec<Vec<u64>> {
    let buf = if swa { eng.kv_swa.borrow() } else { eng.kv_full.borrow() };
    let src = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const u8, buf.length()) };
    let slots: Vec<usize> = (0..eng.n_slot).filter(|&s| eng.slot_kind[s].0 == swa).collect();
    pos.map(|p| {
        slots
            .iter()
            .map(|&s| {
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                let (kb, vb, cap) = eng.kv_slot(s);
                for base in [kb as usize, vb as usize] {
                    for g in 0..NKV {
                        let o = (base + (g * cap as usize + p % cap as usize) * HD) * 2;
                        fnv(&mut h, &src[o..o + HD * 2]);
                    }
                }
                h
            })
            .collect()
    })
    .collect()
}

/// Make room for `p0..end` and fill those full-attention rows of every slot with a sentinel, so a mount that writes
/// nothing there cannot pass on what an earlier mount left (a restore does not touch full-attention rows past it).
fn poison_full(eng: &Engine, p0: usize, end: usize) {
    eng.reserve(end + 64, true);
    let buf = eng.kv_full.borrow();
    let dst = buf.contents().as_ptr() as *mut u8;
    for s in (0..eng.n_slot).filter(|&s| !eng.slot_kind[s].0) {
        let (kb, vb, cap) = eng.kv_slot(s);
        for base in [kb as usize, vb as usize] {
            for g in 0..NKV {
                let o = (base + (g * cap as usize + p0) * HD) * 2;
                unsafe { std::ptr::write_bytes(dst.add(o), 0xa5, (end - p0) * HD * 2) };
            }
        }
    }
}

/// What a mount left, by position.
struct State {
    full: Vec<Vec<u64>>,
    /// The ring's positions `ring0..end`.
    ring: Vec<Vec<u64>>,
    ring0: usize,
    cs: u64,
    ds: Vec<u64>,
    ds0: usize,
}

fn state(ink: &Inkling, p0: usize, end: usize) -> State {
    let eng = &ink.eng;
    let ring0 = end.saturating_sub(eng.swa_cap.get());
    let mut cs = 0xcbf2_9ce4_8422_2325u64;
    fnv(&mut cs, unsafe { std::slice::from_raw_parts(eng.cs.contents().as_ptr() as *const u8, eng.cs.length()) });
    let ds = ink.dspark_ctx_hashes(p0..end);
    State { full: row_hashes(eng, false, p0..end), ring: row_hashes(eng, true, ring0..end), ring0, cs, ds0: end - ds.len(), ds }
}

/// The first position at which two by-position hash lists over the same end differ, on their common suffix.
fn first_diff<T: PartialEq>(a: &[T], a0: usize, b: &[T], b0: usize) -> Option<usize> {
    let from = a0.max(b0);
    (from..a0 + a.len()).find(|&p| a[p - a0] != b[p - b0])
}

/// `@<position>` and the slots (index among their kind) that differ there, or `same`.
fn where_diff(a: &[Vec<u64>], a0: usize, b: &[Vec<u64>], b0: usize) -> String {
    match first_diff(a, a0, b, b0) {
        None => "same".to_string(),
        Some(p) => {
            let slots: Vec<usize> = (0..a[p - a0].len()).filter(|&i| a[p - a0][i] != b[p - b0][i]).collect();
            format!("@{p}:slots{slots:?}")
        }
    }
}

/// The best pages of `scores` up to `budget` tokens, merged into ranges in bank order.
fn pick(keys: &BankKeys, scores: &[f32], budget: usize) -> Vec<(BlockRef, Range<usize>)> {
    let lens = keys.block_lens();
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let where_ = |p: usize| {
        let b = (0..keys.len()).rev().find(|&b| keys.page0(BlockRef(b)) <= p).unwrap();
        (b, p - keys.page0(BlockRef(b)))
    };
    let mut picked: Vec<(usize, usize)> = Vec::new();
    let mut used = 0;
    for &p in &order {
        let (b, lp) = where_(p);
        let (a, e) = (lp * BANK_PAGE, ((lp + 1) * BANK_PAGE).min(lens[b]));
        if used + (e - a) > budget {
            break;
        }
        used += e - a;
        picked.push((b, lp));
    }
    picked.sort_unstable();
    let mut ranges: Vec<(BlockRef, Range<usize>)> = Vec::new();
    for (b, lp) in picked {
        let (a, e) = (lp * BANK_PAGE, ((lp + 1) * BANK_PAGE).min(lens[b]));
        match ranges.last_mut() {
            Some((rb, r)) if rb.0 == b && r.end == a => r.end = e,
            _ => ranges.push((BlockRef(b), a..e)),
        }
    }
    ranges
}

fn main() {
    let zrk = PathBuf::from(arg("--zrk", ZRK));
    let pins = arg("--pins", "agy");
    let budget: usize = arg("--budget", "8192").parse().unwrap();
    let qs: Vec<usize> = arg("--q", "0,1,2,3,4,5,6,7").split(',').map(|q| q.trim().parse().unwrap()).collect();
    let hashes: Vec<String> = std::fs::read_to_string(zrk.join(format!("{pins}.pins")))
        .expect("pins file")
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    let paths: Vec<PathBuf> = hashes.iter().map(|h| zrk.join(format!("{h}_s72_l1.zrk"))).collect();
    let keys = bank_keys(&paths).expect("bank_keys");

    let cfg = LoadCfg {
        model: arg("--model", "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf"),
        dspark: Some(arg("--dspark", "/Users/tima/erisinky/models/varloop-mtp.safetensors")),
        ctx: arg("--ctx", "65536").parse().unwrap(),
        policy: arg("--policy", "4L+ws5p+dspark+loopcd:0.25+dyn_think"),
    };
    let (mut ink, _) = Inkling::load(&cfg).expect("load");
    let sp = |ink: &Inkling, lit: &str| ink.special(lit).unwrap_or_else(|| panic!("no special {lit}"));
    let (msys, muser, ctext, endm) =
        (sp(&ink, "<|message_system|>"), sp(&ink, "<|message_user|>"), sp(&ink, "<|content_text|>"), sp(&ink, "<|end_message|>"));
    let mut system = vec![msys, ctext];
    system.extend(ink.encode("Thinking effort level: 0", false));
    system.push(endm);
    ink.prefill(&system).unwrap();
    let base = ink.snapshot();

    println!("q  ranges  rows   host_ms  plan_ms  full  ring  cs  dspark  greedy  logits");
    let mut bad = 0;
    for qi in qs {
        let content = ink.encode(QUESTIONS[qi], false);
        ink.restore(&base).unwrap();
        ink.prefill(&[muser, ctext]).unwrap();
        ink.capture_next(content.len()).unwrap();
        ink.prefill(&content).unwrap();
        let scores = ink.score_last(content.len(), &keys).expect("score");
        let ranges = pick(&keys, &scores, budget);

        let rows: usize = ranges.iter().map(|(_, r)| r.len()).sum();
        let mut runs = Vec::new();
        // The plan first: anything it fails to write is the poison, or another question's rows, never the old paste's.
        for host in [false, true] {
            ink.restore(&base).unwrap();
            ink.prefill(&[msys, ctext]).unwrap();
            let p0 = ink.fed();
            poison_full(&ink.eng, p0, p0 + rows);
            let pasted = ink.paste_ranges_by(&keys, &ranges, host).expect("paste_ranges");
            let end = p0 + pasted.toks.len();
            let st = state(&ink, p0, end);
            let mut tail = vec![endm, muser, ctext];
            tail.extend_from_slice(&content);
            tail.push(endm);
            let fed = ink.prefill(&tail).unwrap();
            let mut lh = 0xcbf2_9ce4_8422_2325u64;
            for x in &fed.logits {
                fnv(&mut lh, &x.to_bits().to_le_bytes());
            }
            runs.push((p0, st, fed.greedy, lh, fed.logits, pasted.ms, pasted.toks));
        }
        let (b, h) = (&runs[0], &runs[1]);
        let (p0, hs, bs) = (h.0, &h.1, &b.1);
        assert_eq!((h.0, &h.6), (b.0, &b.6), "the two mounts fed different tokens");
        let full = where_diff(&hs.full, p0, &bs.full, p0);
        let ring = where_diff(&hs.ring, hs.ring0, &bs.ring, bs.ring0);
        let ds = first_diff(&hs.ds, hs.ds0, &bs.ds, bs.ds0);
        let cs = hs.cs == bs.cs;
        let max_diff = h.4.iter().zip(&b.4).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let ok = full == "same" && ring == "same" && ds.is_none() && cs && h.2 == b.2 && h.3 == b.3;
        bad += !ok as usize;
        let at = |d: Option<usize>| d.map_or("same".to_string(), |p| format!("@{p}"));
        println!(
            "{qi}  {:>6}  {:>5}  {:>7.1}  {:>7.1}  {:>4}  {:>4}  {:>2}  {:>6}  {:>6}  {}",
            ranges.len(),
            h.6.len(),
            h.5,
            b.5,
            full,
            ring,
            if cs { "ok" } else { "NO" },
            if hs.ds.is_empty() { "none".to_string() } else { at(ds) },
            if h.2 == b.2 { format!("{}", h.2) } else { format!("{}!={}", h.2, b.2) },
            if h.3 == b.3 { "same".to_string() } else { format!("max|d|={max_diff:.3e}") },
        );
    }
    println!("[mount-check] {bad} question(s) differ");
    if bad > 0 {
        std::process::exit(1);
    }
}
