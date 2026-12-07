//! A/B of the single-session `inkling::api` across engine builds. Loads the model (GPU): run by hand, never in tests.
//!
//! cargo run --release --example api_ab -- [--model PATH] [--dspark PATH] [--policy P] [--ctx 16384] [-n 128]
//!
//! It uses only API calls that predate sessions, so the same file builds on an older engine. Run it on both builds and
//! diff the output: one session through prefill, generate, a snapshot, a tool-result-like feed, a restore, the same feed
//! through the paste cache, a splice, and generates after each. Greedy, spec K fixed at 3, so a build repeats itself.
//! Every line is a token list or a count, except the `ms` fields.

use inkling::api::{Inkling, LoadCfg, Sampling};

fn arg(name: &str, dflt: &str) -> String {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned()).unwrap_or_else(|| dflt.to_string())
}

/// Generate up to `n` tokens from the anchor the last feed left (`fed`'s greedy token, or the held one), print them,
/// and return what to continue from: the held token, if any.
fn gen(ink: &mut Inkling, tag: &str, anchor: u32, n: usize) -> Option<u32> {
    let s = Sampling { temp: 0.0, top_p: 1.0, top_k: 0 };
    let eos = ink.eos();
    let g = ink.generate(anchor, n, &s, &mut |t| t != eos).expect("generate");
    println!("{tag}: fed {} end {} pending {:?} next {:?} toks {:?} (ms {:.0})", ink.fed(), g.end_pos, g.pending, g.next, g.toks, g.wall_ms);
    g.pending
}

fn main() {
    let cfg = LoadCfg {
        model: arg("--model", "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf"),
        dspark: Some(arg("--dspark", "/Users/tima/erisinky/models/varloop-mtp.safetensors")),
        ctx: arg("--ctx", "16384").parse().unwrap(),
        policy: arg("--policy", "4L+ws5p+dspark+loopcd:0.25+dyn_think"),
    };
    let n: usize = arg("-n", "128").parse().unwrap();
    let (mut ink, info) = Inkling::load(&cfg).expect("load");
    println!("policy {} loops {} dspark {} applied {:?}", cfg.policy, info.loops, info.dspark, info.applied);
    ink.set_spec_k(3);
    let prompt = ink.encode(
        "<|message_system|><|content_text|>Thinking effort level: 1<|end_message|><|message_user|><|content_text|>\
         Write a Rust function that returns the n-th Fibonacci number iteratively, then explain its complexity.<|end_message|>",
        true,
    );
    let f = ink.prefill(&prompt).expect("prefill");
    println!("prefill: {} tok greedy {}", prompt.len(), f.greedy);
    let held = gen(&mut ink, "gen1", f.greedy, n).expect("a held token");

    // A tool result after the held token, as inkarus appends one.
    let snap = ink.snapshot();
    // Over `MIN_PASTE_TOKS`, so the cache is used.
    let tool = ink.encode(
        "<|end_message|><|message_user|><|content_text|>Now make it overflow-safe: use checked_add, return Option<u64>, \
         and add tests for n = 0, 1, 2, 10, 50, 93 and 94 (the first n whose value no longer fits in a u64). Keep the \
         loop iterative, keep the function name, document the overflow behaviour in a doc comment, and say in one \
         sentence why recursion without memoization would be exponential.<|end_message|>",
        true,
    );
    let mut feed = vec![held];
    feed.extend_from_slice(&tool);
    let f2 = ink.prefill(&feed).expect("prefill");
    println!("feed: {} tok greedy {}", feed.len(), f2.greedy);
    gen(&mut ink, "gen2", f2.greedy, n);

    // Back to the snapshot; the same feed through the paste cache (a miss: packed and stored), then generate again.
    ink.restore(&snap).expect("restore");
    let p = ink.prefill_cached(&feed, 1).expect("prefill_cached");
    println!("cached: pasted {} packed {} stored {} prefilled {} greedy {}", p.pasted, p.packed, p.stored, p.prefilled, p.fed.greedy);
    gen(&mut ink, "gen3", p.fed.greedy, n);

    // Again from the snapshot: now a hit.
    ink.restore(&snap).expect("restore");
    let p = ink.prefill_cached(&feed, 1).expect("prefill_cached");
    println!("cached again: pasted {} packed {} prefilled {} greedy {}", p.pasted, p.packed, p.prefilled, p.fed.greedy);
    let held = gen(&mut ink, "gen4", p.fed.greedy, n);

    // Splice: drop 8 tokens of the prompt's user text, recompute a 32-token seam, keep the rest's K/V moved (so the
    // held token stays the anchor).
    ink.set_splice_seam(32);
    let at = prompt.len() - 12;
    let sp = ink.splice(None, at, 8, &[]).expect("splice");
    println!("splice: moved {} inserted {} seam {} refed {}", sp.moved, sp.inserted, sp.seam, sp.refed);
    let anchor = match (sp.fed, held) {
        (Some(f), _) => f.greedy,
        (None, Some(h)) => h,
        (None, None) => panic!("splice left no anchor"),
    };
    gen(&mut ink, "gen5", anchor, n);
    println!("l17 {:?} loops {}", ink.l17_counts(), ink.loops());
}
