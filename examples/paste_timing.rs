//! Probe: does a `.zrk` paste get slower the deeper it lands? Loads the model (GPU): run by hand, never in tests.
//!
//! ERISINKY_PASTE_TIMING=1 cargo run --release --example paste_timing -- [--at 0,16384,32768,65536,98304]
//!     [--slab short_term_7d_p1] [--bank DIR] [--zrk DIR] [--ctx 131072] [--policy P] [--model PATH] [--dspark PATH]
//!     [--check]
//!
//! `--check` only tokenizes the bank (no model load, no GPU) and lists each slab's block file and whether it exists.
//!
//! One context, mounted as the inkarus kernel mounts a text (`<|message_system|><|content_text|>` prefilled, the body
//! through `prefill_cached(body, 1)`, `<|end_message|>` prefilled), after a short system message. For each position
//! in `--at`, other slabs of the bank are mounted as filler (kept) until the next one would pass it, then the probe
//! slab is mounted (`probe`), the context is restored to before it, mounted again (`again`, now an in-memory hit)
//! and restored again. The next filler evicts it, so every `probe` row is a disk hit, as in an `ink` session.
//!
//! Every slab must already be in `--zrk` (`<hash>_s<n_slot>_l1.zrk`): a slab that is not is skipped as filler and
//! stops the run as the probe, so nothing is ever packed or written into the cache.
//!
//! stdout: one row per mount. `snap` is the mark the kernel takes first, `head`/`tail` the framing prefills,
//! `paste` the `prefill_cached` call, `kv_cap` the full-attention K/V capacity after it (positions), `rss` the
//! process's resident MB. With ERISINKY_PASTE_TIMING=1 the engine's step lines go to stderr in order: run with `2>&1`.
//!
//! stderr also has a `check` line per mount: the greedy token and a hash of the logits after the body and after the
//! tail. Compare them across two builds (`grep check`): a paste that lands other bytes changes them.

use inkling::api::{Inkling, LoadCfg, ZRK_CACHE_BYTES};
use inkling::engine::{LOOP_END, LOOP_START, N_PHYS};
use inkling::gguf::Gguf;
use inkling::kv_share::ZeroRopeKvCache;
use inkling::tokenizer::Tokenizer;
use std::path::{Path, PathBuf};
use std::time::Instant;

const ZRK: &str = "/Users/tima/.inkarus/zrk/TML-d24-varloop-research-Q8_HYBRID-19666372288-1796359616810234859";
const BANK: &str = "/Users/tima/.inkarus/banks/agy/v1";

fn arg(name: &str, dflt: &str) -> String {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned()).unwrap_or_else(|| dflt.to_string())
}

fn rss_mb() -> u64 {
    let out = std::process::Command::new("ps").args(["-o", "rss=", "-p", &std::process::id().to_string()]).output();
    out.ok().and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().ok()).map_or(0, |kb| kb >> 10)
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

struct Slab {
    id: String,
    body: Vec<u32>,
    file: PathBuf,
}

fn main() {
    let at: Vec<usize> = arg("--at", "0,16384,32768,65536,98304").split(',').map(|s| s.trim().parse().unwrap()).collect();
    let probe_id = arg("--slab", "short_term_7d_p1");
    let bank = PathBuf::from(arg("--bank", BANK));
    let zrk = PathBuf::from(arg("--zrk", ZRK));
    let cfg = LoadCfg {
        model: arg("--model", "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf"),
        dspark: Some(arg("--dspark", "/Users/tima/erisinky/models/varloop-mtp.safetensors")),
        ctx: arg("--ctx", "131072").parse().unwrap(),
        policy: arg("--policy", "4L+ws5p+dspark+loopcd:0.25+dyn_think"),
    };
    // The bank's slabs, tokenized as a mount feeds them (`Model::encode_text`: special parsing off; the tokenizer
    // alone, from the GGUF's metadata), each with the block file its body keys to (the last token is fed live, so
    // it is not in the key). `Inkling::load` makes 5 passes' slots.
    let n_slot = N_PHYS + 4 * (LOOP_END - LOOP_START);
    let tk = Tokenizer::load(&Gguf::open(&cfg.model).expect("gguf"));
    let mut files: Vec<PathBuf> = std::fs::read_dir(bank.join("slabs"))
        .expect("bank slabs dir")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "txt"))
        .collect();
    files.sort();
    let slab = |p: &Path| {
        let text = std::fs::read_to_string(p).unwrap();
        let body = tk.encode(&text, false);
        let hash = ZeroRopeKvCache::hash_toks(&body[..body.len() - 1]);
        let file = zrk.join(format!("{hash:016x}_s{n_slot}_l1.zrk"));
        Slab { id: p.file_stem().unwrap().to_string_lossy().into_owned(), body, file }
    };
    let slabs: Vec<Slab> = files.iter().map(|p| slab(p)).collect();
    for s in &slabs {
        let cached = if s.file.exists() { "cached" } else { "NOT CACHED: not used" };
        eprintln!("[paste_timing] {:<32} {:>6} tok  {}  {cached}", s.id, s.body.len(), s.file.display());
    }
    // `--check`: the table above only, no model load.
    if std::env::args().any(|a| a == "--check") {
        return;
    }
    let probe = slabs.iter().find(|s| s.id == probe_id).unwrap_or_else(|| panic!("no slab {probe_id} in {}", bank.display()));
    assert!(probe.file.exists(), "probe slab {probe_id} is not cached ({}): it would be packed; stopping", probe.file.display());
    let mut fillers = slabs.iter().filter(|s| s.id != probe_id && s.file.exists()).peekable();

    let t = Instant::now();
    let (mut ink, info) = Inkling::load(&cfg).expect("load");
    eprintln!("[paste_timing] loaded in {:.1}s, policy {} (ignored: {:?})", t.elapsed().as_secs_f64(), cfg.policy, info.ignored);
    assert_eq!(ink.eng.n_slot, n_slot);
    ink.set_kv_cache(ZeroRopeKvCache::with_disk_dir(ZRK_CACHE_BYTES, &zrk));

    let sp = |lit: &str| ink.special(lit).unwrap_or_else(|| panic!("no special {lit}"));
    let (sys, txt, end) = (sp("<|message_system|>"), sp("<|content_text|>"), sp("<|end_message|>"));
    let mut system = vec![sys, txt];
    system.extend(ink.encode("You are a helpful assistant.", false));
    system.push(end);
    ink.prefill(&system).unwrap();

    println!("kind     slab                              pos     len  pasted   snap   head    paste   tail    total  kv_cap    rss");
    // A mount as `Kernel::mount_run` does it: mark, head, body through the cache, tail.
    let mount = |ink: &mut Inkling, kind: &str, s: &Slab| -> inkling::api::Snapshot {
        let pos = ink.fed();
        let t0 = Instant::now();
        let mark = ink.snapshot();
        let snap = ms(t0);
        let t = Instant::now();
        ink.prefill(&[sys, txt]).unwrap();
        let head = ms(t);
        let t = Instant::now();
        let p = ink.prefill_cached(&s.body, 1).unwrap();
        let paste = ms(t);
        let t = Instant::now();
        let after = ink.prefill(&[end]).unwrap();
        let tail = ms(t);
        // What the pasted K/V computes: the logits at the body's last token and after the tail. Equal across builds
        // (and between `probe` and `again` at one position) when the paste puts the same bytes in the same places.
        let h = |l: &[f32]| ZeroRopeKvCache::hash_bytes(&l.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect::<Vec<u8>>());
        eprintln!(
            "[paste_timing] check {kind} {} pos={pos} greedy={} logits={:016x} tail_greedy={} tail_logits={:016x}",
            s.id,
            p.fed.greedy,
            h(&p.fed.logits),
            after.greedy,
            h(&after.logits)
        );
        println!(
            "{kind:<8} {:<32} {pos:>6} {:>7} {:>7} {snap:>6.0} {head:>6.0} {paste:>8.0} {tail:>6.0} {:>8.0} {:>7} {:>6}",
            s.id,
            s.body.len(),
            p.pasted,
            ms(t0),
            ink.eng.kv_capacity(),
            rss_mb()
        );
        assert!(p.packed == 0, "{} was packed, not pasted: the cache key does not match; stopping", s.id);
        mark
    };

    for &target in &at {
        // Filler up to the target: stop before a slab that would pass it (plus the probe's own length).
        loop {
            let Some(&f) = fillers.peek() else { break };
            if ink.fed() + f.body.len() + 3 > target {
                break;
            }
            fillers.next();
            mount(&mut ink, "fill", f);
        }
        if ink.fed() + probe.body.len() + 64 + 3 > ink.max_ctx() {
            eprintln!("[paste_timing] no room for the probe at {}: stopping", ink.fed());
            break;
        }
        let mark = mount(&mut ink, "probe", probe);
        ink.restore(&mark).unwrap();
        let mark = mount(&mut ink, "again", probe);
        ink.restore(&mark).unwrap();
    }
}
