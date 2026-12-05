//! Stacked Turbo + VarLoop (1..5) + Adaptive Early-Exit + Native Tool-Call + Mixed-KV LoRA Evaluator.
//!
//! Combines:
//! - Eris v0.2.0 QuaRot Block-32 Hadamard + 12-step MSE `dnQ4` (`-2.37 GiB` VRAM, ~1.5x moe_down)
//! - Eris v0.2.0 Variance-Preserving Stage-Mass MoE Pruning (`renorm_damp = 50%`) extended to 1..5 passes
//! - Our Variable-Loop `emargin:4:5:2.0` (`4L -> 5L`) and zero-replay `adapt5:<m1>:<m4>` (`1L <-> 4L -> 5L`)
//! - Native Inkling-2-Mini / VarLoop built-in `python_exec` tool calling (`+tool`, incremental KV continuation)
//! - Optional `.ilora` Mixed-Depth KV Tolerance adapter (`--eris <path.ilora>`)

use crate::dspark::{self, DSpark};
use crate::engine::{Engine, ThinkSteerCfg, VerifyMoeOpt, E};
use crate::spec::DualSamDrafter;
use crate::tokenizer::Tokenizer;
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::collections::{HashSet, VecDeque};
use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Ported from `inkling-ikv/src/agent.rs` (`dream_12_budget_rust_routing`, ep_071 -> ep_072):
/// Zero-overhead token-quality & novelty drop-off guard for decoupled sliding think/answer budgets.
struct RepetitionGuard {
    window: VecDeque<u32>,
    cap: usize,
    since_check: usize,
    last_loop: bool,
    phase_toks: usize,
    prev_tok: Option<u32>,
    seen_bigrams: HashSet<(u32, u32)>,
    chunk_toks: usize,
    chunk_novel_bigrams: usize,
    low_novelty_streak: usize,
    med_low_novelty_streak: usize,
    quality_dropped: bool,
}

impl RepetitionGuard {
    fn new() -> Self {
        Self {
            window: VecDeque::with_capacity(192),
            cap: 192,
            since_check: 0,
            last_loop: false,
            phase_toks: 0,
            prev_tok: None,
            seen_bigrams: HashSet::with_capacity(512),
            chunk_toks: 0,
            chunk_novel_bigrams: 0,
            low_novelty_streak: 0,
            med_low_novelty_streak: 0,
            quality_dropped: false,
        }
    }

    fn reset(&mut self) {
        self.window.clear();
        self.since_check = 0;
        self.last_loop = false;
        self.phase_toks = 0;
        self.prev_tok = None;
        self.seen_bigrams.clear();
        self.chunk_toks = 0;
        self.chunk_novel_bigrams = 0;
        self.low_novelty_streak = 0;
        self.med_low_novelty_streak = 0;
        self.quality_dropped = false;
    }

    fn push(&mut self, tok: u32) {
        if self.window.len() == self.cap { self.window.pop_front(); }
        self.window.push_back(tok);
        self.since_check += 1;
        self.phase_toks += 1;
        if let Some(prev) = self.prev_tok {
            if self.seen_bigrams.insert((prev, tok)) {
                self.chunk_novel_bigrams += 1;
            }
            self.chunk_toks += 1;
            if self.chunk_toks >= 64 {
                let nov = self.chunk_novel_bigrams as f32 / self.chunk_toks as f32;
                if self.phase_toks >= 192 {
                    if nov < 0.25 { self.low_novelty_streak += 1; } else { self.low_novelty_streak = 0; }
                    if nov < 0.33 { self.med_low_novelty_streak += 1; } else { self.med_low_novelty_streak = 0; }
                    if self.low_novelty_streak >= 2 || self.med_low_novelty_streak >= 3 {
                        self.quality_dropped = true;
                    }
                }
                self.chunk_toks = 0;
                self.chunk_novel_bigrams = 0;
            }
        }
        self.prev_tok = Some(tok);
    }

    fn distinct_4gram_ratio(toks: &[u32]) -> f32 {
        if toks.len() < 8 { return 1.0; }
        let total = toks.len() - 3;
        let mut uniq: HashSet<[u32; 4]> = HashSet::with_capacity(total);
        for w in toks.windows(4) { uniq.insert([w[0], w[1], w[2], w[3]]); }
        uniq.len() as f32 / total as f32
    }

    fn is_looping(&mut self) -> bool {
        if self.window.len() < 48 { return false; }
        if self.since_check < 8 { return self.last_loop; }
        self.since_check = 0;
        let slice: Vec<u32> = self.window.iter().copied().collect();
        let n = slice.len();
        let max_p = (n / 3).min(48);
        for p in 4..=max_p {
            let a = &slice[n - 3 * p..n - 2 * p];
            let b = &slice[n - 2 * p..n - p];
            let c = &slice[n - p..n];
            if a == b && b == c {
                self.last_loop = true;
                return true;
            }
        }
        if n >= 128 && Self::distinct_4gram_ratio(&slice[n - 128..]) < 0.25 {
            self.last_loop = true;
            return true;
        }
        self.last_loop = false;
        false
    }

    /// True ONLY on genuine degenerate repetition loops (never false-positives on healthy symbolic math).
    fn is_usefulness_dropped(&mut self) -> bool {
        self.is_looping()
    }
}

const TOOL_DECLARE_PYTHON: &str = "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Execute Python 3 code (math, fractions, itertools, collections, heapq, bisect, random, plus pre-imported wb_check(brute, fast, examples, gen, max_sz=5, per_sz=12) and wb_bench(fast, big_args, max_ms=500.0)) and return stdout/stderr. Use this to verify algorithms against brute-force small cases, benchmark N_max latency, check algebra, or test edge cases.\",\"name\":\"python_exec\",\"parameters\":{\"properties\":{\"code\":{\"description\":\"Python 3 source code to execute\",\"type\":\"string\"}},\"required\":[\"code\"],\"type\":\"object\"},\"type\":\"function\"}]<|end_message|>";

const TOOL_DECLARE_DOCKER: &str = "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Run inkling-plan v2 workflow commands for multi-file planning, Domain Ontology loading, edge-case invariants, KV capsule pack/fold/unfold, 1-file sessions (triggers instant KV rewind & [MODE:exec]), plan bisection, and Oracle gates. Pass subcommand and args in `cmd` (e.g. `triage multi \\\"summary\\\"`, `ont load state_concurrency`, `kv pack-many a=path1 b=path2`, `iface Name \\\"sig\\\"`, `edge e1 \\\"invariant\\\"`, `plan add s1 --file f --mount a,b --oracle \\\"cmd\\\" \\\"goal\\\"`, `session start s1`, `oracle run s1`, `session done s1`, `fold a \\\"summary\\\"`, `unfold a`).\",\"name\":\"plan\",\"parameters\":{\"properties\":{\"cmd\":{\"description\":\"Subcommand and arguments for inkling-plan (without leading binary name)\",\"type\":\"string\"}},\"required\":[\"cmd\"],\"type\":\"object\"},\"type\":\"function\"},{\"description\":\"Read a file (or 1-indexed line range) inside the task container (/app) with line numbers.\",\"name\":\"read_file\",\"parameters\":{\"properties\":{\"end_line\":{\"description\":\"Optional 1-indexed inclusive end line\",\"type\":\"integer\"},\"path\":{\"description\":\"Path relative to /app or absolute path inside container\",\"type\":\"string\"},\"start_line\":{\"description\":\"Optional 1-indexed start line\",\"type\":\"integer\"}},\"required\":[\"path\"],\"type\":\"object\"},\"type\":\"function\"},{\"description\":\"Edit an existing file inside /app by replacing an exact contiguous substring `old_text` with `new_text`. Zero shell-escaping bugs.\",\"name\":\"edit_file\",\"parameters\":{\"properties\":{\"new_text\":{\"description\":\"Replacement text\",\"type\":\"string\"},\"old_text\":{\"description\":\"Exact existing text to replace (must match uniquely)\",\"type\":\"string\"},\"path\":{\"description\":\"Path relative to /app or absolute path inside container\",\"type\":\"string\"}},\"required\":[\"path\",\"old_text\",\"new_text\"],\"type\":\"object\"},\"type\":\"function\"},{\"description\":\"Write or overwrite an entire file inside /app atomically (creates parent dirs). Zero shell-escaping bugs.\",\"name\":\"write_file\",\"parameters\":{\"properties\":{\"content\":{\"description\":\"Complete file content to write\",\"type\":\"string\"},\"path\":{\"description\":\"Path relative to /app or absolute path inside container\",\"type\":\"string\"}},\"required\":[\"path\",\"content\"],\"type\":\"object\"},\"type\":\"function\"},{\"description\":\"Execute a bash command inside the isolated Linux task container (/app) and return exit code, stdout, and stderr. Use this for grep/find, builds, tests, go doc, and git commit.\",\"name\":\"bash\",\"parameters\":{\"properties\":{\"command\":{\"description\":\"Bash command string to execute inside the container\",\"type\":\"string\"}},\"required\":[\"command\"],\"type\":\"object\"},\"type\":\"function\"},{\"description\":\"Execute fast offline Python 3 scratchpad code on the host (pre-imported math, re, json, itertools, wb_check, wb_bench) for math, logic, regex, or algorithm verification. Does NOT access container /app files.\",\"name\":\"python_exec\",\"parameters\":{\"properties\":{\"code\":{\"description\":\"Python 3 source code to execute\",\"type\":\"string\"}},\"required\":[\"code\"],\"type\":\"object\"},\"type\":\"function\"}]<|end_message|>";

/// Clean `pi` / `mini-swe-agent`-compatible 4-tool surface (`+swe_pi`): zero custom planning DSL or ceremony.
/// Transparently leverages Zero-RoPE `.ikv` caching on `read_file` and append-only linear KV up to 131K.
const TOOL_DECLARE_SWE_PI: &str = "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Read a file (or 1-indexed line range) inside /app with line numbers.\",\"name\":\"read_file\",\"parameters\":{\"properties\":{\"end_line\":{\"description\":\"Optional 1-indexed inclusive end line\",\"type\":\"integer\"},\"path\":{\"description\":\"Path relative to /app or absolute path\",\"type\":\"string\"},\"start_line\":{\"description\":\"Optional 1-indexed start line\",\"type\":\"integer\"}},\"required\":[\"path\"],\"type\":\"object\"},\"type\":\"function\"},{\"description\":\"Edit an existing file inside /app by replacing an exact contiguous substring `old_text` with `new_text`.\",\"name\":\"edit_file\",\"parameters\":{\"properties\":{\"new_text\":{\"description\":\"Replacement text\",\"type\":\"string\"},\"old_text\":{\"description\":\"Exact existing text to replace (must match uniquely)\",\"type\":\"string\"},\"path\":{\"description\":\"Path relative to /app or absolute path\",\"type\":\"string\"}},\"required\":[\"path\",\"old_text\",\"new_text\"],\"type\":\"object\"},\"type\":\"function\"},{\"description\":\"Write or overwrite an entire file inside /app atomically (creates parent dirs).\",\"name\":\"write_file\",\"parameters\":{\"properties\":{\"content\":{\"description\":\"Complete file content to write\",\"type\":\"string\"},\"path\":{\"description\":\"Path relative to /app or absolute path\",\"type\":\"string\"}},\"required\":[\"path\",\"content\"],\"type\":\"object\"},\"type\":\"function\"},{\"description\":\"Execute a bash command inside /app and return exit code, stdout, and stderr.\",\"name\":\"bash\",\"parameters\":{\"properties\":{\"command\":{\"description\":\"Bash command string to execute\",\"type\":\"string\"}},\"required\":[\"command\"],\"type\":\"object\"},\"type\":\"function\"}]<|end_message|>";

fn is_stop(tk: &Tokenizer, id: u32) -> bool { id == tk.eos }

fn decode_str(tk: &Tokenizer, toks: &[u32]) -> String {
    let bytes: Vec<u8> = toks.iter().flat_map(|&t| tk.decode_bytes(t)).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn read_tok(eng: &Engine, idx: usize) -> u32 {
    unsafe { *(eng.toks.contents().as_ptr() as *const u32).add(idx) }
}

fn prefill_prompt(eng: &Engine, prompt_toks: &[u32], loops: usize, extra_headroom: usize) -> (u32, f64) {
    let n = prompt_toks.len();
    eng.reset();
    eng.set_loops(loops);
    eng.reserve(n + extra_headroom + 64, false);
    eng.ensure_batch(n.max(64).min(eng.chunk));
    eng.set_tokens(0, prompt_toks);

    let t0 = Instant::now();
    let mut off = 0usize;
    while off < n {
        let take = (n - off).min(eng.chunk);
        let last = off + take == n;
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, off, take, last, last);
        cb.commit();
        cb.waitUntilCompleted();
        off += take;
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    eng.release_batch();
    (read_tok(eng, n), ms)
}

fn prefill_append(eng: &Engine, pos: usize, toks: &[u32], loops: usize) -> (u32, f64) {
    let n = toks.len();
    eng.set_loops(loops);
    eng.reserve(pos + n + 64, false);
    eng.ensure_batch(n.max(64).min(eng.chunk));
    eng.set_tokens(pos, toks);

    let t0 = Instant::now();
    let mut off = 0usize;
    while off < n {
        let take = (n - off).min(eng.chunk);
        let last = off + take == n;
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, pos + off, take, last, last);
        cb.commit();
        cb.waitUntilCompleted();
        off += take;
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    eng.release_batch();
    (read_tok(eng, pos + n), ms)
}

/// Eris WS3P variance-preserving stage-mass (`damp = 50%`) extended to 5 loop passes:
/// `[Prelude, Pass0, Pass1, Pass2, Pass3, Pass4, Coda]`.
fn preset_ws5p(pass0_top2: bool) -> [VerifyMoeOpt; 7] {
    let m = |mass_pct: u8, pin_k: u8| VerifyMoeOpt {
        topk: 0, budget: 0, pin_k, mass_pct, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0,
    };
    let p0 = if pass0_top2 {
        VerifyMoeOpt { topk: 2, budget: 0, pin_k: 2, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 }
    } else {
        m(75, 4)
    };
    [
        m(85, 4), // 0: Prelude (L0..5)
        p0,       // 1: Pass 0  (L6..17)
        m(70, 3), // 2: Pass 1  (L6..17)
        m(70, 3), // 3: Pass 2  (L6..17)
        m(75, 3), // 4: Pass 3  (L6..17)
        m(80, 4), // 5: Pass 4  (L6..17)
        m(85, 4), // 6: Coda    (L18..23)
    ]
}

fn resolve_varloop_asset(env_key: &str, rel_candidates: &[&str]) -> String {
    if let Ok(v) = std::env::var(env_key) {
        if !v.is_empty() && std::path::Path::new(&v).exists() {
            return v;
        }
    }
    let mut bases: Vec<std::path::PathBuf> = vec![std::path::PathBuf::from(".")];
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..4 {
            if let Some(p) = cur {
                bases.push(p.to_path_buf());
                cur = p.parent();
            }
        }
    }
    for base in &bases {
        for rel in rel_candidates {
            let cand = base.join(rel);
            if cand.exists() {
                return cand.to_string_lossy().into_owned();
            }
        }
    }
    rel_candidates[0].to_string()
}

fn harvest_varloop_l17(eng: &Engine, tk: &Tokenizer, out_path: &str) {
    let harvest_probs: [(&str, &str); 4] = [
        ("Given directed edges: A->B, A->C, B->D, C->D, C->E, D->F, E->F, F->G, B->H, H->I. Find all nodes at maximum finite shortest-path distance from A.",
         "Run BFS from A:\nDist 0: {A}\nDist 1: {B, C}\nDist 2: {D, E, H}\nDist 3: {F, I}\nDist 4: {G}\nNo outgoing edges from G. Max distance is 4, node G."),
        ("Write Python function `edit_distance(a: str, b: str) -> int` computing Levenshtein distance.",
         "Standard 1D rolling DP over lengths m, n. Initialize prev = list(range(n+1)). For i in 1..=m, curr = [i] + [0]*n; for j in 1..=n, if a[i-1]==b[j-1]: curr[j]=prev[j-1] else 1+min(prev[j], curr[j-1], prev[j-1]). Return prev[n]."),
        ("Write Python function `largest_rectangle(heights: list[int]) -> int` returning largest rectangle area in histogram.",
         "Use monotonic increasing stack of indices with sentinel 0 appended. While stack and heights[stack[-1]] > h: h_pop = heights[stack.pop()], left = stack[-1] if stack else -1, width = i - left - 1, best = max(best, h_pop * width). Return best."),
        ("How many integers from 1 to 120 are divisible by 2 or 3 but not 5?",
         "Multiples of 2: 60. Multiples of 3: 40. Multiples of 6: 20. Divisible by 2 or 3: 60+40-20 = 80. Among those, divisible by 5: mult of 10 (12) + mult of 15 (8) - mult of 30 (4) = 16. Answer: 80 - 16 = 64."),
    ];
    let harvest_one = |toks: &[u32], s0: usize, s1: usize| -> Vec<f32> {
        eng.reset();
        eng.set_loops(3);
        eng.reserve(s1 + 64, false);
        eng.ensure_batch(64);
        eng.ensure_verify_buf();
        eng.enable_ws_harvest(true);
        eng.clear_ws_harvest_stats();
        let mut l17_sum = vec![0.0f32; E];
        let mut cnt = 0usize;
        let mut pos = 0usize;
        while pos < s1 {
            let stop = if pos < s0 { s0 } else { s1 };
            if pos == s0 { eng.clear_ws_harvest_stats(); }
            let ch = (stop - pos).min(4);
            let _ = eng.verify_tokens_dense(pos, &toks[pos..pos + ch], false);
            eng.commit_verify_dense(pos, ch);
            if pos >= s0 {
                let href = eng.ws_harvest.borrow();
                let h = href.as_ref().unwrap();
                let ptr = h.b1[2].contents().as_ptr() as *const f32;
                let b1 = unsafe { std::slice::from_raw_parts(ptr, ch * E) };
                for j in 0..ch {
                    for c in 0..E { l17_sum[c] += b1[j * E + c]; }
                    cnt += 1;
                }
            }
            pos += ch;
        }
        eng.disable_ws_harvest();
        let inv = 1.0 / cnt.max(1) as f32;
        for c in 0..E { l17_sum[c] *= inv; }
        l17_sum
    };
    let mut v_eff = vec![0.0f32; E];
    for &(q, th) in &harvest_probs {
        let mk = |eff: &str| {
            let pre = format!("<|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|><|message_user|><|content_text|>{q}<|end_message|><|message_model|><|content_thinking|>");
            let mut full = tk.encode(&pre, true);
            let s0 = full.len();
            full.extend(tk.encode(th, false));
            let s1 = full.len();
            (full, s0, s1)
        };
        let (tlo, s0l, s1l) = mk("0.02");
        let (thi, s0h, s1h) = mk("0.50");
        let h_lo = harvest_one(&tlo, s0l, s1l);
        let h_hi = harvest_one(&thi, s0h, s1h);
        for c in 0..E { v_eff[c] += 0.25 * (h_lo[c] - h_hi[c]); }
    }
    let norm: f32 = v_eff.iter().map(|&v| v * v).sum::<f32>().sqrt();
    let bytes = unsafe { std::slice::from_raw_parts(v_eff.as_ptr() as *const u8, v_eff.len() * 4) };
    if let Some(parent) = std::path::Path::new(out_path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    std::fs::write(out_path, bytes).expect("write varloop_think_effort_l17.f32");
    eprintln!("[varloop-bench] harvested L17-Coda direction (norm={norm:.3}) -> {out_path}");
}

fn configure_turbo(eng: &Engine, tk: &Tokenizer, flags: &[&str]) {
    let want_dnq4 = flags.iter().any(|&f| matches!(f, "dnq4" | "full" | "full_safe"));
    if want_dnq4 {
        if eng.dn_q4.borrow().is_none() {
            eng.init_moe_down_q4_opts(true, true, None, None);
        } else if let Some(ref mut v) = *eng.dn_q4.borrow_mut() {
            v.active = true;
        }
    } else if let Some(ref mut v) = *eng.dn_q4.borrow_mut() {
        v.active = false;
    }

    if flags.iter().any(|&f| matches!(f, "ws5p" | "full")) {
        eng.per_pass_moe.set(Some(preset_ws5p(true)));
    } else if flags.iter().any(|&f| matches!(f, "ws5p_safe" | "full_safe")) {
        eng.per_pass_moe.set(Some(preset_ws5p(false)));
    } else {
        eng.per_pass_moe.set(None);
    }

    let want_dyn_think = flags.iter().any(|&f| f == "dyn_think" || f.starts_with("dyn_think:"));
    let want_coda = want_dyn_think || flags.iter().any(|&f| f == "coda" || f.starts_with("coda"));
    if want_coda {
        let (sc, ext_sc) = if want_dyn_think {
            let parsed = flags.iter().find_map(|&f| f.strip_prefix("dyn_think:")).map(|rest| {
                let p: Vec<&str> = rest.split(':').collect();
                (
                    p.first().and_then(|v| v.parse().ok()).unwrap_or(2.5),
                    p.get(1).and_then(|v| v.parse().ok()).unwrap_or(-2.0),
                )
            });
            parsed.unwrap_or((2.5, -2.0))
        } else {
            let s = flags.iter()
                .find_map(|&f| f.strip_prefix("coda:").and_then(|v| v.parse().ok()))
                .unwrap_or(5.0);
            (s, 0.0)
        };
        let l17_path = resolve_varloop_asset(
            "ERISINKY_VARLOOP_L17",
            &["assets/varloop_think_effort_l17.f32", "models/varloop_think_effort_l17.f32"],
        );
        if !std::path::Path::new(&l17_path).exists() {
            harvest_varloop_l17(eng, tk, &l17_path);
        }
        if let Ok(bytes) = std::fs::read(&l17_path) {
            if bytes.len() == E * 4 {
                let dir: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                let think_id = tk.encode("<|content_thinking|>", true).last().copied().unwrap_or(0);
                let end_msg_id = tk.encode("<|end_message|>", true).last().copied().unwrap_or(0);
                let text_id = tk.encode("<|content_text|>", true).last().copied().unwrap_or(0);
                eng.set_think_steer_l17_dir(Some(&dir), false);
                eng.think_steer_cfg.set(ThinkSteerCfg {
                    scale: sc,
                    think_id,
                    end_msg_id,
                    text_id,
                    dyn_mode: want_dyn_think,
                    extend_scale: ext_sc,
                });
            }
        }
    } else {
        eng.think_steer_cfg.set(ThinkSteerCfg::default());
        eng.think_steer_scales.set([0.0; 8]);
    }

    // Opt-in LoopCD (Loop-wise Contrastive Decoding) — works inside DSpark verify with 0 extra KV!
    // Formats:
    //   +loopcd              -> Hidden, penultimate ref pass (n_pass-2), omega=0.25
    //   +loopcd:0.30         -> Hidden, penultimate ref pass, omega=0.30
    //   +loopcd:1:0.25       -> Hidden, explicit ref_pass=1, omega=0.25
    //   +loopcd_adapt        -> Adaptive Logits (APC alpha=0.1, fast nocoda), penultimate ref, omega=0.50
    //   +loopcd_adapt:0.30   -> Adaptive Logits, omega=0.30
    let mut lc_cfg = crate::loopcd::LoopCdCfg::off();
    for &f in flags {
        if f == "loopcd" {
            let mut c = crate::loopcd::LoopCdCfg::hidden(0.25);
            c.ref_pass = 99; // clamps to n_pass - 2 (penultimate pass)
            lc_cfg = c;
        } else if let Some(rest) = f.strip_prefix("loopcd:") {
            let parts: Vec<&str> = rest.split(':').collect();
            let (rp, om) = if parts.len() >= 2 {
                (parts[0].parse().unwrap_or(99), parts[1].parse().unwrap_or(0.25))
            } else {
                (99, parts[0].parse().unwrap_or(0.25))
            };
            let mut c = crate::loopcd::LoopCdCfg::hidden(om);
            c.ref_pass = rp;
            lc_cfg = c;
        } else if f == "loopcd_adapt" {
            let mut c = crate::loopcd::LoopCdCfg::adaptive(0.50, 0.10);
            c.ref_pass = 99;
            c.use_coda = false;
            lc_cfg = c;
        } else if let Some(rest) = f.strip_prefix("loopcd_adapt:") {
            let parts: Vec<&str> = rest.split(':').collect();
            let (rp, om) = if parts.len() >= 2 {
                (parts[0].parse().unwrap_or(99), parts[1].parse().unwrap_or(0.50))
            } else {
                (99, parts[0].parse().unwrap_or(0.50))
            };
            let mut c = crate::loopcd::LoopCdCfg::adaptive(om, 0.10);
            c.ref_pass = rp;
            c.use_coda = false;
            lc_cfg = c;
        }
    }
    eng.set_loopcd(lc_cfg);
}

#[derive(Clone, Copy)]
enum PolicyKind {
    Fixed(usize),
    Emargin(usize, usize, f32),
    Cascade(usize, bool, usize, f32), // (fast_l, deep_is_emargin, max_probe_toks, max_low_margin_frac)
    Adapt(usize, f32),
    Adapt5(f32, f32),
}

impl PolicyKind {
    fn parse(base_cfg: &str, max_passes: usize) -> Self {
        if let Some(rest) = base_cfg.strip_prefix("cascade:") {
            // Formats: cascade:2:4 | cascade:2:4e | cascade:2:4e:768:0.12
            let parts: Vec<&str> = rest.split(':').collect();
            let fast_l = parts.first().and_then(|s| s.parse().ok()).unwrap_or(2).clamp(1, max_passes);
            let deep_tok = parts.get(1).copied().unwrap_or("4e");
            let deep_emargin = deep_tok.ends_with('e') || deep_tok == "5";
            let max_probe = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(768);
            let m_frac = parts.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.12);
            PolicyKind::Cascade(fast_l, deep_emargin, max_probe, m_frac)
        } else if let Some(rest) = base_cfg.strip_prefix("emargin:") {
            let parts: Vec<&str> = rest.split(':').collect();
            let min_l = parts.first().and_then(|s| s.parse().ok()).unwrap_or(4).min(max_passes);
            let max_l = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(5).min(max_passes).max(min_l);
            let mthr = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(2.0);
            PolicyKind::Emargin(min_l, max_l, mthr)
        } else if let Some(rest) = base_cfg.strip_prefix("adapt5:") {
            let parts: Vec<&str> = rest.split(':').collect();
            let m1 = parts.first().and_then(|s| s.parse().ok()).unwrap_or(3.5);
            let m4 = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(2.0);
            PolicyKind::Adapt5(m1, m4)
        } else if let Some(rest) = base_cfg.strip_prefix("adapt:") {
            let parts: Vec<&str> = rest.split(':').collect();
            let target = parts.first().and_then(|s| s.parse().ok()).unwrap_or(4).min(max_passes);
            let m1 = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(3.5);
            PolicyKind::Adapt(target, m1)
        } else {
            let lp = base_cfg.trim_end_matches('L').parse().unwrap_or(4).min(max_passes);
            PolicyKind::Fixed(lp)
        }
    }

    fn init_loops(&self, max_passes: usize) -> usize {
        match *self {
            PolicyKind::Fixed(lp) => lp,
            PolicyKind::Emargin(_, max_l, _) => max_l,
            PolicyKind::Cascade(_, deep_em, _, _) => if deep_em { 5usize.min(max_passes) } else { 4usize.min(max_passes) },
            PolicyKind::Adapt(target, _) => target,
            PolicyKind::Adapt5(_, _) => 5usize.min(max_passes),
        }
    }

    /// Execute one decode step at `pos`, returning `(next_tok, used_loops, is_early_exit)`.
    fn step_one(&self, eng: &Engine, pos: usize) -> (u32, usize, bool) {
        match *self {
            PolicyKind::Fixed(lp) | PolicyKind::Cascade(lp, _, _, _) => {
                let cb = eng.step(pos, true, true);
                cb.waitUntilCompleted();
                (read_tok(eng, pos + 1), lp, false)
            }
            PolicyKind::Emargin(min_l, max_l, mthr) => {
                let (tok, used_lp, _) = eng.step_deep_escalate(pos, min_l, max_l, mthr);
                (tok, used_lp, used_lp == min_l)
            }
            PolicyKind::Adapt(target, m1) => {
                let (tok1, margin1, _, st0) = eng.step_pass0_probe(pos);
                if margin1 >= m1 {
                    eng.propagate_kv_cs_from_pass0(pos, target);
                    eng.set_tokens(pos + 1, &[tok1]);
                    (tok1, 1, true)
                } else {
                    (eng.step_resume_loops(pos, target, &st0), target, false)
                }
            }
            PolicyKind::Adapt5(m1, m4) => {
                let max_l = 5usize.min(eng.max_passes);
                let mid_l = 4usize.min(max_l);
                let (tok1, margin1, _, st0) = eng.step_pass0_probe(pos);
                if margin1 >= m1 {
                    eng.propagate_kv_cs_from_pass0(pos, max_l);
                    eng.set_tokens(pos + 1, &[tok1]);
                    (tok1, 1, true)
                } else {
                    let (dt, ul) = eng.step_resume_escalate(pos, mid_l, max_l, m4, &st0);
                    (dt, ul, false)
                }
            }
        }
    }
}

/// Extract the `"code"` JSON string value from a `<|content_invoke_tool_json|>...<|end_message|>` turn.
fn extract_json_str_field(payload: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let mut search_from = 0usize;
    while let Some(rel_idx) = payload[search_from..].find(&needle) {
        let key_end = search_from + rel_idx + needle.len();
        search_from = key_end;
        let after_key = &payload[key_end..];
        let Some(colon_idx) = after_key.find(':') else { continue; };
        let after_colon = after_key[colon_idx + 1..].trim_start();
        if !after_colon.starts_with('"') {
            continue;
        }
        let mut chars = after_colon[1..].chars();
        let mut out = String::new();
        while let Some(c) = chars.next() {
            if c == '"' {
                return Some(out);
            }
            if c == '\\' {
                let Some(nxt) = chars.next() else { break; };
                match nxt {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000C}'),
                    'u' => {
                        let mut hex = String::with_capacity(4);
                        for _ in 0..4 {
                            if let Some(h) = chars.next() { hex.push(h); }
                        }
                        if let Ok(code) = u32::from_str_radix(&hex, 16) {
                            if let Some(ch) = char::from_u32(code) { out.push(ch); }
                        }
                    }
                    other => { out.push('\\'); out.push(other); }
                }
            } else {
                out.push(c);
            }
        }
        // Recover gracefully if the model dropped the closing `"` right before `}}` (e.g. `'''}}`).
        if out.trim_end().ends_with("}}") {
            let trimmed = out.trim_end().trim_end_matches('}').trim_end();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn extract_json_int_field(payload: &str, key: &str) -> Option<usize> {
    let needle = format!("\"{key}\"");
    let key_idx = payload.find(&needle)?;
    let after_key = &payload[key_idx + needle.len()..];
    let colon_idx = after_key.find(':')?;
    let after_colon = after_key[colon_idx + 1..].trim_start();
    let digits: String = after_colon.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

enum ToolCall {
    Plan(String),
    MissingInfo(String),
    ReadFile { path: String, start_line: Option<usize>, end_line: Option<usize> },
    EditFile { path: String, old_text: String, new_text: String },
    WriteFile { path: String, content: String },
    Bash(String),
    Python(String),
}

impl ToolCall {
    fn name(&self) -> &'static str {
        match self {
            ToolCall::Plan(_) => "plan",
            ToolCall::MissingInfo(_) => "missing_info",
            ToolCall::ReadFile { .. } => "read_file",
            ToolCall::EditFile { .. } => "edit_file",
            ToolCall::WriteFile { .. } => "write_file",
            ToolCall::Bash(_) => "bash",
            ToolCall::Python(_) => "python_exec",
        }
    }

    fn dedup_key(&self) -> String {
        match self {
            ToolCall::Plan(a) => format!("plan:{}", a.trim()),
            ToolCall::MissingInfo(a) => format!("missing_info:{}", a.trim()),
            ToolCall::ReadFile { path, start_line, end_line } => {
                format!("read_file:{}:{:?}:{:?}", path.trim(), start_line, end_line)
            }
            ToolCall::EditFile { path, old_text, new_text } => {
                format!("edit_file:{}:{}:{}", path.trim(), old_text.len(), new_text.len())
            }
            ToolCall::WriteFile { path, content } => {
                format!("write_file:{}:{}", path.trim(), content.len())
            }
            ToolCall::Bash(c) => format!("bash:{}", c.trim()),
            ToolCall::Python(c) => format!("python_exec:{}", c.trim()),
        }
    }

    fn preview(&self) -> String {
        match self {
            ToolCall::Plan(a) | ToolCall::MissingInfo(a) => a.lines().next().unwrap_or("").chars().take(72).collect(),
            ToolCall::ReadFile { path, start_line, end_line } => {
                format!("{path} ({start_line:?}..{end_line:?})")
            }
            ToolCall::EditFile { path, old_text, new_text } => {
                format!("{path} (-{}B/+{}B)", old_text.len(), new_text.len())
            }
            ToolCall::WriteFile { path, content } => {
                format!("{path} ({}B)", content.len())
            }
            ToolCall::Bash(c) | ToolCall::Python(c) => {
                c.lines().next().unwrap_or("").chars().take(72).collect()
            }
        }
    }
}

fn extract_tool_call(turn_text: &str, docker_enabled: bool) -> Option<ToolCall> {
    let marker = "<|content_invoke_tool_json|>";
    let start = turn_text.rfind(marker)? + marker.len();
    let rest = &turn_text[start..];
    let payload = rest.split("<|end_message|>").next().unwrap_or(rest);
    let tool_name = extract_json_str_field(payload, "name").unwrap_or_default();
    if docker_enabled {
        match tool_name.as_str() {
            "missing_info" | "flag_missing_info" | "request_context" => {
                let need = extract_json_str_field(payload, "need")
                    .or_else(|| extract_json_str_field(payload, "query"))
                    .or_else(|| extract_json_str_field(payload, "reason"))
                    .or_else(|| extract_json_str_field(payload, "message"))
                    .or_else(|| extract_json_str_field(payload, "files"))
                    .unwrap_or_else(|| payload.chars().take(240).collect());
                return Some(ToolCall::MissingInfo(need));
            }
            "plan" => {
                if let Some(args) = extract_json_str_field(payload, "cmd")
                    .or_else(|| extract_json_str_field(payload, "command"))
                    .or_else(|| extract_json_str_field(payload, "args"))
                {
                    return Some(ToolCall::Plan(args));
                }
            }
            "read_file" => {
                if let Some(path) = extract_json_str_field(payload, "path") {
                    let start_line = extract_json_int_field(payload, "start_line");
                    let end_line = extract_json_int_field(payload, "end_line");
                    return Some(ToolCall::ReadFile { path, start_line, end_line });
                }
            }
            "edit_file" => {
                if let (Some(path), Some(old_text), Some(new_text)) = (
                    extract_json_str_field(payload, "path"),
                    extract_json_str_field(payload, "old_text"),
                    extract_json_str_field(payload, "new_text"),
                ) {
                    return Some(ToolCall::EditFile { path, old_text, new_text });
                }
            }
            "write_file" => {
                if let (Some(path), Some(content)) = (
                    extract_json_str_field(payload, "path"),
                    extract_json_str_field(payload, "content"),
                ) {
                    return Some(ToolCall::WriteFile { path, content });
                }
            }
            "bash" | "shell" => {
                if let Some(cmd) = extract_json_str_field(payload, "command")
                    .or_else(|| extract_json_str_field(payload, "cmd"))
                    .or_else(|| extract_json_str_field(payload, "code"))
                {
                    return Some(ToolCall::Bash(cmd));
                }
            }
            _ => {}
        }
        if payload.contains("\"bash\"") || payload.contains("\"shell\"") || payload.contains("\"command\"") {
            if let Some(cmd) = extract_json_str_field(payload, "command")
                .or_else(|| extract_json_str_field(payload, "cmd"))
                .or_else(|| extract_json_str_field(payload, "code"))
            {
                return Some(ToolCall::Bash(cmd));
            }
        }
    }
    if tool_name == "python_exec" || payload.contains("python_exec") || payload.contains("\"code\"") {
        if let Some(code) = extract_json_str_field(payload, "code") {
            return Some(ToolCall::Python(code));
        }
    }
    None
}

fn extract_python_tool_code(turn_text: &str) -> Option<String> {
    match extract_tool_call(turn_text, false) {
        Some(ToolCall::Python(c)) => Some(c),
        _ => None,
    }
}

/// Extract the last ```python ... ``` code block from the `<|content_text|>` section.
/// Preserves leading indentation on line 1 (needed for completion-style prompts).
fn extract_final_python_code(turn_text: &str) -> Option<String> {
    let body = turn_text.rsplit("<|content_text|>").next().unwrap_or(turn_text);
    let start_tag = body.rfind("```python")?;
    let after_tag = &body[start_tag + 9..];
    let after_nl = after_tag.find('\n').map(|i| &after_tag[i + 1..]).unwrap_or(after_tag);
    let code = after_nl.split("```").next().unwrap_or(after_nl).trim_matches(|c| c == '\r' || c == '\n');
    if code.trim().is_empty() { None } else { Some(code.to_string()) }
}

/// Pure AST syntax check (zero code execution, <15ms) on the final ```python ... ``` block.
/// Returns `Some(reason)` if the code block is missing, empty, or has a SyntaxError/IndentationError.
fn check_final_python_syntax(prompt_text: &str, turn_text: &str) -> Option<String> {
    if turn_text.contains("<|content_invoke_tool_json|>") && !turn_text.contains("<|content_text|>") {
        return Some("Previous turn ended on an unexecuted tool call instead of a final answer".to_string());
    }
    let Some(mut code) = extract_final_python_code(turn_text) else {
        return Some("No non-empty ```python ... ``` code block found in final response".to_string());
    };
    if prompt_text.contains("Only write the missing portion") {
        if code.contains("class Solution") {
            return Some("Prompt asks ONLY for the missing continuation lines to append directly after the partial starter code — do NOT repeat `class Solution` or the already-written prefix".to_string());
        }
        if let Some(st) = prompt_text.rfind("```python") {
            let after = &prompt_text[st + 9..];
            let body = after.find('\n').map(|i| &after[i + 1..]).unwrap_or(after);
            let pre = body.split("```").next().unwrap_or(body).trim_end_matches(|c| c == '\r' || c == '\n');
            code = format!("{pre}\n{code}");
        }
    }
    let py = std::env::var("ERISINKY_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let Ok(mut child) = Command::new(&py)
        .args(["-c", "import ast, sys; ast.parse(sys.stdin.read())"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return None;
    };
    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write;
        let _ = stdin.write_all(code.as_bytes());
    }
    let Ok(out) = child.wait_with_output() else { return None; };
    if out.status.success() {
        None
    } else {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let last_ln = err.lines().last().unwrap_or("SyntaxError").chars().take(160).collect::<String>();
        Some(format!("Python AST syntax check failed: {last_ln}"))
    }
}

/// Blind public-sample execution guard: extracts ONLY public examples already present in the prompt
/// text and runs the candidate ```python ... ``` block against them (strict 2.5s timeout, fail-open).
fn check_public_samples(prompt_text: &str, turn_text: &str) -> Option<String> {
    let code = extract_final_python_code(turn_text)?;
    let script = resolve_varloop_asset(
        "ERISINKY_SAMPLE_CHECK",
        &["tools/public_sample_check.py", "public_sample_check.py"],
    );
    if !std::path::Path::new(&script).exists() {
        return None;
    }
    // Always use system `python3` (stdlib only, no numpy/scipy) so non-stdlib imports are caught immediately!
    let py = "python3";
    let json_esc = |x: &str| -> String {
        let mut o = String::with_capacity(x.len() + 16);
        for ch in x.chars() {
            match ch {
                '"' => o.push_str("\\\""),
                '\\' => o.push_str("\\\\"),
                '\n' => o.push_str("\\n"),
                '\r' => o.push_str("\\r"),
                '\t' => o.push_str("\\t"),
                c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
                c => o.push(c),
            }
        }
        o
    };
    let payload = format!("{{\"prompt\":\"{}\",\"code\":\"{}\"}}", json_esc(prompt_text), json_esc(&code));
    let Ok(mut child) = Command::new(py)
        .arg(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return None;
    };
    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write;
        let _ = stdin.write_all(payload.as_bytes());
    }
    let Ok(out) = child.wait_with_output() else { return None; };
    if out.status.success() {
        None
    } else {
        let msg = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if msg.is_empty() { None } else { Some(msg) }
    }
}

#[derive(Clone, Copy, Default)]
struct RampSchedule {
    start_l: usize,
    max_l: usize,
    steps: [(usize, usize); 3], // (think_tok_threshold, target_loops)
    n_steps: usize,
}

#[derive(Clone, Copy, Default)]
struct CodingTurboCfg {
    wave: Option<(usize, usize)>,
    ramp: Option<RampSchedule>,
    frontload: Option<(usize, usize, usize, f32)>, // (hi_l, lo_l, plan_toks, acc_thr): start @ hi_l, drop to lo_l if plan_acc >= acc_thr
    l17_ctrl: Option<(f32, f32, f32, usize, usize, usize, usize, usize)>, // (drop_delta, spike_delta, basin_cos, min_wave, max_wave, max_waves, hb_interval, hb_toks)
    fast_emit_loops: Option<usize>,                // drop to this loop count (e.g. 3L or 2L) on <|content_text|>
    sample_check: bool,                            // run blind public-sample check on final python block
    exec_think_cap: Option<usize>,                 // optional per-step thinking cap (e.g. +exec_cap:3072)
    swe_pi: bool,                                  // clean pi/mini-swe-agent linear 128K mode (no plan/ont ceremony)
    swe_oracle: bool,                              // run mechanical swe_oracle.py (diff coverage + boundary mutation + bisectable checkpoints)
    swe_dyn_cap: bool,                             // auto per-turn thinking cap (2048 routine -> 6144 on test/oracle failure)
    swe_sheriff: bool,                             // in-process Cold Sheriff Review + <1ms Zero-RoPE KV collapse + slot-1 .ilora swap
}

const PYTHON_TOOL_PRELUDE: &str = r#"import math, random, time, heapq, bisect, itertools, functools, collections, sys
from collections import defaultdict, Counter, deque
from functools import lru_cache, cache
from bisect import bisect_left, bisect_right
from heapq import heappush, heappop
def wb_check(brute, fast, examples=(), gen=None, max_sz=5, per_sz=12):
    t0 = time.perf_counter(); n_ok = 0; random.seed(42)
    for idx, item in enumerate(examples):
        args, exp = item
        if not isinstance(args, tuple): args = (args,)
        b, f = brute(*args), fast(*args)
        if exp is not None and b != exp:
            print(f"ORACLE_BUG: example#{idx} args={repr(args)[:160]} brute={b!r} exp={exp!r}"); return False
        if b != f:
            print(f"COUNTEREXAMPLE: example#{idx} args={repr(args)[:160]} brute={b!r} fast={f!r}"); return False
        n_ok += 1
    if gen is not None:
        for sz in range(1, max_sz + 1):
            for _ in range(per_sz):
                args = gen(sz)
                if not isinstance(args, tuple): args = (args,)
                b, f = brute(*args), fast(*args)
                if b != f:
                    print(f"COUNTEREXAMPLE: sz={sz} args={repr(args)[:160]} brute={b!r} fast={f!r}"); return False
                n_ok += 1
    print(f"ALL_OK ({n_ok} cases in {(time.perf_counter()-t0)*1000:.1f}ms)"); return True
def wb_bench(fast, big_args, max_ms=500.0):
    if not isinstance(big_args, tuple): big_args = (big_args,)
    t0 = time.perf_counter(); _ = fast(*big_args); ms = (time.perf_counter()-t0)*1000
    if ms > max_ms:
        print(f"TLE_RISK: fast took {ms:.1f}ms > limit {max_ms:.1f}ms at N_max"); return False
    print(f"BENCH_OK ({ms:.1f}ms <= {max_ms:.1f}ms)"); return True
"#;

fn local_resolve_path(root: &str, path: &str) -> std::path::PathBuf {
    let p = path.trim();
    if let Some(rel) = p.strip_prefix("/app/") {
        std::path::Path::new(root).join(rel)
    } else if p == "/app" {
        std::path::PathBuf::from(root)
    } else if p.starts_with('/') {
        std::path::PathBuf::from(p)
    } else {
        std::path::Path::new(root).join(p)
    }
}

fn docker_full_path(path: &str) -> String {
    let p = path.trim();
    if p.starts_with('/') { p.to_string() } else { format!("/app/{p}") }
}

fn run_docker_read_file(cid: &str, path: &str, start_line: Option<usize>, end_line: Option<usize>) -> String {
    let (full, content) = if let Some(root) = cid.strip_prefix("local:") {
        let fp = local_resolve_path(root, path);
        match std::fs::read_to_string(&fp) {
            Ok(c) => (fp.to_string_lossy().into_owned(), c),
            Err(e) => return format!("Tool execution error: cannot read {}: {e}", fp.display()),
        }
    } else {
        let full = docker_full_path(path);
        let out = match Command::new("docker").args(["exec", cid, "cat", &full]).output() {
            Ok(o) => o,
            Err(e) => return format!("Tool execution error: read_file spawn failed: {e}"),
        };
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            return format!("Tool execution error: cannot read {full}: {}", err.trim());
        }
        (full, String::from_utf8_lossy(&out.stdout).into_owned())
    };
    let lines: Vec<&str> = content.lines().collect();
    let total = lines.len();
    let s1 = start_line.unwrap_or(1).max(1);
    let e1 = end_line.unwrap_or(total.min(s1 + 399)).min(total);
    if total == 0 {
        return format!("[FILE {full}: 0 lines (empty)]");
    }
    if s1 > total {
        return format!("[FILE {full}: only {total} lines; requested start_line={s1}]");
    }
    let mut buf = format!("[FILE {full}: lines {s1}-{e1} of {total}]\n");
    for idx in s1..=e1 {
        buf.push_str(&format!("{idx:4}: {}\n", lines[idx - 1]));
    }
    if buf.len() > 14000 {
        let mut end = 14000;
        while end > 0 && !buf.is_char_boundary(end) { end -= 1; }
        buf.truncate(end);
        buf.push_str("\n... [truncated; pass smaller start_line/end_line range]");
    }
    buf
}

fn run_docker_write_file(cid: &str, path: &str, content: &str) -> String {
    if let Some(root) = cid.strip_prefix("local:") {
        let fp = local_resolve_path(root, path);
        if let Some(parent) = fp.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        return match std::fs::write(&fp, content) {
            Ok(()) => format!("WRITE_OK {} ({} bytes, {} lines)", fp.display(), content.len(), content.lines().count()),
            Err(e) => format!("Tool execution error: write_file failed ({}): {e}", fp.display()),
        };
    }
    use std::io::Write;
    let full = docker_full_path(path);
    let mut child = match Command::new("docker")
        .args(["exec", "-i", cid, "sh", "-c", "mkdir -p \"$(dirname \"$1\")\" && cat > \"$1\"", "_", &full])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return format!("Tool execution error: write_file spawn failed: {e}"),
    };
    if let Some(mut stdin) = child.stdin.take() {
        if let Err(e) = stdin.write_all(content.as_bytes()) {
            return format!("Tool execution error: write_file pipe failed: {e}");
        }
    }
    match child.wait_with_output() {
        Ok(o) if o.status.success() => {
            let n_lines = content.lines().count();
            format!("WRITE_OK {full} ({} bytes, {n_lines} lines)", content.len())
        }
        Ok(o) => format!("Tool execution error: write_file failed: {}", String::from_utf8_lossy(&o.stderr).trim()),
        Err(e) => format!("Tool execution error: write_file wait failed: {e}"),
    }
}

fn run_docker_edit_file(cid: &str, path: &str, old_text: &str, new_text: &str) -> String {
    let (full, content) = if let Some(root) = cid.strip_prefix("local:") {
        let fp = local_resolve_path(root, path);
        match std::fs::read_to_string(&fp) {
            Ok(c) => (fp.to_string_lossy().into_owned(), c),
            Err(e) => return format!("Tool execution error: edit_file cannot read {}: {e}", fp.display()),
        }
    } else {
        let full = docker_full_path(path);
        let out = match Command::new("docker").args(["exec", cid, "cat", &full]).output() {
            Ok(o) => o,
            Err(e) => return format!("Tool execution error: edit_file read spawn failed: {e}"),
        };
        if !out.status.success() {
            return format!("Tool execution error: edit_file cannot read {full}: {}", String::from_utf8_lossy(&out.stderr).trim());
        }
        (full, String::from_utf8_lossy(&out.stdout).into_owned())
    };
    let matches: Vec<_> = content.match_indices(old_text).collect();
    if matches.is_empty() {
        return format!("EDIT_ERROR: `old_text` ({} bytes) not found in {full}. Use `read_file` to inspect exact whitespace/lines or `write_file` to rewrite the file.", old_text.len());
    }
    if matches.len() > 1 {
        return format!("EDIT_ERROR: `old_text` matched {} locations in {full}. Include more surrounding context lines so it matches uniquely.", matches.len());
    }
    let updated = content.replacen(old_text, new_text, 1);
    let wr = run_docker_write_file(cid, path, &updated);
    if wr.starts_with("WRITE_OK") {
        let line_no = content[..matches[0].0].bytes().filter(|&b| b == b'\n').count() + 1;
        format!("EDIT_OK {full} at line {line_no} (-{}B/+{}B, total {} lines)", old_text.len(), new_text.len(), updated.lines().count())
    } else {
        wr
    }
}

fn split_shell_args(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if in_single {
            if c == '\'' { in_single = false; } else { cur.push(c); }
        } else if in_double {
            if c == '"' {
                in_double = false;
            } else if c == '\\' {
                if let Some(n) = chars.next() { cur.push(n); }
            } else {
                cur.push(c);
            }
        } else {
            match c {
                '\'' => in_single = true,
                '"' => in_double = true,
                '\\' => { if let Some(n) = chars.next() { cur.push(n); } }
                c if c.is_whitespace() => {
                    if !cur.is_empty() {
                        out.push(std::mem::take(&mut cur));
                    }
                }
                _ => cur.push(c),
            }
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn split_plan_chain(s: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if in_single {
            if c == '\'' { in_single = false; }
            cur.push(c);
            i += 1;
        } else if in_double {
            if c == '\\' && i + 1 < chars.len() {
                cur.push(c);
                cur.push(chars[i + 1]);
                i += 2;
                continue;
            }
            if c == '"' { in_double = false; }
            cur.push(c);
            i += 1;
        } else {
            if c == '\'' {
                in_single = true;
                cur.push(c);
                i += 1;
            } else if c == '"' {
                in_double = true;
                cur.push(c);
                i += 1;
            } else if c == '&' && i + 1 < chars.len() && chars[i + 1] == '&' {
                let t = cur.trim().to_string();
                if !t.is_empty() { parts.push(t); }
                cur.clear();
                i += 2;
            } else if c == '\n' {
                let t = cur.trim().to_string();
                if !t.is_empty() { parts.push(t); }
                cur.clear();
                i += 1;
            } else {
                cur.push(c);
                i += 1;
            }
        }
    }
    let t = cur.trim().to_string();
    if !t.is_empty() { parts.push(t); }
    if parts.is_empty() { parts.push("plan show".to_string()); }
    parts
}

fn run_inkling_plan_tool(board_path: &str, cid: &str, raw_args: &str) -> (bool, String) {
    let bin = std::env::var("INKLING_PLAN_BIN")
        .ok()
        .filter(|s| !s.is_empty() && std::path::Path::new(s).exists())
        .unwrap_or_else(|| "/tmp/inkling-plan".to_string());
    let subcmds = split_plan_chain(raw_args);
    let mut all_ok = true;
    let mut combined = String::new();
    for sub in subcmds {
        let mut parsed = split_shell_args(&sub);
        if parsed.first().is_some_and(|a| a == "inkling-plan" || a == "plan") {
            if parsed.first().is_some_and(|a| a == "inkling-plan")
                || parsed.get(1).is_some_and(|a| matches!(a.as_str(), "triage" | "ont" | "mode" | "iface" | "edge" | "ban" | "lemma" | "kv" | "fold" | "unfold" | "session" | "oracle" | "stats" | "reset"))
            {
                parsed.remove(0);
            }
        }
        if parsed.is_empty() {
            continue;
        }
        let mut cmd = Command::new(&bin);
        if let Some(root) = cid.strip_prefix("local:") {
            cmd.args(["--board", board_path]);
            cmd.current_dir(root);
        } else {
            cmd.args(["--board", board_path, "--docker", cid]);
        }
        cmd.args(&parsed);
        let out = match cmd.output() {
            Ok(o) => o,
            Err(e) => return (false, format!("Tool execution error: inkling-plan ({bin}) spawn failed: {e}")),
        };
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        if !stdout.trim().is_empty() {
            if !combined.is_empty() { combined.push('\n'); }
            combined.push_str(stdout.trim_end());
        }
        if !stderr.trim().is_empty() {
            if !combined.is_empty() { combined.push_str("\nSTDERR:\n"); }
            combined.push_str(stderr.trim_end());
        }
        if !out.status.success() {
            all_ok = false;
            break;
        }
    }
    if combined.is_empty() { combined = "(ok)".to_string(); }
    if combined.len() > 24000 {
        let mut head = 22000;
        while head > 0 && !combined.is_char_boundary(head) { head -= 1; }
        combined.truncate(head);
        combined.push_str("\n... [truncated]");
    }
    (all_ok, combined)
}

fn run_docker_bash_tool(cid: &str, cmd: &str) -> String {
    let mut c = if let Some(root) = cid.strip_prefix("local:") {
        let patched = cmd.replace("/app/", &format!("{root}/")).replace("cd /app", &format!("cd {root}"));
        let mut bc = Command::new("bash");
        bc.args(["-c", &patched]).current_dir(root);
        bc
    } else {
        let mut dc = Command::new("docker");
        dc.args(["exec", cid, "bash", "-lc", cmd]);
        dc
    };
    let mut child = match c
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return format!("Tool execution error: {e}"),
    };
    let deadline = Instant::now() + Duration::from_secs(120);
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(e) => return format!("Tool wait error: {e}"),
        }
    };
    let mut stdout = String::new();
    let mut stderr = String::new();
    if let Some(mut s) = child.stdout.take() { let _ = s.read_to_string(&mut stdout); }
    if let Some(mut s) = child.stderr.take() { let _ = s.read_to_string(&mut stderr); }
    let rc_str = match status {
        Some(st) => format!("[exit_code={}]", st.code().unwrap_or(-1)),
        None => "[exit_code=124 TimeoutError: command exceeded 120s]".to_string(),
    };
    let mut combined = rc_str;
    if !stdout.trim().is_empty() {
        combined.push('\n');
        combined.push_str(stdout.trim_end());
    }
    if !stderr.trim().is_empty() {
        combined.push_str("\nSTDERR:\n");
        combined.push_str(stderr.trim_end());
    }
    if combined.len() > 14000 {
        let mut head_end = 7000;
        while head_end > 0 && !combined.is_char_boundary(head_end) { head_end -= 1; }
        let mut tail_start = combined.len().saturating_sub(6500);
        while tail_start < combined.len() && !combined.is_char_boundary(tail_start) { tail_start += 1; }
        combined = format!(
            "{}\n\n... [truncated {} bytes] ...\n\n{}",
            &combined[..head_end],
            tail_start.saturating_sub(head_end),
            &combined[tail_start..]
        );
    }
    combined
}

fn run_python_tool(code: &str) -> String {
    let py = std::env::var("ERISINKY_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let wrapped = format!("{PYTHON_TOOL_PRELUDE}\n{code}\n");
    let mut child = match Command::new(&py)
        .arg("-c")
        .arg(&wrapped)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return format!("Tool execution error: {e}"),
    };
    let deadline = Instant::now() + Duration::from_secs(12);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return "TimeoutError: execution exceeded 12 seconds.".to_string();
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => return format!("Tool wait error: {e}"),
        }
    }
    let mut stdout = String::new();
    let mut stderr = String::new();
    if let Some(mut s) = child.stdout.take() { let _ = s.read_to_string(&mut stdout); }
    if let Some(mut s) = child.stderr.take() { let _ = s.read_to_string(&mut stderr); }
    let mut combined = String::new();
    if !stdout.trim().is_empty() { combined.push_str(stdout.trim_end()); }
    if !stderr.trim().is_empty() {
        if !combined.is_empty() { combined.push('\n'); }
        combined.push_str("STDERR:\n");
        combined.push_str(stderr.trim_end());
    }
    if combined.is_empty() { combined = "(no output)".to_string(); }
    if combined.len() > 2000 {
        combined.truncate(2000);
        combined.push_str("\n...(truncated)");
    }
    combined
}

#[derive(Default)]
struct EvalRun {
    text: String,
    gen_toks: usize,
    prefill_ms: f64,
    gen_ms: f64,
    avg_loops: f64,
    early_pct: f64,
    tool_calls: usize,
    mean_acc: f64,
    think_closed: bool,
    l17_drp: usize,
    l17_spk: usize,
    l17_hb_ret: usize,
    l17_hb_pro: usize,
    wb_waves: usize,
    wb_notes: String,
}

#[allow(clippy::too_many_arguments)]
fn run_policy_dspark(
    eng: &Engine,
    tk: &Tokenizer,
    ds: &mut DSpark,
    ptoks: &[u32],
    policy: PolicyKind,
    effort: &str,
    max_new: usize,
    enable_tool: bool,
    turbo: CodingTurboCfg,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut u64,
) -> EvalRun {
    if let PolicyKind::Cascade(fast_l, deep_emargin, max_probe_toks, m_frac) = policy {
        // Stage 1: Fast shallow probe (e.g. 2L @ ~180 t/s, LoopCD off during probe).
        // If problem finishes cleanly within `max_probe_toks` with sharp margins, return immediately!
        // Otherwise abort early & run cleanly from scratch on deep tier (zero KV poisoning!).
        let saved_lc = eng.loopcd_cfg();
        eng.set_loopcd(crate::loopcd::LoopCdCfg::off());
        let (fast_run, escalated) = run_policy_dspark_inner(
            eng, tk, ds, ptoks, PolicyKind::Fixed(fast_l), effort, max_new,
            enable_tool, CodingTurboCfg::default(), temp, top_p, top_k, rng, Some((160, max_probe_toks, m_frac)),
        );
        eng.set_loopcd(saved_lc);
        if !escalated {
            return fast_run;
        }
        let deep_pol = if deep_emargin {
            PolicyKind::Emargin(4usize.min(eng.max_passes), 5usize.min(eng.max_passes), 1.2)
        } else {
            PolicyKind::Fixed(4usize.min(eng.max_passes))
        };
        let (mut deep_run, _) = run_policy_dspark_inner(
            eng, tk, ds, ptoks, deep_pol, effort, max_new,
            enable_tool, turbo, temp, top_p, top_k, rng, None,
        );
        // Honest end-to-end accounting: charge fast probe time to total wall & weight avg_loops.
        let tot_toks = (fast_run.gen_toks + deep_run.gen_toks).max(1) as f64;
        deep_run.avg_loops = (fast_run.gen_toks as f64 * fast_run.avg_loops
            + deep_run.gen_toks as f64 * deep_run.avg_loops) / tot_toks;
        deep_run.prefill_ms += fast_run.prefill_ms;
        deep_run.gen_ms += fast_run.gen_ms;
        return deep_run;
    }
    run_policy_dspark_inner(
        eng, tk, ds, ptoks, policy, effort, max_new,
        enable_tool, turbo, temp, top_p, top_k, rng, None,
    ).0
}

#[allow(clippy::too_many_arguments)]
fn run_policy_dspark_inner(
    eng: &Engine,
    tk: &Tokenizer,
    ds: &mut DSpark,
    ptoks: &[u32],
    policy: PolicyKind,
    effort: &str,
    max_new: usize,
    enable_tool: bool,
    turbo: CodingTurboCfg,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut u64,
    probe_cfg: Option<(usize, usize, f32)>,
) -> (EvalRun, bool) {
    let emargin_cfg = match policy {
        PolicyKind::Emargin(min_l, max_l, mthr) if max_l > min_l => Some((min_l, max_l, mthr)),
        _ => None,
    };
    let ramp_cfg = if emargin_cfg.is_none() {
        turbo.ramp.map(|mut r| {
            r.max_l = r.max_l.clamp(2, eng.max_passes);
            r.start_l = r.start_l.clamp(2, r.max_l);
            for i in 0..r.n_steps {
                r.steps[i].1 = r.steps[i].1.clamp(r.start_l, r.max_l);
            }
            r
        })
    } else {
        None
    };
    let frontload_cfg = if emargin_cfg.is_none() {
        turbo.frontload.map(|(hi, lo, ptoks, athr)| {
            let hi_c = hi.clamp(2, eng.max_passes);
            let lo_c = lo.clamp(2, hi_c);
            (hi_c, lo_c, ptoks.max(16), athr)
        })
    } else {
        None
    };
    let init_l = {
        let base_init = if let Some(r) = ramp_cfg {
            r.max_l
        } else {
            policy.init_loops(eng.max_passes)
        };
        frontload_cfg.map_or(base_init, |(hi, _, _, _)| base_init.max(hi))
    };
    let l17_ctrl_cfg = if emargin_cfg.is_none() { turbo.l17_ctrl } else { None };
    let base_l = match policy {
        PolicyKind::Emargin(min_l, _, _) => min_l,
        _ => {
            if l17_ctrl_cfg.is_some() {
                init_l
            } else if let Some((hi, _, _, _)) = frontload_cfg {
                hi
            } else {
                ramp_cfg.map_or(init_l, |r| r.start_l)
            }
        }
    };
    if l17_ctrl_cfg.is_some() {
        eng.enable_l17_probe(true);
    }
    let fast_emit_target = if emargin_cfg.is_none() && init_l > 1 {
        turbo.fast_emit_loops.map(|fl| fl.clamp(1, init_l))
    } else {
        None
    };
    let base_lc = eng.loopcd_cfg();
    let base_moe = eng.per_pass_moe.get();
    let apply_loops = |eng: &Engine, new_l: usize| {
        eng.set_loops(new_l);
        if new_l < 3 {
            eng.set_loopcd(crate::loopcd::LoopCdCfg::off());
            if base_moe.is_some() {
                eng.per_pass_moe.set(Some(preset_ws5p(false)));
            }
        } else {
            eng.set_loopcd(base_lc);
            eng.per_pass_moe.set(base_moe);
        }
    };
    // Always prefill prompt at full `init_l` (`max_l` when ramping) so all loop passes hold exact prompt KV.
    apply_loops(eng, init_l);

    let think_id = tk.encode("<|content_thinking|>", true).last().copied().unwrap_or(0);
    let text_id = tk.encode("<|content_text|>", true).last().copied().unwrap_or(0);
    let tool_call_id = tk.encode("<|content_invoke_tool_json|>", true).last().copied().unwrap_or(0);
    let prompt_decoded = decode_str(tk, ptoks);
    let prompt_wants_python = prompt_decoded.contains("```python");
    let eff_val: f32 = effort.parse().unwrap_or(0.0);
    // True usefulness- and headroom-driven sliding budgets (`agent.rs` / `dream_12`):
    // NEVER hard-cut healthy proofs or answers at arbitrary small ceilings; slide freely up to
    // context headroom (`max_ctx`) while `RepetitionGuard::is_looping()` closes genuine degenerate loops
    // and novelty tracking (`stale_tool_turns`) nudges synthesis only when tools stop making progress.
    let max_ctx = eng.max_ctx;
    let allow_think = eff_val > 0.0;
    let answer_reserve: usize = if max_ctx <= 6144 { 1280 } else { 2048 };
    let wave_cfg = turbo.wave;

    let active_docker_cid: Option<String> = std::env::var("ERISINKY_ACTIVE_DOCKER_CID")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let plan_board_path: String = active_docker_cid
        .as_ref()
        .map(|cid| {
            let safe: String = cid.chars().rev().take(16).collect::<String>().chars().rev()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                .collect();
            format!("/tmp/inkling_plan_{safe}.tsv")
        })
        .unwrap_or_else(|| "/tmp/inkling_plan_local.tsv".to_string());
    let base_think_steer_cfg = eng.think_steer_cfg.get();

    let shared_ikv_dir: Option<String> = std::env::var("ERISINKY_IKV_SHARED_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let prompt_has_kv_mount = prompt_decoded.contains("<<< KV_MOUNT ");
    let default_pack_loops = if active_docker_cid.is_some() || prompt_has_kv_mount { 1 } else { init_l };
    let ikv_pack_loops: usize = std::env::var("ERISINKY_IKV_PACK_LOOPS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|v| v.clamp(1, init_l))
        .unwrap_or(default_pack_loops);
    let mut ikv_cache = if let Some(ref dir) = shared_ikv_dir {
        crate::kv_share::ZeroRopeKvCache::with_disk_dir(1536 * 1024 * 1024, dir)
    } else {
        crate::kv_share::ZeroRopeKvCache::new(1536 * 1024 * 1024)
    };
    let use_segmented_turn0 = prompt_has_kv_mount
        && (shared_ikv_dir.is_some() || ikv_pack_loops != init_l || active_docker_cid.is_some());

    let need_wave_snap = active_docker_cid.is_some()
        || wave_cfg.is_some()
        || l17_ctrl_cfg.is_some_and(|(_, _, _, _, _, mw, _, _)| mw > 1);
    let t_pf = Instant::now();
    if need_wave_snap {
        // Pin `swa_cap == EXT` before prompt prefill so Zero-RoPE SWA snapshot/restore is a single <1ms memcpy.
        eng.reserve(crate::engine::EXT.min(max_ctx), false);
    }
    let (mut cur_tok, prompt_toks_actual) = if use_segmented_turn0 {
        eng.reset();
        ds.reset();
        let segs = crate::kv_share::split_kv_mount_segments(&prompt_decoded);
        let (nt, n_toks, pasted_toks, cached_new, all_toks) =
            crate::kv_share::prefill_or_paste_segmented_with_pack_depth(
                eng, ds, &mut ikv_cache, tk, 0, init_l, ikv_pack_loops, &[], &segs, temp, top_p, top_k, rng,
            );
        let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "[swe-turn0-ikv total={n_toks} pasted={pasted_toks} cached={cached_new} pack_l={ikv_pack_loops} ({pf_ms:.1}ms)]"
        );
        (nt.unwrap_or_else(|| dspark::prefill_dense_with_dspark(eng, ds, ptoks, temp, top_p, top_k, rng)), all_toks)
    } else {
        (dspark::prefill_dense_with_dspark(eng, ds, ptoks, temp, top_p, top_k, rng), ptoks.to_vec())
    };
    let mut prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;
    if max_new == 0 {
        eng.enable_l17_probe(false);
        return (EvalRun { prefill_ms, avg_loops: base_l as f64, ..Default::default() }, false);
    }
    let mut wave_snap: Option<(Vec<u8>, Vec<u8>)> = if need_wave_snap {
        let cs_bytes = unsafe {
            std::slice::from_raw_parts(eng.cs.contents().as_ptr() as *const u8, eng.cs.length()).to_vec()
        };
        let swa_bytes = {
            let b = eng.kv_swa.borrow();
            unsafe { std::slice::from_raw_parts(b.contents().as_ptr() as *const u8, b.length()).to_vec() }
        };
        Some((cs_bytes, swa_bytes))
    } else {
        None
    };
    let mut prompt_end_pos = prompt_toks_actual.len();
    let mut cur_loops = base_l;
    let mut synced_pos: [usize; 6] = [0; 6];
    for p in 0..init_l.min(6) {
        synced_pos[p] = prompt_end_pos;
    }
    if cur_loops != init_l {
        apply_loops(eng, cur_loops);
    }
    let mut wave_idx = 0usize;
    let mut wave_think_toks = 0usize;
    let mut total_think_toks = 0usize;
    let mut frontload_checked = false;
    let mut l17_state = dspark::L17CtrlState::default();
    let mut prev_wb_notes = String::new();

    let mut sam = DualSamDrafter::new(6, dspark::DS_MAX_SPEC);
    sam.add_static_tokens(&prompt_toks_actual);
    sam.prime_cursors(&prompt_toks_actual);

    let mut pos = prompt_end_pos;
    let mut total_gen = 0usize;
    let mut sum_loop_toks = 0usize;
    let mut gen_ms = 0.0f64;
    let mut full_text = String::new();
    let mut cur_msg_text = String::new();
    let mut tool_calls = 0usize;
    let mut total_tool_calls = 0usize;
    let swe_pi = turbo.swe_pi;
    let swe_oracle = turbo.swe_oracle;
    let swe_dyn_cap = turbo.swe_dyn_cap;
    let swe_sheriff = turbo.swe_sheriff;
    let mut sheriff_ledger = String::new();
    let default_persona_strength: f32 = if eng.persona.borrow().as_ref().is_some_and(|p| p.ad0.name != "none") {
        1.0
    } else {
        0.0
    };
    let has_sheriff_slot: bool = eng.persona.borrow().as_ref().is_some_and(|p| p.ad1.name != "none");
    let hard_tool_safety_cap = if enable_tool {
        let env_cap = std::env::var("ERISINKY_SWE_MAX_TOOLS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0);
        if let Some(c) = env_cap {
            c
        } else if swe_pi && active_docker_cid.is_some() {
            128usize
        } else if active_docker_cid.is_some() {
            96usize
        } else {
            24usize
        }
    } else {
        0usize
    };
    let docker_max_waves: usize = if active_docker_cid.is_some() { 4 } else { 2 };
    let mut seen_tool_codes: HashSet<String> = HashSet::new();
    let mut seen_tool_outs: HashSet<String> = HashSet::new();
    let mut stale_tool_turns = 0usize;
    let mut tool_exhausted_warned = false;
    let mut sum_acc_toks = 0usize;
    let mut sum_steps = 0usize;
    let mut sum_esc = 0usize;
    let mut think_closed = false;
    let mut in_thinking = false;
    let mut probe_escalated = false;
    let mut repair_turns = 0usize;
    let mut sample_repair_turns = 0usize;
    let mut edge_audit_turns = 0usize;
    let mut ran_edge_probe = false;
    let mut test_reminder_turns = 0usize;
    let mut time_budget_warned_at_tool: Option<usize> = None;
    let mut recent_tool_sigs: Vec<String> = Vec::new();
    let swe_time_budget_s: Option<u64> = std::env::var("ERISINKY_SWE_TIME_BUDGET_S")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v > 0);
    let swe_is_git_repo: bool = active_docker_cid.as_ref().map_or(false, |cid| {
        if cid.starts_with("local:") {
            false
        } else {
            std::process::Command::new("docker")
                .args(["exec", cid, "bash", "-lc", "test -d /app/.git"])
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
        }
    });
    let t_run_start = Instant::now();
    let mut consec_readonly_turns = 0usize;
    let mut consec_tmp_writes = 0usize;
    let mut consec_dup_blocks = 0usize;
    let mut best_test_pass_cnt = 0usize;
    let mut had_docker_edit = false;
    let mut ran_test_since_edit = false;
    let mut seen_bash_since_edit: HashSet<String> = HashSet::new();
    let mut seen_test_base_since_edit: HashSet<String> = HashSet::new();
    let mut task_mem_plan = String::new();
    let mut task_mem_retracted: Vec<String> = Vec::new();
    let mut task_mem_verified: Vec<String> = Vec::new();
    let mut task_mem_ver: usize = 0;
    let mut active_rewound_session: Option<String> = None;
    // Track unmodified files already present in the current KV window (Turn-0 Oracle mount + read_file)
    // so we never burn tokens/latency re-reading the exact same unchanged file.
    let mut turn0_mounted_files: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut files_in_kv: std::collections::HashSet<String> = std::collections::HashSet::new();
    let norm_app_path = |p: &str| -> String {
        let s = p.trim();
        let rel = s.strip_prefix("/app/").or_else(|| s.strip_prefix("./")).unwrap_or(s);
        format!("/app/{}", rel.trim_start_matches('/'))
    };
    if active_docker_cid.is_some() && prompt_decoded.contains("<<< KV_MOUNT ") {
        for line in prompt_decoded.lines() {
            if let Some(rest) = line.strip_prefix("<<< KV_MOUNT ") {
                if let Some(p) = rest.strip_suffix(" >>>") {
                    let np = norm_app_path(p);
                    turn0_mounted_files.insert(np.clone());
                    files_in_kv.insert(np);
                }
            }
        }
        if !turn0_mounted_files.is_empty() {
            eprintln!("[swe-oracle-mount] Turn-0 mounted {} graph-closure files verbatim in KV ({} prompt toks)", turn0_mounted_files.len(), prompt_end_pos);
        }
    }
    // Stage 2 (PLAN): 1-shot Turn-0 Pre-Build Planning Sheriff (~2s, ZERO re-prefill of Turn-0 KV!).
    // Hot-swaps to Slot-1 Sheriff at `prompt_end_pos`, emits a compact <=120-word pre-build contract
    // (exact files to edit, spec routes/flags/APIs to wire, top 2-constraint invariants, real test command),
    // Zero-RoPE rewinds to `prompt_end_pos`, restores clean Slot-0 Base, and injects the contract before Builder's Tool #1.
    let allow_plan_sheriff = std::env::var("ERISINKY_NO_PLAN_SHERIFF").map(|v| v != "1").unwrap_or(true);
    if swe_sheriff && allow_plan_sheriff && active_docker_cid.is_some() && wave_snap.is_some() {
        let t_ps = Instant::now();
        if has_sheriff_slot {
            eng.set_persona_blend(1.0, 1.0, crate::persona::PersonaParts::All);
        } else {
            eng.set_persona_blend(0.0, 0.0, crate::persona::PersonaParts::All);
        }
        apply_loops(eng, init_l);
        cur_loops = init_l;
        let ps_prompt = "<|end_message|><|message_user|><|content_text|>[PRE-BUILD PLANNING SHERIFF — DO NOT CALL ANY TOOLS]\n\
Before any edits begin, output a concise <=120-word PRE-BUILD CONTRACT for the Builder covering:\n\
1. FILES_TO_EDIT: exact file paths to create/modify (including wiring/registry/routes/CLI files).\n\
2. SPEC_SURFACES: every literal route (`/api/...`), CLI flag/subcommand, or exported API named in the spec that MUST exist.\n\
3. TOP_INVARIANTS: the 2-3 nastiest 2-constraint traps (storage/resource budget, retraction/idempotency, idle/empty/boundary, house convention).\n\
4. VERIFY_AND_COMMIT: exact real repo test command to run (no `/tmp` script sprawl) + commit once core tests pass.\n\
Output ONLY the 4 numbered lines. Do NOT invoke tools.<|end_message|><|message_model|><|content_thinking|>";
        let ps_toks = tk.encode(ps_prompt, true);
        let mut plan_contract = String::new();
        if let Some(ps_tok0) = dspark::prefill_dense_append_with_dspark(
            eng, ds, prompt_end_pos, &ps_toks, true, 0.0, top_p, top_k, rng,
        ) {
            let ps_pos0 = prompt_end_pos + ps_toks.len();
            let (ps_out, ps_stats) = dspark::generate_spec_dense_varloop(
                eng, ds, None, ps_pos0, ps_tok0, 512, 0,
                0.0, top_p, top_k, rng, emargin_cfg, None, None,
                |t| !is_stop(tk, t) && t != tool_call_id,
            );
            gen_ms += ps_stats.total_wall_ms;
            total_gen += ps_out.len();
            sum_loop_toks += ps_out.len() * cur_loops;
            sum_acc_toks += ps_stats.tokens_emitted;
            sum_steps += ps_stats.steps;
            let ps_raw = decode_str(tk, &ps_out);
            let ps_ans = if ps_raw.contains("<|content_text|>") {
                ps_raw.rsplit("<|content_text|>").next().unwrap_or("").trim().to_string()
            } else {
                String::new()
            };
            if !ps_ans.is_empty() {
                plan_contract = ps_ans;
            } else {
                let close_toks = tk.encode("<|end_message|><|message_model|><|content_text|>1. FILES_TO_EDIT:", true);
                if let Some(a_tok0) = dspark::prefill_dense_append_with_dspark(
                    eng, ds, ps_stats.end_pos, &close_toks, true, 0.0, top_p, top_k, rng,
                ) {
                    let a_pos0 = ps_stats.end_pos + close_toks.len();
                    let (a_out, a_stats) = dspark::generate_spec_dense_varloop(
                        eng, ds, None, a_pos0, a_tok0, 192, 0,
                        0.0, top_p, top_k, rng, emargin_cfg, None, None,
                        |t| !is_stop(tk, t) && t != tool_call_id,
                    );
                    gen_ms += a_stats.total_wall_ms;
                    total_gen += a_out.len();
                    sum_loop_toks += a_out.len() * cur_loops;
                    sum_acc_toks += a_stats.tokens_emitted;
                    sum_steps += a_stats.steps;
                    let a_txt = decode_str(tk, &a_out);
                    plan_contract = format!("1. FILES_TO_EDIT:{}", a_txt.split("<|end_message|>").next().unwrap_or(&a_txt).trim());
                }
            }
        }
        // <1ms Zero-RoPE rewind back to clean Turn-0 snapshot + <0.001ms restore Slot-0 Clean Base!
        if let Some((ref cs_snap, ref swa_snap)) = wave_snap {
            unsafe {
                std::ptr::copy_nonoverlapping(cs_snap.as_ptr(), eng.cs.contents().as_ptr() as *mut u8, cs_snap.len());
                let b = eng.kv_swa.borrow();
                std::ptr::copy_nonoverlapping(swa_snap.as_ptr(), b.contents().as_ptr() as *mut u8, swa_snap.len());
            }
        }
        eng.set_persona_blend(default_persona_strength, 0.0, crate::persona::PersonaParts::All);
        apply_loops(eng, base_l);
        cur_loops = base_l;
        let ps_clean: String = plan_contract
            .split("<|end_message|>")
            .next()
            .unwrap_or(&plan_contract)
            .trim()
            .chars()
            .take(1100)
            .collect();
        if !ps_clean.is_empty() {
            task_mem_plan = ps_clean.clone();
            task_mem_ver += 1;
            if let Some(ref cid) = active_docker_cid {
                let init_md = format!(
                    "# SHARED TASK MEMORY & SCRATCHPAD (v{task_mem_ver})\n\n\
## PLAN_CONTRACT\n{ps_clean}\n\n\
## VERIFIED_STATE\n- (initial — no edits yet)\n\n\
## RETRACTED_DO_NOT_RETRY\n- (none yet)\n\n\
## SCRATCHPAD_NOTES\n- (Agents: jot concise design notes, edge-case plans, or cross-file invariants here; survives KV rewinds, disproven notes are pruned on verification)\n"
                );
                let _ = run_docker_write_file(cid, "/tmp/task_memory.md", &init_md);
            }
            let inj = format!(
                "<|end_message|><|message_user|><|content_text|>[PRE-BUILD CONTRACT FROM SHERIFF]\n{ps_clean}\n\n\
Shared Task Memory & Scratchpad is live at `/tmp/task_memory.md` (Zero-RoPE mounted across Planner, Builder, Sheriff & Edge-Probe; disproven hypotheses are automatically pruned on verification — you may append concise design/planning notes there so they survive KV rewinds).\n\
Follow this contract: edit `/app` directly (do NOT re-read mounted files), wire EVERY spec route/flag/API, run real in-repo tests (avoid `/tmp` scratch sprawl), and make a checkpoint `git commit` as soon as core tests pass.<|end_message|><|message_model|><|content_thinking|>"
            );
            let inj_toks = tk.encode(&inj, true);
            if let Some(nt) = dspark::prefill_dense_append_with_dspark(
                eng, ds, prompt_end_pos, &inj_toks, true, temp, top_p, top_k, rng,
            ) {
                prompt_end_pos += inj_toks.len();
                pos = prompt_end_pos;
                cur_tok = nt;
                for p in 0..init_l.min(6) {
                    synced_pos[p] = prompt_end_pos;
                }
                let cs_bytes = unsafe {
                    std::slice::from_raw_parts(eng.cs.contents().as_ptr() as *const u8, eng.cs.length()).to_vec()
                };
                let swa_bytes = {
                    let b = eng.kv_swa.borrow();
                    unsafe { std::slice::from_raw_parts(b.contents().as_ptr() as *const u8, b.length()).to_vec() }
                };
                wave_snap = Some((cs_bytes, swa_bytes));
            }
        }
        let ps_ms = t_ps.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "[swe-plan-sheriff ({ps_ms:.0}ms, {} words)] {}",
            ps_clean.split_whitespace().count(),
            ps_clean.replace('\n', " ").chars().take(180).collect::<String>()
        );
    }
    // Dynamic 5L integration burst whenever fresh KV cache is inserted (Turn-0 Oracle mount or .ikv read_file paste):
    // mirror Pass 3 -> Pass 4 (<0.5ms), run `kv_5l_burst_toks` integration tokens at 5L so inserted KV is processed completely,
    // then immediately step back down to 4L on the next token!
    let allow_5l_burst = std::env::var("ERISINKY_NO_5L_BURST").map(|v| v != "1").unwrap_or(true);
    let kv_5l_burst_toks: usize = std::env::var("ERISINKY_5L_BURST_TOKS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(16);
    let mut kv_5l_burst_rem: usize = 0;
    if allow_5l_burst
        && kv_5l_burst_toks > 0
        && init_l == 4
        && (prompt_has_kv_mount || !turn0_mounted_files.is_empty())
        && eng.max_passes >= 5
    {
        let cnt = pos.saturating_sub(synced_pos[4]);
        eng.mirror_pass_kv_cs_range(synced_pos[4], cnt, 3, 5, true);
        synced_pos[4] = pos;
        cur_loops = 5;
        apply_loops(eng, 5);
        kv_5l_burst_rem = kv_5l_burst_toks;
        eprintln!("[swe-5l-burst pos={pos} -> 5L for {kv_5l_burst_toks} Turn-0 KV-mount integration toks, then 4L]");
    }
    let docker_deep_cap: Option<usize> = if active_docker_cid.is_some() {
        Some(6144)
    } else {
        turbo.exec_think_cap
    };
    let mut turn_think_cap_override: Option<usize> = turbo.exec_think_cap;
    let mut mode_think_cap: Option<usize> = docker_deep_cap;
    let mut active_mode: &'static str = "deep";
    let mut turn_think_toks = 0usize;
    let mut rep = RepetitionGuard::new();

    // Seamlessly mirror per-pass KV + conv state from lower exact passes up to `target_l` (`<0.2 ms`, 0 KV discard).
    let sync_to_target = |eng: &Engine, cur_l: &mut usize, synced: &mut [usize; 6], end_pos: usize, target_l: usize| {
        let tgt = target_l.clamp(2, init_l);
        for p in 0..(*cur_l).min(6) {
            synced[p] = end_pos;
        }
        if tgt > *cur_l {
            for p in *cur_l..tgt {
                let count = end_pos.saturating_sub(synced[p]);
                eng.mirror_pass_kv_cs_range(synced[p], count, p - 1, p + 1, true);
                synced[p] = end_pos;
            }
        }
        if *cur_l != tgt {
            *cur_l = tgt;
            apply_loops(eng, tgt);
        }
    };

    let apply_reasoning_mode = |eng: &Engine,
                                mode: &'static str,
                                active_m: &mut &'static str,
                                m_cap: &mut Option<usize>,
                                cur_l: &mut usize| {
        if *active_m == mode {
            return;
        }
        *active_m = mode;
        let mut cfg = base_think_steer_cfg;
        match mode {
            "exec" => {
                // Disable negative dyn_think extension during 1-file execution & enforce 3,072-tok per-step think cap!
                cfg.extend_scale = 0.0;
                eng.think_steer_cfg.set(cfg);
                *m_cap = Some(turbo.exec_think_cap.unwrap_or(3072));
            }
            "chat" => {
                // T0 trivial chat / lookup: automatic 1L scale-down (~185 t/s), zero LoRA, short cap.
                cfg.extend_scale = 0.0;
                cfg.dyn_mode = false;
                eng.think_steer_cfg.set(cfg);
                *m_cap = Some(256);
                if *cur_l != 1 {
                    *cur_l = 1;
                    apply_loops(eng, 1);
                }
            }
            "fast" => {
                // Pure text / easy fast-skip: 3L unsteered, short think cap.
                cfg.extend_scale = 0.0;
                cfg.dyn_mode = false;
                eng.think_steer_cfg.set(cfg);
                *m_cap = Some(512);
                let fast_l = 3usize.min(init_l);
                if *cur_l > fast_l {
                    *cur_l = fast_l;
                    apply_loops(eng, fast_l);
                }
            }
            _ => {
                // "deep": restore full dyn_think (6,144-tok planning cap in Docker SWE; unbounded for math/CP).
                eng.think_steer_cfg.set(base_think_steer_cfg);
                *m_cap = docker_deep_cap;
            }
        }
        eprintln!("[swe-mode] switched -> [MODE:{mode}] cap={:?} loops={}", *m_cap, *cur_l);
    };
    // In Docker `+swe_pi` mode, immediately enable contract-only `+dyn_think` (`[MODE:exec]`: +2.5 contraction ON,
    // extend_scale=0.0 so L17 never blocks tool calls) while keeping full 4L<->3L Heartbeat & Basin-Lock active!
    if swe_pi && active_docker_cid.is_some() {
        apply_reasoning_mode(eng, "exec", &mut active_mode, &mut mode_think_cap, &mut cur_loops);
    }

    loop {
        let ctx_rem = max_ctx.saturating_sub(pos + 64);
        if ctx_rem < 32 { break; }
        let base_think_headroom = max_ctx.saturating_sub(pos + answer_reserve);
        let eff_cap = match (turn_think_cap_override, mode_think_cap) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let think_headroom = eff_cap.map_or(base_think_headroom, |c| c.min(base_think_headroom));
        // In `+swe_pi` mode, cap a single generation turn at 8192 tokens so a runaway turn can never hang for 8+ minutes!
        let phase_budget = if swe_pi { ctx_rem.min(8192) } else { ctx_rem };

        let mut need_close_think = false;
        let mut need_wave_compact = false;
        let mut need_frontload_check = false;
        let mut need_ramp_target: Option<usize> = None;
        let mut need_fast_emit = false;
        let mut need_5l_stepdown = false;
        let mut hit_ans_stop = false;
        let wave_trigger_lim = wave_cfg.and_then(|(stall_toks, max_waves)| {
            if wave_idx + 1 < max_waves { Some(stall_toks) } else { None }
        });
        let frontload_trigger_lim = frontload_cfg.and_then(|(hi, lo, ptoks, _)| {
            if !frontload_checked && cur_loops == hi && lo < hi { Some(ptoks) } else { None }
        });
        let next_ramp_step: Option<(usize, usize)> = ramp_cfg.and_then(|r| {
            r.steps[..r.n_steps]
                .iter()
                .copied()
                .find(|&(_, tgt_l)| tgt_l > cur_loops)
        });
        let can_fast_emit = fast_emit_target.is_some_and(|fe_l| cur_loops > fe_l);
        let active_loops = cur_loops;
        l17_state.in_think = in_thinking;
        let l17_arg = if kv_5l_burst_rem > 0 {
            None
        } else {
            l17_ctrl_cfg.map(|(dd, sd, bc, min_w, max_w, max_waves, hb_iv, hb_toks)| {
                (
                    dspark::L17CtrlCfg {
                        drop_delta: dd,
                        spike_delta: sd,
                        basin_cos: bc,
                        min_wave_toks: min_w,
                        max_wave_toks: max_w,
                        wave_allowed: wave_idx + 1 < if active_docker_cid.is_some() { max_waves.max(docker_max_waves) } else { max_waves },
                        hb_interval: hb_iv,
                        hb_toks,
                    },
                    &mut l17_state,
                )
            })
        };
        let (turn_toks, stats) = dspark::generate_spec_dense_varloop(
            eng, ds, Some(&mut sam), pos, cur_tok, phase_budget, 0,
            temp, top_p, top_k, rng, emargin_cfg, probe_cfg, l17_arg,
            |t| {
                if is_stop(tk, t) {
                    return false;
                }
                if t == think_id && allow_think {
                    if !think_closed {
                        in_thinking = true;
                        turn_think_toks = 0;
                        rep.reset();
                        return true;
                    } else if swe_pi {
                        // Model tried to re-open `<|content_thought|>` AFTER `exec_cap` already closed thinking!
                        // Keep `in_thinking = true` with a tiny grace cap (512 tok) so it can NEVER escape uncapped!
                        in_thinking = true;
                        turn_think_toks = think_headroom.saturating_sub(512);
                        rep.reset();
                        return true;
                    }
                }
                if t == text_id {
                    in_thinking = false;
                    turn_think_toks = 0;
                    rep.reset();
                    if can_fast_emit {
                        need_fast_emit = true;
                        return false;
                    }
                    return true;
                }
                if tool_call_id != 0 && t == tool_call_id {
                    in_thinking = false;
                    rep.reset();
                    return true;
                }
                rep.push(t);
                if in_thinking {
                    turn_think_toks += 1;
                    wave_think_toks += 1;
                    total_think_toks += 1;
                    if let Some(flim) = frontload_trigger_lim {
                        if total_think_toks >= flim {
                            need_frontload_check = true;
                            return false;
                        }
                    }
                    if let Some((rlim, tgt_l)) = next_ramp_step {
                        if total_think_toks >= rlim {
                            need_ramp_target = Some(tgt_l);
                            return false;
                        }
                    }
                    if let Some(wlim) = wave_trigger_lim {
                        if wave_think_toks >= wlim {
                            need_wave_compact = true;
                            return false;
                        }
                    }
                    if rep.is_usefulness_dropped() || turn_think_toks >= think_headroom {
                        need_close_think = true;
                        return false;
                    }
                } else {
                    if rep.is_looping() {
                        hit_ans_stop = true;
                        return false;
                    }
                }
                if kv_5l_burst_rem > 0 {
                    kv_5l_burst_rem -= 1;
                    if kv_5l_burst_rem == 0 {
                        need_5l_stepdown = true;
                        return false;
                    }
                }
                true
            },
        );
        gen_ms += stats.total_wall_ms;
        total_gen += turn_toks.len();
        sum_loop_toks += turn_toks.len() * active_loops;
        sum_acc_toks += stats.tokens_emitted;
        sum_steps += stats.steps;
        sum_esc += stats.escalated_steps;
        for p in 0..cur_loops.min(6) {
            synced_pos[p] = stats.end_pos;
        }
        let turn_str = decode_str(tk, &turn_toks);
        full_text.push_str(&turn_str);
        cur_msg_text.push_str(&turn_str);
        if stats.probe_escalated {
            probe_escalated = true;
            break;
        }

        // Event-driven L17 inter-pass spike / zero-mirror drop / certainty-triggered Whiteboard Swap Mode!
        match stats.l17_event {
            dspark::L17Event::DropTo3L => {
                if cur_loops > 3 {
                    cur_loops = 3;
                    apply_loops(eng, cur_loops);
                    l17_state.on_depth_switch();
                }
                if let Some(pt) = stats.pending_tok {
                    let t_sw = Instant::now();
                    if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                        eng, ds, stats.end_pos, &[pt], true, temp, top_p, top_k, rng,
                    ) {
                        prefill_ms += t_sw.elapsed().as_secs_f64() * 1e3;
                        pos = stats.end_pos + 1;
                        for p in 0..cur_loops.min(6) { synced_pos[p] = pos; }
                        cur_tok = next_tok;
                        continue;
                    }
                }
            }
            dspark::L17Event::SpikeTo4L => {
                sync_to_target(eng, &mut cur_loops, &mut synced_pos, stats.end_pos, init_l);
                l17_state.on_depth_switch();
                if let Some(pt) = stats.pending_tok {
                    let t_sw = Instant::now();
                    if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                        eng, ds, stats.end_pos, &[pt], true, temp, top_p, top_k, rng,
                    ) {
                        prefill_ms += t_sw.elapsed().as_secs_f64() * 1e3;
                        pos = stats.end_pos + 1;
                        for p in 0..cur_loops.min(6) { synced_pos[p] = pos; }
                        cur_tok = next_tok;
                        continue;
                    }
                }
            }
            dspark::L17Event::WhiteboardSwap => {
                let swe_kv_ok = if swe_pi {
                    stats.end_pos * 20 < max_ctx * 17
                } else {
                    stats.end_pos * 4 < max_ctx * 3
                };
                if active_docker_cid.is_some() && swe_kv_ok && stale_tool_turns < 3 {
                    // Do not interrupt active multi-file SWE exploration on L17 basin-cos before 85% KV (swe_pi) / 75% KV.
                    l17_state.reset_wave();
                    if let Some(pt) = stats.pending_tok {
                        let t_sw = Instant::now();
                        if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                            eng, ds, stats.end_pos, &[pt], true, temp, top_p, top_k, rng,
                        ) {
                            prefill_ms += t_sw.elapsed().as_secs_f64() * 1e3;
                            pos = stats.end_pos + 1;
                            for p in 0..cur_loops.min(6) { synced_pos[p] = pos; }
                            cur_tok = next_tok;
                            continue;
                        }
                    }
                } else {
                    need_wave_compact = true;
                }
            }
            dspark::L17Event::GracefulFinish => {
                let swe_kv_ok = if swe_pi {
                    stats.end_pos * 20 < max_ctx * 17
                } else {
                    stats.end_pos * 4 < max_ctx * 3
                };
                if active_docker_cid.is_some() && swe_kv_ok {
                    l17_state.reset_wave();
                    if let Some(pt) = stats.pending_tok {
                        let t_sw = Instant::now();
                        if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                            eng, ds, stats.end_pos, &[pt], true, temp, top_p, top_k, rng,
                        ) {
                            prefill_ms += t_sw.elapsed().as_secs_f64() * 1e3;
                            pos = stats.end_pos + 1;
                            for p in 0..cur_loops.min(6) { synced_pos[p] = pos; }
                            cur_tok = next_tok;
                            continue;
                        }
                    }
                } else {
                    need_close_think = true;
                }
            }
            dspark::L17Event::None => {}
        }

        // Front-loaded 4L Plan -> zero-mirror step-down to `lo` (`3L` or `2L` + ws5p_safe) if plan confidence is high!
        if need_frontload_check {
            frontload_checked = true;
            if let Some((_, lo_l, _, acc_thr)) = frontload_cfg {
                let plan_acc = (sum_acc_toks as f32) / (sum_steps.max(1) as f32);
                if plan_acc >= acc_thr && lo_l < cur_loops {
                    cur_loops = lo_l;
                    apply_loops(eng, cur_loops);
                }
            }
            if let Some(pt) = stats.pending_tok {
                let t_fl = Instant::now();
                if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                    eng, ds, stats.end_pos, &[pt], true, temp, top_p, top_k, rng,
                ) {
                    prefill_ms += t_fl.elapsed().as_secs_f64() * 1e3;
                    pos = stats.end_pos + 1;
                    for p in 0..cur_loops.min(6) { synced_pos[p] = pos; }
                    cur_tok = next_tok;
                    continue;
                }
            }
        }

        // Seamless in-place sliding step-up (e.g. 2L -> 3L -> 4L, zero KV discard, <0.2ms pass mirror!)
        if let Some(tgt_l) = need_ramp_target {
            sync_to_target(eng, &mut cur_loops, &mut synced_pos, stats.end_pos, tgt_l);
            if let Some(pt) = stats.pending_tok {
                let t_ru = Instant::now();
                if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                    eng, ds, stats.end_pos, &[pt], true, temp, top_p, top_k, rng,
                ) {
                    prefill_ms += t_ru.elapsed().as_secs_f64() * 1e3;
                    pos = stats.end_pos + 1;
                    for p in 0..cur_loops.min(6) { synced_pos[p] = pos; }
                    cur_tok = next_tok;
                    continue;
                }
            }
        }

        // Instant step-down from 5L post-KV-insert integration burst back to 4L on the very next token!
        if need_5l_stepdown {
            cur_loops = init_l;
            apply_loops(eng, cur_loops);
            if let Some(pt) = stats.pending_tok {
                let t_5d = Instant::now();
                if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                    eng, ds, stats.end_pos, &[pt], true, temp, top_p, top_k, rng,
                ) {
                    prefill_ms += t_5d.elapsed().as_secs_f64() * 1e3;
                    pos = stats.end_pos + 1;
                    for p in 0..cur_loops.min(6) { synced_pos[p] = pos; }
                    cur_tok = next_tok;
                    continue;
                }
            }
        }

        // Seamless fast code/answer emission step-down (e.g. 4L -> 3L or 4L -> 2L) on `<|content_text|>`
        if need_fast_emit {
            if let (Some(pt), Some(fe_l)) = (stats.pending_tok, fast_emit_target) {
                cur_loops = fe_l;
                apply_loops(eng, cur_loops);
                let t_fe = Instant::now();
                if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                    eng, ds, stats.end_pos, &[pt], true, temp, top_p, top_k, rng,
                ) {
                    prefill_ms += t_fe.elapsed().as_secs_f64() * 1e3;
                    pos = stats.end_pos + 1;
                    for p in 0..cur_loops.min(6) { synced_pos[p] = pos; }
                    cur_tok = next_tok;
                    continue;
                }
            }
        }

        let mut force_wave_sheriff = false;
        let wave_pos_hit = if swe_pi {
            stats.end_pos * 20 >= max_ctx * 17 // 85% of ctx — stay strictly linear append-only KV unless genuinely near full!
        } else {
            stats.end_pos * 4 >= max_ctx * 3
        };
        let docker_wave_trigger = active_docker_cid.is_some()
            && wave_snap.is_some()
            && wave_idx + 1 < docker_max_waves
            && (need_wave_compact || wave_pos_hit || tool_calls >= hard_tool_safety_cap);
        if docker_wave_trigger {
            // Snapshot a bisectable git checkpoint commit before ANY Wave rewind (including L17 WhiteboardSwap!)
            // so a later wall timeout never loses working-tree edits!
            if let Some(ref cid) = active_docker_cid {
                if had_docker_edit && swe_is_git_repo && !cid.starts_with("local:") {
                    let ckpt_msg = format!("checkpoint: pre-wave-{}", wave_idx + 1);
                    let _ = std::process::Command::new("docker")
                        .args([
                            "exec", cid, "bash", "-lc",
                            &format!("cd /app && git -c safe.directory=* add -A && git -c safe.directory=* -c user.name=agent -c user.email=agent@local commit -m '{ckpt_msg}' || true"),
                        ])
                        .output();
                }
            }
            let max_sh_rounds = if swe_pi && swe_oracle { 2usize } else { 1usize };
            if swe_pi && swe_sheriff && had_docker_edit && edge_audit_turns < max_sh_rounds {
                eprintln!(
                    "[swe-wave-sheriff pos={} tools={tool_calls} l17_wb={need_wave_compact} -> routing Wave checkpoint through Oracle + Cold Sheriff KV-Collapse]",
                    stats.end_pos
                );
                force_wave_sheriff = true;
                need_wave_compact = false;
                need_close_think = false;
            } else {
                need_wave_compact = true;
                need_close_think = false;
            }
        }

        if need_wave_compact {
            if let Some((ref cs_snap, ref swa_snap)) = wave_snap {
                // Wave compaction Step A: SWE-native handoff when Docker active, algorithm Whiteboard otherwise.
                let wb_ask = if active_docker_cid.is_some() && swe_pi {
                    "<|end_message|><|message_user|><|content_text|>Context is nearly full; pausing to refresh your Explore-and-Index state (all edits in /app and .ikv file caches are preserved). Do NOT summarize file contents in prose and do NOT invoke tools; emit ONLY 3 terse index lines:\n1. EDITED: <file:line_range -> symbol changed>\n2. TESTS: <exact test cmd + passing/failing counts>\n3. NEXT: <exact file:symbol bug to fix next (or 'DONE')><|end_message|><|message_model|><|content_text|>"
                } else if active_docker_cid.is_some() {
                    "<|end_message|><|message_user|><|content_text|>Pause for a quick SWE Whiteboard handoff so we can resume cleanly with a fresh context (all your edits in /app are preserved). Do NOT invoke any tools here; write 5 concise plain-text bullets only:\n1. Exact files edited/created in /app so far and current git branch/status.\n2. Verified facts: key symbol names, architecture contracts, test command, and passing tests.\n3. Dead-ends, bugs, or hypotheses ruled out (so we do not repeat them).\n4. Remaining failing tests or spec requirements not yet implemented.\n5. Exact next `plan` step or `edit_file`/`write_file` action and verification command to run immediately on resume.<|end_message|><|message_model|><|content_text|>"
                } else {
                    "<|end_message|><|message_user|><|content_text|>Pause for a moment and write a concise 5-bullet planning whiteboard so we can reset and try a cleaner approach:\n1. Constraints & required Big-O complexity.\n2. Verified facts or small-N patterns found so far.\n3. Approach to rule out (and why it stalled or failed).\n4. A fundamentally different algorithm and invariant to try next.\n5. Exact wb_check(brute, fast, examples, gen) + wb_bench(fast, N_max) test to run via python_exec before coding the final solution.<|end_message|><|message_model|><|content_text|>"
                };
                let mut wb_ask_toks = Vec::with_capacity(144);
                if let Some(pt) = stats.pending_tok { wb_ask_toks.push(pt); }
                wb_ask_toks.extend(tk.encode(wb_ask, true));
                if let Some((min_l, max_l, _)) = emargin_cfg {
                    eng.mirror_pass_kv_cs_range(stats.end_pos, 0, min_l - 1, max_l, true);
                } else {
                    sync_to_target(eng, &mut cur_loops, &mut synced_pos, stats.end_pos, init_l);
                }
                apply_loops(eng, init_l);
                cur_loops = init_l;
                let t_wbp = Instant::now();
                if let Some(wb_tok0) = dspark::prefill_dense_append_with_dspark(
                    eng, ds, stats.end_pos, &wb_ask_toks, true, temp, top_p, top_k, rng,
                ) {
                    prefill_ms += t_wbp.elapsed().as_secs_f64() * 1e3;
                    let wb_pos0 = stats.end_pos + wb_ask_toks.len();
                    let wb_gen_cap = if active_docker_cid.is_some() { 512 } else { 384 };
                    let (wb_toks, wb_stats) = dspark::generate_spec_dense_varloop(
                        eng, ds, None, wb_pos0, wb_tok0, wb_gen_cap, 0,
                        temp, top_p, top_k, rng, emargin_cfg, None, None,
                        |t| !is_stop(tk, t),
                    );
                    gen_ms += wb_stats.total_wall_ms;
                    total_gen += wb_toks.len();
                    sum_loop_toks += wb_toks.len() * cur_loops;
                    sum_acc_toks += wb_stats.tokens_emitted;
                    sum_steps += wb_stats.steps;
                    let wb_card = decode_str(tk, &wb_toks)
                        .replace("<|end_message|>", "")
                        .replace("<|content_model_end_sampling|>", "")
                        .trim()
                        .to_string();
                    wave_idx += 1;
                    if active_docker_cid.is_some() {
                        let preview = wb_card.replace('\n', " ").chars().take(140).collect::<String>();
                        eprintln!("[swe-wb wave={wave_idx} from_pos={} tools={total_tool_calls}] {preview}", stats.end_pos);
                    }
                    if !prev_wb_notes.is_empty() { prev_wb_notes.push_str("\n---\n"); }
                    prev_wb_notes.push_str(&format!("[Planning Whiteboard #{wave_idx}]\n{wb_card}"));
                    full_text.push_str(&format!("\n<|whiteboard_wave_{wave_idx}|>\n{wb_card}\n"));
                    cur_msg_text.clear();

                    // Wave compaction Step B: Zero-RoPE <1ms KV rewind to exact prompt snapshot!
                    // Full-attention KV rows [0..prompt_end_pos] remain bit-exact untouched (no RoPE!).
                    unsafe {
                        std::ptr::copy_nonoverlapping(cs_snap.as_ptr(), eng.cs.contents().as_ptr() as *mut u8, cs_snap.len());
                        let b = eng.kv_swa.borrow();
                        std::ptr::copy_nonoverlapping(swa_snap.as_ptr(), b.contents().as_ptr() as *mut u8, swa_snap.len());
                    }
                    synced_pos[4] = 0;
                    kv_5l_burst_rem = 0;
                    files_in_kv.clear();
                    let build_repo_index = |cid_s: &str| -> String {
                        if cid_s.starts_with("local:") {
                            return String::new();
                        }
                        let py_idx = r#"import os, re
exts = {'.py','.go','.ts','.tsx','.js','.rs','.cc','.cpp','.c','.h','.hpp','.md'}
skip = {'.git','node_modules','__pycache__','.pytest_cache','dist','build','target','.venv','input','artifacts'}
pat = re.compile(r'^\s*(?:export\s+)?(?:async\s+)?(?:def|class|func|type|const|struct|enum|interface|fn)\s+([A-Za-z_][A-Za-z0-9_]*)')
rows = []
for root, dirs, files in os.walk('/app'):
    dirs[:] = sorted(d for d in dirs if d not in skip and not d.startswith('.'))
    for fn in sorted(files):
        ext = os.path.splitext(fn)[1]
        if ext not in exts: continue
        p = os.path.join(root, fn)
        rel = os.path.relpath(p, '/app')
        try:
            lines = open(p, errors='ignore').read().splitlines()
        except Exception:
            continue
        syms = []
        for i, ln in enumerate(lines, 1):
            m = pat.match(ln)
            if m and len(syms) < 8:
                syms.append(f"{m.group(1)}:{i}")
        rows.append(f"- {rel} ({len(lines)}L)" + (f" [{', '.join(syms)}]" if syms else ""))
        if len(rows) >= 24: break
    if len(rows) >= 24: break
print("\n".join(rows))"#;
                        std::process::Command::new("docker")
                            .args(["exec", cid_s, "python3", "-c", py_idx])
                            .output()
                            .ok()
                            .map(|o| String::from_utf8_lossy(&o.stdout).trim().chars().take(1400).collect::<String>())
                            .unwrap_or_default()
                    };
                    let wb_resume = if let Some(ref cid) = active_docker_cid {
                        if swe_pi {
                            let repo_idx = build_repo_index(cid);
                            let idx_blk = if repo_idx.is_empty() {
                                String::new()
                            } else {
                                format!("\n\n[EXPLORE-AND-INDEX: /app SYMBOL MAP (verbatim .ikv mountable via read_file)]\n{repo_idx}")
                            };
                            let git_snap = if !cid.starts_with("local:") {
                                std::process::Command::new("docker")
                                    .args(["exec", cid, "bash", "-lc", "cd /app && git -c safe.directory=* status -s 2>/dev/null | head -20"])
                                    .output()
                                    .ok()
                                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                                    .unwrap_or_default()
                            } else {
                                String::new()
                            };
                            let gs_blk = if git_snap.is_empty() {
                                String::new()
                            } else {
                                format!("\n\n[CURRENT /app git status -s]\n{git_snap}")
                            };
                            format!(
                                "<|message_user|><|content_text|>Resuming with a fresh KV from your Explore-and-Index map (all edits in /app and .ikv caches are preserved). Pull ONLY exact needed line ranges via `read_file` (instant .ikv paste); do NOT re-read finished files. Proceed directly to the next edit/test and finish:\n{prev_wb_notes}{idx_blk}{gs_blk}<|end_message|>"
                            )
                        } else {
                            let board_snap = if std::path::Path::new(&plan_board_path).exists() {
                                let (_, btxt) = run_inkling_plan_tool(&plan_board_path, cid, "plan show");
                                format!("\n\n[CURRENT INKLING-PLAN BOARD]\n{btxt}")
                            } else {
                                String::new()
                            };
                            format!(
                                "<|message_user|><|content_text|>Resuming with a fresh context window from your SWE Whiteboard handoff (all your previous edits in /app are preserved). Do NOT repeat read-only exploration or ruled-out approaches; immediately continue via `plan` (`session start <id>`) / `edit_file` / `write_file`, verify all edge invariants, and commit cleanly if requested:\n{prev_wb_notes}{board_snap}<|end_message|>"
                            )
                        }
                    } else {
                        format!(
                            "<|message_user|><|content_text|>Here are your planning whiteboard notes from your earlier attempt. Do NOT repeat the ruled-out approach; immediately verify the new strategy in python_exec using pre-imported wb_check(brute, fast, examples, gen) and wb_bench(fast, big_args), fix any counterexample, and return the final solution:\n{prev_wb_notes}<|end_message|>"
                        )
                    };
                    let wb_resume_toks = tk.encode(&wb_resume, true);
                    sam = DualSamDrafter::new(6, dspark::DS_MAX_SPEC);
                    sam.add_static_tokens(ptoks);
                    sam.add_static_tokens(&wb_resume_toks);
                    sam.prime_cursors(ptoks);
                    for &t in &wb_resume_toks { sam.observe_committed(t); }
                    cur_loops = init_l;
                    apply_loops(eng, init_l);
                    let t_rw = Instant::now();
                    if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                        eng, ds, prompt_end_pos, &wb_resume_toks, true, temp, top_p, top_k, rng,
                    ) {
                        prefill_ms += t_rw.elapsed().as_secs_f64() * 1e3;
                        pos = prompt_end_pos + wb_resume_toks.len();
                        for p in 0..cur_loops.min(6) { synced_pos[p] = pos; }
                        cur_tok = next_tok;
                        wave_think_toks = 0;
                        frontload_checked = false;
                        l17_state.reset_wave();
                        think_closed = false;
                        in_thinking = false;
                        stale_tool_turns = 0;
                        if active_docker_cid.is_some() {
                            tool_calls = 0;
                            tool_exhausted_warned = false;
                        }
                        turn_think_cap_override = if swe_pi { turbo.exec_think_cap } else { None };
                        rep.reset();
                        continue;
                    }
                }
            }
        }

        if need_close_think {
            let first_close = !think_closed;
            think_closed = true;
            in_thinking = false;
            rep.reset();
            let close_msg = if active_docker_cid.is_some() && enable_tool && tool_calls < hard_tool_safety_cap {
                if swe_pi && first_close {
                    "<|end_message|><|message_system|><|content_text|>[Think cap reached: do NOT think further — invoke `read_file`, `edit_file`, `write_file`, or `bash` right now, or emit your final summary if complete.]<|end_message|><|message_model|>"
                } else if swe_pi {
                    "<|end_message|><|message_model|><|content_text|>"
                } else if first_close {
                    "<|end_message|><|message_system|><|content_text|>[EXEC THINK CAP REACHED: Act immediately — invoke `edit_file`, `write_file`, `plan`, or `bash` now, or emit your final summary if complete.]<|end_message|><|message_model|>"
                } else {
                    "<|end_message|><|message_model|><|content_text|>"
                }
            } else {
                "<|end_message|><|message_model|><|content_text|>"
            };
            full_text.push_str(close_msg);
            cur_msg_text.push_str(close_msg);
            let mut append_toks = Vec::with_capacity(48);
            if let Some(pt) = stats.pending_tok { append_toks.push(pt); }
            append_toks.extend(tk.encode(close_msg, true));
            for &t in &append_toks { sam.observe_committed(t); }
            if let Some((min_l, max_l, _)) = emargin_cfg {
                eng.mirror_pass_kv_cs_range(stats.end_pos, 0, min_l - 1, max_l, true);
                apply_loops(eng, init_l);
            } else if let Some(fe_l) = fast_emit_target {
                if cur_loops > fe_l {
                    cur_loops = fe_l;
                    apply_loops(eng, cur_loops);
                }
            }
            let t_ap = Instant::now();
            if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                eng, ds, stats.end_pos, &append_toks, true, temp, top_p, top_k, rng,
            ) {
                prefill_ms += t_ap.elapsed().as_secs_f64() * 1e3;
                pos = stats.end_pos + append_toks.len();
                for p in 0..cur_loops.min(6) { synced_pos[p] = pos; }
                cur_tok = next_tok;
                continue;
            }
        }

        let hit_stop = turn_toks.last().copied().is_some_and(|t| is_stop(tk, t));
        let tool_ctx_ok = stats.end_pos + 1536 < max_ctx;
        let mut force_sheriff_checkpoint = force_wave_sheriff;
        if !hit_ans_stop
            && !force_wave_sheriff
            && enable_tool
            && hit_stop
        {
            if let Some(tool_call) = extract_tool_call(&cur_msg_text, active_docker_cid.is_some()) {
                let tool_name = tool_call.name();
                let new_code = seen_tool_codes.insert(tool_call.dedup_key());
                let mut trigger_session_rewind: Option<(String, String)> = None;
                let mut trigger_missing_info: Option<String> = None;
                let missing_info_mode = std::env::var("ERISINKY_BUILDER_MISSING_INFO_MODE").map(|v| v == "1").unwrap_or(false);
                let tool_out = if tool_calls < hard_tool_safety_cap && tool_ctx_ok {
                    tool_calls += 1;
                    total_tool_calls += 1;
                    if active_docker_cid.is_some() {
                        eprintln!(
                            "[swe-tool w{wave_idx} #{total_tool_calls} pos={} m={active_mode}] {tool_name}: {}",
                            stats.end_pos,
                            tool_call.preview()
                        );
                    }
                    let mut out = match &tool_call {
                        ToolCall::MissingInfo(need) => {
                            let clean_need = need.replace('\n', " ").trim().chars().take(400).collect::<String>();
                            eprintln!("[MISSING_INFO_SIGNAL] {clean_need}");
                            trigger_missing_info = Some(clean_need.clone());
                            format!("[MISSING_INFO_SIGNAL ACCEPTED: `{clean_need}` — handing back to Plan Researcher to repopulate/fix KV cache.]")
                        }
                        ToolCall::Plan(plan_args) => {
                            if let Some(ref cid) = active_docker_cid {
                                let (ok, pout) = run_inkling_plan_tool(&plan_board_path, cid, plan_args);
                                if ok && pout.contains("=== 1-FILE SESSION START:") {
                                    let sid = pout
                                        .split("=== 1-FILE SESSION START:")
                                        .nth(1)
                                        .and_then(|s| s.split_whitespace().next())
                                        .unwrap_or("s1")
                                        .to_string();
                                    if active_rewound_session.as_deref() == Some(sid.as_str()) {
                                        format!(
                                            "[SESSION ALREADY ACTIVE: `{sid}` is ALREADY mounted in your context above. Do NOT re-run `triage`, `kv pack`, `plan add`, or `session start {sid}`! Proceed DIRECTLY to `edit_file`/`write_file` on the target file, then verify with `plan(cmd=\"oracle run {sid} && session done {sid}\")`.]"
                                        )
                                    } else {
                                        trigger_session_rewind = Some((sid, pout.clone()));
                                        pout
                                    }
                                } else {
                                    if ok && (pout.contains("SESSION DONE:") || pout.contains("SESSION PAUSED:")) {
                                        active_rewound_session = None;
                                    }
                                    pout
                                }
                            } else {
                                "Tool execution error: no active docker container".to_string()
                            }
                        }
                        ToolCall::ReadFile { path, start_line, end_line } => {
                            if let Some(ref cid) = active_docker_cid {
                                let np = norm_app_path(path);
                                if start_line.is_none() && end_line.is_none() && files_in_kv.contains(&np) {
                                    format!("[ALREADY IN CONTEXT: `{np}` is already mounted/read verbatim above and unmodified since last read. Do NOT re-read it — proceed directly to editing or testing.]")
                                } else if missing_info_mode && !np.starts_with("/tmp/") {
                                    // Pure-Builder mode: intercept unmounted read_file as an instant `missing_info` signal
                                    // so Plan Researcher mounts/fixes the KV cache instead of letting Builder burn read-only turns!
                                    let sig = format!("read_file:{np} (lines {:?}..{:?})", start_line, end_line);
                                    eprintln!("[MISSING_INFO_SIGNAL] {sig}");
                                    trigger_missing_info = Some(sig.clone());
                                    format!("[MISSING_INFO_SIGNAL INTERCEPTED: `{sig}` — handing back to Plan Researcher to mount missing context cleanly in KV.]")
                                } else {
                                    let r = run_docker_read_file(cid, path, *start_line, *end_line);
                                    if start_line.is_none() && end_line.is_none() && r.starts_with("[FILE ") && !r.contains("truncated") {
                                        files_in_kv.insert(np);
                                    }
                                    r
                                }
                            } else {
                                "Tool execution error: no active docker container".to_string()
                            }
                        }
                        ToolCall::EditFile { path, old_text, new_text } => {
                            if let Some(ref cid) = active_docker_cid {
                                let np = norm_app_path(path);
                                files_in_kv.remove(&np);
                                seen_bash_since_edit.clear();
                                seen_test_base_since_edit.clear();
                                consec_tmp_writes = 0;
                                consec_dup_blocks = 0;
                                run_docker_edit_file(cid, path, old_text, new_text)
                            } else {
                                "Tool execution error: no active docker container".to_string()
                            }
                        }
                        ToolCall::WriteFile { path, content } => {
                            if let Some(ref cid) = active_docker_cid {
                                let np = norm_app_path(path);
                                files_in_kv.remove(&np);
                                seen_bash_since_edit.clear();
                                seen_test_base_since_edit.clear();
                                consec_tmp_writes = 0;
                                run_docker_write_file(cid, path, content)
                            } else {
                                "Tool execution error: no active docker container".to_string()
                            }
                        }
                        ToolCall::Bash(cmd) => {
                            if let Some(ref cid) = active_docker_cid {
                                // 1. Strip optional leading `cd /app && ` for clean analysis & compound `cat` dedup.
                                let trimmed = cmd.trim();
                                let core_cmd = trimmed
                                    .strip_prefix("cd /app && ")
                                    .or_else(|| trimmed.strip_prefix("cd /app; "))
                                    .unwrap_or(trimmed)
                                    .trim();
                                let cl = core_cmd.to_ascii_lowercase();
                                let writes_task_mem = core_cmd.contains("/tmp/task_memory.md");
                                let writes_only_tmp = !writes_task_mem
                                    && (core_cmd.contains("cat > /tmp/") || core_cmd.contains("cat >/tmp/") || core_cmd.contains("tee /tmp/"))
                                    && !core_cmd.contains("/app/");
                                let is_py_heredoc_test = (core_cmd.contains("python3 - <<") || core_cmd.contains("python - <<"))
                                    && !core_cmd.contains("open(") && !core_cmd.contains("write_text");
                                let writes_app_file = (!writes_only_tmp && (core_cmd.contains("cat >") || core_cmd.contains("sed -i") || core_cmd.contains("tee ") || core_cmd.contains("> /app/") || core_cmd.contains(">>/app/") || core_cmd.contains(">> /app/")))
                                    || (!is_py_heredoc_test && (core_cmd.contains("python3 - <<") || core_cmd.contains("python - <<")))
                                    || ((core_cmd.contains("cp ") || core_cmd.contains("mv ")) && core_cmd.contains("/app/"))
                                    || ((core_cmd.contains("open('/app/") || core_cmd.contains("open(\"/app/") || core_cmd.contains("write_text(")) && core_cmd.contains("/app/"))
                                    || core_cmd.contains("git apply") || core_cmd.contains("patch ");
                                let is_git_commit = cl.contains("git commit") || cl.contains("git add");
                                let is_slow_test_cmd = cl.contains("stestr run") || cl.contains("pytest") || cl.contains("go test")
                                    || cl.contains("cargo test") || cl.contains("vitest") || cl.contains("npm test")
                                    || cl.contains("pnpm test") || cl.contains("make test") || cl.contains("bun test");
                                let test_base_key = if is_slow_test_cmd && !writes_app_file {
                                    Some(core_cmd.split('|').next().unwrap_or(core_cmd).trim().to_string())
                                } else {
                                    None
                                };

                                // 2. Intercept pure single- or multi-file `cat`/`nl` when ALL target files are already unmodified in KV!
                                let no_meta = !core_cmd.contains('\n')
                                    && !core_cmd.contains('|')
                                    && !core_cmd.contains('>')
                                    && !core_cmd.contains('<')
                                    && !core_cmd.contains(';')
                                    && !core_cmd.contains('&')
                                    && !core_cmd.contains('*')
                                    && !core_cmd.contains('?')
                                    && !core_cmd.contains('$')
                                    && !core_cmd.contains('`');
                                let mut blocked_msg: Option<String> = None;
                                if no_meta {
                                    let toks: Vec<&str> = core_cmd.split_whitespace().collect();
                                    let cand_paths: Vec<&str> = match toks.as_slice() {
                                        ["cat", rest @ ..] if !rest.is_empty() && rest.iter().all(|p| !p.starts_with('-')) => rest.to_vec(),
                                        ["cat", "-n", rest @ ..] | ["nl", "-ba", rest @ ..] | ["nl", rest @ ..] if !rest.is_empty() && rest.iter().all(|p| !p.starts_with('-')) => rest.to_vec(),
                                        _ => Vec::new(),
                                    };
                                    if !cand_paths.is_empty() {
                                        let norm_paths: Vec<String> = cand_paths
                                            .iter()
                                            .map(|cp| norm_app_path(cp.trim_matches(|c| c == '\'' || c == '"')))
                                            .collect();
                                        if norm_paths.iter().all(|np| files_in_kv.contains(np)) {
                                            let joined = norm_paths.join(", ");
                                            eprintln!("[swe-bash-cat-dedup {joined}]");
                                            blocked_msg = Some(format!(
                                                "[ALREADY IN CONTEXT: `{joined}` already mounted/read verbatim above and unmodified since last read. Do NOT re-read — proceed directly to editing or testing.]"
                                            ));
                                        }
                                    }
                                }
                                // 3. Hard-enforce exact duplicate bash command block (prevents temp-loop stalls like wal/textual/ipython!)
                                let norm_bash_key = core_cmd.split_whitespace().collect::<Vec<_>>().join(" ");
                                if blocked_msg.is_none() && !writes_app_file && !is_git_commit && seen_bash_since_edit.contains(&norm_bash_key) {
                                    consec_dup_blocks += 1;
                                    eprintln!("[swe-block-dup tools={tool_calls} dups={consec_dup_blocks} cmd={}]", core_cmd.chars().take(72).collect::<String>());
                                    blocked_msg = Some(
                                        "[BLOCKED DUPLICATE COMMAND: You already ran this exact command with zero `/app` edits since. Do NOT repeat commands — inspect `/tmp/last_cmd.out` if you need prior output, or edit `/app` directly now.]".to_string()
                                    );
                                }
                                // 4. Hard-block re-running the identical slow test command with only a different `| grep`/`| tail` pipe!
                                if blocked_msg.is_none() {
                                    if let Some(ref tbk) = test_base_key {
                                        if seen_test_base_since_edit.contains(tbk) {
                                            consec_dup_blocks += 1;
                                            eprintln!("[swe-block-test-rerun tools={tool_calls} dups={consec_dup_blocks} base={}]", tbk.chars().take(72).collect::<String>());
                                            blocked_msg = Some(
                                                "[BLOCKED TEST RE-RUN: That exact test command already ran with no `/app` edits since, and its full output was saved to `/tmp/last_cmd.out`. Inspect `/tmp/last_cmd.out` with grep/tail instead of re-running the test suite, or edit `/app` first.]".to_string()
                                            );
                                        }
                                    }
                                }
                                // 5. Hard-cap `/tmp/` throwaway scratch script sprawl (`>3` consecutive `/tmp` writes with no `/app` edit).
                                if blocked_msg.is_none() && writes_only_tmp && consec_tmp_writes >= 3 {
                                    eprintln!("[swe-block-tmp-sprawl tools={tool_calls} consec_tmp={consec_tmp_writes}]");
                                    blocked_msg = Some(
                                        "[BLOCKED /tmp SCRIPT SPRAWL: You wrote 3+ throwaway `/tmp` scripts without editing `/app`. Stop creating `/tmp` scripts — edit `/app` directly or add/run a real in-repo unit test now.]".to_string()
                                    );
                                }
                                // 6. Hard-enforce `first-edit-deadline`: after 12 consecutive read-only turns with ZERO `/app` edits, refuse pure read-only bash!
                                if blocked_msg.is_none() && swe_pi && !had_docker_edit && consec_readonly_turns >= 12 && !writes_app_file && !is_slow_test_cmd {
                                    eprintln!("[swe-block-readonly tools={tool_calls} readonly={consec_readonly_turns}]");
                                    blocked_msg = Some(
                                        "[BLOCKED READ-ONLY EXPLORATION: 12+ turns with ZERO edits to `/app`. Your NEXT tool call MUST be `edit_file` or `write_file` on `/app` — stop reading and start implementing now!]".to_string()
                                    );
                                }
                                // 7. Hard-enforce pre-timeout wrap-up: once over `swe_time_budget_s`, refuse scratch/read-only commands so the agent tests + commits!
                                let over_budget_now = swe_time_budget_s.map_or(false, |b| t_run_start.elapsed().as_secs() >= b);
                                if blocked_msg.is_none() && over_budget_now && writes_only_tmp {
                                    eprintln!("[swe-block-budget tools={tool_calls} elapsed={}s]", t_run_start.elapsed().as_secs());
                                    blocked_msg = Some(if swe_is_git_repo {
                                        "[BLOCKED — TIME BUDGET EXCEEDED: Stop creating `/tmp` scripts! Immediately run one final test check, run `git add -A && git commit -m 'implement changes'`, and finish now.]".to_string()
                                    } else {
                                        "[BLOCKED — TIME BUDGET EXCEEDED: Stop creating `/tmp` scripts! Verify your `/app` edits and finish now.]".to_string()
                                    });
                                }

                                if let Some(stub) = blocked_msg {
                                    stub
                                } else {
                                    if writes_only_tmp {
                                        consec_tmp_writes += 1;
                                    } else if writes_app_file {
                                        consec_tmp_writes = 0;
                                        seen_bash_since_edit.clear();
                                        seen_test_base_since_edit.clear();
                                    }
                                    if !writes_app_file && !is_git_commit {
                                        seen_bash_since_edit.insert(norm_bash_key);
                                    }
                                    // Tee slow test runs to `/tmp/last_cmd.out` so follow-up greps never need to re-run the suite!
                                    let exec_cmd = if let Some(ref tbk) = test_base_key {
                                        seen_test_base_since_edit.insert(tbk.clone());
                                        if let Some((lhs, rhs)) = core_cmd.split_once('|') {
                                            format!("cd /app && ({lhs}) 2>&1 | tee /tmp/last_cmd.out | {rhs}")
                                        } else {
                                            format!("cd /app && ({core_cmd}) 2>&1 | tee /tmp/last_cmd.out")
                                        }
                                    } else {
                                        cmd.clone()
                                    };
                                    run_docker_bash_tool(cid, &exec_cmd)
                                }
                            } else {
                                "Tool execution error: no active docker container".to_string()
                            }
                        }
                        ToolCall::Python(code) => run_python_tool(code),
                    };
                    // Live LLM-controllable dyn_think mode switching from `plan` / `bash` tool output!
                    if matches!(tool_call, ToolCall::Plan(_) | ToolCall::Bash(_)) {
                        let last_exec = out.rfind("[MODE:exec]");
                        let last_deep = out.rfind("[MODE:deep]");
                        let last_fast = out.rfind("[MODE:fast]");
                        let best = [
                            (last_exec, "exec"),
                            (last_deep, "deep"),
                            (last_fast, "fast"),
                        ]
                        .into_iter()
                        .filter_map(|(pos_opt, m)| pos_opt.map(|p| (p, m)))
                        .max_by_key(|&(p, _)| p);
                        if let Some((_, new_m)) = best {
                            apply_reasoning_mode(eng, new_m, &mut active_mode, &mut mode_think_cap, &mut cur_loops);
                        }
                    }
                    let is_err = match &tool_call {
                        ToolCall::Bash(_) | ToolCall::Plan(_) | ToolCall::MissingInfo(_) | ToolCall::ReadFile { .. } | ToolCall::WriteFile { .. } => {
                            out.contains("Tool execution error") || out.contains("TimeoutError")
                        }
                        ToolCall::EditFile { .. } => {
                            out.contains("EDIT_ERROR") || out.contains("Tool execution error")
                        }
                        ToolCall::Python(_) => {
                            out.contains("Traceback") || out.contains("SyntaxError") || out.contains("TimeoutError") || out.contains("Tool execution error")
                        }
                    };
                    if active_docker_cid.is_some() {
                        match &tool_call {
                            ToolCall::EditFile { .. } | ToolCall::WriteFile { .. } => {
                                consec_readonly_turns = 0;
                                if !is_err {
                                    had_docker_edit = true;
                                    ran_test_since_edit = false;
                                }
                            }
                            ToolCall::Plan(_) => {
                                consec_readonly_turns = 0;
                            }
                            ToolCall::Bash(cmd) => {
                                let cl = cmd.to_ascii_lowercase();
                                let writes_only_tmp = (cmd.contains("cat > /tmp/") || cmd.contains("cat >/tmp/") || cmd.contains("tee /tmp/"))
                                    && !cmd.contains("/app/");
                                let is_py_heredoc_test = (cmd.contains("python3 - <<") || cmd.contains("python - <<"))
                                    && !cmd.contains("open(") && !cmd.contains("write_text");
                                let writes_app_file = (!writes_only_tmp && (cmd.contains("cat >") || cmd.contains("sed -i") || cmd.contains("tee ") || cmd.contains("> /app/") || cmd.contains(">>/app/") || cmd.contains(">> /app/")))
                                    || (!is_py_heredoc_test && (cmd.contains("python3 - <<") || cmd.contains("python - <<")))
                                    || ((cmd.contains("cp ") || cmd.contains("mv ")) && cmd.contains("/app/"))
                                    || ((cmd.contains("open('/app/") || cmd.contains("open(\"/app/") || cmd.contains("write_text(")) && cmd.contains("/app/"))
                                    || cmd.contains("git apply") || cmd.contains("patch ");
                                if writes_app_file {
                                    consec_readonly_turns = 0;
                                    had_docker_edit = true;
                                    ran_test_since_edit = false;
                                    files_in_kv.clear();
                                } else {
                                    if cl.contains("pytest") || cl.contains("go test") || cl.contains("cargo test")
                                        || cl.contains("npm test") || cl.contains("pnpm test") || cl.contains("vitest")
                                        || cl.contains("jest") || cl.contains("unittest") || cl.contains("ctest")
                                        || cl.contains("make test") || (cl.contains("make ") && cl.contains("test"))
                                        || cl.contains("bun test") || cl.contains("yarn test")
                                        || cl.contains("go build") || cl.contains("cargo check")
                                        || is_py_heredoc_test
                                        || ((cl.contains("python3 ") || cl.contains("python ")) && (cl.contains("test") || cl.contains("verify") || cl.contains("assert") || cl.contains(" -c ")))
                                    {
                                        ran_test_since_edit = true;
                                    }
                                    consec_readonly_turns += 1;
                                }
                            }
                            ToolCall::ReadFile { .. } => {
                                consec_readonly_turns += 1;
                            }
                            ToolCall::MissingInfo(_) => {}
                            ToolCall::Python(_) => {}
                        }
                    }
                    if active_docker_cid.is_some() && swe_dyn_cap {
                        turn_think_cap_override = Some(if is_err { 6144 } else { 2048 });
                    }
                    let norm_sig = |s: &str| -> String {
                        s.trim()
                            .chars()
                            .take(48)
                            .map(|c| if c.is_ascii_digit() { '#' } else { c })
                            .collect()
                    };
                    let tool_sig = match &tool_call {
                        ToolCall::Bash(c) => format!("bash:{}", norm_sig(c)),
                        ToolCall::EditFile { path, .. } => format!("edit:{path}"),
                        ToolCall::WriteFile { path, .. } => format!("write:{path}"),
                        ToolCall::ReadFile { path, .. } => format!("read:{path}"),
                        ToolCall::Plan(c) => format!("plan:{}", norm_sig(c)),
                        ToolCall::MissingInfo(c) => format!("missing:{}", norm_sig(c)),
                        ToolCall::Python(_) => "py".to_string(),
                    };
                    recent_tool_sigs.push(tool_sig);
                    if recent_tool_sigs.len() > 12 {
                        recent_tool_sigs.remove(0);
                    }
                    let rlen = recent_tool_sigs.len();
                    let is_edit_sig = recent_tool_sigs.last().is_some_and(|s| s.starts_with("edit:") || s.starts_with("write:"));
                    let is_cycle_loop = !is_edit_sig && (1usize..=3).any(|p| {
                        let need = if p == 1 { 3 } else { 2 * p };
                        rlen >= need && (0..p).all(|k| {
                            let base = &recent_tool_sigs[rlen - 1 - k];
                            (1..(need / p)).all(|rep| &recent_tool_sigs[rlen - 1 - k - rep * p] == base)
                        })
                    });
                    let new_out = seen_tool_outs.insert(out.clone());
                    if (new_code || new_out) && !is_err {
                        stale_tool_turns = 0;
                        l17_state.on_fresh_tool();
                    } else {
                        stale_tool_turns += 1;
                    }
                    let stale_lim = if active_docker_cid.is_some() { 3usize } else { 2usize };
                    let elapsed_s = t_run_start.elapsed().as_secs();
                    let over_time_budget = swe_time_budget_s.map_or(false, |b| elapsed_s >= b);
                    if active_docker_cid.is_some()
                        && over_time_budget
                        && time_budget_warned_at_tool.map_or(true, |prev| tool_calls >= prev + 2)
                    {
                        time_budget_warned_at_tool = Some(tool_calls);
                        eprintln!("[swe-time-budget elapsed={elapsed_s}s tools={tool_calls} -> forcing wrap-up]");
                        if swe_is_git_repo {
                            out.push_str("\n[TIME BUDGET: Almost out of time! Stop creating scratch files. Delete temporary scratch files, run the real test suite once, run `git add -A && git commit -m 'fix'`, and output your final summary now.]");
                        } else {
                            out.push_str("\n[TIME BUDGET: Almost out of time! Stop creating scratch files. Make sure your final edits under `/app` are saved, remove any temporary scratch files, run one final verification test, and output your final summary now (do NOT run `git init`).]");
                        }
                    } else if active_docker_cid.is_some() && is_cycle_loop {
                        eprintln!("[swe-loop-break tools={tool_calls} sig={}]", recent_tool_sigs[rlen - 1]);
                        if swe_is_git_repo {
                            out.push_str("\n[LOOP DETECTED: You are repeating the same tool cycle with no new progress. Stop rewriting scratch files — edit the target code directly or run the real test suite, commit cleanly, and finish.]");
                        } else {
                            out.push_str("\n[LOOP DETECTED: You are repeating the same tool cycle with no new progress. Stop rewriting scratch probe files — edit the target files under `/app` directly, run one verification script, and finish.]");
                        }
                    } else if stale_tool_turns >= stale_lim {
                        out.push_str("\n[BUDGET NOTE: Repeated or errored tool calls yielded no new progress. Try a different approach or finalize your solution now.]");
                    } else if active_docker_cid.is_some() && swe_pi && !had_docker_edit && (tool_calls >= 10 || is_cycle_loop) && (tool_calls == 10 || tool_calls % 3 == 0 || is_cycle_loop) {
                        eprintln!("[swe-first-edit-deadline tools={tool_calls} readonly={consec_readonly_turns} cycle={is_cycle_loop}]");
                        out.push_str(&format!(
                            "\n[FIRST-EDIT DEADLINE: You have used {tool_calls} tool calls with ZERO edits to `/app`. Stop reading files and stop writing `/tmp/probe` scratch scripts — on your VERY NEXT tool call, directly edit or create the target file under `/app` using `edit_file`/`write_file`, then test it!]"
                        ));
                    } else if active_docker_cid.is_some() && swe_pi && consec_readonly_turns >= 8 && (consec_readonly_turns == 8 || consec_readonly_turns % 5 == 0) {
                        eprintln!("[swe-pi-nudge] readonly_turns={consec_readonly_turns} -> encouraging edit/test");
                        out.push_str(&format!(
                            "\n[NOTE: You have run {consec_readonly_turns} consecutive read-only commands without editing any file. Stop re-reading files — immediately apply your fix with `edit_file`/`write_file` and test it.]"
                        ));
                    } else if active_docker_cid.is_some() && !swe_pi && consec_readonly_turns >= 8 && (consec_readonly_turns == 8 || consec_readonly_turns % 6 == 0) {
                        eprintln!("[swe-nudge] readonly_turns={consec_readonly_turns} -> forcing plan/edit");
                        out.push_str(&format!(
                            "\n[HARNESS NUDGE: You have run {consec_readonly_turns} consecutive read-only commands without planning or editing. Stop exploring — immediately call `plan(cmd=\"triage multi \\\"...\\\" && ont load <domain> && kv pack-many ...\")` and start `session start s1` or apply your edit via `edit_file`/`write_file` now!]"
                        ));
                    } else if stats.end_pos + 5120 >= max_ctx || tool_calls + 1 == hard_tool_safety_cap {
                        out.push_str("\n[BUDGET NOTE: Approaching context/tool limit — verify your changes, commit if requested, and summarize your final answer now.]");
                    }
                    // Blogger Cross-Pollination #3: Auto-checkpoint git commit whenever a real test run improves passing test count with 0 failures!
                    if let Some(ref cid) = active_docker_cid {
                        if swe_is_git_repo && had_docker_edit && ran_test_since_edit && !is_err {
                            if let ToolCall::Bash(ref cmd) = tool_call {
                                let cl_t = cmd.to_ascii_lowercase();
                                let ran_real_tests = cl_t.contains("pytest") || cl_t.contains("go test")
                                    || cl_t.contains("vitest") || cl_t.contains("npm test")
                                    || cl_t.contains("stestr") || cl_t.contains("cargo test")
                                    || cl_t.contains("make test");
                                let out_low = out.to_ascii_lowercase();
                                let has_fail = out_low.contains("failed") || out_low.contains("fail\t")
                                    || out_low.contains("--- fail") || out_low.contains("error:")
                                    || out_low.contains("traceback");
                                if ran_real_tests && !has_fail {
                                    // Parse passing count if visible (e.g. "47 passed", "ok\t", "Ran 64 tests")
                                    let mut pass_n = 0usize;
                                    let toks: Vec<&str> = out_low.split_whitespace().collect();
                                    for w in toks.windows(2) {
                                        if w[1].starts_with("passed") || w[1].starts_with("passing") {
                                            if let Ok(n) = w[0].trim_matches(|c: char| !c.is_ascii_digit()).parse::<usize>() {
                                                pass_n = pass_n.max(n);
                                            }
                                        }
                                        if w[0] == "ran" {
                                            if let Ok(n) = w[1].trim_matches(|c: char| !c.is_ascii_digit()).parse::<usize>() {
                                                pass_n = pass_n.max(n);
                                            }
                                        }
                                    }
                                    if pass_n == 0 && (out_low.contains("\nok\t") || out_low.starts_with("ok\t") || out_low.contains("\nok\n") || out_low.ends_with("\nok")) {
                                        pass_n = best_test_pass_cnt + 1;
                                    }
                                    if pass_n > best_test_pass_cnt {
                                        best_test_pass_cnt = pass_n;
                                        let ck_rc = std::process::Command::new("docker")
                                            .args(["exec", cid, "bash", "-lc", "cd /app && test -n \"$(git status --porcelain)\" && git add -A && git -c user.name=dev -c user.email=dev@local commit -m 'checkpoint: tests passing' >/dev/null 2>&1"])
                                            .status()
                                            .map(|s| s.success())
                                            .unwrap_or(false);
                                        if ck_rc {
                                            eprintln!("[swe-auto-checkpoint passed={pass_n} tools={tool_calls} -> clean git commit saved]");
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Phase-1 Calm Builder -> Cold Sheriff Checkpoint trigger!
                    // Fires on repeated tool cycle, >=2 blocked duplicate calls, high turn entropy (>=0.47, Nov 29 calibrated),
                    // or prolonged read-only stall after edits.
                    let turn_entropy = if stats.margin_toks > 0 {
                        stats.sum_entropy / (stats.margin_toks as f64)
                    } else {
                        0.0
                    };
                    let high_ent_trigger = tool_calls >= 12 && stats.margin_toks >= 24 && turn_entropy >= 0.47;
                    if active_docker_cid.is_some()
                        && swe_pi
                        && had_docker_edit
                        && (swe_oracle || swe_sheriff)
                        && edge_audit_turns == 0
                        && (is_cycle_loop || consec_dup_blocks >= 2 || high_ent_trigger || (tool_calls >= 24 && consec_readonly_turns >= 10))
                    {
                        eprintln!(
                            "[swe-sheriff-trigger tools={tool_calls} readonly={consec_readonly_turns} cycle={is_cycle_loop} dups={consec_dup_blocks} H={turn_entropy:.3} -> firing Phase-1 Oracle + Cold Sheriff KV-Collapse]"
                        );
                        consec_dup_blocks = 0;
                        force_sheriff_checkpoint = true;
                        None
                    } else {
                        Some(out)
                    }
                } else if !tool_exhausted_warned {
                    tool_exhausted_warned = true;
                    Some("[BUDGET NOTE: Context/tool limit reached. Do not call tools again. Provide your final summary now.]".to_string())
                } else {
                    None
                };

                // Zero-RoPE <1ms KV Rewind on `plan("session start <id>")`!
                // Drops prior exploration / previous-file clutter and mounts ONLY the clean 1-file bundle.
                if let (Some((sid, session_bundle)), Some((ref cs_snap, ref swa_snap))) = (trigger_session_rewind, &wave_snap) {
                    unsafe {
                        std::ptr::copy_nonoverlapping(cs_snap.as_ptr(), eng.cs.contents().as_ptr() as *mut u8, cs_snap.len());
                        let b = eng.kv_swa.borrow();
                        std::ptr::copy_nonoverlapping(swa_snap.as_ptr(), b.contents().as_ptr() as *mut u8, swa_snap.len());
                    }
                    synced_pos[4] = 0;
                    kv_5l_burst_rem = 0;
                    files_in_kv.clear();
                    let handoff = format!(
                        "<|message_model|><|content_text|>I have completed repository exploration, triage, planning, and started 1-file session `{sid}`.<|end_message|><|message_system|><|content_text|>[ZERO-ROPE 1-FILE SESSION HANDOFF — Session `{sid}` is ALREADY ACTIVE; prior exploration context was cleared and all edits in /app are preserved. Do NOT re-run `triage`, `kv pack`, `plan add`, or `session start` for `{sid}`. The target file and dependencies are mounted verbatim below. Proceed IMMEDIATELY to `edit_file`/`write_file` on the target file, verify via `plan(\"oracle run {sid}\")`, and finish via `plan(\"session done {sid}\")`.]\n{session_bundle}<|end_message|>"
                    );
                    full_text.push_str(&format!("\n<|session_kv_rewind|>\n{handoff}\n"));
                    cur_msg_text.clear();
                    cur_loops = init_l;
                    apply_loops(eng, init_l);
                    let segs = crate::kv_share::split_kv_mount_segments(&handoff);
                    let t_rw = Instant::now();
                    let (nt, n_toks, pasted_toks, cached_new, handoff_toks) = crate::kv_share::prefill_or_paste_segmented(
                        eng, ds, &mut ikv_cache, tk, prompt_end_pos, cur_loops, &[], &segs, temp, top_p, top_k, rng,
                    );
                    if let Some(next_tok) = nt {
                        prefill_ms += t_rw.elapsed().as_secs_f64() * 1e3;
                        sam = DualSamDrafter::new(6, dspark::DS_MAX_SPEC);
                        sam.add_static_tokens(ptoks);
                        sam.add_static_tokens(&handoff_toks);
                        sam.prime_cursors(ptoks);
                        for &t in &handoff_toks { sam.observe_committed(t); }
                        let new_pos = prompt_end_pos + n_toks;
                        eprintln!(
                            "[swe-session-rewind sid={sid} from_pos={} -> {new_pos} ({:.1}ms, ikv_pasted={pasted_toks}/{n_toks} cached={cached_new}, mode={active_mode})]",
                            stats.end_pos,
                            t_rw.elapsed().as_secs_f64() * 1e3
                        );
                        active_rewound_session = Some(sid);
                        pos = new_pos;
                        for p in 0..cur_loops.min(6) { synced_pos[p] = pos; }
                        cur_tok = next_tok;
                        wave_think_toks = 0;
                        l17_state.reset_wave();
                        think_closed = false;
                        in_thinking = false;
                        stale_tool_turns = 0;
                        turn_think_cap_override = None;
                        rep.reset();
                        continue;
                    }
                }

                if let Some(ref mi_need) = trigger_missing_info {
                    full_text.push_str(&format!("\n[MISSING_INFO_SIGNAL] {mi_need}\n"));
                    break;
                }

                if let Some(tool_out) = tool_out {
                    in_thinking = false;
                    think_closed = false;
                    rep.reset();
                    cur_msg_text.clear();
                    let tool_msg = format!("<|message_tool|>{tool_name}<|content_text|>{tool_out}<|end_message|>");
                    full_text.push_str(&tool_msg);
                    let mut prefix_toks = Vec::with_capacity(1);
                    if let Some(pt) = stats.pending_tok {
                        prefix_toks.push(pt);
                    }
                    if let Some((min_l, max_l, _)) = emargin_cfg {
                        eng.mirror_pass_kv_cs_range(stats.end_pos, 0, min_l - 1, max_l, true);
                        apply_loops(eng, init_l);
                    } else if active_mode != "fast" {
                        // Escalate immediately to full depth (`init_l`) except in explicit fast mode!
                        sync_to_target(eng, &mut cur_loops, &mut synced_pos, stats.end_pos, init_l);
                        l17_state.on_depth_switch();
                    }
                    let t_ap = Instant::now();
                    let segs: Vec<(&str, bool)> = if tool_name == "read_file" && tool_out.starts_with("[FILE ") {
                        if let Some(nl_rel) = tool_msg.find("]\n") {
                            let body_start = nl_rel + 2;
                            let end_marker = tool_msg.rfind("<|end_message|>").unwrap_or(tool_msg.len());
                            let body_end = tool_msg[body_start..end_marker]
                                .find("\n[BUDGET NOTE:")
                                .or_else(|| tool_msg[body_start..end_marker].find("\n[HARNESS NUDGE:"))
                                .map(|r| body_start + r)
                                .unwrap_or(end_marker);
                            if body_end > body_start {
                                vec![
                                    (&tool_msg[..body_start], false),
                                    (&tool_msg[body_start..body_end], true),
                                    (&tool_msg[body_end..], false),
                                ]
                            } else {
                                vec![(&tool_msg[..], false)]
                            }
                        } else {
                            vec![(&tool_msg[..], false)]
                        }
                    } else if tool_msg.contains("<<< KV_MOUNT ") {
                        crate::kv_share::split_kv_mount_segments(&tool_msg)
                    } else {
                        vec![(&tool_msg[..], false)]
                    };
                    let (nt, n_toks, pasted_toks, cached_new, append_toks) = crate::kv_share::prefill_or_paste_segmented(
                        eng, ds, &mut ikv_cache, tk, stats.end_pos, cur_loops, &prefix_toks, &segs, temp, top_p, top_k, rng,
                    );
                    if let Some(next_tok) = nt {
                        let ap_ms = t_ap.elapsed().as_secs_f64() * 1e3;
                        prefill_ms += ap_ms;
                        if pasted_toks > 0 || cached_new > 0 {
                            eprintln!(
                                "[swe-ikv-tool {tool_name} pasted={pasted_toks}/{n_toks} cached={cached_new} ({ap_ms:.1}ms)]"
                            );
                        }
                        for &t in &append_toks { sam.observe_committed(t); }
                        pos = stats.end_pos + n_toks;
                        for p in 0..cur_loops.min(6) { synced_pos[p] = pos; }
                        // Dynamic 5L integration burst when KV cache is inserted (.ikv paste or newly mounted file):
                        // mirror delta Pass 3 -> Pass 4 (<0.2ms), run 4 tokens at 5L, then drop back to 4L!
                        if allow_5l_burst
                            && kv_5l_burst_toks > 0
                            && active_docker_cid.is_some()
                            && init_l == 4
                            && active_mode != "fast"
                            && eng.max_passes >= 5
                            && (pasted_toks > 0 || cached_new > 0 || (tool_name == "read_file" && n_toks >= 128))
                        {
                            let cnt = pos.saturating_sub(synced_pos[4]);
                            eng.mirror_pass_kv_cs_range(synced_pos[4], cnt, 3, 5, true);
                            synced_pos[4] = pos;
                            cur_loops = 5;
                            apply_loops(eng, 5);
                            kv_5l_burst_rem = kv_5l_burst_toks;
                            eprintln!("[swe-5l-burst pos={pos} pasted={pasted_toks} -> 5L for {kv_5l_burst_toks} integration toks, then 4L]");
                        }
                        cur_tok = next_tok;
                        continue;
                    }
                }
            }
        }
        // 1-turn AST syntax / unexecuted-tool completion guard (pure local syntax check, 0ms when valid!)
        if enable_tool && prompt_wants_python && repair_turns < 1 && stats.end_pos + 384 < max_ctx {
            if let Some(reason) = check_final_python_syntax(&prompt_decoded, &cur_msg_text) {
                repair_turns += 1;
                think_closed = true;
                in_thinking = false;
                rep.reset();
                cur_msg_text.clear();
                let fix_msg = if prompt_decoded.contains("Only write the missing portion") {
                    format!(
                        "<|end_message|><|message_system|><|content_text|>[SYNTAX CHECK: {reason}. Do NOT call python_exec. Output ONLY a ```python ... ``` block containing the missing continuation lines (with exact indentation) to append directly after the partial code.]<|end_message|><|message_model|><|content_text|>"
                    )
                } else {
                    format!(
                        "<|end_message|><|message_system|><|content_text|>[SYNTAX CHECK: {reason}. Do NOT call python_exec. Output ONLY your complete, syntactically valid final ```python ... ``` solution now.]<|end_message|><|message_model|><|content_text|>"
                    )
                };
                full_text.push_str(&fix_msg);
                let mut append_toks = Vec::with_capacity(64);
                if let Some(pt) = stats.pending_tok { append_toks.push(pt); }
                append_toks.extend(tk.encode(&fix_msg, true));
                for &t in &append_toks { sam.observe_committed(t); }
                if let Some((min_l, max_l, _)) = emargin_cfg {
                    eng.mirror_pass_kv_cs_range(stats.end_pos, 0, min_l - 1, max_l, true);
                    apply_loops(eng, init_l);
                } else {
                    sync_to_target(eng, &mut cur_loops, &mut synced_pos, stats.end_pos, init_l);
                }
                let t_ap = Instant::now();
                if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                    eng, ds, stats.end_pos, &append_toks, true, temp, top_p, top_k, rng,
                ) {
                    prefill_ms += t_ap.elapsed().as_secs_f64() * 1e3;
                    pos = stats.end_pos + append_toks.len();
                    for p in 0..cur_loops.min(6) { synced_pos[p] = pos; }
                    cur_tok = next_tok;
                    continue;
                }
            }
        }
        // Blind public-sample execution guard (runs ONLY examples already inside the prompt!)
        if turbo.sample_check && prompt_wants_python && sample_repair_turns < 2 && stats.end_pos + 1024 < max_ctx {
            if let Some(reason) = check_public_samples(&prompt_decoded, &cur_msg_text) {
                sample_repair_turns += 1;
                let allow_brief_think = sample_repair_turns == 1 && stats.end_pos + 3072 < max_ctx;
                think_closed = !allow_brief_think;
                turn_think_cap_override = if allow_brief_think { Some(2560) } else { None };
                in_thinking = false;
                rep.reset();
                cur_msg_text.clear();
                let is_completion = prompt_decoded.contains("Only write the missing portion");
                let fix_msg = if is_completion && allow_brief_think {
                    format!(
                        "<|end_message|><|message_system|><|content_text|>[PUBLIC SAMPLE CHECK FAILED: {reason}. Diagnose the bug concisely and output ONLY a ```python ... ``` block with the corrected missing continuation lines (exact indentation, do NOT repeat the starter prefix).]<|end_message|>"
                    )
                } else if is_completion {
                    format!(
                        "<|end_message|><|message_system|><|content_text|>[PUBLIC SAMPLE CHECK FAILED: {reason}. Do NOT call python_exec. Output ONLY a ```python ... ``` block with the corrected missing continuation lines (exact indentation, do NOT repeat the starter prefix).]<|end_message|><|message_model|><|content_text|>"
                    )
                } else if allow_brief_think {
                    format!(
                        "<|end_message|><|message_system|><|content_text|>[PUBLIC SAMPLE CHECK FAILED: {reason}. Diagnose the bug concisely (use python_exec at most once if needed) and output the corrected complete ```python ... ``` solution.]<|end_message|>"
                    )
                } else {
                    format!(
                        "<|end_message|><|message_system|><|content_text|>[PUBLIC SAMPLE CHECK FAILED: {reason}. Do NOT call python_exec. Output ONLY your fixed complete ```python ... ``` solution now.]<|end_message|><|message_model|><|content_text|>"
                    )
                };
                full_text.push_str(&fix_msg);
                let mut append_toks = Vec::with_capacity(64);
                if let Some(pt) = stats.pending_tok { append_toks.push(pt); }
                append_toks.extend(tk.encode(&fix_msg, true));
                for &t in &append_toks { sam.observe_committed(t); }
                if let Some((min_l, max_l, _)) = emargin_cfg {
                    eng.mirror_pass_kv_cs_range(stats.end_pos, 0, min_l - 1, max_l, true);
                    apply_loops(eng, init_l);
                } else {
                    sync_to_target(eng, &mut cur_loops, &mut synced_pos, stats.end_pos, init_l);
                }
                let t_ap = Instant::now();
                if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                    eng, ds, stats.end_pos, &append_toks, true, temp, top_p, top_k, rng,
                ) {
                    prefill_ms += t_ap.elapsed().as_secs_f64() * 1e3;
                    pos = stats.end_pos + append_toks.len();
                    for p in 0..cur_loops.min(6) { synced_pos[p] = pos; }
                    cur_tok = next_tok;
                    continue;
                }
            }
        }
        // Pre-Finish Gate (Docker SWE):
        // - In `+swe_pi` mode:
        //   * Without `+swe_oracle`: lightweight 1-turn test+commit reminder.
        //   * With `+swe_oracle`: up to 2 rounds of mechanical diff-coverage + boundary-mutation
        //     (`tools/varloop/swe_oracle.py`) + bisectable git checkpoints + xhigh (6144) turn bump!
        // - In legacy `inkling-plan` mode: 3-lens edge audit if board has unchecked edges / missing ontology.
        if let Some(ref cid) = active_docker_cid {
            let max_oracle_rounds = if swe_pi && swe_oracle { 2usize } else { 1usize };
            if enable_tool
                && (had_docker_edit || (swe_pi && test_reminder_turns < 2))
                && (force_sheriff_checkpoint || edge_audit_turns < max_oracle_rounds || (!ran_test_since_edit && test_reminder_turns < 2))
                && (force_sheriff_checkpoint || swe_sheriff || stats.end_pos + 3072 < max_ctx)
                && (force_sheriff_checkpoint || swe_sheriff || tool_calls + 4 < hard_tool_safety_cap)
            {
                if swe_pi {
                    let dirty_git = if !cid.starts_with("local:") {
                        std::process::Command::new("docker")
                            .args(["exec", cid, "bash", "-lc", "cd /app && git -c safe.directory=* rev-parse --is-inside-work-tree >/dev/null 2>&1 && git -c safe.directory=* status --porcelain"])
                            .output()
                            .ok()
                            .map(|o| o.status.success() && !String::from_utf8_lossy(&o.stdout).trim().is_empty())
                            .unwrap_or(false)
                    } else {
                        false
                    };
                    if !had_docker_edit && !cid.starts_with("local:") {
                        let fs_changed = if dirty_git {
                            true
                        } else if !swe_is_git_repo {
                            std::process::Command::new("docker")
                                .args(["exec", cid, "bash", "-lc", "test -d /tmp/swe_oracle_snapshot && diff -rq --exclude=__pycache__ --exclude=.pytest_cache --exclude='*.pyc' /tmp/swe_oracle_snapshot /app >/dev/null 2>&1; test $? -eq 1"])
                                .status()
                                .map(|s| s.success())
                                .unwrap_or(false)
                        } else {
                            false
                        };
                        if fs_changed {
                            had_docker_edit = true;
                        }
                    }
                    let mut reminder_opt: Option<String> = None;
                    let mut is_test_reminder = false;
                    if !had_docker_edit && test_reminder_turns < 2 {
                        is_test_reminder = true;
                        eprintln!("[swe-zero-edit-guard tools={tool_calls} -> nudging model to implement changes]");
                        reminder_opt = Some("You have not edited or created any files in `/app` yet. Do not stop with only exploration or a plan — immediately implement the required changes using `edit_file`, `write_file`, or `bash`, run the test suite, and commit cleanly before finishing.".to_string());
                    } else if !force_sheriff_checkpoint && had_docker_edit && !ran_test_since_edit && test_reminder_turns < 2 {
                        is_test_reminder = true;
                        reminder_opt = Some(if dirty_git {
                            "Before finishing, please run the relevant tests via `bash` to verify your latest edits pass with zero regressions, then stage and commit your changes cleanly (`git status` currently shows uncommitted files).".to_string()
                        } else {
                            "Before finishing, please run the relevant tests via `bash` to verify your latest edits pass with zero regressions.".to_string()
                        });
                    } else if (swe_oracle || swe_sheriff) && edge_audit_turns < max_oracle_rounds && !cid.starts_with("local:") {
                        // Snapshot a bisectable checkpoint commit if working tree is dirty before running oracle/sheriff!
                        if dirty_git {
                            let ckpt_msg = format!("checkpoint: pre-oracle-round-{}", edge_audit_turns + 1);
                            let _ = std::process::Command::new("docker")
                                .args([
                                    "exec", cid, "bash", "-lc",
                                    &format!("cd /app && git -c safe.directory=* add -A && git -c safe.directory=* -c user.name=agent -c user.email=agent@local commit -m '{ckpt_msg}' || true"),
                                ])
                                .output();
                        }
                        let mut oracle_code = 0i32;
                        let mut oracle_snippet = String::new();
                        if swe_oracle {
                            let mut ocmd = std::process::Command::new("python3");
                            ocmd.args([
                                "/Users/tima/erisinky/experiments/erisinky-turbo-varloop/tools/varloop/swe_oracle.py",
                                "check",
                                "--docker-cid",
                                cid,
                                "--max-mutants",
                                "10",
                            ]);
                            if let Ok(bref) = std::env::var("ERISINKY_SWE_BASE_REF") {
                                if !bref.trim().is_empty() {
                                    ocmd.args(["--base-ref", bref.trim()]);
                                }
                            }
                            if let Ok(oout) = ocmd.output() {
                                let otxt = String::from_utf8_lossy(&oout.stdout).trim().to_string();
                                oracle_code = oout.status.code().unwrap_or(0);
                                eprintln!(
                                    "[swe-mech-oracle round={}/{} rc={} bytes={}]",
                                    edge_audit_turns + 1,
                                    max_oracle_rounds,
                                    oracle_code,
                                    otxt.len()
                                );
                                if !otxt.is_empty() {
                                    oracle_snippet = otxt.chars().take(1600).collect();
                                }
                            }
                        }

                        // Native In-Process Cold Sheriff Review + <1ms Zero-RoPE KV-Collapse + <0.001ms Slot-1 .ilora Swap!
                        if swe_sheriff {
                            if let Some((ref cs_snap, ref swa_snap)) = wave_snap {
                                let diff_cmd = if swe_is_git_repo {
                                    let bref = std::env::var("ERISINKY_SWE_BASE_REF").unwrap_or_else(|_| "HEAD~1".to_string());
                                    format!(
                                        "cd /app && git -c safe.directory=* diff {} -- . ':!*.pyc' ':!*__pycache__*' 2>/dev/null || git -c safe.directory=* diff HEAD~1 -- . 2>/dev/null || true",
                                        bref.trim()
                                    )
                                } else {
                                    "diff -ruN --exclude=__pycache__ --exclude=.pytest_cache --exclude=*.pyc /tmp/swe_oracle_snapshot /app 2>/dev/null || true".to_string()
                                };
                                let diff_raw = std::process::Command::new("docker")
                                    .args(["exec", cid, "bash", "-lc", &diff_cmd])
                                    .output()
                                    .ok()
                                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                                    .unwrap_or_default();
                                let diff_snip: String = diff_raw.chars().take(10000).collect();
                                // Also grab compact excerpt of core non-test source/spec files (<=48000 chars, ~12K tok)
                                // formatted with line-numbered `<<< KV_MOUNT /app/{rel} >>> ... <<< END_KV_MOUNT /app/{rel} >>>`
                                // matching Turn-0 byte-for-byte so unmodified files ZERO-ROPE PASTE from `1L` `.zrk` in <5ms!
                                let untouch_py = "import os\nexts={'.py','.go','.ts','.tsx','.js','.rs','.cc','.cpp','.c','.h','.hpp','.md','.txt'}\nskip={'.git','node_modules','__pycache__','.pytest_cache','dist','build','target','tests','test','input','artifacts'}\ncands=[]\nfor r,ds,fs in os.walk('/app'):\n ds[:]=sorted(d for d in ds if d not in skip and not d.startswith('.'))\n for fn in sorted(fs):\n  ext=os.path.splitext(fn)[1]\n  if ext not in exts or 'test' in fn.lower(): continue\n  p=os.path.join(r,fn); rel=os.path.relpath(p,'/app')\n  prio=0 if ext in ('.md','.txt') else (2 if ext in ('.h','.hpp') else 1)\n  cands.append((prio,rel,p))\nouts=[]; tot=0\nfor _,rel,p in sorted(cands):\n try: txt=open(p,errors='ignore').read()\n except: continue\n if len(txt)>24000: txt=txt[:17280]+'\\n... (truncated — call missing_info if you need omitted lines)\\n'+txt[-6400:]\n numbered='\\n'.join(f'{i+1:>4}: {ln}' for i,ln in enumerate(txt.splitlines()))\n blk=f'<<< KV_MOUNT /app/{rel} >>>\\n{numbered}\\n<<< END_KV_MOUNT /app/{rel} >>>\\n'\n if tot+len(blk)>48000: continue\n outs.append(blk); tot+=len(blk)\nprint('\\n'.join(outs))";
                                let core_src_snip = std::process::Command::new("docker")
                                    .args(["exec", cid, "python3", "-c", untouch_py])
                                    .output()
                                    .ok()
                                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().chars().take(48000).collect::<String>())
                                    .unwrap_or_default();
                                let modified_set: std::collections::HashSet<String> = diff_raw
                                    .lines()
                                    .filter_map(|ln| {
                                        ln.strip_prefix("+++ b/")
                                            .or_else(|| ln.strip_prefix("+++ /app/"))
                                            .map(|s| s.split('\t').next().unwrap_or(s).trim().to_string())
                                    })
                                    .collect();
                                let mut untouched_list: Vec<String> = Vec::new();
                                for ln in core_src_snip.lines() {
                                    if let Some(rest) = ln.strip_prefix("<<< KV_MOUNT /app/") {
                                        if let Some(rel) = rest.strip_suffix(" >>>") {
                                            if !modified_set.contains(rel) {
                                                untouched_list.push(rel.to_string());
                                            }
                                        }
                                    }
                                }
                                // Deterministic <50ms Spec-Surface Parity Audit: verify every literal `/api/...` route & `--flag`
                                // mentioned in the task spec actually exists somewhere in `/app` source files (catches 404 missing routes!).
                                let spec_missing: Vec<String> = {
                                    let mut cands: Vec<String> = Vec::new();
                                    let mut seen_c: HashSet<String> = HashSet::new();
                                    for tok in prompt_decoded.split(|c: char| c.is_whitespace() || matches!(c, '`' | '\'' | '"' | '(' | ')' | ',' | ';')) {
                                        let t = tok.trim_end_matches(|c: char| matches!(c, '.' | ':' | '/' | ',' | ';'));
                                        let is_route = t.starts_with("/api/") || t.starts_with("/v1/") || t.starts_with("/v2/");
                                        let valid_route = is_route
                                            && t.len() >= 6
                                            && t.len() <= 64
                                            && !t.contains('*')
                                            && !t.contains('{')
                                            && !t.contains('<')
                                            && !t.contains(':')
                                            && t.matches('/').count() >= 2;
                                        if valid_route && seen_c.insert(t.to_string()) {
                                            cands.push(t.to_string());
                                        }
                                    }
                                    if cands.is_empty() {
                                        Vec::new()
                                    } else {
                                        let parity_py = "import os,sys\ncands=[x for x in sys.argv[1].splitlines() if x]\nskip={'.git','node_modules','__pycache__','.pytest_cache','dist','build','target'}\nfound=set()\nfor r,ds,fs in os.walk('/app'):\n ds[:]=[d for d in ds if d not in skip and not d.startswith('.')]\n for fn in fs:\n  p=os.path.join(r,fn)\n  try: txt=open(p,errors='ignore').read()\n  except: continue\n  for c in cands:\n   if c in txt: found.add(c)\nprint('\\n'.join(c for c in cands if c not in found))";
                                        let cands_arg = cands.join("\n");
                                        std::process::Command::new("docker")
                                            .args(["exec", cid, "python3", "-c", parity_py, &cands_arg])
                                            .output()
                                            .ok()
                                            .map(|o| String::from_utf8_lossy(&o.stdout).lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect())
                                            .unwrap_or_default()
                                    }
                                };
                                let spec_surface_missing = !spec_missing.is_empty();
                                if spec_surface_missing {
                                    eprintln!("[swe-spec-parity MISSING in /app: {}]", spec_missing.join(", "));
                                }
                                // Shared 1L .zrk Task Memory Archivist: read live agent scratchpad notes from /tmp/task_memory.md,
                                // reconcile against verified files/oracle/spec-parity, prune stale claims, and mount as 1L .zrk slab!
                                let read_scratch_py = "import os\np='/tmp/task_memory.md'\nif os.path.isfile(p):\n txt=open(p,errors='ignore').read()\n k='## SCRATCHPAD_NOTES'\n print(txt.split(k,1)[1].strip()[:1400] if k in txt else txt.strip()[:1400])";
                                let raw_scratch = std::process::Command::new("docker")
                                    .args(["exec", cid, "python3", "-c", read_scratch_py])
                                    .output()
                                    .ok()
                                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                                    .unwrap_or_default();
                                let pruned_scratch: String = raw_scratch
                                    .lines()
                                    .filter(|ln| {
                                        let u = ln.to_ascii_uppercase();
                                        // Prune premature DONE/GREEN claims whenever oracle or spec parity is failing!
                                        if (oracle_code != 0 || spec_surface_missing)
                                            && (u.contains("ALL DONE") || u.contains("STATUS: GREEN") || u.contains("100% PASS"))
                                        {
                                            false
                                        } else {
                                            true
                                        }
                                    })
                                    .collect::<Vec<_>>()
                                    .join("\n");
                                let mut mod_sorted: Vec<String> = modified_set.iter().cloned().collect();
                                mod_sorted.sort();
                                task_mem_verified.clear();
                                task_mem_verified.push(format!(
                                    "Modified files ({}): {}",
                                    mod_sorted.len(),
                                    if mod_sorted.is_empty() { "(none)".to_string() } else { mod_sorted.join(", ") }
                                ));
                                task_mem_verified.push(format!(
                                    "Mechanical oracle rc={oracle_code}; spec_parity={}",
                                    if spec_surface_missing { format!("MISSING({})", spec_missing.join(", ")) } else { "OK".to_string() }
                                ));
                                if spec_surface_missing {
                                    let entry = format!("Round {}: MISSING required spec routes in /app: {}", edge_audit_turns + 1, spec_missing.join(", "));
                                    if !task_mem_retracted.contains(&entry) {
                                        task_mem_retracted.push(entry);
                                    }
                                }
                                task_mem_ver += 1;
                                let task_mem_doc = format!(
                                    "# SHARED TASK MEMORY & SCRATCHPAD (v{task_mem_ver})\n\n\
## PLAN_CONTRACT\n{}\n\n\
## VERIFIED_STATE\n{}\n\n\
## RETRACTED_DO_NOT_RETRY\n{}\n\n\
## SCRATCHPAD_NOTES\n{}\n",
                                    if task_mem_plan.is_empty() { "(none)" } else { &task_mem_plan },
                                    task_mem_verified.iter().map(|s| format!("- {s}")).collect::<Vec<_>>().join("\n"),
                                    if task_mem_retracted.is_empty() { "- (none yet)".to_string() } else { task_mem_retracted.iter().map(|s| format!("- {s}")).collect::<Vec<_>>().join("\n") },
                                    if pruned_scratch.is_empty() { "- (no scratchpad notes yet)" } else { &pruned_scratch },
                                );
                                let _ = run_docker_write_file(cid, "/tmp/task_memory.md", &task_mem_doc);
                                let task_mem_mount = format!(
                                    "\n<<< KV_MOUNT /oracle/task_memory.md >>>\n{}\n<<< END_KV_MOUNT /oracle/task_memory.md >>>\n",
                                    task_mem_doc.trim()
                                );
                                eprintln!(
                                    "[swe-task-mem v{task_mem_ver} verified={} retracted={} scratch_chars={}]",
                                    task_mem_verified.len(),
                                    task_mem_retracted.len(),
                                    pruned_scratch.len()
                                );
                                let untouched_hdr = if untouched_list.is_empty() {
                                    String::new()
                                } else {
                                    format!(
                                        "\nUNMODIFIED CORE FILES (verify each one against the spec & dependency graph for unfixed bugs!):\n- {}\n",
                                        untouched_list.join("\n- ")
                                    )
                                };
                                let core_src_blk = if core_src_snip.is_empty() {
                                    String::new()
                                } else {
                                    format!("\n{untouched_hdr}\nCORE SOURCE FILES (latest /app contents — check modified AND untouched files!):\n{core_src_snip}")
                                };

                                // Step 1: <1ms Zero-RoPE rewind to clean prompt snapshot (drops all Builder exploration clutter!)
                                unsafe {
                                    std::ptr::copy_nonoverlapping(cs_snap.as_ptr(), eng.cs.contents().as_ptr() as *mut u8, cs_snap.len());
                                    let b = eng.kv_swa.borrow();
                                    std::ptr::copy_nonoverlapping(swa_snap.as_ptr(), b.contents().as_ptr() as *mut u8, swa_snap.len());
                                }
                                synced_pos[4] = 0;
                                kv_5l_burst_rem = 0;
                                // Step 2: <0.001ms hot-swap to Slot-1 Sheriff .ilora at full 4L (or clean base 4L if no --ziz)
                                if has_sheriff_slot {
                                    eng.set_persona_blend(1.0, 1.0, crate::persona::PersonaParts::All);
                                } else {
                                    eng.set_persona_blend(0.0, 0.0, crate::persona::PersonaParts::All);
                                }
                                apply_loops(eng, init_l);
                                cur_loops = init_l;
                                let prior_blk = if sheriff_ledger.is_empty() {
                                    "(none yet)".to_string()
                                } else {
                                    sheriff_ledger.clone()
                                };
                                let mut oracle_blk = if oracle_snippet.is_empty() {
                                    "ORACLE NOTE: Visible tests exited 0, but visible tests do NOT cover hidden edge cases or untouched files. Independently verify EVERY requirement in the task spec against BOTH the diff and the untouched core files below!".to_string()
                                } else {
                                    format!("ORACLE FINDINGS (rc={oracle_code}):\n{oracle_snippet}")
                                };
                                if spec_surface_missing {
                                    oracle_blk = format!(
                                        "CRITICAL SPEC-SURFACE PARITY FAILURE — ZERO MATCHES IN `/app` FOR REQUIRED SPEC ROUTES: {}\n(You MUST return STATUS: RED and tell Builder to implement & wire these exact routes!)\n\n{}",
                                        spec_missing.join(", "),
                                        oracle_blk
                                    );
                                }
                                // Pre-cached 1L .zrk 7-Lens Adversarial Engineering Council (Zero-RoPE pasted in <10 ms across all seats/rounds!)
                                let council_6lens_mount = "\n<<< KV_MOUNT /oracle/council_7lens.md >>>\n\
# 7-Lens Adversarial Engineering Invariants Council\n\
Apply ALL 7 lenses to EVERY modified and untouched file before declaring GREEN:\n\
1. RESOURCE & STORAGE BUDGET (Kleppmann / CALM): Does the fix pass correctness only by keeping ALL historical versions, tombstones, buffers, or probe slots? Check 1,000x repeated overwrites of one key, memory/disk amplification, and whether dead entries below the active floor/watermark are actually reclaimed.\n\
2. RETRACTION, IDEMPOTENCY & INTERACTING FSMs (Khourshid / Lamport): On merge, truncation, rollback, retry, or double-replay, are previously emitted/fired results properly retracted/updated, and are partial/unpublished tails preserved without corruption? Check every cross-product transition `FSM_A x FSM_B`.\n\
3. EMPTY, IDLE & BACKPRESSURE / PERMIT LEAKS (Brooker / Nygard): Check 0 items, 1 item, an idle/silent source alongside active sources (must not stall liveness/watermarks), interleaved multi-key out-of-order completions, bounded queues, and leaked half-open permits/slots on error or success paths.\n\
4. DOMAIN TYPES, MULTI-PARAM & BOUNDARY GEOMETRY (Wlaschin / King): Check illegal state combinations, multi-parameter delimiters (';', escaped/nested attributes), wide/multi-byte Unicode right at a truncation boundary, and exact `<` vs `<=` / off-by-one boundaries.\n\
5. UNTOUCHED CALLERS, HEADERS & LEAK SURFACES (Fowler / Nygard): Check every file in the dependency graph (including headers, build outputs, response headers, sourcemaps, and required CLI/file deliverables) for missed updates or leaked internals.\n\
6. DIFFERENTIAL REFERENCE ORACLE & DETERMINISM (Jepsen / TigerBeetle DST): Contrast the implementation against a simple brute-force reference model over randomized interleaved sequences, crash-between-flush-and-ack, injected clocks, and boundary inputs.\n\
7. HOUSE-STYLE & CROSS-FILE CONSISTENCY (Ousterhout / Hickey): Check if the codebase uses a less-common local house convention across sibling files (injected Clock interface, explicit sentinel error returns, shared canonical constants module, immutable copy-on-write helpers, deterministic tie-breakers) — flag ANY deviation in the diff as a real bug.\n\
<<< END_KV_MOUNT /oracle/council_7lens.md >>>\n";
                                let sh_prompt = format!(
                                    "<|message_model|><|content_text|>Phase-1 edits have been applied to /app.<|end_message|>\
                                     <|message_user|><|content_text|>[COLD SHERIFF REVIEW — Round {}/{} — DO NOT CALL ANY TOOLS]\n\
                                     You are the Cold Adversarial Sheriff reviewing ONLY the diff, core files, shared task memory, and mechanical oracle evidence below (zero sunk-cost bias). Tools are DISABLED for this review turn.\n\
                                     {council_6lens_mount}{task_mem_mount}\n\
                                     Prior collapsed ledger: {prior_blk}\n\n\
                                     {oracle_blk}\n\n\
                                     Current diff (truncated <=10000 chars):\n```diff\n{diff_snip}\n```{core_src_blk}\n\
                                     Rules:\n\
                                     - Audit EVERY requirement in the task spec AND all 7 Council lenses against BOTH the diff and untouched core files above.\n\
                                     - RED-FLAG MISSING TESTS FROM BUILDER MISSES: Inspect `BUILDER_MISSES_REQUIRING_TESTS` / `RETRACTED_DO_NOT_RETRY` in `/oracle/task_memory.md`. If Builder hit ANY miss (missing_info gap, failed test attempt, unwind, or concurrency/budget trap) and the diff lacks a concrete regression/adversarial test locking down that exact blindspot, you MUST output `STATUS: RED` and specify the exact missing test to add!\n\
                                     - If there is a REAL concrete bug OR missing test for a Builder miss (resource/storage over-retention, missing retraction, idle-source/concurrent-ack stall, off-by-one, race/ordering bug, missing fix in an untouched file), output ONLY (<=140 words):\n\
                                       STATUS: RED\n\
                                       LEDGER: Reviewed round {} — <1-sentence root cause>.\n\
                                       1. <file:line concrete bug & exact minimal fix>\n\
                                     - If the solution has NO concrete bug visible statically, output ONLY:\n\
                                       STATUS: GREEN\n\
                                       LEDGER: Reviewed round {} — <1 short sentence why it is clean>.\n\
                                       HARDEST_UNTESTED_INVARIANT: <the single nastiest 2-constraint, resource/storage-budget, idle/empty, retraction, or boundary scenario NOT covered by visible tests that an executable probe should try to break>\n\
                                     Do NOT invoke tools, do NOT explore, and do NOT invent speculative bugs.<|end_message|><|message_model|><|content_thinking|>",
                                    edge_audit_turns + 1,
                                    max_oracle_rounds,
                                    edge_audit_turns + 1,
                                    edge_audit_turns + 1
                                );
                                let sh_segs = crate::kv_share::split_kv_mount_segments(&sh_prompt);
                                let t_shp = Instant::now();
                                let mut sh_verdict = String::new();
                                let (sh_tok0_opt, sh_n_toks, sh_pasted, sh_cached, _) =
                                    crate::kv_share::prefill_or_paste_segmented_with_pack_depth(
                                        eng, ds, &mut ikv_cache, tk, prompt_end_pos, init_l, 1, &[], &sh_segs, 0.0, top_p, top_k, rng,
                                    );
                                let sh_pf_ms = t_shp.elapsed().as_secs_f64() * 1e3;
                                eprintln!(
                                    "[swe-sheriff-ikv total={sh_n_toks} pasted={sh_pasted} cached={sh_cached} ({sh_pf_ms:.1}ms)]"
                                );
                                if let Some(sh_tok0) = sh_tok0_opt {
                                    prefill_ms += sh_pf_ms;
                                    let sh_pos0 = prompt_end_pos + sh_n_toks;
                                    // Phase A: bounded 4L thinking (<=1024 toks) + answer; if it never closed thinking,
                                    // force `<|end_message|><|message_model|><|content_text|>` and emit <=256 clean answer tokens!
                                    let (sh_out, sh_stats) = dspark::generate_spec_dense_varloop(
                                        eng, ds, None, sh_pos0, sh_tok0, 1024, 0,
                                        0.0, top_p, top_k, rng, emargin_cfg, None, None,
                                        |t| !is_stop(tk, t) && t != tool_call_id,
                                    );
                                    gen_ms += sh_stats.total_wall_ms;
                                    total_gen += sh_out.len();
                                    sum_loop_toks += sh_out.len() * cur_loops;
                                    sum_acc_toks += sh_stats.tokens_emitted;
                                    sum_steps += sh_stats.steps;
                                    let sh_raw = decode_str(tk, &sh_out);
                                    let sh_phase_a = if sh_raw.contains("<|content_text|>") {
                                        sh_raw.rsplit("<|content_text|>").next().unwrap_or("").trim().to_string()
                                    } else {
                                        String::new()
                                    };
                                    let sh_has_status = {
                                        let u = sh_phase_a.to_ascii_uppercase();
                                        u.contains("STATUS: GREEN") || u.contains("STATUS: RED")
                                    };
                                    let sh_ans_owned = if sh_has_status {
                                        sh_phase_a
                                    } else {
                                        // Thinking didn't close OR tool-calling system prompt pulled it into a preamble ("I'll read...")!
                                        // Force a structured verdict turn starting at `STATUS:` so the 4L Sheriff LLM ALWAYS emits GREEN/RED + LEDGER.
                                        let close_toks = tk.encode("<|end_message|><|message_model|><|content_text|>STATUS:", true);
                                        if let Some(a_tok0) = dspark::prefill_dense_append_with_dspark(
                                            eng, ds, sh_stats.end_pos, &close_toks, true, 0.0, top_p, top_k, rng,
                                        ) {
                                            let a_pos0 = sh_stats.end_pos + close_toks.len();
                                            let (a_out, a_stats) = dspark::generate_spec_dense_varloop(
                                                eng, ds, None, a_pos0, a_tok0, 256, 0,
                                                0.0, top_p, top_k, rng, emargin_cfg, None, None,
                                                |t| !is_stop(tk, t) && t != tool_call_id,
                                            );
                                            gen_ms += a_stats.total_wall_ms;
                                            total_gen += a_out.len();
                                            sum_loop_toks += a_out.len() * cur_loops;
                                            sum_acc_toks += a_stats.tokens_emitted;
                                            sum_steps += a_stats.steps;
                                            format!("STATUS:{}", decode_str(tk, &a_out))
                                        } else {
                                            sh_phase_a
                                        }
                                    };
                                    sh_verdict = sh_ans_owned
                                        .split("<|end_message|>")
                                        .next()
                                        .unwrap_or(&sh_ans_owned)
                                        .replace("<|content_model_end_sampling|>", "")
                                        .replace("<|message_model|>", "")
                                        .trim()
                                        .to_string();
                                }
                                // Step 3: <1ms Zero-RoPE KV-Collapse (erase raw diff & Sheriff scratchpad!) + swap back to Builder Slot-0!
                                unsafe {
                                    std::ptr::copy_nonoverlapping(cs_snap.as_ptr(), eng.cs.contents().as_ptr() as *mut u8, cs_snap.len());
                                    let b = eng.kv_swa.borrow();
                                    std::ptr::copy_nonoverlapping(swa_snap.as_ptr(), b.contents().as_ptr() as *mut u8, swa_snap.len());
                                }
                                eng.set_persona_blend(0.0, default_persona_strength, crate::persona::PersonaParts::All);

                                let sh_up = sh_verdict.to_ascii_uppercase();
                                let is_green = sh_up.contains("STATUS: GREEN") && !sh_up.contains("STATUS: RED");
                                let collapsed: String = sh_verdict.split_whitespace().take(150).collect::<Vec<_>>().join(" ");
                                if !sheriff_ledger.is_empty() { sheriff_ledger.push('\n'); }
                                sheriff_ledger.push_str(&format!("[R{}] {}", edge_audit_turns + 1, collapsed));
                                full_text.push_str(&format!("\n<|sheriff_round_{}|>\n{}\n", edge_audit_turns + 1, collapsed));
                                eprintln!(
                                    "[swe-sheriff round={}/{} green={} oracle_rc={} words={}] {}",
                                    edge_audit_turns + 1,
                                    max_oracle_rounds,
                                    is_green,
                                    oracle_code,
                                    collapsed.split_whitespace().count(),
                                    collapsed.chars().take(120).collect::<String>()
                                );

                                let final_round = edge_audit_turns + 1 >= max_oracle_rounds;
                                let oracle_low = oracle_snippet.to_ascii_lowercase();
                                let oracle_no_tests = oracle_low.contains("no_tests") || oracle_low.contains("collected 0 items");
                                // Separate true test/compile failures from advisory mutant/coverage warnings ("survived")
                                // so surviving mutants NEVER silently suppress the 1-turn Adversarial Edge-Probe!
                                let oracle_hard_fail = oracle_code != 0
                                    && !oracle_no_tests
                                    && (oracle_low.contains("failed")
                                        || oracle_low.contains("assertionerror")
                                        || oracle_low.contains("traceback")
                                        || oracle_low.contains("syntaxerror")
                                        || oracle_low.contains("panic:")
                                        || oracle_low.contains("compilation failed")
                                        || oracle_low.contains("fail\t"));
                                let effective_green = is_green && !spec_surface_missing;
                                let has_time_for_probe = swe_time_budget_s
                                    .map_or(true, |b| t_run_start.elapsed().as_secs() < b);
                                // Run the 1-turn Adversarial Edge-Probe on ANY first GREEN (including Round-2 GREEN after Round-1 RED!)
                                let want_edge_probe = effective_green
                                    && !oracle_hard_fail
                                    && !ran_edge_probe
                                    && had_docker_edit
                                    && has_time_for_probe;
                                if effective_green && (!oracle_hard_fail || final_round) && !want_edge_probe {
                                    eprintln!("[swe-sheriff GREEN (oracle_rc={oracle_code}, hard_fail={oracle_hard_fail}, final_round={final_round}, probed={ran_edge_probe}) — exiting cleanly]");
                                } else {
                                    if want_edge_probe {
                                        ran_edge_probe = true;
                                        eprintln!("[swe-sheriff GREEN -> triggering 1-turn executable adversarial edge-probe before final exit]");
                                    }
                                    // Preserve unmodified Turn-0 mounted files (still verbatim in prompt_end_pos!)
                                    files_in_kv.clear();
                                    for f in &turn0_mounted_files {
                                        let rel = f.trim_start_matches("/app/");
                                        if !modified_set.contains(rel) {
                                            files_in_kv.insert(f.clone());
                                        }
                                    }
                                    // Mount ONLY the compressed <=150-word [SHERIFF LEDGER] + deterministic symbol index into clean rewound Builder KV!
                                    edge_audit_turns += 1;
                                    let idx_py = "import os,re\nexts={'.py','.go','.ts','.tsx','.js','.rs','.cc','.cpp','.h'}\nskip={'.git','node_modules','__pycache__','.pytest_cache','dist','build','target','input','artifacts'}\npat=re.compile(r'^\\s*(?:export\\s+)?(?:async\\s+)?(?:def|class|func|type|const|struct|fn)\\s+([A-Za-z_][A-Za-z0-9_]*)')\nrows=[]\nfor r,ds,fs in os.walk('/app'):\n ds[:]=sorted(d for d in ds if d not in skip and not d.startswith('.'))\n for fn in sorted(fs):\n  if os.path.splitext(fn)[1] not in exts: continue\n  p=os.path.join(r,fn)\n  try: ls=open(p,errors='ignore').read().splitlines()\n  except: continue\n  ss=[f'{m.group(1)}:{i}' for i,l in enumerate(ls,1) if (m:=pat.match(l))][:6]\n  rows.append(f'- {os.path.relpath(p,\"/app\")} ({len(ls)}L)'+(f' [{\", \".join(ss)}]' if ss else ''))\n  if len(rows)>=20: break\n if len(rows)>=20: break\nprint('\\n'.join(rows))";
                                    let repo_idx = std::process::Command::new("docker")
                                        .args(["exec", cid, "python3", "-c", idx_py])
                                        .output()
                                        .ok()
                                        .map(|o| String::from_utf8_lossy(&o.stdout).trim().chars().take(1200).collect::<String>())
                                        .unwrap_or_default();
                                    let idx_blk = if repo_idx.is_empty() {
                                        String::new()
                                    } else {
                                        format!("\n\n[REPO SYMBOL INDEX — instant .ikv mount via read_file]\n{repo_idx}")
                                    };
                                    let hardest_invariant: String = sh_verdict
                                        .lines()
                                        .find_map(|ln| {
                                            let t = ln.trim();
                                            let u = t.to_ascii_uppercase();
                                            if let Some(idx) = u.find("HARDEST_UNTESTED_INVARIANT:") {
                                                let val = t[idx + "HARDEST_UNTESTED_INVARIANT:".len()..].trim();
                                                if !val.is_empty() { Some(val.to_string()) } else { None }
                                            } else {
                                                None
                                            }
                                        })
                                        .unwrap_or_default();
                                    let probe_target_blk = if hardest_invariant.is_empty() {
                                        "Target the 2-3 nastiest 2-constraint invariants: resource/storage amplification under 1,000x overwrites, idle/empty sources, retraction on merge/truncate, out-of-order barriers, or multi-param/wide-unicode boundaries.".to_string()
                                    } else {
                                        format!("PRIMARY TARGET FLAGGED BY COLD SHERIFF:\n> {hardest_invariant}\nAlso check resource/storage amplification (1,000x overwrites / memory bloat) and 2-constraint boundary interactions.")
                                    };
                                    let oracle_diag_blk = if oracle_snippet.is_empty() {
                                        String::new()
                                    } else {
                                        format!("\n[MECHANICAL ORACLE COVERAGE & MUTATION REPORT]\n```\n{oracle_snippet}\n```")
                                    };
                                    if !effective_green {
                                        let red_tomb: String = format!(
                                            "Round {} RED: {}",
                                            edge_audit_turns + 1,
                                            collapsed.replace('\n', " ").chars().take(180).collect::<String>()
                                        );
                                        if !task_mem_retracted.contains(&red_tomb) {
                                            task_mem_retracted.push(red_tomb);
                                        }
                                        // Persist updated retracted tombstone to /tmp/task_memory.md so all agents stay consistent
                                        let updated_doc = format!(
                                            "# SHARED TASK MEMORY & SCRATCHPAD (v{})\n\n\
## PLAN_CONTRACT\n{}\n\n\
## VERIFIED_STATE\n{}\n\n\
## RETRACTED_DO_NOT_RETRY\n{}\n\n\
## SCRATCHPAD_NOTES\n{}\n",
                                            task_mem_ver + 1,
                                            if task_mem_plan.is_empty() { "(none)" } else { &task_mem_plan },
                                            task_mem_verified.iter().map(|s| format!("- {s}")).collect::<Vec<_>>().join("\n"),
                                            task_mem_retracted.iter().map(|s| format!("- {s}")).collect::<Vec<_>>().join("\n"),
                                            if pruned_scratch.is_empty() { "- (no scratchpad notes yet)" } else { &pruned_scratch },
                                        );
                                        task_mem_ver += 1;
                                        let _ = run_docker_write_file(cid, "/tmp/task_memory.md", &updated_doc);
                                    }
                                    let resume_mem_mount = if effective_green {
                                        task_mem_mount.clone()
                                    } else {
                                        format!(
                                            "\n<<< KV_MOUNT /oracle/task_memory.md >>>\n# SHARED TASK MEMORY & SCRATCHPAD (v{task_mem_ver})\n\n\
## PLAN_CONTRACT\n{}\n\n\
## VERIFIED_STATE\n{}\n\n\
## RETRACTED_DO_NOT_RETRY\n{}\n\n\
## SCRATCHPAD_NOTES\n{}\n<<< END_KV_MOUNT /oracle/task_memory.md >>>\n",
                                            if task_mem_plan.is_empty() { "(none)" } else { &task_mem_plan },
                                            task_mem_verified.iter().map(|s| format!("- {s}")).collect::<Vec<_>>().join("\n"),
                                            task_mem_retracted.iter().map(|s| format!("- {s}")).collect::<Vec<_>>().join("\n"),
                                            if pruned_scratch.is_empty() { "- (no scratchpad notes yet)" } else { &pruned_scratch },
                                        )
                                    };
                                    let resume_msg = if want_edge_probe {
                                        format!(
                                            "<|message_model|><|content_text|>Phase-1 edits have been applied to /app.<|end_message|>\
                                             <|message_user|><|content_text|>[ADVERSARIAL EDGE-PROBE GATE — FRESH KV (all edits in /app & Shared Task Memory are preserved)]\n\
                                             {resume_mem_mount}\n\
                                             Visible smoke tests and static review look clean ({collapsed}), BUT hidden verifiers test subtle multi-constraint edge cases NOT covered by visible tests.\n\
                                             {probe_target_blk}{oracle_diag_blk}\n\
                                             In 1-2 quick tool calls (do NOT re-read already mounted files or loop on `grep`):\n\
                                             1. Write & execute ONE standalone adversarial probe under `/tmp/edge_probe` targeting the PRIMARY TARGET above (plus a quick brute-force differential or space-amplification check).\n\
                                             2. If your probe exposes ANY real bug, fix it in `/app`, re-run both repo tests and your probe, delete `/tmp/edge_probe*`, commit cleanly (if git repo), and finish.\n\
                                             3. If every adversarial invariant passes 100%, delete `/tmp/edge_probe*` and output your final summary immediately.{idx_blk}\n\
                                             <|end_message|>"
                                        )
                                    } else {
                                        format!(
                                            "<|message_model|><|content_text|>Phase-1 edits have been applied to /app.<|end_message|>\
                                             <|message_user|><|content_text|>[CALM BUILDER PHASE 2 — FRESH KV FROM SHERIFF LEDGER (all edits in /app & Shared Task Memory are preserved)]\n\
                                             {resume_mem_mount}\n\
                                             Prior exploration clutter was collapsed via Zero-RoPE KV rewind. Disproven claims are pruned into RETRACTED_DO_NOT_RETRY above. Use the symbol index below to pull ONLY exact line ranges via `read_file` if needed, fix all concrete items flagged below AND verify every remaining requirement of the original task spec is implemented, re-run tests, commit cleanly (if git repo), and stop:\n\n\
                                             {collapsed}{idx_blk}\n\
                                             {}\n\
                                             <|end_message|>",
                                            if oracle_snippet.is_empty() {
                                                String::new()
                                            } else {
                                                format!("\n[MECHANICAL ORACLE SUMMARY]\n```\n{oracle_snippet}\n```")
                                            }
                                        )
                                    };
                                    full_text.push_str(&resume_msg);
                                    let res_segs = crate::kv_share::split_kv_mount_segments(&resume_msg);
                                    apply_reasoning_mode(eng, "exec", &mut active_mode, &mut mode_think_cap, &mut cur_loops);
                                    apply_loops(eng, init_l);
                                    cur_loops = init_l;
                                    let t_rs = Instant::now();
                                    let (res_tok0_opt, res_n_toks, res_pasted, res_cached, res_all_toks) =
                                        crate::kv_share::prefill_or_paste_segmented_with_pack_depth(
                                            eng, ds, &mut ikv_cache, tk, prompt_end_pos, init_l, 1, &[], &res_segs, temp, top_p, top_k, rng,
                                        );
                                    let rs_ms = t_rs.elapsed().as_secs_f64() * 1e3;
                                    eprintln!("[swe-resume-ikv total={res_n_toks} pasted={res_pasted} cached={res_cached} ({rs_ms:.1}ms)]");
                                    if let Some(next_tok) = res_tok0_opt {
                                        sam = DualSamDrafter::new(6, dspark::DS_MAX_SPEC);
                                        sam.add_static_tokens(ptoks);
                                        sam.add_static_tokens(&res_all_toks);
                                        sam.prime_cursors(ptoks);
                                        for &t in &res_all_toks { sam.observe_committed(t); }
                                        prefill_ms += rs_ms;
                                        pos = prompt_end_pos + res_n_toks;
                                        for p in 0..cur_loops.min(6) { synced_pos[p] = pos; }
                                        if allow_5l_burst && kv_5l_burst_toks > 0 && init_l == 4 && eng.max_passes >= 5 {
                                            let cnt = pos.saturating_sub(synced_pos[4]);
                                            eng.mirror_pass_kv_cs_range(synced_pos[4], cnt, 3, 5, true);
                                            synced_pos[4] = pos;
                                            cur_loops = 5;
                                            apply_loops(eng, 5);
                                            kv_5l_burst_rem = kv_5l_burst_toks;
                                        }
                                        cur_tok = next_tok;
                                        wave_think_toks = 0;
                                        turn_think_toks = 0;
                                        think_closed = false;
                                        in_thinking = false;
                                        stale_tool_turns = 0;
                                        tool_calls = 0;
                                        consec_readonly_turns = 0;
                                        consec_tmp_writes = 0;
                                        seen_bash_since_edit.clear();
                                        seen_test_base_since_edit.clear();
                                        recent_tool_sigs.clear();
                                        l17_state.reset_wave();
                                        rep.reset();
                                        cur_msg_text.clear();
                                        if swe_dyn_cap {
                                            turn_think_cap_override = Some(3072);
                                        }
                                        continue;
                                    }
                                }
                            }
                        } else if oracle_code != 0 && !oracle_snippet.is_empty() {
                            if swe_dyn_cap {
                                turn_think_cap_override = Some(6144);
                            }
                            reminder_opt = Some(format!(
                                "[MECHANICAL DIFF ORACLE — Round {}/{}]\n\
                                 Automated branch-coverage & boundary-mutation analysis of your diff found untested branches, surviving boundary mutants, or failing tests:\n\
                                 ```\n{}\n```\n\
                                 Write targeted tests covering these exact branches/boundaries, fix any real bugs they reveal, re-run the full test suite, and commit cleanly (`git add -A && git commit`).",
                                edge_audit_turns + 1,
                                max_oracle_rounds,
                                oracle_snippet
                            ));
                        } else {
                            eprintln!("[swe-mech-oracle CLEAN — exiting]");
                        }
                    } else if dirty_git {
                        reminder_opt = Some("Tests look good, but `/app` has uncommitted changes (`git status` is dirty). Please stage and commit your changes cleanly (`git add -A && git commit -m ...`) before finishing.".to_string());
                    }

                    if let Some(reminder) = reminder_opt {
                        if is_test_reminder {
                            test_reminder_turns += 1;
                        } else {
                            edge_audit_turns += 1;
                        }
                        think_closed = false;
                        in_thinking = false;
                        turn_think_toks = 0;
                        rep.reset();
                        cur_msg_text.clear();
                        eprintln!(
                            "[swe-pi-oracle pos={} round={}/{} tested={} dirty_git={}]",
                            stats.end_pos, edge_audit_turns, max_oracle_rounds, ran_test_since_edit, dirty_git
                        );
                        let msg = format!(
                            "<|end_message|><|message_user|><|content_text|>{reminder}<|end_message|>"
                        );
                        full_text.push_str(&msg);
                        let mut append_toks = Vec::with_capacity(128);
                        if let Some(pt) = stats.pending_tok { append_toks.push(pt); }
                        append_toks.extend(tk.encode(&msg, true));
                        for &t in &append_toks { sam.observe_committed(t); }
                        if let Some((min_l, max_l, _)) = emargin_cfg {
                            eng.mirror_pass_kv_cs_range(stats.end_pos, 0, min_l - 1, max_l, true);
                            apply_loops(eng, init_l);
                        } else {
                            sync_to_target(eng, &mut cur_loops, &mut synced_pos, stats.end_pos, init_l);
                        }
                        let t_ap = Instant::now();
                        if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                            eng, ds, stats.end_pos, &append_toks, true, temp, top_p, top_k, rng,
                        ) {
                            prefill_ms += t_ap.elapsed().as_secs_f64() * 1e3;
                            pos = stats.end_pos + append_toks.len();
                            for p in 0..cur_loops.min(6) { synced_pos[p] = pos; }
                            cur_tok = next_tok;
                            continue;
                        }
                    }
                } else {
                let board_txt = if std::path::Path::new(&plan_board_path).exists() {
                    run_inkling_plan_tool(&plan_board_path, cid, "plan show").1
                } else {
                    String::new()
                };
                let unchecked_edges: Vec<&str> = board_txt
                    .lines()
                    .filter(|l| l.trim_start().starts_with("[ ] "))
                    .collect();
                let missing_ont = !board_txt.contains("Ontologies:");
                if !unchecked_edges.is_empty() || missing_ont {
                    edge_audit_turns += 1;
                    think_closed = false;
                    in_thinking = false;
                    turn_think_toks = 0;
                    rep.reset();
                    cur_msg_text.clear();
                    apply_reasoning_mode(eng, "deep", &mut active_mode, &mut mode_think_cap, &mut cur_loops);
                    let audit_detail = if !unchecked_edges.is_empty() {
                        format!(
                            "Unchecked edge invariants on your plan board:\n{}\n\
                             Run a concise 3-LENS RED-GREEN SELF-COUNCIL before finishing (no extra fluff):\n\
                             - Lens 1 (Spec-Gap & Untouched Files): Re-check EVERY requirement in the original task against your actual code (including files you did NOT edit yet). Identify any requirement not yet covered by existing tests.\n\
                             - Lens 2 (Boundary, Resource & Ordering Stress): Check exact boundary inequalities (`<` vs `<=`), retention/storage/memory budgets (never keep unbounded redundant state), ordering/visibility/prefix invariants, and empty/idle/degenerate inputs.\n\
                             - Lens 3 (Executable Red-Green Gate): Write ONE concrete adversarial test in `/tmp/` targeting the highest-risk untested requirement from Lenses 1–2 and RUN IT via `bash`.\n\
                             REPRO-BEFORE-EDIT DISCIPLINE: Only edit code if your test FAILS (RED) and reproduces a real spec bug (keep any fix minimal and strictly backward-compatible with all existing public signatures). Clean up `/tmp/` test files, re-run full repo tests, and summarize.",
                            unchecked_edges.join("\n")
                        )
                    } else {
                        "Run a concise 3-LENS RED-GREEN SELF-COUNCIL before finishing (no extra fluff):\n\
                         - Lens 1 (Spec-Gap & Untouched Files): Re-check EVERY requirement in the original task against your actual code (including files you did NOT edit yet). Identify any requirement not yet covered by existing tests.\n\
                         - Lens 2 (Boundary, Resource & Ordering Stress): Check exact boundary inequalities (`<` vs `<=`), retention/storage/memory budgets (never keep unbounded redundant state), ordering/visibility/prefix invariants, and empty/idle/degenerate inputs.\n\
                         - Lens 3 (Executable Red-Green Gate): Write ONE concrete adversarial test in `/tmp/` targeting the highest-risk untested requirement from Lenses 1–2 and RUN IT via `bash`.\n\
                         REPRO-BEFORE-EDIT DISCIPLINE: Only edit code if your test FAILS (RED) and reproduces a real spec bug (keep any fix minimal and strictly backward-compatible with all existing public signatures). Clean up `/tmp/` test files, re-run full repo tests, and summarize.".to_string()
                    };
                    eprintln!(
                        "[swe-edge-audit pos={} unchecked={} missing_ont={}]",
                        stats.end_pos,
                        unchecked_edges.len(),
                        missing_ont
                    );
                    let audit_msg = format!(
                        "<|end_message|><|message_system|><|content_text|>[FINAL ADVERSARIAL EDGE AUDIT]\n{audit_detail}<|end_message|>"
                    );
                    full_text.push_str(&audit_msg);
                    let mut append_toks = Vec::with_capacity(96);
                    if let Some(pt) = stats.pending_tok { append_toks.push(pt); }
                    append_toks.extend(tk.encode(&audit_msg, true));
                    for &t in &append_toks { sam.observe_committed(t); }
                    if let Some((min_l, max_l, _)) = emargin_cfg {
                        eng.mirror_pass_kv_cs_range(stats.end_pos, 0, min_l - 1, max_l, true);
                        apply_loops(eng, init_l);
                    } else {
                        sync_to_target(eng, &mut cur_loops, &mut synced_pos, stats.end_pos, init_l);
                    }
                    let t_ap = Instant::now();
                    if let Some(next_tok) = dspark::prefill_dense_append_with_dspark(
                        eng, ds, stats.end_pos, &append_toks, true, temp, top_p, top_k, rng,
                    ) {
                        prefill_ms += t_ap.elapsed().as_secs_f64() * 1e3;
                        pos = stats.end_pos + append_toks.len();
                        for p in 0..cur_loops.min(6) { synced_pos[p] = pos; }
                        cur_tok = next_tok;
                        continue;
                    }
                }
                }
            }
        }
        break;
    }
    let mean_acc = if sum_steps > 0 { sum_acc_toks as f64 / sum_steps as f64 } else { 1.0 };
    let avg_loops = if let Some((min_l, max_l, _)) = emargin_cfg {
        let tot = total_gen.max(1) as f64;
        min_l as f64 + (sum_esc as f64 * (max_l - min_l) as f64) / tot
    } else if total_gen > 0 {
        sum_loop_toks as f64 / total_gen as f64
    } else {
        base_l as f64
    };
    eng.set_loopcd(base_lc);
    eng.per_pass_moe.set(base_moe);
    eng.think_steer_cfg.set(base_think_steer_cfg);
    eng.enable_l17_probe(false);
    (
        EvalRun {
            text: full_text,
            gen_toks: total_gen,
            prefill_ms,
            gen_ms,
            avg_loops,
            early_pct: 0.0,
            tool_calls: total_tool_calls,
            mean_acc,
            think_closed,
            l17_drp: l17_state.n_drops,
            l17_spk: l17_state.n_spikes,
            l17_hb_ret: l17_state.n_hb_ret,
            l17_hb_pro: l17_state.n_hb_pro,
            wb_waves: wave_idx,
            wb_notes: prev_wb_notes,
        },
        probe_escalated,
    )
}

fn run_policy(
    eng: &Engine,
    tk: &Tokenizer,
    ptoks: &[u32],
    policy: PolicyKind,
    max_new: usize,
    enable_tool: bool,
) -> EvalRun {
    let init_l = policy.init_loops(eng.max_passes);
    let headroom = if enable_tool { max_new + 2048 } else { max_new };
    let (mut cur_tok, mut prefill_ms) = prefill_prompt(eng, ptoks, init_l, headroom);
    if max_new == 0 {
        return EvalRun { prefill_ms, avg_loops: init_l as f64, mean_acc: 1.0, ..Default::default() };
    }

    let mut pos = ptoks.len();
    let mut total_gen = 0usize;
    let mut sum_lp = 0usize;
    let mut n_early = 0usize;
    let mut n_steps = 0usize;
    let mut gen_ms = 0.0f64;
    let mut full_text = String::new();
    let mut tool_calls = 0usize;
    let max_tool_turns = if enable_tool { 4usize } else { 0usize };

    loop {
        let mut turn_toks = Vec::with_capacity(512);
        turn_toks.push(cur_tok);
        total_gen += 1;

        let t0 = Instant::now();
        while total_gen < max_new {
            if is_stop(tk, *turn_toks.last().unwrap()) {
                break;
            }
            let (tok, used_lp, early) = policy.step_one(eng, pos);
            sum_lp += used_lp;
            if early { n_early += 1; }
            n_steps += 1;
            pos += 1;
            turn_toks.push(tok);
            total_gen += 1;
        }
        gen_ms += t0.elapsed().as_secs_f64() * 1e3;

        let turn_str = decode_str(tk, &turn_toks);
        full_text.push_str(&turn_str);

        if enable_tool
            && tool_calls < max_tool_turns
            && total_gen + 32 < max_new
            && is_stop(tk, *turn_toks.last().unwrap())
        {
            if let Some(code) = extract_python_tool_code(&turn_str) {
                tool_calls += 1;
                let tool_out = run_python_tool(&code);
                let tool_msg = format!("<|message_tool|>python_exec<|content_text|>{tool_out}<|end_message|>");
                full_text.push_str(&tool_msg);
                let mut append_toks = Vec::with_capacity(64);
                // The stop token at `pos` was not fed through the model yet; include it first for exact KV continuity.
                append_toks.push(*turn_toks.last().unwrap());
                append_toks.extend(tk.encode(&tool_msg, true));
                let (next_tok, p_ms) = prefill_append(eng, pos, &append_toks, init_l);
                prefill_ms += p_ms;
                pos += append_toks.len();
                cur_tok = next_tok;
                continue;
            }
        }
        break;
    }

    let avg_loops = if n_steps > 0 { sum_lp as f64 / n_steps as f64 } else { init_l as f64 };
    let early_pct = if n_steps > 0 { 100.0 * n_early as f64 / n_steps as f64 } else { 0.0 };
    EvalRun { text: full_text, gen_toks: total_gen, prefill_ms, gen_ms, avg_loops, early_pct, tool_calls, mean_acc: 1.0, ..Default::default() }
}

#[allow(clippy::too_many_arguments)]
pub fn run_prompts_eval(
    eng: &Engine,
    tk: &Tokenizer,
    mut dspark: Option<&mut DSpark>,
    prompts_file: &str,
    configs_csv: &str,
    effort: &str,
    max_new: usize,
    temp: f32,
    top_p: f32,
    top_k: usize,
    seed: u64,
) {
    let stdin_mode = prompts_file == "-";
    let mut items: Vec<(String, String)> = Vec::new();
    if !stdin_mode {
        let raw = std::fs::read_to_string(prompts_file).expect("read prompts file");
        for ln in raw.lines() {
            let s = ln.trim();
            if s.is_empty() { continue; }
            if let Some((id, prompt)) = s.split_once('\t') {
                items.push((id.to_string(), prompt.replace("\\n", "\n")));
            }
        }
    }
    let esc = |x: &str| {
        let mut o = String::with_capacity(x.len() + 16);
        for ch in x.chars() {
            match ch {
                '"' => o.push_str("\\\""),
                '\\' => o.push_str("\\\\"),
                '\n' => o.push_str("\\n"),
                '\r' => o.push_str("\\r"),
                '\t' => o.push_str("\\t"),
                c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
                c => o.push(c),
            }
        }
        o
    };

    let mut rng = if seed == 0 { 42 } else { seed };
    for cfg in configs_csv.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
        let parts: Vec<&str> = cfg.split('+').collect();
        let base_cfg = parts[0];
        let flags = &parts[1..];
        let enable_tool = flags.iter().any(|&f| f == "tool");
        let use_dspark = flags.iter().any(|&f| f == "dspark");
        let wave_cfg: Option<(usize, usize)> = flags.iter().find_map(|&f| {
            if f == "wave" {
                Some((4608, 2))
            } else if let Some(rest) = f.strip_prefix("wave:") {
                let p: Vec<&str> = rest.split(':').collect();
                let stall = p.first().and_then(|v| v.parse().ok()).unwrap_or(4608);
                let max_w = p.get(1).and_then(|v| v.parse().ok()).unwrap_or(2);
                Some((stall, max_w))
            } else {
                None
            }
        });
        let ramp_cfg: Option<RampSchedule> = flags.iter().find_map(|&f| {
            if f == "ramp" {
                Some(RampSchedule { start_l: 3, max_l: 4, steps: [(1536, 4), (0, 0), (0, 0)], n_steps: 1 })
            } else if let Some(rest) = f.strip_prefix("ramp:") {
                let p: Vec<usize> = rest.split(':').filter_map(|v| v.parse().ok()).collect();
                if p.len() >= 5 {
                    // Sliding 3-stage ramp: +ramp:l0:l1:l2:t1:t2 (e.g. +ramp:2:3:4:512:1536)
                    let (l0, l1, l2, t1, t2) = (p[0], p[1], p[2], p[3], p[4]);
                    Some(RampSchedule { start_l: l0, max_l: l0.max(l1).max(l2), steps: [(t1, l1), (t2, l2), (0, 0)], n_steps: 2 })
                } else {
                    // 2-stage ramp: +ramp:lo:hi:thr (e.g. +ramp:3:4:1536)
                    let lo = p.first().copied().unwrap_or(3);
                    let hi = p.get(1).copied().unwrap_or(4);
                    let thr = p.get(2).copied().unwrap_or(1536);
                    Some(RampSchedule { start_l: lo, max_l: hi.max(lo), steps: [(thr, hi), (0, 0), (0, 0)], n_steps: 1 })
                }
            } else {
                None
            }
        });
        let frontload_cfg: Option<(usize, usize, usize, f32)> = flags.iter().find_map(|&f| {
            if f == "frontload" {
                Some((4, 3, 192, 2.50))
            } else if let Some(rest) = f.strip_prefix("frontload:") {
                let p: Vec<&str> = rest.split(':').collect();
                let hi = p.first().and_then(|v| v.parse().ok()).unwrap_or(4);
                let lo = p.get(1).and_then(|v| v.parse().ok()).unwrap_or(3);
                let ptoks = p.get(2).and_then(|v| v.parse().ok()).unwrap_or(192);
                let athr = p.get(3).and_then(|v| v.parse().ok()).unwrap_or(2.50);
                Some((hi, lo, ptoks, athr))
            } else {
                None
            }
        });
        let fast_emit_loops: Option<usize> = flags.iter().find_map(|&f| {
            if f == "fast_emit" {
                Some(3)
            } else if let Some(rest) = f.strip_prefix("fast_emit:") {
                Some(rest.parse().unwrap_or(3))
            } else {
                None
            }
        });
        let l17_ctrl_cfg: Option<(f32, f32, f32, usize, usize, usize, usize, usize)> = flags.iter().find_map(|&f| {
            if f == "l17_ctrl" {
                Some((0.0, 0.0, 0.985, 4096, 0, 2, 512, 64))
            } else if let Some(rest) = f.strip_prefix("l17_ctrl:") {
                let p: Vec<&str> = rest.split(':').collect();
                let dd = p.first().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                let sd = p.get(1).and_then(|v| v.parse().ok()).unwrap_or(0.0);
                let bc = p.get(2).and_then(|v| v.parse().ok()).unwrap_or(0.985);
                let min_w = p.get(3).and_then(|v| v.parse().ok()).unwrap_or(4096);
                let max_w = p.get(4).and_then(|v| v.parse().ok()).unwrap_or(0);
                let max_waves = p.get(5).and_then(|v| v.parse().ok()).unwrap_or(2);
                let hb_iv = p.get(6).and_then(|v| v.parse().ok()).unwrap_or(512);
                let hb_toks = p.get(7).and_then(|v| v.parse().ok()).unwrap_or(64);
                Some((dd, sd, bc, min_w, max_w, max_waves, hb_iv, hb_toks))
            } else {
                None
            }
        });
        let exec_think_cap: Option<usize> = flags.iter().find_map(|&f| {
            if f == "exec_cap" {
                Some(3072)
            } else if let Some(rest) = f.strip_prefix("exec_cap:") {
                rest.parse().ok()
            } else {
                None
            }
        });
        let turbo_cfg = CodingTurboCfg {
            wave: wave_cfg,
            ramp: ramp_cfg,
            frontload: frontload_cfg,
            l17_ctrl: l17_ctrl_cfg,
            fast_emit_loops,
            sample_check: flags.iter().any(|&f| f == "sample_check"),
            exec_think_cap,
            swe_pi: flags.iter().any(|&f| f == "swe_pi"),
            swe_oracle: flags.iter().any(|&f| f == "swe_oracle"),
            swe_dyn_cap: flags.iter().any(|&f| f == "swe_dyn_cap"),
            swe_sheriff: flags.iter().any(|&f| f == "swe_sheriff"),
        };
        configure_turbo(eng, tk, flags);
        let policy = PolicyKind::parse(base_cfg, eng.max_passes);
        let base_slot0_strength: f32 = if eng.persona.borrow().as_ref().is_some_and(|p| p.ad0.name != "none") {
            1.0
        } else {
            0.0
        };

        let mut run_one = |raw_id: &str, prompt: &str| {
            // Optional per-prompt auto-scaling header: `@cfg[loops=1,slot=base|0|1,effort=0.05,tools=0|1]:<real_id>`
            let mut id = raw_id;
            let mut eff_policy = policy;
            let mut eff_effort = effort.to_string();
            let mut eff_tools = enable_tool;
            let mut eff_slot: Option<&str> = None;
            if let Some(rest) = raw_id.strip_prefix("@cfg[") {
                if let Some((spec, real_id)) = rest.split_once("]:") {
                    id = real_id;
                    for kv in spec.split(',') {
                        if let Some((k, v)) = kv.split_once('=') {
                            match k.trim() {
                                "loops" => {
                                    if let Ok(l) = v.trim().parse::<usize>() {
                                        eff_policy = PolicyKind::Fixed(l.clamp(1, eng.max_passes));
                                    }
                                }
                                "slot" => eff_slot = Some(v.trim()),
                                "effort" => eff_effort = v.trim().to_string(),
                                "tools" => eff_tools = v.trim() == "1" || v.trim() == "true",
                                _ => {}
                            }
                        }
                    }
                }
            }
            match eff_slot {
                Some("base") | Some("none") => eng.set_persona_blend(0.0, 0.0, crate::persona::PersonaParts::All),
                Some("0") => eng.set_persona_blend(0.0, base_slot0_strength, crate::persona::PersonaParts::All),
                Some("1") => eng.set_persona_blend(1.0, 1.0, crate::persona::PersonaParts::All),
                _ => eng.set_persona_blend(0.0, base_slot0_strength, crate::persona::PersonaParts::All),
            }
            let active_ws: Option<String> = if let Some(rest) = id.strip_prefix("docker:") {
                rest.split(':').next().map(|s| s.to_string())
            } else if let Some(rest) = id.strip_prefix("local:") {
                rest.split(':').next().map(|s| format!("local:{s}"))
            } else {
                None
            };
            if let Some(ref cid) = active_ws {
                unsafe { std::env::set_var("ERISINKY_ACTIVE_DOCKER_CID", cid); }
                let safe: String = cid.chars().rev().take(16).collect::<String>().chars().rev()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                    .collect();
                let _ = std::fs::remove_file(format!("/tmp/inkling_plan_{safe}.tsv"));
                let _ = std::fs::remove_dir_all(format!("/tmp/inkling_plan_{safe}_kv"));
            } else {
                unsafe { std::env::remove_var("ERISINKY_ACTIVE_DOCKER_CID"); }
            }
            let tool_hdr = if eff_tools {
                if active_ws.is_some() {
                    if turbo_cfg.swe_pi { TOOL_DECLARE_SWE_PI } else { TOOL_DECLARE_DOCKER }
                } else {
                    TOOL_DECLARE_PYTHON
                }
            } else {
                ""
            };
            let suffix = if eff_effort == "0" && !eff_tools { "<|message_model|><|content_text|>" } else { "" };
            let full = format!(
                "{tool_hdr}<|message_system|><|content_text|>Thinking effort level: {eff_effort}<|end_message|><|message_user|><|content_text|>{prompt}<|end_message|>{suffix}"
            );
            let ptoks = tk.encode(&full, true);
            let res = if use_dspark {
                let ds = dspark.as_deref_mut().expect("+dspark requested but --dspark PATH not provided");
                run_policy_dspark(eng, tk, ds, &ptoks, eff_policy, &eff_effort, max_new, eff_tools, turbo_cfg, temp, top_p, top_k, &mut rng)
            } else {
                run_policy(eng, tk, &ptoks, eff_policy, max_new, eff_tools)
            };
            println!(
                "{{\"cfg\":\"{}\",\"id\":\"{}\",\"gen_toks\":{},\"gen_ms\":{:.2},\"prefill_ms\":{:.2},\"avg_loops\":{:.2},\"early_1l_pct\":{:.1},\"tool_calls\":{},\"mean_acc\":{:.2},\"think_closed\":{},\"l17_drp\":{},\"l17_spk\":{},\"l17_hb_ret\":{},\"l17_hb_pro\":{},\"wb_waves\":{},\"wb_notes\":\"{}\",\"text\":\"{}\"}}",
                esc(cfg), esc(id), res.gen_toks, res.gen_ms, res.prefill_ms, res.avg_loops, res.early_pct, res.tool_calls, res.mean_acc, res.think_closed, res.l17_drp, res.l17_spk, res.l17_hb_ret, res.l17_hb_pro, res.wb_waves, esc(&res.wb_notes), esc(&res.text)
            );
            let _ = std::io::Write::flush(&mut std::io::stdout());
        };
        if stdin_mode {
            use std::io::BufRead;
            let stdin = std::io::stdin();
            for line in stdin.lock().lines() {
                let Ok(ln) = line else { break; };
                let s = ln.trim();
                if s.is_empty() { continue; }
                if let Some((id, prompt)) = s.split_once('\t') {
                    run_one(id, &prompt.replace("\\n", "\n"));
                }
            }
            break;
        }
        for (id, prompt) in &items {
            run_one(id, prompt);
        }
    }
}
