//! Embedding API for external harnesses (inkarus).
//!
//! Additive only: everything here is built from public items of the other modules, so it never conflicts with work
//! in them. The setup mirrors the `varloop-bench` subcommand (`main.rs`) and `run_policy_dspark_inner`
//! (`varloop_bench.rs`): the same load, the same engine-level policy flags, prefill-append and
//! `dspark::generate_spec_dense_varloop`.
//!
//! Positions: `fed()` tokens have gone through the model (their K/V and conv state are in the engine and their taps
//! are in DSpark). `generate` takes an anchor token that sits, unfed, at `fed()`; it emits the anchor first through
//! `on_token` and returns the token it stopped on as `pending` (emitted, not yet fed), exactly like `SpecStats`.

use crate::dspark::{self, DSpark, L17CtrlCfg, L17CtrlState};
use crate::engine::{Engine, ThinkSteerCfg, VerifyMoeOpt, E, EXT};
use crate::loopcd::LoopCdCfg;
use crate::spec::DualSamDrafter;
use crate::tokenizer::Tokenizer;
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::time::Instant;

/// What to load. `policy` is a `varloop-bench` policy string (`4L+ws5p+dspark+loopcd:0.25+dyn_think+...`).
#[derive(Clone, Debug, Default)]
pub struct LoadCfg {
    pub model: String,
    pub dspark: Option<String>,
    pub ctx: usize,
    pub policy: String,
}

#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub temp: f32,
    pub top_p: f32,
    pub top_k: usize,
}

/// How a policy string was taken in.
#[derive(Clone, Debug, Default)]
pub struct PolicyInfo {
    pub loops: usize,
    pub dspark: bool,
    /// Flags configured on the engine.
    pub applied: Vec<String>,
    /// Flags that drive the `varloop-bench` harness loop (not the engine) or are unknown; nothing was done for them.
    pub ignored: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct GenOut {
    /// Emitted tokens; `toks[0]` is the anchor.
    pub toks: Vec<u32>,
    /// All positions `< end_pos` are fed.
    pub end_pos: usize,
    /// The last emitted token, not fed yet (`None` when the last emitted token was fed too).
    pub pending: Option<u32>,
    /// When `pending` is `None`: the greedy prediction for `end_pos` the engine already computed (temp 0 only).
    pub next: Option<u32>,
    pub steps: usize,
    pub wall_ms: f64,
}

/// The dyn_think state `generate_spec_dense_varloop` keeps in an `L17CtrlState` between calls.
#[derive(Clone, Copy, Debug)]
struct ThinkCarry {
    in_think: bool,
    dyn_ring: [bool; 64],
    dyn_ring_pos: usize,
    dyn_think_seen: usize,
    dyn_scale: f32,
}

/// A saved engine state at `fed` positions: conv state, sliding-window rings, depth, and the per-call carries.
pub struct Snapshot {
    fed: usize,
    /// `Engine::snapshot()`: (conv state, sliding-window rings).
    state: (Vec<u8>, Vec<u8>),
    ds_first: usize,
    loops: usize,
    synced: [usize; 6],
    think: ThinkCarry,
}

impl Snapshot {
    pub fn fed(&self) -> usize {
        self.fed
    }

    pub fn bytes(&self) -> usize {
        self.state.0.len() + self.state.1.len()
    }
}

pub struct Inkling {
    pub eng: Engine,
    pub tk: Tokenizer,
    pub ds: Option<DSpark>,
    use_dspark: bool,
    loops: usize,
    base_lc: LoopCdCfg,
    base_moe: Option<[VerifyMoeOpt; 7]>,
    /// `synced[p]`: pass `p` holds K/V for positions `< synced[p]`. Passes below `loops` are always synced to `fed`.
    synced: [usize; 6],
    think: L17CtrlState,
    think_id: u32,
    text_id: u32,
    end_msg_id: u32,
    /// Fed tokens, position by position.
    hist: Vec<u32>,
    sam: DualSamDrafter,
    /// Positions `< sam_upto` have been observed by the SAM drafter.
    sam_upto: usize,
    /// Length of the first prefill, kept as the SAM's static corpus (the bench's prompt).
    static_len: usize,
    rng: u64,
    spec_k: usize,
}

/// The result of a prefill: the next position's logits, kept so the first token can be chosen later.
#[derive(Clone)]
pub struct Fed {
    /// GPU argmax of the logits.
    pub greedy: u32,
    pub logits: Vec<f32>,
    pub ms: f64,
}

const L17_ASSET: &str = "varloop_think_effort_l17.f32";

fn l17_path() -> Result<String, String> {
    if let Ok(v) = std::env::var("ERISINKY_VARLOOP_L17") {
        if !v.is_empty() && std::path::Path::new(&v).exists() {
            return Ok(v);
        }
    }
    let here = env!("CARGO_MANIFEST_DIR");
    for c in [format!("{here}/assets/{L17_ASSET}"), format!("{here}/models/{L17_ASSET}")] {
        if std::path::Path::new(&c).exists() {
            return Ok(c);
        }
    }
    Err(format!("{L17_ASSET} not found (set ERISINKY_VARLOOP_L17)"))
}

/// Same values as the private `varloop_bench::preset_ws5p`.
fn preset_ws5p(pass0_top2: bool) -> [VerifyMoeOpt; 7] {
    let m = |mass_pct: u8, pin_k: u8| VerifyMoeOpt {
        topk: 0, budget: 0, pin_k, mass_pct, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0,
    };
    let p0 = if pass0_top2 {
        VerifyMoeOpt { topk: 2, budget: 0, pin_k: 2, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 }
    } else {
        m(75, 4)
    };
    [m(85, 4), p0, m(70, 3), m(70, 3), m(75, 3), m(80, 4), m(85, 4)]
}

fn is_harness_flag(f: &str) -> bool {
    const NAMES: &[&str] = &[
        "tool", "fast_emit", "l17_ctrl", "swe_pi", "swe_oracle", "swe_sheriff", "swe_dyn_cap", "exec_cap", "wave",
        "ramp", "frontload", "sample_check",
    ];
    let name = f.split(':').next().unwrap_or(f);
    NAMES.contains(&name)
}

impl Inkling {
    /// Load model, tokenizer and DSpark as `varloop-bench` does, then apply `cfg.policy`.
    pub fn load(cfg: &LoadCfg) -> Result<(Inkling, PolicyInfo), String> {
        if !std::path::Path::new(&cfg.model).exists() {
            return Err(format!("model not found: {}", cfg.model));
        }
        let ctx = cfg.ctx.max(EXT).div_ceil(64) * 64;
        let eng = Engine::load_with_passes(&cfg.model, ctx, false, Some(5));
        // Pin the sliding-window rings at their final size so `snapshot`/`restore` always copy the same layout.
        eng.reserve(EXT.min(eng.max_ctx), false);
        let tk = Tokenizer::load(&eng.g);
        let ds = match &cfg.dspark {
            Some(p) => Some(DSpark::load(&eng, p, ctx, true)?),
            None => None,
        };
        let one = |lit: &str| tk.encode(lit, true).last().copied().unwrap_or(0);
        let (think_id, text_id, end_msg_id) = (one("<|content_thinking|>"), one("<|content_text|>"), one("<|end_message|>"));
        let mut ink = Inkling {
            eng,
            tk,
            ds,
            use_dspark: false,
            loops: 1,
            base_lc: LoopCdCfg::off(),
            base_moe: None,
            synced: [0; 6],
            think: L17CtrlState::default(),
            think_id,
            text_id,
            end_msg_id,
            hist: Vec::new(),
            sam: DualSamDrafter::new(6, dspark::DS_MAX_SPEC),
            sam_upto: 0,
            static_len: 0,
            rng: 42,
            spec_k: 0,
        };
        let info = ink.apply_policy(&cfg.policy)?;
        Ok((ink, info))
    }

    /// Engine-level part of `varloop_bench::configure_turbo` plus the base depth. Call before the first prefill.
    pub fn apply_policy(&mut self, policy: &str) -> Result<PolicyInfo, String> {
        let parts: Vec<&str> = policy.split('+').map(str::trim).filter(|s| !s.is_empty()).collect();
        let base = parts.first().copied().unwrap_or("4L");
        let loops: usize = base
            .trim_end_matches('L')
            .parse()
            .map_err(|_| format!("unsupported policy base `{base}` (only fixed `<n>L`)"))?;
        let flags = &parts[1.min(parts.len())..];
        let eng = &self.eng;
        let mut info = PolicyInfo { loops: loops.clamp(1, eng.max_passes), ..Default::default() };
        let mut applied = |f: &str| info.applied.push(f.to_string());

        if flags.iter().any(|&f| matches!(f, "dnq4" | "full" | "full_safe")) {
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

        let want_dyn = flags.iter().any(|&f| f == "dyn_think" || f.starts_with("dyn_think:"));
        let want_coda = want_dyn || flags.iter().any(|&f| f == "coda" || f.starts_with("coda:"));
        if want_coda {
            let (scale, extend) = if want_dyn {
                flags
                    .iter()
                    .find_map(|&f| f.strip_prefix("dyn_think:"))
                    .map(|rest| {
                        let p: Vec<&str> = rest.split(':').collect();
                        (
                            p.first().and_then(|v| v.parse().ok()).unwrap_or(2.5),
                            p.get(1).and_then(|v| v.parse().ok()).unwrap_or(-2.0),
                        )
                    })
                    .unwrap_or((2.5, -2.0))
            } else {
                let s = flags.iter().find_map(|&f| f.strip_prefix("coda:").and_then(|v| v.parse().ok())).unwrap_or(5.0);
                (s, 0.0)
            };
            let path = l17_path()?;
            let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
            if bytes.len() != E * 4 {
                return Err(format!("{path}: expected {} bytes, got {}", E * 4, bytes.len()));
            }
            let dir: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            eng.set_think_steer_l17_dir(Some(&dir), false);
            eng.think_steer_cfg.set(ThinkSteerCfg {
                scale,
                think_id: self.think_id,
                end_msg_id: self.end_msg_id,
                text_id: self.text_id,
                dyn_mode: want_dyn,
                extend_scale: extend,
            });
        } else {
            eng.think_steer_cfg.set(ThinkSteerCfg::default());
            eng.think_steer_scales.set([0.0; 8]);
        }

        let mut lc = LoopCdCfg::off();
        for &f in flags {
            let parse2 = |rest: &str, dflt: f32| {
                let p: Vec<&str> = rest.split(':').collect();
                if p.len() >= 2 {
                    (p[0].parse().unwrap_or(99), p[1].parse().unwrap_or(dflt))
                } else {
                    (99, p[0].parse().unwrap_or(dflt))
                }
            };
            if f == "loopcd" {
                lc = LoopCdCfg::hidden(0.25);
                lc.ref_pass = 99;
            } else if let Some(rest) = f.strip_prefix("loopcd:") {
                let (rp, om) = parse2(rest, 0.25);
                lc = LoopCdCfg::hidden(om);
                lc.ref_pass = rp;
            } else if f == "loopcd_adapt" {
                lc = LoopCdCfg::adaptive(0.50, 0.10);
                lc.ref_pass = 99;
                lc.use_coda = false;
            } else if let Some(rest) = f.strip_prefix("loopcd_adapt:") {
                let (rp, om) = parse2(rest, 0.50);
                lc = LoopCdCfg::adaptive(om, 0.10);
                lc.ref_pass = rp;
                lc.use_coda = false;
            }
        }
        eng.set_loopcd(lc);

        let want_ds = flags.contains(&"dspark");
        if want_ds && self.ds.is_none() {
            return Err("policy has +dspark but no DSpark model was loaded".into());
        }
        let mut ignored = Vec::new();
        for &f in flags {
            let engine_flag = matches!(f, "dnq4" | "full" | "full_safe" | "ws5p" | "ws5p_safe" | "dspark" | "loopcd" | "loopcd_adapt" | "dyn_think" | "coda")
                || ["dyn_think:", "coda:", "loopcd:", "loopcd_adapt:"].iter().any(|p| f.starts_with(p));
            if engine_flag {
                applied(f);
            } else {
                ignored.push(if is_harness_flag(f) { f.to_string() } else { format!("{f} (unknown)") });
            }
        }
        info.ignored = ignored;
        info.dspark = want_ds;
        self.use_dspark = want_ds;
        self.base_lc = self.eng.loopcd_cfg();
        self.base_moe = self.eng.per_pass_moe.get();
        self.loops = info.loops;
        self.apply_loops(info.loops);
        Ok(info)
    }

    // ----------------------------------------------------------------------------------------------- tokenizer

    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        self.tk.encode(text, parse_special)
    }

    /// The id of one special token literal (`<|end_message|>`), or `None` if it is not exactly one special token.
    pub fn special(&self, literal: &str) -> Option<u32> {
        match self.tk.encode(literal, true).as_slice() {
            [id] if self.tk.is_special(*id) => Some(*id),
            _ => None,
        }
    }

    pub fn decode(&self, toks: &[u32]) -> String {
        let bytes: Vec<u8> = toks.iter().flat_map(|&t| self.tk.decode_bytes(t)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn eos(&self) -> u32 {
        self.tk.eos
    }

    // ----------------------------------------------------------------------------------------------- state

    pub fn fed(&self) -> usize {
        self.hist.len()
    }

    pub fn max_ctx(&self) -> usize {
        self.eng.max_ctx
    }

    pub fn loops(&self) -> usize {
        self.loops
    }

    pub fn reseed(&mut self, seed: u64) {
        self.rng = if seed == 0 { 42 } else { seed };
    }

    /// `apply_loops` of `run_policy_dspark_inner`: below 3 loops LoopCD is off and ws5p falls back to its safe preset.
    fn apply_loops(&self, n: usize) {
        self.eng.set_loops(n);
        if n < 3 {
            self.eng.set_loopcd(LoopCdCfg::off());
            if self.base_moe.is_some() {
                self.eng.per_pass_moe.set(Some(preset_ws5p(false)));
            }
        } else {
            self.eng.set_loopcd(self.base_lc);
            self.eng.per_pass_moe.set(self.base_moe);
        }
    }

    /// Change depth. Raising it first mirrors the K/V and conv state the new passes missed (`sync_to_target`).
    pub fn set_loops(&mut self, n: usize) {
        let n = n.clamp(1, self.eng.max_passes);
        let fed = self.fed();
        let cur = self.loops;
        for p in 0..cur.min(6) {
            self.synced[p] = fed;
        }
        for p in cur..n.min(6) {
            let from = self.synced[p];
            self.eng.mirror_pass_kv_cs_range(from, fed.saturating_sub(from), p - 1, p + 1, true);
            self.synced[p] = fed;
        }
        self.loops = n;
        self.apply_loops(n);
    }

    fn update_think(&mut self, toks: &[u32]) {
        for &t in toks {
            if t == self.think_id {
                self.think.in_think = true;
                self.think.dyn_ring = [false; 64];
                self.think.dyn_ring_pos = 0;
                self.think.dyn_think_seen = 0;
                self.think.dyn_scale = 0.0;
            } else if t == self.text_id || t == self.end_msg_id {
                self.think.in_think = false;
                self.think.dyn_scale = 0.0;
            }
        }
    }

    // ----------------------------------------------------------------------------------------------- prefill

    /// Feed all of `toks` at `fed()` with logits at the end, as `varloop-bench` prefills a prompt or a tool result
    /// (`prefill_dense_append_with_dspark`, or `varloop_bench::prefill_append` without DSpark). The first new token
    /// is not chosen here: pass the returned `Fed` to `first_token` with the sampling of the `generate` call.
    pub fn prefill(&mut self, toks: &[u32]) -> Result<Fed, String> {
        let p0 = self.fed();
        if toks.is_empty() {
            return Err("prefill: no tokens".into());
        }
        let end = p0 + toks.len();
        if end + 64 > self.eng.max_ctx {
            return Err(format!("context full: {end} + 64 > {}", self.eng.max_ctx));
        }
        let t0 = Instant::now();
        if p0 == 0 {
            self.eng.reset();
            if let Some(ds) = self.ds.as_mut() {
                ds.reset();
            }
        }
        self.apply_loops(self.loops);
        // temp 0 here only selects the GPU argmax (written to `token_at(end)`); no sampling and no RNG use.
        let greedy = if self.use_dspark {
            let ds = self.ds.as_mut().expect("use_dspark implies a loaded DSpark");
            let mut rng = 0u64;
            dspark::prefill_dense_append_with_dspark(&self.eng, ds, p0, toks, true, 0.0, 1.0, 1, &mut rng)
                .expect("logits_end prefill returns a token")
        } else {
            let eng = &self.eng;
            let n = toks.len();
            eng.reserve(end + 64, p0 > 0);
            eng.ensure_batch(n.max(64).min(eng.chunk));
            eng.set_tokens(p0, toks);
            let mut off = 0usize;
            while off < n {
                let take = (n - off).min(eng.chunk);
                let last = off + take == n;
                let cb = eng.gpu.cmd();
                eng.encode_prefill(&cb, p0 + off, take, last, last);
                cb.commit();
                cb.waitUntilCompleted();
                off += take;
            }
            eng.token_at(end)
        };
        let logits = self.eng.logits().to_vec();
        if !self.use_dspark {
            self.eng.release_batch();
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        self.hist.extend_from_slice(toks);
        for p in 0..self.loops.min(6) {
            self.synced[p] = end;
        }
        // SAM: the first prefill is the static corpus (the bench's prompt); later feeds are observed in order.
        if p0 == 0 {
            self.sam.clear();
            self.sam.add_static_tokens(toks);
            self.sam.prime_cursors(toks);
            self.static_len = toks.len();
        } else {
            for (i, &t) in toks.iter().enumerate() {
                if p0 + i >= self.sam_upto {
                    self.sam.observe_committed(t);
                }
            }
        }
        self.sam_upto = self.sam_upto.max(end);
        self.update_think(toks);
        Ok(Fed { greedy, logits, ms })
    }

    /// The first token after a prefill, chosen as `prefill_dense_append_with_dspark` does: the GPU argmax at
    /// temp 0, else `sample_full_logits` on the prefill logits with this session's RNG.
    pub fn first_token(&mut self, fed: &Fed, s: &Sampling) -> u32 {
        if s.temp <= 0.0 {
            fed.greedy
        } else {
            dspark::sample_full_logits(&fed.logits, self.eng.softcap, s.temp, s.top_p, s.top_k, &mut self.rng)
        }
    }

    /// Draft length per verify step: 0 = `AdaptiveK` (what `varloop-bench` uses), `1..=7` = fixed.
    /// `AdaptiveK` scales its cost model by measured GPU verify time (`dspark.rs` `AdaptiveK::observe`), so with 0
    /// the step boundaries, and through dyn_think the output, can vary between identical runs.
    pub fn set_spec_k(&mut self, k: usize) {
        self.spec_k = k.min(dspark::DS_MAX_SPEC);
    }

    // ----------------------------------------------------------------------------------------------- generate

    /// Generate from `anchor` sitting unfed at `fed()`. The anchor is emitted first (`toks[0]`, counted in `max`).
    /// `on_token` returning false stops right after that token; the state is then consistent at `end_pos`.
    pub fn generate(
        &mut self,
        anchor: u32,
        max: usize,
        s: &Sampling,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<GenOut, String> {
        let p0 = self.fed();
        let room = self.eng.max_ctx.saturating_sub(p0 + 16 + 64);
        let max = max.min(room);
        if max == 0 {
            return Err(format!("context full at {p0} of {}", self.eng.max_ctx));
        }
        self.apply_loops(self.loops);
        // The anchor was already observed (it is a pending token being continued): re-prime the cursors to just
        // before it, since `generate_spec_dense_varloop` observes its anchor again.
        if self.sam_upto > p0 {
            let tail = &self.hist[p0.saturating_sub(64)..p0];
            self.sam.prime_cursors(tail);
        }
        let t0 = Instant::now();
        let (out, end_pos, pending, steps) = if self.use_dspark {
            let ds = self.ds.as_mut().expect("use_dspark implies a loaded DSpark");
            // Carry dyn_think state across calls. With the L17 probe off, `read_l17_metrics` is `None`, so no L17
            // event can fire; the state only carries `in_think` and the margin ring.
            let never = L17CtrlCfg {
                drop_delta: 0.0,
                spike_delta: 0.0,
                basin_cos: 2.0,
                min_wave_toks: usize::MAX,
                max_wave_toks: 0,
                wave_allowed: false,
                hb_interval: 0,
                hb_toks: 0,
            };
            self.eng.enable_l17_probe(false);
            let (out, st) = dspark::generate_spec_dense_varloop(
                &self.eng,
                ds,
                Some(&mut self.sam),
                p0,
                anchor,
                max,
                self.spec_k,
                s.temp,
                s.top_p,
                s.top_k,
                &mut self.rng,
                None,
                None,
                Some((never, &mut self.think)),
                |t| on_token(t),
            );
            (out, st.end_pos, st.pending_tok, st.steps)
        } else {
            self.generate_plain(p0, anchor, max, s, on_token)
        };
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let n_fed = end_pos - p0;
        self.hist.extend_from_slice(&out[..n_fed]);
        self.sam_upto = p0 + out.len();
        for p in 0..self.loops.min(6) {
            self.synced[p] = end_pos;
        }
        let next = if pending.is_none() { Some(self.eng.token_at(end_pos)) } else { None };
        Ok(GenOut { toks: out, end_pos, pending, next, steps, wall_ms })
    }

    /// Plain decode without DSpark (one token per step).
    fn generate_plain(
        &mut self,
        p0: usize,
        anchor: u32,
        max: usize,
        s: &Sampling,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> (Vec<u32>, usize, Option<u32>, usize) {
        let eng = &self.eng;
        eng.reserve(p0 + max + 16, true);
        let greedy = s.temp <= 0.0;
        let mut out = vec![anchor];
        let mut pos = p0;
        let mut cur = anchor;
        let mut steps = 0usize;
        if on_token(anchor) && out.len() < max {
            loop {
                eng.set_tokens(pos, &[cur]);
                let cb = eng.step(pos, true, greedy);
                cb.waitUntilCompleted();
                steps += 1;
                pos += 1;
                cur = if greedy {
                    eng.token_at(pos)
                } else {
                    dspark::sample_full_logits(eng.logits(), eng.softcap, s.temp, s.top_p, s.top_k, &mut self.rng)
                };
                out.push(cur);
                if !on_token(cur) || out.len() >= max {
                    break;
                }
            }
        }
        (out, pos, Some(cur), steps)
    }

    // ----------------------------------------------------------------------------------------------- marks

    /// Save the state at `fed()`: `Engine::snapshot` (conv state + sliding-window rings) plus depth and carries.
    /// Full-attention K/V is positional and only ever written at `>= fed()`, so it needs no copy.
    pub fn snapshot(&self) -> Snapshot {
        let ds_first = self.ds.as_ref().map_or(usize::MAX, |d| d.first_ingested_pos);
        Snapshot {
            fed: self.fed(),
            state: self.eng.snapshot(),
            ds_first,
            loops: self.loops,
            synced: self.synced,
            think: ThinkCarry {
                in_think: self.think.in_think,
                dyn_ring: self.think.dyn_ring,
                dyn_ring_pos: self.think.dyn_ring_pos,
                dyn_think_seen: self.think.dyn_think_seen,
                dyn_scale: self.think.dyn_scale,
            },
        }
    }

    /// Return to a snapshot taken on the current history (its `fed` must be `<= fed()`).
    ///
    /// DSpark's draft context K/V (rings of 1024 positions in its local layers) and its `f_rnn` row are private to
    /// `dspark.rs`, so they are not saved. Once generation after the snapshot wraps the ring, drafts after the restore
    /// differ from the first time. Verification keeps every token exact, except under dyn_think: it re-evaluates its
    /// steering scale once per verify step (`dspark.rs` ~2441, applied by `set_ts`), so different step boundaries
    /// give different text. `ingested_pos` must equal the next draft position or the draft runs with no context,
    /// so it is reset here.
    pub fn restore(&mut self, s: &Snapshot) -> Result<(), String> {
        if s.fed > self.fed() {
            return Err(format!("snapshot at {} is ahead of the current position {}", s.fed, self.fed()));
        }
        let swa_len = self.eng.kv_swa.borrow().length();
        if swa_len != s.state.1.len() {
            return Err(format!("sliding-window ring resized since the snapshot ({} -> {swa_len})", s.state.1.len()));
        }
        self.eng.restore(&s.state);
        if let Some(ds) = self.ds.as_mut() {
            ds.ingested_pos = s.fed;
            ds.first_ingested_pos = if s.fed == 0 { usize::MAX } else { s.ds_first };
        }
        self.loops = s.loops;
        self.synced = s.synced;
        self.apply_loops(s.loops);
        let t = s.think;
        self.think.in_think = t.in_think;
        self.think.dyn_ring = t.dyn_ring;
        self.think.dyn_ring_pos = t.dyn_ring_pos;
        self.think.dyn_think_seen = t.dyn_think_seen;
        self.think.dyn_scale = t.dyn_scale;
        self.hist.truncate(s.fed);
        self.rebuild_sam();
        Ok(())
    }

    fn rebuild_sam(&mut self) {
        let n = self.hist.len();
        let st = self.static_len.min(n);
        self.sam.clear();
        self.sam.add_static_tokens(&self.hist[..st]);
        self.sam.prime_cursors(&self.hist[..st]);
        for &t in &self.hist[st..] {
            self.sam.observe_committed(t);
        }
        self.sam_upto = n;
    }
}
