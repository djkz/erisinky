//! NoPE-only L1/L2 memory steering (`buffer(13)` `NOPE_BIAS`):
//!
//! 1. **Floored token-mass exponential `<think>` decay (`floor + tau_toks`):**
//!    Open `<|content_thinking|>` stays `0.0` (zero intra-thought amnesia). Completed `<think>`
//!    tokens decay continuously by `-min(floor + 4 * dist_think_toks / tau_toks, 128) * 0.25`
//!    logits (`e^{-floor - x/tau}` -> bounded effective `<think>` mass forever, immune to
//!    short-turn bash-check amnesia and verbatim `0.00` echo chambers).
//! 2. **Zero-copy in-RAM L1 -> L2 aged tool-result eviction (`tool_hot_toks`, `tool_min_hot_spans`):**
//!    Open `<|message_tool|>` stays `0.0`. The newest `max(tool_min_hot_spans, tool_hot_toks)`
//!    completed tool results stay hot in L1 (`0.0`); older tool outputs are pushed to cold L2
//!    (`-128` = `-32.0` logits -> 0% L1 softmax weight AND 100% K+V DRAM-skipped by `simd_all(l2_cold)`).
//! 3. **MoLA-style Pass-0 L5 Cold-L2 Recall (`l2_recall_budget_toks`):**
//!    Pass 0 / Layer 5 (full-attention slot 0) acts as a cheap shared memory index over cold L2
//!    64-token tool pages. On each prefill boundary, captured slot-0 L5 `(qp, sink)` queries score
//!    cold L2 pages and flip the top-K matching pages from `-128 -> 0` in a sub-ms CPU pass (zero
//!    re-prefill, zero disk I/O, zero SWA-1024 mutation).
//! 4. **Optional `<|message_user|>` spec spotlight (`spec_boost_i8`):**
//!    Signed positive logit boost on user task specification tokens.

use crate::engine::{HD, NH, NKV};

pub const L2_PAGE_TOKS: usize = 64;
const GQA: usize = NH / NKV;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecialTokIds {
    pub think: u32,
    pub end_msg: u32,
    pub text: u32,
    pub tool: u32,
    pub user: u32,
}

impl Default for SpecialTokIds {
    fn default() -> Self {
        Self {
            think: u32::MAX,
            end_msg: u32::MAX,
            text: u32::MAX,
            tool: u32::MAX,
            user: u32::MAX,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NopeL2Cfg {
    pub think_floor_i8: i8,
    pub think_tau_toks: usize,
    pub tool_hot_toks: usize,
    pub tool_min_hot_spans: usize,
    pub tool_l2_bias_i8: i8,
    pub spec_boost_i8: i8,
    pub l2_recall_budget_toks: usize,
    pub l2_recall_min_share: f32,
}

impl Default for NopeL2Cfg {
    fn default() -> Self {
        Self::off()
    }
}

impl NopeL2Cfg {
    pub const fn off() -> Self {
        Self {
            think_floor_i8: 0,
            think_tau_toks: 0,
            tool_hot_toks: 0,
            tool_min_hot_spans: 4,
            tool_l2_bias_i8: -128,
            spec_boost_i8: 0,
            l2_recall_budget_toks: 0,
            l2_recall_min_share: 0.005,
        }
    }

    /// Audited production defaults: floored token-mass `<think>` decay (`-1.50` floor, `tau=4096`),
    /// `128K` L1 tool working set with `-32.0` (`-INFINITY` / `simd_all` K+V skip) cold L2 eviction,
    /// `+2.0` `<|message_user|>` spec spotlight, and `2048`-tok MoLA Pass-0 L5 cold-tool recall.
    pub const fn default_enabled() -> Self {
        Self {
            think_floor_i8: 6,
            think_tau_toks: 4096,
            tool_hot_toks: 131_072,
            tool_min_hot_spans: 4,
            tool_l2_bias_i8: -128,
            spec_boost_i8: 8,
            l2_recall_budget_toks: 2048,
            l2_recall_min_share: 0.005,
        }
    }

    pub fn from_env() -> Self {
        if matches!(std::env::var("INK_NOPE_L2").as_deref(), Ok("0" | "false" | "off" | "OFF")) {
            return Self::off();
        }
        let d = Self::default_enabled();
        let parse_ql = |name: &str, default: i8| -> i8 {
            std::env::var(name)
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .map(|v| (v * 4.0).round().clamp(-128.0, 127.0) as i8)
                .unwrap_or(default)
        };
        let think_floor_i8 = std::env::var("INK_NOPE_THINK_DECAY")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .map(|v| (v.abs() * 4.0).round().clamp(0.0, 127.0) as i8)
            .unwrap_or(d.think_floor_i8);
        let think_tau_toks = std::env::var("INK_NOPE_THINK_TAU_TOKS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(d.think_tau_toks);
        let tool_hot_toks = std::env::var("INK_NOPE_TOOL_HOT_TOKS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(d.tool_hot_toks);
        let tool_min_hot_spans = std::env::var("INK_NOPE_TOOL_MIN_HOT_SPANS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(d.tool_min_hot_spans);
        let tool_l2_bias_i8 = parse_ql("INK_NOPE_TOOL_L2_BIAS", d.tool_l2_bias_i8);
        let spec_boost_i8 = parse_ql("INK_NOPE_SPEC_BOOST", d.spec_boost_i8);
        let l2_recall_budget_toks = std::env::var("INK_NOPE_L2_RECALL_TOKS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(d.l2_recall_budget_toks);
        let l2_recall_min_share = std::env::var("INK_NOPE_L2_RECALL_MIN_SHARE")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(d.l2_recall_min_share);
        let cfg = Self {
            think_floor_i8,
            think_tau_toks,
            tool_hot_toks,
            tool_min_hot_spans,
            tool_l2_bias_i8,
            spec_boost_i8,
            l2_recall_budget_toks,
            l2_recall_min_share,
        };
        cfg.log_banner();
        cfg
    }

    pub fn log_banner(&self) {
        if self.think_tau_toks > 0 {
            let floor_logits = (self.think_floor_i8.max(0) as f32) * 0.25;
            let eff_toks = (self.think_tau_toks as f32) * (-floor_logits).exp();
            eprintln!(
                "[inkling] NoPE L1/L2 <think> decay: floor=-{:.2} logits, tau={} tok (integral={:.0} eff tok, grace=1024)",
                floor_logits, self.think_tau_toks, eff_toks
            );
        }
        if self.tool_hot_toks > 0 && self.tool_l2_bias_i8 != 0 {
            eprintln!(
                "[inkling] NoPE L1->L2 tool eviction: hot={} tok (min_spans={}), cold={:.2} logits, MoLA-L5 recall={} tok",
                self.tool_hot_toks,
                self.tool_min_hot_spans,
                self.tool_l2_bias_i8 as f32 * 0.25,
                self.l2_recall_budget_toks
            );
        }
        if self.spec_boost_i8 != 0 {
            eprintln!(
                "[inkling] NoPE <message_user> spec spotlight: {:+.2} logits",
                self.spec_boost_i8 as f32 * 0.25
            );
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.think_tau_toks > 0
            || (self.tool_hot_toks > 0 && self.tool_l2_bias_i8 != 0)
            || self.spec_boost_i8 != 0
    }

    #[inline]
    pub fn tool_l2_active(&self) -> bool {
        self.tool_hot_toks > 0 && self.tool_l2_bias_i8 != 0
    }

    #[inline]
    pub fn l2_recall_active(&self) -> bool {
        self.tool_l2_active() && self.l2_recall_budget_toks > 0
    }
}

/// Compact MoLA-style Pass-0 L5 page index entry for one 64-token cold L2 tool page:
/// mean-pooled K + max-norm K per KV head (`2 * NKV * HD` f32s = 8 KiB/page).
#[derive(Clone)]
pub struct ColdPageRep {
    pub start: usize,
    pub end: usize,
    pub mean_k: Vec<f32>,
    pub peak_k: Vec<f32>,
}

#[derive(Clone)]
pub struct NopeL2State {
    pub cfg: NopeL2Cfg,
    pub ids: SpecialTokIds,
    pub think_spans: Vec<(usize, usize)>,
    pub tool_spans: Vec<(usize, usize)>,
    pub recalled_ranges: Vec<(usize, usize)>,
    pub page_index: Vec<ColdPageRep>,
    pub open_think: usize,
    pub open_tool: usize,
    pub open_user: usize,
    pub synced_end: usize,
}

impl NopeL2State {
    pub fn new(cfg: NopeL2Cfg, ids: SpecialTokIds) -> Self {
        Self {
            cfg,
            ids,
            think_spans: Vec::new(),
            tool_spans: Vec::new(),
            recalled_ranges: Vec::new(),
            page_index: Vec::new(),
            open_think: usize::MAX,
            open_tool: usize::MAX,
            open_user: usize::MAX,
            synced_end: 0,
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.cfg.is_active()
    }

    pub fn reset(&mut self, nb: &mut [i8]) {
        nb.fill(0);
        self.think_spans.clear();
        self.tool_spans.clear();
        self.recalled_ranges.clear();
        self.page_index.clear();
        self.open_think = usize::MAX;
        self.open_tool = usize::MAX;
        self.open_user = usize::MAX;
        self.synced_end = 0;
    }

    /// Number of newest completed tool spans that remain hot in L1 (`0.0`).
    /// Always protects at least `tool_min_hot_spans` (preventing parallel tool batches in the
    /// current turn from evicting each other) AND all spans starting within `tool_hot_toks`.
    pub fn hot_tool_span_count(&self) -> usize {
        if !self.cfg.tool_l2_active() {
            return self.tool_spans.len();
        }
        let mut after = 0usize;
        let mut hot = 0usize;
        for &(s, e) in self.tool_spans.iter().rev() {
            if hot < self.cfg.tool_min_hot_spans || after < self.cfg.tool_hot_toks {
                hot += 1;
                after = after.saturating_add(e.saturating_sub(s));
            } else {
                break;
            }
        }
        hot
    }

    /// Slice of completed `tool_spans` currently evicted to cold L2.
    pub fn cold_tool_spans(&self) -> &[(usize, usize)] {
        let hot = self.hot_tool_span_count();
        let n_cold = self.tool_spans.len().saturating_sub(hot);
        &self.tool_spans[..n_cold]
    }

    fn repaint_think_spans(&self, nb: &mut [i8]) {
        if self.cfg.think_tau_toks == 0 {
            return;
        }
        let tau = self.cfg.think_tau_toks;
        let floor_ql = (self.cfg.think_floor_i8 as i32).max(0) as usize;
        let sat_toks = tau.saturating_mul(128usize.saturating_sub(floor_ql).div_ceil(4));
        let mut after = 0usize;
        for &(s, e) in self.think_spans.iter().rev() {
            let len = e.saturating_sub(s);
            if after >= sat_toks {
                if len > 0 && nb[s] == -128 && nb[e - 1] == -128 {
                    break;
                }
                nb[s..e].fill(-128);
            } else {
                for q in s..e {
                    let dist = after + (e - 1 - q);
                    let ql = (floor_ql + dist.saturating_mul(4) / tau).min(128) as i32;
                    nb[q] = -ql as i8;
                }
            }
            after = after.saturating_add(len);
        }
    }

    fn repaint_tool_spans(&mut self, nb: &mut [i8]) {
        if !self.cfg.tool_l2_active() {
            return;
        }
        // Clear any temporary L2 recall overlays before repainting base hot/cold L2 state.
        let cold_val = self.cfg.tool_l2_bias_i8;
        for (rs, re) in self.recalled_ranges.drain(..) {
            if rs < re && re <= nb.len() {
                nb[rs..re].fill(cold_val);
            }
        }
        let hot_cnt = self.hot_tool_span_count();
        let n_cold = self.tool_spans.len().saturating_sub(hot_cnt);
        for &(s, e) in self.tool_spans[n_cold..].iter() {
            nb[s..e].fill(0);
        }
        for &(s, e) in self.tool_spans[..n_cold].iter().rev() {
            let len = e.saturating_sub(s);
            if len > 0 && nb[s] == cold_val && nb[e - 1] == cold_val {
                break;
            }
            nb[s..e].fill(cold_val);
        }
    }

    /// Replace active L2 recall selection with `ranges` (used by `Inkling::restore` to recover exact snapshot bias).
    pub fn restore_recalled_ranges(&mut self, nb: &mut [i8], ranges: &[(usize, usize)]) {
        if !self.cfg.tool_l2_active() {
            return;
        }
        let cold_val = self.cfg.tool_l2_bias_i8;
        for (rs, re) in self.recalled_ranges.drain(..) {
            if rs < re && re <= nb.len() {
                nb[rs..re].fill(cold_val);
            }
        }
        let max_cold_end = self.cold_tool_spans().last().map_or(0, |&(_, e)| e);
        for &(rs, re) in ranges {
            if rs < re && re <= max_cold_end && re <= nb.len() {
                nb[rs..re].fill(0);
                self.recalled_ranges.push((rs, re));
            }
        }
    }

    pub fn truncate(&mut self, toks: &[i32], nb: &mut [i8], pos: usize) {
        if !self.is_active() || self.ids.think == u32::MAX {
            return;
        }
        // Preserve active L2 recall selection on exact-position forks (`pos == synced_end`)
        // or rewinds that keep recalled cold pages intact; drop only ranges outside cold spans.
        let saved_recall = self.recalled_ranges.clone();
        if self.cfg.think_tau_toks > 0 {
            while self.think_spans.last().is_some_and(|&(_, e)| e >= pos) {
                self.think_spans.pop();
            }
            self.repaint_think_spans(nb);
        }
        if self.cfg.tool_l2_active() {
            while self.tool_spans.last().is_some_and(|&(_, e)| e >= pos) {
                self.tool_spans.pop();
            }
            let max_tool_end = self.tool_spans.last().map_or(0, |&(_, e)| e);
            self.page_index.retain(|p| p.end <= max_tool_end);
            self.repaint_tool_spans(nb);
            let max_cold_end = self.cold_tool_spans().last().map_or(0, |&(_, e)| e);
            for (rs, re) in saved_recall {
                if rs < re && re <= max_cold_end && re <= nb.len() {
                    nb[rs..re].fill(0);
                    self.recalled_ranges.push((rs, re));
                }
            }
        }
        if pos < nb.len() {
            nb[pos..].fill(0);
        }
        let mut os = usize::MAX;
        let mut ot = usize::MAX;
        let mut ou = usize::MAX;
        let mut k = pos;
        let mut hit_text = false;
        while k > 0 {
            k -= 1;
            let tk = toks[k] as u32;
            if tk == self.ids.end_msg {
                break;
            }
            if tk == self.ids.text {
                hit_text = true;
                continue;
            }
            if tk == self.ids.think && !hit_text {
                os = k;
                break;
            }
            if tk == self.ids.tool && self.ids.tool != u32::MAX {
                ot = k;
                break;
            }
            if tk == self.ids.user && self.ids.user != u32::MAX {
                ou = k;
                break;
            }
        }
        if os != usize::MAX {
            nb[os..pos].fill(0);
        }
        if ot != usize::MAX {
            nb[ot..pos].fill(0);
        }
        self.open_think = os;
        self.open_tool = ot;
        self.open_user = ou;
        self.synced_end = pos;
    }

    pub fn sync_range(&mut self, toks: &[i32], nb: &mut [i8], start: usize, len: usize) {
        if !self.is_active() || len == 0 || self.ids.think == u32::MAX {
            return;
        }
        if start == 0 || start < self.synced_end {
            self.truncate(toks, nb, start);
        }
        let mut os = self.open_think;
        let mut ot = self.open_tool;
        let mut ou = self.open_user;
        let mut think_dirty = false;
        let mut tool_dirty = false;
        for p in start..start + len {
            let t = toks[p] as u32;
            if t == self.ids.think {
                os = p;
                nb[p] = 0;
            } else if t == self.ids.tool && self.ids.tool != u32::MAX {
                ot = p;
                nb[p] = 0;
            } else if t == self.ids.user && self.ids.user != u32::MAX {
                ou = p;
                nb[p] = self.cfg.spec_boost_i8;
            } else if t == self.ids.text {
                if os != usize::MAX {
                    if self.cfg.think_tau_toks > 0 {
                        self.think_spans.push((os, p));
                        think_dirty = true;
                    }
                    os = usize::MAX;
                }
                nb[p] = if ou != usize::MAX { self.cfg.spec_boost_i8 } else { 0 };
            } else if t == self.ids.end_msg {
                if os != usize::MAX {
                    if self.cfg.think_tau_toks > 0 {
                        self.think_spans.push((os, p));
                        think_dirty = true;
                    }
                    os = usize::MAX;
                }
                if ot != usize::MAX {
                    if self.cfg.tool_l2_active() {
                        self.tool_spans.push((ot, p));
                        tool_dirty = true;
                    }
                    ot = usize::MAX;
                }
                if ou != usize::MAX {
                    ou = usize::MAX;
                }
                nb[p] = 0;
            } else {
                nb[p] = if ou != usize::MAX { self.cfg.spec_boost_i8 } else { 0 };
            }
        }
        self.open_think = os;
        self.open_tool = ot;
        self.open_user = ou;
        self.synced_end = start + len;
        if think_dirty {
            self.repaint_think_spans(nb);
        }
        if tool_dirty {
            self.repaint_tool_spans(nb);
        }
    }

    /// Incrementally index newly-cold 64-token L2 tool pages from full-attention slot-0 FP16 K
    /// (`k_slot0_fp16` layout: `[NKV][full_cap][HD]`), then score against captured slot-0 L5
    /// `(q_fp16: [nq, NH, HD], sinks: [nq, NH])` and unmask the top-K cold L2 pages (`-128 -> 0`)
    /// up to `cfg.l2_recall_budget_toks`. Returns `(pages_recalled, tokens_recalled)`.
    pub fn recall_cold_tools_fp16(
        &mut self,
        nb: &mut [i8],
        k_slot0_fp16: &[u16],
        full_cap: usize,
        q_fp16: &[u16],
        sinks: &[f32],
        nq: usize,
    ) -> (usize, usize) {
        if !self.cfg.l2_recall_active() || nq == 0 {
            return (0, 0);
        }
        let cold_val = self.cfg.tool_l2_bias_i8;
        // Restore prior recalled ranges to cold L2 first.
        for (rs, re) in self.recalled_ranges.drain(..) {
            if rs < re && re <= nb.len() {
                nb[rs..re].fill(cold_val);
            }
        }
        let cold_spans: Vec<(usize, usize)> = self.cold_tool_spans().to_vec();
        if cold_spans.is_empty() {
            return (0, 0);
        }
        // Incrementally index any cold tool span past `indexed_end`.
        let indexed_end = self.page_index.last().map_or(0, |p| p.end);
        for &(s, e) in &cold_spans {
            if e <= indexed_end {
                continue;
            }
            let mut p0 = s.max(indexed_end);
            while p0 < e {
                let p1 = (p0 + L2_PAGE_TOKS).min(e);
                let cnt = p1 - p0;
                if cnt >= 8 && p1 <= full_cap {
                    let mut mean_k = vec![0.0f32; NKV * HD];
                    let mut peak_k = vec![0.0f32; NKV * HD];
                    let inv_cnt = 1.0f32 / (cnt as f32);
                    for g in 0..NKV {
                        let mut best_norm = -1.0f32;
                        let mut best_pos = p0;
                        let g_base = g * full_cap * HD;
                        for pos in p0..p1 {
                            let row = &k_slot0_fp16[g_base + pos * HD..g_base + (pos + 1) * HD];
                            let mut norm2 = 0.0f32;
                            for d in 0..HD {
                                let v = f16_to_f32(row[d]);
                                mean_k[g * HD + d] += v;
                                norm2 += v * v;
                            }
                            if norm2 > best_norm {
                                best_norm = norm2;
                                best_pos = pos;
                            }
                        }
                        for d in 0..HD {
                            mean_k[g * HD + d] *= inv_cnt;
                        }
                        let prow = &k_slot0_fp16[g_base + best_pos * HD..g_base + (best_pos + 1) * HD];
                        for d in 0..HD {
                            peak_k[g * HD + d] = f16_to_f32(prow[d]);
                        }
                    }
                    self.page_index.push(ColdPageRep { start: p0, end: p1, mean_k, peak_k });
                }
                p0 = p1;
            }
        }
        let max_cold_end = cold_spans.last().map_or(0, |&(_, e)| e);
        let active_pages: Vec<usize> = self
            .page_index
            .iter()
            .enumerate()
            .filter(|(_, p)| p.end <= max_cold_end)
            .map(|(i, _)| i)
            .collect();
        if active_pages.is_empty() {
            return (0, 0);
        }

        // Convert up to 8 evenly-spaced queries from `q_fp16` into f32 once (inclusive of newest query `nq - 1`).
        let q_indices: Vec<usize> = if nq <= 8 {
            (0..nq).collect()
        } else {
            (0..8).map(|i| i * (nq - 1) / 7).collect()
        };
        let mut q_f32 = vec![0.0f32; q_indices.len() * NH * HD];
        for (qi_out, &qi) in q_indices.iter().enumerate() {
            let src = &q_fp16[qi * NH * HD..(qi + 1) * NH * HD];
            let dst = &mut q_f32[qi_out * NH * HD..(qi_out + 1) * NH * HD];
            for i in 0..NH * HD {
                dst[i] = f16_to_f32(src[i]);
            }
        }

        // Score each cold page using exact GQA dot product against both mean_k and peak_k,
        // normalized by softmax against the query's zero-logit attention sink (same geometry as bank.rs).
        let np = active_pages.len();
        let mut page_scores = vec![0.0f32; np];
        let mut logits = vec![0.0f32; np];
        for (qi_out, &qi) in q_indices.iter().enumerate() {
            for h in 0..NH {
                let g = h / GQA;
                let qv = &q_f32[(qi_out * NH + h) * HD..(qi_out * NH + h + 1) * HD];
                let sink = sinks[qi * NH + h];
                let mut mx = 0.0f32; // sink sits at relative logit 0.0
                for (pi, &idx) in active_pages.iter().enumerate() {
                    let rep = &self.page_index[idx];
                    let dm = dot128(qv, &rep.mean_k[g * HD..(g + 1) * HD]);
                    let dp = dot128(qv, &rep.peak_k[g * HD..(g + 1) * HD]);
                    let sc = dm.max(dp) - sink;
                    logits[pi] = sc;
                    if sc > mx {
                        mx = sc;
                    }
                }
                let mut denom = (-mx).exp();
                for &sc in &logits {
                    denom += (sc - mx).exp();
                }
                let inv_d = 1.0f32 / denom.max(1e-30);
                for pi in 0..np {
                    page_scores[pi] += (logits[pi] - mx).exp() * inv_d;
                }
            }
        }
        let norm_q = (q_indices.len() * NH) as f32;
        let mut ranked: Vec<(f32, usize)> = page_scores
            .iter()
            .enumerate()
            .map(|(pi, &s)| (s / norm_q, active_pages[pi]))
            .filter(|&(share, _)| share >= self.cfg.l2_recall_min_share)
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut used_toks = 0usize;
        let mut picked = Vec::new();
        for (_, idx) in ranked {
            let p = &self.page_index[idx];
            let len = p.end - p.start;
            if used_toks + len > self.cfg.l2_recall_budget_toks {
                if picked.is_empty() {
                    let end = p.start + self.cfg.l2_recall_budget_toks.min(len);
                    picked.push((p.start, end));
                    used_toks += end - p.start;
                }
                break;
            }
            picked.push((p.start, p.end));
            used_toks += len;
        }
        for &(rs, re) in &picked {
            if rs < re && re <= nb.len() {
                nb[rs..re].fill(0);
            }
        }
        let n_pages = picked.len();
        self.recalled_ranges = picked;
        (n_pages, used_toks)
    }
}

#[inline]
fn dot128(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..HD {
        s += a[i] * b[i];
    }
    s
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    let fbits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 127u32 - 14;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            sign | (e << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(fbits)
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDS: SpecialTokIds = SpecialTokIds {
        think: 100,
        text: 101,
        end_msg: 102,
        tool: 103,
        user: 104,
    };

    #[test]
    fn floored_tau_chunked_and_exact_delimiter_rewind() {
        let cfg = NopeL2Cfg { think_floor_i8: 6, think_tau_toks: 2, ..Default::default() };
        let mut st = NopeL2State::new(cfg, IDS);
        let mut toks = vec![0i32; 512];
        let mut nb = vec![0i8; 512];
        let mut stream: Vec<u32> = Vec::new();
        for turn in 0..25u32 {
            stream.extend_from_slice(&[1, 2, IDS.think, 10 + turn, 20 + turn, IDS.text, 30 + turn, IDS.end_msg]);
        }
        stream.extend_from_slice(&[1, IDS.think, 99, 98]);
        let mut pos = 0usize;
        while pos < stream.len() {
            let ch = (stream.len() - pos).min(7);
            for i in 0..ch {
                toks[pos + i] = stream[pos + i] as i32;
            }
            st.sync_range(&toks, &mut nb, pos, ch);
            pos += ch;
        }
        assert_eq!(st.think_spans.len(), 25);
        assert_eq!(st.open_think, 25 * 8 + 1);
        for p in st.open_think..stream.len() {
            assert_eq!(nb[p], 0);
        }
        assert_eq!(nb[2], -128);

        let rewind_pos = 4 * 8 + 4;
        st.truncate(&toks, &mut nb, rewind_pos);
        assert_eq!(st.think_spans.len(), 4);
        assert_eq!(st.open_think, 4 * 8 + 2);
        assert!(nb[2] < -6 && nb[2] > -128);
        assert_eq!(nb[32 + 2], 0);

        toks[rewind_pos] = 77;
        toks[rewind_pos + 1] = IDS.text as i32;
        st.sync_range(&toks, &mut nb, rewind_pos, 2);
        assert_eq!(st.think_spans.len(), 5);
        assert_eq!(nb[32 + 4], -6);

        let exact_close = rewind_pos + 1;
        st.truncate(&toks, &mut nb, exact_close);
        assert_eq!(st.think_spans.len(), 4);
        st.sync_range(&toks, &mut nb, exact_close, 1);
        assert_eq!(st.think_spans.len(), 5);

        let def = NopeL2Cfg::default_enabled();
        assert!(def.is_active() && def.tool_l2_active() && def.l2_recall_active());
        assert_eq!((def.think_floor_i8, def.think_tau_toks, def.tool_hot_toks, def.spec_boost_i8, def.l2_recall_budget_toks), (6, 4096, 131_072, 8, 2048));
    }

    #[test]
    fn floored_token_mass_decay_and_parallel_tool_l2_protection() {
        let cfg = NopeL2Cfg {
            think_floor_i8: 6,
            think_tau_toks: 200,
            tool_hot_toks: 12,
            tool_min_hot_spans: 3,
            tool_l2_bias_i8: -128,
            spec_boost_i8: 8,
            ..Default::default()
        };
        let mut st = NopeL2State::new(cfg, IDS);
        let mut toks = vec![0i32; 2048];
        let mut nb = vec![0i8; 2048];

        // User spec [0..5) + 4 parallel tool results of 10 tokens each.
        let mut stream = vec![IDS.user, IDS.text, 1, 2, IDS.end_msg];
        for _ in 0..4 {
            stream.extend_from_slice(&[IDS.tool, 50, IDS.text, 60, 61, 62, 63, 64, 65, IDS.end_msg]);
        }
        for (i, &v) in stream.iter().enumerate() {
            toks[i] = v as i32;
        }
        st.sync_range(&toks, &mut nb, 0, stream.len());
        assert_eq!(nb[0], 8);
        assert_eq!(nb[2], 8);
        assert_eq!(nb[4], 0);
        // Min hot spans = 3 protects Tool 2, Tool 3, Tool 4 even though 3*9 = 27 > tool_hot_toks (12)!
        assert_eq!(nb[5], -128, "Tool 1 (4th from end) must be evicted to cold L2");
        assert_eq!(nb[15], 0, "Tool 2 protected by tool_min_hot_spans=3");
        assert_eq!(nb[25], 0, "Tool 3 protected by tool_min_hot_spans=3");
        assert_eq!(nb[35], 0, "Tool 4 protected by tool_min_hot_spans=3");
        assert_eq!(st.cold_tool_spans(), &[(5, 14)]);

        // Rewind before Tool 4 -> Tool 1 returns to hot L1!
        st.truncate(&toks, &mut nb, 35);
        assert_eq!(nb[5], 0);
        assert!(st.cold_tool_spans().is_empty());
    }

    #[test]
    fn mola_l5_recall_unmasks_matching_cold_tool_page_only() {
        let cfg = NopeL2Cfg {
            tool_hot_toks: 16,
            tool_min_hot_spans: 1,
            tool_l2_bias_i8: -128,
            l2_recall_budget_toks: 64,
            l2_recall_min_share: 0.1,
            ..Default::default()
        };
        let mut st = NopeL2State::new(cfg, IDS);
        let mut toks = vec![0i32; 512];
        let mut nb = vec![0i8; 512];
        // Build 3 tool spans of 64 body tokens each (Tool 0 & Tool 1 cold, Tool 2 hot).
        let mut stream = Vec::new();
        for _ in 0..3 {
            stream.push(IDS.tool);
            stream.extend(std::iter::repeat(7u32).take(63));
            stream.push(IDS.end_msg);
        }
        for (i, &v) in stream.iter().enumerate() {
            toks[i] = v as i32;
        }
        st.sync_range(&toks, &mut nb, 0, stream.len());
        assert_eq!(st.cold_tool_spans().len(), 2);
        assert_eq!(nb[0], -128);
        assert_eq!(nb[65], -128);
        assert_eq!(nb[130], 0);

        // Synthetic slot-0 FP16 K: Tool 1 aligns strongly with query (dim 0 = +2.0), Tool 0 orthogonal (dim 1 = +2.0).
        let cap = 256usize;
        let mut k_fp16 = vec![0u16; NKV * cap * HD];
        let two_f16: u16 = 0x4000; // 2.0 in IEEE fp16
        for g in 0..NKV {
            for pos in 0..64 {
                k_fp16[(g * cap + pos) * HD + 1] = two_f16;
            }
            for pos in 65..129 {
                k_fp16[(g * cap + pos) * HD + 0] = two_f16;
            }
        }
        let mut q_fp16 = vec![0u16; NH * HD];
        for h in 0..NH {
            q_fp16[h * HD + 0] = two_f16; // query dot Tool1 = +4.0, dot Tool0 = 0.0
        }
        let sinks = vec![0.0f32; NH];
        let (pages, recalled_toks) = st.recall_cold_tools_fp16(&mut nb, &k_fp16, cap, &q_fp16, &sinks, 1);
        assert_eq!(pages, 1);
        assert_eq!(recalled_toks, 64);
        assert_eq!(nb[0], -128, "orthogonal cold Tool 0 must stay in cold L2");
        assert_eq!(nb[65], 0, "matching cold Tool 1 must be unmasked to 0");

        // Exact-position fork truncate must preserve active L2 recall selection.
        st.truncate(&toks, &mut nb, stream.len());
        assert_eq!(nb[65], 0, "exact-position fork must preserve recalled Tool 1");
        assert_eq!(st.recalled_ranges, vec![(65, 129)]);

        // Inclusive endpoint query sampling: 16 queries where ONLY the newest (index 15) aligns with Tool 0!
        let mut q16 = vec![0u16; 16 * NH * HD];
        for h in 0..NH {
            q16[(15 * NH + h) * HD + 1] = two_f16; // newest query aligns with Tool 0 (dim 1)
        }
        let sinks16 = vec![0.0f32; 16 * NH];
        let (p16, t16) = st.recall_cold_tools_fp16(&mut nb, &k_fp16, cap, &q16, &sinks16, 16);
        assert_eq!((p16, t16), (1, 64));
        assert_eq!(nb[0], 0, "newest query (idx 15) must unmask Tool 0");
        assert_eq!(nb[65], -128, "prior recalled Tool 1 must return to cold L2");
    }
}
