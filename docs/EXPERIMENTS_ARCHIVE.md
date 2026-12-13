# Historical Experiments Archive (Wins, Failures & Refutations)

**Purpose:** Permanent, repo-tracked, blog-worthy engineering reference covering **every major experiment from Day 1 (2026-11-28) through 2026-12-11** — both what shipped and what flopped — completely independent of `memory.db` crystals. Every entry follows the mandatory 5-field **Science Template** (`Hypothesis`, `Eval`, `Result`, `Root Cause`, `Status`) and cross-references [`/Users/tima/dj.kz`](file:///Users/tima/dj.kz) (`29` posts as of 2026-12-11) so nothing is ever lost or forgotten.

> **Status Legend:** `MERGED` (live on trunk) · `DISCARDED` (falsified/refuted — do not retry) · `SUPERSEDED` (worked at the time, cleanly replaced) · `ACTIVE_UNWIRED` (proved win sitting unintegrated — see `keep_or_drop_schedule.md`) · `IN_PROGRESS` (active/held for next iteration).

---

## Master Index (34 Experiments)

| ID | Date | Experiment | Status | Blog Status (`dj.kz`) |
|---|---|---|---|---|
| **E-01** | Nov 28–29 | WHT-KV4 `.ikv` Cartridges, 2-Hop Ontology Zoom-In & `<1 ms` Backtick Rewind | `SUPERSEDED` (by `.zrk` + `onto-oracle`) | Blogged (`ontology-context-compiler-lsp-recovery.mdx`) |
| **E-02** | Nov 29 | Identifier-Span Logit Margin Uncertainty Gate (`0.926` AUROC) | `ACTIVE_UNWIRED` | Blogged (`span-level-uncertainty-gating.mdx`) |
| **E-03** | Nov 30–Dec 1 | LoRA vs `.ikv` Cartridge vs Tool Split + `<0.1 ms` `AdapterPool` | `MERGED` | Blogged (`lora-vs-ikv-cartridge-vs-tools.mdx`, `adapter-pool-macro-moe-swapping.mdx`) |
| **E-04** | Nov 30–Dec 1 | 3-Level Pyramid Memory, Neocortex Dreaming & Postgres `pgvector` | `MERGED` (SQLite+PG; `:8787` retired) | Blogged (`zero-prefill-ikv-engram-memory.mdx`) |
| **E-05** | Nov 29 | Naive 4th-Loop Pass Without Warm-Start (`9/10 → 0–1/10`) | `DISCARDED` (solved by `ws5p`) | Blogged (`what-is-a-looped-nope-transformer.mdx`) |
| **E-06** | Dec 1–2 | Floodgates Token-Level `1L → 4L` Speculation (`0.78×` MoE Fan-Out Wall) | `DISCARDED` | Blogged (`metal4-dspark-floodgates-moe-wall.mdx`) |
| **E-07** | Dec 1–2 | Per-Token `emargin` Early-Exit Depth Switching (Shallow-KV Poisoning) | `DISCARDED` | Blogged (`four-loop-loopcd-sweet-spot.mdx`) |
| **E-08** | Dec 1–3 | `4L + ws5p + DSpark + LoopCD(0.25) + L17-Coda` + Mid-CoT `python_exec` (`30/30` AIME25, `79%` GPQA) | `MERGED` | Blogged (`four-loop-loopcd-sweet-spot.mdx`, `mid-cot-python-exec-aime-100.mdx`, `pr11-system-card-vs-frontier.mdx`) |
| **E-09** | Dec 2–4 | `$1` KL-GRPO (`r3_s020.ilora`) & Multi-File SWE De-Overfit (`EMPTY_PATCH`) | `DISCARDED` (for SWE) | Blogged (`one-dollar-kl-grpo-looped-moe.mdx`, `pelican-benchmark-melted-blob-to-teal-bike.mdx`, `cold-sheriff-mechanical-oracle-base4l.mdx`) |
| **E-10** | Dec 3 | Layer-17 Inter-Pass Heartbeat (`4L ↔ 3L`), Basin-Lock & Zero-RoPE Whiteboard (`84.59%` LB) | `MERGED` (`+l17_ctrl`) | Blogged (`layer17-heartbeat-coda-steering.mdx`, `layer17-basin-lock-zero-rope-whiteboard.mdx`) |
| **E-11** | Dec 3 | 1-File-Per-Session KV Resets (`15/15` `mvcc`, `3–5×` Speedup) | `MERGED` (evolved into `FORK_SESSION`) | Blogged (`one-file-per-session-kv-resets.mdx`) |
| **E-12** | Dec 4 | `Q8_HYBRID` Precision-as-Speed (`-51.5%` Tokens vs Q4_K_M) | `MERGED` | Blogged (`q8-hybrid-precision-as-speed.mdx`) |
| **E-13** | Dec 5 | 8-Arm Speed×Accuracy Ablation (`A_exact_default` vs `sticky`/`mass85`/`dn-q4-wht`) | `MERGED` (`A_exact`) / `DISCARDED` (lossy) | **UNBLOGGED** |
| **E-14** | Dec 4–7 | Wavefront Loops (`0.80×`), Per-Layer ANE Routing (`18–60 ms`), Rigid Pinned-8 Experts (`35.8%` Mass) | `DISCARDED` | Blogged (`flashattention-ane-wavefront-loops.mdx`) |
| **E-15** | Dec 4 | NoPE `CalibSub8x8` Sparse Page Indexer (`+34.1 pp` vs Quest, `0.53%` Sparsity) | `ACTIVE_UNWIRED` (parked `>1M`) | Blogged (`nope-calibsub8x8-engram-5l-burst.mdx`, `in-attention-memory-vs-engrams.mdx`) |
| **E-16** | Dec 5 | Track 2 `1L .zrk` Pack into `4L` Seat + 16-tok `5L` Post-Insert Burst (`4.28×` Wall, `8/8`) | `MERGED` | Blogged (`track2-1l-zrk-pack-into-4l-seat.mdx`) |
| **E-17** | Dec 5 | 7-Skeptic Council Slab, Sheriff v3 LoRA & Live `git-reset` Bisect-Unwind (`aiomonitor 53/53`) | `SUPERSEDED` (LoRA) / `ACTIVE_UNWIRED` (Bisect-Unwind, tag `archive-dec5-bisect-unwind`) | Partially blogged (`sheriff-v3-council-dropout-kv-bus.mdx`); **Bisect-Unwind UNBLOGGED** |
| **E-18** | Dec 6 | Exact `fi0` Attention-Routed KV Bank (`333K @ 0 ctx`), PMI Hub (`1/7→6/7`), Blit `7.8s` vs Host-Copy | `MERGED` | Blogged (`do-we-even-need-long-context.mdx`) |
| **E-19** | Dec 6 | Final-Loop Mixtures `K=2` (`arXiv:2612.04683`, `-0.22 pts`) | `DISCARDED` | **UNBLOGGED** |
| **E-20** | Dec 7 | Span-Level `4L ↔ 5L` Escalation (`26` Pairs: `20/21` Identical, `p=1.00`, `-6.7%` tok/s) | `DISCARDED` | **UNBLOGGED** |
| **E-21** | Dec 7 | `$0` RTX 4080 QLoRA Trainer (`cos=0.9974`) & Lossless DSpark `scale300` (`+3.50%` tok/step) | `MERGED` (`scale300`) | Blogged (`get-started-training-12gb-vram.mdx`, draft `zero-dollar-4080-looped-moe-finetuning.mdx`) |
| **E-22** | Dec 7–8 | KV-Rewrite Iterative Whiteboard (`wb_archivist`: `37.5%→93.8%`) & Mechanical Date-Stamper Refutation | `ACTIVE_UNWIRED` (`wb_archivist`) / `DISCARDED` (stamper) | **UNBLOGGED** |
| **E-23** | Dec 8 | `archivist_v1` Collapse (`0.5/15`), `archivist_v2` STaR (`+12.5 pp`, `7/15` `agy15`), `distill_4to2` | `SUPERSEDED` (deleted standalone LoRAs) | Partial draft (`zero-dollar-4080-looped-moe-finetuning.mdx`); **`v2` STaR UNBLOGGED** |
| **E-24** | Dec 8 | MSA2 Apple Silicon Engine Wins (`ZRK2` Q8 + `F_NOCACHE` `319.4s→3.4s`, Async NVMe Lookahead) | `MERGED` (`b17ab10`–`776a488`) | **UNBLOGGED** |
| **E-25** | Dec 8–10 | 4-Verb Native Rust `onto-oracle` (`v0.2→v0.12.0`), Honesty Lattice, Lean 4 (`3/3, 0 sorry`) & Zero-Green Sheriff | `MERGED` (`exp-lab @ c38f51c`, `inkarus @ cc0e68e`) | `v0.2–v0.11.2` blogged (`we-have-rsi-at-home.mdx`, `four-refuted-kernels-self-calibrating-adaptive-k.mdx`); **`v0.11.9–v0.12.0` + Lean 4 + Zero-Green UNBLOGGED** |
| **E-26** | Dec 8 | Local Base + 4-Verb `onto-oracle` on LongMemEval-S (`17/17 = 100%`) & ARC-AGI-3 (`22/34`, `2/5` WINs) | `VERIFIED` / `ACTIVE_UNWIRED` (in `inkarus`) | `15/17` in `we-have-rsi-at-home.mdx`; **`17/17` + ARC-3 UNBLOGGED** |
| **E-27** | Dec 8–9 | Adversarial Metal RSI Rounds 1–3: 7 Refuted Kernels vs 4 Shipped Winners (`+68.4%` @ 142K, `110 tok/s`) | `MERGED` (4 winners) / `DISCARDED` (7 losers) | Blogged (`we-have-rsi-at-home.mdx`, `four-refuted-kernels-self-calibrating-adaptive-k.mdx`, `separating-speed-from-performance.mdx`) |
| **E-28** | Dec 9 | Factorization Theorem (`N=2` `14/14` on `try=0`) & Clean-8 Verifier Forensics (`wal`/`termenv` DQ) | `VERIFIED` | **UNBLOGGED** |
| **E-29** | Dec 8–9 | `oracle_sheriff_v2.ilora` Masked-`<think>` Audit (`98.3%→1.6%` Bad Tags, Premature EOS in `<think>`) | `DISCARDED` | **UNBLOGGED** |
| **E-30** | Dec 10 | `inkarus` Brain Plugins, First Local DeepSWE Binary PASS (`actionlint 200/200`) & 3-Effort Cross-Test (`0.50` Wins) | `MERGED` (`inkarus @ cc0e68e`) | Architecture in `separating-speed-from-performance.mdx`; **DeepSWE PASS & 3-Effort UNBLOGGED** |
| **E-31** | Dec 10–11 | `oracle_architect_v2.ilora` First Live A/B (`aiomonitor 27.8s` Pass vs `mvcc >13m` OOD `<think>` Spiral) | `IN_PROGRESS` (HOLD for `v3`) | **UNBLOGGED** |
| **E-32** | Dec 11 | Metal `INK_VSKIP_RENORM=1` FP32 Cancellation `NaN → 0xFFFFFFFFu` Spin Fix & Turn-0 Mount Headroom Cliff (`scc 0→300/317`) | `MERGED` (`erisinky @ 34762f4`, `inkarus @ 7b9fd5f`) | **UNBLOGGED** |
| **E-33** | Dec 11 | Metal `buffer(10)` Far-K Clobbering Every `.ilora` Past 2,048 Tokens (`theseus_2L` `151.5 tok/s` Rescue) + 3-Track Cold Astra Audit | `MERGED` (Dense Engine & Track B: `erisinky @ 31e44fe`, `exp-lab @ 54977aa`, `inkarus @ 72e3535`) / `IN_PROGRESS` (sparse `kv256k` & `v3` data) | **UNBLOGGED** |
| **E-34** | Dec 11 | **Theseus-2L** Cold `4L → 2L` Frozen-Prelude + Pass-1 `ctrl_lora` + `pre_l17` Gate (`theseus_2l_v2_cfgD`) & `DSpark-2L` Pilots (`DISCARDED`) | `MERGED` (`theseus_2l_v2_cfgD` + `harvest-dspark --eris`) / `DISCARDED` (both `DSpark-2L` pilots) | **UNBLOGGED** |

---

## Arc 1 — Early Retrieval, Uncertainty & KV-Cartridge Foundations (Nov 28–30)

### E-01 — WHT-KV4 `.ikv` Cartridges, 2-Hop Ontology Zoom-In & `<1 ms` Backtick Rewind (`2026-11-28/29`) — **STATUS: `SUPERSEDED`**
- **Hypothesis:** Pre-packing repo/ontology context into NoPE KV cartridges + running a `<1 ms` mid-stream LSP symbol verifier on backticked identifiers eliminates prefill overhead and catches hallucinated symbols before they poison downstream tokens.
- **Eval:** 20-question dev slice + 77-question blind holdout on `app-builder` (TS 7.1) comparing flat `51.7K` KV vs 2-hop ontology zoom-in + `<1 ms` KV-cursor rewind (`15 µs` `cs` conv-state restore).
- **Result:** Ontology zoom-in hit **`93.3%` vs `88.9%`** at **`1.42×` lower latency** (`42s → 13.5s/q`, `89.5%` blind holdout); live mid-stream backtick verifier caught invalid symbols and flipped red→green in `<1 ms` without recomputing the 20K prefix.
- **Root Cause / Lesson:** NoPE layers make pre-packed KV blocks relocatable across positions without RoPE corruption. Later superseded on `varloop` by `ZRK2` Q8 slabs (`E-24`) and native Rust `onto-oracle` (`E-25`); mid-stream backtick verification remains unwired in `inkarus`.
- **Blog:** [`ontology-context-compiler-lsp-recovery.mdx`](file:///Users/tima/dj.kz/src/content/posts/ontology-context-compiler-lsp-recovery.mdx).

### E-02 — Identifier-Span Logit Margin Uncertainty Gate (`2026-11-29`) — **STATUS: `ACTIVE_UNWIRED`**
- **Hypothesis:** Average prose token entropy fails to detect code hallucinations because English boilerplate is low-entropy; measuring top-1/top-2 logit margin specifically inside backticked identifier spans isolates real symbol uncertainty.
- **Eval:** 77-question `app-builder` calibration + blind holdout measuring AUROC of prose entropy vs backticked identifier-span logit margin (`Engine::logits_top1_margin()`).
- **Result:** Identifier-span margin achieved **`0.926` Cal / `0.888` Control AUROC** (vs **`0.559`** for prose entropy). A frozen combo gate rescued `3/4` Control misses (`71.4% → 92.9%`) and lifted a 100% local 2-tier cascade to **`67/77 (87.0%)` overall / `89.5%` blind holdout**.
- **Root Cause / Lesson:** Hallucinations concentrate at exact entity/symbol tokens, not connecting prose. `logits_top1_margin()` still lives at [`src/engine.rs:5242`](file:///Users/tima/erisinky/src/engine.rs#L5242) but is unwired in `inkling_session.rs` and `inkarus` (scheduled for live `4L` SWE probe in `keep_or_drop_schedule.md` `I1`).
- **Blog:** [`span-level-uncertainty-gating.mdx`](file:///Users/tima/dj.kz/src/content/posts/span-level-uncertainty-gating.mdx).

### E-03 — LoRA vs `.ikv` Cartridge vs Inline Tool Split + `<0.1 ms` `AdapterPool` (`2026-11-30/12-01`) — **STATUS: `MERGED`**
- **Hypothesis:** Separating knowledge by update cadence — tiny `17 MiB` `.ilora` for slow procedural habits, NoPE KV cartridges for live repo/session state, and native tools for exact verification — eliminates the 10K+ prompt tax while enabling sub-millisecond role switches via an in-RAM `AdapterPool`.
- **Eval:** Bit-exact Tinker→`.ilora` Metal parity test (`PersonaHook`) + multi-role hot-swap latency measurement on M5 Max.
- **Result:** Metal `.ilora` parity hit **`0.0004 nats`** difference; in-RAM `AdapterPool` swaps specialist adapters in **`<0.1 ms`** with zero KV rebuild. Live today in [`inkarus/crates/engine-inkling/src/adapters.rs`](file:///Users/tima/inkarus/crates/engine-inkling/src/adapters.rs) and `src/persona.rs`.
- **Root Cause / Lesson:** Never burn fine-tuning capacity memorizing fast-changing repo facts; put habits in weights, state in KV, and exact checks in tools.
- **Blog:** [`lora-vs-ikv-cartridge-vs-tools.mdx`](file:///Users/tima/dj.kz/src/content/posts/lora-vs-ikv-cartridge-vs-tools.mdx), [`adapter-pool-macro-moe-swapping.mdx`](file:///Users/tima/dj.kz/src/content/posts/adapter-pool-macro-moe-swapping.mdx).

### E-04 — 3-Level Pyramid Memory, Neocortex Dreaming & Postgres `pgvector` (`2026-11-30/12-01`) — **STATUS: `MERGED` (SQLite+PG)**
- **Hypothesis:** Storing verbatim episodes alongside non-destructively consolidated Neocortex `dream_crystals` (`status`/`superseded_by`, never `DELETE`) plus `<16 ms` pgvector PreInvocation hooks prevents cross-session rule drift.
- **Eval:** 13-question multi-day recall suite across 7 engines + live hook latency on OrbStack Postgres 18 (`:5499`) and `mem-hook-daemon` (`:8788`).
- **Result:** Conversation-only KV cartridge (`super_conv_hybrid_kv`) hit **`12/13 (92.3%)`**; `dream_consolidate.py` built an `11.2×` tighter slab that rescued zero-keyword meta-synthesis queries where FTS5, HippoRAG-2, and raw pgvector all missed; `:5499` recall runs in **`1.5 ms`**, `:8788` PreInvocation hook in **`~7–16 ms`**.
- **Root Cause / Lesson:** Compression on write loses verbatim numbers; keeping verbatim logs + non-destructive crystals gives both zero-keyword synthesis and exact lookup. Old `:8787` Inkling-2-Mini daemon was later retired in favor of `ink` (`memory-attn`) + SQLite/pgvector.
- **Blog:** [`zero-prefill-ikv-engram-memory.mdx`](file:///Users/tima/dj.kz/src/content/posts/zero-prefill-ikv-engram-memory.mdx).

### E-05 — Naive 4th-Loop Pass Without Warm-Start (`2026-11-29`) — **STATUS: `DISCARDED` (Solved by `ws5p`)**
- **Hypothesis:** Running a 4th recurrent pass on stock 3-loop `Inkling-2-Mini` gives free extra reasoning depth.
- **Eval:** 10-question reasoning/code probe at 3L vs naive 4L.
- **Result:** Accuracy collapsed **`9/10 → 0–1/10`**.
- **Root Cause:** Stock Inkling-2-Mini was never trained for pass 4, so the 4th iteration pushed hidden states off-manifold. Completely solved two days later by `TML-d24-varloop-research` + `ws5p` (warm-start 4L/5L, `E-08`).
- **Blog:** [`what-is-a-looped-nope-transformer.mdx`](file:///Users/tima/dj.kz/src/content/posts/what-is-a-looped-nope-transformer.mdx).

---

## Arc 2 — VarLoop Physics, DSpark, Floodgates & Adaptive Depth (Dec 1–3)

### E-06 — Floodgates Token-Level `1L → 4L` Speculation (`2026-12-01/02`) — **STATUS: `DISCARDED`**
- **Hypothesis:** Using the model's own 1st loop pass (`1L`) as a free draft model and verifying `K` tokens in parallel at `4L` (`Floodgates`) speeds up decode without needing a separate drafter.
- **Eval:** Live M5 Max throughput & MoE expert fan-out profiling (`T=4` verify vs `B=1` baseline) across coding and math prompts.
- **Result:** Measured **`0.78×` (22% slower than `B=1`)**, capping theoretical speedup at `~1.25×` only at unrealistic acceptance rates.
- **Root Cause:** On a 128-expert MoE (Top-8 active), batching `T=4` verify tokens fans out from `8` to `~27–29` unique active experts (`3.69 GB/sweep`, `12.10 GB` miss refill), requiring `p ≈ 83%` acceptance just to break even vs `B=1`. DSpark (lightweight `rank=256` Markov/MTP drafter) crushed Floodgates because its draft cost is near zero. Worktree `experiments/erisinky-floodgates` deleted 2026-12-11.
- **Blog:** [`metal4-dspark-floodgates-moe-wall.mdx`](file:///Users/tima/dj.kz/src/content/posts/metal4-dspark-floodgates-moe-wall.mdx).

### E-07 — Per-Token `emargin` Early-Exit Depth Switching (`2026-12-01/02`) — **STATUS: `DISCARDED`**
- **Hypothesis:** Exiting easy tokens at `1L`/`2L` based on per-token logit margin (`emargin`) saves compute while preserving `4L` reasoning quality.
- **Eval:** AIME 2025 10-problem probe + DSpark `K+1` verify compatibility check.
- **Result:** Accuracy dropped from **`8/10` → `6/10`** and broke DSpark batch verification.
- **Root Cause:** **Shallow-KV poisoning** — tokens exited at `1L`/`2L` write shallow K/V entries into the shared KV cache that later `4L` tokens attend to, degrading downstream reasoning. Also incompatible with `K+1` batch verify where all tokens in a verify block must share one loop depth. Depth routing must operate at **turn/span granularity**, never per token.
- **Blog:** [`four-loop-loopcd-sweet-spot.mdx`](file:///Users/tima/dj.kz/src/content/posts/four-loop-loopcd-sweet-spot.mdx).

### E-08 — `4L + ws5p + DSpark + LoopCD(0.25) + L17-Coda` + Mid-CoT `python_exec` (`2026-12-01/03`) — **STATUS: `MERGED`**
- **Hypothesis:** Fixing the 5 hardcoded `N_SLOT=48`/`pass==2` engine sites so `TML-d24-varloop-research` runs cleanly at `4L` with `ws5p`, DSpark, `LoopCD-Hidden(0.25)`, and the `9 KiB` `L17` signed effort vector — plus inline `python_exec` inside `<think>` — puts an 18 GiB laptop model in frontier territory.
- **Eval:** Official AIME 2025 (30), AIME 2026 (30), MATH-500, LiveCodeBench `lcb_mix30`, and GPQA Diamond (100) on M5 Max.
- **Result:** **AIME 2025 `30/30 (100%)`** (`26/30` no-tool, `30/30` +tool), **MATH-500 `100%`**, **`lcb_mix30` `27/30 (90.0%)`**, **AIME 2026 `27/30 (90.0%)`**, **GPQA Diamond `79/100 (79.0%)`** strict (matching Eris `3L --slow` at `1.45×` faster decode, `~100 tok/s`). Also proved start-high `4L→3L` frontload (`90.2%` HumanEval+) beats `2L` ramp-up (`86.2%`).
- **Root Cause / Lesson:** `4L` is the true quality/speed Pareto knee of the varloop checkpoint; `LoopCD(0.25)` suppresses pass-to-pass echo without hurting calibration. Shipped as canonical default across `erisinky` and `inkarus`.
- **Blog:** [`four-loop-loopcd-sweet-spot.mdx`](file:///Users/tima/dj.kz/src/content/posts/four-loop-loopcd-sweet-spot.mdx), [`mid-cot-python-exec-aime-100.mdx`](file:///Users/tima/dj.kz/src/content/posts/mid-cot-python-exec-aime-100.mdx), [`pr11-system-card-vs-frontier.mdx`](file:///Users/tima/dj.kz/src/content/posts/pr11-system-card-vs-frontier.mdx).

### E-09 — `$1` NativeQuant KL-GRPO (`r3_s020.ilora`) & Multi-File SWE De-Overfit (`2026-12-02/04`) — **STATUS: `DISCARDED` (for SWE)**
- **Hypothesis:** Single-GPU KL-GRPO (`~$1` on L40S) trained on math/code verifiers lifts multi-file SWE without hurting general capabilities.
- **Eval:** Pelican-on-a-bike SVG creativity check + multi-file DeepSWE/TB4 evaluation (`aiomonitor`, `mvcc`) comparing `r3_s020.ilora` + `+dyn_think` vs pure Base `4L`.
- **Result:** Creativity survived (pelican improved from blob to crisp teal bike), **but on multi-file SWE `r3_s020.ilora` emitted `EMPTY_PATCH` dumps** and `+dyn_think` (`extend_scale=-2.0`) suppressed tool calls into a `22.4K`-token monologue on `aiomonitor`. Switching back to pure Base `4L` + contract-only `+coda:5.0` immediately restored tool use and edits.
- **Root Cause:** Single-file math/code RL overfit the model toward monolithic single-turn answers instead of multi-turn tool-using edits, and negative `extend_scale` actively penalized closing `<think>` to call tools. Established our standing rule: never attach single-file RL adapters to multi-file builders, and never pass bare `+dyn_think` (`extend=-2.0`) on SWE.
- **Blog:** [`one-dollar-kl-grpo-looped-moe.mdx`](file:///Users/tima/dj.kz/src/content/posts/one-dollar-kl-grpo-looped-moe.mdx), [`pelican-benchmark-melted-blob-to-teal-bike.mdx`](file:///Users/tima/dj.kz/src/content/posts/pelican-benchmark-melted-blob-to-teal-bike.mdx), [`cold-sheriff-mechanical-oracle-base4l.mdx`](file:///Users/tima/dj.kz/src/content/posts/cold-sheriff-mechanical-oracle-base4l.mdx).

### E-10 — Layer-17 Inter-Pass Heartbeat (`4L ↔ 3L`), Basin-Lock & Zero-RoPE Whiteboard (`2026-12-03`) — **STATUS: `MERGED` (`+l17_ctrl`)**
- **Hypothesis:** Monitoring Layer-17 inter-pass state drift (`+l17_ctrl`) lets the engine drop settled spans from `4L` to `3L` for free speed and detect reasoning death-spirals ("Basin-Lock") to trigger `<1 ms` Zero-RoPE KV rewind into a compact executable whiteboard.
- **Eval:** LiveBench coding suite (`lb_069` 31.9K spiral + 12-problem controlled A/B + full LiveBench coding run).
- **Result:** Rescued `lb_069` from a `31.9K`-token spiral, beat control **`8/12` vs `6/12`** in **`37.4 min` vs `49.6 min`**, and reached **Strict `79.31%` / Relaxed `84.59%`** on LiveBench coding.
- **Root Cause / Lesson:** Inter-pass hidden-state convergence at L17 is a zero-training signal of reasoning certainty. `+l17_ctrl` is live in `oracle_base_weights.toml`; L17 drift `>0.14` tool-trigger gating (`ep_503`) remains unwired (scheduled in `keep_or_drop_schedule.md` `I2`).
- **Blog:** [`layer17-heartbeat-coda-steering.mdx`](file:///Users/tima/dj.kz/src/content/posts/layer17-heartbeat-coda-steering.mdx), [`layer17-basin-lock-zero-rope-whiteboard.mdx`](file:///Users/tima/dj.kz/src/content/posts/layer17-basin-lock-zero-rope-whiteboard.mdx).

### E-11 — 1-File-Per-Session KV Resets (`2026-12-03`) — **STATUS: `MERGED` (Evolved into `FORK_SESSION`)**
- **Hypothesis:** Isolating each file edit into a fresh KV session (carrying only the verified plan contract instead of accumulated exploration history) cuts context bloat and eliminates cross-file confusion.
- **Eval:** Official TB4.1 `mvcc-lsm-compaction` (C++20, 12 files, 15 hidden tests) on pure Base `4L`.
- **Result:** Cleared **`15/15 PASS`** with **`3–5×` speedup** (`1.1K` tok/file vs `46.2K` monolithic context).
- **Root Cause / Lesson:** Throwing away stale exploration KV between edits directly prevents attention dilution and sunk-cost bias. Evolved into `FORK_SESSION` (`90–103 ms` KV fork) and the Factorization Theorem (`E-28`).
- **Blog:** [`one-file-per-session-kv-resets.mdx`](file:///Users/tima/dj.kz/src/content/posts/one-file-per-session-kv-resets.mdx).

---

## Arc 3 — Quantization, Parallelism, Hardware Dead-Ends & 1L `.zrk` Packing (Dec 4–5)

### E-12 — `Q8_HYBRID` Precision-as-Speed (`2026-12-04`) — **STATUS: `MERGED`**
- **Hypothesis:** Keeping attention + LM head at `Q8_0` while keeping the 128 MoE experts at `Q4_K` (`18.32 GiB` vs `17.48 GiB` pure Q4_K_M) improves reasoning sharpness enough to generate far fewer thinking tokens — making higher precision *faster* wall-clock.
- **Eval:** Math/Code verification gate comparing `Inkling-2-Mini-Q4_K_M` vs `TML-d24-varloop-research-Q8_HYBRID` on M5 Max.
- **Result:** **`-51.5%` fewer generated tokens** at **`~93 tok/s`**, higher accuracy, and only `+0.84 GiB` RAM. Promoted to permanent default across `erisinky` and `inkarus`.
- **Root Cause / Lesson:** Attention and LM-head quantization noise forces extra verification loops in `<think>`. Paying 5% extra VRAM for Q8 attention pays back 2× in wall-clock speed.
- **Blog:** [`q8-hybrid-precision-as-speed.mdx`](file:///Users/tima/dj.kz/src/content/posts/q8-hybrid-precision-as-speed.mdx).

### E-13 — 8-Arm Speed×Accuracy Ablation (`A_exact_default` vs Lossy Shortcuts) (`2026-12-05`) — **STATUS: `MERGED` (`A_exact`) / `DISCARDED` (lossy)**
- **Hypothesis:** Lossy inference shortcuts (`sticky` experts, `mass85` router truncation, `dn-q4-wht` down-projection quant) might trade negligible accuracy for big M5 Max `tok/s` gains.
- **Eval:** 8-arm controlled ablation on `Q8_HYBRID 4L` measuring exact accuracy, `tok/s`, and DSpark acceptance (`acc`), plus fixing a `>` marker bug before `<<< KV_MOUNT`.
- **Result:** Lossless **`A_exact_default`** hit **`103.3 tok/s`, `5/5`, `acc=3.04`**, beating `sticky`, `mass85`, and `dn-q4-wht` on quality AND matching/beating them on effective speed once DSpark acceptance loss was factored in. Fixing the `KV_MOUNT` marker gave `3.0×` cold / `16.5×` warm prefill speedup.
- **Root Cause:** Lossy weight/router approximations degrade DSpark draft acceptance (`acc`), erasing their raw per-step compute savings while introducing silent quality regressions.
- **Blog:** **UNBLOGGED** (worth folding into a "Lossless Beats Clever Shortcuts" section).

### E-14 — Hardware Dead-Ends: Wavefront Loops, Per-Layer ANE Routing & Rigid Pinned-8 Experts (`2026-12-04/07`) — **STATUS: `DISCARDED`**
- **Hypothesis:** (1) Staggered wavefront loop pipelining hides memory stalls; (2) offloading MoE routing to Apple Neural Engine frees GPU cycles; (3) pinning the Top-8 domain experts per agent cuts active RAM/bandwidth.
- **Eval:** Direct M5 Max hardware microbenchmarks + `examples/expert_hist.rs` across `552,960` unseen holdout routing slots (`12` prompts × `96` tok).
- **Result:** ALL THREE decisively falsified:
  1. **Wavefront pipelining:** **`0.80–0.86×` slower** — M5 Max L2/SLC (`48–96 MB`) cannot retain `150–770 MB` layers across passes, and staggering loses `4×` batching on prelude/coda/`lm_head`.
  2. **Per-layer ANE routing:** CoreML/ANE IPC costs `300–1,000 µs` × 60 visits (**`+18–60 ms/tok`**) vs **`~15 µs`** on GPU, and shares the same unified memory bus.
  3. **Rigid Pinned-8 experts:** Top-8 captures only **`35.8%` All / `38.0%` Code** (min **`21.8%`** at `blk.04`), discarding `>62%` of routing mass. *(Side discovery: Top-64 retains `91.1–95.4%` mass, shrinking `Q8_HYBRID` to `~10 GiB` if ever needed on 16 GB cards; keep all 128 on 48 GB Mac.)*
- **Root Cause:** Unified memory bandwidth and broad MoE routing entropy dominate; synchronized multi-seq verify (`step_many`) is the only parallel mechanism that respects M5 Max cache physics.
- **Blog:** [`flashattention-ane-wavefront-loops.mdx`](file:///Users/tima/dj.kz/src/content/posts/flashattention-ane-wavefront-loops.mdx).

### E-15 — NoPE `CalibSub8x8` Sparse Page Indexer (`2026-12-04`) — **STATUS: `ACTIVE_UNWIRED` (Parked `>1M`)**
- **Hypothesis:** A `33 KiB` calibrated subspace sketch (`CalibSub8x8`, `144 B/tok`) over NoPE keys outperforms Quest on unseen long-context needle retrieval at sub-1% sparsity.
- **Eval:** `95.9K` unseen-token needle@8 benchmark + `333K` `agy` bank probe (`8` questions) comparing Quest, `CalibSub8x8`, and exact `fi0` keys.
- **Result:** Beat Quest by **`+34.1 pp`** on unseen tokens with **`0.53%` sparsity** and **`99.2–100%` needle@8**; on the real `333K` `agy` bank, `CalibSub8x8` hit **`6/8`** (`4–8K` mount) vs **`7/8`** exact `fi0` (`8K`) and **`5/8`** word router (`43K`).
- **Root Cause / Lesson:** Exact `fi0` GPU scoring already takes only `5–18 ms` up to `~500K–1M` tokens (`E-18`), so `CalibSub8x8` stays parked as the L3 tier for `>1M`-token banks.
- **Blog:** [`nope-calibsub8x8-engram-5l-burst.mdx`](file:///Users/tima/dj.kz/src/content/posts/nope-calibsub8x8-engram-5l-burst.mdx), [`in-attention-memory-vs-engrams.mdx`](file:///Users/tima/dj.kz/src/content/posts/in-attention-memory-vs-engrams.mdx).

### E-16 — Track 2 `1L .zrk` Pack into `4L` Seat + 16-tok `5L` Post-Insert Burst (`2026-12-05`) — **STATUS: `MERGED`**
- **Hypothesis:** Pre-packing source files at `1L` into Zero-RoPE `.zrk` slabs (4× cheaper prefill), pasting them directly into a `4L` session, and running a 16-token `5L` burst right after mount recovers full `4L` comprehension at a fraction of the latency.
- **Eval:** 6-arm proof on `sheriff_4l_v2` (`8` hard cases) + controlled `temp=0.0, seed=42` A/B on TB4 `mvcc-lsm-compaction`.
- **Result:** **`8/8 (100%)`** strict accuracy (up from `6/8` raw `4L`), **`11.2×` prefill reduction**, **`4.28×` wall speedup** (`137.6s → 32.1s`), and **`+4` hidden C++ tests on `mvcc` (`10/15 → 14/15`)**.
- **Root Cause:** Reading static repo files at `1L` captures lexical/structural KV cheaply; the 16-token `5L` post-mount burst cross-attends the newly pasted slabs into deep semantic representations before reasoning starts. Live in `inkarus` `[plugins.fast-emit]` (`burst = 16`).
- **Blog:** [`track2-1l-zrk-pack-into-4l-seat.mdx`](file:///Users/tima/dj.kz/src/content/posts/track2-1l-zrk-pack-into-4l-seat.mdx).

### E-17 — 7-Skeptic Council Slab, Sheriff v3 LoRA & Live `git-reset` Bisect-Unwind (`2026-12-05`) — **STATUS: `SUPERSEDED` (LoRA) / `ACTIVE_UNWIRED` (Bisect-Unwind)**
- **Hypothesis:** (1) Distilling 7 systems/concurrency skeptic voices into a `~700t` `1L .zrk` slab + `162`-case audited `sheriff_v3` `.ilora` replaces slow `680s` multi-agent debates; (2) gating atomic slices with P2P tests + live `git-reset` unwind prevents compounding broken edits.
- **Eval:** `sheriff_v3` validation set (`162` audited cases) + two-axis SWE ablation on `aiomonitor-task-snapshots-diff`.
- **Result:** `varloop_sheriff_4l_v3_s016.ilora` hit `97.1%` val (`8.3%` FP), later superseded by pure Base `4L` domain-agnostic Spot-2 Sheriff (`E-25`/`E-30`). **Crucially, S2 atomic slices + live `git-reset` unwind flipped `aiomonitor` from `50/53` to `53/53 F2P + 8/8 P2P = BINARY 1 PASS`** (`1,656s`, `86K` tok).
- **Root Cause / Lesson:** Preserved the Dec 5 `run_bisect_plan.py` code in git tag **`archive-dec5-bisect-unwind` (`f7cf401`)** during the Dec 11 worktree cleanup; never re-wired into `inkarus` yet (scheduled in `keep_or_drop_schedule.md` `H1`).
- **Blog:** [`sheriff-v3-council-dropout-kv-bus.mdx`](file:///Users/tima/dj.kz/src/content/posts/sheriff-v3-council-dropout-kv-bus.mdx) (Sheriff v3 only; **Bisect-Unwind `53/53` breakthrough is UNBLOGGED**).

---

## Arc 4 — Attention-Routed Memory, `$0` RTX 4080 Training & LongMemEval-S (Dec 6–8)

### E-18 — Exact `fi0` Attention-Routed KV Bank, PMI Hub Penalty & Blit-vs-Host Paste (`2026-12-06`) — **STATUS: `MERGED`**
- **Hypothesis:** Scoring a user query directly against mmap'd Layer-5 Pass-0 (`fi0`) keys of a `333K`-token `.zrk` bank, down-weighting generic attention hubs via a `20 KiB` PMI table (`ln s - λ ln h` from 16 background questions), and transiently mounting `8K–16K` episodes achieves near-lossless recall at `0` live resting context.
- **Eval:** `333K`-token `agy` bank (`718` episodes, `25` slabs) + 50-question LongMemEval-S retrieval spread + GPU blit vs host-copy paste benchmark + cross-checkpoint NoPE portability test.
- **Result:**
  - Slot-0 `fi0` alone ranked Q0 gold at **`#0`** (pooling deeper slots buried it to `#70–#135`; `1L == 4L` `24/24` identical on `fi0`).
  - PMI hub penalty jumped gold Top-1 **`1/7 → 6/7`** and hit **`7/8` at `8K`** (beating `43K` word router `5/8`) in `5–18 ms` GPU score time.
  - On 50-Q LongMemEval-S, skipping the 2-page attention sink (`sink=2, λ=0, 16K`) reached **`93.5%` mounted-any / `71.7%` mounted-all**.
  - **Negative finding #1 (Blit):** Metal no-copy blit took **`6.8–7.8s`** (vs `0.5–2.1s` host `memcpy`) because Metal paged in `20–25 GB` across 1.1 GB `.zrk` files (`3213e31` switched to host-copy).
  - **Negative finding #2 (NoPE portability):** `Inkling-2-Mini` and `varloop` have `26.8–61.5%` deep weight drift and `48` vs `72` slots — `.zrk` banks must be packed per model checkpoint.
- **Root Cause / Lesson:** First-slot NoPE attention keys form a native semantic index; early slab tokens act as universal attention sinks that must be masked out of episode scoring.
- **Blog:** [`do-we-even-need-long-context.mdx`](file:///Users/tima/dj.kz/src/content/posts/do-we-even-need-long-context.mdx).

### E-19 — Final-Loop Mixtures `K=2` (`arXiv:2612.04683`) (`2026-12-06`) — **STATUS: `DISCARDED`**
- **Hypothesis:** Mixing final-loop states (`K=2`) at inference/post-training recovers free accuracy on looped transformers.
- **Eval:** Literature & checkpoint feasibility audit against `TML-d24-varloop-research`.
- **Result:** Requires pre/mid-training and regressed **`-0.22 pts`** at 500M scale in the source paper.
- **Root Cause:** Architectural pre-training feature; zero leverage for post-trained `varloop` checkpoints.
- **Blog:** **UNBLOGGED** (1-paragraph note if ever writing a "Papers We Killed in 10 Minutes" roundup).

### E-20 — Span-Level `4L ↔ 5L` Escalation (`2026-12-07`) — **STATUS: `DISCARDED`**
- **Hypothesis:** Escalating whole uncertain spans from `4L` to `5L` via `+l17_ctrl` rescues hard math/reasoning problems while keeping DSpark verify intact.
- **Eval:** **26 completed interleaved pairs (`52` runs)** on AIME 2025 + MATH L4/L5 (`varloop-mtp-scale300`), fixing 3 LaTeX grader mismatches.
- **Result:** `plain_4L` **`20/26 (76.9%)`** vs `span_4L5L` **`21/26 (80.8%)`** — **identical `20/21 (95.2%)` non-truncated accuracy**! All 3 discordant flips (`1` vs `2`) were `8,192`-tok cap truncation jitter (**`McNemar p = 1.00`**, **`0` finite wrong→right rescues**). Speed dropped **`-6.7%`** (`86.47 → 80.65 tok/s`, `avgL = 4.228`), and `+l17_ctrl` broke `step_ride`.
- **Root Cause:** The failures were caused by an artificial `8K` thinking cap, NOT insufficient loop depth beyond `4L`. Directly established the **Zero Invented Caps** law and kept plain `4L` as default.
- **Blog:** **UNBLOGGED** (strong negative-result essay material: "Why 5 Loops Didn't Beat 4 — And How a Hidden 8K Cap Fooled Us").

### E-21 — `$0` RTX 4080 QLoRA Trainer & Lossless DSpark `scale300` (`2026-12-07`) — **STATUS: `MERGED` (`scale300`)**
- **Hypothesis:** (1) Streaming the 12 outer MoE layers from host RAM while pinning the 12 looped Core layers fits exact 60-virtual-layer `varloop` QLoRA into `16 GB` RTX 4080 VRAM; (2) fine-tuning `varloop-mtp` on `300` broad-replay prompts against real `4L+ws5p+loopcd:0.25` hidden taps raises lossless DSpark acceptance.
- **Eval:** Metal↔PyTorch parity (`62` anchors × `K=4`) + 300-prompt train (`~105K` anchors, `8.3 min` on RTX 4080) → interleaved 3-take `A/B/A/B/A/B` on 12 unseen holdout prompts (`3,072` tok) + `5L` cross-depth transfer check.
- **Result:**
  - Caught & fixed `lm_head` vocab padding bug (`201,024` vs `200,058`), achieving **`cos = 0.997418`** Metal↔PyTorch QLoRA parity (`13.95 GiB` VRAM, `250 tok/s @ T=4096`, `8 ms` Metal `.ilora` load).
  - `varloop-mtp-scale300-best-acc.safetensors`: val loss **`-23.6%`**, **`+3.50%` `tok/step`** (`2.475 → 2.562`), **`+2.27%` median `tok/s`**, **`+2.12%` on `5L`**, ALL 4 unseen categories positive, **`12/12` bit-exact**. Promoted to default [`models/varloop-mtp.safetensors`](file:///Users/tima/erisinky/models/varloop-mtp.safetensors).
- **Root Cause / Lesson:** Stock DSpark was under-calibrated to the `4L+ws5p+loopcd` tap distribution; 8 minutes of local RTX 4080 training buys permanent lossless speed everywhere.
- **Blog:** [`get-started-training-12gb-vram.mdx`](file:///Users/tima/dj.kz/src/content/posts/get-started-training-12gb-vram.mdx) (published), [`zero-dollar-4080-looped-moe-finetuning.mdx`](file:///Users/tima/dj.kz/src/content/posts/zero-dollar-4080-looped-moe-finetuning.mdx) (draft).

### E-22 — KV-Rewrite Iterative Whiteboard (`wb_archivist`) & Mechanical Date-Stamper Refutation (`2026-12-07/08`) — **STATUS: `ACTIVE_UNWIRED` (`wb_archivist`) / `DISCARDED` (stamper)**
- **Hypothesis:** (1) Iteratively pasting `16K` unseen episodes, extracting compact `FACTS:` + 1-line `SEARCH:` bridge terms, evicting the `16K` KV, and re-scoring with `score_last(Q + SEARCH)` cracks LongMemEval-S's `0/5` multi-session counting wall; (2) a CPU regex provenance date-stamper fixes cross-episode NoPE date bleed.
- **Eval:** (1) 24-Q 2-hop `memory.db` (`48` runs/arm), 333K `agy15` (`67` fact groups), and exact `0/5` 125K LongMemEval-S multi-session wall (`wb_lme_ms5_ab.json`); (2) 20 unseen temporal holdout + `lme24` paired A/B (`night-2026-12-07.md`).
- **Result:**
  - **Archivist 2-hop (`EVIDENCE→JOIN→ANSWER`):** **`91.7% (44/48)`** vs `66.7%` direct and `77.1%` direct+think (`1.7×` faster, `FactA = FactB = 95.8%`, eliminating the 1,024-tok SWA distance cliff).
  - **KV-Rewrite `wb_archivist`:** On `agy15`, beat single-pass **`6/15` vs `4/15`** (`+9.0 pp` facts). On the `0/5` 125K multi-session wall, jumped gold sessions mounted **`37.5% → 93.8%` (`15/16`)**, all-gold mounted **`1/5 → 4/5`**, and zero-shot answers **`0/5 → 2/5`**.
  - **Mechanical date-stamper — FALSIFIED ON HOLDOUT:** Looked like `+62.5 pp` on 4 tuning Qs, then collapsed on 20 unseen temporal Qs (**`19/40` vs `18/40`**, noise), regressed **`knowledge-update` `6/8 → 3/8`** (dropped real facts as ungrounded), and scored **`0%` on abstention**.
- **Root Cause / Lesson:** KV-rewrite multi-hop retrieval works cleanly (still needs porting from `exp-lab` into `inkarus/plugins/memory-attn` — `keep_or_drop_schedule.md` `M1`); regex date-stamping was textbook tuning-set overfit and properly killed by holdout validation.
- **Blog:** **UNBLOGGED** (great paired win + honest holdout-refutation story).

### E-23 — `archivist_v1` Collapse, `archivist_v2` STaR Win & `distill_4to2` (`2026-12-08`) — **STATUS: `SUPERSEDED` (Deleted Standalone LoRAs)**
- **Hypothesis:** Training dedicated `.ilora` adapters on RTX 4080 fixes noisy-mount over-refusal (`archivist_v1/v2`) and compresses `4L → 2L` (`distill_4to2`).
- **Eval:** Paired Base vs adapter eval on 333K `agy15` (`M01–M15`), held-out LongMemEval-S, and `4L→2L` NLL / `tok/s`.
- **Result:**
  - **`archivist_v1` (synthetic Python f-strings + `ctrl_lora`):** Collapsed to **`0.5/15`** on `agy15` (OOD repetition loops) despite `cos = 0.995245` parity.
  - **`archivist_v2` (on-policy STaR clean→noisy mount distillation + `lora_start` side-role masking, 450 disjoint LongMemEval Qs + `agy`):** **Worked** — **`+12.5 pp` strict / `+19.0 pp` mounted (`18%` faster)** on hard LongMemEval and **`4/15 → 7/15`** on `agy15` `single_pass` (`r8` beat `r16` on speed and accuracy).
  - **`distill_4to2_v2_r16`:** Closed `33.3%` NLL gap at `113.5 tok/s` (superseded by your active `theseus-2l` worktree).
- **Root Cause / Lesson:** Synthetic off-policy strings destroy LoRA generalization; on-policy STaR + `lora_start` masking works. Standalone `archivist_v2` was retired on Dec 9 under the Single Unified Oracle Engine law — **but we dropped the ball by forgetting to include its memory-recall rows in `oracle_architect_v2` (`E-31`)**. Must be folded into `oracle_architect_v3`.
- **Blog:** `v1` collapse & `distill_4to2` in draft [`zero-dollar-4080-looped-moe-finetuning.mdx`](file:///Users/tima/dj.kz/src/content/posts/zero-dollar-4080-looped-moe-finetuning.mdx); **`archivist_v2` STaR win is UNBLOGGED**.

### E-24 — MSA2 Apple Silicon Engine Wins (`ZRK2`, `F_NOCACHE`, Async NVMe Lookahead) (`2026-12-08`) — **STATUS: `MERGED` (`b17ab10`–`776a488`)**
- **Hypothesis:** Porting MiniMax Sparse Attention 2 (`arXiv:2612.07395`) ideas to Apple Silicon — Q8 slot-deduped `ZRK2` slabs with `F_NOCACHE`, async NVMe lookahead prefetch, and `4→1` salience-pooled `i8`/`wht2` bank index — slashes disk size, eliminates macOS UBC paging cliffs, and hides cold-page latency.
- **Eval:** 8×120K LongMemEval banks (`MntAll` / logit cosine / pageouts) + `kv256k` cold prefetch timing + Astra cold read-only safety audit.
- **Result:**
  - **`ZRK2` Q8 + `F_NOCACHE`:** Disk **`13.25 → 4.99 GiB`** (`2.84 GiB` `notap`), mount **`2.50–7.19×` faster** (`479.5 → 66.7 ms`), killed the **1.4 TB macOS UBC pagein cliff (`319.4s → 3.4s`, `+8` pageouts)** at **`0.999911` logit cosine** (lossless).
  - **Async NVMe lookahead:** `16.5 MiB` cold page stall **`1.75 ms → 0.000 ms` (`100%` hidden)**.
  - **`4→1` `Msa2Pool4I8` (opt-in caveat):** `7.9×` smaller (`650 → 82.8 MiB`) and `1.85×` faster scoring, **but dropped `3/24` hard multi-session needles solo (`21/24` vs `24/24` exact)** → kept opt-in until `>500K` 2-stage rerank.
  - **Astra Cold Audit (`ep_489`):** Caught 5 Critical/Rank-1 bugs (fixed in `dd70af7`/`776a488`, incl. `ColdPrefetchHandle` UAF + `ZRK2` host paste) and 9 remaining High bugs (still open — `keep_or_drop_schedule.md` `E1`).
- **Root Cause / Lesson:** Always-on `F_NOCACHE` on multi-GB `.zrk` files is mandatory on macOS unified memory to stop the kernel buffer cache from evicting active weights.
- **Blog:** **UNBLOGGED** (killer systems post: "Killing a 1.4 TB macOS Paging Cliff: 319s → 3.4s with `F_NOCACHE` and Q8 Zero-RoPE Slabs").

### ZRK2 disk cache rollout, 2026-12-11

- **Hypothesis.** New paste files can use ZRK2 exclusively while mixed banks retain ZRK1 recall.
- **Eval.** Run cargo test --offline --locked --lib with the default environment and ERISINKY_ZRK2=0. Compare mixed CPU page scores to brute force. Use two fresh Inkarus processes with the first two cross-file questions, Q8_HYBRID, 1L packs and a shared empty disk directory.
- **Result.** Both engine runs passed 54/54. Four ZRK2 files retained DSpark taps. The second process pasted all 19,883 tokens in 895 ms with zero repacking. The two questions passed 11/11 fact checks. Actual size was 890,537,260 bytes against a calculated 2,373,488,524 for ZRK1. See /Users/tima/inkarus/docs/plans/receipts/2026-12-11/zrk2-smoke.json.
- **Root cause.** The writer previously needed an opt-in flag and CPU scoring assumed FP16 key slices. New files always use ZRK2. The CPU scorer decodes either layout per page. Existing ZRK1 blocks stay unchanged until normal eviction. Quantized values may change logits.
- **Status.** IN_PROGRESS for upstream tracking. Local release binaries rebuilt and verified.

---

## Arc 5 — `onto-oracle`, Adversarial Metal RSI, Factorization Theorem & Hardening (Dec 8–11)

### E-25 — 4-Verb Native Rust `onto-oracle` (`v0.2 → v0.12.0`), Honesty Lattice, Lean 4 & Zero-Green Sheriff (`2026-12-08/10`) — **STATUS: `MERGED` (`exp-lab @ c38f51c`, `inkarus @ cc0e68e`)**
- **Hypothesis:** Collapsing code/memory/research grounding into a single 4-verb native Rust engine (`init`/`ask`/`note`/`check`) with a 3-state Honesty Lattice (`TAINTED | UNKNOWN | UNTAINTED`), Lean 4–verified verdict logic, toolchain-backed AST/boundary graphs, and a Zero-Green Sheriff (which structurally cannot stamp `GREEN`) beats ad-hoc Python scripts and eliminates false greens.
- **Eval:** 6-task Astra SWE A/B (`EXP-02`), blind subagent solve→reveal (`EXP-03/04`), `google/anneal` Lean 4 verification (`RSI-040`), Step B1–B5 `inkarus` integration (`RSI-041`), and 3-round live Astra adversarial audit across 3 real Rust codebases (`onto-oracle-core`, `inkarus`, `erisinky`) + polyglot fixtures (`RSI-042`).
- **Result:**
  - Across `1,003` files (3 passing multi-file repos), cut Astra's input context **`-35.3%`** (`-45.5%` on 957-file `drizzle-orm`), commands **`-26.5%`**, and wall time **`-23.1%`**; `<600t` packets compressed context **`-51.5%` to `-81.6%`**; blind subagents flipped `mvcc` **`11/15 → 15/15`** and `wal` **`0/97 → 96/97`**.
  - **`google/anneal` Lean 4:** Machine-verified **`3/3` bodies** (`compute_verdict_code`, `is_leap_year`, `days_in_month`, **`3,393` decls, `0 sorry`**) and caught 2 real `calendar.rs` overflow panics.
  - **3-Round Astra Live Audit (`v0.12.0`):** Closed 16 real graph/honesty/trust-boundary bugs (`cargo metadata`, `.gitignore`-exact `python:ast`, `go list`, operator-pinned `ONTO_TS_COMPILER`, `untested_public_struct_field_added`, `scan_incomplete`, Tarjan SCC slices) → Astra final confirmation **`SHIP_READY (0 P0, 0 P1, 0 P2)`** (`30/30` core + `16/16` oracle plugin + `9/9` review tests).
- **Root Cause / Lesson:** Letting an LLM approve its own work or treating exit-code-0 as `PROVED` guarantees false greens; making `GREEN` mechanically unrepresentable in the Sheriff type system fixes the defect at the root.
- **Blog:** `v0.2–v0.11.2` covered in [`we-have-rsi-at-home.mdx`](file:///Users/tima/dj.kz/src/content/posts/we-have-rsi-at-home.mdx) & [`four-refuted-kernels-self-calibrating-adaptive-k.mdx`](file:///Users/tima/dj.kz/src/content/posts/four-refuted-kernels-self-calibrating-adaptive-k.mdx); **`v0.11.9–v0.12.0` Honesty Lattice + Lean 4 (`0 sorry`) + Zero-Green Sheriff is UNBLOGGED**.

### E-26 — Local Base + 4-Verb `onto-oracle` on LongMemEval-S (`17/17`) & ARC-AGI-3 (`22/34`) (`2026-12-08`) — **STATUS: `VERIFIED` / `ACTIVE_UNWIRED` (in `inkarus`)**
- **Hypothesis:** The exact same 4-verb `onto-oracle` generalizes beyond code to 120K-token conversational memory banks (timeline/counting/abstention) and interactive rule-discovery games (ARC-AGI-3).
- **Eval:** (1) 17 held-out 120K LongMemEval-S banks across all 6 categories + abstention on local Base `4L` (`$0` M5 Max, `eval_inkley_oracle_mem.py`) + 15-item negative calibration; (2) 5 varied ARC-AGI-3 games (blind `self` + 4-verb `onto-oracle`, 80-move cap).
- **Result:**
  - **LongMemEval-S:** Lifted local Base from `~50%` → `15/17 (88.2%)` at `-n 1536` → **`17/17 (100.0% PASS)`** after lifting `-n 1536 → 6144` (zero LoRA!); Neg-Calib **`15/15 (100%)`**, `0` false triggers, `2.97s`/item.
  - **ARC-AGI-3:** **`22/34 (64.7%)` levels cleared**, **`2/5` full `GameState.WIN`s** (`cd82` `6/6`, `ft09` `6/6` with **0 wasted moves** via GF(2) linear system proof; `sc25` `4/6`, `tu93` `4/9`, `ls20` `2/7`, zero stuck/dead levels).
- **Root Cause / Lesson:** Grounding claims to line anchors + deterministic date arithmetic / Python transition-model checks removes the exact long-horizon state-tracking failures LLMs struggle with. Still needs bridging into `inkarus/plugins/memory-attn` (`keep_or_drop_schedule.md` `M1`).
- **Blog:** `15/17` in [`we-have-rsi-at-home.mdx`](file:///Users/tima/dj.kz/src/content/posts/we-have-rsi-at-home.mdx); **`17/17` + ARC-AGI-3 `22/34` is UNBLOGGED**.

### E-27 — Adversarial Metal RSI Rounds 1–3: 7 Refuted Kernels vs 4 Shipped Winners (`2026-12-08/09`) — **STATUS: `MERGED` (4 Winners) / `DISCARDED` (7 Losers)**
- **Hypothesis:** Pairing frontier cross-family critics (Astra + Fable) with `onto-oracle` `.metal` indexing and live M5 Max GPU probes uncovers novel lossless Metal speedups — provided every hypothesis faces a strict empirical kill-test.
- **Eval:** Interleaved thermally-bracketed `A/B/A/B` benchmarks (`bench-verify`, `kv-probe`, 200K-vocab E2E) + `check-verify`/`check-spec` bit-exactness on idle M5 Max.
- **Result:**
  - **7 Cleanly Refuted & Reverted:** (1) Cauchy-Schwarz cold V-block skipping (`0.00%` hit rate), (2) Cross-pass NoPE softmax transport (`0.00%` qualifying tiles), (3) Fused verify MoE down+post (`-0.3%` to `-1.0%`), (4) `t`-keyed `SmallGemm::Auto` (`-5.8%..-7.0%` at `T=8`, broke 3 parity contracts), (5) 16–32 dim PCA prefix scan (`r90=49–55`, `effRank=45`), (6) Content-clustered CS tile bounds (`0.04%` skip), (7) `k_pack_k_i4_dc_wht` 4-bit Far-K (`-3.9%` slower, `5.3×` worse KL vs INT8).
  - **4 Proven Winners Shipped:** (1) Local-1024 pre-pass + `simd_ballot` V-Skip+Renorm (`+53.8%` @ 142K, `32/32` exact), (2) Router Q4_K activation sums + `cnt=5..8` (`+4.16%` DSpark K=7, bit-exact), (3) SIMD INT8 Far-K `k_pack_k_i8` (**`+68.4%` @ 142K**, `49.3 tok/s @ 256K`, `KL < 1e-3`, `32/32` exact), (4) Self-calibrating `AdaptiveK` (`93.5–95.7 tok/s` lossless dense, **`88.2–91.1 tok/s` `2.37×` sparse 128K**, **`110.03 tok/s --fast`**).
- **Root Cause / Lesson:** Read-only LLM GPU proposals had a `0%` hit rate until given live M5 Max GPU probes; kill-testing theories in 21 seconds before writing shaders saved days of dead code.
- **Blog:** [`we-have-rsi-at-home.mdx`](file:///Users/tima/dj.kz/src/content/posts/we-have-rsi-at-home.mdx), [`four-refuted-kernels-self-calibrating-adaptive-k.mdx`](file:///Users/tima/dj.kz/src/content/posts/four-refuted-kernels-self-calibrating-adaptive-k.mdx), [`separating-speed-from-performance.mdx`](file:///Users/tima/dj.kz/src/content/posts/separating-speed-from-performance.mdx).

### E-28 — Factorization Theorem (`N=1, 2, 4`) & Clean-8 Verifier Forensics (`2026-12-09`) — **STATUS: `VERIFIED`**
- **Hypothesis:** (1) Local Base `4L` already has the raw coding IQ to execute complex multi-file specs if handed an Astra-grade grounded `spec.onto` split into orthogonal ontology clusters; (2) Frontier `gpt-6.2-sol high`'s lone 2 misses on our 10-task suite (`wal`, `termenv`) are worth auditing for verifier bugs before optimizing against them.
- **Eval:** (1) `run_spec_subdiv_sweep.py` on C++20 `mvcc-lsm-compaction` (`N=1, 2, 4` clusters from Astra's frozen 21-note `spec.onto`, `0` code written by Astra); (2) Astra read-only forensic audit of `wal`, `termenv`, and `mvcc` official verifiers.
- **Result:**
  - **Factorization Theorem proved:** `N=1` monolithic failed (`0/3` wrote files, `3/15`); **`N=2` ontology clusters hit `14/15` (`14/14 = 100%` of the written spec) on `try=0` with `0` repairs in `122.1s @ 121.6 tok/s`**! (`N=4` hit `13/15` at `156.4 tok/s`).
  - **Verifier Forensics:** Proved `wal-recovery-ordering` is **`BUGGY_UNFAIR`** (`test_scenario_30` L643 contradicts `instruction.txt` + `_ref_recovery.py`, 2 ms polling race × 10, buggy `p37`/`p41`, broken static scanners — local Base + spec still passed `97/97` behavioral tests) and `termenv-preserve-ansi-resets` is **`UNDERSPECIFIED_AMBIGUOUS`** (`width==0` coin-flip). DQ'd both → **Clean-8 Primary Suite** (`Frontier 8/8`, `Eriskii Q4 3/8`, `Q8_HYBRID simple 3/8`).
- **Root Cause / Lesson:** Planning/spec-grounding — NOT code generation — is the bottleneck on local 26.4B models, and blind benchmark-chasing without auditing failing tests wastes weeks on broken verifiers.
- **Blog:** **UNBLOGGED** (headline post candidate: "The Factorization Theorem: A Local 26.4B Model Executed 14/14 of a C++20 Spec First Try — And Two Official Benchmarks Were Broken").

### E-29 — `oracle_sheriff_v2.ilora` Masked-`<think>` Audit (`2026-12-08/09`) — **STATUS: `DISCARDED`**
- **Hypothesis:** Training a 4-epoch `r=8` QLoRA (`val_loss 1.2094 → 0.6878`) on 252 audited Sheriff/oracle/neg-calib cases with `<think>` masked (`labels = -100`) improves both tool formatting and adversarial bug-hunting.
- **Eval:** 4-suite local M5 Max A/B (17-bank LongMemEval-S, 19-case Sheriff v4, 15-item Neg-Calib, live `mvcc` Spec-Sheriff).
- **Result:** Slashed malformed `<|content_invoke_tool_json|>` tags **`61×`** (**`98.3% (57/58) → 1.6% (1/63)`**) and sped up Sheriff `1.50×`, **but delivered zero reasoning lift** (`bypass_acc 11/19 = 57.9%`, Neg-Calib regressed `13/15 → 12/15`) and emitted **premature EOS inside `<|content_thinking|>`** in full-stack runs.
- **Root Cause:** Four compounded training bugs: (1) `labels = -100` masked 100% of `<think>`, teaching syntax without reasoning; (2) earlier `oracle_kernel_v1` tokenized `<|end_turn|>` as 7 ASCII tokens instead of EOS `200006` (`<|content_model_end_sampling|>`); (3) `src/main.rs` silently clobbered `n_pass 4 → 3`; (4) class imbalance (`26` clean twins vs `93` RED). Established our **Unmasked `<think>` + Mandatory EOS `200006` Assertion** standing law.
- **Blog:** **UNBLOGGED** (strong technical post-mortem for anyone fine-tuning reasoning models).

### E-30 — `inkarus` Brain Plugins, First Local DeepSWE Binary PASS & 3-Effort Cross-Test (`2026-12-10`) — **STATUS: `MERGED` (`inkarus @ cc0e68e`)**
- **Hypothesis:** Moving orchestration from Python scripts into native Rust `inkarus` Brain Plugins (`onto-oracle`, `review`, `whiteboard`, `archive`, `fast-emit`, `waves`, `think-close`, `dup-block`) with fixed `INK_VSKIP_RENORM=1` + `+coda:5.0+l17_ctrl` + `max_waves=0` lifts pure Base `4L` into real DeepSWE binary passes; testing `effort ∈ {0.50, 0.70, 0.90}` finds the true latency/quality optimum.
- **Eval:** Clean-8 SWE suite on pure Base `4L` (`oracle_base_weights.toml`, zero LoRAs) + 3-effort controlled cross-test on `mvcc-lsm-compaction`.
- **Result:**
  - **Clean-8 (6 completed):** **`4/6` Binary PASS (`297/299` tests = `99.33%`)** — `lb2×3` PASS, **`actionlint-action-pinning-lint` `200/200` PASS (first local `$0` DeepSWE binary PASS!)**, `aiomonitor` `60/61 (98.36%)`, `mvcc` `14/15 (93.33%)`.
  - **3-Effort Cross-Test (`mvcc`):** **`effort=0.50` (`14/15`, `11.2K` tok) decisively beat `0.70` (`11/15`) and `0.90` (aborted, `0` edits)** — over-thinking actively hurt multi-file SWE.
- **Root Cause / Lesson:** Fixing silent config regressions (`INK_VSKIP_RENORM=1`, `+coda:5.0` vs `+dyn_think`, `max_waves=0`, SideTask duplicate-read guard) unlocked a pure Base `4L` binary PASS on DeepSWE with zero fine-tuning.
- **Blog:** Architecture in [`separating-speed-from-performance.mdx`](file:///Users/tima/dj.kz/src/content/posts/separating-speed-from-performance.mdx); **First Local DeepSWE PASS (`200/200` `actionlint`) & 3-Effort Cross-Test are UNBLOGGED**.

### E-31 — `oracle_architect_v2.ilora` First Live A/B (`2026-12-10/11`) — **STATUS: `IN_PROGRESS` (HOLD for `v3`)**
- **Hypothesis:** Hot-swapping unified unmasked-`<think>` `oracle_architect_v2.ilora` (`86` SWE rows: `54 spec_plan`, `32 sheriff_spot2`, `inkarus` wire-exact, EOS `200006`) onto Turn-0 Spec-Planner + Cold Sheriff beats Base `4L` while keeping the builder on pure Base weights.
- **Eval:** `oracle_architect_v2.toml` vs `oracle_base_weights.toml` (`effort=0.50`) on `aiomonitor` and `mvcc`.
- **Result:** On `aiomonitor` (`<8K` ctx), Turn-0 `onto:spec_plan` **passed in `27.8s`** (`7` calls, `537` tok, `10` grounded notes, `5` typed edges). On 16-file `mvcc` (`>10K` ctx, post-Metal-fix), it executed `16` clean reads then **entered a non-terminating `<think>` spiral (`>13 min`)**.
- **Root Cause:** Exact training distribution ceiling in [`coverage_report.json`](file:///Users/tima/erisinky-wt/exp-lab/lab/oracle_bench/unified_oracle_v2/compiled/coverage_report.json#L185-L211): `max_tokens = 8,092` (`p50 = 5,436`), `max_assistant_turns = 3`, and **`0` long-horizon / memory-recall rows**. Next iteration (`v3`, post-`theseus-2l`) will mix `10K–24K` (`4–8` turn) SWE + oracle-wielding LongMemEval-S/`agy` multi-hop recall + multi-wave resume.
- **Blog:** **UNBLOGGED** (wait for `v3` resolution so it's a complete failure→fix arc).

### E-32 — Metal `INK_VSKIP_RENORM=1` `NaN → 0xFFFFFFFFu` Spin Fix & Turn-0 Mount Headroom Cliff (`2026-12-11`) — **STATUS: `MERGED` (`erisinky @ 34762f4`, `inkarus @ 7b9fd5f..cc0e68e`)**
- **Hypothesis:** (1) Replacing FP32 subtraction in `INK_VSKIP_RENORM=1` with direct kept-mass accumulation + `inv_l` clamp kills silent `pos > 65K` empty-byte infinite spins; (2) bounding Turn-0 1L mounts (`24K` total / `12K` per-file) prevents mega-files from starving `waves` on large repos.
- **Eval:** `cargo test --lib spec::tests` (`5/5`), `inkarus` `cargo test --workspace` (`32` crates), 6+ hours of live `pos > 83.8K` decode, and `scc-bounded-memory-spilling` before vs after mount budget cap.
- **Result:**
  - **Metal `NaN` Fix (`34762f4`):** **`0` empty-byte spins across 6+ hours of `pos > 83,800` decode**; all-section `empty_plain_run >= 16` guard added in `inkarus/crates/kernel/src/kernel.rs`.
  - **Mount Headroom Cliff (`7b9fd5f`):** Unbounded `52.9K` Turn-0 mount on `scc` (`formatters.go` alone `23.9K`) left only `~25K` working room → **`0` edits across 4 waves (1h 07m)**. Capping to `24K`/`12K` flipped the exact same Base model on the exact same repo to **`16` edits and `300/317` tests (`94.64%`)**.
  - **Bonus live verification (`mvcc` `v5`):** `onto-oracle v0.12.0` live-fired `untested_public_struct_field_added` on `Version::published`, Round-3/4 Sheriff fixed `Version::published = true`, exposing the next failure mode (builder over-editing `VersionStore::Get()`/`Format()` beyond spec).
- **Root Cause:** In `verify.metal`/`kernels.metal`, `l = max(0, l - dropped)` suffered FP32 catastrophic cancellation → `o / l` overflowed `half4` (`>65504`) or hit denormal `0 * +INF = NaN` → Top-64 emitted sentinel `0xFFFFFFFFu` → `&[]` (empty bytes) → DSpark looped `0xFFFFFFFFu` at `190 tok/s` invisibly inside `Section::Thinking`.
- **Blog:** **UNBLOGGED** (top-tier systems debugging post: "The 190 tok/s Ghost Loop: Hunting an FP32 Cancellation `NaN` Through Metal Softmax Into `0xFFFFFFFF`").

### E-33 — Metal `buffer(10)` Far-K Clobbering Every `.ilora` Past 2,048 Tokens + 3-Track Cold Astra Audit (`2026-12-11`) — **STATUS: `MERGED` (Dense Engine & Track B: `erisinky @ 31e44fe`, `exp-lab @ 54977aa`, `inkarus @ 72e3535`) / `IN_PROGRESS` (`kv256k` sparse edge cases & `v3` corpus)**
- **Hypothesis:** (1) Moving `k_pack_k_i8` / `k_attn_far_kpack_i8` off Metal `buffer(10)` (where `PersonaHook` binds `ad0.ad_buf`) to dedicated `buffer(12)` + restoring `bind_pb` after LoopCD-Logits eliminates silent `.ilora` corruption past `EXT + 1024 = 2,048` tokens; (2) cold Astra audits across engine, `onto-oracle`, and `unified_oracle_v3` catch hidden data-corruption, security, and training-leakage bugs before any GPU eval or `rig` training run.
- **Eval:** Live `theseus_2l_v2_cfgD.ilora` A/B (`INK_KPACK_INT8=1` buggy vs `0` clean) on `lb2_interval`, `lb2_retry`, `lcb_H2_3783`, `lcb_M4_3720`, `AGY15`, `gpqa_010`, `aime25_5`; plus 3 rounds of cold read-only Astra (`gpt-6.2-astra`, `high`) + `12/12` `erisinky` CPU tests + `38/38` `onto-oracle-core` + `3/3` CLI + `32`-crate `inkarus` `cargo test --workspace --locked`.
- **Result:**
  - **Root cause of `>2,048t` `.ilora` collapse proved:** `src/engine.rs:3585,3592` overwrote Metal `buffer(10)` with INT8 Far-K cache and never re-bound `p.ad0.ad_buf`, causing `k_plora_lin_a`/`b` (`wo` + `blk.6..23`) to read raw INT8 K-cache bytes as FP16 LoRA weights! Even a `linear_scale=1e-7` zero-effect adapter collapsed past 2K.
  - **Uncorrupted `theseus_2L` results:** `lb2_retry` **13/13 PASS in `12.7s @ 151.5 tok/s`** (`-41.7%` tok, `2.56×` faster than `base_2L`, `3.0×` vs `4L`); `lb2_interval` PASS (`17.6s @ 135.4 tok/s`, `1.5×` faster); `AGY15` **`56/134 @ 117.3 tok/s`** (beats both `base_2L` `53/134` and `base_4L` `55/134 @ 72.7 tok/s`); `gpqa_010` PASS (beats `base_2L` and `base_4L` `0/3`).
  - **Cold Astra 3-round closure:** Closed Far-K `buffer(10)→buffer(12)` + LoopCD `bind_pb` restore, per-row `kept_pr[MAX_T]` in `verify.metal`, Ranks 4/5/6/7(bounds)/8/9/10/11 across dense `erisinky` (`dspark.rs` 28/28 `wait_ok`, `api.rs`, `spec.rs` sentinel guards, `offload.rs` fallible I/O), **0 P0s in Track B** (`onto-oracle-core` symlink containment, `#L<a>-<b>` slice verification, `bank_fingerprint` isolation, `auto_init=false` guards, `ask receipt --json`, locked `inkarus` pin), and deleted the disguised-eval SWE overnight shard + fixed `O(1)`-VRAM `chunked_ce_loss_backward` & `train_ilora.py` truncation/grad-accum bugs.
- **Root Cause / Remaining `IN_PROGRESS`:** Remaining P0s are isolated to sparse `kv256k.rs` edge cases (`L4523/5343` raw waits, `L4681` token-slice length check, `L4526` pre-CB `alloc_sum_page`, `L5450` deferred `free_logical` in `commit_path_and_run_fused`) and Track C synthetic memory-shard grounding (`build_unified_oracle_v3.py` strict line/order checks + `single-session-assistant` speaker lines) — all held before GPU parity & `v3` training.
- **Blog:** **UNBLOGGED** (killer debugging story: "How an INT8 KV-Cache Buffer Slot Collision Silently Corrupted Every Fine-Tuned LoRA Past 2,048 Tokens — And Rescued a 151 tok/s 2-Loop Model").

### E-34 — Theseus-2L Cold `4L → 2L` Frozen-Prelude + Pass-1 `ctrl_lora` + `pre_l17` Gate & `DSpark-2L` Pilots (`2026-12-11`) — **STATUS: `MERGED` (`theseus_2l_v2_cfgD`, `docs/THESEUS_2L_DSPARK_PLAN.md`) / `DISCARDED` (PyTorch-Q4 & 197-Shard Metal `DSpark-2L`)**
- **Hypothesis:** (1) Distilling `4L → 2L` with frozen `Prelude (L00..L05)`, pass-conditioned Pass-1 `ctrl_lora` (`L06..L17`), response-only KL (`pw=0.0`), and gentle `0.1` `blk.17` cos/CKA alignment eliminates the `1e-6` Top-8 MoE trajectory de-sync tax and closes the `2L→4L` gap across math/code/retrieval/general while keeping `~135–155 tok/s` speed; (2) a `307 KB` frozen-adapter `pre_l17` gate calibrates `2L → 4L` escalation; (3) fine-tuning `DSpark` on `2L` taps boosts live Metal acceptance.
- **Eval:** `rig` RTX 4080 held-out `n=73` (`31,132` resp toks, `max_len=3840`, 0% contamination) + live Mac Metal (`Q8_HYBRID`, `2L+ws5p+dspark`) across 5 suites (`bench_distill_4to2`, `AGY15`, `lme_ms5`, `lb2_interval`, `lb2_retry`, `suite12` math/sci/LCB) + `DSpark-2L` head-to-head vs stock `DSpark-4L` (`scale300-best-acc`).
- **Result:**
  - **Prelude `1e-6` MoE Butterfly Effect:** A single `1.01e-6` step on `L00.wq` cascaded through Top-8 MoE + 36 recurrent layers (`dh_max=80.33`, `+22.6%` Stage A `3L` regression). Freezing `L00..L05` + Pass-1 `ctrl_lora` + `0.1` cos/CKA flipped 6-step held-out val from `+12.3%` regression to **`-20.7%`** (`33 pp` swing).
  - **`theseus_2l_v2_cfgD.ilora` (`models/theseus_2l_v2_cfgD.ilora`, `29 MB`, `540` tensors, `layers=[6..23]` strictly, `4h0m` on 4080, `$0`):** Held-out `kl_resp 0.0909 → 0.0562 (-38.2%)`, `kl_all 0.3678 → 0.2044 (-44.4%)` (untrained on prompts!), `blk.17` CKA `0.8807 → 0.9348` (**74.1%** of `2L→3L` gap closed), all 4 regimes monotonically improved (`math -32.4%`, `code_swe -34.9%`, `retrieval -39.7%`, `general -41.8%`).
  - **Frozen-adapter `pre_l17` gate (`models/theseus_2l_v2_cfgD_gatecal_gates.safetensors`, `307 KB`):** `g_auc=0.8410` (`code_swe=0.8830`, `math=0.8651`, `retrieval=0.8492`), `L5` regime router `98.6% (72/73)`.
  - **Live Metal wins:** `lb2_retry` **13/13 PASS (`12.7s @ 151.9 t/s`, `-41.7%` tok, `2.56×` faster than `base_2L`, `3.0×` vs `4L`)**, `lb2_interval` **PASS (`17.4s @ 136.9 t/s`, `1.5×` faster)**, `AGY15` **`56/134 @ 117.3 t/s` (beats `base_4L` `55/134 @ 72.7 t/s`)**, `aime25_5` **PASS (`6.5s @ 144.5 t/s`)**, hard `gpqa_010` **PASS (flipped `FAIL→PASS`)**. Hard algorithmic coding (`lcb_H2` `1/13..12/13`, `lcb_M4` `0/14`) and mounted `lora_start>0` (`lme_ms5` `0/10`) remain `4L` escalation targets.
  - **`DSpark-2L` pilots (`DISCARDED`):** (a) PyTorch-Q4 off-policy pilot regressed `-9.0%` on live Metal (`124.3 → 113.1 t/s`); (b) Native Metal `Q8_HYBRID + ws5p` pilot (`197` train + `23` val shards, `-n 384`, `17,052` anchors) won `+4.1%` (`2.608 → 2.714 tok/step`, `4/4`) in-distribution, but regressed `-1.6%..-5.7%` (`aime25_5`/`gpqa_010` `spec-k=4`) and `-12.2%..-12.6%` (`130.5 → 114.1 t/s`, `spec-k=auto`) OOD at `1K–3K` tokens.
- **Root Cause (`DSpark-2L`):** Full `150M`-param fine-tuning on `17K` short anchors (`~8,800` params/anchor, `mlp.down_proj` shifted `4.7–5.0%` L2 norm) overfit short in-distribution prefixes and forgot broad `scale300` OOD drafting. Crucially, frozen-Prelude + `blk.17` CKA already keeps `theseus_2L` taps aligned with stock `DSpark-4L` (**`3.08 tok/step`**, **`130.5–152.9 tok/s`** greedy), eliminating the need for a second `635 MB` drafter!
- **Blog:** **UNBLOGGED** (full write-up + 5 narrative hooks in [`docs/THESEUS_2L_DSPARK_PLAN.md`](file:///Users/tima/erisinky/docs/THESEUS_2L_DSPARK_PLAN.md)).
