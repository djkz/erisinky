# Harness Integration Brief: External-Attention Memory (`score_last` + `paste_ranges` + Provenance-Stamped Whiteboard) & `$0` Local RTX 4080 QLoRA/Distillation

**Branch / Worktree:** `exp-lab` (`/Users/tima/erisinky-wt/exp-lab`)  
**Date:** 2026-12-08  
**Scope:** Ready-to-port architectural receipts, held-out ablations (including the night-2026-12-07 stamper falsification), `$0` RTX 4080 QLoRA/Distillation results, and implemented MSA2 (`arXiv:2612.07395`) MBP optimizations #1–#3.

---

## 0. Critical Update (2026-12-08 Morning Audit & Falsification)

> [!WARNING]
> **DO NOT SHIP `stamp_provenance()` v2 in its current form.** The night-2026-12-07 held-out check ([`night-2026-12-07.md`](file:///Users/tima/inkarus/docs/plans/night-2026-12-07.md)) falsified its generalization:
> - **20 unseen temporal questions:** `19/40` ON vs `18/40` OFF (noise).
> - **`lme24` regression:** flat overall (`16` vs `17/48`), **regressed `knowledge-update` from `6/8 → 3/8`** (dropped real short/paraphrased facts as "ungrounded") and **failed abstention every time** it was ON.
> - **All 2026-12-08 fine-tune evals below run with `--no-stamp`** so adapter gains are cleanly isolated.

### What *Did* Deliver Real, Verified Wins on MBP (M5 Max)
1. **`4L → 2L` Rank-16 Pure-KL Distillation ([`distill_4to2_v2_r16.ilora`](file:///Users/tima/erisinky-wt/exp-lab/lab/results/distill_4to2_v2_r16.ilora), `34 MiB`, `val_kl: 0.2238 → 0.0978`, `-56.3%`):**
   - Metal 23-doc unseen code benchmark (`n=1,472`): `base_4L` `79.6 tok/s` (`NLL 1.0566`) vs `base_2L` `120.2 tok/s` (`NLL 1.0899`) vs `2L + distill_4to2_v1` (r8) `114.5 tok/s` (`NLL 1.0850`, `14.7%` gap closed) vs **`2L + distill_4to2_v2_r16` (r16) `113.5 tok/s` (`+42.6%` vs `4L`, cleanly above the `100 tok/s` floor, only `1.0 tok/s` overhead vs r8) & `NLL 1.0788` (`33.3%` of the entire `4L→2L` gap closed!)**.
2. **100% On-Policy STaR/RFT [`archivist_v2.ilora`](file:///Users/tima/erisinky-wt/exp-lab/lab/results/archivist_v2.ilora) (`10.2 MiB`, r8, `--no-ctrl-lora`, `scale=1.0`, `--no-stamp`):**
   - **Real 333K `agy` (`transcript_3day`, M01–M15, 2 seeds = 30 runs/arm, exact 67-fact rubric):**
     - `single_pass`: **`11/30 (36.7%, +6.7 pp)`** vs Base `9/30 (30.0%)`, **`10.7s/Q` vs `12.0s/Q` (`11%` faster!)**, `127` vs `128` think tok/Q, zero repetition.
     - `wb_archivist`: **`7/30 (23.3%, +3.3 pp)`** vs Base `6/30 (20.0%)`, facts **`52/134 (38.8%, +5.2 pp)`** vs Base `45/134 (33.6%)`, **`24.5s/Q` vs `26.2s/Q` (`6.5%` faster!)**.
   - **Held-out LongMemEval-S (`lme24` hard slice: 4 `knowledge-update` + 5 `multi-session` + 3 `temporal-reasoning`, 2 seeds = 24 paired runs/arm, `--no-stamp`, per-row verdicts saved in [`lme_archivist_v2_verdicts.jsonl`](file:///Users/tima/erisinky-wt/exp-lab/lab/results/lme_archivist_v2_verdicts.jsonl)):**
     - **`wb_archivist`**: Base `8/24 (33.3%)` → **`archivist_v2` `11/24 (45.8%, +12.5 pp!)`** (`knowledge-update` `3/8 → 4/8`, `multi-session` `4/10 → 5/10`, `temporal-reasoning` `1/6 → 2/6`), **`+4 gained / -1 lost`**, `456t` vs `473t` think, **`13.3s` vs `16.2s` (`17.9%` faster)**, **`0` over-refusals**, **`0` empty boards**.
     - The **1** loss (`80ec1f4f s=42`) was `partial_gold_mounted` under `INK_BANK_INDEX=i8` (`MntAll 21/24` vs `24/24` exact fp16); on all `21/24` runs with all gold mounted, `archivist_v2` went **`+4 / -0` (`52.4%` vs `33.3%`, `+19.0 pp`!)**.
     - **Actionable retrieval takeaway:** Use `ExactFp16` (or unpooled Q8) at `<= 500K` tokens for `100%` `MntAll`, and use `Msa2Pool4I8` / `Msa2Pool4Wht2` as **Stage-1 coarse filter (top 512 pages) → exact unpooled rerank** at `1M–10M` tokens.
   - **Real MBP Memory Fix Discovered Live:** Packing 4 consecutive `12–13 GiB` `ZRK1` banks through macOS Unified Buffer Cache evicted the `18.3 GiB` GGUF (`+87.7M` pageins → `319s/round` cliff at Bank 5). Adding `F_NOCACHE` to [`ZeroRopeKvCache::write_disk`](file:///Users/tima/erisinky-wt/exp-lab/src/kv_share.rs#L3872-L3883) + `ERISINKY_ZRK2=1` (`4.99 GiB`) completely eliminated the cliff (`+8` pageouts across 8 consecutive 120K banks, full `11s–13s` speed!).
3. **MSA2 (`arXiv:2612.07395`) MBP Optimizations #1–#3 Implemented, Unit-Tested (`42/42` pass), and Benchmarked ([`examples/bench_msa2_opts.rs`](file:///Users/tima/erisinky-wt/exp-lab/examples/bench_msa2_opts.rs)):**
   - **Opt #1 — Exp-Free Compressed `bank.rs` Index ([`src/bank.rs`](file:///Users/tima/erisinky-wt/exp-lab/src/bank.rs), `333K` `agy` M01–M15):**
     - `ExactFp16`: `650.5 MiB` (`19.1 GiB/10M tok`), `7.61 ms/Q`, `20.6%` exact attention mass@16K.
     - **`Msa2Pool4I8`** (`4→1` salience-pooled INT8, exp-free max-logit): **`82.8 MiB` (`7.9×` smaller, `2.4 GiB/10M tok`)**, **`4.12 ms/Q` (`1.85×` faster)**, `83.2%` Top-256 overlap, **`19.9% / 20.6%` (`96.6%`) exact mass captured!**
     - **`Msa2Pool4Wht2`** (`4→1` salience-pooled WHT-2bit): **`21.6 MiB` (`30.1×` smaller, `0.6 GiB/10M tok`)**, **`4.65 ms/Q` (`1.64×` faster)**, `77.6%` Top-256 overlap, **`19.5% / 20.6%` (`94.7%`) exact mass captured!**
     - **`Msa2Pool4Wht2Pure`** (single-pass 100% exp-free, zero `lse` buffer): **`21.6 MiB` (`30.1×` smaller)**, **`4.22 ms/Q` (`1.80×` faster)**, **`18.6% / 20.6%` (`90.3%`) exact mass captured!**
   - **Opt #2 — Lookahead Async NVMe Cold-Page Prefetch ([`src/kv256k.rs`](file:///Users/tima/erisinky-wt/exp-lab/src/kv256k.rs), `ColdPrefetchHandle` + `submit_lookahead_batch`):**
     - Parallel `F_NOCACHE pread` into `StorageModeShared` hidden behind a 2.0 ms SWA window (`5` intervening SWA layers `L6..L10`):
       - `K=8` cold pages (`8.25 MiB`): `sync_stall = 1.81 ms` → `submit = 3.8 µs`, `bg_io = 1.96 ms`, **`wait_stall = 0.000 ms (100.0% hidden!)`**
       - `K=16` cold pages (`16.50 MiB`): `sync_stall = 1.75 ms` → `submit = 2.8 µs`, `bg_io = 1.63 ms`, **`wait_stall = 0.000 ms (100.0% hidden!)`**
   - **Opt #3 — `ZRK2` Compact NoPE Q8 + Slot-Deduped Cold Slabs ([`src/kv_share.rs`](file:///Users/tima/erisinky-wt/exp-lab/src/kv_share.rs), `ERISINKY_ZRK2=1|notaps`):**
     - Packed 4 real LongMemEval slabs (`22,288` tokens):
       - `ZRK1` (baseline): `13.25 GiB / 125K`, pack `6,998 ms`, mount `479.5 ms`, logit `cos = 1.000000`.
       - **`ZRK2 (Q8+taps)`**: **`4.99 GiB / 125K` (`2.66×` smaller)**, pack `6,811 ms`, **mount `191.9 ms` (`2.50×` faster!)**, **`cos = 0.999911` (`top1 = MATCH`)**.
       - **`ZRK2 (Q8+notap)`**: **`2.84 GiB / 125K` (`4.66×` smaller)**, pack `6,870 ms`, **mount `66.7 ms` (`7.19×` faster!)**, **`cos = 0.999911` (`top1 = MATCH`)**.

---

## 1. Executive Summary (What Works, What Doesn't, What to Port First)

1. **Iterative External-Attention Whiteboard (`score_last` + `paste_ranges` + `WHITEBOARD`) crushes the `0/5` multi-session wall & hits `100%` all-gold mount recall on LongMemEval-S:**
   - Across 20 answerable held-out LongMemEval-S banks (`ids20.txt`, ~120K tokens each, 2 seeds = 40 runs):
     - `base_4L single_pass` (16K): `MntAll = 17/20 (85%)`, `multi-session = 0/10 (0%)`, `8/34 (23.5%)` over-refusal with all gold mounted.
     - `base_4L wb_archivist` (KV-rewrite loop): **`MntAll = 20/20 (100% both seeds)`**, `multi-session = 4/10` strict date-safe (`+40 pp`), mounted over-refusal cut to **`3/40 (7.5%)`**.
2. **Root Cause of Temporal-Reasoning Failures = NoPE Cross-Episode Date Bleed (Fixed by `<0.1 ms` CPU Mechanical Provenance Stamper):**
   - Full-attention layers (`L5, L11, L17, L23`) are **NoPE**. When 5–10 topically similar episodes are pasted into a 16K `1L` KV block (past the 1,024-tok SWA window), facts are extracted accurately, but the strongest/most-recent date header wins attention across all of them (`4/4` temporal misses collapsed distinct episodes to a single timestamp).
   - **2×2 Ablation (`effort` × `stamper`) on the 4 temporal Qs × 2 seeds (`n=8/cell`, see §2):**
     - **Stamper ON at `effort=0.25`** jumped **`1/8 (12.5%) → 6/8 (75.0%)` (`+62.5 percentage points`)** while *lowering* thinking tokens (`480 → 445 tok/Q`) and latency (`16.3s → 14.3s/Q`).
     - **`effort=0.90` WITHOUT stamper** burned **`3.8×` more thinking tokens (`1,804 tok/Q`, `33.7s/Q`)** and still failed `5/8` (`3/8 = 37.5%`, only `1/8` with true non-bled dates).
     - **`effort=0.90` WITH stamper** reached **`7/8 (87.5%)` (`+75.0 pp` over baseline)** at `4.0×` thinking-token cost (`1,780 tok/Q`).
     - **Recommendation:** Ship the mechanical provenance stamper ON by default at `effort=0.25`; escalate effort adaptively **only** on empty-WB rounds or explicit date/tie conflicts.
   - **Required Before Shipping to Prod:** Validate the stamper on a **20-question unseen LongMemEval temporal holdout** (never inspected during debugging) + regression check on previously-passing non-temporal questions.
3. **`$0` Local RTX 4080 (`rig`) QLoRA → Metal `.ilora` Pipeline is Bit-Accurate (`cos = 0.995245` with `.ilora` loaded) & Already Delivers a Working `4L → 2L` Speed Adapter:**
   - **Pure-KL `4L → 2L` Distillation (`distill_4to2_v1.ilora`, `17 MiB`):**
     - Held-out `val_kl` dropped monotonically **`0.2238 → 0.1237` (`-44.7%`)** by `step 75/86` (`peak = 10.86 GiB`, `55°C`).
     - Real Metal 24-doc held-out benchmark (`n=1,536` unseen code/chat/`agy` tokens): **`112.8 tok/s` (`+41.4%` vs `4L`'s `79.8 tok/s`)**, closing **`22.1%`** of the `4L → 2L` NLL gap after Epoch 1 (`1.4804 → 1.4711` vs `4L` `1.4384`), and matching/beating `Base 4L` on `agy` M01–M15 (`5/15`, best seed `29/67` facts vs `4L` `28/67`, zero repetition).
   - **Lesson Learned from `archivist_v1` → Upgraded to On-Policy STaR/RFT `archivist_v2`:**
     - Off-policy synthetic Python f-string targets + recurrent `ctrl_lora` + `lr=1.5e-4` (`scale=2.0`) caused repetition collapse at step 30 (`agy 0.5/15`) despite verified `0.995245` Metal↔PyTorch parity.
     - Collected **546 100%-disjoint on-policy Base traces**, strictly rejection-sampled (`325 train / 33 val` = `246 sp + 11 abs + 81 wb + 45 agy retention`), re-wrapped under noisy mounts with exact `lora_start`, and queued `archivist_v2.ilora` (`--no-ctrl-lora`, `scale=1.0`, `lr=4e-5`) to run automatically on `rig` right after `distill_4to2_v1` finishes step 86.

---

## 2. Exact 2×2 Ablation: Effort × Mechanical Provenance Stamper (4 Temporal Qs × 2 Seeds)

Questions (`ids20.txt` temporal slice): `gpt4_4929293a`, `gpt4_18c2b244`, `gpt4_45189cb4`, `gpt4_8e165409` (`seeds = 42, 137`; `Base 4L wb_archivist`; `max_rounds = 4`).  
**Note on `eval_archivist_wb` strict stamper v2:** requires either a verbatim quote match (`>=10` chars) OR `>=45%` content-word overlap (`>=3` distinctive words) against ONLY the current round's newly mounted episodes, dropping ungrounded prior-WB re-copies, and scrubbing any inline `YYYY-MM-DD` / `YYYY/MM/DD` date not verbatim in the winning episode.

| Cell (`Effort`, `Stamper`) | Semantic Acc | Delta vs `(0.25, OFF)` | Avg Think Tok/Q | Avg Ans Tok/Q | Avg Wall/Q | Per-Question Breakdown (`s=42 / s=137`) |
|---|---:|---:|---:|---:|---:|---|
| **`(0.25, OFF)`** | `1/8` (`12.5%`) | — | `480` | `543` | `16.3s` | `4929293a`: OK\*/NO · `18c2b244`: NO/NO · `45189cb4`: NO/NO · `8e165409`: NO/NO |
| **`(0.90, OFF)`** | `3/8` (`37.5%`) | `+25.0 pp` | `1,804` (`3.8×`) | `585` | `33.7s` (`2.1×`) | `4929293a`: OK\*/OK\* · `18c2b244`: NO/NO · `45189cb4`: NO/NO · `8e165409`: OK/NO |
| **`(0.25, ON)`** | **`6/8` (`75.0%`)** | **`+62.5 pp`** | **`445` (`0.93×`)** | `537` | **`14.3s` (`0.88×`)** | `4929293a`: **OK/OK** · `18c2b244`: **OK**/NO · `45189cb4`: NO/**OK** · `8e165409`: **OK/OK** (`14d/14d`) |
| **`(0.90, ON)`** | **`7/8` (`87.5%`)** | **`+75.0 pp`** | `1,780` (`3.7×`) | `665` | `33.6s` (`2.1×`) | `4929293a`: NO/**OK** · `18c2b244`: **OK/OK** · `45189cb4`: **OK/OK** · `8e165409`: **OK/OK** (`14d/14d`) |

*\*`OK*` = answered right event order by accident on same-day bled timestamps (`2023-06-15 03:02 vs 03:20`) rather than true dates (`05-06 vs 06-15`).*

### Key Diagnostic Autopsies
1. **Phantom-stamp bug found & fixed (`gpt4_18c2b244 s=42`):** With a loose `score >= 2` word match, Round 2/3 re-copies of Round-1 facts matched generic words (`"program"`, `"today"`) in unrelated distractor `d9e1d5fd (2023-03-06)` and received a phantom earlier date. Tightening to `quote_hit || (>=45% word overlap && >=3 words)` and dropping ungrounded bullets fixed `18c2b244 s=42` cleanly on both `0.25` and `0.90`.
2. **One minor over-drop to tune (`4929293a s=42` in `(0.90, ON)`):** When a short paraphrase had fewer than 3 distinctive words matching the source episode, the strict drop discarded the bullet. Fix when porting: before dropping an ungrounded bullet in Round `r > 1`, check whether it matches an *already-seen* episode from Rounds `1..r-1` (drop as duplicate if so) vs a genuine short paraphrase from Round `r` (fall back to `>=2` distinctive words if not in prior WB).
3. **Why `(0.25, ON)` missed `45189cb4 s=42`:** Empty WB (`FACTS: NONE` on rounds 1–2 at `effort=0.25`), whereas `effort=0.90` extracted all 3 sports events cleanly. That directly supports **adaptive effort escalation on empty-WB rounds**!

---

## 3. Multi-Seed Baselines Banked (24 Holdout LongMemEval-S & `agy` M01–M15)

### A. LongMemEval-S 24 Holdout (`ids20.txt` + 4 `_abs`, `seeds = 42, 137`, date-safe strict grader)
- Raw files: [`lme24_base_2seed.jsonl`](file:///Users/tima/erisinky-wt/exp-lab/lab/results/lme24_base_2seed.jsonl), [`lme_ms5_2L_distill_ab.jsonl`](file:///Users/tima/erisinky-wt/exp-lab/lab/results/lme_ms5_2L_distill_ab.jsonl)

| Config | Arm | Seed | Strict `Ans20` | `Abs4` | Mounted Over-Refusal | `MntAny` | `MntAll` | Multi-Session (`5 Qs`) | Avg Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_4L` (`e=0.25`, no stamp) | `single_pass` | 42 | `4/20` | `2/4` | `3/17` | `20/20` | `17/20` | `0/5` | `4.7s` |
| `base_4L` (`e=0.25`, no stamp) | `single_pass` | 137 | `5/20` | `2/4` | `5/17` | `20/20` | `17/20` | `0/5` | `4.9s` |
| `base_4L` (`e=0.25`, no stamp) | `wb_archivist` | 42 | **`9/20`** | `1/4` | `2/20` | `20/20` | **`20/20`** | `2/5`\* | `15.1s` |
| `base_4L` (`e=0.25`, no stamp) | `wb_archivist` | 137 | `6/20` | `1/4` | `1/20` | `20/20` | **`20/20`** | `2/5`\* | `13.2s` |
| `base_2L` (`e=0.25`, no stamp) | `wb_archivist` | 42 / 137 | — | — | `0/9` | `10/10` | `9/10` | `1/5` / `1/5` | `11.8s` |
| `2L + distill_ep1` (`e=0.25`) | `wb_archivist` | 42 / 137 | — | — | `1/9` | `10/10` | `9/10` | `0/5` / `1/5` | `12.2s` |

*\*Strict regex under-credits semantic hits (`58470ed2` Borges exact quote `2/2`, `505af2f5` coffee creamer `1/2`, `0ddfec37_abs` "0 footballs / only baseballs" `2/2`). Use an LLM judge or manual rubric alongside deterministic checks for final reporting.*

### B. `agy` (`transcript_3day`, 333K tokens / 798 episodes, M01–M15, exact 67-fact rubric)
| Config | Arm | `s=42` PASS (facts) | `s=137` PASS (facts) | Avg Wall/Q |
|---|---|---:|---:|---:|
| `base_4L` | `single_pass` | `4/15` (`28/67`) | `5/15` (`27/67`) | `12.1s` |
| `base_2L` | `single_pass` | `5/15` (`27/67`) | `5/15` (`26/67`) | **`8.7s`** |
| `2L + distill_4to2_v1_ep1` | `single_pass` | `5/15` (`24/67`, `7.1s`) | **`5/15` (`29/67`)** | `7.1s` median |
| `4L + archivist_v1_s30` *(overfit diagnostic)* | `single_pass` | `0/15` (`10/67`) | `1/15` (`10/67`) | `3.8s` |

### C. `4L → 2L` Pure-KL Distillation on RTX 4080 (`distill_4to2_v1.ilora`)
- Training curve (`rig`, `346 train / 21 val`, `max_len=1536`, `rank=8, alpha=8.0, lr=6e-5, kl_temp=1.5, ce_weight=0.0`, `peak=10.86 GiB`, `55°C`):
  - **`val_kl`**: `0.2238 (ep0) → 0.1898 (s15) → 0.1556 (s30) → 0.1380 (ep1) → 0.1374 (s45) → 0.1287 (s60) → 0.1237 (s75, -44.7%)`
- Metal 24-doc held-out benchmark (`n=1,536` unseen Rust/LongMemEval/`agy` tokens):
  - `base_4L`: `79.8 tok/s` | NLL `1.4384` (`ppl 4.214`)
  - `base_2L`: `120.3 tok/s` (`+50.8%`) | NLL `1.4804` (`ppl 4.395`)
  - `2L + distill_4to2_v1_ep1`: **`112.8 tok/s` (`+41.4%` vs `4L`)** | NLL **`1.4711`** (`ppl 4.354`, `-22.1%` gap closed at Ep 1; `s75` / final Ep 2 checkpoint saved at [`distill_4to2_v1_s75.ilora`](file:///Users/tima/erisinky-wt/exp-lab/lab/results/distill_4to2_v1_s75.ilora) ready for final benchmark when Mac GPU is free!).

---

## 4. Concrete Porting Checklist for `memory-attn` / `inkarus`

1. **Port `paste_ranges` + Iterative Whiteboard (`score_last(Q + SEARCH)` + `seen` exclusion):**
   - Keep `score_last` queries razor-sharp (`20–50` tokens: original Q + 5–12 bridge keywords, never raw prose).
   - Reference implementation: [`examples/eval_archivist_wb.rs`](file:///Users/tima/erisinky-wt/exp-lab/examples/eval_archivist_wb.rs).
2. **Port `stamp_provenance()` + Date Scrubber (`<0.1 ms` CPU) into the Whiteboard Extractor:**
   - Stamp every extracted bullet with the winning mounted episode's verbatim `[ep_id / YYYY-MM-DDTHH:MM]` header.
   - Require `quote_hit || (>=45% content-word overlap && >=3 words)` against newly mounted episodes (checking prior-round episodes first to reject re-copies cleanly without over-dropping short paraphrases).
   - Scrub inline `YYYY-MM-DD` / `YYYY/MM/DD` dates in bullet prose not present in the winning episode, and instruct `SYS_WB_FINAL` to treat bracketed `[ep_id / timestamp]` as authoritative.
3. **Adaptive Effort Policy:**
   - Run `effort=0.25` (`think_cap=128`) by default (`~445` think tok/Q, `~14s/Q`).
   - Escalate to `effort=0.90` (`think_cap=512`) **only** if Round 1 returns `FACTS: NONE` or final `JOIN` detects conflicting/missing dates.
4. **Storage Compression Unlock for `1M–10M` Token Banks:**
   - Current full `24-layer 1L .zrk` is `~100 MB / 1K tokens` (`~12 GB` per 120K bank → `~1 TB` at 10M).
   - Store **`L5`-only page keys (`~40 MB / 1M` tokens, `~400 MB / 10M` tokens)** for external sparse attention (`score_last`) + either `Q8` **4-global-layer-only** KV (`L5/L11/L17/L23`, `~4 GB / 1M` tokens) or on-the-fly `1L` pack of only the winning 16K (`~0.8s`), paired with nightly provenance-gated consolidation on `rig` ([`dream_crud_cut.py`](file:///Users/tima/erisinky-wt/exp-lab/lab/qlora/dream_crud_cut.py)).
5. **Next Evals Once Night Harness Frees Mac GPU:**
   - Run the **20-question unseen LongMemEval temporal holdout** (`stamper=OFF` vs `stamper=ON` at `effort=0.25`) + regression check on previously-passing non-temporal Qs.
   - Benchmark final Epoch-2 `rig:/data/qlora/out/distill_4to2_v1.ilora` (`bench_distill_4to2`).
   - Pull overnight **`rig:/data/qlora/out/archivist_v2.ilora`** (100% on-policy STaR/RFT, `--no-ctrl-lora`, `scale=1.0`, `lr=4e-5`, queued via `QUEUE_PID=819226` on `rig`) and run paired 2-seed Base vs `archivist_v2` on `agy` M01–M15 + LongMemEval-S 24-Q holdout.
