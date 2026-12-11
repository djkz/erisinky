# `exp-lab` Experiment Catalog & Constraints

Review doc covering engine/training experiments for **`TML-d24-varloop-research` (`Q8_HYBRID`, M5 Max 48 GB)** + **`rig` (RTX 4080 16 GB, `/data` 1.4T)** on worktree branch **`exp-lab`**.

> **Canonical Companions:**
> * **Permanent Blog-Worthy Self-Reference (All 32 Wins + Failures):** [`/Users/tima/erisinky/docs/EXPERIMENTS_ARCHIVE.md`](file:///Users/tima/erisinky/docs/EXPERIMENTS_ARCHIVE.md)
> * **Oracle & Harness Ledger + RSI Fault Registry:** [`oracle_bench/EXPERIMENT_AND_RSI_LEDGER.md`](file:///Users/tima/erisinky-wt/exp-lab/lab/oracle_bench/EXPERIMENT_AND_RSI_LEDGER.md)
> * **Machine-Readable Debrief Log:** [`oracle_bench/DEBRIEF_LEDGER.jsonl`](file:///Users/tima/erisinky-wt/exp-lab/lab/oracle_bench/DEBRIEF_LEDGER.jsonl)
> * **Mandatory Science Template (Active Since 2026-12-11):** Every new experiment MUST record (1) **Hypothesis**, (2) **Eval**, (3) **Result**, (4) **Root Cause for Not Hitting It**, and (5) **Status Marker** (`MERGED (<commit>)` | `DISCARDED (<date>, <reason>)` | `IN_PROGRESS`).

> **Branch & Eval Rules**
> * **Current Trunk Status (2026-12-11):** `erisinky` `fork/main @ 34762f4` (merged `dspark-harvest`, `ride-costs`, `scale300`, `V-Skip+Renorm NaN-safe + INT8 Far-K`, `AdaptiveK`); `exp-lab @ c38f51c` (`onto-oracle-core v0.12.x`); `inkarus` `p0-skeleton @ cc0e68e`; `theseus-2l @ 53a9c11` (active 2L–4L training).
> * **What the 6/6 POC set can and cannot measure:** `6 Train / 6 Holdout` (`~2,300` holdout tokens, `1,140` anchors) is valid for **per-token DSpark acceptance (`tok/step`)** and pipeline verification, **NOT for binary accuracy** (Exp 2, 4, 5). Any accuracy claim requires **≥ 20 problems × 2 seeds** before trusting a delta.
> * **Thermal hygiene:** All wall-clock `tok/s` A/Bs must run **interleaved (`A/B/A/B`)** on an otherwise idle Mac GPU, since thermal swings shift `tok/s` by 10–15%.

---

## 0. Triage Summary — `MERGED` / `ACTIVE_UNWIRED` / `PARKED` / `DISCARDED`

### ✅ `MERGED` (Live on Trunk)
* **Exp 1c — Lossless DSpark (`varloop-mtp-scale300-best-acc.safetensors`) — STATUS: `MERGED (erisinky @ 15db9b9)`:** Promoted to default [`models/varloop-mtp.safetensors`](file:///Users/tima/erisinky/models/varloop-mtp.safetensors) (`sha256:48520360`). Proven **`+3.50%` `tok/step`** (`+2.27%` clean 3-take median `tok/s`) on `4L` and **`+2.12%` `tok/step`** on `5L`, all 4 unseen categories positive, `12/12` bit-exact lossless.
* **Exp 3 — Multi-Stream Ride-Along (`step_ride` / `step_many_with`) — STATUS: `MERGED (engine bfe7581 / inkarus engine-inkling) · ACTIVE_UNWIRED (SWE slices)`:** Built and verified (`0.89–0.91×` Main speed with 1 rider, `K + 1 + riders <= 8`); queued for SWE slice A/B in `keep_or_drop_schedule.md` (`I3`).

### ⚠️ `ACTIVE_UNWIRED` (Proven Win — Queued for Integration & Re-Measurement)
* **Exp 7 & 7b — Archivist 2-Hop (`91.7%` vs `66.7%`) + KV-Rewrite Iterative Whiteboard (`wb_archivist`: `37.5% → 93.8%` 125K Multi-Session Gold Mounted, `6/15` vs `4/15` `agy15`) — STATUS: `ACTIVE_UNWIRED (exp-lab @ 977e81b)`:** Proven on `exp-lab`, never ported into `inkarus/plugins/memory-attn`. Scheduled as Priority `M1` in `keep_or_drop_schedule.md` alongside the `onto-oracle` memory bridge (`17/17` LongMemEval-S).

### ❌ `DISCARDED` (Falsified / Refuted — Do Not Revisit)
* **Exp 2 — Span-Level `4L ↔ 5L` Escalation (`5L+...+l17_ctrl`) — STATUS: `DISCARDED (2026-12-07, McNemar p=1.00, -6.7% tok/s)`:** Early-stopped after **26 completed pairs (`52` interleaved runs)** on AIME25 + MATH L4/L5:
  * **Hypothesis:** Escalating uncertain spans to `5L` rescues hard math/reasoning problems.
  * **Eval:** 26 interleaved pairs (`plain_4L` vs `span_4L5L`) on AIME25 + MATH L4/L5.
  * **Result:** `plain_4L` **`20/26` (`76.9%`)** vs `span_4L5L` **`21/26` (`80.8%`)** — **identical `20/21` (`95.2%`) non-truncated accuracy**; `-6.7%` `tok/s` (`86.47 → 80.65`, `avgL = 4.228`), incompatible with `step_ride`.
  * **Root Cause:** 100% of discordant flips (`1` vs `2`) were artificial `8,192`-tok cap truncation jitter (`McNemar p = 1.00`, `0` finite rescues). Proved graceful thinking-close / Zero Invented Caps is the real fix, while plain `4L` stays default.

### ⏸️ PARKED / FUTURE WORK (Real Upside, Later Phase or Blocked)
* **`rig` 16 GB RTX 4080 Fast 3L Worker (`Famelos-Hive-Q4-RWHT128`):** External reference [famelos.com/inkling-hive/inkling-consumer-q4.html](https://famelos.com/inkling-hive/inkling-consumer-q4.html) (Zack Frank, Dec 7 2026; HF `godspede/Inkling-2-Mini-Hive-GGUF`, GH `inkling-llama-hive`) demonstrates a **`13.78 GiB` pure-4-bit rotated quant (`RWHT128`: `IQ4_NL` Core, `IQ4_XS` outer gate/up, `IQ4_NL` down, `Q6_K` attn)** cutting BF16 KL `-58.5%` vs stock `IQ4_NL` (`0.00465`, `80/80` top-1, `94.5%` GSM8K, `85.4%` HumanEval+ @ `effort=0`) running **`~103 tok/s @ 8K` / `63 tok/s @ 128K` / `52 tok/s @ 256K`** on 16 GB VRAM (simulated on 3090 Ti; expect `~78–85 tok/s` on 4080 717 GB/s) with `2.3–2.6 GiB` VRAM free via:
  1. **Split-Brain Coda Offload:** Independently confirms our `expert_hist.rs` routing asymmetry — Prelude scatters broadly (`top8=21.8%` @ `blk.04`), Coda (L18–L23) concentrates on a tiny hot set (`4.7–6.9×` fewer PCIe misses when offloading 4–6 Coda layers instead of Prelude; Core active working set `47.9%` code / `37.2%` prose matching our `top64 = 91–95%`).
  2. **`RWHT128` 3-bit inversion lesson:** Rotating 3-bit (`IQ3_S`) *hurts* KL (`0.00667 → 0.00739`); stay pure 4-bit when applying Hadamard rotation.
  3. **Zero-code PCIe DMA & KV flags:** `--load-mode none` (pinned `CUDA_Host` RAM -> ~2× offloaded speed), `INKLING_KV_TYPE_SWA=q4_0` (`+176 MiB` VRAM, 50%-depth needle pass @ 230K), `p45-dedup` (1 physical MoE cache per looped layer, not 3 copies), and cache-aware draft block size `B`.
  4. **Practical use for us:** Lets `rig` (16 GB 4080) serve a fast stock 3L Inkling 2 Mini batch/sidecar worker without needing `128→64` expert pruning; also a clean blueprint if we ever quantize `varloop` to 4-bit for `rig` or dual-resident Mac runs (Mac stays `Q8_HYBRID` 18.3 GiB as primary).
* **Exp 5 — Margin-Weighted Cross-Loop Self-Distillation (`4L → 3L`):** Blocked on wiring MoE expert LoRA into `encode_verify_layer` ([src/engine.rs](file:///Users/tima/erisinky-wt/exp-lab/src/engine.rs#L4880-L4926)) — or test attention/controller-only LoRA later.
* **Exp 6 (Scoped) — Early Reasoning-Spiral Detector (`rig` → Mac CPU):** Only genuinely new classifier candidate worth trying later.
* **`128 → 64` Permutation-Aligned Expert Merging (`HC-SMoE` / `MC-SMoE`):** Parked (lower priority now that `Famelos-Hive-Q4-RWHT128` fits 16 GB `rig` at full 128 experts; still interesting later if we specifically want `Q8_HYBRID` `varloop` at `~10 GiB` on `rig`). Must pass ≥ 20 tasks × 2 seeds; never prune the Mac's 128 experts.
* **2-Layer Look-Ahead Sketch Prefetch for `--kv-disk`:** Only needed if context ever spills past Mac RAM.

### ❌ DO NOT DO (Eliminated — Do Not Revisit)
| Dead-End | Exact Reason Eliminated |
|---|---|
| **Rigid Pinned-8 Micro-Agents (Exp 4)** | Measured via `examples/expert_hist.rs` (`552,960` slots): Top-8 carries only **`35.8%` All / `38.0%` Code** (min `21.8%` @ `blk.04`), throwing away `>62%` of routing mass + blocked by per-row masking & verify MoE LoRA. |
| **Stacking Span `5L` (`+l17_ctrl`) Mid-Step With `step_ride`** | `step_ride` explicitly refuses `+l17_ctrl`, mismatched rider depths, and `AdaptiveK`. Must park riders at span boundaries. |
| **Per-Token `emargin` Depth Switching Under DSpark** | Incompatible with DSpark `K+1` batch verify; old harness also showed per-token `emargin` was a dead end on AIME25 (`6/10` vs `8/10`). |
| **Floodgates Token-Level (`1L → 4L`) Speculation on 128-Expert MoE** | `T=4` fans out to `~27–29` experts (`3.69 GB/sweep`, `12.10 GB` miss refill) → needs `p ≈ 83%` just to break even vs plain `B=1` (`0.78×` measured). |
| **Wavefront Staggered Loop Pipelining Across Agents** | M5 Max L2/SLC (`~48–96 MB`) cannot hold `150–770 MB` layers across passes; loses `4×` batching on prelude/coda/`lm_head` (`0.80–0.86×` slower). |
| **Per-Layer MoE Routing/Masking on Apple Neural Engine (ANE)** | GPU router takes `~15 µs` in-buffer; CoreML/ANE IPC costs `300–1,000 µs` × 60 visits (`+18–60 ms`/tok) and shares the same RAM bus. |
| **Redundant `blk.17` Depth MLP / CoreML ANE Wrapper** | `varloop_think_effort_l17.f32` already routes from `blk.17`, and a 1–5M MLP runs in µs on CPU with zero CoreML dependency. |
| **Rotating Out / Evicting Base Experts Inside Top-8 Router** | Causes router collapse + long-tail "plot-twist" lobotomy for `<0.8%` VRAM saved per expert; on 48 GB Mac all 128 experts cost `0%` extra decode bandwidth. |
| **Uniform `5L` as Self-Distillation Teacher** | Uniform `5L` over-iterates easy tokens; any future cross-loop teacher must use `4L` or margin-gated `5L` rescues (`w_t = 0` when `5L` margin drops). |
| **Optimistic DSpark Pre-Training on `rig` Without Mac Taps** | DSpark reads 4 internal DFlare hidden-state taps `[4, L, 2304]`; must harvest real traces from Mac (`harvest-dspark`). |
| **Replacing Stock NVIDIA Driver on `rig` With `nvdriver`** | Untested on Ada/RTX 4080 desktop + Wayland; multi-GPU P2P unlocks don't help a single 4080. |

---

## 1. Tiny POC Dataset (`lab/poc_bench.json` — For DSpark Pipeline & Per-Token Acceptance Only)

| Domain | Train (`lab/train_prompts.txt`) | Holdout (`lab/holdout_prompts.txt`) |
|---|---|---|
| **Code / SWE (2+2)** | `lcb_E0_3811` (easy), `lcb_M0_3737` (med) | `lcb_E1_3753` (easy), `lcb_M1_3779` (med) |
| **Math (2+2)** | `m500_L3_0` (L3 Alg), `m500_L5_0` (L5 Geom) | `m500_L3_3` (L3 NT), `m500_L5_4` (L5 C&P) |
| **Domain — Rust + GPU/Systems (2+2)** | `parse_duration` + unit tests; M5 roofline math | `SwaRing<T>` + unit tests; Pinned-8 MoE + SQL B-tree |

---

## 2. Experiment Matrix

### Exp 0b — Metal ↔ PyTorch DSpark Parity Check (`PASSED`)
* Compared Metal `harvest-dspark --dump-draft --dspark-bf16` against PyTorch `dspark_model.py` on `rig` (62 anchors × K=4).
* **Real bug caught before training:** `output.weight` is padded to `201,024` rows, while `inkling2_loop.vocab_size_unpadded = 200,058`. Slicing `lm_head[:200058]` fixed all 4 steps to BF16/Q8_32 noise floor:
  * Step 0: **100.00%** top-1 agree (`MAE = 0.0384`)
  * Step 1: **98.39%** (`MAE = 0.0403`)
  * Step 2: **95.16%** (`MAE = 0.0432`)
  * Step 3: **98.39%** (`MAE = 0.0343`)

---

### Exp 1 — Lossless DSpark Fine-Tuning on `rig` (`STRONGEST BET — 6-PROMPT POC PASSED`)
* **Hypothesis:** `varloop-mtp.safetensors` is under-calibrated for the exact runtime policy (`4L+ws5p+loopcd:0.25`, whether due to tap depth, `ws5p` pruning, or `LoopCD`). Retraining on `rig` (`2,714 pred/s`, `4.30 GiB` VRAM, gaming watchdog active) against real policy taps + top-64 post-softcap logits raises `tok/step` acceptance with **zero accuracy risk** (100% lossless verification).
* **6-Prompt POC Results (`2,280` train anchors, `~14 s` on RTX 4080, `--lr 2e-5`):**
  * **Unseen 6-Holdout Val Loss (`1,140` anchors):** `2.0456` (stock) → **`1.7343`** (ep 1, promoted, **`-15.2%`**); ep 3 `greedy_exp_acc` rose `2.200 → 2.226` (`step0: 77.72% → 79.04%`).
  * **Live Lossless Mac Holdout (`2,304` tokens, `4L+ws5p+loopcd:0.25+dspark`, `spec_k=4`, `temp=0`):**
    * Stock `varloop-mtp.safetensors`: **`818` steps** (`2.817 tok/step`)
    * POC Tuned `varloop-mtp-poc.safetensors` (ep 1): **`812` steps** (**`2.837 tok/step`**, `-6` steps, won 4/6 unseen prompts; unseen Rust `SwaRing` `119 → 115` steps, `+3.4%`).
    * Lossless `--check`: **6/6 exact `384` tokens**, identical drafter context hashes.
    * Download back from `rig`: `606 MB` in `5 s` (`107.2 MB/s`).
* **Next step for a real win:** 6 prompts (`2,280` anchors) only proves the pipeline and non-regression on holdout (train memorized to `3.97/4.0` by ep 3). The real run must harvest **broad replay (50–200+ diverse coding, math, prose, and repo prompts)** and verify interleaved `A/B/A/B` `tok/s` + held-out acceptance.

---

### Exp 2 — Span-Level `4L → 5L` Escalation (`READY — MUTUALLY EXCLUSIVE WITH RIDE-ALONG`)
* **Hypothesis:** Escalating whole spans to `5L` on sustained L17 uncertainty via `set_loops(5)` ([src/api.rs](file:///Users/tima/erisinky-wt/exp-lab/src/api.rs#L981)) stays compatible with DSpark batch verify (unlike per-token `emargin`, which was a dead end in the old harness).
* **Compatibility constraint:** `step_ride` refuses `+l17_ctrl` ("changes main's depth inside the call") and requires all riders to match Main's depth with fixed `spec_k` (not `AdaptiveK`). **Policy choice:** either **park/cut ride-along riders at span boundaries** when Main enters a `5L` span, or treat Exp 2 and Exp 3 as mutually exclusive modes.
* **Eval requirement:** Needs **≥ 20 problems × 2 seeds** (not the 6/6 POC set) to trust any accuracy delta.

---

### Exp 3 — Multi-Stream Ride-Along (`step_ride` / `bench-ride`) (`MEASURED BASELINE EXISTS`)
* **Constraints & trade-off (corrected):**
  * Block limit: `K + 1 + riders <= 8` rows per verify block (so `K=3` allows at most `4` riders; `K=4` allows at most `3`).
  * **Measured baseline:** Main runs at **`0.89–0.91×`** solo speed with 1 rider.
  * **Direction of DSpark acceptance trade-off:** Each rider receives **1 token per Main verify step**. Higher DSpark acceptance (Exp 1) makes **Main finish in fewer steps (faster Main)**, which gives **riders fewer tokens per Main token (slower rider progress relative to Main)** — it is a trade-off between Main latency and rider throughput, not a win for both.
  * Must run at fixed depth + fixed `spec_k` (no `+l17_ctrl` mid-step; park riders during any `5L` span).

---

### Exp 4 — Pinned-8 Coding/Math Micro-Agent (`KILLED BY HISTOGRAM GATE`)
* **Go/No-Go Diagnostic (`examples/expert_hist.rs`, 4L, 12 unseen Holdout prompts × 96 tok = `552,960` routing slots):**
  * **All 12 Holdout:** `top8 = 35.8%` (min `21.8%` @ `blk.04` / max `57.7%` @ `blk.17`), `top16 = 52.4%`, `top24 = 63.5%`, `top32 = 71.8%`, `top64 = 91.1%`
  * **Code + Domain (6):** `top8 = 38.0%` (min `23.8%` / max `58.8%`), `top16 = 55.2%`, `top24 = 66.6%`, `top32 = 75.1%`, `top64 = 93.2%`
  * **Math (4):** `top8 = 43.7%`, `top16 = 60.8%`, `top24 = 72.0%`, `top32 = 79.8%`, `top64 = 95.4%`
  * **Cross-domain (`Code Top-K` on Math):** `Code Top-8 = 37.5%`, `Code Top-16 = 53.4%` (strong shared coding/math core).
* **Verdict — KILL Rigid Pinned-8:** Top-8 only captures `35.8%–38.0%` of routing mass (throwing away `>62%`, up to `78%` on `blk.04`). Not worth fighting per-row masking or MoE LoRA blockers.
* **Unexpected side finding (parked for later):** **Top-64 (half of the 128 experts)** retains **`91.1%` All / `93.2%` Code / `95.4%` Math** routing mass (`97.9%` on `blk.17`!), shrinking `Q8_HYBRID` from `18.3 GiB → ~10.0 GiB` (fits inside `rig`'s `15.6 GiB` RTX 4080 at full `Q8_HYBRID` precision without dropping to `Q3_K_XL`). Worth revisiting only if we ever want a standalone Inkling worker on `rig`.

---

### Exp 5 — Margin-Weighted Cross-Loop Self-Distillation (`4L → 3L`) (`BLOCKED`)
* **Blocker:** `encode_verify_layer` ([src/engine.rs](file:///Users/tima/erisinky-wt/exp-lab/src/engine.rs#L4880-L4926)) applies attention/linear LoRAs (`qkv`, `wo`) but **ignores MoE expert LoRAs** (`k_moe_u_gu_p`/`k_moe_u_dn_p`), which matches `r3_s020` having `has_moe_lora = false`.
* **Training hygiene if unblocked (or tested on attention/controller LoRA only):** Margin-gain token weights + passing-test trajectory filter + held-out promotion gate (`≥ 20` tasks × 2 seeds + continuous `AgenticBPB`) + untouched lockbox.

---

### Exp 6 — Tiny `rig`-Trained Classifiers (`SCOPED DOWN`)
* **Dropped as redundant:** A `blk.17` depth-routing MLP duplicates existing `varloop_think_effort_l17.f32`, and a 1–5M MLP runs in microseconds on CPU (CoreML/ANE adds a runtime dependency for zero gain).
* **Genuinely new candidate worth keeping:** **Early reasoning-spiral detector** on the first 500–1,500 thinking tokens (plus optional text-based `.zrk` router / Sheriff diff pre-filter if needed later).

---

## 3. Clean Combination Architecture (Respecting `step_ride` Constraints)

```text
Normal 4L Span:    Main (4L+ws5p+LoopCD + Exp 1 tuned DSpark, fixed K) + optional Exp 3 step_ride riders at 4L
Hard 5L Span:      Park/pause riders at span boundary -> Main escalates to 5L (Exp 2) -> resume riders on return to 4L
Background (rig):  Continuous Exp 1 DSpark fine-tuning on broad replay + repo traces (gaming watchdog ON)
```

---

## 4. Live POC & Broad-Replay Results (`4L+ws5p+loopcd:0.25+dspark`, `temp=0`, `spec_k=4`)

### A. 6-Prompt Tiny POC (`2,280` train anchors → 6 Unseen Holdout, `2,304` tokens)

| Run | Drafter | Holdout Val Loss ↓ | Holdout Steps ↓ | Mean `tok/step` ↑ | Lossless `--check` |
|---|---|---:|---:|---:|---|
| **Exp 0 (Base)** | `varloop-mtp.safetensors` | `2.0456` | `818` | `2.817` | exact baseline |
| **Exp 1a (6 prompts)** | `varloop-mtp-poc.safetensors` (ep 1) | **`1.7343`** (`-15.2%`) | **`812`** (`-6`) | **`2.837`** (`+0.7%`) | **6/6 PASS** |

### B. 48-Prompt Broad Replay (`17,771` train anchors, ~90 s on RTX 4080 → 12 Unseen Holdout, `3,072` tokens)

| Run | Drafter | 12-Shard Val Loss ↓ | Val `exp_acc` ↑ | Holdout Steps ↓ | Mean `tok/step` ↑ | Lossless `--check` |
|---|---|---:|---:|---:|---:|---|
| **Exp 0 (Base)** | `varloop-mtp.safetensors` | `2.8798` | `1.7930` | `1,241` | `2.475` | exact baseline |
| **Exp 1b (48 prompts)** | `varloop-mtp-broad-best-acc.safetensors` (ep 1) | **`2.3549`** (`-18.2%`, ep0 `-19.6%`) | **`1.8373`** (`+2.47%`) | **`1,206`** (`-35`) | **`2.547`** (**`+2.90%`**) | **12/12 PASS** |

**Per-category unseen Holdout `tok/step` (`Base → Tuned`):**
* **Code (4 unseen LCB):** `451 → 435` steps | `2.271 → 2.354 tok/step` (**`+3.68%`**)
* **Math (4 unseen MATH-500):** `347 → 331` steps | `2.951 → 3.094 tok/step` (**`+4.83%`**)
* **Domain (2 unseen Rust/Systems):** `173 → 169` steps | `2.960 → 3.030 tok/step` (**`+2.37%`**)
* **General (2 unseen Travel/FR-DE Translation):** `270 → 271` steps | `1.896 → 1.889 tok/step` (`-0.37%`, effectively zero regression)

### C. 300-Prompt Scaled Broad Replay (`~105K` train anchors, `8.3 min` on RTX 4080 → 12 Unseen Holdout, `3,072` tokens, Clean Interleaved 3-Take `A/B/A/B/A/B`)

| Run | Drafter | 12-Shard Val Loss ↓ | Val `exp_acc` ↑ | Holdout Steps ↓ | Mean `tok/step` ↑ | Median `tok/s` (3 takes) ↑ | Lossless `--check` |
|---|---|---:|---:|---:|---:|---:|---|
| **Exp 0 (Base)** | `varloop-mtp.safetensors` | `2.8798` | `1.7930` | `1,241` | `2.475` | `64.31` `[70.78, 63.99, 64.31]` | exact baseline |
| **Exp 1b (48 prompts)** | `varloop-mtp-broad-best-acc.safetensors` | `2.3549` (`-18.2%`) | `1.8373` | `1,206` (`-35`) | `2.547` (`+2.90%`) | — | **12/12 PASS** |
| **Exp 1c (300 prompts)** | `varloop-mtp-scale300-best-acc.safetensors` | **`2.2239`** *(ep0 `2.2007`, `-23.6%`)* | **`1.8618`** (`+3.84%`) | **`1,199`** (`-42`) | **`2.562`** (**`+3.50%`**) | **`65.77`** (**`+2.27%`**) `[68.51, 65.30, 65.77]` | **12/12 PASS** |

**Per-category unseen Holdout `tok/step` (`Base → Exp 1c Tuned` — ALL 4 categories positive!):**
* **Code (4 unseen LCB):** `451 → 434` steps | `2.271 → 2.359` (**`+3.92%`**)
* **Math (4 unseen MATH-500):** `347 → 331` steps | `2.951 → 3.094` (**`+4.83%`**)
* **Domain (2 unseen Rust/Systems):** `173 → 167` steps | `2.960 → 3.066` (**`+3.59%`**)
* **General (2 unseen Travel/FR-DE Translation):** `270 → 267` steps | `1.896 → 1.918` (**`+1.12%`**)

*(Interleaved thermal steady-state Take 2 & Take 3 both confirmed the real wall-clock win: `63.99 → 65.30` `+2.05%` and `64.31 → 65.77` `+2.27%`. Checkpoint saved at `/Users/tima/erisinky-wt/exp-lab/lab/results/varloop-mtp-scale300-best-acc.safetensors` and `rig:/data/dspark/varloop-mtp-scale300-best-acc.safetensors`.)*

### D. `5L` Cross-Depth Transfer Check (`5L+ws5p+loopcd:0.25+dspark`, `12` Unseen Holdout, `3,072` tokens)
* **Stock `varloop-mtp.safetensors`:** `1,207` steps (`2.545 tok/step`)
* **`4L`-trained `varloop-mtp-scale300-best-acc.safetensors`:** **`1,182` steps (`2.599 tok/step`, `-25` steps = `+2.12%` lossless, 12/12 bit-exact)** — ALL 4 categories positive (`Code +2.15%`, `Math +2.01%`, `Domain +4.20%`, `General +1.10%`). Safe for `5L` spans without separate `5L` retraining.

---

## 5. Exp 7 — Archivist 2-Hop Recall A/B/C (`24` Real `memory.db` Questions × `2` Seeds = `48` Evals/Arm)

Mounted 5 real episodes per question (`[Gold_A, Dist_1, Dist_2, Dist_3, Gold_B]`, `~4.1K` tokens, placing `Gold_A` outside the 1,024-tok SWA window), evaluated single-load via [`examples/eval_batch_api.rs`](file:///Users/tima/erisinky-wt/exp-lab/examples/eval_batch_api.rs) using `4L+ws5p+dspark+loopcd:0.25` + `varloop-mtp-scale300-best-acc.safetensors` ([`lab/results/archivist_24x2.json`](file:///Users/tima/erisinky-wt/exp-lab/lab/results/archivist_24x2.json)).

| Arm | Mode | **FULL 2-Hop** | FactA (outside SWA) | FactB (inside SWA) | 1-Fact Only | Neither | Avg Gen | Avg Time | Speed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Direct (no-think)** | Direct prompt (`<\|content_text\|>`) | **32/48 (66.7%)** | 34/48 (70.8%) | 40/48 (83.3%) | 10 | 6 | 141.8 tok | 1.60s | 88.6 tok/s |
| **Direct + Thinking** | `effort=low` + `+dyn_think` | **37/48 (77.1%)** | 38/48 (79.2%) | 46/48 (95.8%) | 10 | 1 | 501.7 tok | 5.52s | 90.8 tok/s |
| **Archivist (no-think)** | `EVIDENCE → JOIN → ANSWER` | **44/48 (91.7%)** | **46/48 (95.8%)** | **46/48 (95.8%)** | **4** | **0** | 314.8 tok | **3.22s** | **97.8 tok/s** |

* **By category (Direct → Direct+Think → Archivist):**
  * `join_math`: `68.8%` → `87.5%` → **`100.0%` (`16/16`)**
  * `join_synthesis`: `87.5%` → `100.0%` → **`100.0%` (`16/16`)**
  * `supersede`: `50.0%` → `100.0%` → **`100.0%` (`4/4`)**
  * `causal`: `41.7%` → `25.0%` → **`66.7%` (`8/12`)** *(the 4 misses were 2 cap-at-384 truncations on `q10` and 2 strict regex misses on `q14` where the exact fix was named)*
* **Takeaway:** Pulling distant `Gold_A` into `EVIDENCE:` places both facts inside the live 1,024-tok SWA window before joining, completely eliminating the SWA distance drop (`FactA = FactB = 95.8%`), beating `Direct + Thinking` by **`+14.6 pp`** at **`1.7×` lower latency** and **`+10%` higher `tok/s`** (structured output boosts DSpark acceptance).

---

## 6. Exp 7b — Real-Bank KV-Rewrite Iterative Whiteboard Archivist (`examples/eval_archivist_wb.rs`)

Zero-RoPE KV-rewrite loop (`paste_ranges` 16K unseen episodes → `128`-tok `<think>` warmup → extract compact `FACTS:` + crisp 1-line `SEARCH:` bridge terms → **evict 16K KV** → re-query remaining unseen bank with `score_last(Q + SEARCH)` → stop on `NONE`/`DONE` → final `JOIN → ANSWER` strictly from the compact Whiteboard inside the 1,024-tok SWA window). Both arms run on the exact same bank, GPU attention scorer (`sink=2, λ=0, budget=16384`), and tuned `varloop-mtp-scale300-best-acc.safetensors`.

### A. `transcript_3day` M01–M15 on Real Pre-Packed 333K `agy` Bank (`25` slabs, `798` episodes, `39.4 ms` map)
Receipt: [`lab/results/wb_agy15_ab.json`](file:///Users/tima/erisinky-wt/exp-lab/lab/results/wb_agy15_ab.json) (deterministic `BENCHMARK_QUESTIONS` grader from `memory_lab/eval_memory.py`).

| Arm | Pass (M01–M15) | Fact Groups Hit | Avg Rounds | Avg Wall |
|---|---:|---:|---:|---:|
| **`single_pass`** (16K + 128-tok `<think>`) | **4 / 15 (26.7%)** | **26 / 67 (38.8%)** | 1.00 | 12.5 s |
| **`wb_archivist`** (zero-shot, KV-rewrite) | **6 / 15 (40.0%, `+2`)** | **32 / 67 (47.8%, `+9.0 pp`)** | 3.80 | 44.7 s |

*(Zero-shot `wb_archivist` beat both `single_pass` (`26/67`) and the old `memory_varloop_4l_s006` adapter (`30/67` in `harness-port.md`) with zero adapter; diagnosing verbose 5K-char whiteboards diluting `score_last` led directly to the compact `FACTS:` + 1-line `SEARCH:` fix tested below.)*

### B. Official LongMemEval-S `0/5` Multi-Session Counting Wall (Full 125K-Token, 45–49-Session Haystacks — Zero Oracle Cheating!)
Receipt: [`lab/results/wb_lme_ms5_ab.json`](file:///Users/tima/erisinky-wt/exp-lab/lab/results/wb_lme_ms5_ab.json) (the exact 5 multi-session questions from `ids20.txt` that scored **`0/5` across all 6 arms `a..f`** in `longmemeval.md`). Each 125K bank was packed once and both arms ran on the exact same packed bank.

| Question | Gold Sessions | `single_pass` Mounted | `single_pass` Answer | **`wb_archivist` Mounted** | **`wb_archivist` Answer (Zero-Shot)** |
|---|---:|---:|---|---:|---|
| `0a995998` (clothing pickup/return, gold=`3`) | 3 | `1/3` | ❌ refused | **`3/3`** | ✅ **PASS** (`3 items...`, `20.4s`) |
| `c4a1ceb8` (citrus fruits in cocktails, gold=`3`) | 4 | `1/4` | ❌ refused | **`4/4`** | ❌ base refused to extract (`12.9s`) |
| `80ec1f4f` (museums/galleries in Feb, gold=`2`) | 3 | `1/3` | ❌ refused | **`3/3`** | ✅ **PASS** (`2 different...`, `27.8s`) |
| `00ca467f` (doctor appts in Mar, gold=`2`) | 3 | `3/3` | ❌ refused | **`3/3`** | ❌ extracted `1` of `2` (`27.3s`) |
| `a9f6b44c` (bikes serviced in Mar, gold=`2`) | 3 | `0/3` | ❌ refused | **`2/3`** | ❌ base refused to extract (`11.0s`) |
| **TOTAL (5 hard multi-session)** | **16** | **`6/16` (`37.5%`), `1/5` all-gold** | **`0 / 5` (`0%`)** | **`15/16` (`93.8%`!), `4/5` all-gold (`80%`!)** | **`2 / 5` (`40%`) zero-shot** |

* **Diagnosis & Post-Baseline Next Step (Oracle-Verified Whiteboard Archivist `.ilora`):**
  * The KV-rewrite `FACTS: + SEARCH:` loop **already cracked the 125K multi-session retrieval wall (`37.5% → 93.8%` gold sessions recovered, `1/5 → 4/5` all-gold mounted, `0/5 → 2/5` answers zero-shot)**.
  * All 3 remaining misses (`c4a1ceb8` 4/4 mounted, `00ca467f` 3/3 mounted, `a9f6b44c` 2/3 mounted) are purely **base-model extraction/over-refusal inside noisy 16K mounts**.
  * **After overnight baselines:** Add a `<0.1 ms` mechanical Oracle verifier gate in Rust (admits a Whiteboard bullet ONLY if `ep_id` is currently mounted + key verbatim span exists in that episode) and train an attention-only **Archivist `.ilora`** on the 450 strictly disjoint LongMemEval training questions (`500 - 50` holdout) rewarding (1) Oracle-admitted grounded facts / zero over-refusal, (2) 2nd-order `SEARCH:` gold-session pull, (3) stopping precision (`SEARCH: DONE`), and (4) exact final answer from the clean Whiteboard.

---

## 7. Exp 2 — Span-Level `4L ↔ 5L` Escalation (`5L+...+l17_ctrl`, Early-Stopped & Parked)
Receipt: [`lab/results/span45_20x2.raw.jsonl`](file:///Users/tima/erisinky-wt/exp-lab/lab/results/span45_20x2.raw.jsonl) (`26` completed interleaved pairs = `52` runs across AIME25 + MATH L4/L5, `varloop-mtp-scale300-best-acc.safetensors`).
* **Corrected paired accuracy:** `plain_4L` **`20/26` (`76.9%`)** vs `span_4L5L` **`21/26` (`80.8%`)** — **identical `20/21` (`95.2%`) non-truncated accuracy**.
* **Discordant flips:** `1` (`4L` only) vs `2` (`5L` only), **100% artificial 8,192-tok cap boundary jitter** (`McNemar p = 1.00`, zero finite wrong→right rescues).
* **Throughput:** `plain_4L` **`86.47 tok/s`** vs `span_4L5L` **`80.65 tok/s` (`-6.7%`, `avgL = 4.228`)**, incompatible with `step_ride`.
* **Decision:** Keep **plain `4L` + Exp 1c tuned DSpark** (`varloop-mtp-scale300-best-acc.safetensors`) for tonight's overnight benchmarks; never impose artificial 8K thinking caps on reasoning benchmarks (use 16K–32K + graceful thinking-close with answer reserve).

---

## 8. Local $0 RTX 4080 QLoRA → Native Metal `.ilora` Trainer (`lab/qlora/`, Verified & Armed)
Built, parity-verified, and smoke-tested a zero-cloud-cost PyTorch CUDA QLoRA trainer on `rig` (`10.0.0.14`, RTX 4080 `15.57 GiB` VRAM, `30 GiB` RAM, `/data` `1.3T` free NVMe) for exact `Inkling 2 Mini` (`inkling2_loop` varloop, `N_PASS=4`, `60` virtual layers) -> native Metal `ILOR0001` `.ilora`.

### Architecture & Memory Layout (`~9.1 GiB` Static VRAM)
* [`lab/qlora/pack_qlora_base.py`](file:///Users/tima/erisinky-wt/exp-lab/lab/qlora/pack_qlora_base.py): Unpacks `TML-d24-varloop-research-Q8_HYBRID.gguf` into `config.json`, exact BF16/FP32 `non_moe.safetensors` (`1,305.4 MiB`, `653` tensors), and 24 symmetric block-32 INT4 MoE shards (`moe_q4_L{00..23}.safetensors`, `546.8 MiB` each) staged at `rig:/data/qlora/weights/` (plus `rig:/data/dspark/inkling_io.safetensors`).
* [`lab/qlora/inkling_qlora_model.py`](file:///Users/tima/erisinky-wt/exp-lab/lab/qlora/inkling_qlora_model.py): Exact `AttnResMix`, loop controllers (`tanh(gain)/tanh(forget)`), static+dynamic `ShortConv`, `QK_CLIP`/`REL_CLIP`, NoPE relative-bias + virtual zero-logit sink tile-checkpointed attention (`q_chunk=256`), custom-autograd `Q4MoEFunction` (`Top-8 SiTU`), unpadded `200,058` vocab + `softcap=30.0`, and **deployment-matched `lora_start` side-role masking** (mounted bank tokens `< lora_start` run base-only K/V; adapter activates ONLY on `>= lora_start`, matching `inkarus` `[roles] archivist`). Keeps 12 Core MoE layers (`blk.6..17`, 80% of visits) in VRAM and streams 12 Prelude/Coda MoE layers from pinned host RAM via one reusable staging buffer.
* [`lab/qlora/train_ilora.py`](file:///Users/tima/erisinky-wt/exp-lab/lab/qlora/train_ilora.py): Assistant-only chunked CE trainer with warmup+cosine LR, grad accum, val-loss best `.ilora` promotion, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and graphics-aware RTX 4080 VRAM watchdog (`--pause-vram-mib 2000`).

### Verification Receipts (`2026-12-07`)
1. **Metal ↔ PyTorch Base Logit Parity (`4L`, 29-tok prompt, [`lab/qlora/check_qlora_parity.py`](file:///Users/tima/erisinky-wt/exp-lab/lab/qlora/check_qlora_parity.py) vs [`examples/dump_logits.rs`](file:///Users/tima/erisinky-wt/exp-lab/examples/dump_logits.rs)):**
   * **Top-1:** Exact match — `37352` (`"Slid"`), Metal `28.3930` vs PyTorch `28.5987`
   * **Full-vocab (`200,058` logits) Cosine:** **`0.997418`** (after 60 virtual layers with Q4_0 MoE)
2. **5-Step RTX 4080 Smoke Trains (`n_pass=4`, `rank=8`, Attention + Controller LoRA = `8.95M` trainable params, `lora_start` side-role masking active, static VRAM `9.09–9.13 GiB`, `9.0s` warm load):**

| Context `T` | `lora_start` | Peak VRAM Alloc | Steady `s/step` | Effective `tok/s` | Loss (5 steps) | `gnorm` |
|---:|---:|---:|---:|---:|---|---|
| **`2048`** | `1792` | **`12.13 GiB`** (`3.4 GiB` free) | **`10.53 s`** | `195 tok/s` | `12.2511 → 11.8178` | `0.50 → 1.13` |
| **`4096`** | `3840` | **`13.95 GiB`** (`1.6 GiB` free) | **`16.41 s`** | **`250 tok/s`** | `12.1846 → 11.7828` | `0.50 → 1.20` |

3. **Native Metal `.ilora` (`ILOR0001`) Round-Trip ([`examples/dump_logits.rs`](file:///Users/tima/erisinky-wt/exp-lab/examples/dump_logits.rs)):**
   * Exported `smoke_test.ilora` (`17.13 MiB`, **624 tensors**: 24 layers × 7 attn LoRAs + 12 core layers × 4 ctrl × 3 sub, `lin_scale=2.00`, `moe_scale=0.00`).
   * Loaded cleanly into Metal `PersonaAdapter::load` in **`8 ms`** with zero errors and shifted `4L` top-1 logit (`28.3930 → 28.3555`).
4. **LongMemEval Haystack Disjointness Audit (`PASSED 100%`):**
   * Verified all **`450 / 450`** non-eval LongMemEval-S questions have **`0` gold-session overlap** and **`0` eval gold sessions in any haystack** against the 50 retrieval/answer holdout questions (`98` distinct eval gold session IDs).
5. **Status:** **ARMED & WAITING (`*after the baseline`).** Hold Archivist `.ilora` training until tonight's clean overnight baselines complete; then train on the 450 disjoint LongMemEval rollouts + paired Base vs Archivist eval (`≥ 20` held-out Qs × `2+` seeds).


---

## 9. Multi-Seed LongMemEval-S / `agy` Baselines, NoPE Provenance Stamper 2×2 Ablation, `4L→2L` Pure-KL Distillation & On-Policy STaR `archivist_v2` (2026-12-07)

Full integration-ready write-up saved in [`lab/HARNESS_INTEGRATION_BRIEF.md`](HARNESS_INTEGRATION_BRIEF.md).

### Key Verified Receipts
1. **Metal ↔ PyTorch `.ilora` Parity (624/624 tensors loaded):** `cos = 0.995245`, exact top-1 match (`37352`, PT `27.8998` vs MT `27.7243`). Zero export/kernel mismatch.
2. **2×2 Ablation (`effort` × `stamp_provenance`, 4 LongMemEval temporal Qs × 2 seeds = 8 runs/cell, Base `4L wb_archivist`):**
   - `(0.25, OFF)`: `1/8 (12.5%)` | `480` think tok/Q | `16.3s/Q`
   - `(0.90, OFF)`: `3/8 (37.5%)` *(only `1/8` with true non-bled dates)* | `1,804` think tok/Q (`3.8×`) | `33.7s/Q`
   - **`(0.25, ON)`**: **`6/8 (75.0%, +62.5 pp)`** | **`445` think tok/Q (`0.93×`)** | **`14.3s/Q`**
   - **`(0.90, ON)`**: **`7/8 (87.5%, +75.0 pp)`** | `1,780` think tok/Q (`3.7×`) | `33.6s/Q`
   - **Takeaway:** `<0.1 ms` CPU mechanical provenance stamping + date scrubbing carries `+62.5 pp` at zero latency/token cost; escalate effort adaptively only on empty-WB rounds or date conflicts. Next gate before prod: 20-Q unseen LongMemEval temporal holdout + regression check on previously-passing non-temporal Qs.
3. **24-Q Holdout LongMemEval-S Base (`ids20.txt` + 4 `_abs`, 2 seeds, date-safe strict grader):**
   - `base_4L single_pass`: `4/20 & 5/20` (`MntAll 17/20 = 85%`, `0/10` multi-session, `8/34 = 23.5%` mounted over-refusal).
   - `base_4L wb_archivist`: `9/20 & 6/20` (`MntAll 20/20 = 100%` both seeds, `4/10` multi-session strict, `3/40 = 7.5%` mounted over-refusal).
4. **`$0` Local RTX 4080 `4L → 2L` Pure-KL Distillation (`distill_4to2_v1.ilora`):**
   - Held-out `val_kl`: **`0.2238 (ep0) → 0.1898 (s15) → 0.1556 (s30) → 0.1380 (ep1) → 0.1287 (s60) → 0.1237 (s75, -44.7%)`**, `peak=10.86 GiB`, `55°C`.
   - Metal 24-doc held-out benchmark (`n=1,536`): `base_4L` `79.8 tok/s` (`NLL 1.4384`), `base_2L` `120.3 tok/s` (`NLL 1.4804`), **`2L + distill_4to2_v1_ep1`** **`112.8 tok/s` (`+41.4%` vs `4L`)**, **`NLL 1.4711`** (`-22.1%` gap closed at Ep 1; `s75` saved locally).
   - `agy` M01–M15 (2 seeds): `base_4L` `4.5/15` (`27.5/67`), `base_2L` `5/15` (`26.5/67`), `2L + distill_ep1` `5/15` (`24/67` & `29/67` — beating `4L`'s best seed, zero repetition).
5. **`archivist_v1` Diagnosis → On-Policy STaR/RFT `archivist_v2` Queued Overnight on `rig`:**
   - Stopped `archivist_v1` at step 42 after step-30 early eval caught off-policy synthetic f-string repetition collapse (`agy 0.5/15`).
   - Collected 546 clean Oracle on-policy Base traces (`examples/collect_star_traces.rs`), strictly rejection-sampled (`325 train / 33 val`), re-wrapped under noisy distractor mounts (`lora_start` deployment-matched), and queued `archivist_v2.ilora` (`--no-ctrl-lora`, `scale=1.0`, `lr=4e-5`) on `rig` (`QUEUE_PID=819226`) to run automatically right after `distill_4to2_v1` completes step 86.
