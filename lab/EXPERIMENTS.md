# `exp-lab` Experiment Catalog & Constraints

Review doc covering experiments for **`TML-d24-varloop-research` (`Q8_HYBRID`, M5 Max 48 GB)** + **`rig` (RTX 4080 16 GB, `/data` 1.4T)** on worktree branch **`exp-lab`**.

> **Branch & Eval Rules**
> * **Branch status:** `exp-lab` sits on the unmerged `dspark-harvest` branch (`348d383`), pending the `queue23` branch-vs-base check before merging into `inkarus`.
> * **What the 6/6 POC set can and cannot measure:** `6 Train / 6 Holdout` (`~2,300` holdout tokens, `1,140` anchors) is valid for **per-token DSpark acceptance (`tok/step`)** and pipeline verification, **NOT for binary accuracy** (Exp 2, 4, 5). Any accuracy claim requires **≥ 20 problems × 2 seeds** before trusting a delta.
> * **Thermal hygiene:** All wall-clock `tok/s` A/Bs must run **interleaved (`A/B/A/B`)** on an otherwise idle Mac GPU, since thermal swings shift `tok/s` by 10–15%.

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

### Exp 4 — Pinned-8 Coding/Math Micro-Agent (`WEAKEST IDEA — GATED ON HISTOGRAM FIRST`)
* **Hypothesis:** Restricting side agents to the top-8 most frequent coding/math experts per layer would give a `~2.0B` non-embd (`2.82 GiB` Q8) sub-model with high batch overlap *(unmeasured back-of-the-envelope projection: `~280–335 t/s` aggregate for standalone `B=4` on Mac, or `~110–400 t/s` standalone on `rig` 4080)*.
* **Major blockers:**
  1. Per-token routing means most tokens lose their best experts when restricted to 8 static experts.
  2. Healing the 8 experts via LoRA hits the **exact same `encode_verify_layer` MoE LoRA blocker as Exp 5**.
  3. The engine cannot mask routing per row in `step_ride` today.
  4. Overlap between rider experts and Main's active experts is **unmeasured**.
* **Go/No-Go Gate:** Run a cheap per-layer expert-frequency histogram first. **If the top 8 experts per layer do not carry most of the routing mass (and overlap strongly with Main), drop Exp 4.**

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
