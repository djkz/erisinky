# `exp-lab` Experiment Catalog & Combination Roadmap

Review doc covering all experiments discussed for **`TML-d24-varloop-research` (`Q8_HYBRID`, M5 Max 48 GB)** + **`rig` (RTX 4080 16 GB, `/data` 1.4T)**, how they combine, and how each is measured on our tiny balanced POC set (`6 Train / 6 Holdout`).

---

## 1. POC Dataset (`lab/poc_bench.json`)

| Domain | Train (`lab/train_prompts.txt`) | Holdout (`lab/holdout_prompts.txt`) |
|---|---|---|
| **Code / SWE (2+2)** | `lcb_E0_3811` (easy), `lcb_M0_3737` (med) | `lcb_E1_3753` (easy), `lcb_M1_3779` (med) |
| **Math (2+2)** | `m500_L3_0` (L3 Alg), `m500_L5_0` (L5 Geom) | `m500_L3_3` (L3 NT), `m500_L5_4` (L5 C&P) |
| **Domain — Rust + GPU/Systems (2+2)** | `parse_duration` + unit tests; M5 roofline math | `SwaRing<T>` + unit tests; Pinned-8 MoE + SQL B-tree |

---

## 2. Experiment Matrix

### Exp 0 — Baseline (`4L+ws5p+loopcd:0.25+dspark`, stock `varloop-mtp.safetensors`)
* **Purpose:** Anchor `tok/step` (draft acceptance), `tok/s` (when GPU is idle), and baseline outputs on the 6 Holdout tasks.
* **Parity Sub-Check (`Exp 0b` — PASSED):** Compared Metal `harvest-dspark --dump-draft --dspark-bf16` against PyTorch `dspark_model.py` on `rig` (62 anchors × K=4). Caught and fixed `vocab_size_unpadded = 200058` vs padded `201024`:
  * Step 0: **100.00%** top-1 agree (`MAE = 0.0384`)
  * Step 1: **98.39%** (`MAE = 0.0403`)
  * Step 2: **95.16%** (`MAE = 0.0432`)
  * Step 3: **98.39%** (`MAE = 0.0343`)

---

### Exp 1 — Lossless DSpark Fine-Tuning on `rig` (`POC COMPLETE — PASS`)
* **Hypothesis:** Stock `varloop-mtp.safetensors` was trained on `3L` taps/outputs. Fine-tuning it on `rig` (`2,714 pred/s`, `4.30 GiB` VRAM, gaming watchdog active) against real **`4L+ws5p+loopcd:0.25`** taps + top-64 post-softcap logits raises `tok/step` acceptance on both familiar domains and held-out tasks.
* **Risk:** **Zero accuracy risk** — DSpark verification is 100% lossless (`--check` verified bit-identical tokens on all 6/6 holdout prompts).
* **POC Results (trained on ONLY 6 prompts / `2,280` anchors, `~14s` on RTX 4080, `--lr 2e-5`):**
  * **Unseen 6-Holdout Val Loss (`1,140` anchors):** `2.0456` (stock) → **`1.7343`** (ep 1, promoted, **`-15.2%`**); ep 3 `greedy_exp_acc` rose `2.200 → 2.226` (`step0: 77.72% → 79.04%`).
  * **Live Lossless Mac Holdout (`2,304` tokens, `4L+ws5p+loopcd:0.25+dspark`, `spec_k=4`, `temp=0`):**
    * Stock `varloop-mtp.safetensors`: **`818` steps** (`2.817 tok/step`)
    * POC Tuned `varloop-mtp-poc.safetensors` (ep 1): **`812` steps** (**`2.837 tok/step`**, `-6` steps, won 4/6 unseen prompts; unseen Rust `SwaRing` improved **`119 → 115` steps, `3.23 → 3.34 tok/step`, `+3.4%`**!).
    * All 6/6 prompts passed `--check`: `same 384 tokens`, identical drafter context hashes.
  * **Download back from `rig`:** `606 MB` in **`5 s` (`107.2 MB/s`)**.
* **Takeaway:** End-to-end Mac→`rig`→Mac pipeline works cleanly and already drops unseen val KL `-15.2%` from just **6 prompts** (memorized train to `3.97/4.0` by ep 3). Scaling to **50–200 real repo + coding + math prompts** is the clear next win.
* **Combines with:** Everything (`B=1`, `span 5L`, `ride-along`).

---

### Exp 2 — Span-Level `4L → 5L` Escalation on Sustained L17 Uncertainty (`READY / QUEUED`)
* **Hypothesis:** Uniform `5L` declines (`7/10 → 6/10` in `ep_118`) due to over-iterating easy tokens, while selective `4L→5L` jumped `6/10 → 9/10` (`ep_124`). Escalating **per span** via `set_loops(5)` ([src/api.rs](file:///Users/tima/erisinky-wt/exp-lab/src/api.rs#L981)) stays compatible with DSpark batch verify.
* **Metric:** Holdout accuracy + `tok/step` + wall-clock vs plain `4L`.
* **Combines with Exp 1:** Include `5L` span shards in DSpark training so `5L` spans don't suffer acceptance drops.

---

### Exp 3 — Multi-Stream Ride-Along (`step_ride` / `bench-ride`) + Tuned DSpark (`READY`)
* **Hypothesis:** Better DSpark acceptance from Exp 1 means fewer verify steps for Main, making ride-along riders (`Sheriff`, `Council`, `Archivist`) cheaper and increasing aggregate throughput.
* **Metric:** Main `tok/step` & `ms/step` vs solo, plus aggregate `tok/s` (`bench-ride --prompts lab/holdout_prompts.txt`).

---

### Exp 4 — Pinned-8 Coding/Math Micro-Agent + Full-128 Main (`PLANNED`)
* **Hypothesis:** Main keeps all **128 experts untouched** (zero lobotomy). Side micro-agents (`Sheriff`, `Council`, `Archivist`, `Triage`) are masked to only the **top-8 hottest coding/math experts** (`~2.0B` non-embd params, `2.82 GiB` Q8) + a small healed LoRA trained on `rig` via `KL(full_128 || pinned_8)`.
  * **During Main ride-along:** Main's `T=5` verify already loads `~23` experts/layer, overlapping most of the top-8 coding experts → near-`0 MB` extra MoE reads for the micro-agent.
  * **During standalone `B=4` micro-agent burst:** All 4 reviewers share the exact same 8 experts (`~280–335 t/s` aggregate, zero DSpark).
  * **On `rig` (`16 GB` 4080):** `2.82 GiB` Q8 fits easily for both healing fine-tune and standalone serving (`~110–400 t/s`).
* **First step (5-min diagnostic):** Log per-layer expert frequency histograms over the 6 Train + 6 Holdout shards to verify Top-8 / Top-16 routing mass before slicing.

---

### Exp 5 — Margin-Weighted Cross-Loop Self-Distillation (`4L`/`emargin:4:5 → 3L`) (`BLOCKED ON DENSE-VERIFY MOE LORA`)
* **Hypothesis:** Distill `4L` (and `5L` rescues where `4L` margin `< 2.0` and `5L` margin increases) into a **final-pass-only** adapter so `3L` runs near `4L` quality at `+25%` speed while staying DSpark-aligned.
* **Training hygiene:** Margin-gain token weights (`w_t = 0` on easy/5L-drift tokens, high on fork rescues) + pass-test trajectory filter + held-out gate (`pass@1` + continuous `AgenticBPB` on tool-call arguments) + untouched lockbox.
* **Current blocker:** `encode_verify_layer` ([src/engine.rs](file:///Users/tima/erisinky-wt/exp-lab/src/engine.rs#L4880-L4926)) applies attention/linear LoRAs (`qkv`, `wo`) but **ignores MoE expert LoRAs** (`k_moe_u_gu_p`/`k_moe_u_dn_p`). Either test attention/controller-only LoRA first, or wire MoE LoRA into dense verify before running this experiment.

---

### Exp 6 — Tiny `rig`-Trained Classifiers Exported to Mac ~2W ANE (`.mlpackage`) / Rust (`.bin`) (`PLANNED`)
* **Candidates (train in seconds–2 min on `rig`, zero Mac GPU contention at runtime):**
  1. **Span/turn depth router (`3L`/`4L`/`5L`)** from `blk.17` hidden state + margin window (`~1–5M` MLP → `.bin`).
  2. **`.zrk` memory/repo file router** (`bge-small`/`ModernBERT`, `33–110M` → CoreML `.mlpackage` on ~2W ANE, `1–2 ms`/turn).
  3. **Sheriff "smells funny" pre-filter** (diff + test output → `CLEAN` / `SUSPICIOUS` / `MISSING_TESTS`).
  4. **Early spiral detector** on first 500–1,500 thinking tokens.

---

## 3. Combination Stack (End State)

```text
Turn 0 (Mac ~2W ANE, 1-2ms):     Exp 6 classifier picks .zrk mounts + initial loop budget
Main Thread (Mac 48GB):          Full 128-expert 4L+ws5p+LoopCD + Exp 2 span-5L + Exp 1 tuned DSpark
Ride-Along Riders (same pass):   Exp 3 step_ride + Exp 4 Pinned-8 healed Micro-Agents (Sheriff/Council)
Continuous Background (rig 4080): Trains Exp 1 DSpark + Exp 4 Micro-Agent + Exp 6 Classifiers (gaming watchdog ON)
```

---

## 4. Live POC Results (6 Unseen Holdout Prompts, `2,304` Tokens, `temp=0`, `spec_k=4`)

| Run | Policy | Drafter | Holdout Val Loss ↓ | Holdout Steps ↓ | Mean `tok/step` ↑ | Lossless `--check` |
|---|---|---|---:|---:|---:|---|
| **Exp 0 (Baseline)** | `4L+ws5p+loopcd:0.25+dspark` | `varloop-mtp.safetensors` | `2.0456` | `818` | `2.817` | exact baseline |
| **Exp 1 (6-prompt POC)** | `4L+ws5p+loopcd:0.25+dspark` | `varloop-mtp-poc.safetensors` (ep 1) | **`1.7343`** (`-15.2%`) | **`812`** (`-6`) | **`2.837`** | **6/6 PASS (bit-exact)** |

Per-prompt Holdout steps (`stock → tuned`):
* `lcb_E1_3753` (Easy Code): `148 → 147` (`2.59 → 2.61`)
* `lcb_M1_3779` (Med Code): `172 → 173` (`2.23 → 2.22`)
* `m500_L3_3` (L3 Math): `135 → 132` (`2.84 → 2.91`)
* `m500_L5_4` (L5 Math): `129 → 127` (`2.98 → 3.02`)
* `dom_hold_rust_swaring` (Rust): `119 → 115` (`3.23 → 3.34`, **`+3.4%`**)
* `dom_hold_systems_moe_btree` (Systems): `115 → 118` (`3.34 → 3.25`)
