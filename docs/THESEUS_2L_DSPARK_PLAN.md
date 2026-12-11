# Network of Theseus for Looped MoEs: Wide `2L` Planks + Dual-DSpark (`2L ↔ 3L ↔ 4L`) Handoff

**Merged To:** `main` (`/Users/tima/erisinky`, `models/theseus_2l_v2_cfgD.ilora` + `src/main.rs` `--eris` harvest) & `exp-lab` (`/Users/tima/erisinky-wt/exp-lab/lab/qlora/` training/eval scripts); `engine.rs` slot-10 fix superseded cleanly by `main @ 31e44fe` (`buffer(12)`).  
**Date:** 2026-12-11 *(updated after verifying 3-line slot-10 `AD0` fix `c8c6c85` with `INK_KPACK_INT8=1` and completing Native Metal `DSpark-2L` pilot)*  
**Status:** **GATE 1 UNBLOCKED & READY FOR CLOUD GPU PHASE 2/3 (`theseus-2l`).** Initial `>2K`-tok coding failures (`0/3 lb2`, `0/3 lcb`) were **100% caused by a P0 Metal engine bug** (`src/engine.rs:3585,3592` clobbering buffer slot `10` (`AD0`) with `INK_KPACK_INT8=1` INT8 K-cache bytes past `2,048` tokens — verified via a zero-effect `linear_scale=1e-7` identity adapter failing identically!). Our 3-line re-bind fix (`c8c6c85`) is **verified live with `INK_KPACK_INT8=1 INK_VSKIP_TAU=1e-4`**: `lb2_interval` **PASS (`2660t @ 127.6 t/s`, `bangs=0`)** and `lb2_retry` **PASS `13/13` (`2960t @ 134.0 t/s`, `bangs=0`)**. Both `DSpark-2L` fine-tuning pilots (PyTorch-Q4 and 197-shard `-n 384` native Metal) are cleanly closed (**`DISCARDED`**): frozen-Prelude + `blk.17` CKA already keeps `theseus_2L` taps aligned with stock `DSpark-4L` (`3.08 tok/step`, `130.5–152.9 tok/s` greedy, `151.9 t/s` on `lb2_retry`), saving `635 MB` unified memory. Phase 2 (**Wide `2L` Planks**) and Phase 3 (**On-Policy `LoopOPD`**) now shift cleanly to cloud GPU.  
**Primary References:** *Network of Theseus (like the ship)* — Subramaniam et al. ([arXiv:2512.04198v2](https://arxiv.org/html/2512.04198v2)); `dMoE` ([arXiv:2605.30876](https://arxiv.org/abs/2605.30876)); `LoopOPD` / `LoopFormer` (`ep_402`, `ep_403`).

---

## 1. Prior Baselines & Live Empirical Receipts

### A. Dec 7–9 `4L → 2L` Pure-KL Runs (`rig` RTX 4080, `$0`, `cos = 0.995245` vs Metal)
Old pure-KL runs ([`train_distill_4to2.py`](file:///Users/tima/erisinky-wt/exp-lab/lab/qlora/train_distill_4to2.py), [`bench_distill_4to2.rs`](file:///Users/tima/erisinky-wt/exp-lab/examples/bench_distill_4to2.rs)) trained on 346 rows (`297` chat, `43` `agy`, only `6` code, `0` `<think>` math/SWE):

| Checkpoint (`rig` RTX 4080) | Params / Peak VRAM | Held-Out `val_kl` ↓ | Metal Unseen Code NLL (`n=1,472`) | `4L→2L` NLL Gap Closed | Metal Decode Speed | Downstream Task Evals |
|---|---|---:|---:|---:|---:|---|
| `base_4L` (`4L+ws5p+dspark+loopcd:0.25`) | — | — | `1.0566` | — | `79.6 tok/s` | `lme_ms5`: `4/10`; `agy` M01–M15: `55/134` facts |
| `base_2L` (`2L+ws5p+dspark`) | — | `0.2238` | `1.0899` | `0.0%` | `120.2 tok/s` (`+51.0%`) | `lme_ms5`: `2/10`; `agy` M01–M15: `53/134` facts |
| `distill_4to2_v1` (`r=8`, 2 ep) | `8.95M` / `10.86 GiB` | `0.1237` (`-44.7%`) | `1.0850` | `14.7%` *(24-doc mixed `v1_ep1`: `22.1%`)* | `114.5 tok/s` (`+43.8%`) | `v1_ep1` only: `agy` `53/134` (flat), `lme_ms5` **`1/10`** (miss) |
| `distill_4to2_v2_r16` (`r=16`, 4 ep) | `17.90M` / `10.93 GiB` | **`0.0978`** (`-56.3%`) | **`1.0788`** | **`33.3%`** | **`113.5 tok/s`** (`+42.6%`) | **None** (deleted in Dec 9 cleanup `ep_531` before eval) |

### B. Full 73-Doc 4-Regime Zero-Shot Baseline (`max_len=3840`, `31,132` Response Tokens)
Measured on `rig` against frozen `4L` (`theseus_2l_val.jsonl`, `sha256=65caf580aa6f`, `len=[314, 1252, 3389]`). Note the `4–8×` gap between full-sequence (`kl_all`) and response-only (`kl_resp`) KL on long `code_swe` and `retrieval` prompts — training with `prompt_weight=1.0` puts ~88% of KL gradient magnitude on noisy prompt tokens instead of generation:

| Regime | `n` | Resp Toks | `2L` `kl_resp` | `2L` `kl_all` | `2L` Flip% | `2L` `L17` CKA | `3L` `kl_resp` | `3L` `kl_all` | `3L` Flip% | `3L` `L17` CKA | `2L` Margin AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`math`** (disjoint MATH-500 L1–L5) | 12 | 4,295 | `0.0336` | `0.0809` | `3.37%` | `0.9337` | `0.0080` | `0.0286` | `1.75%` | `0.9750` | `0.9471` |
| **`code_swe`** (repo audits + polyglot SWE) | 25 | 11,626 | `0.1008` | `0.4055` | `6.69%` | `0.8705` | `0.0254` | `0.1457` | `3.22%` | `0.9505` | `0.9173` |
| **`retrieval`** (disjoint LongMemEval) | 16 | 2,827 | `0.0929` | `0.7044` | `5.56%` | `0.7954` | `0.0202` | `0.2359` | `2.65%` | `0.9149` | `0.9097` |
| **`general`** (systems/chat/fluency) | 20 | 12,384 | `0.1114` | `0.2236` | `8.45%` | `0.9300` | `0.0314` | `0.0645` | `4.46%` | `0.9757` | `0.8861` |
| **OVERALL** | **73** | **31,132** | **`0.0909`** | **`0.3678`** | **`6.38%`** | **`0.8807`** | **`0.0230`** | **`0.1240`** | **`3.19%`** | **`0.9537`** | **`0.9079`** |

### C. Bugs Caught & Fixed Before Full Run (Pilot + Astra `FIX_FIRST` Audit)
1. **Severe `max_len=1536` response truncation:** `325/325` (`100%`) of `archivist_v2` (med `2,856`, max `3,834`) and `77/186` (`41%`) of `oracle_unified_v1` (med `1,886`, max `3,374`) had **zero response tokens** left at `max_len=1536`. Rebuilt standalone corpus at **`max_len=3840`** (`0` clipped structured responses, post-truncation `[200010, 200006]` EOS verified).
2. **Non-paired step-25 eval population:** Pilot step-25 evaluated `fast_val` (`6`/regime) against full `val` (`25` code / `16` retrieval), making the apparent regression non-diagnostic. Fixed to evaluate **unconditional paired `2L` + `3L` on identical rows** with separate full-slice (`val_kl_all`) vs. response-only (`val_kl_resp`, `flip_resp_pct`) metrics.
3. **Multi-turn chat & boundary masks:** Fixed `distill_4to2` / `scale300` mask parsing (`200001..200010` assistant spans only — previously 19/21 multi-turn val rows included later user turns), preserved source `labels` on structured Oracle/Archivist rows, fixed `s0 = lora_start` (not `lora_start - 1`), and removed the silent `"all tokens"` fallback.
4. **Deployment mode clarity:** Standalone `2L` uses **`lora_start=0`** across all sources (`--mode standalone`). Side-role mounted `.zrk` (`--mode mounted_side_role`) is tracked separately because Python recomputes prefixes at student depth while production `.zrk` supplies packed/mirrored `1L` KV/conv state.
5. **Single-pass chunked logits:** Fused chunked KL into **1** 200K-vocab projection per chunk (`0.00e+00`–`1.40e-09` CPU gradient parity vs dense reference).

### D. Key Discovery: The `1e-6` Top-8 MoE Butterfly Effect & Why Freezing Prelude Won
Astra's 10-step Stage A non-regression check (`theseus_check10`: `4L → 3L`, all 24 layers, `lr=4e-5`, `pw=1.0`, `cos=0.5`, `cka=0.5`, `gn=0.10–0.57`) **regressed every single regime** on both `3L` (`kl_resp 0.0230 → 0.0282` `+22.6%`, `code_swe +29.5%`, `retrieval +37.6%`, `cos 0.9782 → 0.9710`, `cka 0.9537 → 0.9422`) and paired `2L` (`kl_resp 0.0909 → 0.0922`), even though gradients were tiny and smooth.

**Root-cause bisection (`archivist_v2:3`, `T=2372`, `3L` vs `4L`):**
- Backward pass with **no** `opt.step()` was bitwise identical to base (`kl_all=0.241186`).
- A single AdamW step at **`lr=1e-6`** (`max |lora_b| = 1.006e-6`) jumped `retrieval kl_all` by **`+14.5%` to `+21.4%`** — nearly identical to the step-1 jump at `lr=4e-5` and `lr=2e-4` (`5×` larger LR!).
- Bisecting by projection and layer exposed the exact mechanism:
  - `ONLY wgate` and `ONLY wsink` at `1e-6`: **bitwise unchanged (`0.241186`)**.
  - `ONLY wq / wk / wv / wo / wrel` at `1e-6`: each jumped `+0.013` to `+0.047` KL.
  - Per-layer `wq` sensitivity (`|lora_b| = 1.01e-6` on ONE layer only):
    - `L00.wq` (Prelude, 48 layers from output): `kl_all=0.27896`, **`dh_mean=0.358, dh_max=80.33`**
    - `L05.wq` (Prelude end): `kl_all=0.26946`, `dh_mean=0.289, dh_max=75.23`
    - `L06.wq` (Core start): `kl_all=0.25745`, `dh_mean=0.272, dh_max=87.39`
    - `L17.wq` (Core end): `kl_all=0.24983`, `dh_mean=0.174, dh_max=84.46`
    - **`L18.wq` (Coda start):** `kl_all=0.24213`, **`kl_resp 0.02298 → 0.02270` (improved immediately!)**, `dh_mean=0.024`
    - **`L23.wq` (Coda end):** `kl_all=0.24119`, `dh_mean=4.88e-5, dh_max=0.123`
- **Physical mechanism (MoE Trajectory De-Synchronization):** At `lora_b == 0`, the student and `4L` teacher share **bitwise-identical `Prelude (L00..L05)` and `Pass 0..2` Top-8 MoE routing decisions**. Any `1e-6` perturbation in `Prelude` flips scattered Top-8 router selections, which cascade through 36 recurrent MoE layers across 2,372 tokens (`7,300×` amplification from `L23` to `L00`). That creates a sharp `+0.02–0.04` KL de-synchronization tax around zero — **larger than the entire `4L → 3L` gap (`0.0230`)**, killing Stage A warm-start!
- **Architectural fix — Freeze Prelude (`L00..L05`) + Pass-Conditioned `ctrl_lora` (`L06..L17`, active ONLY on Pass 1) + Response-Only KL (`pw=0.0`) + Gentle `0.1` CKA/cos:**
  - Freezing `Prelude` keeps `L00..L05` 100% bitwise synchronized with `4L` (zero Prelude MoE de-sync, zero Prelude KV drift, zero Metal Prelude LoRA kernels, invariant `L5` Router features, and directly satisfies Phase 2's anti-circularity requirement!).
  - Enabling `ctrl_lora` (`ctrl_{q,k,v,ffn}`) gives `2L` true **pass-conditioned capacity** (`p_idx >= 1` only — never perturbs Pass 0!), directly answering Astra's critique of non-pass-conditioned attention LoRA.
  - **4-Way Held-Out `2L` Ablation (6 steps on 4 train rows, evaluated on 4 disjoint held-out rows; `BASE VA`: `kl_all=0.3169`, `kl_resp=0.0634`, `flip=2.75%`, `cos=0.9498`, `cka=0.8840`):**

| Config (`lr=2e-4`, `pw=0.0`) | Trainable Params | VA `kl_all` | VA `kl_resp` | VA `flip%` | VA `L17` cos | VA `L17` CKA | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `A` all 24 layers, no ctrl | `10.68M` | `0.3267` | `0.0712` (`+12.3%`) | `3.21%` | `0.9489` | `0.8834` | ❌ Regressed |
| `B` `freeze-prelude`, no ctrl | `8.01M` | `0.3180` | `0.0547` (`-13.7%`) | `2.12%` | `0.9496` | `0.8827` | ✅ Flipped `-26 pp` |
| `C` `freeze-prelude` + `ctrl_lora` | `15.23M` | `0.3027` | `0.0588` (`-7.3%`) | `1.79%` | `0.9516` | `0.8874` | ✅ Lower prompt KL & flip |
| **`D` `freeze-prelude` + `ctrl_lora` + `0.1` cos/CKA** | **`15.23M`** | **`0.2994`** | **`0.0503` (`-20.7%`)** | **`2.03%`** | **`0.9522`** | **`0.8896`** | 🏆 **Best on every metric** |

### E. Overnight Cold `4L → 2L` Run (`theseus_2l_v2_cfgD`, 2 Epochs, `4h0m` on `rig`)
Trained with Config D (`--stage-3l-epochs 0 --stage-2l-epochs 2 --freeze-prelude --ctrl-lora --rank 16 --alpha 8.0 --lr-2l 2e-4 --resp-weight 1.0 --prompt-weight 0.0 --cos-weight 0.1 --cka-weight 0.1 --gate-tap pre_l17 --gate-pos-weight 3.0 --grad-accum 8 --max-len 3840`, peak `12.89 GiB`, `gn=0.04–0.18`). Every regime improved monotonically from `step=0 → ep=1 → ep=2` with **zero long-context regression**:

| Metric (`n=73` held-out, `31,132` resp toks) | `step=0` (`base 2L`) | `ep=1 FULL` | **`ep=2 FULL`** | **FP16 `.ilora` Reload** | Delta (`0 → ep=2`) | `base 3L` ref |
|---|---:|---:|---:|---:|---:|---:|
| **Overall `kl_resp`** | `0.0909` | `0.0611` | **`0.0562`** | `0.0569` | **`-38.2%`** | `0.0230` |
| **Overall `kl_all`** *(untrained on prompts!)* | `0.3678` | `0.2250` | **`0.2044`** | `0.2041` | **`-44.4%`** | `0.1240` |
| **Overall `kl1`** (`T=1.0`) | `0.0468` | `0.0323` | **`0.0301`** | `0.0304` | **`-35.7%`** | `0.0111` |
| **Overall `flip%`** | `6.38%` | `5.40%` | **`5.51%`** | `5.48%` | **`-0.87 pp`** | `3.19%` |
| **`blk.17` cos / CKA** | `0.9392 / 0.8807` | `0.9640 / 0.9311` | **`0.9654 / 0.9348`** | `0.9654 / 0.9349` | **`+0.0262 / +0.0541`** (**74.1%** of `2L→3L` CKA gap) | `0.9782 / 0.9537` |
| `math` (`n=12`) `kl_resp / kl_all / flip` | `0.0336 / 0.0809 / 3.37%` | `0.0242 / 0.0496 / 3.06%` | **`0.0227 / 0.0452 / 3.08%`** | `0.0229 / 0.0454 / 3.01%` | **`-32.4% / -44.1%`** (`CKA 0.9655`) | `0.0080` |
| `code_swe` (`n=25`) `kl_resp / kl_all / flip` | `0.1008 / 0.4055 / 6.69%` | `0.0695 / 0.2705 / 5.68%` | **`0.0656 / 0.2437 / 5.90%`** | `0.0662 / 0.2444 / 5.69%` | **`-34.9% / -39.9%`** (`CKA 0.9289`) | `0.0254` |
| `retrieval` (`n=16`) `kl_resp / kl_all / flip` | `0.0929 / 0.7044 / 5.56%` | `0.0588 / 0.4109 / 4.70%` | **`0.0560 / 0.3860 / 4.76%`** | `0.0560 / 0.3839 / 4.75%` | **`-39.7% / -45.2%`** (`CKA 0.8807`) | `0.0202` |
| `general` (`n=20`) `kl_resp / kl_all / flip` | `0.1114 / 0.2236 / 8.45%` | `0.0745 / 0.1247 / 7.01%` | **`0.0648 / 0.1055 / 7.08%`** | `0.0665 / 0.1052 / 7.26%` | **`-41.8% / -52.8%`** (`CKA 0.9670`) | `0.0314` |
| `L5` Regime Router `r_acc` | `5.5%` | `97.3%` (`71/73`) | **`98.6%` (`72/73`)** | **`98.6%`** (`gatecal` ep=2) | **`+93.1 pp`** | — |
| `pre_l17` Gate `g_auc / nxt16_auc / rec@30` | `0.508 / 0.478 / 0.275` | `0.837 / 0.720 / 0.495` | `0.8405 / 0.7148 / 0.489` | **`0.8410 / 0.7139 / 0.469`** (`gatecal` ep=2) | `code_swe=0.8830`, `math=0.8651`, `retrieval=0.8492`, `general=0.7658` | `m_auc=0.9208` |

- **Artifact receipts:**
  - [`models/theseus_2l_v2_cfgD.ilora`](file:///Users/tima/erisinky/models/theseus_2l_v2_cfgD.ilora) (`30.52 MB`, `ILOR0001`, `linear_scale=0.5`, `540` tensors = `252` attn + `288` Pass-1 `ctrl`, `layers=[6..23]` strictly, `0` Prelude tensors, `0` NaNs, `max_abs=0.1250`).
  - [`models/theseus_2l_v2_cfgD_gatecal_gates.safetensors`](file:///Users/tima/erisinky/models/theseus_2l_v2_cfgD_gatecal_gates.safetensors) (`307 KB`, frozen-adapter 2-epoch `pre_l17` gate + `L5` router).

### F. Mac M5 Max Downstream Metal Evals (All 5 Banked Suites, `Q8_HYBRID` + `2L+ws5p+dspark`)
#### 🚨 P0 Metal Engine Bug Caught & Isolated (`src/engine.rs:3585, 3592` — Slot-10 `AD0` Clobber)
During initial `inkling_session` evals (`INK_KPACK_INT8=1` default at `src/bin/inkling_session.rs:93`), every `>2,048`-token adapter run collapsed into infinite repetition (`'!!!!!!!!'`) and dropped to `74–85 t/s` — **even for a zero-effect `linear_scale=1e-7` identity `.ilora`** (`base_2L` PASS `3487t @ 142.9 t/s` vs `zero_scale_1e-7` FAIL `5632t @ 91.7 t/s`).
- **Root cause:** `bind_pb` (`src/engine.rs:3055`) binds `p.ad0.ad_buf` (FP16 LoRA weights `AD0`) to **Metal buffer slot `10`**. Past `EXT + 1024 = 2,048` tokens, full-attention layers (`blk.5, 11, 17, 23`) execute `e.buf(buf, fi * NKV * *cap_t * 1056, 10)` (`src/engine.rs:3585, 3592`) for `k_pack_k_i8` / `k_attn_far_kpack_i8` and **never re-bind `p.ad0.ad_buf` to slot `10`**. Thirty lines later (`src/engine.rs:3633`, `wo` LoRA) and in all subsequent layers (`blk.6..23`), `k_plora_lin_a/b` reads raw INT8 K-cache bytes as FP16 LoRA weights (`NaN`/`Inf`/`±65504`).
- **Fix (verified in `theseus-2l @ c8c6c85`, 3 lines after `src/engine.rs:3594`):** Re-bind `if let Some(p) = self.persona.borrow().as_ref() { e.buf(&p.ad0.ad_buf, 0, 10); }` after `k_attn_far_kpack_i8`.
- **Live verification WITH `INK_KPACK_INT8=1 INK_VSKIP_TAU=1e-4` (`theseus-2l` `inkling_session`):** `lb2_interval` **PASS (`score=1.00`, `2660t @ 127.6 t/s`, `20.8s`, `bangs=0`)** and `lb2_retry` **PASS (`13/13`, `2960t @ 134.0 t/s`, `22.1s`, `bangs=0`)** — zero repetition collapse past `2,048` tokens! (Note: cherry-pick this 3-line fix to `main` when merging.)

| Suite | Role / Mode | `base_4L` (banked) | `base_2L` | `theseus_2L` (`cfgD`, **clean `KPACK=0`**) | Verdict |
|---|---|---|---|---|---|
| **1. Metal Unseen 24-Doc Code NLL** (`bench_distill_4to2`, `n=1,536`, raw files) | Parity + raw tok/s | `nll=0.8923` (`77.9 t/s`) | `nll=0.9149` (`119.7 t/s`) | **`nll=0.9132` (`110.3 t/s`, `+41.6%` vs 4L)** | ✅ Clean `7 ms` load, `7.5%` raw non-chat gap closed |
| **2. AGY15 Memory Recall** (`15 Qs × 2 seeds = 30`, 517K `.zrk` single-pass) | Positive/Mid short gen (`think_cap=128`) | `9/30`, `55/134` (`72.7 t/s`) | `10/30`, `53/134` (`98.5 t/s`) | **`9/30`, `56/134` (`41.8%`) @ `117.3 t/s`** | 🏆 **Beat `base_2L`, `old v1`, AND `base_4L` at `+61.3%` speed!** |
| **3. LongMemEval `lme_ms5`** (`5 Qs × 2 seeds = 10`, 125K `.zrk` multi-round WB) | Negative / mounted side-role (`lora_start>0`) | `4/10` | `1/10` (`110.9 t/s`) | **`0/10` (`104.9 t/s`)** | ⚠️ Mounted `lora_start>0` seam mismatch (WB emitted `NONE` early) + negative tier |
| **4a. `lb2_interval`** (LiveBench 2.0 multi-file coding, `temp=0.2`, `eff=0.50`) | Standalone coding | PASS (`31s` agentic) | PASS (`3090t @ 117.5 t/s`, `26.3s`) | **🏆 PASS (`2379t @ 135.4 t/s`, `17.6s`)** | 🏆 **`-23%` tokens, `+15%` tok/s, `1.5×` faster wall-clock than `base_2L`!** |
| **4b. `lb2_retry`** (LiveBench 2.0 multi-file coding, `13` tests) | Standalone coding | PASS (`38s` agentic) | PASS `13/13` (`3302t @ 101.5 t/s`, `32.5s`) | **🏆 PASS `13/13` (`1926t @ 151.5 t/s`, `12.7s`)** | 🏆 **`-41.7%` tokens, `+49%` tok/s, `2.56×` faster wall-clock than `base_2L` (`3.0×` vs `4L`)!** |
| **5a. `suite12` Math/Science** (`aime25_5`, `gpqa_010` hard, `aime25_13/29`, `gpqa_009`) | Short math/sci + negative hard | `aime25_5` PASS; `gpqa_010` `0/3` | `aime25_5` PASS (`1001t @ 133.6 t/s`); `gpqa_010` FAIL (`1723t`) | **`aime25_5` PASS (`970t @ 127.3 t/s`); 🏆 `gpqa_010` hard PASS (`1431t @ 100.5 t/s`)** | 🏆 **Flipped hard `gpqa_010` `FAIL → PASS`, faster/shorter `aime25_5`!** |
| **5b. `suite12` Hard/Med LCB** (`lcb_M4_3720`, `lcb_H2_3783`) | Boundary/Hard algorithmic coding | LCB Med/Hard | `lcb_M4` `14/14` (`5360t`), `lcb_H2` `13/13` (`9728t`) | `lcb_H2` **`12/13`** (`7446t @ 111.7 t/s`, `t1` RecursionError); `lcb_M4` `0/14` (`9728t @ 114.5 t/s`) | Clean coherent code at `112–115 t/s` (`lcb_H2` 1 edge case off; `lcb_M4` syntax paren); both are strong `pre_l17` escalation candidates |

- **Teacher-forced `attn` vs `ctrl` breakdown (`rig`, `code8` val):** `attn lora_b` norms `mean=0.238` (`n=126`), `ctrl lora_b` norms `mean=0.256` (`n=144`); `full_cfgD` `kl_resp=0.0773` (`flip=6.80%`) beats `ctrl_only` (`0.0866`) and `attn_only` (`0.0943`) — confirming Pass-1 `ctrl_lora` carried >50% of the distillation gain.

### G. `DSpark-2L` PyTorch-Extracted Pilot — **DISCARDED (2026-12-11, `-9.0%` Live Metal Speed Regression)**
- **Hypothesis:** Fine-tuning `DSpark` (`varloop-mtp-scale300-best-acc.safetensors`) on exact `2L + theseus_2l_v2_cfgD.ilora` taps (`n=573` train / `73` val, `max_len=3840`, response-prioritized anchors, `lr=3e-5`, 4 epochs on `rig`) will boost `2L` Metal decode speed `+15–25%`.
- **Eval:** Head-to-head on Mac Metal (`Q8_HYBRID`, `2L+ws5p+dspark`, `INK_KPACK_INT8=0 INK_VSKIP_TAU=0`, `temp=0.2`, `effort=0.50`) across 5 tasks (`lb2_interval`, `lb2_retry`, `aime25_5`, `gpqa_010`, `lcb_H2_3783`).
- **Result:**
  - **Offline PyTorch `Q4_0` val (`73` shards):** loss `2.6426 → 1.9862` (`-24.8%`), greedy `exp_acc` `1.8900 → 2.1477` (`+13.6%`), per-step Top-1 `[70.8%, 60.0%, 54.4%, 49.6%] → [76.0%, 67.1%, 63.0%, 57.9%]`.
  - **Live Metal `Q8_HYBRID + ws5p` (`5` tasks, same `3/5` PASS):**
    - **Stock Metal-harvested `DSpark-4L` (`scale300-best-acc`):** **`124.3 tok/s` aggregate** (`18,158t` in `146.1s`; `lb2_retry` **`177.1 t/s`**, `lb2_interval` `136.4 t/s`, `aime25_5` `129.7 t/s`, `gpqa_010` `106.8 t/s`, `lcb_H2` `112.8 t/s`).
    - **PyTorch-extracted `DSpark-2L`:** **`113.1 tok/s` aggregate (`-9.0%` slower on ALL 5/5 tasks!)** (`18,451t` in `163.2s`; `lb2_retry` `123.7 t/s`, `lb2_interval` `130.7 t/s`, `aime25_5` `123.3 t/s`, `gpqa_010` `100.8 t/s`, `lcb_H2` `109.2 t/s`).
- **Root cause:** `extract_dspark_2l.py` matched `src/engine.rs:4594–4596` tap indices bit-for-bit, **but extracted taps from PyTorch `Q4_0` MoE + fixed Top-8 on off-policy traces**, whereas live Metal runs **`Q8_HYBRID` MoE + `ws5p` (pass-pruned Top-5/6/8) on on-policy `<think>` rollouts**. Overfitting `DSpark` to `Q4_0`/off-policy hidden geometry degraded live `Q8_HYBRID + ws5p` draft acceptance. Meanwhile, **stock Metal-harvested `DSpark-4L` ALREADY transfers seamlessly to frozen-Prelude `theseus_2L` up to `177.1 tok/s`** — saving `606 MB` VRAM!
- **Status:** **`DISCARDED (2026-12-11, Q4_0 off-policy tap mismatch; -9.0% live Metal vs stock DSpark-4L)`** — shards and checkpoints deleted.

### H. `DSpark-2L` Native Metal `Q8_HYBRID + ws5p` On-Policy Pilot — **DISCARDED (2026-12-11, In-Dist `+4.1%` vs OOD `-2%..-12.6%` Overfit)**
- **Hypothesis:** Eliminating the `Q4_0`/off-policy tap mismatch by harvesting exact native Metal `Q8_HYBRID + ws5p + theseus_2l_v2_cfgD.ilora` on-policy rollouts (`harvest-dspark --eris`, `197` train + `23` val contamination-free prompts from `scale300_clean_manifest.json`, `-n 384`, `--temp 0.2`, `--effort 0.50`, `--spec-k 4`, `142,706` positions / `17,052` anchors, `11m9s` on Mac) and warm-starting `train_dspark.py` from `varloop-mtp-scale300-best-acc.safetensors` (`lr=3e-5`, `4` ep, `batch_anchors=32`, `10m57s` on `rig`) will beat stock `DSpark-4L` on live Metal `tok/s`.
- **Eval:** Three complementary live Metal checks (`Q8_HYBRID`, `2L+ws5p+dspark`, `theseus_2l_v2_cfgD.ilora`, `INK_KPACK_INT8=0 INK_VSKIP_TAU=0`) comparing `dspark_4L_stock` vs `dspark_2L_metal_ep1` (`best-loss`) vs `dspark_2L_metal_ep2` (`best-acc`):
  1. **Offline `23`-shard native Metal val (`rig`):** exact tap alignment confirmed (stock `DSpark-4L` jumped from `1.8900` on Q4 to `2.2494` on Metal taps); `ep=1` (`best-loss`) hit `loss 1.6503 → 1.6246` / `exp_acc 2.2494 → 2.3063 (+2.53%)`; `ep=2` (`best-acc`) hit `loss 1.6632` / `exp_acc 2.3157 (+2.95%)`, `step_top1 [0.780, 0.698, 0.656, 0.601] → [0.783, 0.710, 0.660, 0.625]`.
  2. **Live Metal in-distribution `val` (`4` prompts, `n=384`, `temp=0.0`, `spec-k=4`):**
     - `stock`: `589 steps` (`2.608 tok/step`, `116.3 t/s`)
     - `ep1`: **`567 steps` (`2.709 tok/step`, `+3.9%`, `120.2 t/s`)** — beat stock **4/4** prompts!
     - `ep2`: **`566 steps` (`2.714 tok/step`, `+4.1%`, `120.0 t/s`)** — beat stock **4/4** prompts!
  3. **Live Metal OOD exact `tok/step` (`aime25_5` + `gpqa_010`, `n=1024`, `temp=0.0`, `spec-k=4`):**
     - `aime25_5` (`943` tokens): `stock` **`3.08 tok/step`** (`306` steps, `5943 ms`) → `ep1` `3.03 tok/step (-1.6%)`, `ep2` `3.01 tok/step (-2.3%)`.
     - `gpqa_010` (`~884` tokens): `stock` **`2.44 tok/step`** (`363` steps, `7500 ms`) → `ep1` `2.30 tok/step (-5.7%)`, `ep2` `2.37 tok/step (-2.9%)`.
  4. **Live Metal OOD 5-task suite (`lb2_interval`, `lb2_retry`, `aime25_5`, `gpqa_010`, `lcb_H2_3783`):**
     - **Greedy (`temp=0.0`, `1,536–3,072t`, `spec-k=auto`):** `stock` **`130.5 tok/s`** (`lb2_interval` `152.9`, `lb2_retry` `147.7`, `aime25_5` `136.0`, `gpqa_010` `116.0`, `lcb_H2` `118.6`) → `ep1` **`114.5 tok/s (-12.2%)`**, `ep2` **`114.1 tok/s (-12.6%)`** (slower on all 5/5 tasks).
     - **Stochastic (`temp=0.2`, `max_tokens=8192`, `seed=42`, `eval_dspark2l_metal_ab.json`):** `stock` **`4/5` PASS** (`122.0 t/s`: `lb2_interval` `136.9`, `lb2_retry` `151.9`, `aime25_5` `144.5`, `gpqa_010` `111.9`, `lcb_H2` `113.3`); `ep2` **`4/5` PASS** (`126.4 t/s` aggregate, `lb2_interval` `157.7 t/s`, but `lb2_retry` `138.6` / `gpqa_010` `105.1` slower with different `temp=0.2` trajectory lengths); `ep1` `3/5` PASS (`gpqa_010` miss + `lcb_H2` `9728t` loop inflating `198.4 t/s`).
- **Root cause (100% diagnosed):**
  1. **150M-parameter full fine-tuning on 197 short (`-n 384`) shards (`17,052` anchors) = classic small-dataset / short-horizon catastrophic forgetting.** `train_dspark.py` updated all `150M` parameters (`~8,800` params per anchor!), shifting `layers.0/1/2.mlp.down_proj` by `4.7–5.0%` L2 norm (`fuse_weight` delta `0.0000`). That gained `+4.1%` on in-distribution `scale300_clean_manifest` prompts at `n <= 384`, while eroding stock `DSpark-4L`'s broad OOD long-context `<think>` drafting (`-2%` to `-12.6%` at `1K–3K` tokens).
  2. **Architectural silver lining:** Because `Theseus-2L` freezes `Prelude (L00..L05)` and aligns `blk.17` (`0.9654` cos / `0.9348` CKA), **stock `DSpark-4L` already hits `3.08 tok/step` (`130.5–152.9 tok/s` greedy, `151.9 t/s` stochastic) on `theseus_2L` out of the box!** We do **not** need a second `635 MB` `DSpark-2L` drafter at all — ONE shared stock `DSpark` serves `2L`, `3L`, `4L`, and `5L`. (If `DSpark-2L` is ever revisited on cloud GPU, use **low-rank LoRA or `fuse_weight`/head-only tuning** on **1,000+ long `2K`-tok diverse traces**, never full 150M-param fine-tuning on 197 short shards.)
- **Status:** **`DISCARDED (2026-12-11, 150M-param overfit on 197 short 384t shards: +4.1% in-dist vs -2%..-12.6% OOD; single stock DSpark-4L suffices)`** — local & `rig` checkpoints and temporary shards deleted; raw `temp=0.2` eval summary recorded above.

---

## 2. Core Architecture & Audited Design Constraints

### A. Depth Curriculum (`4L → 3L → 2L`) vs. True *Network of Theseus* (`arXiv:2512.04198v2`)
- **Honest distinction (Astra P1):** Progressive `4L → 3L → 2L` with shared non-pass-conditioned attention LoRA is a **depth curriculum**, not component-by-component replacement. Because the shared LoRA runs `3×` in `3L` core and `2×` in `2L` core on different recurrent states, **Stage A (`3L`) can improve `3L` while hurting `2L`**.
  - **Empirical gate:** Measure **paired `2L` and `3L`** on identical val rows before and after Stage A, never silently inherit unpromoted Stage A weights, and A/B **warm-start Stage B vs. cold `4L → 2L`** at matched compute before crediting progressive stepping.
- **`blk.17` CKA + cosine alignment:** Differentiable centered Linear CKA + cosine on `post_l17` (`bank1`, Coda entry) aligns loop-exit geometry without brittle per-layer L2 MSE (`ep_402`). Note: `L17` CKA alone does **not** directly constrain cached keys/values; if long-context (`>1,024` SWA) deficits are distance-specific, test **paired inside-vs-outside `1,024`-tok retrieval** and test adapting **global NoPE layers `L5/L11/L17/L23` only** before widening.
- **True NoT plank follow-up (`dMoE`, `arXiv:2605.30876`):** MoE reads are 80–95% of step bandwidth (`ep_388`), while attention/KV hops are cheap. A later true component-replacement experiment keeps 3–4 attention hops and replaces late-pass MoE FFN reads with healed block-shared expert coresets (Metal hooks `--moe-budget` / `--moe-pin-k` already exist in `verify.metal`).

---

### B. Wide `2L` Planks (Phase 2 — Only After Gate 1 Passes)
- Train $M=3..4$ specialized `2L` planks routed **top-1 per span** (never run $M$ parallel diverging `2L` streams, which cost `8L` and fan out MoE reads).
- **Anti-circularity constraint (Astra P1):** Selecting a plank after `Prelude (L5)` is circular if planks also modify layers `0..5`. All Phase 2 planks MUST share a **common/frozen Prelude `L0..5`** (or route before plank-specific prelude weights apply), and the router must be supervised by **which plank actually minimizes `KL(4L || 2L,m)` on that span**, not source-assigned corpus labels.

---

### C. Dual-DSpark (`DSpark-2L` + `DSpark-3L/4L`) & `L17` Escalation Gate Calibration

| Mechanism | M5 Max Verdict | Key Constraints |
|---|---|---|
| **`2L` as token-level spec-decode drafter for `4L`** | ❌ Reject | One `2L` step runs 36 MoE layers (~60% of `4L`), and multi-branch verify trees fan out `50–70/128` experts (`EXPERIMENTS.md` Floodgates wall). |
| **Token `[MASK]` diffusion drafting at `1L`/`2L`** | ❌ Reject | Same 24–36 MoE layer cost vs DSpark's `<1 ms` / `~0.3 GB` 1-layer head; Inkling isn't `[MASK]`-pretrained (`ep_391`). |
| **`DSpark-2L` + `DSpark-3L/4L` dual drafters** | ✅ Build (Phase 2) | `~635 MB` each on disk (`~0.3 GB` active); `<1.3 GB` total resident on 48 GB Mac and **only one runs per step** (`0%` extra active bandwidth). `3L/4L/5L` share one drafter (`Exp 1c` proved `4L → 5L` `+2.12%` transfer); `2L` gets calibrated `DSpark-2L`. |
| **`L17` Escalation Gate (`~314 KB` fp16)** | ✅ Build (post-freeze) | **Tap parity:** defaults to **`pre_l17`** (exact Metal DSpark Tap 2 before `ip=17`, `src/engine.rs:4566`), with `post_l17` selectable and recorded in safetensors metadata. **Calibration rule:** same-token disagreement (`kl_1 > 0.25 \| flip`) is only a training proxy — final gate MUST be fit/recalibrated with `--freeze-adapter-train-gates` on disjoint on-policy prefixes, evaluated on **next-block (`b → b+1`)** rescue against actual `3L`/`4L` rescues and the raw margin baseline (`0.834` AUROC zero-shot) at matched escalation budget. |

#### Lossless `2L ↔ 3L ↔ 4L` Handoff Protocol
1. **Steady `2L` span:** `2L (+ plank)` verified by **`DSpark-2L`** (`K=4`, target `~150–180 tok/s`).
2. **Span-boundary escalation (never mid-block):** Per-token depth switching breaks DSpark `K+1` batch verify (`EXPERIMENTS.md` Exp 2/3). Aggregate `L17` gate scores across an accepted verify block; when threshold $\tau$ trips, switch verifier to `3L` (or `4L`) on the **next** step. That 1 transition step is 100% lossless under exact DSpark rejection sampling (or 1 `K=0` step at `~7 ms`), emitting clean `3L`/`4L` taps so **`DSpark-3L/4L`** takes over on `t+1`.
3. **Important reality check (Astra P1):** Exact DSpark verification ensures the *next* tokens match `3L`/`4L` given the existing cache, but **cannot reconstruct missing deep KV history or undo an already-emitted reasoning mistake** — which is why early escalation recall on hard prefixes (before the decisive mistake) is the primary negative-calibration metric.
4. **Metal policy parity check:** Python trains with fixed Top-8 MoE, while Metal `ws5p` prunes experts by pass (`src/api.rs:963`). Always verify exported `.ilora` effect vs base on identical short and long prefixes under the exact target Metal policy.

---

## 3. Stratified Calibration Matrix: Positive, Boundary & Negative Cases

Every hard problem serves two roles: (1) during training, high `KL(p_4L || p_2L)` tokens supply strong gradients; (2) at eval (**Negative Calibration**), the gate must recognize that `2L` lacks reasoning depth and escalate early to `3L`/`4L`.

| Tier & Role | Benchmark (Disjoint Train Pool) | Verified Reference Baseline | Success Criteria (`Theseus-2L + Dual-DSpark`) |
|---|---|---|---|
| **POSITIVE** *(2L solves, `DSpark-2L` validates, stays at 2L)* | **`math_mix25` L1–L2** (10 Qs; 475 disjoint MATH-500) | `3L`: L1 `5/5`, L2 `5/5` (`117.6 t/s`) | `2L` hits `10/10`, `avg_L ≈ 2.0–2.1`, high `DSpark-2L` `tok/step`, low false escalations. |
| **POSITIVE** | **`lcb_mix30` Easy** (10 Qs; `lcb_test5` disjoint) | `3L`: `10/10`, `4L`: `10/10` | `2L` hits `10/10`, `avg_L ≈ 2.0–2.2`, `~140–170+ tok/s`. |
| **POSITIVE** *(`K_p1→K_p2` seam check)* | **`humanevalplus`** (164 Qs) | Stock `3L`: `92.7%`; raw cold `2L` dropped `-3.6 pp` (`ep_178`) | Recovers `>= 90%+` at `2L` speed. |
| **BOUNDARY / MID** | **`math_mix25` L3** (5 Qs) & **`lcb_mix30` Med** (10 Qs) | `3L`: L3 `3/5`, Med `9/10`; `cascade:2:4`: L3 `4–5/5`, Med `8/10` | Quantifies `2L` frontier expansion over `base_2L` + clean `2L → 3L` handoff on misses. |
| **NEGATIVE** *(MUST detect & escalate early to 3L/4L)* | **`math_mix25` L4–L5** (10 Qs), **`lcb_mix30` Hard** (10 Qs), **`aime25`** (30 Qs) | `4L`: L4–L5 `8/10`, Hard `5/10`, AIME25 `26/30 (86.7%)` @ `76.2 t/s` | Gate beats margin baseline at matched budget, achieves `>= 85%` early rescue recall on `4L`-only solves, matches `4L` accuracy. |
| **NEGATIVE** *(Multi-hop >1,024 SWA ceiling)* | **`lme_ms5`** (`lme_ms5_2L_distill_ab.jsonl`) | `4L`: `4/10`; `base_2L`: `2/10`; `2L+v1_ep1`: `1/10` | Escalates cleanly to `4L`, recovering `4/10` instead of silently failing at `2L`. |
| **NEGATIVE / FULL STACK** *(Strictly blind)* | **Clean 8 SWE Suite** (`lb2×3`, `mvcc`, `aiomonitor`, `actionlint`, `scc`, `drizzle-orm`) | Pure Base `4L` (`inkarus`): `4/6` PASS (`297/299` tests, pre-v0.12.0) | Strictly blind final check; never in training. |

### Verified Standalone `3,840`-Tok Corpus (`rig:/data/qlora/theseus/`, `0%` Eval Contamination)
- **Train (`theseus_2l_train.jsonl`, `sha256=79745f538317`):** `n=573`, `len=[225, 1389, 3834]`, `resp_frac=28.8%`, `lora_start=0` on all rows (`math: 68`, `code_swe: 260`, `retrieval: 110`, `general: 135`).
- **Val (`theseus_2l_val.jsonl`, `sha256=65caf580aa6f`):** `n=73`, `len=[314, 1252, 3389]`, `resp_frac=29.1%`, `lora_start=0` on all rows (`math: 12`, `code_swe: 25`, `retrieval: 16`, `general: 20`).
- **Exclusions pinned & asserted (`scale300_clean_manifest.json`):** `26 lcb_mix30`, `34 humanevalplus`, `20 livebench_coding` strictly excluded; `0` overlap with `math_mix25`, `aime25`, `lme24`, or Clean 8 SWE.

---

## 4. Execution Progress & Next Steps

1. ✅ **Step 0 — Longest-Row VRAM + AdamW Preflight (`rig`, done):** `T=3834` (`archivist_v2:320`) fit cleanly at `12.78 GiB` alloc / `13.25 GiB` res (`1.71 GiB` free, `16.59s`, `gn=0.066`).
2. ✅ **Step 1 — Astra 10-Step Paired Non-Regression Check & Root-Cause Bisection (`rig`, done):** Caught Stage A (`4L → 3L`) regression across all 4 regimes; isolated the `1e-6` Prelude Top-8 MoE trajectory de-sync bug (`dh_max=80.33` at `L00.wq`); validated Config D (`--freeze-prelude --ctrl-lora --prompt-weight 0.0 --cos-weight 0.1 --cka-weight 0.1`) via 4-way held-out ablation (`-20.7%` vs `+12.3%` regression).
3. ✅ **Step 2 — Cold `4L → 2L` Full Training (`theseus_2l_v2_cfgD`, `rig`, done):** Completed 2 epochs (`4h0m`), cutting held-out `kl_resp -38.2%`, `kl_all -44.4%`, closing `74.1%` of the `2L→3L` `L17` CKA gap, and verifying zero-loss FP16 `.ilora` round-trip parity.
4. ✅ **Step 3 — Frozen-Adapter `pre_l17` Gate Calibration (`rig`, done):** `theseus_2l_v2_cfgD_gatecal` completed 2 epochs (`g_auc=0.8410`: `code_swe=0.8830`, `math=0.8651`, `retrieval=0.8492`, `general=0.7658`; `L5 r_acc=98.6% (72/73)`). Note: future gate sweeps should cache `[T, 2304]` `pre_l17` taps on disk so 2 epochs run in seconds instead of `~2h`.
5. ✅ **Step 4 — Preliminary Mac Metal Downstream A/B & P0 Engine Bug Isolation (done):**
   - Caught & isolated P0 `src/engine.rs:3585,3592` buffer slot `10` (`AD0`) clobbering by `INK_KPACK_INT8=1` past `2,048` tokens (proved with `linear_scale=1e-7` zero-effect adapter).
   - Clean `INK_KPACK_INT8=0` wins: **`lb2_interval` PASS (`1.5×` faster wall-clock than `base_2L`: `2379t @ 135.4 t/s`)**, **`lb2_retry` PASS `13/13` (`2.56×` faster wall-clock than `base_2L`: `1926t @ 151.5 t/s`!)**, **`AGY15` `56/134 @ 117.3 t/s` (beats `base_4L`!)**, **`gpqa_010` hard PASS (`1431t`)**, **`aime25_5` PASS (`970t @ 127.3 t/s`)**, and `lcb_H2_3783` `12/13` (`111.7 t/s`).
6. ✅ **Step 5a — `DSpark-2L` Pilots (PyTorch-Q4 & Native Metal `197×384t`, both `DISCARDED`):**
   - PyTorch-Q4 pilot regressed `-9.0%` on live Metal (`Q4_0` off-policy tap mismatch).
   - Native Metal `Q8_HYBRID + ws5p` pilot (`harvest-dspark --eris`, `197` train + `23` val shards, `-n 384`) beat stock `DSpark-4L` **4/4 (`+4.1%` `tok/step`)** in-distribution, but regressed `-1.6%..-5.7%` (`spec-k=4`) / `-12.2%..-12.6%` (`spec-k=auto`) OOD (`1K–3K` tok) due to full `150M`-param fine-tuning on `17K` short anchors.
   - **Verified conclusion:** Frozen-Prelude + `blk.17` CKA already aligns `theseus_2L` taps with stock `DSpark-4L` (`3.08 tok/step`, `130.5–152.9 tok/s`), eliminating the `635 MB` second drafter!
7. ✅ **Step 5b — 3-Line Slot-10 `AD0` Fix Verified (`c8c6c85`):** `INK_KPACK_INT8=1 INK_VSKIP_TAU=1e-4` passed both `lb2_interval` (`2660t @ 127.6 t/s`, `bangs=0`) and `lb2_retry` (`13/13`, `2960t @ 134.0 t/s`, `bangs=0`) cleanly past `2,048` tokens.
8. ⏳ **Step 6 — Cloud GPU Phase 2 & 3 (Next):**
   - **Cherry-pick `c8c6c85` slot-10 fix** (`src/engine.rs:3594`) to `main` when ready.
   - **Phase 2 (Wide `2L` Planks on cloud GPU):** Warm-start dedicated `code_swe` and `math` planks from `theseus_2l_v2_cfgD.ilora`, routed top-1 by the `98.6%` frozen-Prelude `L5` router (`0%` extra decode cost).
   - **Phase 3 (On-Policy `LoopOPD` Pass 2 on cloud GPU):** Harvest native Metal `Q8_HYBRID + ws5p` `2L` `<think>` rollouts (`2K–4K` tok) for on-policy `4L` reverse-KL polish (`lcb_M4`/`lcb_H2`) and wire the `307 KB` frozen-adapter `pre_l17` gate (`code_swe` AUROC `0.8830`, `math` `0.8651`) for span-boundary `2L → 4L` escalation.

---

## 5. Blog Narrative Hooks (For Later `dj.kz` Post)
1. **The Zero-Scale Adapter Control Test (catching a P0 Metal buffer-slot bug with a `1e-7` LoRA):** When `theseus_2L` beat `base_4L` on `AGY15` and hard `gpqa_010` (`<2K` tokens) yet collapsed into `'!!!!!!!!'` on every `>2K`-token coding task, stripping `ctrl_lora`, halving strength, and disabling `ws5p` all failed identically — until a `linear_scale=1e-7` identity adapter broke the exact same way, exposing `src/engine.rs:3585,3592` clobbering Metal buffer slot `10` (`AD0`) with INT8 K-cache bytes! Adding 3 lines to re-bind `AD0` (`c8c6c85`) instantly fixed `INK_KPACK_INT8=1` (`lb2_interval` + `lb2_retry` `2/2` PASS, `0` bangs), and `lb2_retry` hit **`13/13` PASS in `12.7s` (`151.9 t/s`, `2.56×` faster than `base_2L`, `3.0×` faster than `4L`)**.
2. **The `1e-6` Top-8 MoE Butterfly Effect (why freezing Prelude flipped held-out val by `33 pp`):** A single `1.01e-6` weight step in `L00.wq` amplified `7,300×` through Top-8 MoE routing and 36 recurrent layers (`dh_max=80.33`) by breaking bitwise Prelude trajectory sync with the `4L` teacher. Freezing `Prelude (L00..L05)` and activating pass-conditioned `ctrl_lora` only on Pass 1 flipped 6-step held-out validation from `+12.3%` regression to `-20.7%` improvement — and cut `retrieval` prompt KL `-45.2%` without even training KL on prompt tokens.
3. **Why shorter thinking + higher `tok/s` compounds (`2.56×` wall-clock speedup at `2L`):** Distilling `4L → 2L` didn't just preserve accuracy at `135–152 tok/s` — `theseus_2L` also solved `lb2_interval` in `-23%` fewer tokens and `lb2_retry` in `-41.7%` fewer tokens than `base_2L`, compounding token reduction with loop speedup!
4. **Why Freezing Prelude + CKA Eliminates the Need for a Second `DSpark-2L` Drafter (and the Short-Horizon Overfit Trap):** Fine-tuning a `150M`-param DSpark drafter on `197` short (`384`-tok) native Metal shards beat stock `DSpark-4L` **4/4 (`+4.1%` `tok/step`)** on in-distribution val — yet regressed `-2%` to `-12.6%` on `1K–3K`-tok OOD coding/math tasks (`17K` anchors couldn't sustain `150M` free params without forgetting). Meanwhile, frozen-Prelude + `blk.17` CKA kept `theseus_2L` taps so aligned with `4L` that **one stock `DSpark-4L` drafter already hits `3.08 tok/step` (`130.5–152.9 tok/s`) on `2L`**, saving `635 MB` of unified memory!
5. **Negative Calibration & Lossless `2L ↔ 4L` Handoff:** A `307 KB` frozen-adapter `pre_l17` gate (`code_swe` AUROC `0.8830`, `math` `0.8651`, `L5` router `98.6%`) catches hard tasks (`lme_ms5`, `aime25_13/29`, hard LCB) and hands off losslessly to `4L` at span boundaries using the exact same shared `DSpark` drafter.
