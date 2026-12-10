# erisinky · `turbo-varloop` ("we have frontier at home")

The pure **Rust + Metal 4 inference engine crate** (`inkling` + `inkling::api`), forked from [`Eriskii/erisinky`](https://github.com/Eriskii/erisinky) to push Thinking Machines' variable-loop **Inkling-2-Mini** ([`thinkingmachines/TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research), 26.4B total / 3.4B active 128-expert MoE, 24 physical layers looped `1..5×`, 8 NoPE global layers) toward frontier accuracy **at faster-than-cloud interactive speed** on one 48 GB Apple Silicon laptop.

- **Pure Engine Crate (`this repo`, locked clean at `fork/inkarus`):** Metal 4 kernels (`Q8_HYBRID` / `T_Q8_0`), `1..5` recurrent loop schedules, tuned lossless DSpark (`scale300`) + `AdaptiveK` + `.ilora` `PersonaHook` hot-swap, `V-Skip + INT8 Far-K` long-context attention, Layer-17 probe / Heartbeat / Basin-Lock / dynamic thinking steering, **2-layer Zero-RoPE `.zrk` + in-attention scored KV memory primitives**, `FORK_SESSION`, and the additive `inkling::api` embedding module (`src/api.rs`). Runs standalone via `inkling chat`/`run`/`serve` with zero harness lock-in.
- **Companion Native Rust Harness & Brain Plugins:** [`djkz/inkarus`](https://github.com/djkz/inkarus) — consumes `inkling::api` and turns engine primitives into practical plug-and-play **Brain Plugins** (`[plugins.onto-oracle]`, `[plugins.review]` 7-Skeptic Sheriff, `[plugins.archive]` 1L `.zrk` file KV cache, `[plugins.memory-attn]` scored episodic recall, `[plugins.waves]`, `[plugins.think-close]`). Mounting a Brain Plugin attaches its native tools + optional `.ilora` adapter; unmounting restores pure base weights cleanly.
- **Upstream Engine PR:** [`Eriskii/erisinky#11`](https://github.com/Eriskii/erisinky/pull/11) (synced on branch `turbo-varloop`).
- **Engineering Log & Diagrams:** **[dj.kz — we have frontier at home](https://dj.kz)** (every technique, ablation, dead end, and live receipt).

### Separation of Concerns: Engine vs. Harness (Including the 2-Layer Memory Cache)

| Layer | Owns | Ships In |
|---|---|---|
| **Engine (`inkling` + `inkling::api`)** | **Speed & primitives:** `Q8_HYBRID` Metal 4 kernels, `4L` + `ws5p` + `scale300` DSpark + `AdaptiveK`, **`V-Skip + INT8 Far-K`**, **2-layer memory cache primitives** (L1 content-addressed `1L→4L` Zero-RoPE `.zrk` pack/paste + `F_NOCACHE` disk tier, L2 in-attention `append_scored` query scoring over `.zrk` banks + `Kv256kPool`), `FORK_SESSION`, `<0.001 ms` `PersonaHook` `.ilora` swapping, exact rewind marks. | `this repo` (`erisinky`) |
| **Harness + Brain Plugins** | **Accuracy & practical memory orchestration:** uses engine primitives practically (`plugins/archive` packs read files at `1L .zrk` and pastes ranged slices on demand; `plugins/memory-attn` scores & mounts episodic slabs per turn and unmounts cleanly; `plugins/onto-oracle` + `plugins/review` add grounded code ontology + read-only 7-Skeptic Sheriff with optional `.ilora` hot-swap). | [`djkz/inkarus`](https://github.com/djkz/inkarus) |
| **Benchmark Runners** | **Dumb ticket dispatch only:** provisions container/repo, calls `inkarus-headless run --config PROFILE.toml --ticket TICKET --out ROW`, grades complete working-tree patch via official verifier. Zero agent logic. | `inkarus/scripts/swe/` |

---

## Model Card: `turbo-varloop` vs. Upstream `Eriskii/erisinky` (Same-Machine M5 Max Before/After)

> **Hardware Note (Apples-to-Apples):** Upstream [`Eriskii/erisinky`](https://github.com/Eriskii/erisinky)'s published README numbers (`58–63 tok/s` `--slow`, `80–100 tok/s` `--fast`) were measured on **M5 Pro**. To keep PR #11 comparisons fair and reproducible, all before/after tables below were re-benchmarked **on the exact same Apple M5 Max (48 GB)** comparing upstream `origin/main @ 41f3bd6` directly against `fork/inkarus @ 106d094`.

### 1. Same-Machine M5 Max Engine Speed Sweep (Identical 3L `Q4_K_M` Weights vs. 4L `Q8_HYBRID`)

| Context / Workload | Upstream `Eriskii` 3L Q4 `--slow` | Upstream `Eriskii` 3L Q4 `--fast` | **Ours 3L Q4 `--fast`** *(same weights)* | **Ours 4L `Q8_HYBRID`** *(8-bit + 33% more layers)* |
|---|---:|---:|---:|---:|
| **Short (`79t`)** | `105.76 tok/s` | `149.19 tok/s` (`E[L]=3.98`) | `148.15 tok/s` (`E[L]=3.81`) | `96.87 tok/s` (`E[L]=2.60`) |
| **16K (`17.8K`)** | `81.17 tok/s` | `90.63 tok/s` (`E[L]=2.05`) | **`124.95 tok/s`** (`E[L]=5.03`, **`+37.9%`**) | `89.93 tok/s` (`E[L]=3.60`, matches 3L `--fast`) |
| **64K (`66.3K`)** | `53.17 tok/s` | `54.20 tok/s` (`E[L]=1.61`) | **`55.75 tok/s`** (`E[L]=2.05`, **`+2.9%`**) | `51.17 tok/s` (`E[L]=2.76`) |
| **128K (`133.5K`)** | `35.71 tok/s` | `31.34 tok/s` (`E[L]=1.36`) | **`45.22 tok/s`** (`E[L]=3.06`, **`+44.3%`**) | `22.87 tok/s` (`E[L]=2.57`, 48 GB RAM pressure) |
| **Multi-file read (`16.7K`)** | `137.6 s` (`6/8` raw 4L) | — | — | **`32.1 s` (`8/8` strict, `1L .zrk → 4L`, `4.28×`)** |
| **Memory recall (`40K–49K`)** | `21.34 s` (3–5 turns) | — | — | **`7.03 s` (`0` turns, `0.04 ms` route, `3.0×`)** |

### 2. Why `Q8_HYBRID` + 4L VarLoop? (Near-`Q8_0` Precision at Near-`Q4` Speed & RAM)

- **Only `+2.0 GiB` over Q4 (`18.3 GiB` vs `16.3 GiB`, vs `26.4 GiB` full `Q8_0`):** Keeps lossless 8-bit weights on every precision-sensitive tensor (attention, embeddings, LM head, MoE `down_proj`) while leaving bandwidth-bound `gate_up` at Q4.
- **Stop paying the Q4 overthinking tax:** On hard math + code gates, eliminating Q4 quantization noise cut thinking tokens **`-51.5%`** (`30,571 → 14,822`) and raised DSpark acceptance (`3.04` vs `2.66`), so **4 lossless 8-bit loops run near 3L Q4 wall-clock** despite doing 33% more depth per token.
- **Same-machine M5 Max `n=10` regression guard (`temp=0.6`, `seed=42`):** On easy/saturated first-10 slices (`GPQA #1–10`: `9/10` vs `9/10`; `AIME 2026 #1–10`: `10/10` vs `10/10`; `LiveBench #1–10`: `7/10` vs `8/10`, flipping hard `lb2_00` `FAIL 83.1s → PASS 78.8s`), `4L Q8_HYBRID` confirms zero degradation while running **faster end-to-end wall-clock on GPQA (`199.5s` vs `203.5s`, `-14.8%` tokens)** and **`90%` of 3L Q4 decode speed on AIME (`87.6` vs `97.2 tok/s`)**.
- **Pure-engine vs. full-stack attribution:** On pure text (no tools/LoRAs), `4L + LoopCD(0.25)` + `Q8_HYBRID` delivers the speed/overthinking win (`-51.5%` thinking tokens on hard gates, higher DSpark acceptance) and lifts bare AIME 2025 from `80.0% → 86.7%` and GPQA Diamond (`N=100`) from `75.0% → 79.0%`. Larger full-suite jumps in Section 4 below (`100%` AIME 2025, `90%` LCB v6, `79.3%` LiveBench 2.0) come from pairing this engine with mid-CoT tools (`python_exec` / `wb_check`), Basin-Lock KV rewind, and `.ilora` Brain Plugins — **not** bare `Q8_HYBRID` alone.

### 3. Speed Stack Breakdown (12 Separate Engine Improvements Over `origin/main`)

| # | Lever | Measured Effect | Default / Opt-in |
|---:|---|---|---|
| **1** | **`Q8_HYBRID` mixed 8-bit GGUF** (`18.32 GiB`, `tools/varloop/make_hybrid_q8_gguf.py`) | **`-51.5%` fewer thinking tokens** (`30.6K → 14.8K`), higher DSpark `E[L]` (`3.04` vs `2.66`) | Weight format |
| **2** | **Lossless `scale300` DSpark drafter** (retrained on live `4L+ws5p+LoopCD` taps) | **`+3.50%` `tok/step`** (`+2.27%` median `tok/s`) on 4L; **`+2.12%`** on 5L; `12/12` bit-exact | Default (`varloop-mtp.safetensors`) |
| **3** | **Self-calibrating `AdaptiveK`** (live `b1_ms_ema` cost-aware `K` selection) | **`+9%` to `+29%`** `auto` (`--spec-k 0`) vs. fixed `K` (`41/41` tests) | Default (`--spec-k 0`) |
| **4** | **`ws5p` per-pass MoE pruning** (for 4L/5L VarLoop, wired in `api` + CLI `run`/`chat`) | Lifts 4L `Q8_HYBRID` from `67 → 87–100+ tok/s` | Default in `inkling::api` / `--ws5p` |
| **5** | **Local-1024 pre-pass + per-key `simd_ballot` `V-Skip`** (decode + `verify.metal`) | **`+20.5%` @ 66K** (`KL < 1e-3`), **`+53.8%` @ 142K** (`32/32` exact), `-11.5%..-18.1%` verify ms | `INK_VSKIP_TAU=1e-4` |
| **6** | **SIMD-interleaved INT8 Far-K packing (`k_pack_k_i8`) + 96-split V-Skip** | **`45.55 tok/s` @ 157K** (`KL=3.81e-5`, `32/32` exact); **`+44.3%` @ 128K** on 3L Q4 | `INK_KPACK_INT8=1` |
| **7** | **Fused verify router Q4_K activation precompute + `cnt=5..8` MoE specialization** | Cuts MoE router + `k_moe_u_gu_p` overhead across `T=5..8` | Always on |
| **8** | **Exact 5/7-row fused LM-head top-k + stage-by-stage multi-hook batching** | Drops padded duplicate verify rows (`T=5,7`); collapses multi-hook barriers to `3` | Always on |
| **9** | **`1L → 4L` Cross-Depth Zero-RoPE `ZRK2` Q8 KV cache + `F_NOCACHE` + NVMe lookahead** | **`4.28×` faster multi-file reads** (`137.6s → 32.1s`, `11.2×` prefill); **`3.0×` faster memory recall** (`21.3s → 7.0s`) | Default in `inkling::api` / `inkarus` |
| **10** | **GPU-blit `FORK_SESSION` + multi-seq verify & `step_ride` ride-along** | Forks full KV/conv/DSpark state in **`90–103 ms`**; `step_ride` runs `1–3` riders at **`0.89–0.91×`** Main | `inkling::api` |
| **11** | **In-process `PersonaHook` / `AdapterPool` `.ilora` hot-swap** | **`<0.001 ms` in-proc / `<0.1 ms` HTTP** pointer move per `17 MiB` role | `inkling::api` / `inkarus` |
| **12** | **Thinking-only `L17-Coda` dynamic steering + `4L↔3L` Heartbeat / Basin-Lock** | Compresses thinking only (`0.000%` effect on answer); `-36%` wall on Heartbeat; `<1 ms` rewind | `--think-compress` / `+dyn_think` |

### 4. Full-Suite Accuracy vs. Base 3L & 2026 Frontier Peers *(Exact Stack Labeled Per Row)*

| Benchmark | Base Inkling 3L | **Full `turbo-varloop` Stack** | Stack Used | Qwen4-35B-A3B | DeepSeek-V4 Pro | GPT-6.2 Sol | Claude Sonnet 5.5 |
|---|---:|---:|---|---:|---:|---:|---:|
| **Official AIME 2025** (`N=30`) | `80.0%` / `83.3%` | **`86.7%`** *(bare)* · **`100.0%`** *(w/ tools)* | Bare `4L+LoopCD` vs. mid-CoT `python_exec` | — | `100.0%` *(V4)* | — | — |
| **Official AIME 2026** (`N=30`, 32K cap) | — | **`90.0%` (`27/30` strict)** | `4L+LoopCD` + mid-CoT `python_exec` | — | `96.7%` | — | — |
| **LiveCodeBench v6** (`lcb_mix30` blind) | `76.7%` | **`90.0%` (`27/30`)** | `4L` + Round-4A KL-GRPO `.ilora` | — | `93.5%` | — | — |
| **LiveBench 2.0 Coding** (`N=128`) | `59.0%` *(bare 3L)* | **`79.3%` strict** (`84.6%*` relaxed) | `4L` + Basin-Lock rewind + harness (`wb_check`) | — | — | `83.7%` | `77.2%` |
| **GPQA Diamond** (`N=100`) | `75.0%` | **`79.0%`** *(Physics `90.0%`)* | Bare `4L+LoopCD` (no tools/LoRA) | `86.9%` | `92.4%` | `96.0%` | `95.6%` |
| **6-Lang Adversarial Review** (Cold Sheriff v3) | `88.6%` *(v1)* | **`97.1%` (`34/35`)** · `8.3%` FP | `4L` + Cold Sheriff v3 `.ilora` + `.zrk` bus | — | — | — | — |
| **DeepSWE v1.1** (overnight monolithic) | `48.2%` | **`15.4%` (`2/13` binary)** · *4 at 95–99%* | *active cliff — moved to `djkz/inkarus`* | `61.8%` | `62.8%` | — | `48.2%` *(S5)* |
| **Terminal-Bench 4.1** (4-task cliff) | `5.6%` | **`0/4` overnight** · *climbing in `inkarus`* | *active cliff — moved to `djkz/inkarus`* | `21.2%` | — | `61.5%` | `70.6%` *(4.0)* |

> **Honest Snapshot (Where We Are Right Now):** The **pure engine** (`this repo`, locked clean at `Q8_HYBRID + 4L + ws5p + scale300 + V-Skip + INT8 Far-K`) owns speed, `-51.5%` lower overthinking on hard gates, and `2-layer .zrk` KV primitives. The full-suite accuracy peaks above (`100%` AIME 2025, `90%` LCB v6, `79.3%` LiveBench 2.0) combine the engine with mid-CoT tools, Basin-Lock KV rewind, and `.ilora` adapters — all multi-file SWE harness & Brain Plugin work now lives in [`djkz/inkarus`](https://github.com/djkz/inkarus) (`[plugins.onto-oracle]` + `[plugins.review]` + `[plugins.archive]`), evaluated on our Clean-8 SWE suite (`mvcc-lsm-compaction` + 4 clean DeepSWE repos + 3 LiveBench 2.0 tasks).

*(Full apples-to-apples peer audit: [How Close Is an 18 GiB Laptop Model to DeepSeek-V4, Sol & Sonnet 5.5?](https://dj.kz/posts/pr11-system-card-vs-frontier))*

---

## Read the Engineering Log on [dj.kz](https://dj.kz)

Instead of duplicating derivations here, every subsystem links directly to its write-up, figures, and failure log:

### Architecture, Quantization & Metal 4 Speed
- [What Actually Is a Looped NoPE Transformer?](https://dj.kz/posts/what-is-a-looped-nope-transformer) — shared-basis math ($h^{(p+1)} = F_\theta(h^{(p)})$), NoPE vs. RoPE boundaries, and 128-expert MoE tradeoffs
- [Can Higher Quantization Precision Actually Make a Model Faster?](https://dj.kz/posts/q8-hybrid-precision-as-speed) — `Q8_HYBRID` (`18.32 GiB`, `-51.5%` thinking tokens, `103.3 tok/s` lossless 8-bit beating lossy 4-bit shortcuts on DSpark acceptance `3.04` vs `2.66`)
- [Can a Looped MoE Draft at 1L and Verify at 5L — or Does Bandwidth Kill It?](https://dj.kz/posts/metal4-dspark-floodgates-moe-wall) — why Floodgates hit `0.78×`, and how Metal 4 + DSpark scaled from `33.1 → 104+ tok/s`
- [Can We Run L2 Ahead of L1 — and Why Isn't Our M5 GPU at 100%?](https://dj.kz/posts/flashattention-ane-wavefront-loops) — M5 Max byte audit killing Wavefront pipelining (`29.1/32` MoE fan-out) before writing a single shader
- [Can We Read Files at 1L and Digest Them with a 5L Burst?](https://dj.kz/posts/track2-1l-zrk-pack-into-4l-seat) — `1L .zrk` packing into a `4L` seat (`4.28×` faster, `8/8` strict) + 16-token `5L` burst flipping `+4` hidden C++ tests

### Recurrent Depth, Layer-17 Control & Thinking-Time Execution
- [Do More Transformer Loops Always Make a Model Smarter?](https://dj.kz/posts/four-loop-loopcd-sweet-spot) — why `4L` peaks, `5L` drops on static text, and `LoopCD-Hidden` ($\omega = 0.25$) lifts AIME 2025 to `86.7%`
- [What Happens If the Model Runs Python Inside Its Own Thinking?](https://dj.kz/posts/mid-cot-python-exec-aime-100) — intercepting `python_exec` + `wb_check` / `wb_bench` inside `<|content_thinking|>` for `30/30` AIME 2025
- [Can Layer 17 Tell When to Cruise at 3L Instead of Paying for 4L?](https://dj.kz/posts/layer17-heartbeat-coda-steering) — zero-training `4L ↔ 3L` Heartbeat (`-36%` wall-clock, `68%` 3L cruise)
- [Can a Model Catch Its Own Death Spiral and Rewind Attention in `<1 ms`?](https://dj.kz/posts/layer17-basin-lock-zero-rope-whiteboard) — `144 KiB` Layer-17 Basin-Lock EMA (`bcos`) + `<1 ms` Zero-RoPE KV rewind (`14/31` LiveBench spirals rescued)

### `$1` RL, Adversarial Reviewers & Multi-File SWE Harnesses
- [Can You RL-Train a 26.4B Looped MoE on One GPU for $1?](https://dj.kz/posts/one-dollar-kl-grpo-looped-moe) — frozen-expert `rank=8` NativeQuant KL-GRPO (`19.5 GB` VRAM, `17.13 MiB` `.ilora`, `76.7% → 90.0%` LCB)
- [Why Did an Untrained Base Model Beat Our Coding LoRA on Real Repos?](https://dj.kz/posts/cold-sheriff-mechanical-oracle-base4l) — clean `4L` Base builder + `17 MiB` Cold Sheriff reviewer (`92 → 33` tools) + Mechanical Oracle
- [Can One 17 MiB Critic Internalize a 7-Lens Systems Council?](https://dj.kz/posts/sheriff-v3-council-dropout-kv-bus) — 162 compiler-verified 6-lang repos, `<10 ms` 7-lens `.zrk` Council-Dropout (`97.1%`, `4×` fewer FPs), and shared read-only `.zrk` KV bus
- [Can Throwing Away Context Between File Edits Make an Agent 2× Faster and Smarter?](https://dj.kz/posts/one-file-per-session-kv-resets) — 1-file-per-session KV isolation (`11/15 → 15/15`, `151–187 tok/s`)
- [Did $1 of Coding RL Break Creativity, or Can It Draw a Pelican on a Bike?](https://dj.kz/posts/pelican-benchmark-melted-blob-to-teal-bike) — raw Base 4L vs. Round-4A SVG comparison

### Uncertainty Gating & Zero-Prefill Memory
- [Why Doesn't Average Token Entropy Catch LLM Hallucinations?](https://dj.kz/posts/span-level-uncertainty-gating) — identifier-span logit margins (`0.926` AUROC), tool-agent turn-cap entropy (`0.875`), and frontier API portability
- [Can You Catch a Hallucinated Symbol Mid-Token with Live LSP?](https://dj.kz/posts/ontology-context-compiler-lsp-recovery) — `<15 ms` LSP recovery + 2-hop ontology graph (`58.6% → 79.3%` reuse)
- [Can One 18 GiB Laptop Model Swap Specialist Brains in 0.1 ms?](https://dj.kz/posts/adapter-pool-macro-moe-swapping) — `AdapterPool` zero-copy pointer swapping
- [Should You Put Knowledge in a LoRA, a KV Cartridge, or a Tool?](https://dj.kz/posts/lora-vs-ikv-cartridge-vs-tools) — update-cadence split across habits, state, and exact tools
- [Can We Mount 45,000 Tokens of Past Chats Like a Filesystem?](https://dj.kz/posts/zero-prefill-ikv-engram-memory) — 409-episode tier audit + `34 µs` Engram routing (`21.3 s → 7.0 s`)
- [Can 33 KiB of NoPE Tables Find a Needle in 100K Tokens?](https://dj.kz/posts/nope-calibsub8x8-engram-5l-burst) · [Is In-Attention KV Memory Basically an Engram?](https://dj.kz/posts/in-attention-memory-vs-engrams)

---

## Quick Start (Apple Silicon + Metal 4)

```sh
# 1. Build the release engine
cargo build --release

# 2. (Optional) Pack lossless Q8_HYBRID (18.32 GiB) from Q4_K_M + Q8_0 GGUFs in ~5.6 s
python3 tools/varloop/make_hybrid_q8_gguf.py \
  --q4 models/TML-d24-varloop-research-Q4_K_M.gguf \
  --q8 models/TML-d24-varloop-research-Q8_0.gguf \
  --out models/TML-d24-varloop-research-Q8_HYBRID.gguf

# 3. Run 4-pass VarLoop with DSpark + LoopCD + L17-Coda thinking steering
./target/release/inkling chat \
  -m models/TML-d24-varloop-research-Q8_HYBRID.gguf \
  --dspark models/varloop-mtp.safetensors \
  --n-pass 4 --loopcd 0.25 \
  --think-compress-dir assets/varloop_think_effort_l17.f32
```

### Embedding as a Rust Engine Crate (`inkling::api`)
`src/api.rs` exposes a clean embedding API for external harnesses like [`djkz/inkarus`](https://github.com/djkz/inkarus):
- `prefill` / `first_token` / `generate` over `1..5` passes with DSpark speculative decode
- Built-in `+l17_ctrl` (`4L↔3L` Heartbeat drop/spike + Basin-Lock wave event signalling)
- Exact rewind marks that snapshot KV, conv state, DSpark draft context rings, and `f_rnn` row so `dyn_think` replays bit-clean after long rewinds

---

## Pure Engine Additions (`src/`, `assets/`, `tools/varloop/`)

```text
src/engine.rs                        1..5 loop schedules, Q8_HYBRID / T_Q8_0 Metal bindings, L17 residual probe & dynamic steering, Pass0State, sticky MoE
src/api.rs                           Additive inkling::api embedding layer for external harnesses (inkarus): prefill, generate, +l17_ctrl, exact rewind marks
src/dspark.rs / src/dspark.metal     VarLoop 1..5L DSpark speculative verification, .ilora hook, L17CtrlState, margin/entropy telemetry
src/verify.metal / src/kernels.metal Native Q8_0 / Q8_HYBRID decode & fused persistent verify LM head + top-k + LoopCD kernels
src/kv_share.rs / src/kv256k.rs      Dynamic 1..5L slot layouts + content-addressed Zero-RoPE .zrk KV cache (1L->4L cross-depth pack & paste)
src/persona.rs / src/persona.metal   has_moe_lora fix + 1..5 pass LoRA indexing
assets/varloop_think_effort_l17.f32  9 KiB portable L17 thinking-effort direction for TML-d24-varloop-research
tools/varloop/make_hybrid_q8_gguf.py Standalone lossless Q8_HYBRID GGUF packer (Q8 attn/emb/head/MoE-down + Q4 gate_up)
```

---

Built on top of [`Eriskii/erisinky`](https://github.com/Eriskii/erisinky) (MIT/Apache-2.0 — see [LICENSE](LICENSE)). The earlier monolithic research snapshot is preserved on branch [`archive-monolith`](https://github.com/djkz/erisinky/tree/archive-monolith).
