# erisinky · `turbo-varloop` ("we have frontier at home")

The pure **Rust + Metal 4 inference engine crate** (`inkling` + `inkling::api`), forked from [`Eriskii/erisinky`](https://github.com/Eriskii/erisinky) to push Thinking Machines' variable-loop **Inkling-2-Mini** ([`thinkingmachines/TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research), 26.4B total / 3.4B active 128-expert MoE, 24 physical layers looped `1..5×`, 8 NoPE global layers) toward frontier accuracy **at faster-than-cloud interactive speed** on one 48 GB Apple Silicon laptop.

- **Pure Engine Crate (`this repo`):** Metal 4 kernels (`Q8_HYBRID` / `T_Q8_0`), `1..5` recurrent loop schedules, DSpark speculative verify + `.ilora` hook, Layer-17 probe / Heartbeat / Basin-Lock / dynamic thinking steering, cross-depth Zero-RoPE `.zrk` KV cache, and the additive `inkling::api` embedding module (`src/api.rs`).
- **Companion Agent Harness:** [`djkz/inkarus`](https://github.com/djkz/inkarus) — built on top of `inkling::api` (Cold Sheriff, Bisect-Unwind, SWE oracle, Whiteboard waves, eval & KL-GRPO tooling).
- **Upstream Engine PR:** [`Eriskii/erisinky#11`](https://github.com/Eriskii/erisinky/pull/11) (synced on branch `turbo-varloop`).
- **Engineering Log & Diagrams:** **[dj.kz — we have frontier at home](https://dj.kz)** (every technique, ablation, dead end, and live receipt).

---

## Model Card: `turbo-varloop` vs. Base Inkling-2-Mini 3L (and 2026 Peers)

Measured locally on **Apple M5 Max (48 GB)** with lossless 8-bit mixed weights (**`Q8_HYBRID`**, `18.32 GiB`, zero-copy `mmap`) + DSpark (`mtp.safetensors`) + `4L` + `LoopCD(0.25)` + Layer-17 control + mid-CoT `python_exec`.

### 1. Speed & Efficiency vs. Base

| Metric | LM Studio 4-bit | Upstream Metal 4 (3L Q4) | **`turbo-varloop` (4L `Q8_HYBRID`)** | Gain vs. Base | Deep Dive |
|---|---:|---:|---:|---|---|
| **Short-ctx decode** (AIME / LCB) | `33.1 tok/s` | `63.0 tok/s` | **`103.3 tok/s` avg** (`114–116` LCB/AIME) | **`3.1×` vs LM Studio**, lossless 8-bit | [Q8_HYBRID Precision as Speed](https://dj.kz/posts/q8-hybrid-precision-as-speed) |
| **Long-ctx decode** (`12K–15.5K` SWE) | `~25 tok/s` | `~55 tok/s` | **`93.9 tok/s`** (`124.2` on clean slices) | `3.04` DSpark acc/step vs `2.66` lossy | [Metal 4, DSpark & MoE Wall](https://dj.kz/posts/metal4-dspark-floodgates-moe-wall) |
| **Thinking tokens** (math + code gate) | — | `30,571` (`Q4_K_M`) | **`14,822` (`Q8_HYBRID`)** | **`-51.5%` fewer thinking tokens** | [Q8_HYBRID Precision as Speed](https://dj.kz/posts/q8-hybrid-precision-as-speed) |
| **Multi-file repo read** (`16.7K` tok, 4 files) | — | `137.6 s` (`6/8` raw 4L) | **`32.1 s` (`8/8` strict, `1L .zrk`)** | **`4.28×` faster** (`11.2×` prefill) | [1L .zrk Packing + 5L Bursts](https://dj.kz/posts/track2-1l-zrk-pack-into-4l-seat) |
| **Local memory recall** (`40K–49K` tok) | — | `21.34 s` (3–5 turns) | **`7.03 s` (`0` turns, `0.04 ms` route)** | **`3.0×` faster**, zero re-prefill | [Zero-Prefill .ikv Memory](https://dj.kz/posts/zero-prefill-ikv-engram-memory) |
| **Specialist LoRA hot-swap** (`17.13 MiB`) | — | Reload process | **`<0.1 ms` HTTP / `<0.001 ms` in-proc** | 4–8 roles in `~20 GiB` shared RAM | [AdapterPool `<0.1 ms` Swapping](https://dj.kz/posts/adapter-pool-macro-moe-swapping) |

### 2. Accuracy vs. Base 3L & 2026 Frontier Peers

| Benchmark | Base Inkling 3L | **`turbo-varloop` (18 GiB Laptop)** | Delta vs. Base | Qwen4-35B-A3B | DeepSeek-V4 Pro | GPT-6.2 Sol | Claude Sonnet 5.5 |
|---|---:|---:|---|---:|---:|---:|---:|
| **Official AIME 2025** (`N=30`) | `80.0%` / `83.3%` | **`100.0%` (`30/30`)** | **`+16.7 to +20.0 pp`** | — | `100.0%` *(V4)* | — | — |
| **Official AIME 2026** (`N=30`, 32K cap) | — | **`90.0%` (`27/30` strict)** | zero cherry-picking | — | `96.7%` | — | — |
| **LiveCodeBench v6** (`lcb_mix30` blind) | `76.7%` | **`90.0%` (`27/30`)** | **`+13.3 pp`** (`+30 pp` Hard) | — | `93.5%` | — | — |
| **LiveBench 2.0 Coding** (`N=128`) | `59.0%` | **`79.3%` strict** (`84.6%*` relaxed) | **`+20.3 pp`** | — | — | `83.7%` | `77.2%` |
| **GPQA Diamond** (`N=100`) | `75.0%` | **`79.0%`** *(Physics `90.0%`)* | **`+4.0 pp`** | `86.9%` | `92.4%` | `96.0%` | `95.6%` |
| **6-Lang Adversarial Review** (Cold Sheriff v3) | `88.6%` *(v1)* | **`97.1%` (`34/35`)** · `8.3%` FP | **`+8.5 pp`, `4×` fewer FPs** | — | — | — | — |
| **DeepSWE v1.1** (overnight monolithic) | `48.2%` | **`15.4%` (`2/13` binary)** · *4 at 95–99%* | *active cliff — see below* | `61.8%` | `62.8%` | — | `48.2%` *(S5)* |
| **Terminal-Bench 4.1** (4-task cliff) | `5.6%` | **`0/4` overnight** · *S2/S3 climbing* | *active cliff — see below* | `21.2%` | — | `61.5%` | `70.6%` *(4.0)* |

> **Honest Snapshot (Where We Are Right Now):** Across verified math and single-file code, our 18 GiB laptop already hits **91.6% of DeepSeek-V4 Pro** and passes **Claude Sonnet 5.5** on LiveBench 2.0 Coding (`79.3%` vs `77.2%`) at **103.3 tok/s**. Our active frontier is the **strict 95% → 100% Binary-0 SWE cliff** (now moving into [`djkz/inkarus`](https://github.com/djkz/inkarus)): live **Bisect-Unwind + Replan** just flipped `aiomonitor-task-snapshots-diff` from `50/53 → 53/53 F2P + 8/8 P2P (Binary 1)`, and our **Proactive Sheriff Plan-Gate** cut `wal-recovery-ordering` Slice 1 from `681 s → 11.93 s @ 124.2 tok/s` (`57×`) while catching the exact two missing hidden concurrency tests before writing line 1.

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
