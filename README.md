# erisinky · Pure Rust + Metal 4 Engine for Inkling-2-Mini (`4L` VarLoop)

> **Apple Silicon Metal 4 Local Engine Family:**
> **[`djkz/erisinky`](https://github.com/djkz/erisinky)** *(Inkling-2-Mini 26.4B/3.4B VarLoop — this repo)* ·
> **[`djkz/muse-metal`](https://github.com/djkz/muse-metal)** *(Muse-Glimmer-1.5 30B Dense — `7/9` DeepSWE @ `70–78 t/s`)* ·
> **[`djkz/qwen4-metal`](https://github.com/djkz/qwen4-metal)** *(Qwen4-35B-A3B Hybrid GDN+QSA — `86–90 t/s` flat to `210K`)* ·
> **[`djkz/inkarus`](https://github.com/djkz/inkarus)** *(Shared Harness, Ontology Oracle & Black-Box Sheriff/QA)*

Forked from [`Eriskii/erisinky`](https://github.com/Eriskii/erisinky) ([PR #11](https://github.com/Eriskii/erisinky/pull/11)) for Thinking Machines' variable-loop **Inkling-2-Mini** ([`thinkingmachines/TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research), 26.4B total / 3.4B active 128-expert MoE, 24 physical layers looped `1..5×`, 5:1 SWA-1024:NoPE) on Apple M5 Max (`48–64 GB`) at full native **`1M` lazy KV** (zero `--ctx` caps).

---

## 1. Cross-Engine Visual Scorecard & Performance (Apple M5 Max)

> **Legend:** `🟩` Official Docker Binary Pass (`BIN=1`) · `🟨` Near-miss (`>=80%` `min(F2P%, P2P%)`; `w` = working-tree solved, missed commit) · `🟥` `<80%` or abort · `·` pending.
> **DeepSWE (9 = Cohort 1 | Cohort 2 | Cohort 3):** `ofetch, fastapi, obsidian | textual, prom, dynamo | bandit, happydom, httpx` · **LiveBench-2 (4):** `coldchain, residue, spatial, table` · **TermBench (3):** `cython, fibsqrt, sched` · **ARC-3 (2):** `vc33, ls20`

| Model / Engine | DeepSWE Cohorts 1 \| 2 \| 3 (9) | LiveBench-2 (4) | TermBench (3) | ARC-3 (2) | Speed (Live Avg) | RAM |
|---|---|---|---|---|---:|---:|
| **Inkling 3L (bare ref)** | `[🟨100%w][ · ][ · ]\|[ · ][ · ][ · ]\|[🟨99%w][🟨93%w][ · ]` | `[ · ][ · ][ · ][ · ]` | `[ · ][ · ][ · ]` | `[ · ][ · ]` | 48→26 t/s | 19 GiB |
| **[`erisinky` 4L](https://github.com/djkz/erisinky) (bare, this repo)** | `[🟩100%][🟥0%][🟥0%]\|[ · ][ · ][ · ]\|[🟨100%w][🟨100%w][ · ]` | `[🟥0%][🟥63%][ · ][ · ]` | `[ · ][ · ][ · ]` | `[🟥14%][🟥0%]` | 95→53 t/s | 25 GiB |
| **  + [Sheriff / Black-Box QA](https://github.com/djkz/inkarus)** | `[ · ][ · ][ · ]\|[ · ][ · ][ · ]\|[ · ][ · ][ · ]` | `[🟩86%][🟨83%][ · ][ · ]` | `[ · ][ · ][ · ]` | `[ · ][ · ]` | 95→53 t/s | 25 GiB |
| **[`muse-metal` v4](https://github.com/djkz/muse-metal) (`Q8_HYBRID`, Tree-16)** | `[🟩100%][🟨95%][🟩100%]\|[🟩100%][🟩100%][🟨92%]\|[🟩100%][🟩100%][🟩100%]` | `[ · ][ · ][ · ][ · ]` | `[ · ][ · ][ · ]` | `[ · ][ · ]` | 70→78 t/s (1.92× wall) | 25 GiB |
| **[`qwen4-metal` v4](https://github.com/djkz/qwen4-metal) (`K=3`, 1M)** | `[🟩100%][🟥0%][🟥48%]\|[🟥0%][🟨94%][🟩100%]\|[ · ][ · ][ · ]` | `[ · ][ · ][ · ][ · ]` | `[ · ][ · ][ · ]` | `[ · ][ · ]` | 86→90 t/s (flat 210K) | 27 GiB |
| **Frontier (`claude -p`)** | `[ · ][ · ][ · ]\|[ · ][ · ][ · ]\|[ · ][ · ][ · ]` | `[ · ][ · ][ · ][ · ]` | `[ · ][ · ][ · ]` | `[ · ][ · ]` | cloud API | — |

### Same-Machine M5 Max Speed vs. Upstream `Eriskii/erisinky`

| Context / Workload | Upstream 3L Q4 `--slow` | Upstream 3L Q4 `--fast` | **Ours 3L Q4 `--fast`** *(same weights)* | **Ours 4L `Q8_HYBRID`** *(8-bit + 33% more depth)* |
|---|---:|---:|---:|---:|
| **Short (`79t`)** | `105.76 tok/s` | `149.19 tok/s` (`E[L]=3.98`) | `148.15 tok/s` (`E[L]=3.81`) | `96.87 tok/s` (`E[L]=2.60`) |
| **16K (`17.8K`)** | `81.17 tok/s` | `90.63 tok/s` (`E[L]=2.05`) | **`124.95 tok/s`** (`E[L]=5.03`, **`+37.9%`**) | `89.93 tok/s` (`E[L]=3.60`) |
| **64K (`66.3K`)** | `53.17 tok/s` | `54.20 tok/s` (`E[L]=1.61`) | **`55.75 tok/s`** (`E[L]=2.05`, **`+2.9%`**) | `51.17 tok/s` (`E[L]=2.76`) |
| **128K (`133.5K`)** | `35.71 tok/s` | `31.34 tok/s` (`E[L]=1.36`) | **`45.22 tok/s`** (`E[L]=3.06`, **`+44.3%`**) | `22.87 tok/s` (`E[L]=2.57`, 48 GB pressure) |
| **Multi-file read (`16.7K`)** | `137.6 s` (`6/8` raw 4L) | — | — | **`32.1 s` (`8/8` strict, `1L .zrk → 4L`, `4.28×`)** |
| **Memory recall (`40K–49K`)** | `21.34 s` (3–5 turns) | — | — | **`7.03 s` (`0` turns, `0.04 ms` route, `3.0×`)** |

> **Where `erisinky` shines:** Hard `<95K` reasoning/math (`86.7%` bare / `100%` AIME 2025 w/ tools, `79.0%` bare GPQA, `4/4` scoped `<95K` SWE). For `>150K` monolithic multi-file repos, see [`djkz/muse-metal`](https://github.com/djkz/muse-metal) (highest bare SWE ELO: `7/9`) or [`djkz/qwen4-metal`](https://github.com/djkz/qwen4-metal) (`86–90 t/s` flat to `210K`).

---

## 2. Engine Changes vs. Upstream `Eriskii/erisinky`

| # | Lever | Measured Effect | Default / Opt-in |
|---:|---|---|---|
| **1** | **`Q8_HYBRID` mixed 8-bit GGUF** (`18.32 GiB`, `tools/varloop/make_hybrid_q8_gguf.py`) | **`-51.5%` fewer thinking tokens** (`30.6K → 14.8K`), higher DSpark `E[L]` (`3.04` vs `2.66`) | Weight format |
| **2** | **Lossless `scale300` DSpark drafter** (retrained on live `4L+ws5p+LoopCD` taps) | **`+3.50%` `tok/step`** (`+2.27%` median `tok/s`) on 4L; `12/12` bit-exact | Default (`varloop-mtp.safetensors`) |
| **3** | **Self-calibrating `AdaptiveK`** (live `b1_ms_ema` cost-aware `K` selection) | **`+9%` to `+29%`** `auto` (`--spec-k 0`) vs. fixed `K` (`41/41` tests) | Default (`--spec-k 0`) |
| **4** | **`ws5p` per-pass MoE pruning** (`4L/5L` VarLoop preset) | Lifts `4L Q8_HYBRID` from `67 → 87–100+ tok/s` | Default in `inkling::api` / `--ws5p` |
| **5** | **Local-1024 pre-pass + per-key `simd_ballot` `V-Skip` + `K+V` early-skip** | **`+20.5%` @ 66K** (`KL < 1e-3`), **`+53.8%` @ 142K** (`32/32` exact) | `INK_VSKIP_TAU=1e-4` |
| **6** | **SIMD-interleaved INT8 Far-K packing (`k_pack_k_i8`) + 96-split V-Skip** | **`45.55 tok/s` @ 157K** (`KL=3.81e-5`); **`+44.3%` @ 128K** on 3L Q4 | `INK_KPACK_INT8=1` |
| **7** | **Native `1M` lazy KV (`983,040`) + NoPE L1/L2 `<think>` decay + MoLA-L5 recall** | Zero `--ctx` caps; cuts `<think>` hijack (`49% → 11%` mass) | Default (`b1a336b`) |
| **8** | **Fused target prefill + draft KV ingest (`1` Metal CB/chunk) + router/MoE `cnt=5..8`** | Cuts prefill CB waits **`128 → 64`** (bit-exact); drops padded `T=5,7` rows | Always on |
| **9** | **In-engine RFC 8259 JSON FSM logit mask (`ToolJson`)** | Zero-overhead valid tool-call JSON grammar enforcement | Tool decode |
| **10** | **`1L → 4L` Cross-Depth Zero-RoPE `ZRK2` Q8 KV cache + `F_NOCACHE` + NVMe lookahead** | **`4.28×` faster multi-file reads**; **`3.0×` faster memory recall** | `inkling::api` / `inkarus` |
| **11** | **GPU-blit `FORK_SESSION` + multi-seq verify & `step_ride` ride-along** | Forks full KV/conv/DSpark state in **`90–103 ms`**; `1–3` riders at **`0.89–0.91×`** Main | `inkling::api` |
| **12** | **In-process `PersonaHook` / `AdapterPool` `.ilora` hot-swap** | **`<0.001 ms` in-proc / `<0.1 ms` HTTP** pointer move per `17 MiB` role | `inkling::api` / `inkarus` |
| **13** | **Thinking-only `L17-Coda` steering + `4L↔3L` Heartbeat / Basin-Lock** | Compresses thinking only (`0.000%` answer delta); `-36%` wall on Heartbeat; `<1 ms` rewind | `--think-compress` / `+dyn_think` |

---

## 3. Quick Start (Apple Silicon + Metal 4)

```sh
# 1. Build the release engine
cargo build --release

# 2. (Optional) Pack lossless Q8_HYBRID (18.32 GiB) from Q4_K_M + Q8_0 GGUFs in ~5.6 s
python3 tools/varloop/make_hybrid_q8_gguf.py \
  --q4 models/TML-d24-varloop-research-Q4_K_M.gguf \
  --q8 models/TML-d24-varloop-research-Q8_0.gguf \
  --out models/TML-d24-varloop-research-Q8_HYBRID.gguf

# 3. Run 4-pass VarLoop with DSpark + LoopCD + L17-Coda thinking steering (native 1M lazy KV)
./target/release/inkling chat \
  -m models/TML-d24-varloop-research-Q8_HYBRID.gguf \
  --dspark models/varloop-mtp.safetensors \
  --n-pass 4 --loopcd 0.25 \
  --think-compress-dir assets/varloop_think_effort_l17.f32
```

### Engine File Map (`src/`, `assets/`, `tools/varloop/`)

```text
src/engine.rs                        1..5 loop schedules, Q8_HYBRID / T_Q8_0 Metal bindings, L17 probe & steering, sticky MoE
src/api.rs                           Additive inkling::api embedding layer for external harnesses (djkz/inkarus)
src/dspark.rs / src/dspark.metal     VarLoop 1..5L DSpark speculative verification, .ilora hook, L17CtrlState telemetry
src/verify.metal / src/kernels.metal Native Q8_0 / Q8_HYBRID decode, V-Skip + INT8 Far-K, fused persistent verify LM head + LoopCD
src/nope_l2.rs                       NoPE L1/L2 <think> logit decay + MoLA-L5 recall bias
src/kv_share.rs / src/kv256k.rs      Dynamic 1..5L native 1M lazy KV + content-addressed Zero-RoPE .zrk KV cache
src/persona.rs / src/persona.metal   has_moe_lora fix + 1..5 pass LoRA indexing
assets/varloop_think_effort_l17.f32  9 KiB portable L17 thinking-effort direction
tools/varloop/make_hybrid_q8_gguf.py Standalone lossless Q8_HYBRID GGUF packer (Q8 attn/emb/head/MoE-down + Q4 gate_up)
```

---

## Companion Repos & References

- **[`djkz/muse-metal`](https://github.com/djkz/muse-metal)** — Pure Rust + Metal 4 engine for **Muse-Glimmer-1.5-30B** (`Q8_HYBRID`, `Tree N=16`, `70–78 t/s`, `7/9` DeepSWE)
- **[`djkz/qwen4-metal`](https://github.com/djkz/qwen4-metal)** — Pure Rust + Metal 4 engine for **Qwen4-35B-A3B** (30 GDN + 10 QSA + CPU-mmap PLE, `86–90 t/s` flat to `210K`)
- **[`djkz/inkarus`](https://github.com/djkz/inkarus)** — Shared Rust harness + optional Brain Plugins (`onto-oracle`, 7-Skeptic Sheriff / Black-Box QA, `.zrk` archive)
- Extended write-ups: [dj.kz](https://dj.kz) · Built on [`Eriskii/erisinky`](https://github.com/Eriskii/erisinky) ([LICENSE](LICENSE); earlier snapshot on [`archive-monolith`](https://github.com/djkz/erisinky/tree/archive-monolith))
