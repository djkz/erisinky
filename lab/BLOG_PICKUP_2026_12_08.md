# Blog Pickup Brief — 2026-12-08 ("Frontier at Home")

Three self-contained, receipt-backed engineering stories from the Dec 7–8 `$0` RTX 4080 QLoRA/distillation + MacBook Pro Metal memory sprint. Each story has a weird raw receipt, a real failure/falsification that earned the win, exact verified numbers, a visual figure idea, and boundary conditions for standard cloud/RoPE models.

---

## Story 1: Stealing MiniMax Sparse Attention 2 for a 48 GB MacBook Pro (and Fixing a 1.4 TB Pagein Cliff)

- **Suggested Tags:** `speed`, `memory`, `apple-silicon`, `nope-kv`
- **Weirdest Raw Receipt (Opening):** Four banks into a 24-bank LongMemEval run, a 61-token reply suddenly took **319.4 seconds** (~100× slower than the 3.4 seconds it took one round earlier). `memory_pressure` explained why: **+87.7 million pageins (1.4 TB)** — writing four 13.25 GiB fp16 KV banks through macOS's Unified Buffer Cache evicted the 18.3 GiB mmap'd model weights out of RAM.
- **Caveman-with-PhD Spine:**
  - Read MSA2 (`arXiv:2612.07395`) to see what actually transfers from H100/Ascend to a 48 GB MacBook Pro with frozen weights.
  - Skip the pretraining/datacenter half (128:1 shared-KV MQA, FP8 Tensor Cores, GPUDirect NVMe, MagiSparse).
  - Steal the 3 pieces that fit Apple Silicon unified memory + NoPE full layers:
    1. **Compact NoPE Q8 + slot-deduped KV slabs (`ZRK2`) + `F_NOCACHE` writes:** Inkling's 4 full layers are already rotary-free (NoPE), and 1-loop packing wrote 3× duplicate loop passes. Deduping + symmetric INT8 shrank 125K banks from **13.25 GiB → 4.99 GiB** (**2.84 GiB** without drafter taps), sped up slab mounting **2.50×–7.19×** (`479.5 ms → 191.9 / 66.7 ms`) at **0.999911 logit cosine** (exact Top-1 match), and dropped pageouts across 8 consecutive 120K banks to **+8** (zero slowdown).
    2. **Exp-free compressed memory index (`4→1` salience-pooled INT8 & WHT-2bit):** Shrunk 333K bank keys from **650.5 MiB → 82.8 MiB** (`7.9×`, `2.4 GiB` at 10M tokens) or **21.6 MiB** (`30.1×`, `0.6 GiB` at 10M tokens), cut Metal scoring **1.85×** (`7.61 → 4.12 ms`), and kept **96.6% / 94.7%** of exact attention mass. *Honest catch:* `4→1` pooling lost 3/24 hard multi-session needles (`MntAll 21/24` vs `24/24` exact) — proving the right 1M–10M architecture is **compressed Stage-1 coarse filter (top 512 pages) → unpooled Q8 exact rerank**.
    3. **Lookahead async NVMe cold-page prefetch:** macOS has no GPUDirect, but `StorageModeShared` lets CPU threads `F_NOCACHE pread` directly into GPU buffers during the 5 intervening sliding-window layers (~2.0 ms). Pulling 16.5 MiB of cold quantized pages dropped from **1.75 ms stall → 0.000 ms wait** (**100.0% hidden**, `2.8 µs` submit).
- **Figure Idea:** Side-by-side MBP Unified Memory timeline showing `ZRK1` evicting GGUF weights (319s cliff) vs `ZRK2 + F_NOCACHE + 5-SWA lookahead` hiding 16.5 MiB NVMe reads inside the 2 ms SWA compute shadow.
- **Boundary Conditions Callout:**
  - *Standard cloud / open-weights models:* `F_NOCACHE` cold-slab writes, Stage-1 compressed index + exact rerank, and async lookahead prefetch apply to any long-context engine on unified memory.
  - *RoPE vs NoPE:* `ZRK2` Q8 full-layer quantization is nearly lossless (`cos = 0.999911`) because Inkling's full layers are NoPE; standard RoPE models should store pre-RoPE K or use per-channel/WHT rotation before Q8.
  - *Looped-specific:* The 3× slot deduplication is specific to looped/varloop caches where deeper passes mirror pass 0.
- **Source Receipts:** `src/bank.rs`, `src/kv256k.rs`, `src/kv_share.rs`, `examples/bench_msa2_opts.rs` (commit `759f5e0`).

---

## Story 2: Why Synthetic Fine-Tuning Collapsed, Why Our Clever Date-Stamper Failed Holdout, and Why 325 On-Policy Traces Won

- **Suggested Tags:** `accuracy`, `training`, `memory`, `harness`
- **Weirdest Raw Receipt (Opening):** Two "obvious" wins broke back-to-back before the real one landed:
  1. Our first memory fine-tune collapsed agent recall from **4.5/15 → 0.5/15** into repetition loops — even though Metal and PyTorch matched to **0.995245 cosine** across all 200,058 vocabulary logits.
  2. A `<0.1 ms` CPU date-stamper jumped 4 temporal questions by **+62.5 percentage points** (`1/8 → 6/8` at low effort) — then failed completely on 20 unseen temporal questions (`19/40` vs `18/40`, noise), regressed knowledge-update from **6/8 → 3/8**, and failed every abstention check.
- **Caveman-with-PhD Spine:**
  - Verify the bridge first: RTX 4080 PyTorch QLoRA → Apple Metal `.ilora` matched Top-1 token and `0.995245` full-vocab cosine. The kernel was innocent; the data was the bug.
  - Off-policy synthetic Python f-string whiteboard targets + recurrent control LoRA + aggressive LR (`1.5e-4, scale=2.0`) pushed the model off its own distribution into loops.
  - Meanwhile, a mechanical CPU date-stamper fixed NoPE cross-episode date bleed on its 4 tuning questions, but an independent overnight holdout run exposed over-dropping of short paraphrases and broken abstention. Kill your darlings; turn it off.
  - Switch to 100% on-policy rejection-sampled traces (STaR/RFT): collect 546 Base traces, filter to 325 clean wins, turn off control LoRA, train gently (`lr=4e-5, scale=1.0`, `10.2 MiB` adapter, $0 on one RTX 4080).
  - Test with stamper OFF:
    - Real 333K-token 3-day agent transcript (15 questions × 2 seeds): single-pass **+6.7 pp** (`9/30 → 11/30`, 11% faster), whiteboard **+3.3 pp** pass / **+5.2 pp** facts (`45/134 → 52/134`, 6.5% faster), zero repetition.
    - Held-out LongMemEval-S hard slice (12 banks: knowledge-update, multi-session, temporal × 2 seeds): whiteboard **8/24 → 11/24 (+12.5 pp)**, `+4 gained / -1 lost`, **0 over-refusals**, **0 empty boards**, **17.9% faster** (`16.2s → 13.3s`). On the 21/24 fully-mounted runs: **+19.0 pp (`+4 / -0`)**.
- **Figure Idea:** 3-panel postmortem ("Three Ways to Fool Yourself, One Way That Generalized"): (1) Off-policy synthetic collapse (`0.5/15`), (2) Held-out stamper falsification (`6/8 → 3/8` regression), (3) On-policy STaR paired flip chart (`+4 / -0` when mounted, faster wall time).
- **Boundary Conditions Callout:**
  - *Standard cloud / open-weights models:* On-policy rejection sampling (STaR/RFT) + strict held-out regression gates apply to every LLM fine-tune.
  - *NoPE date bleed:* Cross-episode timestamp bleed happens specifically on NoPE global layers when multiple dated slabs share one KV context past the SWA window; standard RoPE models suffer less date bleed, though they cannot Zero-RoPE paste arbitrary slabs without re-rotation.
- **Source Receipts:** `lab/HARNESS_INTEGRATION_BRIEF.md`, `lab/qlora/grade_per_row.py`, `lab/results/lme_archivist_v2_verdicts.jsonl`, `lab/results/agy15_archivist_v2_2seed.jsonl`, `docs/plans/night-2026-12-07.md`.

---

## Story 3: Distilling a 4-Loop Transformer Into 2 Loops on One Gaming GPU (113.5 tok/s, 33.3% Gap Closed, $0)

- **Suggested Tags:** `speed`, `training`, `looped-transformer`, `apple-silicon`
- **Weirdest Raw Receipt (Opening):** Base 4-loop runs at **79.6 tok/s** on M5 Max (under our 100 tok/s interactive floor); base 2-loop runs at **120.2 tok/s** (+51%) but loses quality (`NLL 1.0566 → 1.0899`). One 34 MiB rank-16 adapter trained overnight on a desktop RTX 4080 (`peak 10.93 GB`, `55°C`, `$0`) brought 2-loop to **113.5 tok/s** (+42.6% vs 4-loop) and closed **33.3%** of the entire 4-loop vs 2-loop NLL gap on 23 unseen Rust and Python files.
- **Caveman-with-PhD Spine:**
  - Looped transformers have a unique superpower: teacher (4 loops) and student (2 loops) are the exact same weights in VRAM — zero second model to load.
  - First distillation run went *backwards* (`val_kl 0.22 → 0.65`) because chunked CE divided by `chunk_size=64` while KL divided by full sequence length `~957` (a 15× scale bug).
  - Fix the denominator and switch to pure KL (`ce_weight=0.0`): `val_kl` dropped monotonically **-44.7%** at rank 8 (`0.2238 → 0.1237`) and **-56.3%** at rank 16 (`0.2238 → 0.0978`).
  - Rank 16 costs only **1.0 tok/s** more than rank 8 on Apple Metal (`114.5 → 113.5 tok/s`) while more than doubling the held-out NLL gap closed (`14.7% → 33.3%`).
  - *Honest boundary:* On hard multi-hop counting (`multi-session`), 4 loops still beats 2 loops 2× (`4/10` vs `2/10`) — so 2-loop + distilled adapter is the fast default for extraction/single-pass, while 4-loop stays the heavy gear for multi-hop reasoning.
- **Figure Idea:** Speed vs Quality Pareto plot (`base_4L` @ `79.6 tok/s`, `base_2L` @ `120.2 tok/s`, `2L + r8` @ `114.5 tok/s`, `2L + r16` @ `113.5 tok/s`) alongside the vertical `100 tok/s` interactive bar and the `val_kl` curve (`0.2238 → 0.0978`).
- **Boundary Conditions Callout:**
  - *Standard non-looped models:* Self-distillation without a second model in VRAM is unique to recurrent/looped transformers (though layer-skipping / early-exit models get a weaker cousin).
- **Source Receipts:** `lab/qlora/train_distill_4to2.py`, `examples/bench_distill_4to2.rs`, `lab/results/distill_4to2_v2_r16.ilora`.

---

## Live Snapshot Highlight Update (for `FrontierProgressBar.astro`)

- **Just Moved:** 2-loop self-distillation cleared the 100 tok/s interactive floor (**113.5 tok/s**, **33.3%** of 4L→2L NLL gap closed, $0 RTX 4080); on-policy memory LoRA lifted LongMemEval-S whiteboard **+12.5 pp** (**17.9% faster**, 0 over-refusals); MSA2-inspired NoPE Q8 slabs + `F_NOCACHE` killed the 1.4 TB macOS UBC eviction cliff (**2.66×–4.66×** smaller, **2.5×–7.2×** faster mount, `cos = 0.999911`).
- **Still Failing / Next:** `4→1` pooled bank indexing dropped 3/24 hard multi-session needles (needs 2-stage coarse filter + exact rerank at 1M–10M tokens); rank-16 `archivist_v2` and 5-loop DSpark drafter are finishing on the desktop GPU for morning eval; full SWE rung-1 end-to-end resolution under 40 min still needs phase-scoped tools + fresh-context waves.
