# erisinky (`djkz` fork) — Metal Loop & MoE Introspection Hooks for Inkling 2 Mini

A fork of [`Eriskii/erisinky`](https://github.com/Eriskii/erisinky) (Rust + hand-fused Metal 4 engine for **Thinking Machines' Inkling 2 Mini** — 26.4B total / 3.4B active, 12 physical MoE layers × 3 recurrent passes, 8 zero-RoPE global layers, 1,024-tok SWA).

> Looking for the full original dense/sparse/10M-context CLI docs and benchmarks? See upstream [`Eriskii/erisinky`](https://github.com/Eriskii/erisinky) and [Eris's write-up](https://eriskii.net/research/inkling-ikv).  
> Looking for the agent harness, `.ikv` cartridge tools, 3-tier memory lab, and live demos? See the companion fork **[`djkz/inkling-ikv`](https://github.com/djkz/inkling-ikv)**.

---

## What This Fork Adds (Zero Overhead When Off)

| Hook | Location | What It Does |
|---|---|---|
| **`k_topk_skip1`** | `src/kernels.metal` | Counterfactual MoE router that suppresses the #1 winning expert and selects `#2..(TOPK+1)` with renormalized sigmoid weights. |
| **`k_copy_cs`** | `src/kernels.metal` | `3 µs` GPU snapshot/restore of Pass-2's 12 conv-state slots so an extra read-only 4th recurrent pass never corrupts live KV/conv history. |
| **`route_trace()`** | `src/engine.rs` | Reads all 48 virtual layers' top-8 expert IDs + normalized weights from `ar.sel_log` in `~5 µs` per token. |
| **`step_custom()`** | `src/engine.rs` | Per-token control over `extra_passes` (`N_PASS: 3 → 4`) and `skip_top1_mode` (`Pass-2` or all passes) plus `snapshot_cs()` / `restore_cs()`. |

### Surprising Empirical Findings (Zero Fine-Tuning)
- **Dropping the #1 MoE expert on every Pass-2 layer still gets `9/10` (`55.5 tok/s`):** Inkling's sigmoid MoE sits near max entropy (`router_H ≈ 2.00 / ln(8) = 2.08`, `65%` Pass-1→2 expert churn) — massive ensemble redundancy.
- **Active Pass-4 drifts off-manifold (`9/10 → 0–1/10`), while read-only Pass-4 `ΔH` hits `0.717` AUROC:** Extra looping needs loop-controller retraining to write safely into KV, but running Pass 4 read-only already carries real epistemic signal.
- **Output logit margin (`0.888` AUROC) beats internal router entropy (`0.397` AUROC)** at zero extra latency.

---

## Playground: Ideas You Can Hack On Directly From These Hooks

1. **Inter-Pass Tool / KV Injection (Pass 1 → Pass 2 → Pass 3):** Pause between recurrent passes inside `step_custom()`, inspect Pass-1 hidden states or `route_trace()`, splice a NoPE `.ikv` slice or deterministic lookup into the KV bank, and let Pass 2–3 finish the *same* token with the new context.
2. **Adaptive Per-Token Depth (Early-Exit / Pass-4 Routing):** Train only the tiny `loop_*_ctrl_{down,gain,forget}` controllers so easy tokens exit after Pass 2 and hard/uncertain tokens loop cleanly to Pass 4 without drifting off-manifold.
3. **Expert-Level Ablation & Steering (`k_topk_skip1`):** Extend `k_topk_skip1` to mask or boost specific expert IDs on specific passes (e.g., suppress verbose/style experts on Pass 2 while preserving Pass-0/1 routing).
4. **Live Mechanistic Uncertainty Telemetry:** Stream `route_trace()` + Pass-4 `ΔH` + identifier logit margin to gate local → cloud escalation or trigger verification loops automatically.

---

## Quick Build

Requires macOS on Apple Silicon (Metal 4):

```sh
git clone https://github.com/djkz/erisinky.git
git clone https://github.com/djkz/inkling-ikv.git
cd erisinky && cargo build --release
cd ../inkling-ikv && cargo build --release
```

## License

Forked from [`Eriskii/erisinky`](https://github.com/Eriskii/erisinky) (Copyright (C) 2026 Eris), licensed under **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**. See [LICENSE](LICENSE). Model weights are not included.
