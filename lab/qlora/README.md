# Local RTX 4080 (16 GB VRAM) QLoRA & Theseus-2L Training Setup

Self-contained PyTorch training stack used to fine-tune **Inkling-2-Mini (26.4B looped MoE)** into native `.ilora` (`ILOR0001`) adapters on a single consumer **NVIDIA RTX 4080 (16 GB VRAM, 30 GB host RAM)** — with **zero `bitsandbytes` dependency** (custom symmetric INT4 block-32 MoE streaming dequantizer in [`inkling_qlora_model.py`](inkling_qlora_model.py)).

## Hardware & Environment (`rig`)

- **GPU:** NVIDIA GeForce RTX 4080 (16 GB / 15.57 GiB usable VRAM)
- **Host RAM:** 30–32 GiB
- **Software:** Python 3.12, `torch==2.11.0+cu128` (CUDA 12.8), `safetensors==0.8.0`, `numpy`
- **VRAM Footprint:**
  - Static base weights on GPU (`--no-core-on-gpu` streaming core MoE from host RAM): **2.68 GiB**
  - **Theseus-2L (`4L -> 2L` distillation, `rank=16`, `layers=[6..23]`, `T <= 4,096`):** **12.89 GiB peak VRAM** (~4 hours on RTX 4080)
  - **Unified Oracle Architect v3 (`4L`, `rank=8`, `T <= 10,496`, deduplicated `bf16` GPU checkpoint boundaries + `q_chunk=128`):** **13.18 GiB peak VRAM** (~3.2 hours for 3 epochs, zero host-RAM pinning / zero swap)

```bash
python3 -m venv /data/ml/.venv
source /data/ml/.venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install safetensors numpy
```

## Step 1 — Pack Base GGUF into 4080-Ready Safetensors Shards

Runs on Apple Silicon or Linux using pure NumPy (no PyTorch required on the packing host). Produces `non_moe.safetensors` (~1.35 GiB), `moe_q4_L{00..23}.safetensors` (~573 MiB each, symmetric INT4 block-32), and `config.json`:

```bash
python3 pack_qlora_base.py \
  --gguf /path/to/TML-d24-varloop-research-Q8_HYBRID.gguf \
  --out-dir /data/qlora/weights
```

Verify exact numerical parity against the Metal engine reference logits before training:

```bash
python3 check_qlora_parity.py --weights-dir /data/qlora/weights
```

## Step 2 — Train Theseus-2L (`4L -> 2L` Frozen-Prelude + Pass-1 `ctrl_lora` + `blk.17` CKA)

Builds the clean 4-regime distillation corpus (`math`, `code_swe`, `retrieval`, `general`) from [`scale300_clean_manifest.json`](scale300_clean_manifest.json) and distills 4-loop trajectories into 2 loops while freezing Prelude (`blk.0..5`) so the stock `DSpark-4L` drafter transfers directly at `3.08 tok/step`:

```bash
# 1. Build clean tokenized corpus
python3 build_theseus_corpus.py --manifest scale300_clean_manifest.json --out-dir /data/qlora/theseus

# 2. Train Theseus-2L (theseus_2l_v2_cfgD.ilora, 30.5 MB)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 train_theseus_2l.py \
  --weights-dir /data/qlora/weights \
  --io-safetensors /data/dspark/inkling_io.safetensors \
  --train /data/qlora/theseus/theseus_2l_train.jsonl \
  --val /data/qlora/theseus/theseus_2l_val.jsonl \
  --out-dir /data/qlora/out \
  --name theseus_2l_v2_cfgD \
  --rank 16 --alpha 32 \
  --ctrl-lora --freeze-prelude \
  --stage-3l-epochs 0 --stage-2l-epochs 2 \
  --cka-weight 0.1
```

Reproduce the local Apple Silicon A/B benchmark suite (`base_4L` vs `base_2L` vs `theseus_2L`) with [`eval_suite12_2l_ab.py`](eval_suite12_2l_ab.py).

## Step 3 — Train Long-Context 4L Specialist Adapters (`train_ilora.py`)

General-purpose 4-loop QLoRA trainer supporting up to `T = 11,264` tokens in `<13.5 GiB` VRAM via `--no-core-on-gpu` + deduplicated `bf16` GPU checkpoint boundaries (never `save_on_cpu(pin_memory=True)`), plus a desktop GPU watchdog (`--pause-vram-mib 2000`):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 train_ilora.py \
  --weights-dir /data/qlora/weights \
  --io-safetensors /data/dspark/inkling_io.safetensors \
  --train /data/qlora/data/unified_oracle_v3/train_tok.jsonl \
  --val /data/qlora/data/unified_oracle_v3/val_tok.jsonl \
  --out /data/qlora/out/oracle_architect_v3.ilora \
  --name oracle_architect_v3 \
  --n-pass 4 --rank 8 --alpha 16.0 \
  --no-core-on-gpu --epochs 3 --grad-accum 8 \
  --lr 1.5e-4 --max-len 11264 --eval-every 12 --seed 42
```

## Key Files

| File | Role |
|---|---|
| [`pack_qlora_base.py`](pack_qlora_base.py) | Pure-NumPy GGUF → BF16 non-MoE + symmetric INT4 block-32 MoE shard packer |
| [`inkling_qlora_model.py`](inkling_qlora_model.py) | Exact PyTorch `inkling2_loop` VarLoop QLoRA forward/backward + `.ilora` (`ILOR0001`) exporter |
| [`train_theseus_2l.py`](train_theseus_2l.py) | Theseus-2L `4L -> 2L` distillation + `blk.17` CKA/cos alignment + `L17` escalation gate & `L5` regime router |
| [`build_theseus_corpus.py`](build_theseus_corpus.py) | 4-regime distillation corpus builder (`scale300_clean_manifest.json`) |
| [`train_ilora.py`](train_ilora.py) | General 4L QLoRA trainer with `--no-core-on-gpu` + `T <= 11,264` VRAM safety |
| [`eval_suite12_2l_ab.py`](eval_suite12_2l_ab.py) | Paired local Metal A/B evaluator (`base_4L` vs `base_2L` vs `theseus_2L`) |
| [`check_qlora_parity.py`](check_qlora_parity.py) | Bit-level / logit parity check between PyTorch QLoRA model and Metal `erisinky` |

## Pretrained Release Weights

Download `theseus_2l_v2_cfgD.ilora` (30.5 MB) and `theseus_2l_v2_cfgD_gatecal_gates.safetensors` (307 KB) from the [`v0.3.0-theseus-2l`](https://github.com/djkz/erisinky/releases/tag/v0.3.0-theseus-2l) release on `djkz/erisinky`, and see [`docs/THESEUS_2L_DSPARK_PLAN.md`](https://github.com/djkz/erisinky/blob/main/docs/THESEUS_2L_DSPARK_PLAN.md) for full experimental results.
