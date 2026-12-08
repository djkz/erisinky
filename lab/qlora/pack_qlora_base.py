#!/usr/bin/env python3
"""Pack TML-d24-varloop-research-Q8_HYBRID.gguf into fast RTX 4080 QLoRA safetensors shards:
  - non_moe.safetensors       (~1.35 GiB): all 24 layers' exact BF16 attention/router/loop-ctrl + FP32 norms/convs/rel_bias + output_norm/output_res_query
  - moe_q4_L{00..23}.safetensors (~573 MiB each): frozen MoE gate_up & down experts packed as clean symmetric INT4 block-32 (q4_u8 + scale_f16)
  - config.json: exact GGUF hyperparameters

Notes:
  - `token_embd`, `output.weight`, and `token_embd_norm` are ALREADY on rig at `/data/dspark/inkling_io.safetensors`!
  - Uses pure numpy (zero PyTorch dependency on Mac) and writes exact safetensors (supporting BF16 via raw uint16).
  - With `--scp-to rig:/data/qlora/weights`, streams each finished shard to `rig` immediately while packing the next!
"""
import argparse
import json
import os
import struct
import subprocess
import time
import numpy as np

GGUF_F32 = 0
GGUF_Q8_0 = 8
GGUF_Q4_K = 12


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    # round-to-nearest-even
    rounding = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding) >> 16).astype(np.uint16)


def write_safetensors(path: str, tensors: dict):
    """Write dict of name -> (np.ndarray, dtype_str) to safetensors."""
    header = {}
    chunks = []
    offset = 0
    for name, (arr, dt_str) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dt_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) & 7
    if pad:
        hdr_bytes += b" " * pad
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)
    os.replace(tmp, path)


def read_gguf_index(path: str):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    ver, nt, nkv = struct.unpack("<IQQ", f.read(20))

    def rstr():
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def rval(t):
        if t == 8:
            return rstr()
        if t == 9:
            et, ln = struct.unpack("<IQ", f.read(12))
            return [rval(et) for _ in range(ln)]
        b = f.read(SZ[t])
        if t == 6:
            return struct.unpack("<f", b)[0]
        if t in (4, 10):
            return struct.unpack("<I" if t == 4 else "<Q", b)[0]
        if t in (5, 11):
            return struct.unpack("<i" if t == 5 else "<q", b)[0]
        if t == 7:
            return b[0] != 0
        return b

    kv = {}
    for _ in range(nkv):
        k = rstr()
        t = struct.unpack("<I", f.read(4))[0]
        kv[k] = rval(t)

    tensors = {}
    for _ in range(nt):
        name = rstr()
        nd = struct.unpack("<I", f.read(4))[0]
        ne = struct.unpack(f"<{nd}Q", f.read(8 * nd))
        ty, off = struct.unpack("<IQ", f.read(12))
        tensors[name] = (ne, ty, off)

    align = kv.get("general.alignment", 32)
    pos = f.tell()
    data_start = ((pos + align - 1) // align) * align
    return f, data_start, kv, tensors


def dequant_q8_0(raw: bytes, shape_c: tuple) -> np.ndarray:
    """GGUF Q8_0: 34 bytes per 32 vals (fp16 d + 32 int8 qs)."""
    n_el = int(np.prod(shape_c))
    nb = n_el // 32
    buf = np.frombuffer(raw, dtype=np.uint8, count=nb * 34).reshape(nb, 34)
    d = buf[:, :2].copy().view(np.float16).astype(np.float32)  # [nb, 1]
    qs = buf[:, 2:].view(np.int8).astype(np.float32)           # [nb, 32]
    return (qs * d).reshape(shape_c)


def dequant_q4_k(raw: bytes, shape_c: tuple) -> np.ndarray:
    """GGUF Q4_K: 144 bytes per 256 vals (exact match to kernels.metal dot_q4k)."""
    n_el = int(np.prod(shape_c))
    nb = n_el // 256
    buf = np.frombuffer(raw, dtype=np.uint8, count=nb * 144).reshape(nb, 144)
    d = buf[:, 0:2].copy().view(np.float16).astype(np.float32)       # [nb, 1]
    dmin = buf[:, 2:4].copy().view(np.float16).astype(np.float32)    # [nb, 1]
    sc_raw = buf[:, 4:16]                                            # [nb, 12]
    qs = buf[:, 16:144]                                              # [nb, 128]

    sc = np.empty((nb, 8), dtype=np.float32)
    mn = np.empty((nb, 8), dtype=np.float32)
    for j in range(4):
        sc[:, j] = (sc_raw[:, j] & 63).astype(np.float32)
        mn[:, j] = (sc_raw[:, j + 4] & 63).astype(np.float32)
    for j in range(4, 8):
        sc[:, j] = ((sc_raw[:, j + 4] & 0x0F) | ((sc_raw[:, j - 4] >> 6) << 4)).astype(np.float32)
        mn[:, j] = ((sc_raw[:, j + 4] >> 4) | ((sc_raw[:, j] >> 6) << 4)).astype(np.float32)

    out = np.empty((nb, 256), dtype=np.float32)
    for g in range(4):
        q = qs[:, g * 32 : (g + 1) * 32]
        q_lo = (q & 0x0F).astype(np.float32)
        q_hi = (q >> 4).astype(np.float32)
        s0 = d * sc[:, 2 * g : 2 * g + 1]
        m0 = dmin * mn[:, 2 * g : 2 * g + 1]
        s1 = d * sc[:, 2 * g + 1 : 2 * g + 2]
        m1 = dmin * mn[:, 2 * g + 1 : 2 * g + 2]
        out[:, g * 64 : g * 64 + 32] = s0 * q_lo - m0
        out[:, g * 64 + 32 : g * 64 + 64] = s1 * q_hi - m1
    return out.reshape(shape_c)


def read_tensor_f32(f, data_start, info) -> np.ndarray:
    ne, ty, off = info
    # GGUF shape is Fortran-order [dim0, dim1, ...]; C-order shape is reversed!
    shape_c = tuple(reversed(ne))
    n_el = int(np.prod(shape_c))
    f.seek(data_start + off)
    if ty == GGUF_F32:
        raw = f.read(n_el * 4)
        return np.frombuffer(raw, dtype=np.float32).reshape(shape_c).copy()
    elif ty == GGUF_Q8_0:
        raw = f.read((n_el // 32) * 34)
        return dequant_q8_0(raw, shape_c)
    elif ty == GGUF_Q4_K:
        raw = f.read((n_el // 256) * 144)
        return dequant_q4_k(raw, shape_c)
    else:
        raise ValueError(f"Unsupported GGUF dtype {ty}")


def quant_sym_q4_b32(w_f32: np.ndarray):
    """Pack [..., K] float32 into symmetric INT4 block-32:
    Returns (q_u8 [..., K//2], scale_f16 [..., K//32]).
    Within each 32-block, low nibble = elem 0..15, high nibble = elem 16..31 (zero-strided dequant!).
    """
    orig_shape = w_f32.shape
    K = orig_shape[-1]
    assert K % 32 == 0
    blk = w_f32.reshape(*orig_shape[:-1], K // 32, 32)
    amax = np.max(np.abs(blk), axis=-1, keepdims=True)
    scale = np.maximum(amax / 7.0, 1e-8).astype(np.float16)
    inv_s = 1.0 / scale.astype(np.float32)
    q = np.clip(np.rint(blk * inv_s), -8, 7).astype(np.int16) + 8  # [0..15]
    q = q.astype(np.uint8)
    packed = (q[..., :16] | (q[..., 16:] << 4)).reshape(*orig_shape[:-1], K // 2)
    return packed, scale.squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default="/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf")
    ap.add_argument("--out-dir", default="/tmp/inkling_qlora_weights")
    ap.add_argument("--layers", default="0-23", help="MoE layer range, e.g. 0-23")
    ap.add_argument("--skip-non-moe", action="store_true")
    ap.add_argument("--skip-moe", action="store_true")
    ap.add_argument("--scp-to", default="", help="Optional ssh dest e.g. rig:/data/qlora/weights")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    f, data_start, kv, tensors = read_gguf_index(a.gguf)

    cfg = {
        "E": int(kv["inkling2_loop.embedding_length"]),
        "N_PHYS": int(kv["inkling2_loop.block_count"]),
        "NEXP": int(kv["inkling2_loop.expert_count"]),
        "TOPK": int(kv["inkling2_loop.expert_used_count"]),
        "FF": int(kv["inkling2_loop.feed_forward_length"]),
        "NH": 24,
        "NKV": 8,
        "HD": int(kv["inkling2_loop.attention.key_length"]),
        "NREL": int(kv["inkling2_loop.attention.relative_length"]),
        "EXT": int(kv["inkling2_loop.attention.sliding_window"]),
        "BLOCK": int(kv["inkling2_loop.attn_res.block_size"]),
        "LOOP_START": int(kv["inkling2_loop.loop.start"]),
        "LOOP_END": int(kv["inkling2_loop.loop.end"]),
        "vocab_size_unpadded": int(kv["inkling2_loop.vocab_size_unpadded"]),
        "eps": float(kv["inkling2_loop.attention.layer_norm_rms_epsilon"]),
        "log_alpha": float(kv["inkling2_loop.attention.log_scale_alpha"]),
        "log_floor": float(kv["inkling2_loop.attention.log_scale_floor"]),
        "qk_clip": float(kv["inkling2_loop.attention.qk_clip"]),
        "rel_clip": float(kv["inkling2_loop.attention.relative_clip"]),
        "situ_beta": float(kv["inkling2_loop.activation.situ_beta"]),
        "situ_lbeta": float(kv["inkling2_loop.activation.situ_linear_beta"]),
        "wscale": float(kv["inkling2_loop.expert_weights_scale"]),
        "softcap": float(kv["inkling2_loop.final_logit_softcapping"]),
        "swa_pattern": [bool(x) for x in kv["inkling2_loop.attention.sliding_window_pattern"]],
    }
    cfg_path = os.path.join(a.out_dir, "config.json")
    with open(cfg_path, "w") as cf:
        json.dump(cfg, cf, indent=2)
    print(f"Wrote {cfg_path}", flush=True)

    if a.scp_to:
        host, rdir = a.scp_to.split(":", 1)
        subprocess.check_call(["ssh", host, f"mkdir -p {rdir}"])
        subprocess.check_call(["scp", "-q", cfg_path, f"{a.scp_to}/config.json"])

    if not a.skip_non_moe:
        t0 = time.time()
        non_moe = {}
        skip_names = {"token_embd.weight", "output.weight", "token_embd_norm.weight"}
        bf16_suffixes = (
            "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
            "attn_gate.weight", "attn_rel.weight", "attn_sink_proj.weight",
            "attn_k_conv_proj.weight", "attn_v_conv_proj.weight",
            "ffn_gate_inp.weight",
            "ctrl_down.weight", "ctrl_gain.weight", "ctrl_forget.weight",
        )
        for name, info in sorted(tensors.items()):
            if name in skip_names or "ffn_gate_up_exps" in name or "ffn_down_exps" in name:
                continue
            arr = read_tensor_f32(f, data_start, info)
            if name.endswith(bf16_suffixes):
                non_moe[name] = (f32_to_bf16_u16(arr), "BF16")
            else:
                non_moe[name] = (arr.astype(np.float32), "F32")
        nm_path = os.path.join(a.out_dir, "non_moe.safetensors")
        write_safetensors(nm_path, non_moe)
        mb = os.path.getsize(nm_path) / (1024 * 1024)
        print(f"Packed {nm_path} ({len(non_moe)} tensors, {mb:.1f} MiB) in {time.time()-t0:.1f}s", flush=True)
        if a.scp_to:
            ts = time.time()
            subprocess.check_call(["scp", "-q", nm_path, f"{a.scp_to}/non_moe.safetensors"])
            print(f"  uploaded non_moe.safetensors in {time.time()-ts:.1f}s", flush=True)

    if not a.skip_moe:
        l0, l1 = [int(x) for x in a.layers.split("-")]
        for i in range(l0, l1 + 1):
            t0 = time.time()
            # Stream expert-by-expert? 128*2304*2304*4 = 2.7 GiB peak f32 — fits easily in 48 GB Mac RAM!
            gu_f32 = read_tensor_f32(f, data_start, tensors[f"blk.{i}.ffn_gate_up_exps.weight"])  # [128, 2304, 2304]
            gu_q, gu_s = quant_sym_q4_b32(gu_f32)
            del gu_f32
            dn_f32 = read_tensor_f32(f, data_start, tensors[f"blk.{i}.ffn_down_exps.weight"])     # [128, 2304, 1152]
            dn_q, dn_s = quant_sym_q4_b32(dn_f32)
            del dn_f32

            mp = os.path.join(a.out_dir, f"moe_q4_L{i:02d}.safetensors")
            write_safetensors(mp, {
                "gu_q": (gu_q, "U8"),
                "gu_s": (gu_s, "F16"),
                "dn_q": (dn_q, "U8"),
                "dn_s": (dn_s, "F16"),
            })
            mb = os.path.getsize(mp) / (1024 * 1024)
            print(f"[L{i:02d}] packed {mp} ({mb:.1f} MiB) in {time.time()-t0:.1f}s", flush=True)
            if a.scp_to:
                ts = time.time()
                subprocess.check_call(["scp", "-q", mp, f"{a.scp_to}/moe_q4_L{i:02d}.safetensors"])
                os.unlink(mp)  # keep /tmp clean on Mac once uploaded
                print(f"[L{i:02d}] uploaded to {a.scp_to} in {time.time()-ts:.1f}s", flush=True)


if __name__ == "__main__":
    main()
