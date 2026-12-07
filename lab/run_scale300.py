#!/usr/bin/env python3
"""Pipelined 300-prompt DSpark harvest (Mac) -> upload & convert (rig) -> train (rig RTX 4080).

Harvests 6 batches of 50 prompts on Mac; while batch i+1 harvests on Mac, batch i's shards
upload to `rig` and convert via `dspark_st2pt.py` in parallel (hiding ~10 min of Wi-Fi SCP!).
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "lab/results")
BIN = os.path.join(ROOT, "target/release/inkling")
MODEL = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf"
MTP = "/Users/tima/erisinky/models/varloop-mtp.safetensors"
POLICY = "4L+ws5p+loopcd:0.25+dspark"


def start_upload_batch(bi: int, local_dir: str) -> subprocess.Popen:
    remote_st = f"/data/shards/scale300/st_b{bi}"
    remote_pt = "/data/shards/scale300/train"
    cmd = (
        f"ssh rig 'mkdir -p {remote_st} {remote_pt}' && "
        f"scp -q {local_dir}/shard_*.safetensors rig:{remote_st}/ && "
        f"ssh rig '/data/ml/.venv/bin/python /data/dspark/dspark_st2pt.py {remote_st} --out {remote_pt} --logits-fp16 && "
        f"for f in {remote_pt}/shard_*.pt; do b=$(basename \"$f\"); "
        f"case \"$b\" in b*) ;; *) mv \"$f\" \"{remote_pt}/b{bi}_$b\" ;; esac; done && "
        f"rm -rf {remote_st}'"
    )
    print(f"[pipe] Starting background upload+convert for batch {bi}...", flush=True)
    return subprocess.Popen(["bash", "-c", cmd])


def main():
    t0 = time.perf_counter()
    subprocess.check_call(["ssh", "rig", "rm -rf /data/shards/scale300 && mkdir -p /data/shards/scale300/train"])

    pending_upload: tuple[int, subprocess.Popen] | None = None
    for bi in range(6):
        b_prompts = os.path.join(RES, f"scale300_batches/batch_{bi}.txt")
        b_out = os.path.join(RES, f"scale300_st_b{bi}")
        os.makedirs(b_out, exist_ok=True)
        tb = time.perf_counter()
        print(f"\n[harvest] Batch {bi}/5 (50 prompts x 384 tok)...", flush=True)
        subprocess.check_call([
            BIN, "harvest-dspark", "-m", MODEL,
            "--dspark", MTP, "--policy", POLICY,
            "--prompts", b_prompts, "-n", "384",
            "--spec-k", "4", "--harvest-k", "4", "--stride", "1",
            "--out", b_out,
        ])
        print(f"[harvest] Batch {bi} finished in {time.perf_counter()-tb:.1f}s", flush=True)

        # Wait for previous batch upload before kicking off next (keeps Wi-Fi clean & sequential)
        if pending_upload is not None:
            pbi, proc = pending_upload
            rc = proc.wait()
            if rc != 0:
                sys.exit(f"Upload/convert failed for batch {pbi} (rc={rc})")
            print(f"[pipe] Batch {pbi} uploaded & converted on rig.", flush=True)
            # Clean local st_b{pbi} to save Mac SSD space (~550 MiB each)
            subprocess.call(["rm", "-rf", os.path.join(RES, f"scale300_st_b{pbi}")])

        pending_upload = (bi, start_upload_batch(bi, b_out))

    if pending_upload is not None:
        pbi, proc = pending_upload
        rc = proc.wait()
        if rc != 0:
            sys.exit(f"Upload/convert failed for batch {pbi} (rc={rc})")
        print(f"[pipe] Batch {pbi} uploaded & converted on rig.", flush=True)
        subprocess.call(["rm", "-rf", os.path.join(RES, f"scale300_st_b{pbi}")])

    print(f"\n[pipe] All 6 batches harvested + uploaded + converted in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)

    # Verify shard count on rig & train!
    subprocess.check_call([
        "ssh", "rig",
        "ls /data/shards/scale300/train/*.pt | wc -l && "
        "/data/ml/.venv/bin/python /data/dspark/train_dspark.py "
        "--mtp /data/dspark/varloop-mtp.safetensors "
        "--io /data/dspark/inkling_io.safetensors "
        "--shards-dir /data/shards/scale300/train "
        "--val-shard /data/shards/broad/val "
        "--out /data/dspark/varloop-mtp-scale300.safetensors "
        "--k 4 --batch-anchors 32 --lr 1.5e-5 --epochs 3 --log-every 250 --pause-vram-mib 2000",
    ])
    print(f"\n[done] Total harvest + train elapsed: {(time.perf_counter()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
