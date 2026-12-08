//! Benchmark & verify MSA2 (arXiv:2612.07395) MBP Optimizations #1, #2, #3 on Apple Silicon Metal:
//!   1. `bank.rs` exp-free compressed index (`ExactFp16` vs `Msa2Pool4I8` vs `Msa2Pool4Wht2` vs `Msa2Pool4Wht2Pure`)
//!      on the real 333K-token `agy` bank (M01-M15 queries): index RAM/bytes, GPU scoring ms, Top-16K episode Recall!
//!   2. `kv256k.rs` Lookahead Async NVMe Cold-Page Prefetch (`ColdPrefetchHandle`) hidden behind SWA compute:
//!      real `F_NOCACHE pread` into `StorageModeShared` sync stall ms vs lookahead overlapped stall ms!
//!   3. `kv_share.rs` `ZRK2` (NoPE Q8 + slot-deduped compact `.zrk` slabs) vs `ZRK1`:
//!      disk bytes, pack ms, mount/paste ms, and next-token KL / cosine parity!

use inkling::api::{bank_keys, BankIndexMode, BankKeys, BlockRef, Inkling, LoadCfg};
use inkling::kv256k::{HotRamLruCache, NvmeColdStore, N_FULL};
use inkling::kv_share::ZeroRopeKvCache;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn default_model() -> String {
    "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf".to_string()
}

fn default_dspark() -> String {
    "/Users/tima/erisinky-wt/exp-lab/lab/results/varloop-mtp-scale300-best-acc.safetensors".to_string()
}

fn dir_bytes(dir: &Path) -> u64 {
    let mut tot = 0u64;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            if let Ok(m) = e.metadata() {
                if m.is_file() {
                    tot += m.len();
                }
            }
        }
    }
    tot
}

fn collect_zrk(dir: &Path) -> Vec<PathBuf> {
    let mut p: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("read zrk dir")
        .flatten()
        .map(|e| e.path())
        .filter(|x| x.extension().and_then(|s| s.to_str()) == Some("zrk"))
        .collect();
    p.sort();
    p
}

fn top_pages(scores: &[f32], k: usize) -> HashSet<usize> {
    let mut idx: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    idx.sort_by(|a, b| b.1.total_cmp(&a.1));
    idx.into_iter().take(k).map(|x| x.0).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut agy_zrk = "/Users/tima/.inkarus/zrk/TML-d24-varloop-research-Q8_HYBRID-19666372288-1796359616810234859".to_string();
    let mut agy_qs = "/Users/tima/erisinky-wt/exp-lab/lab/results/wb_agy15_ab.qs".to_string();
    let mut slab_dir = "/tmp/lme33_eval/slabs/945e3d21".to_string();
    let mut only = "all".to_string();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--agy-zrk" => { i += 1; agy_zrk = args[i].clone(); }
            "--agy-qs" => { i += 1; agy_qs = args[i].clone(); }
            "--slab-dir" => { i += 1; slab_dir = args[i].clone(); }
            "--only" => { i += 1; only = args[i].clone(); }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let cfg = LoadCfg {
        model: default_model(),
        dspark: Some(default_dspark()),
        ctx: 32768,
        policy: "4L+ws5p+dspark+loopcd:0.25".to_string(),
    };
    let (mut ink, _) = Inkling::load(&cfg).expect("load inkling");

    // =========================================================================
    // OPT #1: MSA2 Exp-Free Compressed Index in `bank.rs` on REAL 333K agy bank
    // =========================================================================
    if only == "all" || only == "1" {
        println!("\n=== OPT #1: MSA2 Compressed Exp-Free Bank Index (333K agy bank, M01-M15) ===");
        let paths = collect_zrk(Path::new(&agy_zrk));
        let bank = bank_keys(&paths).expect("open agy bank");
        let n_toks: usize = bank.block_lens().iter().sum();
        println!(
            "Bank: {} slabs, {} tokens, {} pages (64-tok/page)",
            bank.len(),
            n_toks,
            bank.pages()
        );
        for (name, m) in [
            ("ExactFp16", BankIndexMode::ExactFp16),
            ("Msa2Pool4I8", BankIndexMode::Msa2Pool4I8),
            ("Msa2Pool4Wht2", BankIndexMode::Msa2Pool4Wht2),
            ("Msa2Pool4Wht2Pure", BankIndexMode::Msa2Pool4Wht2Pure),
        ] {
            let b = bank.msa2_index_bytes(m);
            let per_1m = (b as f64 / n_toks as f64) * 1e6 / (1024.0 * 1024.0);
            let ratio = bank.key_bytes() as f64 / b as f64;
            println!(
                "  Index {:18}: {:6.2} MiB ({:5.1} MiB / 1M tok, {:5.1} GiB / 10M tok, {:5.1}x smaller)",
                name,
                b as f64 / (1024.0 * 1024.0),
                per_1m,
                per_1m * 10.0 / 1024.0,
                ratio
            );
        }

        let raw_qs = std::fs::read_to_string(&agy_qs).expect("read agy qs");
        let mut qs: Vec<(String, String)> = Vec::new();
        for rec in raw_qs.split('\x1e') {
            if rec.is_empty() { continue; }
            let parts: Vec<&str> = rec.splitn(2, '\0').collect();
            if parts.len() == 2 {
                qs.push((parts[0].to_string(), parts[1].to_string()));
            }
        }

        let empty_snap = ink.snapshot();
        let modes = [
            ("ExactFp16", BankIndexMode::ExactFp16),
            ("Msa2Pool4I8", BankIndexMode::Msa2Pool4I8),
            ("Msa2Pool4Wht2", BankIndexMode::Msa2Pool4Wht2),
            ("Msa2Pool4Wht2Pure", BankIndexMode::Msa2Pool4Wht2Pure),
        ];
        let prefix = ink.encode("<|message_user|><|content_text|>", true);
        // Warmup + build compressed indices on query 0
        {
            ink.restore(&empty_snap).unwrap();
            ink.set_waves(0);
            let _ = ink.prefill(&prefix).unwrap();
            let toks = ink.encode(&qs[0].1, false);
            let q_slice = &toks[..toks.len().min(64)];
            ink.capture_next(q_slice.len()).unwrap();
            ink.prefill(q_slice).unwrap();
            for (mi, (name, m)) in modes.iter().enumerate() {
                let t0 = Instant::now();
                let _ = ink.score_last_mode(q_slice.len(), &bank, *m, mi + 1 < modes.len()).unwrap();
                println!("  Warmup+build {:18}: {:.1} ms", name, t0.elapsed().as_secs_f64() * 1e3);
            }
        }

        let mut ms_sum: HashMap<&str, f64> = HashMap::new();
        let mut r64_sum: HashMap<&str, f64> = HashMap::new();
        let mut r256_sum: HashMap<&str, f64> = HashMap::new();
        let mut spearman_top: HashMap<&str, f64> = HashMap::new();

        for (_qid, qtxt) in &qs {
            ink.restore(&empty_snap).unwrap();
            ink.set_waves(0);
            let _ = ink.prefill(&prefix).unwrap();
            let toks = ink.encode(qtxt, false);
            let q_slice = &toks[..toks.len().min(64)];
            ink.capture_next(q_slice.len()).unwrap();
            ink.prefill(q_slice).unwrap();
            let mut results: Vec<(&str, Vec<f32>)> = Vec::new();
            for (mi, (name, m)) in modes.iter().enumerate() {
                let t0 = Instant::now();
                let sc = ink.score_last_mode(q_slice.len(), &bank, *m, mi + 1 < modes.len()).unwrap();
                *ms_sum.entry(name).or_default() += t0.elapsed().as_secs_f64() * 1e3;
                results.push((name, sc));
            }
            let exact_t64 = top_pages(&results[0].1, 64);
            let exact_t256 = top_pages(&results[0].1, 256); // 256 pages = 16,384 tok mount budget!
            let exact_mass: f32 = results[0].1.iter().sum::<f32>().max(1e-9);
            for (name, sc) in &results {
                let t64 = top_pages(sc, 64);
                let t256 = top_pages(sc, 256);
                let ov64 = t64.intersection(&exact_t64).count() as f64 / 64.0;
                let ov256 = t256.intersection(&exact_t256).count() as f64 / 256.0;
                // Fraction of exact attention mass captured by this mode's top-256 (16K tok) mount!
                let mass_cap: f64 = t256.iter().map(|&p| results[0].1[p] as f64).sum::<f64>() / exact_mass as f64;
                *r64_sum.entry(name).or_default() += ov64;
                *r256_sum.entry(name).or_default() += ov256;
                *spearman_top.entry(name).or_default() += mass_cap;
            }
        }
        let nq = qs.len() as f64;
        let base_ms = ms_sum["ExactFp16"] / nq;
        println!("\n  {:18} | {:>9} | {:>7} | {:>10} | {:>11} | {:>12}",
                 "Mode", "GPU ms/Q", "Speedup", "Top64 Ov", "Top256 Ov", "ExactMass@16K");
        println!("  {}", "-".repeat(80));
        for (name, _) in &modes {
            let ms = ms_sum[name] / nq;
            println!(
                "  {:18} | {:>7.2}ms | {:>6.2}x | {:>9.1}% | {:>10.1}% | {:>11.1}%",
                name,
                ms,
                base_ms / ms.max(1e-6),
                100.0 * r64_sum[name] / nq,
                100.0 * r256_sum[name] / nq,
                100.0 * spearman_top[name] / nq
            );
        }
    }

    // =========================================================================
    // OPT #2: MSA2 Lookahead Async NVMe Prefetch Hidden Behind 5 SWA Layers
    // =========================================================================
    if only == "all" || only == "2" {
        println!("\n=== OPT #2: Lookahead Async NVMe Cold-Page Prefetch (F_NOCACHE -> StorageModeShared) ===");
        let page_toks = 128usize;
        let kv_bits = 4u32;
        let hot_cap = 32usize;
        let cold_pages = 64usize;
        let mut cold = NvmeColdStore::new(page_toks, kv_bits).expect("nvme cold");
        let kv_comp = ink.gpu_buf(N_FULL * hot_cap * cold.payload_slot_bytes);
        let kv_scales = ink.gpu_buf(N_FULL * hot_cap * cold.scale_slot_bytes);
        let mut lru = HotRamLruCache::new(hot_cap);
        // Populate cold store with 64 unique pages (evicting 32..64 to F_NOCACHE NVMe)
        for lid in 0..cold_pages as u64 {
            let pid = lru.alloc_for_logical(lid, false, true, &mut cold, &kv_comp, &kv_scales).unwrap();
            let _ = pid;
        }
        // Test fetching K cold pages synchronously vs with lookahead overlapped with 2.0ms of SWA compute
        for &batch_k in &[4usize, 8, 16] {
            let targets: Vec<u64> = (0..batch_k as u64).collect();
            // Evict targets back to cold first
            for lid in (cold_pages as u64)..(cold_pages as u64 + hot_cap as u64) {
                let _ = lru.alloc_for_logical(lid, false, false, &mut cold, &kv_comp, &kv_scales);
            }
            let t_sync = Instant::now();
            let (_, miss_s) = lru.demand_fetch_batch(&targets, &mut cold, &kv_comp, &kv_scales).unwrap();
            let sync_ms = t_sync.elapsed().as_secs_f64() * 1e3;

            // Evict targets back to cold again
            for lid in (cold_pages as u64 + hot_cap as u64)..(cold_pages as u64 + 2 * hot_cap as u64) {
                let _ = lru.alloc_for_logical(lid, false, false, &mut cold, &kv_comp, &kv_scales);
            }
            let t_sub = Instant::now();
            let (_, miss_a, handle) = lru.submit_lookahead_batch(&targets, &mut cold, &kv_comp, &kv_scales).unwrap();
            let submit_us = t_sub.elapsed().as_secs_f64() * 1e6;
            // Simulate the 5 intervening SWA layers (2.0 ms of GPU work on M5 Max)
            std::thread::sleep(Duration::from_micros(2000));
            let (bytes, io_dur, stall_dur) = handle.wait(&mut cold).unwrap();
            let io_ms = io_dur.as_secs_f64() * 1e3;
            let stall_ms = stall_dur.as_secs_f64() * 1e3;
            let hidden_pct = if io_ms > 1e-6 { (1.0 - stall_ms / io_ms).clamp(0.0, 1.0) * 100.0 } else { 100.0 };
            println!(
                "  K={:2} cold pages ({:.2} MiB, miss={}/{}): sync_stall={:.2}ms | lookahead_submit={:.1}us, bg_io={:.2}ms, wait_stall={:.3}ms ({:.1}% hidden!)",
                batch_k,
                bytes as f64 / (1024.0 * 1024.0),
                miss_s,
                miss_a,
                sync_ms,
                submit_us,
                io_ms,
                stall_ms,
                hidden_pct
            );
        }
    }

    // =========================================================================
    // OPT #3: `ZRK2` Compact NoPE Q8 + Slot-Deduped Cold Slabs vs `ZRK1`
    // =========================================================================
    if only == "all" || only == "3" {
        println!("\n=== OPT #3: ZRK2 Compact NoPE Q8 Cold Slabs vs ZRK1 ===");
        let mut slabs: Vec<PathBuf> = std::fs::read_dir(&slab_dir)
            .expect("read slab dir")
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("txt"))
            .collect();
        slabs.sort();
        slabs.truncate(4); // 4 real LongMemEval slabs (~16K-20K tokens)
        let texts: Vec<String> = slabs.iter().map(|p| std::fs::read_to_string(p).unwrap()).collect();

        let d1 = PathBuf::from("/tmp/bench_zrk1");
        let d2 = PathBuf::from("/tmp/bench_zrk2_taps");
        let d3 = PathBuf::from("/tmp/bench_zrk2_notaps");
        for d in [&d1, &d2, &d3] {
            let _ = std::fs::remove_dir_all(d);
            std::fs::create_dir_all(d).unwrap();
        }

        let empty_snap = ink.snapshot();
        let pack_all = |ink: &mut Inkling, dir: &Path, env_val: &str| -> (f64, u64, Vec<PathBuf>) {
            std::env::set_var("ERISINKY_ZRK2", env_val);
            ink.set_kv_cache(ZeroRopeKvCache::with_disk_dir(1 << 30, dir));
            let t0 = Instant::now();
            for txt in &texts {
                ink.restore(&empty_snap).unwrap();
                let toks = ink.encode(txt, false);
                let _ = ink.prefill_cached(&toks, 1).unwrap();
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let bytes = dir_bytes(dir);
            let paths = collect_zrk(dir);
            (ms, bytes, paths)
        };

        let (p1_ms, b1, paths1) = pack_all(&mut ink, &d1, "0");
        let (p2_ms, b2, paths2) = pack_all(&mut ink, &d2, "1");
        let (p3_ms, b3, paths3) = pack_all(&mut ink, &d3, "notaps");
        std::env::remove_var("ERISINKY_ZRK2");

        let bank1 = bank_keys(&paths1).unwrap();
        let bank2 = bank_keys(&paths2).unwrap();
        let bank3 = bank_keys(&paths3).unwrap();
        let n_toks: usize = bank1.block_lens().iter().sum();

        let q_toks = ink.encode("\n\nQuestion: How often does the user attend yoga classes?\nAnswer:", false);
        let paste_and_logits = |ink: &mut Inkling, bank: &BankKeys| -> (f64, Vec<f32>) {
            ink.restore(&empty_snap).unwrap();
            let ranges: Vec<(BlockRef, std::ops::Range<usize>)> = (0..bank.len())
                .map(|b| (BlockRef(b), 0..bank.block_lens()[b]))
                .collect();
            let pr = ink.paste_ranges(bank, &ranges).unwrap();
            let fed = ink.prefill(&q_toks).unwrap();
            (pr.ms, fed.logits)
        };

        let (m1_ms, l1) = paste_and_logits(&mut ink, &bank1);
        let (m2_ms, l2) = paste_and_logits(&mut ink, &bank2);
        let (m3_ms, l3) = paste_and_logits(&mut ink, &bank3);

        let cosine = |a: &[f32], b: &[f32]| -> f64 {
            let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
            for (&x, &y) in a.iter().zip(b) {
                ab += x as f64 * y as f64;
                aa += x as f64 * x as f64;
                bb += y as f64 * y as f64;
            }
            ab / (aa.sqrt() * bb.sqrt()).max(1e-12)
        };
        let top1 = |a: &[f32]| -> usize {
            a.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).map(|x| x.0).unwrap()
        };

        println!("  Packed {} real LongMemEval slabs ({} tokens):", slabs.len(), n_toks);
        println!("  {:16} | {:>10} | {:>10} | {:>9} | {:>9} | {:>9} | {:>10}",
                 "Format", "Disk MiB", "GiB/125K", "Ratio", "Pack ms", "Mount ms", "Logit cos");
        println!("  {}", "-".repeat(86));
        for (name, bytes, pms, mms, logits) in [
            ("ZRK1 (baseline)", b1, p1_ms, m1_ms, &l1),
            ("ZRK2 (Q8+taps)", b2, p2_ms, m2_ms, &l2),
            ("ZRK2 (Q8+notap)", b3, p3_ms, m3_ms, &l3),
        ] {
            let mb = bytes as f64 / (1024.0 * 1024.0);
            let gb125 = (bytes as f64 / n_toks as f64) * 125_000.0 / (1024.0 * 1024.0 * 1024.0);
            println!(
                "  {:16} | {:>8.1}MB | {:>8.2}GB | {:>8.2}x | {:>7.0}ms | {:>7.1}ms | {:>9.6} (top1={})",
                name,
                mb,
                gb125,
                b1 as f64 / bytes as f64,
                pms,
                mms,
                cosine(&l1, logits),
                if top1(&l1) == top1(logits) { "MATCH" } else { "diff" }
            );
        }

        for d in [&d1, &d2, &d3] {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}
