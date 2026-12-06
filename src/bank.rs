//! Attention-routed memory: a bank of `.zrk` blocks, scored by the exact attention a question's queries pay its keys.
//!
//! A bank is the `.zrk` blocks of a memory's slabs (the files `prefill_cached` writes). Scoring reads one thing from
//! each: the K rows of full-attention slot 0 (layer 5, pass 0), `[NKV][n][HD]` fp16 at byte `56 + 4n` of the file.
//! The 8 per-head extents of a block are one contiguous run, mapped from the file, not read.
//!
//! A score is per 64-token page: for every query (each scored token's 24 heads at slot 0, read with the query
//! capture), its attention share of the page, softmax over every key of the bank plus the query's zero-logit sink
//! (`exp(lse_page) / (exp(sink) + sum over pages of exp(lse_page))`), summed over the queries.
//!
//! On the GPU a block's keys are a no-copy buffer over its mapping where the page alignment allows (the run starts at
//! a 4-byte offset, so a buffer opens at the page below it and the kernel is given the offset), else one copy into a
//! resident buffer. `BankKeys::resident_bytes` says which.

use crate::engine::{Engine, HD, NH, NKV};
use crate::kv_share::{MappedZrk, ZeroRopeKvRef, ZrkLayout};
use crate::metal::{Buf, Enc, Pso};
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLDevice, MTLResourceOptions};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Tokens per scored page.
pub const PAGE: usize = 64;
/// Query heads per K/V head.
const GQA: usize = NH / NKV;

/// A block of a bank, by its index in the paths `BankKeys::open` was given.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockRef(pub usize);

struct Block {
    path: PathBuf,
    map: MappedZrk,
    n: usize,
    /// Depth the block was packed at (`_l<pack>` in its name; 1 when the name does not say).
    pack: usize,
    page0: usize,
}

/// The slot-0 keys of a bank's blocks, mapped. Built once per bank; `Inkling::score_last` and `Inkling::paste_ranges`
/// read it.
pub struct BankKeys {
    /// Before `blocks`, so the buffers over the mappings go before the mappings do.
    gpu: RefCell<Option<GpuKeys>>,
    /// Per block, made at its first mount: a no-copy buffer over its whole mapping (`None`: Metal would not wrap it).
    files: Vec<std::cell::OnceCell<Option<Buf>>>,
    blocks: Vec<Block>,
    pages: usize,
}

struct GpuKeys {
    /// Per block: the buffer holding its keys and the byte offset of the keys in it.
    bufs: Vec<(Buf, usize)>,
    resident: usize,
    psos: HashMap<String, Pso>,
}

/// The scored tokens' slot-0 queries as f32: `q[(h * n + tok) * HD ..]`, sinks `sink[h * n + tok]`.
pub struct Queries {
    pub n: usize,
    pub q: Vec<f32>,
    pub sink: Vec<f32>,
}

impl Queries {
    /// Rows `rows` of a query capture of `ncap` rows (`Engine::qcap_read`): slot 0's fp16 queries `[ncap][NH][HD]`,
    /// then its f32 sinks `[ncap][NH]`.
    pub fn from_capture(cap: &[u8], ncap: usize, rows: std::ops::Range<usize>) -> Queries {
        let n = rows.len();
        let mut q = vec![0f32; NH * n * HD];
        let mut sink = vec![0f32; NH * n];
        for (tok, row) in rows.enumerate() {
            for h in 0..NH {
                let qo = (row * NH + h) * HD * 2;
                for c in 0..HD {
                    q[(h * n + tok) * HD + c] = h2f(u16::from_le_bytes([cap[qo + 2 * c], cap[qo + 2 * c + 1]]));
                }
                let so = ncap * NH * HD * 2 + (row * NH + h) * 4;
                sink[h * n + tok] = f32::from_le_bytes(cap[so..so + 4].try_into().unwrap());
            }
        }
        Queries { n, q, sink }
    }
}

impl BankKeys {
    /// Map the blocks at `paths` (`.zrk` files), in order: `BlockRef(i)` is `paths[i]`.
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> Result<BankKeys, String> {
        let mut blocks = Vec::new();
        let mut pages = 0;
        for p in paths {
            let path = p.as_ref().to_path_buf();
            let map = MappedZrk::open(&path).ok_or_else(|| format!("{}: not a .zrk block (missing or malformed)", path.display()))?;
            let r = map.as_ref();
            let n = r.toks.len();
            if n == 0 || r.full_kv.len() < NKV * n * HD || r.full_kv.len() % (2 * NKV * n * HD) != 0 {
                return Err(format!("{}: {} K/V values for {n} tokens is no whole number of full slots", path.display(), r.full_kv.len()));
            }
            let pack = path
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|s| s.rsplit_once("_l"))
                .and_then(|(_, l)| l.parse().ok())
                .unwrap_or(1usize)
                .max(1);
            blocks.push(Block { path, map, n, pack, page0: pages });
            pages += n.div_ceil(PAGE);
        }
        let files = blocks.iter().map(|_| std::cell::OnceCell::new()).collect();
        Ok(BankKeys { blocks, pages, gpu: RefCell::new(None), files })
    }

    /// Block `b`'s mapped file: its first byte (page-aligned), and its sections' layout.
    pub(crate) fn file(&self, b: BlockRef) -> (*const u8, ZrkLayout) {
        let m = &self.blocks[b.0].map;
        (m.ptr as *const u8, m.layout())
    }

    /// A no-copy buffer over block `b`'s whole mapping (byte `i` of the file is byte `i` of the buffer), made on first
    /// use; `None` when Metal will not wrap the mapping (then the mount copies on the host).
    pub(crate) fn file_buf(&self, eng: &Engine, b: BlockRef) -> Option<&Buf> {
        self.files[b.0]
            .get_or_init(|| {
                let m = &self.blocks[b.0].map;
                let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
                // mmap maps whole pages, so the length rounded up to one is still mapped.
                let len = m.len.next_multiple_of(page);
                if len > eng.gpu.dev.maxBufferLength() {
                    return None;
                }
                unsafe {
                    eng.gpu.dev.newBufferWithBytesNoCopy_length_options_deallocator(
                        std::ptr::NonNull::new(m.ptr as *mut std::ffi::c_void)?,
                        len,
                        MTLResourceOptions::StorageModeShared,
                        None,
                    )
                }
            })
            .as_ref()
    }

    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Pages over the whole bank (each block's pages in order, `PAGE` tokens each, its last one short).
    pub fn pages(&self) -> usize {
        self.pages
    }

    /// The bank page of block `b`'s first page.
    pub fn page0(&self, b: BlockRef) -> usize {
        self.blocks[b.0].page0
    }

    /// Tokens per block.
    pub fn block_lens(&self) -> Vec<usize> {
        self.blocks.iter().map(|b| b.n).collect()
    }

    pub fn path(&self, b: BlockRef) -> &Path {
        &self.blocks[b.0].path
    }

    /// Block `b`'s tokens.
    pub fn tokens(&self, b: BlockRef) -> Result<&[u32], String> {
        Ok(self.blocks.get(b.0).ok_or_else(|| format!("no block {} in a bank of {}", b.0, self.blocks.len()))?.map.as_ref().toks)
    }

    /// Block `b`'s sections and its pack depth.
    pub(crate) fn block(&self, b: BlockRef) -> Result<(ZeroRopeKvRef<'_>, usize), String> {
        let blk = self.blocks.get(b.0).ok_or_else(|| format!("no block {} in a bank of {}", b.0, self.blocks.len()))?;
        Ok((blk.map.as_ref(), blk.pack))
    }

    /// Block `b`'s slot-0 keys, `[NKV][n][HD]`.
    fn keys(&self, b: usize) -> &[u16] {
        let blk = &self.blocks[b];
        &blk.map.as_ref().full_kv[..NKV * blk.n * HD]
    }

    /// Bytes of slot-0 keys over the bank (mapped from the files, in the page cache, not copied).
    pub fn key_bytes(&self) -> usize {
        self.blocks.iter().map(|b| NKV * b.n * HD * 2).sum()
    }

    /// Bytes copied into resident GPU buffers (0 while every block is a no-copy buffer over its mapping, or before the
    /// first GPU score).
    pub fn resident_bytes(&self) -> usize {
        self.gpu.borrow().as_ref().map_or(0, |g| g.resident)
    }

    // ------------------------------------------------------------------------------------------------- CPU

    /// Page scores of `qs` over the bank, on the CPU (every core).
    pub fn score_cpu(&self, qs: &Queries) -> Vec<f32> {
        let nq = NH * qs.n;
        let pages = self.pages;
        let mut lse = vec![0f32; nq * pages];
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
        // Work items: (block, first page, last page) chunks, spread over the threads.
        let mut items: Vec<(usize, usize, usize)> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            let np = blk.n.div_ceil(PAGE);
            let step = np.div_ceil(threads).max(1);
            let mut p = 0;
            while p < np {
                items.push((b, p, (p + step).min(np)));
                p += step;
            }
        }
        let out = SendPtr(lse.as_mut_ptr());
        // (keys, tokens, first page) per block: the mapped slices are all the threads read.
        let views: Vec<(&[u16], usize, usize)> =
            self.blocks.iter().enumerate().map(|(b, blk)| (self.keys(b), blk.n, blk.page0)).collect();
        std::thread::scope(|s| {
            for th in 0..threads {
                let (items, out, views) = (&items, &out, &views);
                s.spawn(move || {
                    let mut kf = vec![0f32; PAGE * HD];
                    for &(b, pa, pb) in items.iter().skip(th).step_by(threads) {
                        let (keys, n, page0) = views[b];
                        for g in 0..NKV {
                            for p in pa..pb {
                                let (t0, t1) = (p * PAGE, ((p + 1) * PAGE).min(n));
                                for (i, t) in (t0..t1).enumerate() {
                                    for c in 0..HD {
                                        kf[i * HD + c] = h2f(keys[(g * n + t) * HD + c]);
                                    }
                                }
                                for h in g * GQA..(g + 1) * GQA {
                                    for tok in 0..qs.n {
                                        let qi = h * qs.n + tok;
                                        let q = &qs.q[qi * HD..(qi + 1) * HD];
                                        let (mut m, mut sum) = (f32::NEG_INFINITY, 0f32);
                                        for i in 0..t1 - t0 {
                                            let l = dot(q, &kf[i * HD..(i + 1) * HD]);
                                            if l > m {
                                                sum = sum * (m - l).exp() + 1.0;
                                                m = l;
                                            } else {
                                                sum += (l - m).exp();
                                            }
                                        }
                                        unsafe { *out.0.add(qi * pages + page0 + p) = m + sum.ln() };
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });
        shares(&lse, &qs.sink, pages)
    }

    // ------------------------------------------------------------------------------------------------- GPU

    /// Page scores of `n` captured tokens' slot-0 queries (rows `row0..row0 + n` of the capture buffer `qcap`, which
    /// holds `ncap` rows), on the GPU.
    pub(crate) fn score_gpu(&self, eng: &Engine, qcap: &Buf, ncap: usize, row0: usize, n: usize) -> Result<Vec<f32>, String> {
        self.gpu_ready(eng)?;
        let g = self.gpu.borrow();
        let g = g.as_ref().expect("made above");
        let nq = NH * n;
        let pages = self.pages;
        let lse = eng.gpu.buffer(nq * pages * 4);
        let lz = eng.gpu.buffer(nq * 4);
        let score = eng.gpu.buffer(pages * 4);
        let cb = eng.gpu.cmd();
        let e = Enc::new(&cb);
        e.pso(&g.psos["k_bank_lse"]);
        let tg = (GQA * n).next_multiple_of(32).clamp(64, 256);
        for (b, blk) in self.blocks.iter().enumerate() {
            let (buf, off) = &g.bufs[b];
            let a = LseArgs { n: blk.n as u32, page0: blk.page0 as u32, pages: pages as u32, nq_tok: n as u32, row0: row0 as u32, key_off: (*off / 2) as u32 };
            e.buf(buf, 0, 0);
            e.buf(qcap, 0, 1);
            e.buf(&lse, 0, 2);
            e.bytes(&a, 3);
            e.dispatch((blk.n.div_ceil(PAGE), NKV, 1), tg);
        }
        e.barrier();
        e.pso(&g.psos["k_bank_lz"]);
        let a = LzArgs { pages: pages as u32, nq_tok: n as u32, row0: row0 as u32, ncap: ncap as u32 };
        e.buf(&lse, 0, 0);
        e.buf(qcap, 0, 1);
        e.buf(&lz, 0, 2);
        e.bytes(&a, 3);
        e.dispatch((nq, 1, 1), 256);
        e.barrier();
        e.pso(&g.psos["k_bank_score"]);
        let a = ScoreArgs { pages: pages as u32, nq: nq as u32 };
        e.buf(&lse, 0, 0);
        e.buf(&lz, 0, 1);
        e.buf(&score, 0, 2);
        e.bytes(&a, 3);
        e.dispatch((pages.div_ceil(256), 1, 1), 256);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        let out = unsafe { std::slice::from_raw_parts(score.contents().as_ptr() as *const f32, pages) };
        Ok(out.to_vec())
    }

    /// Compile the kernels and make each block's key buffer, once.
    fn gpu_ready(&self, eng: &Engine) -> Result<(), String> {
        if self.gpu.borrow().is_some() {
            return Ok(());
        }
        let psos = eng.gpu.compile_lib(SCORE_SRC, &["k_bank_lse", "k_bank_lz", "k_bank_score"]);
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let (mut bufs, mut resident) = (Vec::new(), 0);
        for (b, blk) in self.blocks.iter().enumerate() {
            let keys = self.keys(b);
            let bytes = std::mem::size_of_val(keys);
            // The mapping starts on a page; the keys at `off[1]` (4-byte aligned): open the buffer at the page below.
            let start = blk.map.off[1];
            let (lo, hi) = (start / page * page, (start + bytes).next_multiple_of(page));
            let nocopy = (hi <= blk.map.len.next_multiple_of(page))
                .then(|| unsafe {
                    eng.gpu.dev.newBufferWithBytesNoCopy_length_options_deallocator(
                        std::ptr::NonNull::new(blk.map.ptr.add(lo) as *mut std::ffi::c_void).expect("mapped"),
                        hi - lo,
                        MTLResourceOptions::StorageModeShared,
                        None,
                    )
                })
                .flatten();
            match nocopy {
                Some(buf) => bufs.push((buf, start - lo)),
                None => {
                    let buf = eng.gpu.buffer(bytes);
                    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr() as *const u8, buf.contents().as_ptr() as *mut u8, bytes) };
                    resident += bytes;
                    bufs.push((buf, 0));
                }
            }
        }
        *self.gpu.borrow_mut() = Some(GpuKeys { bufs, resident, psos });
        Ok(())
    }
}

/// Per-page scores from per-(query, page) logsumexps `lse[q * pages + p]` and per-query sinks: each query's share of
/// each page (softmax over the pages and its sink), summed over the queries.
fn shares(lse: &[f32], sink: &[f32], pages: usize) -> Vec<f32> {
    let mut score = vec![0f64; pages];
    for (q, &s) in sink.iter().enumerate() {
        let row = &lse[q * pages..(q + 1) * pages];
        let m = row.iter().copied().fold(s, f32::max);
        let z = (s - m).exp() as f64 + row.iter().map(|&l| (l - m).exp() as f64).sum::<f64>();
        for (o, &l) in score.iter_mut().zip(row) {
            *o += (l - m).exp() as f64 / z;
        }
    }
    score.into_iter().map(|x| x as f32).collect()
}

struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    for c in 0..HD / 8 {
        for j in 0..8 {
            acc[j] += a[c * 8 + j] * b[c * 8 + j];
        }
    }
    acc.iter().sum()
}

/// fp16 bits to f32 (infinities and NaNs read as 0: a key or query never holds one).
pub fn h2f(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as f32;
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => 0.0,
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

#[repr(C)]
struct LseArgs {
    n: u32,
    page0: u32,
    pages: u32,
    nq_tok: u32,
    row0: u32,
    key_off: u32,
}

#[repr(C)]
struct LzArgs {
    pages: u32,
    nq_tok: u32,
    row0: u32,
    ncap: u32,
}

#[repr(C)]
struct ScoreArgs {
    pages: u32,
    nq: u32,
}

/// 1. `k_bank_lse`: one threadgroup per (page, K/V head); the page's 64 keys staged in threadgroup memory, one thread
///    per query of the head's 3 query heads, an online logsumexp over the page: `lse[(h * nq_tok + tok) * pages + p]`.
/// 2. `k_bank_lz`: one threadgroup per query: the logsumexp over every page and the query's sink.
/// 3. `k_bank_score`: one thread per page: the sum over queries of `exp(lse - lz)`.
///
/// No infinities anywhere (the library is built with fast math).
const SCORE_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct LseArgs { uint n; uint page0; uint pages; uint nq_tok; uint row0; uint key_off; };
struct LzArgs { uint pages; uint nq_tok; uint row0; uint ncap; };
struct ScoreArgs { uint pages; uint nq; };

kernel void k_bank_lse(device const half* kb [[buffer(0)]], device const half* qc [[buffer(1)]],
                       device float* lse [[buffer(2)]], constant LseArgs& a [[buffer(3)]],
                       uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint2 ntg2 [[threads_per_threadgroup]]) {
    // Metal wants the grid-position attributes all scalar or all the same vector width: tgp is uint2.
    const uint ntg = ntg2.x;
    threadgroup half4 ks[64 * 32];
    const uint page = tgp.x, g = tgp.y;
    const uint t0 = page * 64;
    const uint nt = min(64u, a.n - t0);
    device const packed_half4* src = (device const packed_half4*)(kb + a.key_off + ((ulong)g * a.n + t0) * 128);
    for (uint i = tid; i < nt * 32; i += ntg) ks[i] = half4(src[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nq = a.nq_tok * 3;
    for (uint qi = tid; qi < nq; qi += ntg) {
        const uint tok = qi / 3, h = g * 3 + qi % 3;
        device const packed_half4* qp = (device const packed_half4*)(qc + ((ulong)(a.row0 + tok) * 24 + h) * 128);
        half4 q[32];
        for (uint c = 0; c < 32; c++) q[c] = half4(qp[c]);
        float m = -1e30f, s = 0.0f;
        for (uint t = 0; t < nt; t++) {
            float acc = 0.0f;
            for (uint c = 0; c < 32; c++) acc += dot(float4(q[c]), float4(ks[t * 32 + c]));
            if (acc > m) { s = s * exp(m - acc) + 1.0f; m = acc; } else { s += exp(acc - m); }
        }
        lse[((ulong)h * a.nq_tok + tok) * a.pages + a.page0 + page] = m + log(s);
    }
}

kernel void k_bank_lz(device const float* lse [[buffer(0)]], device const float* qcf [[buffer(1)]],
                      device float* lz [[buffer(2)]], constant LzArgs& a [[buffer(3)]],
                      uint q [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint ntg [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float red[32];
    const uint h = q / a.nq_tok, tok = q % a.nq_tok;
    const float sink = qcf[(ulong)a.ncap * 24 * 64 + (a.row0 + tok) * 24 + h];
    device const float* row = lse + (ulong)q * a.pages;
    float m = sink;
    for (uint p = tid; p < a.pages; p += ntg) m = max(m, row[p]);
    m = simd_max(m);
    if (lane == 0) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = red[0];
    for (uint i = 1; i < nsg; i++) m = max(m, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (uint p = tid; p < a.pages; p += ntg) s += exp(row[p] - m);
    s = simd_sum(s);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = exp(sink - m);
        for (uint i = 0; i < nsg; i++) t += red[i];
        lz[q] = m + log(t);
    }
}

kernel void k_bank_score(device const float* lse [[buffer(0)]], device const float* lz [[buffer(1)]],
                         device float* score [[buffer(2)]], constant ScoreArgs& a [[buffer(3)]],
                         uint p [[thread_position_in_grid]]) {
    if (p >= a.pages) return;
    float s = 0.0f;
    for (uint q = 0; q < a.nq; q++) s += exp(lse[(ulong)q * a.pages + p] - lz[q]);
    score[p] = s;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_share::{CachedZeroRopeKv, ZeroRopeKvCache};

    fn f2h(x: f32) -> u16 {
        crate::kv_share::f32_to_f16(x)
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    /// A tiny bank on disk: blocks of `lens` tokens with one full slot each (K then V), random fp16 keys.
    fn bank(dir: &Path, lens: &[usize], rng: &mut Rng) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        for (i, &n) in lens.iter().enumerate() {
            let full_kv: Vec<u16> = (0..2 * NKV * n * HD).map(|_| f2h(rng.next() * 0.6)).collect();
            let toks: Vec<u32> = (0..n as u32).map(|t| t + 1000 * i as u32).collect();
            let end_cs = vec![0u8; 8];
            let bytes_used = full_kv.len() * 2 + end_cs.len() + n * 4;
            let blk = CachedZeroRopeKv { toks, full_kv, swa_tail_kv: Vec::new(), swa_tail_len: 0, end_cs, dspark_taps: Vec::new(), bytes_used };
            let key = (0xabc0 + i as u64, 72, 1);
            ZeroRopeKvCache::with_disk_dir(1 << 30, dir).insert(key, blk);
            paths.push(dir.join(format!("{:016x}_s72_l1.zrk", key.0)));
        }
        paths
    }

    /// The definition, one key at a time, in f64: each query's softmax over every key of the bank and its sink,
    /// summed per page.
    fn brute(keys: &BankKeys, qs: &Queries) -> Vec<f64> {
        let mut out = vec![0f64; keys.pages()];
        for h in 0..NH {
            let g = h / GQA;
            for tok in 0..qs.n {
                let qi = h * qs.n + tok;
                let q = &qs.q[qi * HD..(qi + 1) * HD];
                let mut logits: Vec<(usize, f64)> = Vec::new();
                for (b, blk) in keys.blocks.iter().enumerate() {
                    let k = keys.keys(b);
                    for t in 0..blk.n {
                        let l: f64 = (0..HD).map(|c| q[c] as f64 * h2f(k[(g * blk.n + t) * HD + c]) as f64).sum();
                        logits.push((blk.page0 + t / PAGE, l));
                    }
                }
                let s = qs.sink[qi] as f64;
                let m = logits.iter().map(|x| x.1).fold(s, f64::max);
                let z = (s - m).exp() + logits.iter().map(|x| (x.1 - m).exp()).sum::<f64>();
                for (p, l) in logits {
                    out[p] += (l - m).exp() / z;
                }
            }
        }
        out
    }

    #[test]
    fn cpu_scores_match_the_brute_force_definition_on_a_tiny_bank() {
        let dir = std::env::temp_dir().join(format!("bank-keys-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut rng = Rng(5);
        // A block under one page, one with a short last page, one of whole pages.
        let paths = bank(&dir, &[40, 150, 128], &mut rng);
        let keys = BankKeys::open(&paths).expect("open");
        assert_eq!(keys.pages(), 1 + 3 + 2);
        assert_eq!(keys.block_lens(), vec![40, 150, 128]);
        assert_eq!(keys.page0(BlockRef(2)), 4);
        assert_eq!(keys.tokens(BlockRef(1)).unwrap()[0], 1000);
        assert_eq!(keys.key_bytes(), (40 + 150 + 128) * NKV * HD * 2);
        let n = 3;
        let qs = Queries {
            n,
            q: (0..NH * n * HD).map(|_| rng.next() * 0.5).collect(),
            sink: (0..NH * n).map(|_| rng.next() * 2.0).collect(),
        };
        let got = keys.score_cpu(&qs);
        let want = brute(&keys, &qs);
        for (p, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((*g as f64 - w).abs() < 1e-4 * (1.0 + w.abs()), "page {p}: {g} vs {w}");
        }
        // Every query's shares and its sink's add up to one.
        let total: f64 = want.iter().sum();
        assert!(total > 0.0 && total < (NH * n) as f64);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn queries_are_read_from_a_capture_by_row() {
        let ncap = 4;
        let mut cap = vec![0u8; ncap * (NH * HD * 2 + NH * 4)];
        // Row 2, head 5: query values and sink.
        for c in 0..HD {
            let v = f2h(c as f32 / 64.0).to_le_bytes();
            let o = (2 * NH + 5) * HD * 2 + 2 * c;
            cap[o..o + 2].copy_from_slice(&v);
        }
        let so = ncap * NH * HD * 2 + (2 * NH + 5) * 4;
        cap[so..so + 4].copy_from_slice(&1.5f32.to_le_bytes());
        let qs = Queries::from_capture(&cap, ncap, 1..3);
        assert_eq!(qs.n, 2);
        // Row 2 is the second scored token.
        assert_eq!(qs.q[(5 * 2 + 1) * HD + 64], 1.0);
        assert_eq!(qs.sink[5 * 2 + 1], 1.5);
        assert_eq!(qs.sink[5 * 2], 0.0);
    }
}
