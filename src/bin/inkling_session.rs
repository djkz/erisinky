//! Persistent single-engine session daemon over stdin/stdout (base64-safe KV protocol).
//!
//! Exposes the full `inkling::api::Inkling` week-of-research stack on ONE loaded model:
//!   - `Q8_HYBRID` + `AdaptiveK` + `ws5p` + `LoopCD 0.25` + `L17-Coda 5.0` (no negative extend!)
//!   - `1L` `.zrk` Zero-RoPE file/tool KV cache (`prefill_cached(&toks, 1)`) backed by disk `F_NOCACHE`
//!   - Dynamic `5L` burst (`set_loops(5)` for first N tokens, then `4L`)
//!   - Ephemeral Sheriff `PersonaHook` hot-swap (`strength=1.0` for Sheriff, `0.0` for clean Base Builder)
//!   - Multi-session `new_session` / `fork_session` / `drop_session` + `<1 ms` `snapshot` / `restore`

use std::collections::HashMap;
use std::io::{self, BufRead, Write};

use inkling::api::{Fed, Inkling, LoadCfg, Sampling, SessionId, Snapshot};
use inkling::kv_share::ZeroRopeKvCache;
use inkling::persona::{PersonaAdapter, PersonaHook, PersonaParts};

fn arg(name: &str, dflt: &str) -> String {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned()).unwrap_or_else(|| dflt.to_string())
}

const B64_ENC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
    for ch in data.chunks(3) {
        let b0 = ch[0] as u32;
        let b1 = if ch.len() > 1 { ch[1] as u32 } else { 0 };
        let b2 = if ch.len() > 2 { ch[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
        out.push(if ch.len() > 1 { B64_ENC[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if ch.len() > 2 { B64_ENC[(n & 63) as usize] as char } else { '=' });
    }
    out
}

fn b64_val(c: u8) -> Option<u32> {
    match c {
        b'A'..=b'Z' => Some((c - b'A') as u32),
        b'a'..=b'z' => Some((c - b'a' + 26) as u32),
        b'0'..=b'9' => Some((c - b'0' + 52) as u32),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn b64_decode(s: &str) -> Result<Vec<u8>, String> {
    let bytes: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if bytes.len() % 4 != 0 {
        return Err("invalid base64 length".into());
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for ch in bytes.chunks_exact(4) {
        let v0 = b64_val(ch[0]).ok_or("bad b64")?;
        let v1 = b64_val(ch[1]).ok_or("bad b64")?;
        out.push(((v0 << 2) | (v1 >> 4)) as u8);
        if ch[2] != b'=' {
            let v2 = b64_val(ch[2]).ok_or("bad b64")?;
            out.push((((v1 & 15) << 4) | (v2 >> 2)) as u8);
            if ch[3] != b'=' {
                let v3 = b64_val(ch[3]).ok_or("bad b64")?;
                out.push((((v2 & 3) << 6) | v3) as u8);
            }
        }
    }
    Ok(out)
}

fn parse_kv(parts: &[&str]) -> HashMap<String, String> {
    let mut m = HashMap::new();
    for p in parts {
        if let Some((k, v)) = p.split_once('=') {
            m.insert(k.to_string(), v.to_string());
        }
    }
    m
}

struct SessState {
    last_fed: Option<Fed>,
    pending: Option<u32>,
}

fn main() {
    // Default verified stacking wins (+6.5% @ 38K 4L, +31.8% @ 66K, +68.4% @ 142K, 32/32 exact, KL<1e-3)
    // unless caller explicitly overrides via env (e.g. INK_VSKIP_TAU=0 INK_KPACK_INT8=0).
    for (k, v) in [
        ("INK_VSKIP_TAU", "1e-4"),
        ("INK_VSKIP_RENORM", "1"),
        ("INK_KPACK_INT8", "1"),
    ] {
        if std::env::var_os(k).is_none() {
            unsafe { std::env::set_var(k, v); }
        }
    }

    let model = arg("--model", "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf");
    let dspark = arg("--dspark", "/Users/tima/erisinky/models/varloop-mtp.safetensors");
    let ctx: usize = arg("--ctx", "32768").parse().unwrap_or(32768);
    // Default audited winner policy: 4L + ws5p + AdaptiveK dspark + LoopCD 0.25 + L17-Coda 5.0 (extend=0.0) + L17 Heartbeat
    let policy = arg(
        "--policy",
        "4L+ws5p+dspark+loopcd:0.25+coda:5.0+l17_ctrl:0.0:0.0:0.985:4096:0:4:512:64",
    );
    let sheriff_adapter = arg("--sheriff-adapter", "");
    let zrk_dir = arg("--zrk-dir", "/tmp/inkling_zrk_shared");
    let zrk_mb: usize = arg("--zrk-mb", "2048").parse().unwrap_or(2048);

    let cfg = LoadCfg {
        model,
        dspark: if dspark.is_empty() || dspark == "none" { None } else { Some(dspark) },
        ctx,
        policy: policy.clone(),
    };
    let (mut ink, info) = Inkling::load(&cfg).expect("Inkling::load failed");
    ink.set_spec_k(0); // Self-calibrating AdaptiveK (8029c71)
    ink.set_kv_cache(ZeroRopeKvCache::with_disk_dir(zrk_mb * 1024 * 1024, &zrk_dir));

    let has_sheriff = !sheriff_adapter.is_empty() && sheriff_adapter != "none";
    if has_sheriff {
        let ad = PersonaAdapter::load(&ink.eng, &sheriff_adapter).expect("load --sheriff-adapter");
        let mut hook = PersonaHook::new(&ink.eng, ad, PersonaAdapter::empty(&ink.eng, "none"));
        hook.set_blend(&ink.eng, 0.0, 0.0, PersonaParts::All); // Clean Base by default
        ink.eng.attach_persona(hook);
    }

    let mut sessions: HashMap<usize, SessState> = HashMap::new();
    let home = ink.current();
    sessions.insert(home.0, SessState { last_fed: None, pending: None });
    let mut snaps: HashMap<usize, (usize, Snapshot, Option<u32>)> = HashMap::new();
    let mut next_snap_id: usize = 1;

    let mut stdout = io::stdout().lock();
    writeln!(
        stdout,
        "READY home={} loops={} dspark={} sheriff={} zrk_dir={} applied={}",
        home.0,
        info.loops,
        info.dspark as u8,
        has_sheriff as u8,
        zrk_dir,
        info.applied.join(",")
    )
    .unwrap();
    stdout.flush().unwrap();

    let stdin = io::stdin();
    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        let op = parts[0];
        let kv = parse_kv(&parts[1..]);

        let resp: Result<String, String> = (|| match op {
            "QUIT" => Ok("BYE".to_string()),
            "NEW_SESSION" => {
                let sctx: usize = kv.get("ctx").and_then(|s| s.parse().ok()).unwrap_or(ctx);
                let sid = ink.new_session(sctx)?;
                sessions.insert(sid.0, SessState { last_fed: None, pending: None });
                Ok(format!("OK id={}", sid.0))
            }
            "FORK_SESSION" => {
                let from: usize = kv.get("from").and_then(|s| s.parse().ok()).ok_or("missing from")?;
                let sctx: usize = kv.get("ctx").and_then(|s| s.parse().ok()).unwrap_or(ctx);
                let (sid, f) = ink.fork_session_timed(SessionId(from), sctx)?;
                let parent_pend = sessions.get(&from).and_then(|s| s.pending);
                sessions.insert(sid.0, SessState { last_fed: None, pending: parent_pend });
                Ok(format!("OK id={} copy_ms={:.2} fed={}", sid.0, f.copy_ms, f.pos))
            }
            "DROP_SESSION" => {
                let id: usize = kv.get("id").and_then(|s| s.parse().ok()).ok_or("missing id")?;
                if ink.current().0 == id {
                    ink.switch(home)?;
                }
                ink.drop_session(SessionId(id))?;
                sessions.remove(&id);
                Ok("OK".to_string())
            }
            "FEED" => {
                let id: usize = kv.get("id").and_then(|s| s.parse().ok()).unwrap_or(home.0);
                let pack_loops: usize = kv.get("pack_loops").and_then(|s| s.parse().ok()).unwrap_or(0);
                let sheriff: bool = kv.get("sheriff").map(|s| s == "1").unwrap_or(false);
                let b64 = kv.get("text_b64").ok_or("missing text_b64")?;
                let raw_bytes = b64_decode(b64)?;
                let text = String::from_utf8(raw_bytes).map_err(|e| e.to_string())?;

                ink.switch(SessionId(id))?;
                if has_sheriff {
                    ink.eng.set_persona_blend(0.0, if sheriff { 1.0 } else { 0.0 }, PersonaParts::All);
                }
                let mut toks = Vec::new();
                if let Some(st) = sessions.get_mut(&id) {
                    if let Some(pt) = st.pending.take() {
                        toks.push(pt);
                    }
                }
                toks.extend(ink.encode(&text, true));
                if toks.is_empty() {
                    return Err("empty feed tokens".into());
                }
                if pack_loops > 0 && !sheriff {
                    let p = ink.prefill_cached(&toks, pack_loops)?;
                    let fed_pos = ink.fed();
                    let ms = p.fed.ms;
                    if let Some(st) = sessions.get_mut(&id) {
                        st.last_fed = Some(p.fed);
                    }
                    Ok(format!(
                        "OK fed={} pasted={} packed={} stored={} prefilled={} ms={:.1}",
                        fed_pos, p.pasted, p.packed, p.stored as u8, p.prefilled, ms
                    ))
                } else {
                    let f = ink.prefill(&toks)?;
                    let fed_pos = ink.fed();
                    let ms = f.ms;
                    if let Some(st) = sessions.get_mut(&id) {
                        st.last_fed = Some(f);
                    }
                    Ok(format!(
                        "OK fed={} pasted=0 packed=0 stored=0 prefilled={} ms={:.1}",
                        fed_pos, toks.len(), ms
                    ))
                }
            }
            "GEN" => {
                let id: usize = kv.get("id").and_then(|s| s.parse().ok()).unwrap_or(home.0);
                let max_toks: usize = kv.get("max_tokens").and_then(|s| s.parse().ok()).unwrap_or(2048);
                let temp: f32 = kv.get("temp").and_then(|s| s.parse().ok()).unwrap_or(0.6);
                let loops: usize = kv.get("loops").and_then(|s| s.parse().ok()).unwrap_or(4);
                let burst_5l: usize = kv.get("burst_5l").and_then(|s| s.parse().ok()).unwrap_or(0);
                let sheriff: bool = kv.get("sheriff").map(|s| s == "1").unwrap_or(false);
                let seed: u64 = kv.get("seed").and_then(|s| s.parse().ok()).unwrap_or(0);

                ink.switch(SessionId(id))?;
                if seed > 0 {
                    ink.reseed(seed);
                }
                if has_sheriff {
                    ink.eng.set_persona_blend(0.0, if sheriff { 1.0 } else { 0.0 }, PersonaParts::All);
                }
                let s = Sampling { temp, top_p: 0.95, top_k: 64 };
                let eos = ink.eos();

                let anchor = {
                    let st = sessions.get_mut(&id).ok_or("unknown session")?;
                    if let Some(f) = st.last_fed.take() {
                        ink.first_token(&f, &s)
                    } else if let Some(pt) = st.pending.take() {
                        let f = ink.prefill(&[pt])?;
                        ink.first_token(&f, &s)
                    } else {
                        return Err("no fed or pending anchor before GEN".into());
                    }
                };

                let mut all_toks: Vec<u32> = Vec::new();
                let mut total_wall_ms = 0.0f64;
                let mut hit_eos = false;
                let mut cur_anchor = anchor;
                let mut final_pending: Option<u32> = None;

                // Optional 5L burst on first `burst_5l` tokens (proven +4/15 on mvcc!), then drop to `loops` (4L)
                let do_burst = burst_5l > 0 && !sheriff && ink.eng.max_passes >= 5 && loops < 5;
                if do_burst {
                    ink.set_loops(5);
                    let bn = burst_5l.min(max_toks);
                    let g1 = ink.generate(cur_anchor, bn, &s, &mut |t| {
                        if t == eos {
                            hit_eos = true;
                            false
                        } else {
                            true
                        }
                    })?;
                    total_wall_ms += g1.wall_ms;
                    all_toks.extend_from_slice(&g1.toks);
                    final_pending = g1.pending;
                    ink.set_loops(loops);
                    if !hit_eos && all_toks.len() < max_toks {
                        if let Some(pt) = final_pending.take() {
                            let f = ink.prefill(&[pt])?;
                            total_wall_ms += f.ms;
                            cur_anchor = ink.first_token(&f, &s);
                        } else if let Some(nx) = g1.next {
                            cur_anchor = nx;
                        }
                    }
                } else {
                    ink.set_loops(loops);
                }

                if !hit_eos && all_toks.len() < max_toks {
                    let rem = max_toks - all_toks.len();
                    let g2 = ink.generate(cur_anchor, rem, &s, &mut |t| {
                        if t == eos {
                            hit_eos = true;
                            false
                        } else {
                            true
                        }
                    })?;
                    total_wall_ms += g2.wall_ms;
                    all_toks.extend_from_slice(&g2.toks);
                    final_pending = g2.pending;
                }

                if let Some(st) = sessions.get_mut(&id) {
                    st.pending = final_pending;
                }
                let text = ink.decode(&all_toks);
                let l17 = ink.l17_counts();
                let tok_s = if total_wall_ms > 0.0 {
                    (all_toks.len() as f64) * 1000.0 / total_wall_ms
                } else {
                    0.0
                };
                Ok(format!(
                    "OK toks={} wall_ms={:.1} tok_s={:.1} fed={} burst5l={} drops={} spikes={} hb_ret={} hb_pro={} wb={} text_b64={}",
                    all_toks.len(),
                    total_wall_ms,
                    tok_s,
                    ink.fed(),
                    do_burst as u8,
                    l17.drops,
                    l17.spikes,
                    l17.hb_ret,
                    l17.hb_pro,
                    l17.whiteboard_swaps,
                    b64_encode(text.as_bytes())
                ))
            }
            "FRESH_TOOL" => {
                let id: usize = kv.get("id").and_then(|s| s.parse().ok()).unwrap_or(home.0);
                ink.switch(SessionId(id))?;
                ink.l17_fresh_tool();
                Ok("OK".to_string())
            }
            "SNAP" => {
                let id: usize = kv.get("id").and_then(|s| s.parse().ok()).unwrap_or(home.0);
                ink.switch(SessionId(id))?;
                let snap = ink.snapshot();
                let pend = sessions.get(&id).and_then(|s| s.pending);
                let sid = next_snap_id;
                next_snap_id += 1;
                let fed = snap.fed();
                snaps.insert(sid, (id, snap, pend));
                Ok(format!("OK snap={} fed={}", sid, fed))
            }
            "RESTORE" => {
                let snap_id: usize = kv.get("snap").and_then(|s| s.parse().ok()).ok_or("missing snap")?;
                let (id, snap, pend) = snaps.get(&snap_id).ok_or("unknown snap")?;
                ink.switch(SessionId(*id))?;
                ink.restore(snap)?;
                if let Some(st) = sessions.get_mut(id) {
                    st.last_fed = None;
                    st.pending = *pend;
                }
                Ok(format!("OK fed={}", ink.fed()))
            }
            _ => Err(format!("unknown op `{op}`")),
        })();

        match resp {
            Ok(s) => {
                let quit = s == "BYE";
                writeln!(stdout, "{s}").unwrap();
                stdout.flush().unwrap();
                if quit {
                    break;
                }
            }
            Err(e) => {
                writeln!(stdout, "ERR {}", e.replace('\n', " ")).unwrap();
                stdout.flush().unwrap();
            }
        }
    }
}
