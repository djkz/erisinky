//! Zero-dependency persistent Semantic Ontology Graph store (anchors, nodes, edges, proofs, searches).
//! Saved atomically as clean escaped line records (`.onto` / `.json`-extension friendly, human-inspectable).

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

#[cfg(unix)]
extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

#[cfg(unix)]
fn pid_is_alive(pid: u32) -> bool {
    if pid == 0 || pid > i32::MAX as u32 {
        return false;
    }
    // SAFETY: POSIX `kill(pid, 0)` performs existence/permission check without sending a signal.
    let rc = unsafe { kill(pid as i32, 0) };
    if rc == 0 {
        return true;
    }
    // EPERM (1) means the process exists but is owned by another user; ESRCH (3) means dead.
    std::io::Error::last_os_error().raw_os_error() == Some(1)
}

#[cfg(not(unix))]
fn pid_is_alive(_pid: u32) -> bool {
    true
}

/// Process-safe advisory lock guard so two models (e.g. Astra + Inkling) can share the exact same
/// `.onto` vault concurrently without losing writes or colliding on temp files.
pub struct VaultLock {
    lock_path: PathBuf,
    owned: bool,
}

impl VaultLock {
    pub fn acquire(state_path: &Path) -> Self {
        let mut lp = state_path.as_os_str().to_os_string();
        lp.push(".lock");
        let lock_path = PathBuf::from(lp);
        if let Some(parent) = lock_path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let my_pid = std::process::id();
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut owned = false;
        loop {
            match OpenOptions::new().write(true).create_new(true).open(&lock_path) {
                Ok(mut f) => {
                    let _ = write!(f, "{my_pid}\n");
                    let _ = f.flush();
                    owned = true;
                    break;
                }
                Err(e) if e.kind() != std::io::ErrorKind::AlreadyExists => break,
                Err(_) => {
                    // Check if the lock owner PID is dead before ever removing a lock file.
                    let owner_pid = fs::read_to_string(&lock_path)
                        .ok()
                        .and_then(|s| s.trim().parse::<u32>().ok());
                    if let Some(pid) = owner_pid {
                        if !pid_is_alive(pid) {
                            let _ = fs::remove_file(&lock_path);
                            continue;
                        }
                    } else if let Ok(meta) = fs::metadata(&lock_path) {
                        // Legacy/empty lock file: only break if clearly stale (> 30s).
                        if let Ok(mtime) = meta.modified() {
                            if SystemTime::now().duration_since(mtime).unwrap_or_default() > Duration::from_secs(30) {
                                let _ = fs::remove_file(&lock_path);
                                continue;
                            }
                        }
                    }
                    if Instant::now() >= deadline {
                        // Timed out waiting on a live lock holder — proceed without stealing or unlinking their lock.
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        }
        Self { lock_path, owned }
    }
}

impl Drop for VaultLock {
    fn drop(&mut self) {
        if self.owned {
            let _ = fs::remove_file(&self.lock_path);
        }
    }
}

#[derive(Clone, Debug)]
pub struct Anchor {
    pub id: String,
    pub raw_date: String,
    pub iso_date: String,
    pub path: String,
}

#[derive(Clone, Debug)]
pub struct Node {
    pub id: String,
    pub kind: String,
    pub value: String,
    pub anchor: String,
    pub date: String,
    pub status: String, // VERIFIED | CONFLICT | UNVERIFIED | PROVED | DISPROVED | STALE | STALE_PROOF
    pub proof: String,
    pub hash: String,   // 12-hex FNV-1a content fingerprint of anchored line/span for drift detection
}

#[derive(Clone, Debug)]
pub struct Edge {
    pub src: String,
    pub rel: String,
    pub dst: String,
    pub anchor: String,
    pub note: String,
}

#[derive(Clone, Debug)]
pub struct SearchLog {
    pub query: String,
    pub hits: usize,
}

#[derive(Default, Debug)]
pub struct OntologyGraph {
    pub anchors: BTreeMap<String, Anchor>,
    pub nodes: BTreeMap<String, Node>,
    pub edges: Vec<Edge>,
    pub searches: Vec<SearchLog>,
    pub meta: BTreeMap<String, String>,
}

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('\t', "\\t")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

fn unesc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(x) => {
                    out.push('\\');
                    out.push(x);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

impl OntologyGraph {
    pub fn load(path: &Path) -> Self {
        let mut g = Self::default();
        let Ok(txt) = fs::read_to_string(path) else {
            return g;
        };
        for line in txt.lines() {
            let parts: Vec<&str> = line.split('\t').collect();
            match parts.first().copied() {
                Some("A") if parts.len() >= 5 => {
                    let a = Anchor {
                        id: unesc(parts[1]),
                        raw_date: unesc(parts[2]),
                        iso_date: unesc(parts[3]),
                        path: unesc(parts[4]),
                    };
                    g.anchors.insert(a.id.clone(), a);
                }
                Some("N") if parts.len() >= 8 => {
                    let n = Node {
                        id: unesc(parts[1]),
                        kind: unesc(parts[2]),
                        value: unesc(parts[3]),
                        anchor: unesc(parts[4]),
                        date: unesc(parts[5]),
                        status: unesc(parts[6]),
                        proof: unesc(parts[7]),
                        hash: if parts.len() >= 9 { unesc(parts[8]) } else { String::new() },
                    };
                    g.nodes.insert(n.id.clone(), n);
                }
                Some("E") if parts.len() >= 6 => {
                    g.edges.push(Edge {
                        src: unesc(parts[1]),
                        rel: unesc(parts[2]),
                        dst: unesc(parts[3]),
                        anchor: unesc(parts[4]),
                        note: unesc(parts[5]),
                    });
                }
                Some("S") if parts.len() >= 3 => {
                    g.searches.push(SearchLog {
                        query: unesc(parts[1]),
                        hits: parts[2].parse().unwrap_or(0),
                    });
                }
                Some("M") if parts.len() >= 3 => {
                    g.meta.insert(unesc(parts[1]), unesc(parts[2]));
                }
                _ => {}
            }
        }
        g
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut out = String::new();
        for a in self.anchors.values() {
            out.push_str(&format!(
                "A\t{}\t{}\t{}\t{}\n",
                esc(&a.id),
                esc(&a.raw_date),
                esc(&a.iso_date),
                esc(&a.path)
            ));
        }
        for n in self.nodes.values() {
            out.push_str(&format!(
                "N\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                esc(&n.id),
                esc(&n.kind),
                esc(&n.value),
                esc(&n.anchor),
                esc(&n.date),
                esc(&n.status),
                esc(&n.proof),
                esc(&n.hash)
            ));
        }
        for e in &self.edges {
            out.push_str(&format!(
                "E\t{}\t{}\t{}\t{}\t{}\n",
                esc(&e.src),
                esc(&e.rel),
                esc(&e.dst),
                esc(&e.anchor),
                esc(&e.note)
            ));
        }
        for s in &self.searches {
            out.push_str(&format!("S\t{}\t{}\n", esc(&s.query), s.hits));
        }
        for (k, v) in &self.meta {
            out.push_str(&format!("M\t{}\t{}\n", esc(k), esc(v)));
        }
        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(format!(".{}.tmp", std::process::id()));
        let tmp = PathBuf::from(tmp_os);
        fs::write(&tmp, out).map_err(|e| format!("write tmp: {e}"))?;
        fs::rename(&tmp, path).map_err(|e| format!("rename state: {e}"))
    }
}
