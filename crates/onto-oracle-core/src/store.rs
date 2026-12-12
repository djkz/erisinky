//! Zero-dependency persistent Semantic Ontology Graph store (anchors, nodes, edges, proofs, searches).
//! Saved atomically as clean escaped line records (`.onto` / `.json`-extension friendly, human-inspectable).

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[cfg(unix)]
mod os_lock {
    use std::fs::File;
    use std::os::unix::io::AsRawFd;

    // Identical across macOS (BSD) and Linux (glibc/musl) <sys/file.h>.
    const LOCK_EX: i32 = 2;
    const LOCK_NB: i32 = 4;
    const LOCK_UN: i32 = 8;

    extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }

    pub fn try_lock_exclusive(f: &File) -> Result<bool, std::io::Error> {
        // SAFETY: `f.as_raw_fd()` is a live open file descriptor owned by `f`.
        let rc = unsafe { flock(f.as_raw_fd(), LOCK_EX | LOCK_NB) };
        if rc == 0 {
            return Ok(true);
        }
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::WouldBlock {
            return Ok(false);
        }
        Err(err)
    }

    pub fn unlock(f: &File) {
        // SAFETY: `f.as_raw_fd()` is a live open file descriptor owned by `f`.
        let _ = unsafe { flock(f.as_raw_fd(), LOCK_UN) };
    }
}

/// Fail-closed OS advisory lock guard on a stable sidecar `.lock` inode (P0-09).
/// Kernel automatically releases the flock on process exit/crash, eliminating PID-reuse and unlink races.
pub struct VaultLock {
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    _lock_path: PathBuf,
}

impl VaultLock {
    pub fn acquire(state_path: &Path) -> Result<Self, String> {
        Self::acquire_with_timeout(state_path, Duration::from_secs(60))
    }

    pub fn acquire_with_timeout(state_path: &Path, timeout: Duration) -> Result<Self, String> {
        let mut lp = state_path.as_os_str().to_os_string();
        lp.push(".lock");
        let lock_path = PathBuf::from(lp);
        if let Some(parent) = lock_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("create lock parent {}: {e}", parent.display()))?;
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            let mut file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .mode(0o600)
                .open(&lock_path)
                .map_err(|e| format!("open vault lock {}: {e}", lock_path.display()))?;
            let deadline = Instant::now() + timeout;
            loop {
                match os_lock::try_lock_exclusive(&file) {
                    Ok(true) => {
                        let _ = file.set_len(0);
                        let _ = write!(file, "{}\n", std::process::id());
                        let _ = file.flush();
                        return Ok(Self { file });
                    }
                    Ok(false) => {
                        if Instant::now() >= deadline {
                            return Err(format!(
                                "vault lock busy (timed out after {}ms): {}",
                                timeout.as_millis(),
                                lock_path.display()
                            ));
                        }
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(e) => {
                        return Err(format!("flock vault lock {}: {e}", lock_path.display()));
                    }
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = timeout;
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
                .map_err(|e| format!("create vault lock {}: {e}", lock_path.display()))?;
            let _ = write!(f, "{}\n", std::process::id());
            Ok(Self { _lock_path: lock_path })
        }
    }
}

impl Drop for VaultLock {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            os_lock::unlock(&self.file);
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
    /// True ONLY for indexer/toolchain-extracted code edges (`calls`, `imports`, `async_boundary`),
    /// never for user/planner DSL edges (`note` / `edge`).
    pub raw_code: bool,
}

#[derive(Clone, Debug)]
pub struct SearchLog {
    pub query: String,
    pub hits: usize,
}

#[derive(Clone, Default, Debug)]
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
    /// Fail-closed vault loader (P0-10): genuine `NotFound` returns an empty graph; any I/O failure or malformed
    /// record returns an explicit `Err` with line number so partial/corrupted state is never silently overwritten.
    pub fn load_strict(path: &Path) -> Result<Self, String> {
        let txt = match fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(format!("read vault {}: {e}", path.display())),
        };
        Self::parse(path, &txt)
    }

    fn checked_body<'a>(path: &Path, txt: &'a str) -> Result<&'a str, String> {
        let malformed = |reason: &str| format!("malformed vault {}: {reason}", path.display());
        if txt.trim().is_empty() {
            return Err(malformed("empty file"));
        }
        // A checksum detects truncation and accidental edits, never authenticates a writer.
        // Unversioned vaults remain readable, with the same strict record and trust checks.
        let txt = if let Some(rest) = txt.strip_prefix("V1\t") {
            let (sum, body) = rest.split_once('\n').ok_or_else(|| malformed("missing checksum"))?;
            if !body.ends_with('\n') && !body.is_empty() || sum != crate::engine::fingerprint(body) {
                return Err(malformed("checksum mismatch"));
            }
            body
        } else {
            txt
        };
        Ok(txt)
    }

    /// A long-lived mounted Oracle may still have a good in-memory copy after disk damage.
    /// Recheck the current file under the writer lock before replacing it. A V1 body needs
    /// just a checksum pass. Legacy records have no checksum, so validate them individually.
    pub(crate) fn check_before_replace(path: &Path) -> Result<(), String> {
        match fs::read_to_string(path) {
            Ok(txt) if txt.starts_with("V1\t") => Self::checked_body(path, &txt).map(|_| ()),
            Ok(txt) => Self::parse(path, &txt).map(|_| ()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(format!("inspect vault {}: {e}", path.display())),
        }
    }

    pub(crate) fn parse(path: &Path, txt: &str) -> Result<Self, String> {
        let mut g = Self::default();
        let malformed = |reason: &str| format!("malformed vault {}: {reason}", path.display());
        let txt = Self::checked_body(path, txt)?;
        for (idx, line) in txt.lines().enumerate() {
            let line_no = idx + 1;
            if line.trim().is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            let bad = |why: &str| malformed(&format!("line {line_no}: {why}"));
            match parts.first().copied() {
                Some("A") if parts.len() == 5 => {
                    let a = Anchor {
                        id: unesc(parts[1]),
                        raw_date: unesc(parts[2]),
                        iso_date: unesc(parts[3]),
                        path: unesc(parts[4]),
                    };
                    if g.anchors.insert(a.id.clone(), a).is_some() {
                        return Err(bad("duplicate anchor"));
                    }
                }
                Some("N") if matches!(parts.len(), 8 | 9) => {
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
                    // No certificate importer/replay exists. Only the trusted in-process
                    // caller can supply certified nodes. A serialized label proves nothing.
                    if n.status == "CERTIFIED" {
                        return Err(bad("untrusted CERTIFIED status"));
                    }
                    if n.status == "ANCHORED_LINE" && (n.hash.is_empty() || n.anchor.is_empty()) {
                        return Err(bad("line anchor missing fingerprint or location"));
                    }
                    if g.nodes.insert(n.id.clone(), n).is_some() {
                        return Err(bad("duplicate node"));
                    }
                }
                Some("E") if matches!(parts.len(), 6 | 7) => {
                    let src = unesc(parts[1]);
                    let rel = unesc(parts[2]);
                    let dst = unesc(parts[3]);
                    let raw_code = match parts.get(6).copied() {
                        Some("1") => true,
                        Some("0") => false,
                        Some(_) => return Err(bad("invalid edge origin")),
                        None => {
                            matches!(rel.as_str(), "calls" | "imports" | "async_boundary")
                                && (src.starts_with("sym:") || src.starts_with("file:"))
                        }
                    };
                    g.edges.push(Edge {
                        src,
                        rel,
                        dst,
                        anchor: unesc(parts[4]),
                        note: unesc(parts[5]),
                        raw_code,
                    });
                }
                Some("S") if parts.len() == 3 => {
                    let hits = parts[2].parse::<usize>().map_err(|_| {
                        format!("malformed vault {} line {}: invalid search hit count '{}'", path.display(), line_no, parts[2])
                    })?;
                    g.searches.push(SearchLog {
                        query: unesc(parts[1]),
                        hits,
                    });
                }
                Some("M") if parts.len() == 3 => {
                    if parts[1] == "workspace_revision" && parts[2].parse::<u64>().is_err() {
                        return Err(bad("invalid revision"));
                    }
                    if g.meta.insert(unesc(parts[1]), unesc(parts[2])).is_some() {
                        return Err(bad("duplicate metadata"));
                    }
                }
                other => {
                    return Err(format!(
                        "malformed vault {} line {}: unexpected record {:?} ({} fields)",
                        path.display(),
                        line_no,
                        other.unwrap_or(""),
                        parts.len()
                    ));
                }
            }
        }
        Ok(g)
    }

    /// Atomic save via exclusive unique sibling temp file (`create_new(true)` + `0o600` + `sync_all` + `rename`, P0-13).
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("create state parent: {e}"))?;
            }
        }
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
            if n.status == "CERTIFIED" {
                return Err("cannot persist CERTIFIED without replayable evidence".into());
            }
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
                "E\t{}\t{}\t{}\t{}\t{}\t{}\n",
                esc(&e.src),
                esc(&e.rel),
                esc(&e.dst),
                esc(&e.anchor),
                esc(&e.note),
                if e.raw_code { "1" } else { "0" }
            ));
        }
        for s in &self.searches {
            out.push_str(&format!("S\t{}\t{}\n", esc(&s.query), s.hits));
        }
        for (k, v) in &self.meta {
            out.push_str(&format!("M\t{}\t{}\n", esc(k), esc(v)));
        }
        let header = format!("V1\t{}\n", crate::engine::fingerprint(&out));
        let pid = std::process::id();
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(format!(".tmp.{pid}.{seq}.{nanos}"));
        let tmp = PathBuf::from(tmp_os);
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp).map_err(|e| format!("create tmp {}: {e}", tmp.display()))?;
        if let Err(e) = f.write_all(header.as_bytes()).and_then(|_| f.write_all(out.as_bytes())).and_then(|_| f.sync_all()) {
            let _ = fs::remove_file(&tmp);
            return Err(format!("write/sync tmp {}: {e}", tmp.display()));
        }
        drop(f);
        if let Err(e) = fs::rename(&tmp, path) {
            let _ = fs::remove_file(&tmp);
            return Err(format!("rename state {}: {e}", path.display()));
        }
        Ok(())
    }
}
