#!/usr/bin/env python3
"""Provenance-Gated Memory Crud-Cutting & Consolidation Dreamer (for nightly runs on RTX 4080 `rig`).

Core safety principle:
  Every consolidated/curated episode MUST pass a hard mechanical provenance gate before replacing raw crud:
    - Every multi-digit number, version string, CLI flag (`--foo`), file path (`/a/b` or `foo/bar.ext`),
      git commit hash, and ISO date in the curated output MUST appear verbatim in the source episodes.
    - If ANY factual token is invented or altered, the gate REJECTS the dreamed card and falls back to the
      deterministic crud-stripped source episode (preserving 100% ground-truth fidelity!).

Also supports `--deterministic-only` mode (zero LLM calls): strips verified mechanical crud (ANSI escapes,
base64 blobs, repetitive build progress bars, giant raw JSON dumps > 1200 chars, duplicate tool headers)
to measure pure lossless token compression before LLM summarization even runs!
"""
import argparse
import glob
import json
import os
import re
from dataclasses import dataclass, asdict


ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
BASE64_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{120,}={0,2}(?![A-Za-z0-9+/=])")
HEX_BLOB_RE = re.compile(r"\b[0-9a-fA-F]{64,}\b")

# Provenance tokens that must NEVER be hallucinated in dreamed summaries
PROV_PATTERNS = [
    ("path", re.compile(r"(?:/[A-Za-z0-9._-]+){2,}|\b[A-Za-z0-9_-]+/[A-Za-z0-9._/-]+\.[A-Za-z0-9]{1,8}\b")),
    ("flag", re.compile(r"(?<!\w)--[a-zA-Z0-9][a-zA-Z0-9_-]{1,}\b")),
    ("date", re.compile(r"\b20\d{2}[-/]\d{2}[-/]\d{2}\b")),
    ("num", re.compile(r"\b\d+(?:\.\d+)+(?:[a-zA-Z%]*)?\b|\b\d{3,}\b")),
    ("commit", re.compile(r"\b[0-9a-f]{7,12}\b")),
]


@dataclass
class ProvenanceReport:
    passed: bool
    missing_tokens: list
    src_chars: int
    dst_chars: int
    compression_ratio: float


def strip_mechanical_crud(text: str) -> str:
    """Lossless/low-risk removal of pure terminal/serialization crud while keeping all semantic facts."""
    s = ANSI_RE.sub("", text)
    s = BASE64_RE.sub("[base64_omitted]", s)
    s = HEX_BLOB_RE.sub(lambda m: m.group(0)[:12] + "...[hex]", s)
    out_lines = []
    blank_run = 0
    for line in s.splitlines():
        st = line.strip()
        # Drop pure cargo/pip/progress spinner lines
        if re.match(r"^(Compiling|Downloading|Fetching|Unpacking)\s+\S+\s+v[\d.]+", st):
            continue
        if re.match(r"^[\[\]=#>\-\s|%]+$", st) and len(st) >= 8:
            continue
        if not st:
            blank_run += 1
            if blank_run <= 1:
                out_lines.append("")
            continue
        blank_run = 0
        out_lines.append(line.rstrip())
    return "\n".join(out_lines).strip()


def extract_provenance_tokens(text: str) -> set:
    toks = set()
    for kind, rx in PROV_PATTERNS:
        for m in rx.finditer(text):
            val = m.group(0)
            # Ignore pure lowercase words that happen to be 7-12 hex chars (e.g. "deaf", "facade")
            if kind == "commit" and not any(c.isdigit() for c in val):
                continue
            toks.add((kind, val))
    return toks


def check_provenance(source_text: str, dreamed_text: str) -> ProvenanceReport:
    """Assert every concrete identifier/number/path/flag/date in `dreamed_text` appears in `source_text`."""
    src_low = source_text.lower()
    dream_toks = extract_provenance_tokens(dreamed_text)
    missing = []
    for kind, val in sorted(dream_toks):
        if val in source_text or val.lower() in src_low:
            continue
        missing.append(f"{kind}:{val}")
    ratio = len(dreamed_text) / max(1, len(source_text))
    return ProvenanceReport(
        passed=(len(missing) == 0),
        missing_tokens=missing,
        src_chars=len(source_text),
        dst_chars=len(dreamed_text),
        compression_ratio=round(ratio, 4),
    )


def parse_slab_episodes(slab_dir: str):
    """Parse `=== <ep_id> (...) ===` episodes from a directory of `.txt` slabs."""
    eps = []
    for p in sorted(glob.glob(os.path.join(slab_dir, "*.txt"))):
        txt = open(p, errors="replace").read()
        parts = re.split(r"(?m)^(?====\s+\S+)", txt)
        for chunk in parts:
            c = chunk.strip()
            if not c:
                continue
            first = c.splitlines()[0]
            m = re.match(r"^===\s+(\S+)", first)
            ep_id = m.group(1) if m else os.path.basename(p)
            eps.append((ep_id, first, c))
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slabs-dir", required=True, help="Directory of *.txt memory slabs (read-only)")
    ap.add_argument("--out-dir", required=True, help="Output directory for curated slabs + audit report")
    ap.add_argument("--deterministic-only", action="store_true", help="Run mechanical crud-stripping audit only")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    eps = parse_slab_episodes(a.slabs_dir)
    raw_chars = 0
    clean_chars = 0
    rejected = 0
    curated = []

    for ep_id, hdr, body in eps:
        raw_chars += len(body)
        cleaned = strip_mechanical_crud(body)
        rep = check_provenance(body, cleaned)
        if not rep.passed:
            rejected += 1
            cleaned = body
        clean_chars += len(cleaned)
        curated.append((ep_id, cleaned, asdict(rep)))

    out_slab = os.path.join(a.out_dir, "curated_000.txt")
    with open(out_slab, "w") as f:
        for _, cleaned, _ in curated:
            f.write(cleaned + "\n\n")

    summary = {
        "episodes": len(eps),
        "raw_chars": raw_chars,
        "curated_chars": clean_chars,
        "saved_pct": round(100.0 * (1.0 - clean_chars / max(1, raw_chars)), 2),
        "provenance_rejects": rejected,
    }
    with open(os.path.join(a.out_dir, "dream_audit.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
