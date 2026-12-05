#!/usr/bin/env python3
"""Direct Engram-Triggered `.ikv` Memory Recall Engine (Zero-Agent KV-Vein Injection).

Replaces multi-turn "research sub-agent" memory recall with our verified architecture:
  1. Pre-L0 O(1) IDF-filtered 2,3-gram Engram inverted index over ALL verbatim pages &
     Neocortex crystals in `memory_lab/data/memory.db` (<150ms build, <2 MiB RAM, <0.1ms lookup).
  2. Optional 5ms Postgres pgvector (:5499) semantic channel for paraphrased/conceptual queries.
  3. Qwen4-inspired `signed_sqrt` cross-channel fusion + normalized Sink Admission Gate
     (rejects lexical hash collisions before KV injection).
  4. Injects top-K verbatim micro-pages directly into NoPE KV (`<<< KV_MOUNT memory:... >>>`)
     with our dynamic `5L` post-KV-insert integration burst -> `4L` (`inkling varloop-bench`,
     ZERO agent turns, ZERO tool calls!).

Usage:
  # Single direct memory query
  python3 direct_engram_memory.py --query "What were our exact CalibSub8x8 results vs Quest_512B?"

  # Head-to-head benchmark vs legacy agentic `memory_recall_cli.py`
  python3 direct_engram_memory.py --benchmark --out runs/sheriff_4l_v2/direct_memory_bench.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop")
INKLING_BIN = REPO_ROOT / "target/release/inkling"
DEFAULT_DB = Path("/Users/tima/erisinky/memory_lab/data/memory.db")
DEFAULT_MODEL = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf"
DEFAULT_DSPARK = "/Users/tima/erisinky/models/varloop-mtp.safetensors"
VENV_PY = "/Users/tima/erisinky/tinker-first-session/.venv/bin/python"
PG_SYNC_SCRIPT = "/Users/tima/erisinky/memory_lab/pg_memory_sync.py"
LEGACY_RECALL_CLI = "/Users/tima/erisinky/memory_lab/memory_recall_cli.py"

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "when", "what",
    "were", "how", "why", "did", "does", "are", "was", "have", "has", "had",
    "not", "but", "our", "you", "your", "can", "will", "about", "there", "their",
    "then", "than", "just", "also", "been", "they", "them", "some", "more", "most",
    "only", "still", "very", "like", "make", "made", "used", "using", "into",
}

TOK_RE = re.compile(r"[a-z0-9_./:-]{2,}")


def tokenize(text: str) -> list[str]:
    return [t for t in TOK_RE.findall(text.lower()) if t not in STOPWORDS]


def signed_sqrt(x: float) -> float:
    return math.copysign(math.sqrt(abs(x) + 1e-9), x)


def splitmix64_ngram(a: str, b: str, c: str = "") -> int:
    ha = hash(a) & 0xFFFFFFFFFFFFFFFF
    hb = hash(b) & 0xFFFFFFFFFFFFFFFF
    hc = hash(c) & 0xFFFFFFFFFFFFFFFF if c else 0
    h = (ha * 0x9E3779B97F4A7C15 + hb * 0xBF58476D1CE4E5B9 + hc * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    return (h ^ (h >> 27)) & 0xFFFFFFFFFFFFFFFF


class DirectEngramMemoryIndex:
    """Pre-L0 O(1) IDF-filtered 1,2,3-gram Engram Index + pgvector semantic fusion + Sink Gate."""

    def __init__(self, db_path: Path = DEFAULT_DB, chunk_words: int = 240, max_df_frac: float = 0.08):
        self.db_path = db_path
        self.chunk_words = chunk_words
        self.max_df_frac = max_df_frac
        self.chunks: list[dict[str, Any]] = []
        self.page_to_chunks: dict[str, list[int]] = defaultdict(list)
        self.page_to_ikv: dict[str, str] = {}
        self.ikv_tokens: dict[str, int] = {}
        self.ngram_table: dict[int, list[int]] = {}
        self.idf_uni: dict[str, float] = {}
        self.uni_table: dict[str, list[int]] = {}
        self.build_stats: dict[str, Any] = {}

    def build(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row

        # 1. Load verified dream crystals (high-density distilled facts)
        for row in conn.execute(
            "SELECT crystal_id, title, l1_synopsis, distilled_text, status FROM dream_crystals "
            "WHERE coalesce(status, 'active') != 'superseded'"
        ):
            body = (row["distilled_text"] or row["l1_synopsis"] or "").strip()
            if not body:
                continue
            cid = row["crystal_id"]
            idx = len(self.chunks)
            self.chunks.append({
                "chunk_id": f"{cid}#0",
                "page_id": cid,
                "kind": "crystal",
                "title": row["title"] or cid,
                "ts": "",
                "text": f"[{cid} | CRYSTAL | {row['title'] or ''}]\n{body[:2400]}",
            })
            self.page_to_chunks[cid].append(idx)

        # 2. Load ALL verbatim pages (l3_dialog + l2_summary, chunked into ~240w verbatim micro-pages)
        for row in conn.execute(
            "SELECT page_id, title, start_ts, l2_summary, l3_dialog, l3_full FROM pages ORDER BY rowid ASC"
        ):
            pid = row["page_id"]
            title = (row["title"] or "").strip()
            ts = (row["start_ts"] or "")[:19]
            l2 = (row["l2_summary"] or "").strip()
            if l2:
                idx = len(self.chunks)
                self.chunks.append({
                    "chunk_id": f"{pid}#sum",
                    "page_id": pid,
                    "kind": "summary",
                    "title": title,
                    "ts": ts,
                    "text": f"[{pid}#sum | {ts} | {title[:70]}]\n{l2[:2200]}",
                })
                self.page_to_chunks[pid].append(idx)
            raw = (row["l3_dialog"] or row["l3_full"] or "").strip()
            if not raw:
                continue
            words = raw.split()
            step = max(120, self.chunk_words - 40)
            for ci, off in enumerate(range(0, max(1, len(words)), step)):
                seg = " ".join(words[off : off + self.chunk_words])
                if not seg.strip():
                    continue
                idx = len(self.chunks)
                hdr = f"[{pid}#{ci} | {ts} | {title[:70]}]"
                self.chunks.append({
                    "chunk_id": f"{pid}#{ci}",
                    "page_id": pid,
                    "kind": "episode",
                    "title": title,
                    "ts": ts,
                    "text": f"{hdr}\n{seg}",
                })
                self.page_to_chunks[pid].append(idx)
                if ci >= 20:
                    break
        # 2b. Map every page_id / crystal_id -> existing precomputed .ikv cartridge on disk!
        for row in conn.execute("SELECT page_id, ikv_path FROM pages WHERE ikv_path IS NOT NULL AND ikv_path != ''"):
            if Path(row["ikv_path"]).exists():
                self.page_to_ikv[row["page_id"]] = row["ikv_path"]
        for row in conn.execute("SELECT ikv_path, n_tokens, meta_json FROM kv_artifacts ORDER BY rowid ASC"):
            p = row["ikv_path"]
            if not p or not Path(p).exists():
                continue
            self.ikv_tokens[p] = int(row["n_tokens"] or 0)
            try:
                meta = json.loads(row["meta_json"] or "{}")
            except Exception:
                meta = {}
            for pid in (meta.get("page_ids") or meta.get("pages") or []):
                self.page_to_ikv[pid] = p
        crys_dir = self.db_path.parent.parent / "ikv_store/slabs/crystals"
        if crys_dir.exists():
            for cf in crys_dir.glob("*.ikv"):
                self.page_to_ikv[cf.stem] = str(cf)
        conn.close()

        # 3. Build O(1) IDF-filtered 2,3-gram Engram table + rare-identifier 1-gram table
        n_chunks = len(self.chunks)
        postings_ng: dict[int, set[int]] = defaultdict(set)
        postings_uni: dict[str, set[int]] = defaultdict(set)
        for cid_idx, ch in enumerate(self.chunks):
            toks = tokenize(ch["text"])
            seen_u = set(toks)
            for u in seen_u:
                postings_uni[u].add(cid_idx)
            for i in range(len(toks) - 1):
                a, b = toks[i], toks[i + 1]
                postings_ng[splitmix64_ngram(a, b)].add(cid_idx)
                if i + 2 < len(toks):
                    postings_ng[splitmix64_ngram(a, b, toks[i + 2])].add(cid_idx)

        max_df_ng = max(4, int(n_chunks * self.max_df_frac))
        for k, ps in postings_ng.items():
            if len(ps) <= max_df_ng:
                self.ngram_table[k] = sorted(ps)

        max_df_uni = max(16, int(n_chunks * 0.40))
        for u, ps in postings_uni.items():
            df = len(ps)
            if df <= max_df_uni:
                self.uni_table[u] = sorted(ps)
                self.idf_uni[u] = math.log((n_chunks + 1.0) / (df + 1.0)) + 1.0

        build_ms = (time.perf_counter() - t0) * 1e3
        est_mb = (
            len(self.ngram_table) * 20
            + sum(len(v) * 4 for v in self.ngram_table.values())
            + len(self.uni_table) * 24
            + sum(len(v) * 4 for v in self.uni_table.values())
        ) / (1024 * 1024)
        self.build_stats = {
            "n_chunks": n_chunks,
            "n_pages": len(self.page_to_chunks),
            "n_ngram_keys": len(self.ngram_table),
            "n_uni_keys": len(self.uni_table),
            "build_ms": round(build_ms, 1),
            "est_index_ram_mb": round(est_mb, 2),
        }
        return self.build_stats

    def _pgvector_search(self, query: str, top_k: int = 8) -> dict[str, float]:
        """Optional ~5ms semantic search via local Postgres pgvector (:5499)."""
        try:
            proc = subprocess.run(
                [VENV_PY, PG_SYNC_SCRIPT, "--query", query, "--top-k", str(top_k)],
                capture_output=True, text=True, timeout=8,
            )
            if proc.returncode != 0:
                return {}
            out: dict[str, float] = {}
            for ln in proc.stdout.splitlines():
                # Matches lines like: `1. [cos=0.612] ep_298 ...` or `dream_10_...`
                m = re.search(r"cos=([0-9.]+)\D+([a-zA-Z0-9_-]+)", ln)
                if m:
                    cos = float(m.group(1))
                    pid = m.group(2).strip()
                    if pid in self.page_to_chunks:
                        out[pid] = max(out.get(pid, 0.0), cos)
            return out
        except Exception:
            return {}

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        use_pgvector: bool = True,
        sink_margin: float = 0.20,
    ) -> dict[str, Any]:
        """O(1) Pre-L0 Engram 2,3-gram + rare-ID lookup fused with pgvector via signed_sqrt + Sink Gate."""
        t0 = time.perf_counter()
        qtoks = tokenize(query)

        # Channel 1: O(1) 2,3-gram Engram hash hits (exact phrases, identifiers, pairs)
        ng_votes: dict[int, float] = defaultdict(float)
        for i in range(len(qtoks) - 1):
            a, b = qtoks[i], qtoks[i + 1]
            h2 = splitmix64_ngram(a, b)
            hits2 = self.ngram_table.get(h2)
            if hits2:
                w = 2.0 / math.sqrt(len(hits2))
                for cidx in hits2:
                    ng_votes[cidx] += w
            if i + 2 < len(qtoks):
                h3 = splitmix64_ngram(a, b, qtoks[i + 2])
                hits3 = self.ngram_table.get(h3)
                if hits3:
                    w3 = 3.5 / math.sqrt(len(hits3))
                    for cidx in hits3:
                        ng_votes[cidx] += w3

        # Channel 2: Rare-identifier IDF unigrams (catches exact numbers/symbols like `CalibSub8x8`, `193/194`, `ofetch`)
        uni_votes: dict[int, float] = defaultdict(float)
        for u in set(qtoks):
            hits = self.uni_table.get(u)
            if hits:
                idf = self.idf_uni[u]
                # Boost technical identifiers containing digits, underscores, dots, slashes, hyphens
                tech_mult = 1.6 if re.search(r"[0-9_./-]", u) else 1.0
                w = (idf * tech_mult) / math.sqrt(len(hits) + 1.0)
                for cidx in hits:
                    uni_votes[cidx] += w

        engram_ms = (time.perf_counter() - t0) * 1e3

        # Channel 3: Optional semantic pgvector (:5499)
        t_pg = time.perf_counter()
        pg_scores = self._pgvector_search(query, top_k=8) if use_pgvector else {}
        pg_ms = (time.perf_counter() - t_pg) * 1e3

        # Qwen4-inspired `signed_sqrt` cross-channel fusion + Sink Admission Gate
        cand_ids = set(ng_votes.keys()) | set(uni_votes.keys())
        for pid, cos in pg_scores.items():
            for cidx in self.page_to_chunks.get(pid, [])[:2]:
                cand_ids.add(cidx)

        scored: list[tuple[float, int, dict[str, float]]] = []
        for cidx in cand_ids:
            ch = self.chunks[cidx]
            s_ng = signed_sqrt(ng_votes.get(cidx, 0.0))
            s_uni = signed_sqrt(uni_votes.get(cidx, 0.0))
            s_pg = 2.2 * signed_sqrt(pg_scores.get(ch["page_id"], 0.0))
            # Mild diversity/crystal bonus
            bonus = 0.25 if ch["kind"] == "crystal" else 0.0
            total = 1.35 * s_ng + 1.0 * s_uni + s_pg + bonus
            scored.append((total, cidx, {"ng": round(s_ng, 3), "uni": round(s_uni, 3), "pg": round(s_pg, 3)}))

        scored.sort(key=lambda x: -x[0])
        if not scored:
            return {"hits": [], "engram_ms": round(engram_ms, 3), "pg_ms": round(pg_ms, 2), "rejected": 0}

        # Sink admission gate: drop low-margin lexical hash collisions below `sink_margin * top_score`
        top_score = scored[0][0]
        admitted: list[dict[str, Any]] = []
        seen_pages: dict[str, int] = defaultdict(int)
        rejected = 0
        for sc, cidx, comps in scored:
            if sc < top_score * sink_margin:
                rejected += 1
                continue
            ch = self.chunks[cidx]
            # At most 2 micro-pages per parent episode so we cover multi-hop sources cleanly
            if seen_pages[ch["page_id"]] >= 2:
                continue
            seen_pages[ch["page_id"]] += 1
            admitted.append({
                "score": round(sc, 3),
                "chunk_id": ch["chunk_id"],
                "page_id": ch["page_id"],
                "kind": ch["kind"],
                "title": ch["title"],
                "ts": ch["ts"],
                "components": comps,
                "text": ch["text"],
            })
            if len(admitted) >= top_k:
                break

        return {
            "hits": admitted,
            "engram_ms": round(engram_ms, 3),
            "pg_ms": round(pg_ms, 2),
            "total_retrieve_ms": round(engram_ms + pg_ms, 2),
            "rejected": rejected,
        }


def build_direct_prompt(query: str, hits: list[dict[str, Any]]) -> str:
    mounted_blocks = []
    for h in hits:
        mounted_blocks.append(f"<<< KV_MOUNT memory:{h['chunk_id']} >>>\n{h['text']}\n<<< END_KV_MOUNT >>>")
    context_blob = "\n\n".join(mounted_blocks)
    return (
        "You have verbatim memory excerpts mounted directly into your KV context below via Engram-Triggered .ikv lookup.\n"
        "Answer the user's question accurately, concisely, and strictly grounded in the mounted excerpts (cite exact numbers, file names, and episode IDs where shown). "
        "Do NOT invent facts not present in the mounted memory.\n\n"
        f"{context_blob}\n\n"
        f"QUESTION: {query}"
    )


def run_direct_kv_vein_batch(
    items: list[tuple[str, str, list[dict[str, Any]]]],
    *,
    policy: str = "4L+ws5p+dspark+loopcd:0.25+fast_emit",
    effort: str = "0.15",
    temp: float = 0.0,
    max_new: int = 512,
    use_5l: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run 1+ direct KV-vein memory queries in a single `inkling` process (zero per-query reload overhead)."""
    if use_5l:
        policy = policy.replace("4L+", "5L+", 1) if policy.startswith("4L+") else policy
    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as tf:
        for qid, qtxt, hits in items:
            p_esc = build_direct_prompt(qtxt, hits).replace("\t", " ").replace("\r", "").replace("\n", "\\n")
            tf.write(f"{qid}\t{p_esc}\n")
        pf = tf.name
    try:
        t0 = time.perf_counter()
        cmd = [
            str(INKLING_BIN),
            "varloop-bench",
            "--model", DEFAULT_MODEL,
            "--dspark", DEFAULT_DSPARK,
            "--eris", "none",
            "--ziz", "none",
            "--prompts", pf,
            "--policy", policy,
            "--effort", effort,
            "--ctx", "32768",
            "-n", str(max_new),
            "--temp", str(temp),
            "--seed", "42",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        total_wall = time.perf_counter() - t0
        out: dict[str, dict[str, Any]] = {}
        for ln in proc.stdout.splitlines():
            ln = ln.strip()
            if ln.startswith("{") and ln.endswith("}"):
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                qid = rec.get("id", "")
                raw_txt = rec.get("text", "")
                ans = raw_txt.rsplit("<|content_text|>", 1)[-1] if "<|content_text|>" in raw_txt else raw_txt
                ans = ans.split("<|end_message|>")[0].replace("<|content_model_end_sampling|>", "").strip()
                gen_ms = float(rec.get("gen_ms", 0.0))
                pf_ms = float(rec.get("prefill_ms", 0.0))
                q_wall = (gen_ms + pf_ms) / 1000.0 if (gen_ms + pf_ms) > 0 else total_wall / max(1, len(items))
                out[qid] = {
                    "answer": ans,
                    "wall_s": round(q_wall, 2),
                    "gen_toks": int(rec.get("gen_toks", 0)),
                    "prefill_ms": round(pf_ms, 1),
                    "tok_per_s": round(float(rec.get("tok_per_s", 0.0)), 1),
                    "avg_loops": round(float(rec.get("avg_loops", 0.0)), 2),
                    "rc": proc.returncode,
                }
        return out
    finally:
        try:
            os.unlink(pf)
        except OSError:
            pass


def run_direct_kv_vein_answer(
    query: str,
    hits: list[dict[str, Any]],
    *,
    policy: str = "4L+ws5p+dspark+loopcd:0.25+fast_emit",
    effort: str = "0.15",
    temp: float = 0.0,
    max_new: int = 512,
    use_5l: bool = False,
) -> dict[str, Any]:
    res = run_direct_kv_vein_batch(
        [("mem_direct", query, hits)], policy=policy, effort=effort, temp=temp, max_new=max_new, use_5l=use_5l
    )
    return res.get("mem_direct", {"answer": "", "wall_s": 0.0, "gen_toks": 0, "prefill_ms": 0.0, "tok_per_s": 0.0, "avg_loops": 0.0, "rc": -1})


def run_daemon_precomputed_ikv_query(
    query: str,
    hits: list[dict[str, Any]],
    page_to_ikv: dict[str, str],
    ikv_tokens: dict[str, int],
    *,
    effort: float = 0.0,
    max_new: int = 400,
    max_ikv_tokens: int = 50000,
) -> dict[str, Any]:
    """Zero-prefill, zero-agent direct memory query: paste existing precomputed .ikv cartridges on :8787 POST /query!"""
    import urllib.request

    selected_ikvs: list[str] = []
    used_toks = 0
    for h in hits:
        p = page_to_ikv.get(h["page_id"])
        if not p or p in selected_ikvs:
            continue
        nt = ikv_tokens.get(p, 8000)
        if selected_ikvs and used_toks + nt > max_ikv_tokens:
            continue
        selected_ikvs.append(p)
        used_toks += nt
        if len(selected_ikvs) >= 2:
            break

    if not selected_ikvs:
        return {"answer": "", "wall_s": 0.0, "mount_ms": 0.0, "mounted_tokens": 0, "ikvs": [], "rc": -1}

    sys_msg = (
        "You are a precise engineering memory assistant with verbatim precomputed KV memory mounted directly in context. "
        "Answer accurately and concisely using exact numbers, file names, and episode IDs from the mounted memory. "
        "Never fabricate facts not present in the mounted memory."
    )
    payload = {
        "ikv": selected_ikvs,
        "system": sys_msg,
        "question": query,
        "effort": effort,
        "max_new": max_new,
        "temp": 0.0,
        "seam": 0,
        "adapter": "memory",
        "restore_adapter": True,
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        "http://127.0.0.1:8787/query",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = time.perf_counter() - t0
    ans = (data.get("answer") or data.get("thinking") or "").split("<|end_message|>")[0].strip()
    return {
        "answer": ans,
        "wall_s": round(wall_s, 2),
        "mount_ms": round(float(data.get("mount_ms", data.get("ikv_ms", 0.0))), 1),
        "ttft_ms": round(float(data.get("ttft_ms", 0.0)), 1),
        "mounted_tokens": int(data.get("mounted_tokens", used_toks)),
        "ikvs": [Path(p).name for p in selected_ikvs],
        "rc": 0,
    }


def run_legacy_agentic_recall(query: str) -> dict[str, Any]:
    """Run legacy multi-turn memory_recall_cli.py (:8787 memory_rl_v2_final research agent)."""
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [VENV_PY, LEGACY_RECALL_CLI, "--fresh", "--session", f"bench-{int(time.time()*1000)%100000}", "--query", query],
            capture_output=True, text=True, timeout=180,
        )
        wall_s = time.perf_counter() - t0
        return {
            "answer": proc.stdout.strip(),
            "wall_s": round(wall_s, 2),
            "rc": proc.returncode,
            "stderr_tail": proc.stderr.strip()[-200:],
        }
    except Exception as e:
        return {"answer": f"ERROR: {e}", "wall_s": round(time.perf_counter() - t0, 2), "rc": -1}


# 8 Real, Ground-Truth Verifiable Cross-Session Questions spanning our live `memory.db`!
BENCH_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "q1_calibsub8x8",
        "query": "What were our exact CalibSub8x8_274B vs Quest_512B KL and mass@32 numbers on the 93.6K unseen .ikv tokens?",
        "expected_terms": ["1.522", "86.0", "3.328"],
        "expected_any": ["calibsub8x8", "quest", "274"],
    },
    {
        "id": "q2_sheriff_s032",
        "query": "What exact local 4L held-out validation reward R, review accuracy, and greenFP did varloop_sheriff_4l_s032.ilora achieve?",
        "expected_terms": ["1.323", "95.8", "0.0"],
        "expected_any": ["23/24", "s032"],
    },
    {
        "id": "q3_engram_proto",
        "query": "What were the lookup latency, RAM overhead, and needle@8 recall of our Hybrid Engram-Triggered .ikv prototype?",
        "expected_terms": ["1.66", "1.16", "99.2"],
        "expected_any": ["100", "0.53%", "engram"],
    },
    {
        "id": "q4_qwen4_arch",
        "query": "How many total parameters does Qwen4-35B-A3B have including its L2 PLE Engram table, and why is its Engram table not zero-shot portable to Inkling?",
        "expected_terms": ["56.8", "20.5", "tokenizer"],
        "expected_any": ["2048", "2304", "ple"],
    },
    {
        "id": "q5_aime_math_gate",
        "query": "Which .ilora adapter do we use for the T1 Math/Code preset, and what are its AIME 2025 and lcb_mix30 scores?",
        "expected_terms": ["varloop_round4c_s012", "30/30", "27/30"],
        "expected_any": ["4/4", "round4c"],
    },
    {
        "id": "q6_tinker_varloop",
        "query": "Why can't we train or host TML-d24-varloop-research 4L on Tinker cloud, and where do we train true 4L adapters instead?",
        "expected_terms": ["l40s", "aws", "3l"],
        "expected_any": ["not hosted", "supported_models", "train_varloop_grpo"],
    },
    {
        "id": "q7_l17_wave_bug",
        "query": "What root-cause bug in varloop_bench.rs caused termenv-preserve-ansi-resets to lose uncommitted working-tree edits on Wave 1 rewind?",
        "expected_terms": ["need_wave_compact", "whiteboardswap"],
        "expected_any": ["git commit", "checkpoint", "1862", "1953"],
    },
    {
        "id": "q8_tb4_arm_ab",
        "query": "In our 2-hour TB4.1 A/B test, what did session-window-debug score on Arm A (mount=28K, exec_cap:3072) vs Arm B1 (mount=0, exec_cap:1280)?",
        "expected_terms": ["7/9", "5/9"],
        "expected_any": ["1280", "3072", "flush_builder"],
    },
]


def score_answer(ans: str, expected_terms: list[str], expected_any: list[str]) -> dict[str, Any]:
    low = ans.lower()
    term_hits = [t for t in expected_terms if t.lower() in low]
    any_hits = [t for t in expected_any if t.lower() in low]
    recall = len(term_hits) / max(1, len(expected_terms))
    passed = recall >= 0.66 and (not expected_any or len(any_hits) >= 1)
    return {
        "passed": passed,
        "term_recall": round(recall, 3),
        "term_hits": term_hits,
        "term_missed": [t for t in expected_terms if t.lower() not in low],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Direct Engram-Triggered .ikv Memory Recall Engine")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--query", "-q", default="")
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--no-pgvector", action="store_true")
    ap.add_argument("--retrieve-only", action="store_true")
    ap.add_argument("--effort", default="0.00", help="Thinking effort for direct 1-shot KV-vein answer (default 0.00 = instant no-think!)")
    ap.add_argument("--use-5l", action="store_true")
    ap.add_argument("--daemon-ikv", action="store_true", help="Zero-prefill mode: paste existing precomputed .ikv cartridges directly into :8787 POST /query")
    ap.add_argument("--benchmark", action="store_true", help="Run 8-question head-to-head benchmark vs legacy memory_recall_cli.py")
    ap.add_argument("--skip-legacy", action="store_true", help="In --benchmark, skip legacy :8787 agentic recall")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    idx = DirectEngramMemoryIndex(Path(args.db))
    bstats = idx.build()
    print(f"[direct-engram-mem] indexed {bstats['n_chunks']} micro-pages ({bstats['n_pages']} parents) in {bstats['build_ms']}ms (~{bstats['est_index_ram_mb']} MiB RAM, {bstats['n_ngram_keys']} 2,3-grams)", flush=True)

    if args.benchmark:
        rows = []
        dir_pass = 0
        leg_pass = 0
        dir_ret_ms = []
        dir_wall = []
        leg_wall = []
        rets: list[dict[str, Any]] = []
        batch_items: list[tuple[str, str, list[dict[str, Any]]]] = []
        for q in BENCH_QUESTIONS:
            ret = idx.retrieve(q["query"], top_k=args.top_k, use_pgvector=not args.no_pgvector)
            rets.append(ret)
            batch_items.append((q["id"], q["query"], ret["hits"]))

        direct_map = (
            {}
            if (args.retrieve_only or args.daemon_ikv)
            else run_direct_kv_vein_batch(batch_items, effort=args.effort, use_5l=args.use_5l)
        )

        for q, ret in zip(BENCH_QUESTIONS, rets):
            ret_text = "\n".join(h["text"] for h in ret["hits"])
            ret_sc = score_answer(ret_text, q["expected_terms"], q["expected_any"])
            dir_ret_ms.append(ret["total_retrieve_ms"])

            row: dict[str, Any] = {
                "id": q["id"],
                "query": q["query"],
                "retrieve_ms": ret["total_retrieve_ms"],
                "engram_ms": ret["engram_ms"],
                "pg_ms": ret["pg_ms"],
                "rejected_collisions": ret["rejected"],
                "retrieved_pages": [h["chunk_id"] for h in ret["hits"]],
                "retrieval_term_recall": ret_sc["term_recall"],
                "retrieval_hit": ret_sc["passed"],
            }

            if not args.retrieve_only:
                if args.daemon_ikv:
                    d_res = run_daemon_precomputed_ikv_query(
                        q["query"], ret["hits"], idx.page_to_ikv, idx.ikv_tokens, effort=float(args.effort)
                    )
                else:
                    d_res = direct_map.get(q["id"], {"answer": "", "wall_s": 0.0, "gen_toks": 0, "prefill_ms": 0.0, "tok_per_s": 0.0, "avg_loops": 0.0, "rc": -1})
                d_sc = score_answer(d_res["answer"], q["expected_terms"], q["expected_any"])
                dir_pass += int(d_sc["passed"])
                dir_wall.append(d_res["wall_s"])
                row["direct"] = {**d_res, **d_sc}

                if not args.skip_legacy:
                    l_res = run_legacy_agentic_recall(q["query"])
                    l_sc = score_answer(l_res["answer"], q["expected_terms"], q["expected_any"])
                    leg_pass += int(l_sc["passed"])
                    leg_wall.append(l_res["wall_s"])
                    row["legacy"] = {**l_res, **l_sc}

            print(
                f"  [{q['id']:18s}] ret={ret_sc['term_recall']*100:5.1f}% ({ret['engram_ms']:.2f}ms engram + {ret['pg_ms']:.1f}ms pg, rej={ret['rejected']})"
                + (f" | DIRECT={'PASS' if row['direct']['passed'] else 'FAIL'} ({row['direct']['term_recall']*100:.0f}%, {row['direct']['wall_s']}s)" if "direct" in row else "")
                + (f" | LEGACY={'PASS' if row['legacy']['passed'] else 'FAIL'} ({row['legacy']['term_recall']*100:.0f}%, {row['legacy']['wall_s']}s)" if "legacy" in row else ""),
                flush=True,
            )
            rows.append(row)

        summary = {
            "build_stats": bstats,
            "n_questions": len(BENCH_QUESTIONS),
            "avg_retrieve_ms": round(sum(dir_ret_ms) / len(dir_ret_ms), 2),
            "retrieval_hit_rate": round(sum(1 for r in rows if r["retrieval_hit"]) / len(rows), 3),
            "direct_pass": dir_pass,
            "direct_avg_wall_s": round(sum(dir_wall) / max(1, len(dir_wall)), 2) if dir_wall else 0.0,
            "legacy_pass": leg_pass,
            "legacy_avg_wall_s": round(sum(leg_wall) / max(1, len(leg_wall)), 2) if leg_wall else 0.0,
            "results": rows,
        }
        print(
            f"\n=== DIRECT ENGRAM .IKV MEMORY BENCHMARK ===\n"
            f"  Retrieval Hit Rate: {sum(1 for r in rows if r['retrieval_hit'])}/{len(rows)} ({summary['retrieval_hit_rate']*100:.1f}%) | avg {summary['avg_retrieve_ms']} ms\n"
            + (f"  Direct KV-Vein (0 agent turns): {dir_pass}/{len(rows)} PASS | avg {summary['direct_avg_wall_s']}s\n" if dir_wall else "")
            + (f"  Legacy Agentic (:8787):         {leg_pass}/{len(rows)} PASS | avg {summary['legacy_avg_wall_s']}s\n" if leg_wall else ""),
            flush=True,
        )
        if args.out:
            outp = Path(args.out)
            outp.parent.mkdir(parents=True, exist_ok=True)
            outp.write_text(json.dumps(summary, indent=2))
            print(f"[saved] -> {outp}")
        return

    if not args.query:
        ap.error("Provide --query or --benchmark")

    ret = idx.retrieve(args.query, top_k=args.top_k, use_pgvector=not args.no_pgvector)
    print(f"[retrieve] {len(ret['hits'])} hits in {ret['engram_ms']:.2f}ms engram + {ret['pg_ms']:.1f}ms pg (rejected {ret['rejected']} collisions):")
    for h in ret["hits"]:
        print(f"  - {h['chunk_id']:14s} score={h['score']:5.2f} {h['components']} | {h['title'][:65]}")
    if not args.retrieve_only:
        res = run_direct_kv_vein_answer(args.query, ret["hits"], effort=args.effort, use_5l=args.use_5l)
        print(f"\n[DIRECT KV-VEIN ANSWER | {res['wall_s']}s | {res['gen_toks']} tok | prefill={res['prefill_ms']}ms | avgL={res['avg_loops']}]\n{res['answer']}")


if __name__ == "__main__":
    main()
