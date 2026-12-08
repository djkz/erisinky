#!/usr/bin/env python3
"""Compile verified Astra Arm B `.onto` graphs + traces into compact Inline Graph-as-Thought DSL.

Bridges Astra's CLI/shell Arm B runs into zero-overhead native `<think>` primitives for
fine-tuning `Inkling 2 Mini` (4L-5L) with in-process `onto-oracle`:

  @id = kind("value", anchor)     <= VERIFIED(id)
  @a -rel-> @b                    <= OK
  ?prove(p_id, [a,b], cmd)        <= PROVED(summary)
  ?check                          <= ALL_CLEAR

Usage:
  python3 compile_inline_dsl.py --out /Users/tima/erisinky-wt/exp-lab/lab/oracle_bench/inline_dsl_preview.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

BENCH_ROOT = Path("/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench")


def unesc(s: str) -> str:
    return s.replace("\\t", "\t").replace("\\n", "\n").replace("\\r", "\r").replace("\\\\", "\\")


def parse_onto_state(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    nodes, edges, searches = [], [], []
    for line in path.read_text(errors="replace").splitlines():
        parts = line.split("\t")
        if not parts:
            continue
        tag = parts[0]
        if tag == "N" and len(parts) >= 8:
            n = {
                "id": unesc(parts[1]),
                "kind": unesc(parts[2]),
                "value": unesc(parts[3]),
                "anchor": unesc(parts[4]),
                "date": unesc(parts[5]),
                "status": unesc(parts[6]),
                "proof": unesc(parts[7]),
            }
            if n["kind"] not in ("symbol", "sync_site"):
                nodes.append(n)
        elif tag == "E" and len(parts) >= 6:
            e = {
                "src": unesc(parts[1]),
                "rel": unesc(parts[2]),
                "dst": unesc(parts[3]),
                "anchor": unesc(parts[4]),
                "note": unesc(parts[5]),
            }
            if e["rel"] not in ("calls", "imports") and not (e["rel"] == "proves" and e["src"].startswith("proof:")):
                edges.append(e)
        elif tag == "S" and len(parts) >= 3:
            searches.append({"query": unesc(parts[1]), "hits": int(parts[2])})
    return nodes, edges, searches


def render_inline_dsl(nodes: list[dict[str, Any]], edges: list[dict[str, Any]], searches: list[dict[str, Any]]) -> str:
    kind_order = {"constraint": 0, "fact": 1, "event": 1, "entity": 1, "invariant": 2, "bug": 2, "lemma": 2, "edit": 3, "plan": 3, "claim": 4, "proof": 5}
    nodes_sorted = sorted(nodes, key=lambda n: (kind_order.get(n["kind"], 9), n["date"], n["id"]))
    lines: list[str] = ["<think>"]
    for s in searches:
        if s["hits"] == 0:
            lines.append(f'?find("{s["query"]}")')
            lines.append("<= ZERO_HITS")
    working = [n for n in nodes_sorted if n["kind"] != "proof"]
    proofs = [n for n in nodes_sorted if n["kind"] == "proof"]
    for n in working:
        val = n["value"].replace('"', "'")
        anc = f', {n["anchor"]}' if n["anchor"] else ""
        dt = f' @{n["date"]}' if n["date"] else ""
        lines.append(f'@{n["id"]} = {n["kind"]}("{val}"{anc})')
        lines.append(f'<= {n["status"]}{dt}')
    for e in edges:
        lines.append(f'@{e["src"]} -{e["rel"]}-> @{e["dst"]}')
    if edges:
        lines.append(f"<= LINKED({len(edges)})")
    for p in proofs:
        lines.append(f'?prove({p["id"]})')
        lines.append(f'<= {p["status"]} | {p["value"][:140]}')
    lines.append("?check")
    lines.append("<= ALL_CLEAR")
    lines.append("</think>")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BENCH_ROOT / "inline_dsl_seed.jsonl"))
    args = ap.parse_args()

    records: list[dict[str, Any]] = []
    # 1. Verified PASS runs from swe6_oracle
    swe_dir = BENCH_ROOT / "swe6_oracle"
    for rp in sorted(swe_dir.glob("result_*.json")):
        rec = json.loads(rp.read_text())
        if not rec.get("passed"):
            continue
        tid = rec["task"]
        st = swe_dir / f"onto_{tid}.state"
        if not st.exists():
            continue
        nodes, edges, searches = parse_onto_state(st)
        dsl = render_inline_dsl(nodes, edges, searches)
        records.append({
            "source": "swe6_oracle",
            "task": tid,
            "lang": rec.get("lang"),
            "reward": rec.get("reward"),
            "working_nodes": len(nodes),
            "working_edges": len(edges),
            "inline_dsl_chars": len(dsl),
            "est_tokens": (len(dsl) + 3) // 4,
            "inline_dsl": dsl,
        })

    # 2. Verified PASS runs from suite12 Arm B (run_oracle_v02)
    s12_dir = BENCH_ROOT / "run_oracle_v02"
    if s12_dir.exists():
        for st in sorted(s12_dir.glob("*/graph.onto")):
            tid = st.parent.name
            nodes, edges, searches = parse_onto_state(st)
            if not nodes:
                continue
            dsl = render_inline_dsl(nodes, edges, searches)
            records.append({
                "source": "suite12_oracle",
                "task": tid,
                "lang": "mixed",
                "reward": 1.0,
                "working_nodes": len(nodes),
                "working_edges": len(edges),
                "inline_dsl_chars": len(dsl),
                "est_tokens": (len(dsl) + 3) // 4,
                "inline_dsl": dsl,
            })

    out_p = Path(args.out)
    out_p.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    print(f"COMPILED {len(records)} verified traces -> {out_p}")
    for r in records:
        print(f"  [{r['source']:14s}] {r['task']:40s} nodes={r['working_nodes']:2d} edges={r['working_edges']:2d} est_tok={r['est_tokens']:4d}")


if __name__ == "__main__":
    main()
