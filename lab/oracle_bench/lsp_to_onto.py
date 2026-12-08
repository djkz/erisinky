#!/usr/bin/env python3
"""Generic LSP 3.17 & Compiler-Tooling Graph Adapter -> `onto-oracle ingest-graph -`.

Zero language-specific hand-rolled parsers! Speaks standard LSP JSON-RPC over stdio
(`initialize`, `textDocument/didOpen`, `textDocument/documentSymbol`,
`callHierarchy/prepare`, `callHierarchy/outgoingCalls`, `callHierarchy/incomingCalls`)
to ANY installed language server (`typescript-language-server`, `gopls`, `clangd`,
`pyright-langserver`, `rust-analyzer`) and emits compact `A/S/E` TSV records for
`onto-oracle --state <file> ingest-graph -`.

Example:
  python3 lsp_to_onto.py --root /app --cmd "gopls" | onto-oracle --state /tmp/onto.state ingest-graph -
  python3 lsp_to_onto.py --root /app --cmd "typescript-language-server --stdio" --ext .ts,.tsx | onto-oracle --state /tmp/onto.state ingest-graph -
  python3 lsp_to_onto.py --root /app --auto | onto-oracle --state /tmp/onto.state ingest-graph -
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

SKIP_DIRS = {".git", "node_modules", "target", "dist", "build", "__pycache__", "vendor", ".venv", "venv"}

AUTO_SERVERS: list[tuple[str, list[str], str]] = [
    ("tsgo", [".ts", ".tsx", ".js", ".mjs"], "tsgo --lsp --stdio"),
    ("typescript-language-server", [".ts", ".tsx", ".js", ".mjs"], "typescript-language-server --stdio"),
    ("gopls", [".go"], "gopls"),
    ("clangd", [".c", ".cc", ".cpp", ".cxx", ".h", ".hpp"], "clangd --log=error"),
    ("basedpyright-langserver", [".py"], "basedpyright-langserver --stdio"),
    ("pyright-langserver", [".py"], "pyright-langserver --stdio"),
    ("rust-analyzer", [".rs"], "rust-analyzer"),
]


class LspClient:
    def __init__(self, cmd: list[str], root: Path) -> None:
        self.root = root.resolve()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=str(self.root),
        )
        self._id = 0

    def _send(self, msg: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        raw = json.dumps(msg).encode("utf-8")
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
        self.proc.stdin.write(header + raw)
        self.proc.stdin.flush()

    def _read_msg(self) -> dict[str, Any] | None:
        assert self.proc.stdout is not None
        headers: dict[str, str] = {}
        while True:
            line = self.proc.stdout.readline()
            if not line:
                return None
            if line in (b"\r\n", b"\n"):
                break
            if b":" in line:
                k, v = line.decode("ascii", errors="ignore").split(":", 1)
                headers[k.strip().lower()] = v.strip()
        n = int(headers.get("content-length", "0"))
        if n <= 0:
            return None
        body = self.proc.stdout.read(n)
        return json.loads(body.decode("utf-8", errors="replace"))

    def request(self, method: str, params: dict[str, Any]) -> Any:
        self._id += 1
        req_id = self._id
        self._send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        while True:
            msg = self._read_msg()
            if msg is None:
                return None
            if msg.get("id") == req_id:
                return msg.get("result")

    def notify(self, method: str, params: dict[str, Any]) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def close(self) -> None:
        try:
            self.request("shutdown", {})
            self.notify("exit", {})
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            pass


def lang_id(path: Path) -> str:
    return {
        ".py": "python",
        ".go": "go",
        ".ts": "typescript",
        ".tsx": "typescriptreact",
        ".js": "javascript",
        ".mjs": "javascript",
        ".rs": "rust",
        ".c": "c",
        ".cc": "cpp",
        ".cpp": "cpp",
        ".cxx": "cpp",
        ".h": "cpp",
        ".hpp": "cpp",
    }.get(path.suffix.lower(), "plaintext")


def collect_files(root: Path, exts: set[str], max_files: int) -> list[Path]:
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in SKIP_DIRS)
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if p.suffix.lower() in exts:
                out.append(p)
                if len(out) >= max_files:
                    return out
    return out


def flatten_symbols(items: list[dict[str, Any]], rel: str, prefix: str = "") -> list[tuple[str, int, int, int, int, str]]:
    out: list[tuple[str, int, int, int, int, str]] = []
    for sym in items or []:
        name = str(sym.get("name") or "").strip()
        if not name:
            continue
        qname = f"{prefix}::{name}" if prefix else name
        rng = sym.get("range") or sym.get("location", {}).get("range") or {}
        sel = sym.get("selectionRange") or rng
        s_line = int(rng.get("start", {}).get("line", 0)) + 1
        e_line = int(rng.get("end", {}).get("line", s_line - 1)) + 1
        sel_l = int(sel.get("start", {}).get("line", s_line - 1))
        sel_c = int(sel.get("start", {}).get("character", 0))
        detail = str(sym.get("detail") or "").replace("\t", " ").replace("\n", " ")[:80]
        out.append((qname, s_line, e_line, sel_l, sel_c, detail))
        if sym.get("children"):
            out.extend(flatten_symbols(sym["children"], rel, qname))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--cmd", default="", help="Explicit LSP command, e.g. 'gopls'")
    ap.add_argument("--auto", action="store_true", help="Auto-detect installed LSP server for repo files")
    ap.add_argument("--ext", default="", help="Comma-separated extensions, e.g. .ts,.tsx")
    ap.add_argument("--max-files", type=int, default=400)
    ap.add_argument("--call-hierarchy", action="store_true", help="Query LSP callHierarchy/outgoingCalls per callable symbol")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    cmd_str = args.cmd.strip()
    exts = {e.strip().lower() for e in args.ext.split(",") if e.strip()}

    if not cmd_str and args.auto:
        # Pick the first installed language server matching extensions present in root
        present_exts = {p.suffix.lower() for p in root.rglob("*") if p.is_file() and not any(s in SKIP_DIRS for s in p.parts)}
        for bin_name, srv_exts, srv_cmd in AUTO_SERVERS:
            if shutil.which(bin_name) and any(e in present_exts for e in srv_exts):
                cmd_str = srv_cmd
                if not exts:
                    exts = set(srv_exts)
                break
    if not cmd_str:
        raise SystemExit("No LSP server specified or auto-detected; pass --cmd '<lsp>' or fall back to `onto-oracle ingest-code`.")
    if not exts:
        exts = {".py", ".go", ".ts", ".tsx", ".js", ".rs", ".c", ".cc", ".cpp", ".h", ".hpp"}

    files = collect_files(root, exts, args.max_files)
    client = LspClient(shlex.split(cmd_str), root)
    try:
        client.request(
            "initialize",
            {
                "processId": os.getpid(),
                "rootUri": root.as_uri(),
                "capabilities": {
                    "textDocument": {
                        "documentSymbol": {"hierarchicalDocumentSymbolSupport": True},
                        "callHierarchy": {"dynamicRegistration": False},
                    }
                },
            },
        )
        client.notify("initialized", {})

        for p in files:
            rel = p.relative_to(root).as_posix()
            stem = p.stem
            print(f"A\t{rel}\t{p}")
            try:
                text = p.read_text(errors="replace")
            except Exception:
                continue
            uri = p.as_uri()
            client.notify(
                "textDocument/didOpen",
                {"textDocument": {"uri": uri, "languageId": lang_id(p), "version": 1, "text": text}},
            )
            res = client.request("textDocument/documentSymbol", {"textDocument": {"uri": uri}})
            syms = flatten_symbols(res if isinstance(res, list) else [], rel)
            for qname, s_line, e_line, sel_l, sel_c, detail in syms:
                sid = f"sym:{stem}::{qname}"
                print(f"S\t{sid}\t{rel}:L{s_line}-{e_line}\t{detail}")
                if args.call_hierarchy:
                    prep = client.request(
                        "textDocument/prepareCallHierarchy",
                        {"textDocument": {"uri": uri}, "position": {"line": sel_l, "character": sel_c}},
                    )
                    if isinstance(prep, list) and prep:
                        outs = client.request("callHierarchy/outgoingCalls", {"item": prep[0]}) or []
                        for call in outs:
                            to = call.get("to") or {}
                            to_uri = str(to.get("uri") or "")
                            to_name = str(to.get("name") or "")
                            if to_uri.startswith("file://") and to_name:
                                to_p = Path(to_uri[7:])
                                try:
                                    to_rel = to_p.resolve().relative_to(root).as_posix()
                                    dst_id = f"sym:{to_p.stem}::{to_name}"
                                    print(f"E\t{sid}\tcalls\t{dst_id}\t{rel}:L{sel_l + 1}\tlsp:{to_rel}")
                                except Exception:
                                    pass
    finally:
        client.close()


if __name__ == "__main__":
    main()
