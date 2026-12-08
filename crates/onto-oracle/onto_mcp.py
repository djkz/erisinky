#!/usr/bin/env python3
"""Zero-dependency MCP Stdio Server for `onto-oracle` v0.8.

Exposes 7 focused dev/reasoning tools backed by native Rust `onto-oracle` + named persistent vaults
under `~/.onto/vaults/<vault>.onto` (with Obsidian Markdown export under `~/.onto/obsidian/<vault>/`).

Protocol: MCP JSON-RPC 2.0 over newline-delimited stdio (compatible with Antigravity & Codex CLI).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ORACLE_BIN = os.environ.get("ONTO_ORACLE_BIN") or str(Path.home() / ".local/bin/onto-oracle")
LSP_BRIDGE = os.environ.get("ONTO_LSP_BRIDGE") or "/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench/lsp_to_onto.py"
VAULT_ROOT = Path(os.environ.get("ONTO_VAULT_ROOT") or (Path.home() / ".onto"))
VAULTS_DIR = VAULT_ROOT / "vaults"
OBSIDIAN_DIR = VAULT_ROOT / "obsidian"

VAULTS_DIR.mkdir(parents=True, exist_ok=True)


def resolve_state(vault: str | None, state_path: str | None = None) -> Path:
    if state_path and state_path.strip():
        p = Path(state_path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    name = re.sub(r"[^a-zA-Z0-9._-]+", "_", (vault or "default").strip()) or "default"
    return VAULTS_DIR / f"{name}.onto"


def run_oracle(state: Path, argv: list[str], stdin_text: str | None = None, timeout: int = 120) -> tuple[bool, str]:
    cmd = [ORACLE_BIN, "--state", str(state)] + argv
    try:
        p = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, timeout=timeout)
        out = (p.stdout + ("\n" + p.stderr if p.stderr.strip() else "")).strip()
        return p.returncode == 0, out or "(no output)"
    except subprocess.TimeoutExpired:
        return False, f"ERROR: onto-oracle timed out after {timeout}s"
    except Exception as e:
        return False, f"ERROR: failed to execute {ORACLE_BIN}: {e}"


TOOLS: list[dict[str, Any]] = [
    {
        "name": "onto_ingest",
        "description": (
            "Ingest a codebase, LSP/compiler graph (TS 7.1/tsgo, gopls, clangd, pyright, rust-analyzer), "
            "single file/spec, or episode memory bank into a named persistent onto-oracle vault. "
            "Snapshots P2P tests & baseline imports and refreshes 3-line hashes of existing working anchors."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Absolute path to repo dir, file/spec, or memory bank dir"},
                "mode": {"type": "string", "enum": ["code", "lsp", "file", "bank"], "default": "code"},
                "lsp_cmd": {"type": "string", "description": "Optional explicit LSP server cmd for mode='lsp' (empty = auto-detect)"},
                "call_hierarchy": {"type": "boolean", "default": False, "description": "Query LSP callHierarchy outgoing calls (mode='lsp')"},
                "vault": {"type": "string", "default": "default", "description": "Named persistent vault (stored in ~/.onto/vaults/<vault>.onto)"},
                "state_path": {"type": "string", "description": "Optional explicit .onto path overriding vault"},
            },
            "required": ["target"],
        },
    },
    {
        "name": "onto_dsl",
        "description": (
            "Execute one or more inline Graph-as-Thought DSL lines in a SINGLE call against the vault. "
            "Syntax: `@id = fact|assumption|constraint|invariant|bug|edit|plan|event(\"value\", rel/file:L#)`, "
            "`@src -rel-> @dst`, `?find(\"a|b\")`, `?blast(\"sym\")`, `?focus(\"seed\")`, `?links(\"id\")`, `?status`, `?check`, `?order(a, b)`, `?reprove(id)`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "script": {"type": "string", "description": "Newline-separated inline DSL lines"},
                "vault": {"type": "string", "default": "default"},
                "state_path": {"type": "string"},
            },
            "required": ["script"],
        },
    },
    {
        "name": "onto_query",
        "description": (
            "Query or audit the vault: `status` (1-line dashboard), `focus` (<300-tok working card), "
            "`packet` (one-shot 5K-worker packet: [ROOT_PLAN] + [YOUR_TASK] + [KV_MOUNT]), "
            "`receipt` (Anneal-style bounded Review-Surface Receipt: SPEC_SURFACE, TRUST_AUDIT_SURFACE, taint & touched paths), "
            "`check` (STALE/UNGROUNDED_ASSUMPTION/mutants/dropped P2P/new imports), `render`, `blast`, `links` "
            "(Obsidian backlink card), `files`, `symbols`, `locks`, `find`, `show`, `checklist`, `timeline`, `order`, `latest`, `count`, `absent`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "op": {
                    "type": "string",
                    "enum": [
                        "status", "focus", "packet", "receipt", "check", "render", "blast", "links", "files", "symbols",
                        "locks", "checklist", "find", "show", "timeline", "order", "latest", "count", "absent"
                    ],
                },
                "arg": {"type": "string", "default": "", "description": "Primary argument (query, symbol, node_id, anchor_id, filter)"},
                "extra_args": {"type": "array", "items": {"type": "string"}, "default": [], "description": "Optional flags like ['--budget', '300'] or ['--lines', '1:80'] or ['--user-only']"},
                "vault": {"type": "string", "default": "default"},
                "state_path": {"type": "string"},
            },
            "required": ["op"],
        },
    },
    {
        "name": "onto_prove",
        "description": (
            "Run a deterministic shell command or Python check ONCE, persist it for `onto_reprove`, "
            "and attach PROVED/DISPROVED (or RED_CONFIRMED with expect_red=true -> PROVED [RED->GREEN]) across one or many target nodes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Proof ID (or target node ID when nodes is empty)"},
                "nodes": {"type": "array", "items": {"type": "string"}, "default": [], "description": "Target node IDs proved by this run"},
                "cmd": {"type": "string", "default": "", "description": "Shell verification command"},
                "py": {"type": "string", "default": "", "description": "Inline Python check"},
                "py_file": {"type": "string", "default": "", "description": "Path to Python verification script"},
                "expect_red": {"type": "boolean", "default": False, "description": "Confirm test fails RED before fixing (RED_CONFIRMED)"},
                "timeout": {"type": "integer", "default": 90},
                "vault": {"type": "string", "default": "default"},
                "state_path": {"type": "string"},
            },
            "required": ["id"],
        },
    },
    {
        "name": "onto_reprove",
        "description": "Replay a previously saved proof command after code edits and refresh all linked target nodes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "proof_id": {"type": "string"},
                "timeout": {"type": "integer", "default": 90},
                "vault": {"type": "string", "default": "default"},
                "state_path": {"type": "string"},
            },
            "required": ["proof_id"],
        },
    },
    {
        "name": "onto_mutate",
        "description": (
            "Run pure-Rust boundary mutation testing on an anchored file (auto-closes killed mutants, opens `mutant:*` nodes for survivors), "
            "OR waive a mathematically equivalent mutant (`waive_id` + `waive_reason`)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "file": {"type": "string", "default": "", "description": "Relative anchored file path to mutate"},
                "cmd": {"type": "string", "default": "", "description": "Test command to run per mutant"},
                "lines": {"type": "array", "items": {"type": "integer"}, "default": []},
                "max_mutants": {"type": "integer", "default": 12},
                "timeout": {"type": "integer", "default": 60},
                "waive_id": {"type": "string", "default": "", "description": "Mutant node ID to waive as equivalent"},
                "waive_reason": {"type": "string", "default": "", "description": "Algebraic/semantic reason mutant is equivalent"},
                "vault": {"type": "string", "default": "default"},
                "state_path": {"type": "string"},
            },
        },
    },
    {
        "name": "onto_kv",
        "description": (
            "Attach pre-computed ZRK2/ZRK1 KV slab captures to anchored files/symbols (`op='attach'`) or "
            "compute a fresh/stale/missing KV mount plan for a node's 1-hop neighborhood (`op='mount_plan'`) "
            "so local Inkling can zero-copy mount only relevant functions per 1-file edit."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": ["attach", "mount_plan"]},
                "target": {"type": "string", "description": "Anchor/symbol (for attach) or edit/node ID (for mount_plan)"},
                "slab_path": {"type": "string", "default": "", "description": "Path to .zrk2/.zrk1 KV slab (for attach)"},
                "tokens": {"type": "integer", "default": 0},
                "mode": {"type": "string", "default": "zrk2"},
                "depth": {"type": "integer", "default": 1},
                "vault": {"type": "string", "default": "default"},
                "state_path": {"type": "string"},
            },
            "required": ["op", "target"],
        },
    },
    {
        "name": "onto_manage",
        "description": (
            "Vault CRUD & Obsidian management: `list_vaults`, `rm` (args=[node_id]), `unlink` (args=[src,rel,dst]), "
            "`reanchor` (args=[node_id, file:L#, optional_match]), `reset` (args=['--working-only'] or []), "
            "`export_vault` (exports Obsidian .md notes with [[wikilinks]] & YAML frontmatter to ~/.onto/obsidian/<vault>/ or args[0])."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": ["list_vaults", "rm", "unlink", "reanchor", "reset", "export_vault"]},
                "args": {"type": "array", "items": {"type": "string"}, "default": []},
                "vault": {"type": "string", "default": "default"},
                "state_path": {"type": "string"},
            },
            "required": ["op"],
        },
    },
]


def handle_tool_call(name: str, args: dict[str, Any]) -> tuple[bool, str]:
    vault = args.get("vault") or "default"
    state = resolve_state(vault, args.get("state_path"))

    if name == "onto_ingest":
        target = str(args["target"])
        mode = args.get("mode", "code")
        if mode == "lsp":
            cmd = [sys.executable, LSP_BRIDGE, "--root", target]
            if args.get("lsp_cmd"):
                cmd += ["--cmd", str(args["lsp_cmd"])]
            else:
                cmd += ["--auto"]
            if args.get("call_hierarchy"):
                cmd += ["--call-hierarchy"]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if p.returncode != 0:
                return False, f"LSP bridge failed (falling back? use mode='code'): {(p.stderr or p.stdout).strip()[:400]}"
            return run_oracle(state, ["ingest-graph", "-"], stdin_text=p.stdout)
        verb = {"code": "ingest-code", "file": "ingest-file", "bank": "ingest-bank"}.get(mode, "ingest-code")
        return run_oracle(state, [verb, target])

    if name == "onto_dsl":
        return run_oracle(state, ["dsl"], stdin_text=str(args.get("script") or ""))

    if name == "onto_query":
        op = str(args["op"])
        arg = str(args.get("arg") or "")
        extra = [str(x) for x in (args.get("extra_args") or [])]
        if op == "status":
            return run_oracle(state, ["status"])
        if op in ("find", "show"):
            argv = [op, arg] + extra if arg else [op] + extra
            return run_oracle(state, argv)
        argv = ["query", op]
        if arg:
            if op == "order" and " " in arg:
                argv += arg.split()[:2]
            else:
                argv.append(arg)
        argv += extra
        return run_oracle(state, argv)

    if name == "onto_prove":
        argv = ["prove", str(args["id"])]
        nodes = [str(n) for n in (args.get("nodes") or []) if str(n).strip()]
        if nodes:
            argv += ["--nodes", ",".join(nodes)]
        if args.get("expect_red"):
            argv.append("--expect-red")
        t_sec = int(args.get("timeout", 90))
        argv += ["--timeout", str(t_sec)]
        if args.get("cmd"):
            argv += ["--cmd", str(args["cmd"])]
        elif args.get("py_file"):
            argv += ["--py-file", str(args["py_file"])]
        elif args.get("py"):
            argv += ["--py", str(args["py"])]
        else:
            return False, "onto_prove requires one of: cmd, py, py_file"
        return run_oracle(state, argv, timeout=t_sec + 15)

    if name == "onto_reprove":
        t_sec = int(args.get("timeout", 90))
        return run_oracle(state, ["reprove", str(args["proof_id"]), "--timeout", str(t_sec)], timeout=t_sec + 15)

    if name == "onto_mutate":
        if args.get("waive_id"):
            return run_oracle(state, ["mutate", "waive", str(args["waive_id"]), "--reason", str(args.get("waive_reason") or "equivalent")])
        f = str(args.get("file") or "")
        c = str(args.get("cmd") or "")
        if not f or not c:
            return False, "onto_mutate requires file + cmd (or waive_id + waive_reason)"
        t_sec = int(args.get("timeout", 60))
        max_m = int(args.get("max_mutants", 12))
        argv = ["mutate", f, "--cmd", c, "--max", str(max_m), "--timeout", str(t_sec)]
        lines = args.get("lines") or []
        if lines:
            argv += ["--lines", ",".join(str(int(x)) for x in lines)]
        return run_oracle(state, argv, timeout=max(120, max_m * t_sec + 15))

    if name == "onto_kv":
        op = str(args["op"])
        target = str(args["target"])
        if op == "attach":
            slab = str(args.get("slab_path") or "")
            if not slab:
                return False, "onto_kv op='attach' requires slab_path"
            argv = ["kv-attach", target, slab, "--tokens", str(int(args.get("tokens", 0))), "--mode", str(args.get("mode", "zrk2"))]
            return run_oracle(state, argv)
        return run_oracle(state, ["query", "mount-plan", target, "--depth", str(int(args.get("depth", 1)))])

    if name == "onto_manage":
        op = str(args["op"])
        a = [str(x) for x in (args.get("args") or [])]
        if op == "list_vaults":
            files = sorted(VAULTS_DIR.glob("*.onto"))
            if not files:
                return True, f"No vaults yet in {VAULTS_DIR}"
            lines = []
            for vf in files:
                _, st = run_oracle(vf, ["status"])
                lines.append(f"- {vf.stem}: {st}")
            return True, "\n".join(lines)
        if op == "export_vault":
            out_dir = Path(a[0]).expanduser() if a else (OBSIDIAN_DIR / Path(state).stem)
            return run_oracle(state, ["export-vault", str(out_dir)])
        if op == "reanchor":
            if len(a) < 2:
                return False, "reanchor requires args=[node_id, file:L#, optional_match]"
            argv = ["reanchor", a[0], a[1]]
            if len(a) >= 3 and a[2]:
                argv += ["--match", a[2]]
            return run_oracle(state, argv)
        return run_oracle(state, [op] + a)

    return False, f"unknown tool: {name}"


def write_msg(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main() -> None:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            continue
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "initialize":
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": params.get("protocolVersion") or "2024-11-05",
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "onto-oracle", "version": "0.8.0"},
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "ping":
            write_msg({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif method == "tools/list":
            write_msg({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            tname = str(params.get("name") or "")
            targs = params.get("arguments") or {}
            ok, text = handle_tool_call(tname, targs)
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": text}],
                    "isError": not ok,
                },
            })
        elif req_id is not None:
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })


if __name__ == "__main__":
    main()
