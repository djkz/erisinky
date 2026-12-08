#!/usr/bin/env python3
"""Zero-dependency MCP Stdio Server for `onto-oracle` v0.10.0 (Lean 4-Verb Surface).

Exposes 4 lean, engine-smart tools (`onto_init`, `onto_ask`, `onto_note`, `onto_check`) backed by native Rust
`onto-oracle` + named persistent vaults under `~/.onto/vaults/<vault>.onto`. Complexity (LSP, 3-line anchor
relocation, .pyc-safe mutation, non-git file/import/sync diffing, ZRK2 KV staleness, VaultLock) stays inside
the engine so models never have to memorize 20 commands. Legacy tool names remain dispatchable for compatibility.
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
        "name": "onto_init",
        "description": (
            "Initialize/refresh a named persistent vault on a codebase, memory bank (`v1/slabs/`), or single file. "
            "Auto-detects target type, snapshots baseline files, P2P tests, app imports & sync/lock sites, "
            "and bubbles a compact orientation card. Set `use_lsp=true` for compiler/LSP graph ingestion."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Path to repo directory, memory bank dir, or single file"},
                "use_lsp": {"type": "boolean", "default": False, "description": "Try auto-detected LSP (tsgo, gopls, clangd, pyright, rust-analyzer)"},
                "vault": {"type": "string", "default": "default"},
                "state_path": {"type": "string"},
            },
            "required": ["target"],
        },
    },
    {
        "name": "onto_ask",
        "description": (
            "Smart read-only query against the vault: pass a file/symbol for a `<600t` 5K-worker packet "
            "(`[ROOT_PLAN] + [YOUR_TASK] + blast + [KV_MOUNT]`), search terms (`a|b`) for match-centered excerpts "
            "(`--user-only` + `ZERO_HITS` abstention on memory banks), or `locks` / `timeline` / `latest` / `status`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "default": "status", "description": "File/symbol, search terms (`a|b`), or `locks`/`timeline`/`latest`/`status`"},
                "budget": {"type": "integer", "default": 600, "description": "Max token budget for worker packets"},
                "vault": {"type": "string", "default": "default"},
                "state_path": {"type": "string"},
            },
        },
    },
    {
        "name": "onto_note",
        "description": (
            "Record grounded constraints, invariants, assumptions, bugs, edits, events, or edges in ONE call using "
            "inline DSL (`@id = kind(\"value\", rel/file:L#)`, `@a -rel-> @b`), or attach a ZRK2 KV slab (`kv_target` + `kv_slab`). "
            "Engine auto-verifies 3-line hashes and immediately flags blank-line/CONFLICT/AMBIGUOUS_RELOC issues."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "script": {"type": "string", "default": "", "description": "Newline-separated inline DSL statements"},
                "kv_target": {"type": "string", "default": "", "description": "Optional anchor/symbol to attach a KV slab to"},
                "kv_slab": {"type": "string", "default": "", "description": "Optional path to .zrk2/.zrk1 KV slab"},
                "kv_tokens": {"type": "integer", "default": 0},
                "vault": {"type": "string", "default": "default"},
                "state_path": {"type": "string"},
            },
        },
    },
    {
        "name": "onto_check",
        "description": (
            "Universal verifier & completion gate: optionally runs a proof command (`cmd`, with `expect_red=true` for RED->GREEN), "
            "re-runs all saved proofs (`reprove=true`), runs boundary mutation (`mutate_file` + `cmd`, or `waive_id` + `waive_reason`), "
            "rescans the disk tree (git or non-git), and ALWAYS bubbles the bounded Verification Receipt "
            "(`SPEC_SURFACE`, `PROOF_SURFACE`, `NEW_APP_IMPORTS`, `DROPPED_P2P_TESTS`, `SYNC_TOPOLOGY_DRIFT`, `UNACCOUNTED_TOUCHED_PATHS`, `TAINT`)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "cmd": {"type": "string", "default": "", "description": "Optional test/verification shell command"},
                "id": {"type": "string", "default": "suite", "description": "Proof ID when running `cmd`"},
                "nodes": {"type": "array", "items": {"type": "string"}, "default": [], "description": "Optional target node IDs (defaults to all open obligations)"},
                "expect_red": {"type": "boolean", "default": False},
                "reprove": {"type": "boolean", "default": False},
                "mutate_file": {"type": "string", "default": "", "description": "Optional relative file to boundary-mutate against `cmd`"},
                "lines": {"type": "array", "items": {"type": "integer"}, "default": []},
                "waive_id": {"type": "string", "default": ""},
                "waive_reason": {"type": "string", "default": ""},
                "repo": {"type": "string", "default": ""},
                "timeout": {"type": "integer", "default": 120},
                "vault": {"type": "string", "default": "default"},
                "state_path": {"type": "string"},
            },
        },
    },
]


def handle_tool_call(name: str, args: dict[str, Any]) -> tuple[bool, str]:
    vault = args.get("vault") or "default"
    state = resolve_state(vault, args.get("state_path"))

    if name == "onto_init":
        target = str(args["target"])
        if args.get("use_lsp"):
            p = subprocess.run([sys.executable, LSP_BRIDGE, "--root", target, "--auto"], capture_output=True, text=True, timeout=120)
            if p.returncode == 0 and p.stdout.strip():
                return run_oracle(state, ["ingest-graph", "-"], stdin_text=p.stdout)
        return run_oracle(state, ["init", target])

    if name == "onto_ask":
        q = str(args.get("query") or "status")
        budget = int(args.get("budget", 600))
        return run_oracle(state, ["ask", q, "--budget", str(budget)])

    if name == "onto_note":
        outs: list[str] = []
        ok_all = True
        script = str(args.get("script") or "").strip()
        if script:
            ok, out = run_oracle(state, ["note", "-"], stdin_text=script)
            ok_all = ok_all and ok
            outs.append(out)
        if args.get("kv_target") and args.get("kv_slab"):
            ok, out = run_oracle(state, ["kv-attach", str(args["kv_target"]), str(args["kv_slab"]), "--tokens", str(int(args.get("kv_tokens", 0)))])
            ok_all = ok_all and ok
            outs.append(out)
        return ok_all, "\n".join(outs) if outs else "(no note or kv attachment provided)"

    if name == "onto_check":
        if args.get("waive_id"):
            ok1, out1 = run_oracle(state, ["mutate", "waive", str(args["waive_id"]), "--reason", str(args.get("waive_reason") or "equivalent")])
            ok2, out2 = run_oracle(state, ["check"])
            return ok1 and ok2, f"{out1}\n{out2}"
        argv = ["check"]
        t_sec = int(args.get("timeout", 120))
        argv += ["--timeout", str(t_sec)]
        if args.get("mutate_file"):
            argv += ["--mutate", str(args["mutate_file"])]
            if args.get("lines"):
                argv += ["--lines", ",".join(str(int(x)) for x in args["lines"])]
        if args.get("cmd"):
            argv += ["--cmd", str(args["cmd"]), "--id", str(args.get("id") or "suite")]
        nodes = [str(n) for n in (args.get("nodes") or []) if str(n).strip()]
        if nodes:
            argv += ["--nodes", ",".join(nodes)]
        if args.get("expect_red"):
            argv.append("--expect-red")
        if args.get("reprove"):
            argv.append("--reprove")
        if args.get("repo"):
            argv += ["--repo", str(args["repo"])]
        return run_oracle(state, argv, timeout=max(150, t_sec + 30))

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
