#!/usr/bin/env python3
"""Unified Single-Engine Full-Stack SWE Runner (`inkling_session` + `onto-oracle v0.11.2` + `1L .zrk` + `5L` Burst + 2-Spot Sheriff).

Runs 100% locally on our ONE `fork/inkarus` engine (`target/release/inkling_session`) with ALL audited winners defaulted:
  - Engine: Q8_HYBRID + AdaptiveK + ws5p + LoopCD 0.25 + L17-Coda 5.0 (extend=0.0) + L17 Heartbeat
  - Stage 1 (LOAD): `onto-oracle v0.11.2` init + symbol map + relevant-file selection (<= 18K tok cap)
  - Stage 2 (1L .zrk MOUNT): Pre-pack/paste each selected file via `prefill_cached(..., pack_loops=1)` + `files_in_kv` dedup
  - Stage 3 (PLAN + Spot-1 Sheriff): Ephemeral 16K Pre-Build Plan Sheriff (`PersonaHook` hot-swap, dropped immediately)
  - Stage 4 (BUILD): Persistent 40K KV session + `1L` `.zrk` on `read_file` + `5L` 16-tok burst + duplicate-bash breaker
  - Stage 5 (VALIDATE): `onto-oracle v0.11.2 check` hard taints + Spot-2 Post-Build Diff Sheriff + pre-exit git auto-commit

Supports the exact same 10 tasks across LiveBench 2.0, Terminal-Bench 4.1, and DeepSWE v1.1 for strict apples-to-apples A/B
against `floor_stock10_eriskii_q4.json` and `floor_base10_q8hybrid.json`.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any

SESSION_BIN = "/Users/tima/erisinky/target/release/inkling_session"
MODEL_PATH = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf"
DSPARK_PATH = "/Users/tima/erisinky/models/varloop-mtp.safetensors"
SHERIFF_ADAPTER = "/Users/tima/erisinky-wt/exp-lab/lab/results/oracle_sheriff_v2.ilora"
ORACLE_HOST_BIN = "/Users/tima/.local/bin/onto-oracle"
ORACLE_LINUX_AMD64 = "/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench/bin/onto-oracle-linux-amd64"
ORACLE_LINUX_ARM64 = "/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench/bin/onto-oracle-linux-arm64"
LB2_ROOT = Path("/Users/tima/erisinky-wt/exp-lab/lab/livebench2/tasks")
DEEPSWE_ROOT = Path("/Users/tima/erisinky-wt/exp-lab/lab/deep-swe/tasks")
SWE6_BASE = Path("/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench/swe6_baseline")

DEFAULT_POLICY = "4L+ws5p+dspark+loopcd:0.25+coda:5.0+l17_ctrl:0.0:0.0:0.985:4096:0:4:512:64"

TOOL_DEFS = [
    {
        "description": "Read a file (or 1-indexed line range) with line numbers. Do NOT call on files already listed as MOUNTED IN KV.",
        "name": "read_file",
        "parameters": {
            "properties": {
                "end_line": {"type": "integer"},
                "path": {"type": "string"},
                "start_line": {"type": "integer"},
            },
            "required": ["path"],
            "type": "object",
        },
        "type": "function",
    },
    {
        "description": "Edit an existing file by replacing an exact unique contiguous substring old_text with new_text.",
        "name": "edit_file",
        "parameters": {
            "properties": {
                "new_text": {"type": "string"},
                "old_text": {"type": "string"},
                "path": {"type": "string"},
            },
            "required": ["path", "old_text", "new_text"],
            "type": "object",
        },
        "type": "function",
    },
    {
        "description": "Write or overwrite a complete file cleanly (creates parent directories).",
        "name": "write_file",
        "parameters": {
            "properties": {"content": {"type": "string"}, "path": {"type": "string"}},
            "required": ["path", "content"],
            "type": "object",
        },
        "type": "function",
    },
    {
        "description": "Execute a bash command inside the workspace and return exit code, stdout, and stderr.",
        "name": "bash",
        "parameters": {
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
            "type": "object",
        },
        "type": "function",
    },
    {
        "description": (
            "Run full 4-verb `onto-oracle v0.11.5` (`init`, `ask`, `note`, `check`) against `/tmp/onto.state`.\n"
            "Subcommands (omit binary name):\n"
            "  ask status                      -> live vault dashboard + VERDICT (TAINTED|UNTAINTED)\n"
            "  ask <file_or_sym> [--budget N]  -> <600t worker packet + callers/callees/blast radius\n"
            "  ask locks | ask plan | ask assumptions | ask diff --base <ref>\n"
            "  note @id = bug|invariant|constraint|assumption|plan(\"desc\", file:L#)\n"
            "  note @a -guards-> @b  (edges: -guards->, -causes->, -proves->, -supersedes->, -contradicts->)\n"
            "  check --cmd \"<test_cmd>\" [--nodes a,b] [--expect-red] [--mutate <file>]"
        ),
        "name": "onto_oracle",
        "parameters": {
            "properties": {
                "args": {
                    "description": "Subcommand without binary name, e.g. `ask <file>`, `ask locks`, `ask assumptions`, `note @b1 = bug(\"desc\", file:L10)`, `check --nodes inv1 --cmd \"pytest -q\"`",
                    "type": "string",
                }
            },
            "required": ["args"],
            "type": "object",
        },
        "type": "function",
    },
]

TOOL_DECLARE_STR = f"<|message_system|>tool_declare<|content_xml|>{json.dumps(TOOL_DEFS, separators=(',', ':'))}<|end_message|>"

COUNCIL_7_SKEPTICS_SLAB = """[7-SKEPTIC ADVERSARIAL AUDIT LENSES]
1. SPEC_COMPLETENESS & EXACT_OUTPUTS: Re-read EVERY sentence, return shape, flag, option, and concrete input/output example in the task spec verbatim. Check for half-implemented clauses, dropped helper/wrapper entry points, shorthand vs canonical forms, or ungrounded shortcuts (e.g., early returns on zero/empty/boundary inputs not explicitly required by the spec).
2. PUBLIC_API_BOUNDARY_LEAKS: Check whether a core invariant is enforced ONLY in a high-level caller while a standalone public leaf API/builder receiving the same inputs or context can be called directly without that invariant holding.
3. CONCURRENCY_ORDERING: Audit every lock, condition variable, event, channel, queue, or background worker. Check visibility/acknowledgment ordering under out-of-order completion, atomic publication, lock acquisition order (deadlock/re-entrancy), and clean shutdown/drain.
4. BOUNDARY_FSM & RESOURCE_LIMITS: Audit off-by-one comparisons (`<` vs `<=`), empty/nil/zero/max inputs, multi-step or re-entrant state transitions, duplicate/out-of-order/malformed records, and memory/storage retention bounds.
5. UNTOUCHED_SIBLINGS & CALLERS: Inspect UNTOUCHED CORE FILES — did the builder skip a sibling module, wrapper, public entry point, or caller that shares the same contract?
6. ISOLATION_DETACH & COMPATIBILITY: Verify public read/snapshot/copy views detach mutable state cleanly, preserve existing public signatures/types/defaults, and avoid forbidden imports or side effects.
7. PROOF_OBLIGATIONS & ADVERSARIAL_TESTS: Do NOT trust happy-path smoke tests or compilation alone. Every `[SORRY]` or `[STALE]` item in `ASSUMPTIONS & AXIOM AUDIT` is unproved — produce a concrete failing counterexample if ANY invariant is violated or untested."""

SYS_PRE_SHERIFF = """You are the Pre-Build Plan Sheriff. Audit a developer's ontology DAG plan against the task specification, lock surface, and repository symbol map BEFORE coding begins.
NO TOOLS ARE AVAILABLE. Do NOT attempt to run commands, read files, or invoke any tool — everything you need is in the prompt below.
Check strictly for: (1) missing files/callers that must also be updated, (2) missed spec clauses or edge cases, (3) illegal imports or concurrency/locking traps, (4) PUBLIC-API BOUNDARY LEAKS: invariants enforced ONLY in a caller when a standalone public leaf API receives the same state/context and can be unit-tested directly.
Reply in plain text with EXACTLY 3 lines:
STATUS: GREEN | RED
MISSING: <concrete missing file/clause/invariant/boundary leak, or NONE>
ACTION: <1-sentence concrete instruction for the builder, or NONE>"""

SYS_POST_SHERIFF = """You are the Post-Build Diff Sheriff armed with the 7-Skeptic Adversarial Audit Lenses. Audit the diff, untouched sibling files, `onto-oracle` assumptions audit, and test output against the task specification.
NO TOOLS ARE AVAILABLE. Do NOT attempt to explore the repo or invoke any tool — everything you need is in the prompt below.
Do NOT rubber-stamp GREEN just because local smoke tests passed. If ANY spec clause, edge case, concurrency invariant, or untouched sibling file is broken or unproved, output RED with a concrete failing counterexample!
Reply in plain text with EXACTLY 3 lines:
STATUS: GREEN | RED
FINDING: <concrete defect with file/symbol and counterexample, or NONE>
ACTION: <1-sentence fix instruction for the builder, or NONE>"""


class InklingDaemon:
    def __init__(self, ctx: int = 40960, policy: str = DEFAULT_POLICY, sheriff_adapter: str = SHERIFF_ADAPTER, zrk_dir: str = "/tmp/inkling_zrk_shared"):
        cmd = [
            SESSION_BIN,
            "--model", MODEL_PATH,
            "--dspark", DSPARK_PATH,
            "--ctx", str(ctx),
            "--policy", policy,
            "--zrk-dir", zrk_dir,
            "--zrk-mb", "2048",
        ]
        if sheriff_adapter and Path(sheriff_adapter).exists():
            cmd += ["--sheriff-adapter", sheriff_adapter]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        ready = self.proc.stdout.readline().strip()
        if not ready.startswith("READY"):
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"inkling_session failed to start: {ready}\n{err}")
        print(f"[daemon] {ready}", flush=True)

    def _cmd(self, line: str) -> dict[str, str]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if resp.startswith("ERR "):
            raise RuntimeError(f"daemon error on `{line[:60]}`: {resp}")
        out: dict[str, str] = {"_raw": resp}
        for tok in resp.split()[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                out[k] = v
        return out

    def new_session(self, ctx: int) -> int:
        return int(self._cmd(f"NEW_SESSION ctx={ctx}")["id"])

    def fork_session(self, from_id: int, ctx: int) -> tuple[int, float]:
        r = self._cmd(f"FORK_SESSION from={from_id} ctx={ctx}")
        return int(r["id"]), float(r.get("copy_ms", 0.0))

    def drop_session(self, sid: int) -> None:
        self._cmd(f"DROP_SESSION id={sid}")

    def feed(self, sid: int, text: str, pack_loops: int = 0, sheriff: bool = False) -> dict[str, Any]:
        b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        r = self._cmd(f"FEED id={sid} pack_loops={pack_loops} sheriff={1 if sheriff else 0} text_b64={b64}")
        return {
            "fed": int(r.get("fed", 0)),
            "pasted": int(r.get("pasted", 0)),
            "packed": int(r.get("packed", 0)),
            "stored": int(r.get("stored", 0)),
            "prefilled": int(r.get("prefilled", 0)),
            "ms": float(r.get("ms", 0.0)),
        }

    def generate(
        self,
        sid: int,
        max_tokens: int = 2048,
        temp: float = 0.6,
        loops: int = 4,
        burst_5l: int = 0,
        sheriff: bool = False,
        seed: int = 42,
    ) -> dict[str, Any]:
        r = self._cmd(
            f"GEN id={sid} max_tokens={max_tokens} temp={temp} loops={loops} "
            f"burst_5l={burst_5l} sheriff={1 if sheriff else 0} seed={seed}"
        )
        txt = base64.b64decode(r.get("text_b64", "")).decode("utf-8", errors="replace")
        return {
            "text": txt,
            "toks": int(r.get("toks", 0)),
            "wall_ms": float(r.get("wall_ms", 0.0)),
            "tok_s": float(r.get("tok_s", 0.0)),
            "fed": int(r.get("fed", 0)),
            "burst5l": int(r.get("burst5l", 0)),
            "drops": int(r.get("drops", 0)),
            "spikes": int(r.get("spikes", 0)),
            "wb": int(r.get("wb", 0)),
        }

    def fresh_tool(self, sid: int) -> None:
        self._cmd(f"FRESH_TOOL id={sid}")

    def snap(self, sid: int) -> int:
        return int(self._cmd(f"SNAP id={sid}")["snap"])

    def restore(self, snap_id: int) -> int:
        return int(self._cmd(f"RESTORE snap={snap_id}")["fed"])

    def close(self) -> None:
        try:
            self._cmd("QUIT")
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            pass


def parse_native_turn(raw: str) -> tuple[list[tuple[str, dict[str, Any]]], str, bool]:
    calls: list[tuple[str, dict[str, Any]]] = []
    malformed = False
    body = raw.split("<|content_model_end_sampling|>", 1)[0]
    pat = re.compile(r"(?:<\|message_model\|>)?([a-zA-Z0-9_-]*)<\|content_invoke_tool_json\|>(.*?)(?:<\|end_message\|>|$)", re.S)
    for m in pat.finditer(body):
        prefix_name = m.group(1).strip()
        jtxt = m.group(2).strip()
        try:
            try:
                obj = json.loads(jtxt)
            except Exception:
                # Auto-repair 1..2 missing trailing closing braces on nested tool JSON (e.g. {"args":{"args":"..."}})
                open_diff = jtxt.count("{") - jtxt.count("}")
                if 1 <= open_diff <= 2:
                    obj = json.loads(jtxt + ("}" * open_diff))
                else:
                    raise
            if isinstance(obj, dict):
                if prefix_name and "name" not in obj:
                    calls.append((prefix_name, obj))
                elif "name" in obj:
                    tname = str(obj["name"])
                    targs = obj.get("args") or obj.get("arguments") or obj.get("parameters") or {}
                    if isinstance(targs, str):
                        try:
                            targs = json.loads(targs)
                        except Exception:
                            targs = {"command": targs}
                    while isinstance(targs, dict) and set(targs.keys()) == {"args"} and isinstance(targs["args"], dict):
                        targs = targs["args"]
                    calls.append((tname, targs if isinstance(targs, dict) else {}))
                else:
                    malformed = True
            else:
                malformed = True
        except Exception:
            malformed = True
    tm = re.findall(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|$)", body, re.S)
    final_txt = "\n".join(x.strip() for x in tm if x.strip()) if tm else ""
    return calls, final_txt, malformed


class LocalWorkspace:
    def __init__(self, workdir: Path, oracle_state: Path):
        self.workdir = workdir
        self.oracle_state = oracle_state

    def canon(self, p: str) -> str:
        p = p.strip()
        if p.startswith("/app/"):
            p = p[len("/app/"):]
        return str(Path(p.lstrip("/")))

    def _resolve(self, p: str) -> Path:
        return (self.workdir / self.canon(p)).resolve()

    def list_source_files(self) -> list[tuple[str, int]]:
        exts = {".py", ".go", ".rs", ".cc", ".cpp", ".c", ".h", ".hpp", ".ts", ".tsx", ".js", ".toml", ".txt", ".md"}
        skip_dirs = {".git", "node_modules", "__pycache__", ".venv", "dist", "build", "target", ".pytest_cache"}
        out: list[tuple[str, int]] = []
        for root, dirs, files in os.walk(self.workdir):
            dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".")]
            for fn in files:
                p = Path(root) / fn
                if p.suffix.lower() in exts or fn in ("Makefile", "Dockerfile"):
                    try:
                        sz = p.stat().st_size
                        if 0 < sz <= 120_000:
                            out.append((str(p.relative_to(self.workdir)), sz))
                    except OSError:
                        pass
        return out

    def read_raw(self, rel: str) -> str:
        fp = self._resolve(rel)
        return fp.read_text(errors="replace") if fp.exists() and fp.is_file() else ""

    def read_file(self, path: str, start_line: int | None = None, end_line: int | None = None) -> str:
        fp = self._resolve(path)
        if not fp.exists() or not fp.is_file():
            return f"[ERR: file not found: {path}]"
        lines = fp.read_text(errors="replace").splitlines()
        s = max(1, int(start_line or 1))
        e = min(len(lines), int(end_line or min(len(lines), s + 299)))
        body = "\n".join(f"{i}: {lines[i-1]}" for i in range(s, e + 1))
        return f"[FILE {self.canon(path)} lines {s}..{e} of {len(lines)}]\n{body[:9000]}"

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        fp = self._resolve(path)
        if not fp.exists():
            return f"[ERR: file not found: {path}]"
        cur = fp.read_text(errors="replace")
        cnt = cur.count(old_text)
        if cnt == 0:
            return f"[ERR: old_text not found in {path}]"
        if cnt > 1:
            return f"[ERR: old_text matched {cnt} times in {path}; include more context]"
        fp.write_text(cur.replace(old_text, new_text, 1))
        return f"[edited {self.canon(path)}: {len(old_text)} -> {len(new_text)} chars]"

    def write_file(self, path: str, content: str) -> str:
        fp = self._resolve(path)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content)
        return f"[wrote {self.canon(path)} ({len(content)} bytes, {content.count(chr(10))} lines)]"

    def bash(self, cmd: str, timeout: int = 90) -> str:
        env = os.environ.copy()
        env["PATH"] = f"/Users/tima/.local/bin:{env.get('PATH', '')}"
        try:
            p = subprocess.run(["bash", "-lc", cmd], cwd=str(self.workdir), env=env, capture_output=True, text=True, timeout=timeout)
            out = (p.stdout + ("\n[stderr]\n" + p.stderr if p.stderr.strip() else "")).strip()
            return f"[exit={p.returncode}]\n{out[:4500]}"
        except subprocess.TimeoutExpired:
            return f"[TIMEOUT after {timeout}s]"

    def onto_oracle(self, args_str: str) -> str:
        a = re.sub(r"^onto-oracle\s+", "", args_str.strip())
        if a.startswith("note "):
            rest = a[len("note "):].strip()
            if rest and not (rest.startswith("'") or rest.startswith('"')):
                a = "note " + shlex.quote(rest)
        return self.bash(f"{ORACLE_HOST_BIN} --state {self.oracle_state} {a}", timeout=90)


class DockerWorkspace:
    def __init__(self, cid: str):
        self.cid = cid

    def canon(self, p: str) -> str:
        p = p.strip()
        if p.startswith("/app/"):
            p = p[len("/app/"):]
        return str(Path(p.lstrip("/")))

    def list_source_files(self) -> list[tuple[str, int]]:
        py = (
            "import os, json; from pathlib import Path; "
            "exts={'.py','.go','.rs','.cc','.cpp','.c','.h','.hpp','.ts','.tsx','.js','.toml','.txt'}; "
            "skip={'.git','node_modules','__pycache__','.venv','dist','build','target','.pytest_cache','vendor'}; "
            "out=[]\n"
            "for r,ds,fs in os.walk('/app'):\n"
            "  ds[:]=[d for d in ds if d not in skip and not d.startswith('.')]\n"
            "  for f in fs:\n"
            "    p=Path(r)/f\n"
            "    if p.suffix.lower() in exts or f in ('Makefile',):\n"
            "      try:\n"
            "        sz=p.stat().st_size\n"
            "        if 0<sz<=120000: out.append((str(p.relative_to('/app')), sz))\n"
            "      except OSError: pass\n"
            "print(json.dumps(out))"
        )
        p = subprocess.run(["docker", "exec", self.cid, "python3", "-c", py], capture_output=True, text=True, timeout=30)
        try:
            return [(x[0], int(x[1])) for x in json.loads(p.stdout)]
        except Exception:
            return []

    def read_raw(self, rel: str) -> str:
        c = self.canon(rel)
        p = subprocess.run(["docker", "exec", self.cid, "cat", f"/app/{c}"], capture_output=True, text=True, timeout=20)
        return p.stdout if p.returncode == 0 else ""

    def read_file(self, path: str, start_line: int | None = None, end_line: int | None = None) -> str:
        rel = self.canon(path)
        s = max(1, int(start_line or 1))
        e = int(end_line or (s + 299))
        cmd = (
            "python3 -c 'import sys; ls=open(sys.argv[1], errors=\"replace\").read().splitlines(); "
            "s=int(sys.argv[2]); e=min(len(ls),int(sys.argv[3])); "
            "print(f\"[FILE {sys.argv[1]} lines {s}..{e} of {len(ls)}]\"); "
            "print(\"\\n\".join(f\"{i}: {ls[i-1]}\" for i in range(s,e+1)))' "
            f"{json.dumps(rel)} {s} {e}"
        )
        return self.bash(cmd, timeout=30)

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        rel = self.canon(path)
        payload = json.dumps({"path": rel, "old": old_text, "new": new_text})
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            tf.write(payload)
            tmp = tf.name
        try:
            subprocess.run(["docker", "cp", tmp, f"{self.cid}:/tmp/_edit.json"], capture_output=True, check=True)
            py = (
                "import json, pathlib; d=json.load(open('/tmp/_edit.json')); p=pathlib.Path('/app')/d['path']; "
                "assert p.exists(), 'file not found'; cur=p.read_text(errors='replace'); c=cur.count(d['old']); "
                "assert c==1, f'old_text matched {c} times'; p.write_text(cur.replace(d['old'], d['new'], 1)); "
                "print(f\"[edited {d['path']}: {len(d['old'])} -> {len(d['new'])} chars]\")"
            )
            return self.bash(f"python3 -c {json.dumps(py)}", timeout=30)
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    def write_file(self, path: str, content: str) -> str:
        rel = self.canon(path)
        with tempfile.NamedTemporaryFile("w", delete=False) as tf:
            tf.write(content)
            tmp = tf.name
        try:
            parent = str(Path("/app") / rel).rsplit("/", 1)[0]
            subprocess.run(["docker", "exec", self.cid, "mkdir", "-p", parent], capture_output=True, timeout=15)
            p = subprocess.run(["docker", "cp", tmp, f"{self.cid}:/app/{rel}"], capture_output=True, text=True, timeout=15)
            if p.returncode != 0:
                return f"[ERR docker cp: {p.stderr.strip()}]"
            return f"[wrote {rel} ({len(content)} bytes, {content.count(chr(10))} lines)]"
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    def bash(self, cmd: str, timeout: int = 120) -> str:
        try:
            p = subprocess.run(["docker", "exec", "-w", "/app", self.cid, "bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
            out = (p.stdout + ("\n[stderr]\n" + p.stderr if p.stderr.strip() else "")).strip()
            return f"[exit={p.returncode}]\n{out[:4500]}"
        except subprocess.TimeoutExpired:
            return f"[TIMEOUT after {timeout}s]"

    def onto_oracle(self, args_str: str) -> str:
        a = re.sub(r"^onto-oracle\s+", "", args_str.strip())
        if a.startswith("note "):
            rest = a[len("note "):].strip()
            if rest and not (rest.startswith("'") or rest.startswith('"')):
                a = "note " + shlex.quote(rest)
        return self.bash(f"/usr/local/bin/onto-oracle --state /tmp/onto.state {a}", timeout=120)

    def onto_note_blob(self, dsl_blob: str) -> str:
        if not dsl_blob.strip():
            return "[exit=0]\n(empty)"
        p = subprocess.run(
            ["docker", "exec", "-i", "-w", "/app", self.cid, "/usr/local/bin/onto-oracle", "--state", "/tmp/onto.state", "note", "-"],
            input=dsl_blob, capture_output=True, text=True, timeout=60,
        )
        out = (p.stdout + ("\n[stderr]\n" + p.stderr if p.stderr.strip() else "")).strip()
        return f"[exit={p.returncode}]\n{out[:4500]}"


def select_relevant_files(ws: Any, instruction: str, max_bytes: int = 58_000, max_files: int = 10) -> list[tuple[str, str]]:
    """Deterministic Oracle-guided file selector (<= ~16K-18K tok cap, non-empty fallback for giant repos)."""
    all_files = ws.list_source_files()
    if not all_files:
        return []
    # Extract identifier/path tokens from instruction
    words = set(w.lower() for w in re.findall(r"[A-Za-z_][A-Za-z0-9_./-]{2,}", instruction))
    stop = {"the", "and", "for", "with", "that", "this", "from", "should", "must", "will", "when", "into", "have", "each", "file", "code", "test", "tests", "return", "function", "method", "class", "type", "value", "string", "true", "false"}
    keys = words - stop
    explicit_paths = set(re.findall(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.[A-Za-z0-9]+", instruction))

    scored: list[tuple[float, str, int]] = []
    for rel, sz in all_files:
        low = rel.lower()
        score = 0.0
        if rel in explicit_paths or any(low.endswith(ep.lower()) for ep in explicit_paths):
            score += 50.0
        parts = set(re.findall(r"[a-z0-9]+", low))
        overlap = len(parts & keys)
        score += overlap * 6.0
        # Prefer core implementation files over giant test fixtures/docs, except crash_report/Makefile
        if low.endswith(("crash_report.txt", "makefile", "go.mod", "pyproject.toml")):
            score += 8.0
        if any(seg in low for seg in ("/test", "test_", "_test.", ".spec.", ".test.")):
            score -= 2.5
        if any(seg in low for seg in ("examples/", "docs/", "benchmarks/", "fixtures/")):
            score -= 5.0
        # Slight preference for concise readable files when tied
        if sz < 25_000:
            score += 1.5
        elif sz > 60_000:
            score -= 2.0
        scored.append((score, rel, sz))

    scored.sort(key=lambda x: (-x[0], x[2], x[1]))

    selected: list[tuple[str, str]] = []
    total_b = 0
    for sc, rel, sz in scored:
        if len(selected) >= max_files:
            break
        if total_b + sz > max_bytes and selected:
            continue
        content = ws.read_raw(rel)
        if not content:
            continue
        # Cap individual giant file at 18 KB so one file never starves sibling files
        if len(content) > 18_000:
            content = content[:18_000] + "\n... [truncated; use read_file with start_line for remainder]"
        selected.append((rel, content))
        total_b += len(content)
    return selected


def run_ephemeral_sheriff(
    daemon: InklingDaemon,
    sys_prompt: str,
    user_prompt: str,
    label: str,
    seed: int = 42,
    mount_council_slab: bool = False,
) -> tuple[str, str, float]:
    """Run Spot-1 or Spot-2 Sheriff in an isolated 24K session (clean Q8_HYBRID 4L Base + optional 1L .zrk Council Slab)."""
    sid = daemon.new_session(24576 if mount_council_slab else 16384)
    try:
        sys_msg = f"<|message_system|><|content_text|>Thinking effort level: 0.35\n{sys_prompt}<|end_message|>"
        daemon.feed(sid, sys_msg, pack_loops=0, sheriff=False)
        if mount_council_slab:
            # Mount the 7-Skeptic Council Lens Slab via 1L .zrk Zero-RoPE cache!
            daemon.feed(sid, f"<|message_user|><|content_text|>{COUNCIL_7_SKEPTICS_SLAB}<|end_message|>", pack_loops=1, sheriff=False)
        user_msg = f"<|message_user|><|content_text|>{user_prompt[:20000]}<|end_message|><|message_model|>"
        daemon.feed(sid, user_msg, pack_loops=0, sheriff=False)
        g = daemon.generate(sid, max_tokens=4096, temp=0.2, loops=4, burst_5l=16, sheriff=False, seed=seed)
        _, txt, _ = parse_native_turn(g["text"])
        if not txt or not re.search(r"STATUS:\s*(GREEN|RED)", txt, re.I):
            daemon.feed(
                sid,
                "\nSTOP THINKING. No tools are available and I have all context needed. Outputting my exact 3-line verdict now.<|content_text|>STATUS: ",
                pack_loops=0,
                sheriff=False,
            )
            g2 = daemon.generate(sid, max_tokens=512, temp=0.2, loops=4, burst_5l=0, sheriff=False, seed=seed + 1)
            _, txt2, _ = parse_native_turn(g2["text"])
            tail = (txt2 or g2["text"].split("<|content_text|>")[-1].split("<|end_message|>")[0]).strip()
            txt = f"STATUS: {tail}" if not tail.upper().startswith("STATUS:") else tail
        if not txt:
            txt = g["text"].split("<|content_text|>")[-1].split("<|end_message|>")[0].strip()
        m = re.search(r"STATUS:\s*(GREEN|RED)", txt, re.I)
        status = m.group(1).upper() if m else "UNKNOWN"
        first_line = txt.replace("\n", " | ")[:140]
        print(f"  [sheriff:{label}] status={status} ({g['toks']}t @ {g['tok_s']:.1f} t/s, {g['wall_ms']:.0f}ms) :: {first_line}", flush=True)
        return status, txt[:900], g["wall_ms"]
    finally:
        daemon.drop_session(sid)


def compress_bash_l1(out: str, limit: int = 2800) -> str:
    """L1 summary for verbose bash/test logs: keep head + error/FAIL lines + tail to keep KV lean."""
    if len(out) <= limit:
        return out
    lines = out.splitlines()
    head = lines[:18]
    tail = lines[-28:]
    errs = [ln for ln in lines[18:-28] if re.search(r"FAIL|ERROR|Error|Assertion|panic:|undefined:|cannot |Traceback|TAINT", ln)][:20]
    mid = ["... [L1 compressed middle lines; key diagnostics below] ..."] + errs + ["... [tail] ..."]
    joined = "\n".join(head + mid + tail)
    return joined[:limit]


def probe_env_and_smoke(ws: Any) -> tuple[str, str]:
    """Deterministic Turn-0 env & test-runner probe (zero LLM turns wasted guessing runners)."""
    probe = ws.bash(
        "echo PWD=$(pwd); "
        "for f in go.mod Makefile Cargo.toml pyproject.toml package.json setup.py; do [ -f \"$f\" ] && echo FOUND:$f; done; "
        "for c in go pytest python3 make cargo pnpm npm; do command -v $c >/dev/null 2>&1 && echo BIN:$c; done"
    )
    smoke_cmd = ""
    if "FOUND:go.mod" in probe and "BIN:go" in probe:
        smoke_cmd = "go build ./..."
    elif "FOUND:Makefile" in probe and "BIN:make" in probe:
        smoke_cmd = "make -j2"
    elif "FOUND:Cargo.toml" in probe and "BIN:cargo" in probe:
        smoke_cmd = "cargo check"
    elif "BIN:python3" in probe:
        smoke_cmd = "python3 -m py_compile *.py 2>&1 || find . -maxdepth 2 -name '*.py' -not -path './.*' -exec python3 -m py_compile {} +"
    return probe[:600], smoke_cmd


def build_full_coverage_diff(
    ws: Any,
    is_git_repo: bool,
    mounted_files: list[tuple[str, str]],
    max_chars: int = 12000,
    base_commit: str = "HEAD",
) -> tuple[str, str, list[str]]:
    """Delegate balanced per-file diff + UNTOUCHED_CORE_FILES natively to Rust `onto-oracle v0.11.5 ask diff`."""
    ref = base_commit or "HEAD"
    raw = ws.onto_oracle(f"ask diff --base {shlex.quote(ref)} --budget {max_chars}")
    untouched: list[str] = []
    m_un = re.search(r"UNTOUCHED_CORE_FILES:\s*(\[[^\n]*\])", raw)
    if m_un:
        try:
            untouched = [str(x) for x in json.loads(m_un.group(1))]
        except Exception:
            untouched = []
    if is_git_repo:
        stat = ws.bash(f"git diff --stat {shlex.quote(ref)} 2>/dev/null || git diff --stat HEAD 2>/dev/null || true")
        diff_txt = raw[:max_chars]
    else:
        stat = ws.bash("diff -rq --exclude=.git --exclude=__pycache__ --exclude='*.o' --exclude='*.pyc' /tmp/_orig_snap . 2>/dev/null | head -n 30 || true")
        udiff = ws.bash(
            f"diff -ruN --exclude=.git --exclude=__pycache__ --exclude='*.o' --exclude='*.pyc' /tmp/_orig_snap . 2>/dev/null | head -c {max_chars} || true"
        )
        diff_txt = udiff if len(udiff.splitlines()) > 3 else raw[:max_chars]
    if not untouched and mounted_files:
        m_mod = re.search(r"MODIFIED_FILES:\s*(\[[^\n]*\])", raw)
        mod_set = set(json.loads(m_mod.group(1))) if m_mod else set()
        untouched = [rel for rel, _ in mounted_files if rel not in mod_set and not any(t in rel.lower() for t in ("test", "crash_report", "makefile"))]
    return stat[:1500], diff_txt, untouched


CODEX_BIN = "/Users/tima/.local/bin/codex"


def _parse_spec_json_or_dsl(raw: str, mounted_paths: list[str]) -> dict[str, Any]:
    """Parse structured JSON (`dsl_notes` + `file_contracts`) or fallback to raw `@id = kind(...)` DSL lines."""
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and (obj.get("dsl_notes") or obj.get("file_contracts")):
                return obj
        except Exception:
            pass
    # Fallback: extract raw `@id = kind(...)` and edge lines
    dsl_lines = [
        ln.strip()
        for ln in raw.splitlines()
        if re.match(r"^@[A-Za-z0-9_]+\s*(=|-[a-z_]+->)", ln.strip())
    ]
    return {"summary": "", "global_invariants": [], "dsl_notes": dsl_lines, "file_contracts": {}}


def generate_astra_spec_onto(
    task_id: str,
    instruction: str,
    mounted_files: list[tuple[str, str]],
    o_init: str,
    o_locks: str,
    cache_dir: Path,
    refresh: bool = False,
) -> dict[str, Any]:
    """1:1 Factorization Spec-Planner via cloud Astra (`codex exec`, Spec-Only, 0 code edits!)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    spec_path = cache_dir / f"{task_id}.spec.json"
    if spec_path.exists() and not refresh:
        print(f"  [ASTRA-SPEC {task_id}] reusing cached frozen spec: {spec_path}", flush=True)
        return json.loads(spec_path.read_text())

    dump_parts = []
    for rel, content in mounted_files:
        numbered = "\n".join(f"{i+1}: {ln}" for i, ln in enumerate(content.splitlines()))
        dump_parts.append(f"=== FILE: {rel} ===\n{numbered}")
    repo_dump = "\n\n".join(dump_parts)[:95_000]
    file_list = ", ".join(rel for rel, _ in mounted_files)

    prompt = f"""You are the Architect producing ONLY a formal, exact, unambiguous `onto-oracle v0.11.5` specification and per-file implementation contract for `{task_id}` so that small local builder models can implement the fix cleanly on try=0 without guessing.

DO NOT write full replacement files — instead produce:
1. 15 to 25 grounded `onto-oracle` DSL notes (`@b_*` bugs, `@inv_*` invariants, `@c_*` constraints, `@a_*` assumptions that must be verified against code, `@p_*` per-file implementation plans, plus causal edges like `@p_1 -guards-> @inv_1` or `@b_1 -causes-> @inv_1`) anchored to exact `rel/path:L#` lines from the files below.
2. A crisp per-file contract dictionary keyed by exact relative path from [{file_list}] specifying EXACTLY:
   - exact struct/class/function signatures & return shapes (matching existing callers & tests — zero breaking API changes!),
   - exact lock acquisition order, concurrency/durability/ordering invariants, and isolation/detachment rules (no forbidden new external/stdlib imports!),
   - EVERY subtle boundary/edge case (zero/empty/nil inputs, shorthand vs canonical forms, out-of-order or concurrent interleavings, duplicate/malformed inputs, resource/retention budgets, and public-API boundaries — never invent an ungrounded shortcut without recording an explicit `@a_* = assumption(...)` node).

Output ONLY valid JSON with keys:
  "summary": "...",
  "global_invariants": ["..."],
  "dsl_notes": ["@b_1 = bug(\\"...\\", file.ext:L10)", "@inv_1 = invariant(\\"...\\", file.ext:L20)", "@p_1 = plan(\\"...\\", file.ext:L1)", "@p_1 -guards-> @inv_1"],
  "file_contracts": {{"file.ext": "EXACT signatures, invariants, lock order, edge cases..."}}

=== TASK INSTRUCTION ({task_id}) ===
{instruction}

=== ONTO-ORACLE v0.11.5 INIT & LOCK SURFACE ===
{o_init[:2500]}
{o_locks[:2500]}

=== REPOSITORY FILES (LINE-NUMBERED) ===
{repo_dump}
"""
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=f"astra_spec_{task_id}_") as td:
        out_txt = Path(td) / "spec_out.txt"
        subprocess.run(
            [
                CODEX_BIN, "exec",
                "-c", 'model_reasoning_effort="high"',
                "--ephemeral",
                "--dangerously-bypass-approvals-and-sandbox",
                "--skip-git-repo-check",
                "-C", td,
                "-o", str(out_txt),
                "-",
            ],
            input=prompt, capture_output=True, text=True, timeout=600, check=True,
        )
        raw = out_txt.read_text().strip()
    spec = _parse_spec_json_or_dsl(raw, [rel for rel, _ in mounted_files])
    spec["task_id"] = task_id
    spec["spec_source"] = "astra"
    spec["gen_s"] = round(time.time() - t0, 2)
    spec_path.write_text(json.dumps(spec, indent=2))
    print(
        f"  [ASTRA-SPEC {task_id}] generated {len(spec.get('dsl_notes', []))} DSL notes + "
        f"{len(spec.get('file_contracts', {}))} file contracts in {spec['gen_s']}s -> {spec_path}",
        flush=True,
    )
    return spec


def extract_and_register_spec_onto(
    daemon: InklingDaemon,
    base_sid: int,
    task_id: str,
    instruction: str,
    file_list_str: str,
    mounted_files: list[tuple[str, str]],
    o_init: str,
    o_locks: str,
    ws: Any,
    seed: int,
    spec_source: str = "local",
    spec_cache_dir: Path = Path("/tmp/onto_spec_cache"),
    refresh_spec: bool = False,
) -> tuple[int, str, str, dict[str, str]]:
    """Stage 2.5 (1:1 spec.onto Parity): Build grounded `@b_*/@inv_*/@c_*/@a_*/@p_*` proof graph + per-file contracts.

    - `spec_source == "astra"`: Cloud Astra generates Spec-Only `spec.onto` (0 code edits); local Inkling executes it.
    - `spec_source == "local"`: Forks `base_sid` (full mounted files in KV!) to emit the exact same 1:1 `spec.onto` schema.
    - Delegates lock-hotspot & uncovered-sibling DAG construction natively to Rust `onto-oracle v0.11.5 ask plan --json`.
    """
    mounted_paths = [rel for rel, _ in mounted_files]
    if spec_source == "astra":
        spec = generate_astra_spec_onto(task_id, instruction, mounted_files, o_init, o_locks, spec_cache_dir, refresh=refresh_spec)
    else:
        spec_sid, _ = daemon.fork_session(base_sid, 24576)
        try:
            prompt = (
                "<|message_user|><|content_text|>[STAGE 2.5 FORMAL SPEC-PLANNER — NO TOOLS, SPEC ONLY]\n"
                "All core repository files are ALREADY mounted above with exact line numbers.\n"
                "Produce ONLY valid JSON matching the exact `onto-oracle v0.11.5` specification schema:\n"
                "{\n"
                '  "summary": "1-2 sentence root-cause summary",\n'
                '  "global_invariants": ["..."],\n'
                '  "dsl_notes": [\n'
                '    "@b_1 = bug(\\"exact bug\\", rel/path:L10)",\n'
                '    "@inv_1 = invariant(\\"falsifiable invariant + edge case\\", rel/path:L20)",\n'
                '    "@c_1 = constraint(\\"API/import/lock constraint\\", rel/path:L1)",\n'
                '    "@p_1 = plan(\\"concrete per-file edit contract\\", rel/path:L1)",\n'
                '    "@p_1 -guards-> @inv_1"\n'
                "  ],\n"
                '  "file_contracts": {"rel/path": "Exact signatures, lock ordering, and edge cases to satisfy"}\n'
                "}\n"
                f"Generate 10 to 20 grounded DSL notes across ALL required files in [{file_list_str}], including concurrency/lock files, public-API boundaries, and boundary edge cases (zero/empty/nil inputs, out-of-order interleavings, isolation). Record any non-verbatim spec assumption explicitly as `@a_* = assumption(...)`.\n"
                "Output ONLY the JSON object.<|end_message|><|message_model|>"
            )
            daemon.feed(spec_sid, prompt, pack_loops=0, sheriff=False)
            gi = daemon.generate(spec_sid, max_tokens=6144, temp=0.2, loops=4, burst_5l=16, sheriff=False, seed=seed + 17)
            _, raw_txt, _ = parse_native_turn(gi["text"])
            if not raw_txt or "dsl_notes" not in raw_txt:
                daemon.feed(spec_sid, "\nOutput ONLY the valid JSON object now.<|content_text|>{", pack_loops=0, sheriff=False)
                gi2 = daemon.generate(spec_sid, max_tokens=4096, temp=0.2, loops=4, burst_5l=0, sheriff=False, seed=seed + 18)
                raw_txt = "{" + gi2["text"].split("<|end_message|>")[0]
            spec = _parse_spec_json_or_dsl(raw_txt, mounted_paths)
        finally:
            daemon.drop_session(spec_sid)

    dsl_notes = [str(x).strip() for x in spec.get("dsl_notes", []) if str(x).strip()]
    dsl_blob = "\n".join(dsl_notes)
    if hasattr(ws, "onto_note_blob"):
        note_out = ws.onto_note_blob(dsl_blob)
    else:
        out_lines = [ws.onto_oracle(f"note {ln}") for ln in dsl_notes]
        note_out = "\n".join(out_lines)
    registered = sum(1 for ln in note_out.splitlines() if ln.startswith(("NODE ", "EDGE ")))
    if registered == 0 and dsl_notes:
        # Line-by-line fallback if one malformed line aborted batch stdin
        for ln in dsl_notes:
            r = ws.onto_oracle(f"note {ln}")
            if "[exit=0]" in r and ("NODE " in r or "EDGE " in r):
                registered += 1

    plan_json_raw = ws.onto_oracle("ask plan --json")
    assumptions_txt = ws.onto_oracle("ask assumptions")
    file_contracts = {ws.canon(str(k)): str(v) for k, v in (spec.get("file_contracts") or {}).items()}
    print(
        f"  [ORACLE-SPEC {task_id} src={spec_source}] registered {registered}/{len(dsl_notes)} grounded DSL nodes/edges "
        f"+ {len(file_contracts)} file contracts into onto-oracle v0.11.5",
        flush=True,
    )
    return registered, plan_json_raw, assumptions_txt, file_contracts


def parse_oracle_dag_slices(plan_json_raw: str, max_slices: int = 5) -> list[dict[str, Any]]:
    """Parse bottom-up `imports`-DAG slices from `onto-oracle ask plan --json`, preserving exact DAG order with balanced adjacent merging."""
    m = re.search(r"(\[\s*\{.*\}\s*\])", plan_json_raw, re.S)
    if not m:
        return []
    try:
        raw_slices = json.loads(m.group(1))
    except Exception:
        return []
    if not isinstance(raw_slices, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for s in raw_slices:
        if not isinstance(s, dict):
            continue
        ed = [str(x).strip() for x in (s.get("editable") or []) if str(x).strip()]
        if not ed:
            continue
        cleaned.append(
            {
                "name": str(s.get("name") or f"s{len(cleaned)+1}"),
                "editable": ed,
                "readonly_deps": [str(x).strip() for x in (s.get("readonly_deps") or []) if str(x).strip()],
                "nodes": [str(x).strip() for x in (s.get("nodes") or []) if str(x).strip()],
                "rec_ctx": int(s.get("rec_ctx") or 24576),
                "est_prompt_toks": int(s.get("est_prompt_toks") or 2000),
            }
        )
    # Balanced adjacent merge in bottom-up DAG order: always merge the smallest combined-weight adjacent pair
    # so we NEVER collapse 8 core files into one giant tail dump slice!
    while len(cleaned) > max_slices:
        best_i = min(
            range(len(cleaned) - 1),
            key=lambda i: (
                len(cleaned[i]["editable"]) + len(cleaned[i + 1]["editable"]),
                len(cleaned[i]["nodes"]) + len(cleaned[i + 1]["nodes"]),
                cleaned[i]["est_prompt_toks"] + cleaned[i + 1]["est_prompt_toks"],
            ),
        )
        a = cleaned[best_i]
        b = cleaned.pop(best_i + 1)
        a["name"] = f"{a['name']}+{b['name']}"
        for f in b["editable"]:
            if f not in a["editable"]:
                a["editable"].append(f)
        for d in b["readonly_deps"]:
            if d not in a["readonly_deps"] and d not in a["editable"]:
                a["readonly_deps"].append(d)
        for n in b["nodes"]:
            if n not in a["nodes"]:
                a["nodes"].append(n)
        a["rec_ctx"] = max(a["rec_ctx"], b["rec_ctx"])
        a["est_prompt_toks"] += b["est_prompt_toks"]
    return cleaned


def run_forked_slice_phase(
    daemon: InklingDaemon,
    base_sid: int,
    task_id: str,
    instruction: str,
    file_list_str: str,
    mounted_files: list[tuple[str, str]],
    o_init: str,
    o_locks: str,
    smoke_cmd: str,
    is_git_repo: bool,
    ws: Any,
    files_in_kv: set[str],
    enable_sheriff: bool,
    seed: int,
    spec_source: str = "local",
    spec_cache_dir: Path = Path("/tmp/onto_spec_cache"),
    refresh_spec: bool = False,
) -> tuple[str, int, int, int, str, float, int, int]:
    """TRUE WIRED Stage 2.5 (1:1 spec.onto) -> Stage 3 (onto-oracle v0.11.5 ask plan --json DAG) -> Spot-1 Sheriff repair loop -> Stage 4 (FORK_SESSION + ask <file> packets + per-file contracts).

    Returns (summary_for_coordinator, total_writes, total_tools, n_slices_run, pre_sheriff_status, fork_copy_ms_total, n_invariants, slice_unwinds).
    """
    copy_ms_total = 0.0
    slice_unwinds = 0

    # STAGE 2.5: Encode full grounded spec.onto (@b_*/@inv_*/@c_*/@a_*/@p_* + per-file contracts) into onto-oracle v0.11.5!
    n_inv, plan_json_raw, assumptions_txt, file_contracts = extract_and_register_spec_onto(
        daemon, base_sid, task_id, instruction, file_list_str, mounted_files, o_init, o_locks, ws, seed,
        spec_source=spec_source, spec_cache_dir=spec_cache_dir, refresh_spec=refresh_spec,
    )
    dag_slices = parse_oracle_dag_slices(plan_json_raw, max_slices=5)
    plan_human = ws.onto_oracle("ask plan")

    pre_status = "SKIP"
    sheriff_note = ""
    if enable_sheriff:
        pre_status, txt1, _ = run_ephemeral_sheriff(
            daemon,
            SYS_PRE_SHERIFF,
            (
                f"TASK:\n{instruction[:5000]}\n\nMOUNTED FILES: {file_list_str}\n\n"
                f"ONTO-ORACLE LOCKS:\n{o_locks[:1500]}\n\n"
                f"ONTO-ORACLE DAG PLAN:\n{plan_human[:6000]}\n\n"
                f"ASSUMPTIONS & INVARIANTS:\n{assumptions_txt[:2000]}"
            ),
            "pre_build",
            seed=seed,
        )
        if pre_status == "RED":
            sheriff_note = f"\n[PRE-BUILD SHERIFF RED]\n{txt1}\n"
            if spec_source == "local":
                # Spot-1 Spec-Thickening Repair Pass: add missing @inv_* / @p_* nodes flagged by Sheriff BEFORE spawning builders!
                rep_sid, _ = daemon.fork_session(base_sid, 24576)
                try:
                    rep_p = (
                        f"<|message_user|><|content_text|>[SPOT-1 SPEC REPAIR]\n"
                        f"Pre-Build Sheriff flagged gaps in our `onto-oracle` plan:\n{txt1[:1500]}\n"
                        f"Current plan:\n{plan_human[:1500]}\n"
                        f"Output 2 to 6 additional `onto-oracle` DSL lines (`@inv_*`, `@p_*`, `@b_*`) anchored to exact `file:L#` to close these gaps. One DSL line per line.<|end_message|><|message_model|>"
                    )
                    daemon.feed(rep_sid, rep_p, pack_loops=0, sheriff=False)
                    gr = daemon.generate(rep_sid, max_tokens=2048, temp=0.2, loops=4, burst_5l=0, sheriff=False, seed=seed + 19)
                    _, rtxt, _ = parse_native_turn(gr["text"])
                    extra_dsl = "\n".join(ln.strip() for ln in (rtxt or gr["text"]).splitlines() if re.match(r"^@[A-Za-z0-9_]+\s*(=|-[a-z_]+->)", ln.strip()))
                    if extra_dsl and hasattr(ws, "onto_note_blob"):
                        rout = ws.onto_note_blob(extra_dsl)
                        added = sum(1 for ln in rout.splitlines() if ln.startswith(("NODE ", "EDGE ")))
                        if added > 0:
                            n_inv += added
                            plan_json_raw = ws.onto_oracle("ask plan --json")
                            assumptions_txt = ws.onto_oracle("ask assumptions")
                            dag_slices = parse_oracle_dag_slices(plan_json_raw, max_slices=5)
                            plan_human = ws.onto_oracle("ask plan")
                            print(f"  [SPEC-REPAIR {task_id}] added {added} DSL nodes from Spot-1 Sheriff feedback -> {len(dag_slices)} slices", flush=True)
                finally:
                    daemon.drop_session(rep_sid)

    if len(dag_slices) < 2:
        print(
            f"  [FORK {task_id}] onto-oracle DAG plan has {len(dag_slices)} slice(s) ({n_inv} DSL nodes) -> Coordinator with full oracle state",
            flush=True,
        )
        fc_txt = "\n".join(f"--- CONTRACT {k} ---\n{v}" for k, v in file_contracts.items())[:5000]
        coord_intro = (
            f"[ONTO-ORACLE v0.11.5 REGISTERED {n_inv} SPEC NODES (src={spec_source})]\n"
            f"{assumptions_txt[:2200]}\n{fc_txt}\n{sheriff_note}"
        )
        return coord_intro, 0, 0, 0, pre_status, copy_ms_total, n_inv, 0

    print(
        f"  [FORK {task_id}] spawning {len(dag_slices)} bottom-up DAG FORK_SESSION builders from onto-oracle ask plan (nodes={n_inv} src={spec_source} pre_sheriff={pre_status})",
        flush=True,
    )
    slice_reports: list[str] = []
    total_writes = 0
    total_tools = 0

    for idx, sl in enumerate(dag_slices, 1):
        sfiles_list = sl["editable"]
        sfiles = ", ".join(sfiles_list)
        ro_deps = ", ".join(sl["readonly_deps"][:8]) or "(none)"
        snodes = sl["nodes"]
        slice_ctx = min(40960, max(28672, sl["rec_ctx"]))

        # Pull real 1-shot worker packet + blast radius from onto-oracle + exact per-file contracts!
        pkts: list[str] = []
        contracts_here: list[str] = []
        for ef in sfiles_list[:3]:
            pk = ws.onto_oracle(f"ask {shlex.quote(ef)} --budget 600")
            if "[exit=0]" in pk:
                pkts.append(pk[:1800])
            cef = ws.canon(ef)
            if cef in file_contracts:
                contracts_here.append(f"=== EXACT CONTRACT: {cef} ===\n{file_contracts[cef]}")
            else:
                for ck, cv in file_contracts.items():
                    if ck.endswith("/" + cef) or cef.endswith("/" + ck) or Path(ck).name == Path(cef).name:
                        contracts_here.append(f"=== EXACT CONTRACT: {ck} ===\n{cv}")
                        break
        worker_pkt = "\n".join(pkts)[:3000]
        contract_blk = ("\n" + "\n\n".join(contracts_here)[:4500] + "\n") if contracts_here else ""

        # Snapshot slice's editable files BEFORE slice runs so we can unwind cleanly if it breaks compilation!
        ws.bash("rm -rf /tmp/_slice_bak && mkdir -p /tmp/_slice_bak")
        for ef in sfiles_list:
            qef = shlex.quote(ef)
            ws.bash(f"[ -f {qef} ] && mkdir -p \"/tmp/_slice_bak/$(dirname {qef})\" && cp -a {qef} \"/tmp/_slice_bak/{ef}\" || true")

        fsid, cms = daemon.fork_session(base_sid, slice_ctx)
        copy_ms_total += cms
        swrites = 0
        stools = 0
        print(f"    [DAG slice {idx}/{len(dag_slices)}:{sl['name']}] forked sid={fsid} ctx={slice_ctx} ({cms:.1f}ms) files={sfiles[:65]} invs={snodes}", flush=True)
        try:
            sprompt = (
                f"<|message_user|><|content_text|>[ISOLATED BOTTOM-UP DAG SLICE BUILDER {idx}/{len(dag_slices)}: {sl['name']}]\n"
                f"OWNED EDITABLE FILES: {sfiles}\n"
                f"READ-ONLY DEPENDENCIES: {ro_deps}\n"
                f"SLICE OBLIGATIONS TO SATISFY: {', '.join(snodes)}\n"
                f"ASSUMPTIONS DETAIL:\n{assumptions_txt[:1400]}\n"
                f"ONTO-ORACLE WORKER PACKET & BLAST RADIUS:\n{worker_pkt}\n{contract_blk}{sheriff_note}"
                f"Rules: Edit ONLY your owned files ({sfiles}) using `edit_file`/`write_file`. "
                f"Satisfy every obligation in your slice completely (including edge cases and concurrency/ordering rules). "
                f"Run a quick compile/unit check via `bash` before finishing. Reply with a 2-line summary (no tool calls) when clean.<|end_message|><|message_model|>"
            )
            daemon.feed(fsid, sprompt, pack_loops=0, sheriff=False)
            sturn = 0
            while True:
                sturn += 1
                gs = daemon.generate(fsid, max_tokens=8192, temp=0.4, loops=4, burst_5l=(16 if sturn == 1 else 0), sheriff=False, seed=seed + idx * 100 + sturn)
                calls, ftxt, _ = parse_native_turn(gs["text"])
                if not calls:
                    if gs["toks"] >= 8190 and not ftxt:
                        daemon.feed(fsid, "\nNow executing the concrete edit.<|content_text|>", pack_loops=0, sheriff=False)
                        continue
                    slice_reports.append(f"DAG-SLICE {idx} [{sl['name']}] ({sfiles}): writes={swrites} | {(ftxt or 'done')[:220]}")
                    break
                if gs["fed"] > slice_ctx - 2500:
                    slice_reports.append(f"DAG-SLICE {idx} [{sl['name']}] ({sfiles}): writes={swrites} (reached slice KV boundary)")
                    break
                for tname, targs in calls[:3]:
                    stools += 1
                    total_tools += 1
                    if tname == "edit_file":
                        cpath = ws.canon(str(targs.get("path", "")))
                        out = ws.edit_file(cpath, str(targs.get("old_text", "")), str(targs.get("new_text", "")))
                        if not out.startswith("[ERR"):
                            swrites += 1; total_writes += 1; files_in_kv.discard(cpath)
                    elif tname == "write_file":
                        cpath = ws.canon(str(targs.get("path", "")))
                        out = ws.write_file(cpath, str(targs.get("content", "")))
                        if not out.startswith("[ERR"):
                            swrites += 1; total_writes += 1; files_in_kv.discard(cpath)
                    elif tname == "read_file":
                        cpath = ws.canon(str(targs.get("path", "")))
                        out = ws.read_file(cpath, targs.get("start_line"), targs.get("end_line"))
                    elif tname == "bash":
                        cmd_s = str(targs.get("command") or targs.get("cmd") or "")
                        if any(tok in cmd_s for tok in (" > ", "cat <<", "sed -i", "tee ")):
                            swrites += 1; total_writes += 1
                        out = compress_bash_l1(ws.bash(cmd_s), limit=2400)
                    elif tname == "onto_oracle":
                        raw_oa = targs.get("args") or targs.get("command") or ""
                        if isinstance(raw_oa, dict):
                            raw_oa = raw_oa.get("args") or raw_oa.get("command") or ""
                        out = ws.onto_oracle(str(raw_oa))
                    else:
                        out = "[slice builder: use edit_file/write_file/read_file/bash/onto_oracle]"
                    daemon.feed(fsid, f"<|message_tool|>{tname}<|content_text|>{out[:3200]}<|end_message|>", pack_loops=(1 if tname == "read_file" else 0), sheriff=False)
                print(f"      [slice {idx} t={sturn} {gs['tok_s']:5.1f}t/s fed={gs['fed']}] calls={len(calls)} writes={swrites}", flush=True)
                daemon.feed(fsid, "<|message_model|>", pack_loops=0, sheriff=False)

            # Per-Slice Compile/Syntax Gate + Live Unwind if broken!
            if swrites > 0 and smoke_cmd:
                sm = ws.bash(smoke_cmd, timeout=90)
                if not sm.startswith("[exit=0]"):
                    print(f"      [slice {idx} GATE RED] smoke `{smoke_cmd}` failed -> unwinding broken slice edits cleanly", flush=True)
                    slice_unwinds += 1
                    for ef in sfiles_list:
                        qef = shlex.quote(ef)
                        ws.bash(f"if [ -f \"/tmp/_slice_bak/{ef}\" ]; then cp -a \"/tmp/_slice_bak/{ef}\" {qef}; fi")
                    slice_reports[-1] += f" [UNWOUND: `{smoke_cmd}` failed: {compress_bash_l1(sm, 300)}]"
        finally:
            daemon.drop_session(fsid)

    cur_assump = ws.onto_oracle("ask assumptions")
    fc_summary = "\n".join(f"- {k}: {v[:360]}" for k, v in file_contracts.items())[:3500]
    fc_block = f"\n\nPER-FILE CONTRACTS SUMMARY:\n{fc_summary}" if fc_summary else ""
    summary = (
        f"[BOTTOM-UP DAG FORKED BUILDERS COMPLETED: {len(dag_slices)} slices, {total_writes} writes, unwinds={slice_unwinds}, copy={copy_ms_total:.1f}ms]\n"
        + "\n".join(slice_reports)
        + f"\n\nCURRENT ONTO-ORACLE ASSUMPTIONS AUDIT:\n{cur_assump[:2000]}"
        + fc_block
        + sheriff_note
        + "\nNow as Coordinator: run full build + adversarial tests covering EVERY `[SORRY]` invariant above, fix any remaining contract gaps, then prove them via `onto_oracle` `check --nodes <comma_ids> --cmd \"<test_cmd>\"` until `ASSUMPTIONS_AUDIT` has 0 `sorry` and `VERDICT: UNTAINTED`."
    )
    return summary, total_writes, total_tools, len(dag_slices), pre_status, copy_ms_total, n_inv, slice_unwinds


def run_sheriff_surgeon(
    daemon: InklingDaemon,
    task_id: str,
    round_idx: int,
    instruction: str,
    sheriff_finding: str,
    assump_out: str,
    mounted_paths: list[str],
    smoke_cmd: str,
    is_git_repo: bool,
    base_commit: str,
    ws: Any,
    seed: int,
) -> tuple[int, int, str, bool]:
    """Fresh-Context 32K Zero-Sunk-Cost RED->GREEN Sheriff Surgeon!

    Eliminates Coordinator confirmation bias by mounting CURRENT disk files via 1L .zrk into a fresh 32K session
    whose SOLE mission is: (1) write & run a failing RED repro for Sheriff's exact FINDING, (2) patch the cited
    source file(s) so BOTH the repro AND full test suite pass cleanly, (3) clean up scratch files.
    Returns (writes, tools, last_test_out, unwound).
    """
    # Snapshot current working tree before Surgeon touches anything so we can unwind cleanly on regression
    ws.bash("rm -rf /tmp/_surgeon_bak && mkdir -p /tmp/_surgeon_bak && cp -a . /tmp/_surgeon_bak/ 2>/dev/null || true")

    # Select files to mount into fresh Surgeon: any file mentioned in Sheriff's finding + modified files (up to 6 files, <= 36KB)
    target_files: list[str] = []
    seen_tf: set[str] = set()
    for p in mounted_paths:
        if p in sheriff_finding or Path(p).name in sheriff_finding:
            if p not in seen_tf:
                seen_tf.add(p)
                target_files.append(p)
    # Also add currently modified files on disk
    if is_git_repo:
        chg = ws.bash(f"git diff --name-only {shlex.quote(base_commit)} 2>/dev/null; git ls-files --others --exclude-standard 2>/dev/null || true")
        for ln in chg.splitlines():
            if ln.startswith("[exit="):
                continue
            p = ws.canon(ln.strip())
            if p and p not in seen_tf and not any(x in p.lower() for x in ("_test.", "test_", ".lock")):
                seen_tf.add(p)
                target_files.append(p)
    else:
        chg = ws.bash("diff -rq --exclude=.git --exclude=__pycache__ --exclude='*.o' --exclude='*.pyc' /tmp/_orig_snap . 2>/dev/null || true")
        for m in re.finditer(r"and \./(\S+) differ", chg):
            p = ws.canon(m.group(1))
            if p and p not in seen_tf:
                seen_tf.add(p)
                target_files.append(p)
    for p in mounted_paths:
        if len(target_files) >= 6:
            break
        if p not in seen_tf:
            seen_tf.add(p)
            target_files.append(p)

    surg_sid = daemon.new_session(32768)
    writes = 0
    tools = 0
    surg_last_test = ""
    unwound = False
    try:
        sys_p = (
            "<|message_system|><|content_text|>Thinking effort level: 0.45\n"
            "You are a FRESH, INDEPENDENT RED->GREEN SURGEON summoned because the 7-Skeptic Sheriff found a real defect.\n"
            "You have ZERO attachment to the previous implementation. Your ONLY job:\n"
            "1. First write & run a standalone adversarial reproduction test in `/tmp/sheriff_repro.*` (Python/Go/C++) that DIRECTLY tests Sheriff's FINDING (and exact spec byte-for-byte examples!). Confirm whether the bug reproduces (RED).\n"
            "2. Edit the cited source file(s) with `edit_file`/`write_file` to fix the root cause cleanly — NO shortcuts, NO ignoring the spec.\n"
            "3. Re-run `/tmp/sheriff_repro.*` AND the repo test suite until BOTH are 100% GREEN, delete `/tmp/sheriff_repro*`, and run `onto_oracle` `check --cmd \"...\"`.\n"
            "When verified GREEN, reply with a 3-line summary (no tool calls).<|end_message|>"
            + TOOL_DECLARE_STR
            + f"<|message_user|><|content_text|>=== FRESH SHERIFF SURGEON (ROUND {round_idx}, WORKDIR=/app) ===\n"
            + f"SHERIFF RED FINDING TO FIX:\n{sheriff_finding}\n\n"
            + f"TASK SPEC:\n{instruction[:5500]}\n\n"
            + f"ONTO-ORACLE ASSUMPTIONS:\n{assump_out[:1400]}\n\n=== CURRENT DISK FILES ===\n"
        )
        daemon.feed(surg_sid, sys_p, pack_loops=0, sheriff=False)
        total_b = 0
        mounted_surg: list[str] = []
        for tf in target_files[:6]:
            raw = ws.read_raw(tf)
            if not raw or total_b + len(raw) > 36000:
                continue
            numbered = "\n".join(f"{i+1}: {ln}" for i, ln in enumerate(raw[:16000].splitlines()))
            daemon.feed(surg_sid, f"\n--- CURRENT FILE: {tf} ---\n{numbered}\n", pack_loops=1, sheriff=False)
            total_b += len(raw[:16000])
            mounted_surg.append(tf)
        daemon.feed(
            surg_sid,
            f"\n=== END CURRENT FILES ({', '.join(mounted_surg)}) ===\n"
            f"Start IMMEDIATELY with Step 1: write & run `/tmp/sheriff_repro` proving Sheriff's finding, then fix it cleanly.<|end_message|><|message_model|>",
            pack_loops=0,
            sheriff=False,
        )
        print(f"  [SURGEON r{round_idx}] fresh 32K session sid={surg_sid} mounted={mounted_surg}", flush=True)

        sturn = 0
        consec_empty = 0
        while True:
            sturn += 1
            gs = daemon.generate(surg_sid, max_tokens=8192, temp=0.35, loops=4, burst_5l=(16 if sturn == 1 else 0), sheriff=False, seed=seed + 500 + round_idx * 50 + sturn)
            calls, ftxt, had_mal = parse_native_turn(gs["text"])
            if not calls:
                if gs["toks"] >= 8190 and not ftxt:
                    daemon.feed(surg_sid, "\nNow executing the concrete repro or edit.<|content_text|>", pack_loops=0, sheriff=False)
                    continue
                if not ftxt:
                    consec_empty += 1
                    if consec_empty >= 3:
                        break
                    daemon.feed(surg_sid, "<|message_user|><|content_text|>Emit a concrete tool call (`bash`/`edit_file`/`write_file`) or your 3-line final summary.<|end_message|><|message_model|>", pack_loops=0, sheriff=False)
                    continue
                print(f"    [surgeon r{round_idx} done t={sturn} writes={writes}] {(ftxt or 'done').replace(chr(10), ' ')[:140]}", flush=True)
                break
            consec_empty = 0
            if gs["fed"] > 29500:
                print(f"    [surgeon r{round_idx} reached 29.5K KV boundary writes={writes}]", flush=True)
                break
            for tname, targs in calls[:3]:
                tools += 1
                if tname == "edit_file":
                    cpath = ws.canon(str(targs.get("path", "")))
                    out = ws.edit_file(cpath, str(targs.get("old_text", "")), str(targs.get("new_text", "")))
                    if not out.startswith("[ERR"):
                        writes += 1
                elif tname == "write_file":
                    cpath = ws.canon(str(targs.get("path", "")))
                    out = ws.write_file(cpath, str(targs.get("content", "")))
                    if not out.startswith("[ERR"):
                        writes += 1
                elif tname == "read_file":
                    cpath = ws.canon(str(targs.get("path", "")))
                    out = ws.read_file(cpath, targs.get("start_line"), targs.get("end_line"))
                elif tname == "bash":
                    cmd_s = str(targs.get("command") or targs.get("cmd") or "")
                    if any(tok in cmd_s for tok in (" > ", "cat <<", "sed -i", "tee ")) and "/tmp/" not in cmd_s:
                        writes += 1
                    raw_out = ws.bash(cmd_s)
                    if any(k in cmd_s for k in ("pytest", "make ", "go test", "cargo test", "sheriff_repro", "repro")):
                        surg_last_test = f"$ {cmd_s}\n{compress_bash_l1(raw_out, limit=2200)}"
                    out = compress_bash_l1(raw_out, limit=2800)
                elif tname == "onto_oracle":
                    raw_oa = targs.get("args") or targs.get("command") or ""
                    if isinstance(raw_oa, dict):
                        raw_oa = raw_oa.get("args") or raw_oa.get("command") or ""
                    out = ws.onto_oracle(str(raw_oa))
                else:
                    out = "[surgeon: use edit_file/write_file/read_file/bash/onto_oracle]"
                daemon.feed(surg_sid, f"<|message_tool|>{tname}<|content_text|>{out[:3600]}<|end_message|>", pack_loops=(1 if tname == "read_file" else 0), sheriff=False)
            print(f"    [surgeon r{round_idx} t={sturn} {gs['tok_s']:5.1f}t/s fed={gs['fed']}] calls={len(calls)} writes={writes}", flush=True)
            daemon.feed(surg_sid, "<|message_model|>", pack_loops=0, sheriff=False)

        # Clean any stray /tmp/sheriff_repro files and verify compile/syntax smoke gate!
        ws.bash("rm -f /tmp/sheriff_repro* 2>/dev/null || true")
        if writes > 0 and smoke_cmd:
            sm = ws.bash(smoke_cmd, timeout=90)
            if not sm.startswith("[exit=0]"):
                print(f"    [SURGEON r{round_idx} GATE RED] smoke `{smoke_cmd}` failed -> unwinding Surgeon edits cleanly", flush=True)
                ws.bash("cp -a /tmp/_surgeon_bak/. . 2>/dev/null || true")
                writes = 0
                unwound = True
    finally:
        daemon.drop_session(surg_sid)

    return writes, tools, surg_last_test, unwound


def extract_tb4_instruction(tid: str) -> str:
    pf = SWE6_BASE / f"prompt_{tid}.txt"
    txt = pf.read_text()
    if "TASK INSTRUCTION:\n" in txt:
        body = txt.split("TASK INSTRUCTION:\n", 1)[1]
        for marker in ("\n=== END TASK", "\nIMPORTANT:", "\nReturn a final"):
            if marker in body:
                body = body.split(marker, 1)[0]
        return body.strip()
    return txt.strip()


def run_full_stack_task(
    daemon: InklingDaemon,
    task_id: str,
    instruction: str,
    ws: Any,
    is_git_repo: bool,
    timeout_s: int,
    effort: str,
    seed: int,
    enable_sheriff: bool,
    spec_source: str = "local",
    spec_cache_dir: Path = Path("/tmp/onto_spec_cache"),
    refresh_spec: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    # STAGE 1: onto-oracle v0.11.4 init + locks + deterministic env probe + relevant-file selection + baseline snapshot/commit
    root_arg = "/app" if isinstance(ws, DockerWorkspace) else "."
    base_commit = "HEAD"
    if is_git_repo:
        bc_raw = ws.bash("git rev-parse HEAD 2>/dev/null || echo HEAD")
        bc_lines = [ln.strip() for ln in bc_raw.splitlines() if ln.strip() and not ln.startswith("[exit=")]
        if bc_lines:
            base_commit = bc_lines[-1]
    else:
        ws.bash("rm -rf /tmp/_orig_snap && mkdir -p /tmp/_orig_snap && cp -a . /tmp/_orig_snap/ 2>/dev/null || true")
    o_init = ws.onto_oracle(f"init --root {root_arg}")
    o_locks = ws.onto_oracle("ask locks")
    o_status = ws.onto_oracle("ask status")
    env_probe, smoke_cmd = probe_env_and_smoke(ws)
    mounted_files = select_relevant_files(ws, instruction, max_bytes=64_000, max_files=14)
    mounted_paths = [rel for rel, _ in mounted_files]
    files_in_kv: set[str] = set()
    last_test_out = ""

    # Open persistent 64K session for the Builder (clean Base weights, sheriff=False; only 4.94 GiB on 48GB M5 Max!)
    sid = daemon.new_session(65536)
    zrk_pasted = 0
    zrk_packed = 0
    zrk_stored = 0
    mount_ms = 0.0
    burst5l_count = 0
    rewinds = 0
    pre_sheriff_status = "SKIP"
    post_sheriff_status = "SKIP"
    tool_calls = 0
    write_calls = 0
    oracle_calls = 0
    malformed_turns = 0
    dup_blocked = 0
    seen_failed_bash: set[str] = set()
    gen_toks_total = 0
    gen_ms_total = 0.0
    trace: list[dict[str, Any]] = []

    try:
        git_rule = " Commit your final fix (`git add -A && git commit -m 'fix'`) before finishing." if is_git_repo else ""
        file_list_str = ", ".join(rel for rel, _ in mounted_files) if mounted_files else "(none)"
        sys_hdr = (
            f"<|message_system|><|content_text|>Thinking effort level: {effort}\n"
            f"You are a senior software engineer solving a real coding task.\n"
            f"Key files are ALREADY MOUNTED IN YOUR KV MEMORY ({file_list_str}) — do NOT waste turns re-reading them; jump straight to planning/editing.\n"
            f"Use `edit_file`/`write_file` to make surgical changes, `bash` to run builds/tests, and `onto_oracle` (`note`, `ask`, `check --cmd ...`) to prove invariants and verify zero taints.{git_rule}\n"
            f"When all tests and edge cases pass, reply with a concise text summary (no tool calls).<|end_message|>"
            + TOOL_DECLARE_STR
            + f"<|message_user|><|content_text|>=== TASK ({task_id}) ===\n{instruction}\n\n"
            + f"=== WORKSPACE & TOOLCHAIN PROBE ===\n{env_probe}\n\n"
            + f"=== ONTO-ORACLE v0.11.4 INIT & LOCKS ===\n{o_init[:1200]}\n{o_locks[:1000]}\n{o_status[:800]}\n\n=== PRE-MOUNTED REPOSITORY FILES ===\n"
        )
        f0 = daemon.feed(sid, sys_hdr, pack_loops=0, sheriff=False)
        mount_ms += f0["ms"]

        # STAGE 2: 1L .zrk Zero-RoPE pre-mount for EVERY selected file (pack_loops=1 into 4L seat!)
        for rel, content in mounted_files:
            numbered = "\n".join(f"{i+1}: {ln}" for i, ln in enumerate(content.splitlines()))
            seg = f"\n--- FILE: {rel} ---\n{numbered}\n"
            fp = daemon.feed(sid, seg, pack_loops=1, sheriff=False)
            zrk_pasted += fp["pasted"]
            zrk_packed += fp["packed"]
            zrk_stored += fp["stored"]
            mount_ms += fp["ms"]
            files_in_kv.add(ws.canon(rel))

        tail_user = (
            "\n=== END PRE-MOUNTED FILES ===\n"
            "ALL files listed above are ALREADY in your memory — do NOT run `cat`/`sed`/`read_file` on them.<|end_message|>"
        )
        ft = daemon.feed(sid, tail_user, pack_loops=0, sheriff=False)
        mount_ms += ft["ms"]
        mount_snap = daemon.snap(sid)
        print(
            f"  [LOAD {task_id}] files={len(mounted_files)} fed={ft['fed']} snap={mount_snap} "
            f"zrk(pasted={zrk_pasted} packed={zrk_packed} stored={zrk_stored}) mount={mount_ms:.0f}ms",
            flush=True,
        )

        # STAGE 2.5 & 3: Spec -> onto-oracle @inv_* -> ask plan --json bottom-up DAG -> FORK_SESSION Builders!
        did_pre_sheriff = False
        post_sheriff_rounds = 0
        forked_slices = 0
        fork_copy_ms = 0.0
        invariants_registered = 0
        slice_unwinds = 0
        if len(mounted_files) >= 3:
            slice_summary, sw, st_cnt, n_sl, p_st, fcms, n_inv, s_unw = run_forked_slice_phase(
                daemon, sid, task_id, instruction, file_list_str, mounted_files, o_init, o_locks, smoke_cmd, is_git_repo, ws, files_in_kv, enable_sheriff, seed,
                spec_source=spec_source, spec_cache_dir=spec_cache_dir, refresh_spec=refresh_spec,
            )
            write_calls += sw
            tool_calls += st_cnt
            forked_slices = n_sl
            fork_copy_ms = fcms
            invariants_registered = n_inv
            slice_unwinds = s_unw
            if p_st != "SKIP":
                pre_sheriff_status = p_st
                did_pre_sheriff = True
            if slice_summary.strip():
                diff_stat = ws.bash("git diff --stat 2>/dev/null || diff -rq --exclude=.git --exclude=__pycache__ /tmp/_orig_snap . 2>/dev/null | head -n 25 || true")
                daemon.feed(
                    sid,
                    f"<|message_user|><|content_text|>{slice_summary}\nCURRENT DIFF STAT:\n{diff_stat[:1500]}<|end_message|><|message_model|>",
                    pack_loops=0,
                    sheriff=False,
                )
            else:
                daemon.feed(
                    sid,
                    "<|message_user|><|content_text|>Start immediately: record key invariants or jump straight to your first concrete `edit_file`/`write_file` or test repro command.<|end_message|><|message_model|>",
                    pack_loops=0,
                    sheriff=False,
                )
        else:
            daemon.feed(
                sid,
                "<|message_user|><|content_text|>Start immediately: make your first concrete `edit_file`/`write_file` or test repro command.<|end_message|><|message_model|>",
                pack_loops=0,
                sheriff=False,
            )

        # STAGE 4/5: UNLIMITED-TURN Persistent-KV COORDINATOR BUILD & VERIFY (bounded ONLY by official timeout_s!)
        need_5l_burst = True
        max_turn_toks = 8192
        consec_empty = 0
        turn = 0

        while (time.time() - t0) < timeout_s:
            turn += 1
            burst = 16 if need_5l_burst else 0
            g = daemon.generate(sid, max_tokens=max_turn_toks, temp=0.6, loops=4, burst_5l=burst, sheriff=False, seed=seed + turn)
            gen_toks_total += g["toks"]
            gen_ms_total += g["wall_ms"]
            if g["burst5l"]:
                burst5l_count += 1
            need_5l_burst = False

            calls, final_txt, had_mal = parse_native_turn(g["text"])
            if had_mal:
                malformed_turns += 1

            # Spot-1 Pre-Build Plan Sheriff right after Turn 1 on multi-file repos
            sheriff_inject = ""
            if enable_sheriff and not did_pre_sheriff and turn == 1 and len(mounted_files) >= 3:
                did_pre_sheriff = True
                plan_preview = g["text"][:3500]
                st1, txt1, _ = run_ephemeral_sheriff(
                    daemon,
                    SYS_PRE_SHERIFF,
                    f"TASK:\n{instruction[:5000]}\n\nMOUNTED FILES: {file_list_str}\n\nONTO MAP:\n{o_init[:1500]}\n\nBUILDER TURN-1 PLAN/ACTION:\n{plan_preview}",
                    "pre_build",
                    seed=seed,
                )
                pre_sheriff_status = st1
                if st1 == "RED":
                    sheriff_inject = f"\n[PRE-BUILD SHERIFF RED]\n{txt1}\nAddress this before finishing."
                    need_5l_burst = True

            first_act = f"{calls[0][0]}({str(calls[0][1])[:50]})" if calls else (f"FINAL: {final_txt[:50]}" if final_txt else "EMPTY")
            elapsed_s = time.time() - t0
            print(
                f"  [{task_id} stack t={turn:2d} {elapsed_s:5.0f}s/{timeout_s}s {g['wall_ms']/1e3:4.1f}s {g['tok_s']:5.1f}t/s fed={g['fed']} b5={g['burst5l']}] "
                f"{first_act} (calls={len(calls)} mal={int(had_mal)})",
                flush=True,
            )

            turn_obs: list[str] = []
            if calls:
                had_fresh_ok = False
                for tname, targs in calls[:4]:
                    tool_calls += 1
                    use_zrk_1l = False
                    if tname == "read_file":
                        cpath = ws.canon(str(targs.get("path", "")))
                        if cpath in files_in_kv and not targs.get("start_line"):
                            out = f"[ALREADY MOUNTED IN KV: {cpath} — do not re-read; edit directly or pass explicit start_line if truncated]"
                        else:
                            out = ws.read_file(cpath, targs.get("start_line"), targs.get("end_line"))
                            use_zrk_1l = True
                            files_in_kv.add(cpath)
                            had_fresh_ok = True
                    elif tname == "edit_file":
                        write_calls += 1
                        cpath = ws.canon(str(targs.get("path", "")))
                        out = ws.edit_file(cpath, str(targs.get("old_text", "")), str(targs.get("new_text", "")))
                        files_in_kv.discard(cpath)  # invalidated after edit
                        if not out.startswith("[ERR"):
                            had_fresh_ok = True
                            need_5l_burst = True
                    elif tname == "write_file":
                        write_calls += 1
                        cpath = ws.canon(str(targs.get("path", "")))
                        out = ws.write_file(cpath, str(targs.get("content", "")))
                        files_in_kv.discard(cpath)
                        if not out.startswith("[ERR"):
                            had_fresh_ok = True
                            need_5l_burst = True
                    elif tname == "bash":
                        cmd_s = str(targs.get("command") or targs.get("cmd") or "").strip()
                        norm_cmd = re.sub(r"\s+", " ", cmd_s)
                        if norm_cmd in seen_failed_bash:
                            dup_blocked += 1
                            out = "[DUPLICATE FAILING COMMAND BLOCKED — inspect the error and change code/strategy before retrying]"
                        else:
                            if "onto-oracle" in cmd_s:
                                oracle_calls += 1
                            if any(tok in cmd_s for tok in (" > ", "cat <<", "sed -i", "tee ", "apply_patch")):
                                write_calls += 1
                            out = ws.bash(cmd_s)
                            if any(k in cmd_s for k in ("pytest", "make ", "go test", "cargo test", "npm test", "pnpm ", "python3 -m unittest", "repro")):
                                last_test_out = f"$ {cmd_s}\n{compress_bash_l1(out, limit=2200)}"
                            if out.startswith("[exit=0]"):
                                had_fresh_ok = True
                            else:
                                seen_failed_bash.add(norm_cmd)
                                need_5l_burst = True
                            out = compress_bash_l1(out, limit=2800)
                    elif tname == "onto_oracle":
                        oracle_calls += 1
                        raw_oa = targs.get("args") or targs.get("command") or ""
                        if isinstance(raw_oa, dict):
                            raw_oa = raw_oa.get("args") or raw_oa.get("command") or ""
                        out = ws.onto_oracle(str(raw_oa))
                        had_fresh_ok = True
                    else:
                        out = f"[ERR: unknown tool `{tname}`]"

                    tool_msg = f"<|message_tool|>{tname}<|content_text|>{out[:4800]}{sheriff_inject}<|end_message|>"
                    sheriff_inject = ""
                    fp_t = daemon.feed(sid, tool_msg, pack_loops=(1 if use_zrk_1l else 0), sheriff=False)
                    zrk_pasted += fp_t["pasted"]
                    zrk_packed += fp_t["packed"]
                    zrk_stored += fp_t["stored"]
                    turn_obs.append(f"{tname} -> {out[:140].replace(chr(10), ' ')}")

                consec_empty = 0
                if had_fresh_ok:
                    daemon.fresh_tool(sid)
                # Self-Compacting Zero-RoPE Whiteboard Rewind (<1 ms!) if approaching 64K KV ceiling
                if g["fed"] > 54000 and rewinds < 6:
                    rewinds += 1
                    # Ask model for a crisp 6-line self-compaction handoff BEFORE restoring KV!
                    daemon.feed(
                        sid,
                        "<|message_user|><|content_text|>[SELF-COMPACT BEFORE REWIND] In <= 8 lines (NO tool calls), write your handoff: (1) files/symbols fixed, (2) remaining failing tests/bugs, (3) ruled-out paths, (4) exact next edit.<|end_message|><|message_model|>",
                        pack_loops=0,
                        sheriff=False,
                    )
                    gc = daemon.generate(sid, max_tokens=512, temp=0.2, loops=4, burst_5l=0, sheriff=False, seed=seed + 900 + rewinds)
                    _, self_note, _ = parse_native_turn(gc["text"])
                    if not self_note:
                        daemon.feed(sid, "\nOutputting my concise handoff summary now.<|content_text|>", pack_loops=0, sheriff=False)
                        gc2 = daemon.generate(sid, max_tokens=384, temp=0.2, loops=4, burst_5l=0, sheriff=False, seed=seed + 950 + rewinds)
                        _, self_note, _ = parse_native_turn(gc2["text"])
                        if not self_note:
                            self_note = gc2["text"].split("<|content_text|>")[-1].split("<|end_message|>")[0].strip()
                    cur_stat, _, _ = build_full_coverage_diff(ws, is_git_repo, mounted_files, max_chars=2000, base_commit=base_commit)
                    cur_onto = ws.onto_oracle("ask status")
                    cur_assump = ws.onto_oracle("ask assumptions")
                    fed_after = daemon.restore(mount_snap)
                    # Auto 1L .zrk re-mount up to 3 modified/dirty files so model NEVER wastes turns re-catting edits!
                    dirty_files: list[str] = []
                    if is_git_repo:
                        ds_raw = ws.bash(f"git diff --name-only {shlex.quote(base_commit)} 2>/dev/null; git ls-files --others --exclude-standard 2>/dev/null || true")
                        for ln in ds_raw.splitlines():
                            if ln.startswith("[exit="):
                                continue
                            p = ws.canon(ln.strip())
                            if p and p not in dirty_files:
                                dirty_files.append(p)
                    for df in dirty_files[:3]:
                        dtxt = ws.read_raw(df)
                        if dtxt and len(dtxt) <= 18000:
                            numbered = "\n".join(f"{i+1}: {ln}" for i, ln in enumerate(dtxt.splitlines()))
                            fp_r = daemon.feed(sid, f"<|message_user|><|content_text|>[UPDATED DISK FILE: {df}]\n{numbered}<|end_message|>", pack_loops=1, sheriff=False)
                            zrk_pasted += fp_r["pasted"]; zrk_packed += fp_r["packed"]; zrk_stored += fp_r["stored"]
                    wb_msg = (
                        f"<|message_user|><|content_text|>[SELF-COMPACT ZERO-ROPE REWIND #{rewinds}: KV reset cleanly to {fed_after} tok; all disk edits intact!]\n"
                        f"WORKDIR: {root_arg} (you are already in `{root_arg}` — do NOT search for `/workspace` or `go.mod`!)\n"
                        f"YOUR HANDOFF NOTES:\n{self_note[:1400]}\n\n"
                        f"CURRENT DIFF SUMMARY:\n{cur_stat[:1200]}\n\nLAST TEST OUTPUT:\n{last_test_out[:2000]}\n\n"
                        f"ONTO-ORACLE ASSUMPTIONS AUDIT:\n{cur_assump[:1800]}\n"
                        f"ONTO-ORACLE STATUS:\n{cur_onto[:1200]}\n"
                        f"Continue immediately from `{root_arg}` to fix remaining failures, prove every `[SORRY]` invariant via `onto_oracle` `check --nodes ... --cmd ...`, and verify `VERDICT: UNTAINTED`.<|end_message|><|message_model|>"
                    )
                    daemon.feed(sid, wb_msg, pack_loops=0, sheriff=False)
                    print(f"  [REWIND #{rewinds}] Self-compacted ({gc['toks']}t) + Zero-RoPE restored KV -> {fed_after} tok (+{min(3, len(dirty_files))} dirty 1L .zrk remounts)!", flush=True)
                    need_5l_burst = True
                # Time-based mandatory validation gate (when < 180s left and writes > 0 and not validated yet)
                elif post_sheriff_rounds == 0 and write_calls > 0 and (timeout_s - (time.time() - t0)) < 180:
                    post_sheriff_rounds += 1
                    receipt = ws.onto_oracle("ask status")
                    assump_out = ws.onto_oracle("ask assumptions")
                    d_stat, diff_txt, untouched_core = build_full_coverage_diff(ws, is_git_repo, mounted_files, max_chars=12000, base_commit=base_commit)
                    gate_notes = []
                    if "OPEN_SORRY_PRESENT" in assump_out:
                        gate_notes.append(f"[ONTO-ORACLE ASSUMPTIONS: OPEN SORRY]\n{assump_out[:1800]}")
                    if "VERDICT: TAINTED" in receipt or ("TAINTED" in receipt and "TAINT: NONE" not in receipt):
                        gate_notes.append(f"[ONTO-ORACLE TAINTED]\n{receipt[:1600]}")
                    if enable_sheriff:
                        st2, txt2, _ = run_ephemeral_sheriff(
                            daemon,
                            SYS_POST_SHERIFF,
                            (
                                f"TASK:\n{instruction[:4000]}\n\nDIFF STAT:\n{d_stat}\n"
                                f"UNTOUCHED CORE FILES: {', '.join(untouched_core) or '(none)'}\n\n"
                                f"ASSUMPTIONS & AXIOM AUDIT:\n{assump_out[:2000]}\n\n"
                                f"LAST TEST RUN:\n{last_test_out[:1800]}\n\n"
                                f"ONTO-ORACLE STATUS:\n{receipt[:1400]}\n\nBALANCED DIFF:\n{diff_txt}"
                            ),
                            "post_build",
                            seed=seed + 100 + post_sheriff_rounds,
                            mount_council_slab=True,
                        )
                        post_sheriff_status = st2
                        if st2 == "RED":
                            gate_notes.append(f"[POST-BUILD 7-SKEPTIC SHERIFF RED]\n{txt2}")
                    if gate_notes:
                        need_5l_burst = True
                        daemon.feed(sid, f"<|message_user|><|content_text|>{chr(10).join(gate_notes)}\nFix these concrete issues, run tests, and finish.<|end_message|><|message_model|>", pack_loops=0, sheriff=False)
                    else:
                        daemon.feed(sid, "<|message_model|>", pack_loops=0, sheriff=False)
                else:
                    daemon.feed(sid, "<|message_model|>", pack_loops=0, sheriff=False)
                trace.append({"turn": turn, "toks": g["toks"], "tok_s": g["tok_s"], "calls": len(calls), "obs": turn_obs})
                continue

            if g["toks"] >= max_turn_toks - 2 and not calls and not final_txt:
                consec_empty += 1
                print(f"  [{task_id}] hit {max_turn_toks}-tok thinking cap on turn {turn}; closing <|content_thinking|> -> emitting action", flush=True)
                daemon.feed(sid, "\nNow executing the concrete action.<|content_text|>", pack_loops=0, sheriff=False)
                trace.append({"turn": turn, "toks": g["toks"], "tok_s": g["tok_s"], "calls": 0, "capped_think": True})
                if consec_empty >= 4:
                    break
                continue
            if not calls and not final_txt:
                consec_empty += 1
                if had_mal:
                    print(f"    [mal=1 debug] {g['text'].replace(chr(10), ' ')[:200]}", flush=True)
                if consec_empty >= 4:
                    break
                daemon.feed(sid, "<|message_user|><|content_text|>Emit a concrete `edit_file`, `write_file`, `bash`, or `onto_oracle` tool call, or your final summary.<|end_message|><|message_model|>", pack_loops=0, sheriff=False)
                trace.append({"turn": turn, "toks": g["toks"], "tok_s": g["tok_s"], "calls": 0, "empty": True})
                continue
            consec_empty = 0
            trace.append({"turn": turn, "toks": g["toks"], "tok_s": g["tok_s"], "calls": 0, "final": final_txt[:400]})
            if post_sheriff_rounds < 4 and write_calls > 0 and (timeout_s - (time.time() - t0)) > 90:
                # Fresh-Context Sheriff + Surgeon Verification Loop (up to 4 clean rounds; exits immediately on GREEN!)
                while post_sheriff_rounds < 4 and (timeout_s - (time.time() - t0)) > 90:
                    post_sheriff_rounds += 1
                    sm_chk = ws.bash(smoke_cmd, timeout=90) if smoke_cmd else "[exit=0]"
                    receipt = ws.onto_oracle("ask status")
                    assump_out = ws.onto_oracle("ask assumptions")
                    d_stat, diff_txt, untouched_core = build_full_coverage_diff(ws, is_git_repo, mounted_files, max_chars=12000, base_commit=base_commit)
                    st2 = "GREEN"
                    txt2 = "STATUS: GREEN"
                    if enable_sheriff:
                        st2, txt2, _ = run_ephemeral_sheriff(
                            daemon,
                            SYS_POST_SHERIFF,
                            (
                                f"TASK:\n{instruction[:4000]}\n\nDIFF STAT:\n{d_stat}\n"
                                f"UNTOUCHED CORE FILES: {', '.join(untouched_core) or '(none)'}\n\n"
                                f"ASSUMPTIONS & AXIOM AUDIT:\n{assump_out[:2000]}\n\n"
                                f"LAST TEST RUN:\n{last_test_out[:1800]}\n\n"
                                f"ONTO-ORACLE STATUS:\n{receipt[:1400]}\n\nBALANCED DIFF:\n{diff_txt}"
                            ),
                            f"post_build_r{post_sheriff_rounds}",
                            seed=seed + 100 + post_sheriff_rounds,
                            mount_council_slab=True,
                        )
                        post_sheriff_status = st2
                    compile_bad = not sm_chk.startswith("[exit=0]")
                    if not compile_bad and st2 != "RED":
                        # Sheriff signed off GREEN and code compiles cleanly -> DONE!
                        break
                    finding_payload = txt2
                    if compile_bad:
                        finding_payload = f"[COMPILE FAILED: `{smoke_cmd}`]\n{compress_bash_l1(sm_chk, 1000)}\n\n{txt2}"
                    sw_s, st_s, slt, s_unw = run_sheriff_surgeon(
                        daemon,
                        task_id,
                        post_sheriff_rounds,
                        instruction,
                        finding_payload,
                        assump_out,
                        mounted_paths,
                        smoke_cmd,
                        is_git_repo,
                        base_commit,
                        ws,
                        seed,
                    )
                    write_calls += sw_s
                    tool_calls += st_s
                    if slt:
                        last_test_out = slt
                    if sw_s == 0 and not compile_bad:
                        # Surgeon verified no code change needed or couldn't reproduce -> stop looping
                        break
            break

        # Mechanical anti-fumble guard (ep_337): auto-commit any uncommitted changes on git repos!
        auto_committed = False
        if is_git_repo:
            st = ws.bash("git status --porcelain")
            if "[exit=0]" in st and len(st.splitlines()) > 1:
                ws.bash("git add -A && git commit -m 'inkling-swe: auto-commit'")
                auto_committed = True
                print(f"  [guard] auto-committed working tree changes on {task_id}", flush=True)

        avg_tok_s = round((gen_toks_total * 1000.0 / gen_ms_total), 1) if gen_ms_total > 0 else 0.0
        return {
            "turns": len(trace),
            "tool_calls": tool_calls,
            "write_calls": write_calls,
            "oracle_calls": oracle_calls,
            "malformed_turns": malformed_turns,
            "dup_blocked": dup_blocked,
            "mounted_files": len(mounted_files),
            "zrk_pasted": zrk_pasted,
            "zrk_packed": zrk_packed,
            "zrk_stored": zrk_stored,
            "mount_ms": round(mount_ms, 1),
            "burst5l_count": burst5l_count,
            "rewinds": rewinds,
            "forked_slices": forked_slices,
            "fork_copy_ms": round(fork_copy_ms, 1),
            "invariants_registered": invariants_registered,
            "slice_unwinds": slice_unwinds,
            "post_sheriff_rounds": post_sheriff_rounds,
            "pre_sheriff": pre_sheriff_status,
            "post_sheriff": post_sheriff_status,
            "auto_committed": auto_committed,
            "gen_toks": gen_toks_total,
            "avg_tok_s": avg_tok_s,
            "agent_wall_s": round(time.time() - t0, 1),
            "trace": trace,
        }
    finally:
        daemon.drop_session(sid)


def eval_task(daemon: InklingDaemon, tid: str, args: argparse.Namespace) -> dict[str, Any]:
    if tid.startswith("lb2_"):
        with tempfile.TemporaryDirectory(prefix=f"fs_{tid}_") as td:
            work = Path(td) / "workspace"
            ostate = Path(td) / "onto.state"
            if tid == "lb2_retry":
                tdir = LB2_ROOT / "coding/retry_sleeps_after_last_attempt"
                rec = json.loads((tdir / "records.jsonl").read_text().splitlines()[0])
                shutil.copytree(tdir / "repo", work)
                instr = rec["request"].replace("/home/ubuntu/workspace", "the current directory")
            elif tid == "lb2_interval":
                tdir = LB2_ROOT / "demo/fix_interval_merge"
                rec = json.loads((tdir / "records.jsonl").read_text().splitlines()[0])
                shutil.copytree(tdir / "seed", work)
                instr = rec["request"]
            elif tid == "lb2_log_triage":
                tdir = LB2_ROOT / "demo/log_triage"
                rec = json.loads((tdir / "records.jsonl").read_text().splitlines()[0])
                shutil.copytree(tdir / "seed", work)
                instr = rec["request"]
            else:
                raise ValueError(tid)

            ws = LocalWorkspace(work, ostate)
            run = run_full_stack_task(daemon, tid, instr, ws, False, min(args.timeout_s, 600), args.effort, args.seed, not args.no_sheriff)

            score = 0.0
            grade_out = ""
            if tid == "lb2_retry":
                shutil.copy2(tdir / "hidden/tests/test_retry_fix.py", work / "tests/test_retry_fix.py")
                all_tests = rec["grading"]["fail_to_pass"] + rec["grading"]["pass_to_pass"]
                p = subprocess.run(["python3", "-m", "pytest", "-q", "-p", "no:cacheprovider"] + all_tests, cwd=str(work), capture_output=True, text=True, timeout=60)
                grade_out = (p.stdout + "\n" + p.stderr).strip()
                score = 1.0 if p.returncode == 0 else 0.0
            elif tid == "lb2_interval":
                env = os.environ.copy(); env["GRADER"] = str(tdir / "hidden"); env["PYTHONPATH"] = str(work)
                p = subprocess.run(["bash", str(tdir / "hidden/grade.sh")], cwd=str(work), env=env, capture_output=True, text=True, timeout=60)
                grade_out = (p.stdout + "\n" + p.stderr).strip()
                m = re.search(r"SCORE=([0-9.]+)", grade_out)
                score = float(m.group(1)) if m else 0.0
            elif tid == "lb2_log_triage":
                env = os.environ.copy(); env["GRADER"] = str(tdir / "hidden")
                p = subprocess.run(["python3", str(tdir / "hidden/check.py")], cwd=str(work), env=env, capture_output=True, text=True, timeout=60)
                grade_out = (p.stdout + "\n" + p.stderr).strip()
                m = re.search(r"SCORE=([0-9.]+)", grade_out)
                score = float(m.group(1)) if m else 0.0

            return {"task": tid, "suite": "livebench2", "reward": 1.0 if score >= 0.9999 else 0.0, "partial_score": round(score, 4), "grade_tail": grade_out[-1000:], **{k: v for k, v in run.items() if k != "trace"}}

    if (DEEPSWE_ROOT / tid).exists():
        tdir = DEEPSWE_ROOT / tid
        toml = tomllib.loads((tdir / "task.toml").read_text())
        image = toml["environment"]["docker_image"]
        base_commit = toml["metadata"]["base_commit_hash"]
        instr = (tdir / "instruction.md").read_text().strip()
        cid = subprocess.run(["docker", "run", "-d", "--network", "none", image, "sleep", "14400"], capture_output=True, text=True, check=True).stdout.strip()
        try:
            ws = DockerWorkspace(cid)
            ws.bash("git config --global --add safe.directory /app && git config --global user.email 'local@inkling' && git config --global user.name 'Inkling'")
            arch = subprocess.run(["docker", "exec", cid, "uname", "-m"], capture_output=True, text=True).stdout.strip()
            obin = ORACLE_LINUX_ARM64 if ("aarch64" in arch or "arm64" in arch) else ORACLE_LINUX_AMD64
            subprocess.run(["docker", "cp", obin, f"{cid}:/usr/local/bin/onto-oracle"], check=True)
            subprocess.run(["docker", "exec", cid, "chmod", "+x", "/usr/local/bin/onto-oracle"], check=True)

            task_timeout = int(toml.get("agent", {}).get("timeout_sec", args.timeout_s)) if args.timeout_s <= 0 else args.timeout_s
            run = run_full_stack_task(
                daemon, tid, instr, ws, True, task_timeout, args.effort, args.seed, not args.no_sheriff,
                spec_source=args.spec_source, spec_cache_dir=Path(args.spec_cache_dir), refresh_spec=args.refresh_spec,
            )

            with tempfile.TemporaryDirectory(prefix=f"ds_ver_{tid}_") as td:
                art_dir = Path(td) / "artifacts"; ver_dir = Path(td) / "verifier"
                art_dir.mkdir(parents=True, exist_ok=True); ver_dir.mkdir(parents=True, exist_ok=True)
                subprocess.run(["docker", "exec", cid, "bash", "-lc", f"cd /app && mkdir -p /logs/artifacts && git diff --binary {base_commit} HEAD > /logs/artifacts/model.patch"], capture_output=True)
                subprocess.run(["docker", "cp", f"{cid}:/logs/artifacts/model.patch", str(art_dir / "model.patch")], capture_output=True)
                patch_bytes = (art_dir / "model.patch").stat().st_size if (art_dir / "model.patch").exists() else 0
                reward = 0.0
                partial = 0.0
                f2p_str = ""
                p2p_str = ""
                grade_out = "empty model.patch"
                if patch_bytes > 0:
                    try:
                        ev = subprocess.run(
                            ["docker", "run", "--rm", "--network", "none", "-v", f"{tdir / 'tests'}:/tests:ro", "-v", f"{art_dir}:/logs/artifacts:ro", "-v", f"{ver_dir}:/logs/verifier", image, "bash", "/tests/test.sh"],
                            capture_output=True, text=True, timeout=600,
                        )
                        grade_out = (ev.stdout + "\n" + ev.stderr).strip()
                    except subprocess.TimeoutExpired:
                        grade_out = "[VERIFIER TIMEOUT after 600s]"
                    rjf = ver_dir / "reward.json"; rtxt = ver_dir / "reward.txt"
                    if rjf.exists():
                        rj = json.loads(rjf.read_text())
                        reward = float(rj.get("reward", 0.0))
                        partial = float(rj.get("partial", reward))
                        if "f2p_total" in rj:
                            f2p_str = f"{rj.get('f2p_passed',0)}/{rj.get('f2p_total',0)}"
                        if "p2p_total" in rj:
                            p2p_str = f"{rj.get('p2p_passed',0)}/{rj.get('p2p_total',0)}"
                    elif rtxt.exists():
                        reward = float(rtxt.read_text().strip())
                        partial = reward
            return {"task": tid, "suite": "deepswe1.1", "reward": reward, "partial_score": round(partial, 4), "f2p": f2p_str, "p2p": p2p_str, "patch_bytes": patch_bytes, "grade_tail": grade_out[-1200:], **{k: v for k, v in run.items() if k != "trace"}}
        finally:
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True)

    # Terminal-Bench 4.1
    env_img = f"tb4-env-{tid}:latest"; ver_img = f"tb4-ver-{tid}:latest"
    instr = extract_tb4_instruction(tid)
    cid = subprocess.run(["docker", "run", "-d", "--network", "none", env_img, "sleep", "14400"], capture_output=True, text=True, check=True).stdout.strip()
    vcid = ""
    try:
        ws = DockerWorkspace(cid)
        arch = subprocess.run(["docker", "exec", cid, "uname", "-m"], capture_output=True, text=True).stdout.strip()
        obin = ORACLE_LINUX_ARM64 if ("aarch64" in arch or "arm64" in arch) else ORACLE_LINUX_AMD64
        subprocess.run(["docker", "cp", obin, f"{cid}:/usr/local/bin/onto-oracle"], check=True)
        subprocess.run(["docker", "exec", cid, "chmod", "+x", "/usr/local/bin/onto-oracle"], check=True)

        tb_timeout = 3600 if args.timeout_s <= 0 else args.timeout_s
        run = run_full_stack_task(
            daemon, tid, instr, ws, False, tb_timeout, args.effort, args.seed, not args.no_sheriff,
            spec_source=args.spec_source, spec_cache_dir=Path(args.spec_cache_dir), refresh_spec=args.refresh_spec,
        )

        with tempfile.TemporaryDirectory(prefix=f"tb4_ver_{tid}_") as td:
            subprocess.run(["docker", "cp", f"{cid}:/app/.", td], check=True)
            vcid = subprocess.run(["docker", "run", "-d", "--network", "none", ver_img, "sleep", "1800"], capture_output=True, text=True, check=True).stdout.strip()
            subprocess.run(["docker", "cp", f"{td}/.", f"{vcid}:/app/"], check=True)
            subprocess.run(["docker", "exec", vcid, "bash", "-lc", "chmod -R a+rX /app && mkdir -p /logs && chown root:root /logs && chmod 755 /logs"], check=True)
            try:
                gp = subprocess.run(["docker", "exec", vcid, "bash", "/tests/test.sh"], capture_output=True, text=True, timeout=600)
                grade_out = (gp.stdout + "\n" + gp.stderr).strip()
                rc_ver = gp.returncode
            except subprocess.TimeoutExpired as te:
                out_s = (te.stdout.decode("utf-8", errors="replace") if isinstance(te.stdout, bytes) else (te.stdout or ""))
                err_s = (te.stderr.decode("utf-8", errors="replace") if isinstance(te.stderr, bytes) else (te.stderr or ""))
                grade_out = f"[VERIFIER TIMEOUT after 300s]\n{out_s}\n{err_s}".strip()
                rc_ver = 124
            rp = subprocess.run(["docker", "exec", vcid, "cat", "/logs/verifier/reward.txt"], capture_output=True, text=True)
            try:
                reward = float(rp.stdout.strip())
            except ValueError:
                reward = 1.0 if rc_ver == 0 else 0.0
            mp = re.findall(r"(\d+)\s+passed", grade_out); mf = re.findall(r"(\d+)\s+failed", grade_out)
            passed = int(mp[-1]) if mp else 0; failed = int(mf[-1]) if mf else 0
            partial = passed / max(1, passed + failed) if (passed + failed) > 0 else reward
        return {"task": tid, "suite": "tbench4", "reward": reward, "partial_score": round(partial, 4), "passed": passed, "failed": failed, "grade_tail": grade_out[-1200:], **{k: v for k, v in run.items() if k != "trace"}}
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
        if vcid:
            subprocess.run(["docker", "rm", "-f", vcid], capture_output=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="Comma-separated tasks (e.g. lb2_retry or mvcc-lsm-compaction,aiomonitor-task-snapshots-diff)")
    ap.add_argument("--effort", default="0.35")
    ap.add_argument("--timeout-s", type=int, default=0, help="0 = use official task.toml [agent].timeout_sec (10800s DeepSWE, 3600s TB4)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-sheriff", action="store_true")
    ap.add_argument("--spec-source", choices=["local", "astra"], default="local", help="Stage 2.5 Spec-Planner source: local (Inkling) or astra (Spec-Only 0-code-edit Factorization A/B)")
    ap.add_argument("--spec-cache-dir", default="/tmp/onto_spec_cache", help="Directory to cache/reuse frozen spec.onto JSONs")
    ap.add_argument("--refresh-spec", action="store_true", help="Force regenerating spec.onto even if cached")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    daemon = InklingDaemon(ctx=65536, policy=DEFAULT_POLICY, sheriff_adapter="")
    results = []
    try:
        for t in [x.strip() for x in args.tasks.split(",") if x.strip()]:
            print(f"\n=== [FULL-STACK] {t} ===", flush=True)
            r = eval_task(daemon, t, args)
            results.append(r)
            print(
                f"  => RESULT {t}: reward={r['reward']} part={r['partial_score']} "
                f"turns={r['turns']} writes={r['write_calls']} tok_s={r['avg_tok_s']} "
                f"zrk(p={r['zrk_pasted']}/k={r['zrk_packed']}) b5={r['burst5l_count']} "
                f"sh={r['pre_sheriff']}/{r['post_sheriff']} wall={r['agent_wall_s']}s",
                flush=True,
            )
            Path(args.out).write_text(json.dumps(results, indent=2))
    finally:
        daemon.close()

    solved = sum(1 for r in results if r["reward"] >= 0.9999)
    print(f"\n=== FULL-STACK SUMMARY: {solved}/{len(results)} PASS -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
