#!/usr/bin/env python3
"""
SWE Diff-Oracle — 100% Mechanical, Zero-LLM Patch Verification & Memory Ledger.

Four composable capabilities usable both as a Python library and via CLI
(`python3 swe_oracle.py ...`), supporting local workdirs and `--docker-cid <cid>`
execution inside `/app`:

  1. Diff Parser (`get_diff_changed_lines`):
     Maps `git diff -U0` (plus untracked non-hidden source files) -> `{rel_path: set[int]}`.
  2. Layer A — Diff Branch & Line Coverage Highlighter (`run_diff_coverage`):
     Auto-detects repo language (Python, Go, JS/TS, C++), runs tests with coverage,
     intersects strictly against changed/added diff lines, and produces a compact
     <= 25-line `highlight_report`.
  3. Layer B — Diff-Line Boundary Mutator (`run_diff_mutation`):
     Applies up to `max_mutants` surgical single-line mutations strictly inside
     changed non-comment/non-test diff lines, always restoring original files in
     `try/finally`, and reports surviving mutants (`file:line: orig -> mutated`).
  4. Layer C — Oracle Failure Ledger (`OracleLedger`):
     Persistent JSONL ledger in `/tmp/swe_oracle_<id>.jsonl` (never inside `/app`)
     emitting a crisp <= 150-token `[RULED-OUT APPROACHES & VERIFIED CONSTRAINTS]`
     rewind card.
  5. Layer D — Differential Property Fuzzer & Coverage-Signature Minimizer:
     `pairwise_cover`, `shrink_sequence`, `run_stateful_fuzzer`,
     `dedup_by_coverage`, `run_concurrency_fuzzer`, and
     `run_wire_command_fuzzer` (100% general, zero benchmark contamination).
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import datetime as _dt
import difflib
import inspect
import itertools
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Constants & Language Helpers
# ---------------------------------------------------------------------------

SOURCE_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".go": "go",
    ".js": "js",
    ".jsx": "js",
    ".mjs": "js",
    ".cjs": "js",
    ".ts": "js",
    ".tsx": "js",
    ".c": "cpp",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".h": "cpp",
    ".hh": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
}

IGNORED_DIR_NAMES = {
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    ".tox",
    ".pytest_cache",
    ".mypy_cache",
    "dist",
    "build",
    "target",
    "vendor",
}

TEST_FILE_RE = re.compile(
    r"(^|/)(tests?|__tests__|spec|specs)/|"
    r"(^|/)test_[^/]+\.py$|"
    r"_test\.(py|go|js|ts|jsx|tsx|c|cc|cpp)$|"
    r"\.(test|spec)\.(js|ts|jsx|tsx|mjs|cjs)$|"
    r"(^|/)conftest\.py$",
    re.IGNORECASE,
)

COMPILE_ERR_RE = re.compile(
    r"SyntaxError:|IndentationError:|TabError:|NameError: name .+ is not defined|"
    r"compilation failed|\[build failed\]|cannot use .+ as .+ in|"
    r"syntax error:|undefined:|error: expected|error: no matching|"
    r"error TS\d{4}:|SyntaxError: Unexpected token|ParseError",
    re.IGNORECASE,
)


def _is_test_file(rel_path: str) -> bool:
    return bool(TEST_FILE_RE.search(rel_path.replace("\\", "/")))


def _is_hidden_or_ignored(rel_path: str) -> bool:
    parts = Path(rel_path).parts
    for p in parts:
        if p.startswith(".") or p in IGNORED_DIR_NAMES:
            return True
    if rel_path.endswith(".min.js") or rel_path.endswith(".min.css"):
        return True
    return False


def _lang_for_file(rel_path: str) -> str:
    return SOURCE_EXTENSIONS.get(Path(rel_path).suffix.lower(), "unknown")


def _estimate_tokens(text: str) -> int:
    """Conservative token estimator (never under-counts typical BPE tokenizers)."""
    if not text:
        return 0
    word_est = len(text.split())
    char_est = (len(text) + 3) // 4
    return max(word_est, char_est)


# ---------------------------------------------------------------------------
# Execution Environment (Local workdir or Docker container)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class CmdResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    elapsed_s: float

    @property
    def combined_output(self) -> str:
        if self.stdout and self.stderr:
            return f"{self.stdout}\n{self.stderr}"
        return self.stdout or self.stderr


class ExecEnv:
    """Uniform command and file-I/O abstraction over a local repo or Docker container."""

    def __init__(self, workdir: str | Path = ".", docker_cid: str | None = None) -> None:
        self.docker_cid = docker_cid.strip() if docker_cid else None
        if self.docker_cid:
            self.workdir = str(workdir) if str(workdir) != "." else "/app"
        else:
            self.workdir = str(Path(workdir).resolve())

    def run(
        self,
        cmd: str | list[str],
        *,
        timeout_s: float = 30.0,
        env: dict[str, str] | None = None,
        input_bytes: bytes | None = None,
    ) -> CmdResult:
        t0 = time.monotonic()
        if self.docker_cid:
            docker_cmd: list[str] = ["docker", "exec"]
            if input_bytes is not None:
                docker_cmd.append("-i")
            docker_cmd.extend(["-w", self.workdir])
            if env:
                for k, v in env.items():
                    docker_cmd.extend(["-e", f"{k}={v}"])
            docker_cmd.append(self.docker_cid)
            if isinstance(cmd, str):
                docker_cmd.extend(["sh", "-lc", cmd])
            else:
                docker_cmd.extend(cmd)
            try:
                proc = subprocess.run(
                    docker_cmd,
                    input=input_bytes,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=timeout_s,
                )
                return CmdResult(
                    returncode=proc.returncode,
                    stdout=proc.stdout.decode("utf-8", errors="replace"),
                    stderr=proc.stderr.decode("utf-8", errors="replace"),
                    timed_out=False,
                    elapsed_s=time.monotonic() - t0,
                )
            except subprocess.TimeoutExpired as exc:
                out = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                err = (exc.stderr or b"").decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                return CmdResult(
                    returncode=124,
                    stdout=out,
                    stderr=err,
                    timed_out=True,
                    elapsed_s=time.monotonic() - t0,
                )

        run_env = os.environ.copy()
        if env:
            run_env.update(env)
        try:
            proc = subprocess.run(
                cmd,
                shell=isinstance(cmd, str),
                cwd=self.workdir,
                env=run_env,
                input=input_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_s,
            )
            return CmdResult(
                returncode=proc.returncode,
                stdout=proc.stdout.decode("utf-8", errors="replace"),
                stderr=proc.stderr.decode("utf-8", errors="replace"),
                timed_out=False,
                elapsed_s=time.monotonic() - t0,
            )
        except subprocess.TimeoutExpired as exc:
            out = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = (exc.stderr or b"").decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return CmdResult(
                returncode=124,
                stdout=out,
                stderr=err,
                timed_out=True,
                elapsed_s=time.monotonic() - t0,
            )

    def read_text(self, rel_path: str) -> str | None:
        if self.docker_cid:
            res = self.run(["cat", "--", rel_path], timeout_s=10.0)
            return res.stdout if res.returncode == 0 else None
        p = Path(self.workdir) / rel_path
        if not p.is_file():
            return None
        return p.read_bytes().decode("utf-8", errors="replace")

    def read_abs_text(self, abs_path: str) -> str | None:
        if self.docker_cid:
            res = self.run(["cat", "--", abs_path], timeout_s=10.0)
            return res.stdout if res.returncode == 0 else None
        p = Path(abs_path)
        if not p.is_file():
            return None
        return p.read_bytes().decode("utf-8", errors="replace")

    def write_text(self, rel_path: str, content: str) -> None:
        data = content.encode("utf-8")
        if self.docker_cid:
            res = self.run(
                ["sh", "-c", 'cat > "$1"', "_", rel_path],
                timeout_s=10.0,
                input_bytes=data,
            )
            if res.returncode != 0:
                raise RuntimeError(f"Failed to write {rel_path} in container {self.docker_cid}: {res.stderr}")
            return
        p = Path(self.workdir) / rel_path
        p.write_bytes(data)

    def write_abs_text(self, abs_path: str, content: str) -> None:
        data = content.encode("utf-8")
        if self.docker_cid:
            parent = os.path.dirname(abs_path)
            res = self.run(
                ["sh", "-c", 'mkdir -p "$1" && cat > "$2"', "_", parent, abs_path],
                timeout_s=10.0,
                input_bytes=data,
            )
            if res.returncode != 0:
                raise RuntimeError(f"Failed to write {abs_path} in container: {res.stderr}")
            return
        p = Path(abs_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def exists(self, rel_path: str) -> bool:
        if self.docker_cid:
            return self.run(["test", "-e", rel_path], timeout_s=5.0).returncode == 0
        return (Path(self.workdir) / rel_path).exists()

    def has_cmd(self, name: str) -> bool:
        if self.docker_cid:
            return self.run(f"command -v {shlex.quote(name)} >/dev/null 2>&1", timeout_s=5.0).returncode == 0
        return shutil.which(name) is not None

    def rm_rf_tmp(self, abs_path: str) -> None:
        if not abs_path.startswith("/tmp/"):
            return
        if self.docker_cid:
            self.run(["rm", "-rf", "--", abs_path], timeout_s=5.0)
        else:
            p = Path(abs_path)
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


def _coerce_env(env_or_workdir: ExecEnv | str | Path, docker_cid: str | None = None) -> ExecEnv:
    if isinstance(env_or_workdir, ExecEnv):
        return env_or_workdir
    return ExecEnv(workdir=env_or_workdir, docker_cid=docker_cid)


# ---------------------------------------------------------------------------
# 1. Diff Parser (`get_diff_changed_lines`)
# ---------------------------------------------------------------------------

HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _unquote_git_path(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith('"') and raw.endswith('"'):
        try:
            raw = bytes(raw[1:-1], "utf-8").decode("unicode_escape")
        except Exception:
            raw = raw[1:-1]
    if raw.startswith("b/"):
        raw = raw[2:]
    return raw


def parse_unified_diff_u0(diff_text: str) -> dict[str, set[int]]:
    """Parse `git diff -U0` output into `{rel_path: set[1-indexed line numbers]}`."""
    changed: dict[str, set[int]] = {}
    cur_file: str | None = None
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            target = line[4:].strip()
            if target == "/dev/null":
                cur_file = None
            else:
                cur_file = _unquote_git_path(target)
            continue
        if cur_file is None:
            continue
        m = HUNK_RE.match(line)
        if m:
            start = int(m.group(1))
            count = int(m.group(2)) if m.group(2) is not None else 1
            if count > 0:
                changed.setdefault(cur_file, set()).update(range(start, start + count))
    return changed


DEFAULT_SNAPSHOT_DIR = "/tmp/swe_oracle_snapshot"


def create_snapshot(
    env_or_workdir: ExecEnv | str | Path = ".",
    *,
    docker_cid: str | None = None,
    snapshot_dir: str = DEFAULT_SNAPSHOT_DIR,
) -> dict[str, Any]:
    """
    Save a lightweight baseline snapshot of source files under `/tmp/...`
    (NEVER inside `/app`) so non-git containers can compute exact line diffs.
    """
    env = _coerce_env(env_or_workdir, docker_cid=docker_cid)
    if not snapshot_dir.startswith("/tmp/"):
        raise ValueError(f"snapshot_dir must be under /tmp/: {snapshot_dir}")
    env.rm_rf_tmp(snapshot_dir)

    snap_script = (
        "import os, shutil, sys\n"
        "src, dst = sys.argv[1], sys.argv[2]\n"
        "skip = {'.git','__pycache__','node_modules','.venv','venv','.tox','.pytest_cache','dist','build','target','vendor'}\n"
        "exts = {'.py','.go','.js','.jsx','.mjs','.cjs','.ts','.tsx','.c','.cc','.cpp','.cxx','.h','.hh','.hpp','.hxx'}\n"
        "count = 0\n"
        "os.makedirs(dst, exist_ok=True)\n"
        "for root, dirs, files in os.walk(src):\n"
        "    dirs[:] = [d for d in dirs if not d.startswith('.') and d not in skip]\n"
        "    for fn in files:\n"
        "        if fn.startswith('.'): continue\n"
        "        if os.path.splitext(fn)[1].lower() not in exts: continue\n"
        "        fp = os.path.join(root, fn)\n"
        "        rel = os.path.relpath(fp, src)\n"
        "        out = os.path.join(dst, rel)\n"
        "        os.makedirs(os.path.dirname(out), exist_ok=True)\n"
        "        shutil.copy2(fp, out)\n"
        "        count += 1\n"
        "print(count)\n"
    )
    if env.has_cmd("python3"):
        res = env.run(["python3", "-c", snap_script, env.workdir, snapshot_dir], timeout_s=15.0)
        copied = int(res.stdout.strip()) if res.returncode == 0 and res.stdout.strip().isdigit() else 0
    else:
        res = env.run(
            f"mkdir -p {shlex.quote(snapshot_dir)} && cp -R {shlex.quote(env.workdir)}/. {shlex.quote(snapshot_dir)}/",
            timeout_s=15.0,
        )
        copied = -1 if res.returncode != 0 else 1
    return {"snapshot_dir": snapshot_dir, "files_copied": copied, "ok": res.returncode == 0}


def _diff_against_snapshot(env: ExecEnv, snapshot_dir: str) -> dict[str, set[int]]:
    """Compute `{rel_path: set[1-indexed changed lines]}` against a `/tmp/...` snapshot."""
    diff_script = (
        "import difflib, json, os, re, sys\n"
        "src, snap = sys.argv[1], sys.argv[2]\n"
        "if not os.path.isdir(snap): print('{}'); sys.exit(0)\n"
        "skip = {'.git','__pycache__','node_modules','.venv','venv','.tox','.pytest_cache','dist','build','target','vendor'}\n"
        "exts = {'.py','.go','.js','.jsx','.mjs','.cjs','.ts','.tsx','.c','.cc','.cpp','.cxx','.h','.hh','.hpp','.hxx'}\n"
        "hunk_re = re.compile(r'^@@ -\\d+(?:,\\d+)? \\+(\\d+)(?:,(\\d+))? @@')\n"
        "out = {}\n"
        "for root, dirs, files in os.walk(src):\n"
        "    dirs[:] = [d for d in dirs if not d.startswith('.') and d not in skip]\n"
        "    for fn in files:\n"
        "        if fn.startswith('.'): continue\n"
        "        if os.path.splitext(fn)[1].lower() not in exts: continue\n"
        "        fp = os.path.join(root, fn)\n"
        "        rel = os.path.relpath(fp, src).replace(os.sep, '/')\n"
        "        sp = os.path.join(snap, rel)\n"
        "        cur = open(fp, 'r', encoding='utf-8', errors='replace').read().splitlines()\n"
        "        if not os.path.isfile(sp):\n"
        "            if cur: out[rel] = list(range(1, len(cur) + 1))\n"
        "            continue\n"
        "        old = open(sp, 'r', encoding='utf-8', errors='replace').read().splitlines()\n"
        "        if cur == old: continue\n"
        "        lns = set()\n"
        "        for ln in difflib.unified_diff(old, cur, n=0):\n"
        "            m = hunk_re.match(ln)\n"
        "            if m:\n"
        "                s = int(m.group(1))\n"
        "                c = int(m.group(2)) if m.group(2) is not None else 1\n"
        "                if c > 0: lns.update(range(s, s + c))\n"
        "        if lns: out[rel] = sorted(lns)\n"
        "print(json.dumps(out))\n"
    )
    if env.has_cmd("python3"):
        res = env.run(["python3", "-c", diff_script, env.workdir, snapshot_dir], timeout_s=15.0)
        if res.returncode == 0 and res.stdout.strip():
            try:
                raw = json.loads(res.stdout)
                return {k: set(v) for k, v in raw.items() if v and not _is_hidden_or_ignored(k)}
            except Exception:
                return {}
    return {}


def get_diff_changed_lines(
    env_or_workdir: ExecEnv | str | Path = ".",
    *,
    docker_cid: str | None = None,
    base_ref: str | None = None,
    include_untracked: bool = True,
    snapshot_dir: str | None = DEFAULT_SNAPSHOT_DIR,
    files: list[str] | None = None,
) -> dict[str, set[int]]:
    """
    Return `{rel_path: set[int]}` of added/modified 1-indexed line numbers.
    Uses `git -c safe.directory=* diff -U0` when inside a git repo; gracefully falls
    back to `/tmp/...` snapshot diffing or explicit `files` in non-git containers.
    """
    env = _coerce_env(env_or_workdir, docker_cid=docker_cid)

    if files:
        out_explicit: dict[str, set[int]] = {}
        for rel in files:
            rel_c = rel.strip().lstrip("./")
            if not rel_c or _is_hidden_or_ignored(rel_c):
                continue
            txt = env.read_text(rel_c)
            if txt is not None:
                n = len(txt.splitlines())
                if n > 0:
                    out_explicit[rel_c] = set(range(1, n + 1))
        return out_explicit

    git_prefix = ["git", "-c", "safe.directory=*"]
    is_git_repo = env.has_cmd("git") and (
        env.run([*git_prefix, "rev-parse", "--is-inside-work-tree"], timeout_s=5.0).returncode == 0
    )

    if not is_git_repo:
        if snapshot_dir:
            snap_diff = _diff_against_snapshot(env, snapshot_dir)
            if snap_diff:
                return snap_diff
        return {}

    diff_out = ""
    if base_ref:
        res = env.run([*git_prefix, "diff", "-U0", "--no-color", base_ref], timeout_s=15.0)
        diff_out = res.stdout
    else:
        # `git diff -U0 HEAD` captures both staged and unstaged changes against HEAD.
        res = env.run([*git_prefix, "diff", "-U0", "--no-color", "HEAD"], timeout_s=15.0)
        if res.returncode == 0:
            diff_out = res.stdout
        else:
            # Repo may have no commits yet; combine unstaged + cached.
            r1 = env.run([*git_prefix, "diff", "-U0", "--no-color"], timeout_s=15.0)
            r2 = env.run([*git_prefix, "diff", "-U0", "--no-color", "--cached"], timeout_s=15.0)
            diff_out = f"{r1.stdout}\n{r2.stdout}"

    changed = parse_unified_diff_u0(diff_out)

    if include_untracked:
        ut = env.run([*git_prefix, "ls-files", "--others", "--exclude-standard"], timeout_s=10.0)
        if ut.returncode == 0:
            for raw_rel in ut.stdout.splitlines():
                rel = raw_rel.strip()
                if not rel or _is_hidden_or_ignored(rel):
                    continue
                if _lang_for_file(rel) == "unknown":
                    continue
                content = env.read_text(rel)
                if content is None:
                    continue
                n_lines = len(content.splitlines())
                if n_lines > 0:
                    changed.setdefault(rel, set()).update(range(1, n_lines + 1))

    # Filter out hidden / ignored paths cleanly
    return {
        k: v
        for k, v in changed.items()
        if v and not _is_hidden_or_ignored(k)
    }


# ---------------------------------------------------------------------------
# Language & Default Test Command Detection
# ---------------------------------------------------------------------------


def detect_language(
    env: ExecEnv,
    diff_lines: dict[str, set[int]] | None = None,
) -> str:
    """Detect primary language from diff files first, then repo root markers."""
    if diff_lines:
        counts: dict[str, int] = {}
        for rel in diff_lines:
            lang = _lang_for_file(rel)
            if lang != "unknown":
                weight = 1 if _is_test_file(rel) else 3
                counts[lang] = counts.get(lang, 0) + weight
        if counts:
            return max(counts.items(), key=lambda kv: kv[1])[0]

    if env.exists("go.mod"):
        return "go"
    if env.exists("pyproject.toml") or env.exists("setup.py") or env.exists("pytest.ini"):
        return "python"
    if env.exists("package.json") or env.exists("tsconfig.json"):
        return "js"
    if env.exists("CMakeLists.txt"):
        return "cpp"

    # Fallback: check tracked files (or top-level files in non-git workdirs)
    ls = env.run(["git", "-c", "safe.directory=*", "ls-files"], timeout_s=5.0)
    if ls.returncode == 0 and ls.stdout.strip():
        file_list = ls.stdout.splitlines()[:500]
    else:
        ls2 = env.run(["ls", "-1"], timeout_s=5.0)
        file_list = ls2.stdout.splitlines()[:500] if ls2.returncode == 0 else []
    counts = {}
    for rel in file_list:
        lang = _lang_for_file(rel.strip())
        if lang != "unknown":
            counts[lang] = counts.get(lang, 0) + 1
    if counts:
        return max(counts.items(), key=lambda kv: kv[1])[0]
    return "unknown"


def detect_default_test_cmd(env: ExecEnv, language: str) -> str:
    if language == "python":
        if env.has_cmd("pytest"):
            return "pytest -q"
        return "python3 -m unittest discover -q"
    if language == "go":
        return "go test ./..."
    if language == "js":
        pkg_raw = env.read_text("package.json")
        if pkg_raw:
            try:
                pkg = json.loads(pkg_raw)
                deps = {
                    **pkg.get("dependencies", {}),
                    **pkg.get("devDependencies", {}),
                }
                scripts = pkg.get("scripts", {})
                if "vitest" in deps or "vitest" in scripts.get("test", ""):
                    return "npx vitest run"
                if "jest" in deps or "jest" in scripts.get("test", ""):
                    return "npx jest"
                if "test" in scripts:
                    return "npm test --silent"
            except Exception:
                pass
        return "node --test"
    if language == "cpp":
        if env.exists("build/CTestTestfile.cmake"):
            return "ctest --test-dir build --output-on-failure"
        if env.exists("Makefile"):
            return "make test"
        return "ctest --output-on-failure"
    return "pytest -q"


# ---------------------------------------------------------------------------
# 2. Layer A — Mechanical Diff Branch & Line Coverage Highlighter
# ---------------------------------------------------------------------------

# Stdlib Python tracer injected via a temporary sitecustomize.py when
# third-party `coverage.py` is not installed. Zero external dependencies,
# zero edits to the repo tree.
_PY_SITECUSTOMIZE_TRACER = r'''
import atexit
import importlib.util as _ilu
import json
import os
import sys
import threading

# Chain-load any downstream sitecustomize.py (e.g. Homebrew / distro / venv)
_THIS_DIR = os.path.realpath(os.path.dirname(__file__))
for _entry in list(sys.path):
    if not _entry:
        continue
    try:
        if os.path.realpath(_entry) == _THIS_DIR:
            continue
    except OSError:
        continue
    _cand = os.path.join(_entry, "sitecustomize.py")
    if os.path.isfile(_cand):
        try:
            _spec = _ilu.spec_from_file_location("_swe_chained_sitecustomize", _cand)
            if _spec and _spec.loader:
                _mod = _ilu.module_from_spec(_spec)
                _spec.loader.exec_module(_mod)
        except Exception:
            pass
        break

_OUT = os.environ.get("SWE_ORACLE_COV_OUT")
_ROOT = os.environ.get("SWE_ORACLE_COV_ROOT")

if _OUT and _ROOT:
    _ROOT_REAL = os.path.realpath(_ROOT)
    _ROOT_PREFIX = _ROOT_REAL.rstrip(os.sep) + os.sep
    _LINES = {}
    _ARCS = {}
    _PREV = {}
    _PATH_CACHE = {}

    def _rel_if_in_root(filename):
        cached = _PATH_CACHE.get(filename)
        if cached is not None:
            return cached
        if not filename or filename.startswith("<"):
            _PATH_CACHE[filename] = ""
            return ""
        real = os.path.realpath(filename)
        if real.startswith(_ROOT_PREFIX):
            rel = os.path.relpath(real, _ROOT_REAL).replace(os.sep, "/")
            _PATH_CACHE[filename] = rel
            return rel
        _PATH_CACHE[filename] = ""
        return ""

    def _trace(frame, event, arg):
        if event == "call":
            rel = _rel_if_in_root(frame.f_code.co_filename)
            if not rel:
                return None
            _PREV[id(frame)] = frame.f_lineno
            return _trace
        if event == "line":
            rel = _rel_if_in_root(frame.f_code.co_filename)
            if not rel:
                return None
            ln = frame.f_lineno
            s = _LINES.get(rel)
            if s is None:
                s = set()
                _LINES[rel] = s
            s.add(ln)
            fid = id(frame)
            prev = _PREV.get(fid)
            if prev is not None and prev != ln:
                a = _ARCS.get(rel)
                if a is None:
                    a = set()
                    _ARCS[rel] = a
                a.add((prev, ln))
            _PREV[fid] = ln
            return _trace
        if event == "return":
            _PREV.pop(id(frame), None)
        return _trace

    sys.settrace(_trace)
    threading.settrace(_trace)

    def _dump():
        sys.settrace(None)
        threading.settrace(None)
        # Merge with existing file if subprocesses also ran
        merged_lines = {k: set(v) for k, v in _LINES.items()}
        merged_arcs = {k: set(v) for k, v in _ARCS.items()}
        if os.path.exists(_OUT):
            try:
                with open(_OUT, "r", encoding="utf-8") as fh:
                    old = json.load(fh)
                for k, vals in old.get("lines", {}).items():
                    merged_lines.setdefault(k, set()).update(vals)
                for k, vals in old.get("arcs", {}).items():
                    merged_arcs.setdefault(k, set()).update(tuple(x) for x in vals)
            except Exception:
                pass
        payload = {
            "lines": {k: sorted(v) for k, v in merged_lines.items()},
            "arcs": {k: sorted(list(v)) for k, v in merged_arcs.items()},
        }
        try:
            tmp_out = _OUT + ".tmp"
            with open(tmp_out, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            os.replace(tmp_out, _OUT)
        except Exception:
            pass

    atexit.register(_dump)
'''


def _py_executable_and_branch_info(source: str) -> tuple[set[int], list[dict[str, Any]]]:
    """
    Use Python `ast` to identify executable statement lines and branch structures
    (if/elif/else, loops, try/except) in `source`.
    """
    exec_lines: set[int] = set()
    branches: list[dict[str, Any]] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        # Fallback: non-blank, non-comment lines
        for idx, raw in enumerate(source.splitlines(), start=1):
            s = raw.strip()
            if s and not s.startswith("#"):
                exec_lines.add(idx)
        return exec_lines, branches

    # Identify pure docstring Expr nodes so we don't mark docstrings as executable
    docstring_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    docstring_nodes.add(id(node.body[0]))

    def _first_exec_lines(stmts: list[ast.stmt]) -> set[int]:
        out: set[int] = set()
        for st in stmts:
            if id(st) in docstring_nodes:
                continue
            if hasattr(st, "lineno"):
                out.add(st.lineno)
        return out

    for node in ast.walk(tree):
        if isinstance(node, ast.stmt):
            if id(node) in docstring_nodes:
                continue
            if hasattr(node, "lineno"):
                exec_lines.add(node.lineno)
        if isinstance(node, ast.If):
            true_lines = _first_exec_lines(node.body)
            false_lines = _first_exec_lines(node.orelse)
            branches.append(
                {
                    "kind": "if",
                    "line": node.lineno,
                    "true_lines": true_lines,
                    "false_lines": false_lines,
                    "has_else": bool(node.orelse),
                    "end_lineno": getattr(node, "end_lineno", node.lineno),
                }
            )
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            branches.append(
                {
                    "kind": "loop",
                    "line": node.lineno,
                    "true_lines": _first_exec_lines(node.body),
                    "false_lines": _first_exec_lines(node.orelse),
                    "has_else": bool(node.orelse),
                    "end_lineno": getattr(node, "end_lineno", node.lineno),
                }
            )
        elif isinstance(node, ast.ExceptHandler):
            branches.append(
                {
                    "kind": "except",
                    "line": node.lineno,
                    "true_lines": _first_exec_lines(node.body),
                    "false_lines": set(),
                    "has_else": False,
                    "end_lineno": getattr(node, "end_lineno", node.lineno),
                }
            )
    return exec_lines, branches


def _parse_go_coverprofile(
    profile_text: str,
    go_mod_module: str | None,
    target_files: set[str],
) -> tuple[dict[str, set[int]], dict[str, set[int]], dict[str, list[dict[str, Any]]]]:
    """
    Parse Go `-coverprofile` output into:
      covered_lines[rel], uncovered_lines[rel], uncovered_blocks[rel]
    """
    covered: dict[str, set[int]] = {}
    uncovered_raw: dict[str, set[int]] = {}
    uncovered_blocks: dict[str, list[dict[str, Any]]] = {}

    line_re = re.compile(r"^(.+):(\d+)\.\d+,(\d+)\.\d+\s+\d+\s+(\d+)$")
    mod_prefix = (go_mod_module.rstrip("/") + "/") if go_mod_module else None

    for raw in profile_text.splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("mode:"):
            continue
        m = line_re.match(raw)
        if not m:
            continue
        pkg_file, s_ln, e_ln, count_s = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))

        rel: str | None = None
        if mod_prefix and pkg_file.startswith(mod_prefix):
            cand = pkg_file[len(mod_prefix):]
            if cand in target_files:
                rel = cand
        if rel is None:
            for tf in target_files:
                if pkg_file == tf or pkg_file.endswith("/" + tf):
                    rel = tf
                    break
        if rel is None:
            continue

        span = range(s_ln, e_ln + 1)
        if count_s > 0:
            covered.setdefault(rel, set()).update(span)
        else:
            uncovered_raw.setdefault(rel, set()).update(span)
            uncovered_blocks.setdefault(rel, []).append(
                {"start": s_ln, "end": e_ln, "count": count_s}
            )

    # Lines partially covered by another block on the same line count as covered for line-level,
    # while the 0-count block remains reported in uncovered_blocks.
    uncovered: dict[str, set[int]] = {}
    for rel, u_set in uncovered_raw.items():
        cov_set = covered.get(rel, set())
        rem = u_set - cov_set
        if rem:
            uncovered[rel] = rem

    return covered, uncovered, uncovered_blocks


def _parse_istanbul_json(
    cov_json: dict[str, Any],
    workdir: str,
    target_files: set[str],
) -> tuple[dict[str, set[int]], dict[str, set[int]], dict[str, list[dict[str, Any]]]]:
    """Parse Jest/Vitest/Istanbul `coverage-final.json`."""
    covered: dict[str, set[int]] = {}
    uncovered: dict[str, set[int]] = {}
    uncovered_branches: dict[str, list[dict[str, Any]]] = {}

    norm_root = workdir.rstrip("/") + "/"
    for fpath, info in cov_json.items():
        norm_f = fpath.replace("\\", "/")
        rel: str | None = None
        if norm_f.startswith(norm_root):
            cand = norm_f[len(norm_root):]
            if cand in target_files:
                rel = cand
        if rel is None:
            for tf in target_files:
                if norm_f == tf or norm_f.endswith("/" + tf):
                    rel = tf
                    break
        if rel is None:
            continue

        stmt_map = info.get("statementMap", {})
        s_counts = info.get("s", {})
        cov_l: set[int] = set()
        uncov_l: set[int] = set()
        for sid, loc in stmt_map.items():
            cnt = s_counts.get(sid, 0)
            s_ln = loc.get("start", {}).get("line")
            e_ln = loc.get("end", {}).get("line", s_ln)
            if s_ln is None:
                continue
            rng = range(int(s_ln), int(e_ln) + 1)
            if cnt > 0:
                cov_l.update(rng)
            else:
                uncov_l.update(rng)
        covered[rel] = cov_l
        if uncov_l - cov_l:
            uncovered[rel] = uncov_l - cov_l

        branch_map = info.get("branchMap", {})
        b_counts = info.get("b", {})
        for bid, binfo in branch_map.items():
            counts = b_counts.get(bid, [])
            b_line = binfo.get("loc", {}).get("start", {}).get("line") or binfo.get("line")
            b_type = binfo.get("type", "branch")
            for idx, cnt in enumerate(counts):
                if cnt == 0 and b_line is not None:
                    uncovered_branches.setdefault(rel, []).append(
                        {"line": int(b_line), "detail": f"{b_type} arm #{idx} never taken"}
                    )
    return covered, uncovered, uncovered_branches


def _parse_lcov(
    lcov_text: str,
    workdir: str,
    target_files: set[str],
) -> tuple[dict[str, set[int]], dict[str, set[int]], dict[str, list[dict[str, Any]]]]:
    """Parse LCOV (`lcov.info`) output."""
    covered: dict[str, set[int]] = {}
    uncovered: dict[str, set[int]] = {}
    uncovered_branches: dict[str, list[dict[str, Any]]] = {}
    norm_root = workdir.rstrip("/") + "/"
    cur_rel: str | None = None

    for raw in lcov_text.splitlines():
        line = raw.strip()
        if line.startswith("SF:"):
            sf = line[3:].replace("\\", "/")
            cur_rel = None
            if sf.startswith(norm_root) and sf[len(norm_root):] in target_files:
                cur_rel = sf[len(norm_root):]
            else:
                for tf in target_files:
                    if sf == tf or sf.endswith("/" + tf):
                        cur_rel = tf
                        break
        elif line == "end_of_record":
            cur_rel = None
        elif cur_rel and line.startswith("DA:"):
            parts = line[3:].split(",")
            if len(parts) >= 2:
                ln, hits = int(parts[0]), int(parts[1])
                if hits > 0:
                    covered.setdefault(cur_rel, set()).add(ln)
                else:
                    uncovered.setdefault(cur_rel, set()).add(ln)
        elif cur_rel and line.startswith("BRDA:"):
            parts = line[5:].split(",")
            if len(parts) >= 4 and (parts[3] == "0" or parts[3] == "-"):
                uncovered_branches.setdefault(cur_rel, []).append(
                    {"line": int(parts[0]), "detail": f"branch {parts[1]}:{parts[2]} never taken"}
                )
    for rel, cov_s in covered.items():
        if rel in uncovered:
            uncovered[rel] -= cov_s
    return covered, uncovered, uncovered_branches


def _parse_gcov(
    gcov_text: str,
) -> tuple[set[int], set[int], list[dict[str, Any]]]:
    """Parse `.gcov` text output into (covered_lines, uncovered_lines, uncovered_branches)."""
    covered: set[int] = set()
    uncovered: set[int] = set()
    uncov_branches: list[dict[str, Any]] = []
    last_ln: int | None = None

    for raw in gcov_text.splitlines():
        if raw.startswith("branch "):
            if last_ln is not None and ("taken 0" in raw or "never executed" in raw):
                uncov_branches.append({"line": last_ln, "detail": raw.strip()})
            continue
        parts = raw.split(":", 2)
        if len(parts) < 3:
            continue
        cnt_s, ln_s = parts[0].strip(), parts[1].strip()
        if not ln_s.isdigit():
            continue
        ln = int(ln_s)
        if ln == 0:
            continue
        last_ln = ln
        if cnt_s.startswith("#####") or cnt_s.startswith("====="):
            uncovered.add(ln)
        elif cnt_s != "-":
            covered.add(ln)
    return covered, uncovered, uncov_branches


def _build_highlight_report(
    *,
    language: str,
    tool: str,
    tests_passed: bool,
    covered_diff: list[dict[str, Any]],
    uncovered_diff: list[dict[str, Any]],
    uncovered_branches: list[dict[str, Any]],
    coverage_pct: float,
    error: str | None = None,
    max_lines: int = 25,
) -> str:
    """Build a crisp, prompt-ready `<= 25`-line diff-coverage highlight report."""
    lines: list[str] = []
    status = "PASS" if tests_passed else "FAIL"
    lines.append(
        f"[DIFF COVERAGE] lang={language} tool={tool} tests={status} "
        f"diff_cov={coverage_pct:.1f}% ({len(covered_diff)}/{len(covered_diff) + len(uncovered_diff)} lines)"
    )
    if error:
        lines.append(f"  note: {error[:140]}")

    if not uncovered_diff and not uncovered_branches:
        if not error:
            lines.append("  All executable changed/added diff lines and detected branches are covered.")
        return "\n".join(lines[:max_lines])

    # Reserve space cleanly so total lines <= max_lines
    if uncovered_diff:
        lines.append("Uncovered diff lines:")
        budget_lines = max_lines - len(lines) - (min(len(uncovered_branches), 6) + (2 if uncovered_branches else 0))
        budget_lines = max(budget_lines, 3)
        shown = uncovered_diff[:budget_lines]
        for item in shown:
            snippet = item["code"].strip()
            if len(snippet) > 90:
                snippet = snippet[:87] + "..."
            lines.append(f"  {item['file']}:{item['line']}: {snippet}")
        rem = len(uncovered_diff) - len(shown)
        if rem > 0 and len(lines) < max_lines:
            lines.append(f"  ... (+{rem} more uncovered diff lines)")

    if uncovered_branches and len(lines) < max_lines - 1:
        lines.append("Uncovered diff branches:")
        avail = max_lines - len(lines)
        to_show = uncovered_branches[: max(1, avail - 1)] if len(uncovered_branches) > avail else uncovered_branches
        for b in to_show:
            snippet = b.get("code", "").strip()
            if len(snippet) > 65:
                snippet = snippet[:62] + "..."
            suffix = f" | {snippet}" if snippet else ""
            lines.append(f"  {b['file']}:{b['line']}: {b['detail']}{suffix}")
        rem_b = len(uncovered_branches) - len(to_show)
        if rem_b > 0 and len(lines) < max_lines:
            lines.append(f"  ... (+{rem_b} more uncovered branches)")

    return "\n".join(lines[:max_lines])


def run_diff_coverage(
    env_or_workdir: ExecEnv | str | Path = ".",
    *,
    docker_cid: str | None = None,
    test_cmd: str | None = None,
    base_ref: str | None = None,
    timeout_s: float = 60.0,
    include_test_files: bool = False,
    diff_lines: dict[str, set[int]] | None = None,
    snapshot_dir: str | None = DEFAULT_SNAPSHOT_DIR,
    files: list[str] | None = None,
) -> dict[str, Any]:
    """
    Layer A: Run repo tests with coverage and intersect strictly against `git diff`
    changed/added lines.
    """
    t0 = time.monotonic()
    env = _coerce_env(env_or_workdir, docker_cid=docker_cid)
    all_diff = (
        diff_lines
        if diff_lines is not None
        else get_diff_changed_lines(
            env, base_ref=base_ref, snapshot_dir=snapshot_dir, files=files
        )
    )

    # Filter to non-test source files unless requested or only test files changed
    target_diff: dict[str, set[int]] = {}
    for rel, lns in all_diff.items():
        if _lang_for_file(rel) == "unknown":
            continue
        if not include_test_files and _is_test_file(rel):
            continue
        target_diff[rel] = set(lns)
    if not target_diff and all_diff:
        target_diff = {k: set(v) for k, v in all_diff.items() if _lang_for_file(k) != "unknown"}

    language = detect_language(env, target_diff or all_diff)
    effective_test_cmd = test_cmd or detect_default_test_cmd(env, language)

    if not target_diff:
        elapsed = time.monotonic() - t0
        report = f"[DIFF COVERAGE] lang={language} tool=none diff_cov=100.0% (0/0 lines)\n  No source diff lines found."
        return {
            "language": language,
            "tool": "none",
            "test_cmd": effective_test_cmd,
            "tests_passed": True,
            "test_returncode": 0,
            "elapsed_s": round(elapsed, 3),
            "diff_files": [],
            "covered_diff_lines": [],
            "uncovered_diff_lines": [],
            "uncovered_branches": [],
            "coverage_pct": 100.0,
            "highlight_report": report,
            "error": None,
        }

    # Pre-read file contents for snippets & AST analysis
    file_texts: dict[str, list[str]] = {}
    for rel in target_diff:
        txt = env.read_text(rel) or ""
        file_texts[rel] = txt.splitlines()

    def _snippet(rel: str, ln: int) -> str:
        arr = file_texts.get(rel, [])
        return arr[ln - 1] if 1 <= ln <= len(arr) else ""

    uid = uuid.uuid4().hex[:10]
    tool_used = "none"
    tests_passed = False
    no_tests_collected = False
    test_rc = 1
    error_msg: str | None = None

    cov_by_file: dict[str, set[int]] = {}
    uncov_by_file: dict[str, set[int]] = {}
    uncov_branches_raw: list[dict[str, Any]] = []

    # ---- Python Coverage ----
    if language == "python":
        has_shell_ops = any(tok in effective_test_cmd for tok in ("&&", "||", ";", "|", ">", "<"))
        has_cov_pkg = (not has_shell_ops) and (env.run("python3 -c 'import coverage'", timeout_s=5.0).returncode == 0)
        tmp_dir = f"/tmp/swe_oracle_pycov_{uid}"
        cov_json_path = f"{tmp_dir}/cov.json"
        cov_data_path = f"{tmp_dir}/.coverage"
        try:
            if has_cov_pkg:
                tool_used = "coverage.py"
                # Wrap test command via `python3 -m coverage run --branch`
                parts = shlex.split(effective_test_cmd)
                if parts and parts[0] in ("pytest", "py.test"):
                    cov_cmd = f"python3 -m coverage run --branch --data-file={shlex.quote(cov_data_path)} -m pytest " + " ".join(shlex.quote(p) for p in parts[1:])
                elif len(parts) >= 3 and parts[0].startswith("python") and parts[1] == "-m":
                    cov_cmd = f"python3 -m coverage run --branch --data-file={shlex.quote(cov_data_path)} " + " ".join(shlex.quote(p) for p in parts[1:])
                elif len(parts) >= 2 and parts[0].startswith("python"):
                    cov_cmd = f"python3 -m coverage run --branch --data-file={shlex.quote(cov_data_path)} " + " ".join(shlex.quote(p) for p in parts[1:])
                else:
                    cov_cmd = f"python3 -m coverage run --branch --data-file={shlex.quote(cov_data_path)} -m pytest -q"
                env.run(f"mkdir -p {shlex.quote(tmp_dir)}", timeout_s=5.0)
                res = env.run(cov_cmd, timeout_s=timeout_s)
                test_rc = res.returncode
                out_low = (res.stdout + "\n" + res.stderr).lower()
                if res.returncode == 5 or "collected 0 items" in out_low or "no tests ran" in out_low:
                    no_tests_collected = True
                    tests_passed = True
                    error_msg = "NO_TESTS: pytest collected 0 tests (testless repo — verify via standalone adversarial probe)"
                else:
                    tests_passed = res.returncode == 0
                env.run(
                    f"python3 -m coverage json --data-file={shlex.quote(cov_data_path)} -o {shlex.quote(cov_json_path)}",
                    timeout_s=15.0,
                )
                raw_json = env.read_abs_text(cov_json_path)
                if raw_json:
                    data = json.loads(raw_json)
                    files_map = data.get("files", {})
                    for rel, d_lines in target_diff.items():
                        finfo = files_map.get(rel)
                        if finfo is None:
                            # Try suffix match
                            for k, v in files_map.items():
                                if k.replace("\\", "/").endswith(rel):
                                    finfo = v
                                    break
                        if not finfo:
                            exec_lns, _ = _py_executable_and_branch_info("\n".join(file_texts[rel]))
                            uncov_by_file[rel] = d_lines & exec_lns
                            continue
                        executed = set(finfo.get("executed_lines", []))
                        missing = set(finfo.get("missing_lines", []))
                        cov_by_file[rel] = d_lines & executed
                        uncov_by_file[rel] = d_lines & missing
                        for br in finfo.get("missing_branches", []):
                            if isinstance(br, list) and len(br) >= 2:
                                src_ln, dst_ln = int(br[0]), int(br[1])
                                if src_ln in d_lines or (dst_ln > 0 and dst_ln in d_lines):
                                    dst_label = "exit" if dst_ln < 0 else f"line {dst_ln}"
                                    uncov_branches_raw.append(
                                        {
                                            "file": rel,
                                            "line": src_ln,
                                            "detail": f"branch {src_ln}->{dst_label} never taken",
                                            "code": _snippet(rel, src_ln),
                                        }
                                    )
                else:
                    error_msg = "coverage.py did not produce JSON output"
            else:
                tool_used = "python-stdlib-trace"
                site_path = f"{tmp_dir}/sitecustomize.py"
                env.write_abs_text(site_path, _PY_SITECUSTOMIZE_TRACER)
                if env.docker_cid:
                    traced_cmd = f'PYTHONPATH="{tmp_dir}:${{PYTHONPATH:-}}" {effective_test_cmd}'
                    res = env.run(
                        traced_cmd,
                        timeout_s=timeout_s,
                        env={
                            "SWE_ORACLE_COV_OUT": cov_json_path,
                            "SWE_ORACLE_COV_ROOT": env.workdir,
                        },
                    )
                else:
                    cur_pypath = os.environ.get("PYTHONPATH", "")
                    new_pypath = f"{tmp_dir}:{cur_pypath}" if cur_pypath else tmp_dir
                    res = env.run(
                        effective_test_cmd,
                        timeout_s=timeout_s,
                        env={
                            "PYTHONPATH": new_pypath,
                            "SWE_ORACLE_COV_OUT": cov_json_path,
                            "SWE_ORACLE_COV_ROOT": env.workdir,
                        },
                    )
                test_rc = res.returncode
                out_low = (res.stdout + "\n" + res.stderr).lower()
                if res.returncode == 5 or "collected 0 items" in out_low or "no tests ran" in out_low:
                    no_tests_collected = True
                    tests_passed = True
                    error_msg = "NO_TESTS: pytest collected 0 tests (testless repo — verify via standalone adversarial probe)"
                else:
                    tests_passed = res.returncode == 0
                raw_json = env.read_abs_text(cov_json_path)
                traced_lines: dict[str, set[int]] = {}
                traced_arcs: dict[str, set[tuple[int, int]]] = {}
                if raw_json:
                    parsed = json.loads(raw_json)
                    for k, vals in parsed.get("lines", {}).items():
                        traced_lines[k] = set(int(x) for x in vals)
                    for k, vals in parsed.get("arcs", {}).items():
                        traced_arcs[k] = {(int(a), int(b)) for a, b in vals}
                else:
                    error_msg = "stdlib tracer produced no trace output"

                for rel, d_lines in target_diff.items():
                    src_text = "\n".join(file_texts[rel])
                    exec_lines, branches = _py_executable_and_branch_info(src_text)
                    traced = traced_lines.get(rel, set())
                    arcs = traced_arcs.get(rel, set())
                    diff_exec = d_lines & exec_lines
                    cov_by_file[rel] = diff_exec & traced
                    uncov_by_file[rel] = diff_exec - traced

                    # Detect uncovered branches strictly intersecting diff
                    for br in branches:
                        b_ln = br["line"]
                        t_lns: set[int] = br["true_lines"]
                        f_lns: set[int] = br["false_lines"]
                        touches_diff = (b_ln in d_lines) or bool(t_lns & d_lines) or bool(f_lns & d_lines)
                        if not touches_diff:
                            continue
                        if br["kind"] == "if":
                            if b_ln not in traced:
                                continue
                            true_hit = bool(t_lns & traced)
                            if br["has_else"]:
                                false_hit = bool(f_lns & traced)
                                if not true_hit and (t_lns & d_lines):
                                    first_t = min(t_lns)
                                    uncov_branches_raw.append(
                                        {
                                            "file": rel,
                                            "line": first_t,
                                            "detail": f"if-true branch of line {b_ln} never taken",
                                            "code": _snippet(rel, first_t),
                                        }
                                    )
                                if not false_hit and (f_lns & d_lines):
                                    first_f = min(f_lns)
                                    uncov_branches_raw.append(
                                        {
                                            "file": rel,
                                            "line": first_f,
                                            "detail": f"else branch of line {b_ln} never taken",
                                            "code": _snippet(rel, first_f),
                                        }
                                    )
                            else:
                                # Single-arm `if`: check whether we both entered body and skipped body
                                entered_body = bool(t_lns & traced)
                                skipped_body = any(
                                    a == b_ln and b > br["end_lineno"] for a, b in arcs
                                )
                                if not entered_body and (t_lns & d_lines):
                                    first_t = min(t_lns)
                                    uncov_branches_raw.append(
                                        {
                                            "file": rel,
                                            "line": first_t,
                                            "detail": f"if-true branch of line {b_ln} never taken",
                                            "code": _snippet(rel, first_t),
                                        }
                                    )
                                elif entered_body and not skipped_body and b_ln in d_lines:
                                    # Only flag fallthrough if there are arcs leaving b_ln exclusively into body
                                    if any(a == b_ln for a, _ in arcs):
                                        uncov_branches_raw.append(
                                            {
                                                "file": rel,
                                                "line": b_ln,
                                                "detail": f"if-false fallthrough of line {b_ln} never taken",
                                                "code": _snippet(rel, b_ln),
                                            }
                                        )
                        elif br["kind"] == "except":
                            if not (t_lns & traced) and (t_lns & d_lines):
                                first_t = min(t_lns)
                                uncov_branches_raw.append(
                                    {
                                        "file": rel,
                                        "line": first_t,
                                        "detail": f"except branch at line {b_ln} never taken",
                                        "code": _snippet(rel, first_t),
                                    }
                                )
        finally:
            env.rm_rf_tmp(tmp_dir)

    # ---- Go Coverage ----
    elif language == "go":
        tool_used = "go-cover"
        prof_path = f"/tmp/swe_oracle_gocov_{uid}.out"
        try:
            go_mod = env.read_text("go.mod") or ""
            mod_name: str | None = None
            for ln in go_mod.splitlines():
                m = re.match(r"^\s*module\s+(\S+)", ln)
                if m:
                    mod_name = m.group(1)
                    break

            if test_cmd and "-coverprofile" in test_cmd:
                cov_cmd = test_cmd
            elif test_cmd and test_cmd.strip().startswith("go test"):
                rest = test_cmd.strip()[len("go test"):].strip()
                pkg_flag = "-coverpkg=./... " if (not rest or "./..." in rest) else ""
                cov_cmd = f"go test -covermode=atomic {pkg_flag}-coverprofile={shlex.quote(prof_path)} {rest or './...'}"
            else:
                cov_cmd = f"go test -covermode=atomic -coverpkg=./... -coverprofile={shlex.quote(prof_path)} ./..."

            res = env.run(cov_cmd, timeout_s=timeout_s)
            tests_passed = res.returncode == 0
            test_rc = res.returncode
            prof_text = env.read_abs_text(prof_path)
            if prof_text:
                go_cov, go_uncov, go_blocks = _parse_go_coverprofile(
                    prof_text, mod_name, set(target_diff.keys())
                )
                for rel, d_lines in target_diff.items():
                    def _is_go_non_exec(ln_no: int) -> bool:
                        s = _snippet(rel, ln_no).strip()
                        return s in ("", "{", "}", "};", ")") or s.startswith("//") or s.startswith("/*")

                    cov_by_file[rel] = {
                        ln for ln in (d_lines & go_cov.get(rel, set())) if not _is_go_non_exec(ln)
                    }
                    uncov_by_file[rel] = {
                        ln for ln in (d_lines & go_uncov.get(rel, set())) if not _is_go_non_exec(ln)
                    }
                    for blk in go_blocks.get(rel, []):
                        blk_span = set(range(blk["start"], blk["end"] + 1))
                        if blk_span & d_lines:
                            hit_ln = min(blk_span & d_lines)
                            uncov_branches_raw.append(
                                {
                                    "file": rel,
                                    "line": hit_ln,
                                    "detail": f"Go atomic block {blk['start']}-{blk['end']} count==0",
                                    "code": _snippet(rel, hit_ln),
                                }
                            )
            else:
                error_msg = f"go test produced no coverprofile ({res.stderr.strip()[:120]})"
        finally:
            env.rm_rf_tmp(prof_path)

    # ---- JS / TS Coverage ----
    elif language == "js":
        tmp_dir = f"/tmp/swe_oracle_jscov_{uid}"
        try:
            if "vitest" in effective_test_cmd:
                tool_used = "vitest"
                cov_cmd = (
                    f"{effective_test_cmd} --coverage --coverage.reporter=json "
                    f"--coverage.reportsDirectory={shlex.quote(tmp_dir)}"
                )
            elif "jest" in effective_test_cmd:
                tool_used = "jest"
                cov_cmd = (
                    f"{effective_test_cmd} --coverage --coverageReporters=json "
                    f"--coverageDirectory={shlex.quote(tmp_dir)}"
                )
            elif env.has_cmd("c8"):
                tool_used = "c8"
                cov_cmd = f"c8 --reporter=json --reports-dir={shlex.quote(tmp_dir)} {effective_test_cmd}"
            else:
                tool_used = "node-test"
                cov_cmd = effective_test_cmd

            res = env.run(cov_cmd, timeout_s=timeout_s)
            tests_passed = res.returncode == 0
            test_rc = res.returncode

            raw_cov = env.read_abs_text(f"{tmp_dir}/coverage-final.json")
            raw_lcov = env.read_abs_text(f"{tmp_dir}/lcov.info") if not raw_cov else None
            if raw_cov:
                j_cov, j_uncov, j_br = _parse_istanbul_json(
                    json.loads(raw_cov), env.workdir, set(target_diff.keys())
                )
            elif raw_lcov:
                j_cov, j_uncov, j_br = _parse_lcov(raw_lcov, env.workdir, set(target_diff.keys()))
            else:
                j_cov, j_uncov, j_br = {}, {}, {}
                error_msg = "JS/TS coverage reporter output not found (vitest/jest/c8 coverage plugin may not be installed)"

            for rel, d_lines in target_diff.items():
                cov_by_file[rel] = d_lines & j_cov.get(rel, set())
                uncov_by_file[rel] = d_lines & j_uncov.get(rel, set())
                for b in j_br.get(rel, []):
                    if b["line"] in d_lines:
                        uncov_branches_raw.append(
                            {
                                "file": rel,
                                "line": b["line"],
                                "detail": b["detail"],
                                "code": _snippet(rel, b["line"]),
                            }
                        )
        finally:
            env.rm_rf_tmp(tmp_dir)

    # ---- C++ Coverage (gcov fallback) ----
    elif language == "cpp":
        tool_used = "gcov"
        res = env.run(effective_test_cmd, timeout_s=timeout_s)
        tests_passed = res.returncode == 0
        test_rc = res.returncode
        tmp_dir = f"/tmp/swe_oracle_gcov_{uid}"
        try:
            if env.has_cmd("gcov"):
                env.run(f"mkdir -p {shlex.quote(tmp_dir)}", timeout_s=5.0)
                any_gcov = False
                for rel, d_lines in target_diff.items():
                    g_res = env.run(
                        f"cd {shlex.quote(tmp_dir)} && gcov -b -c {shlex.quote(os.path.join(env.workdir, rel))}",
                        timeout_s=10.0,
                    )
                    if g_res.returncode == 0:
                        gcov_file = f"{tmp_dir}/{os.path.basename(rel)}.gcov"
                        g_txt = env.read_abs_text(gcov_file)
                        if g_txt:
                            any_gcov = True
                            c_l, u_l, u_b = _parse_gcov(g_txt)
                            cov_by_file[rel] = d_lines & c_l
                            uncov_by_file[rel] = d_lines & u_l
                            for b in u_b:
                                if b["line"] in d_lines:
                                    uncov_branches_raw.append(
                                        {
                                            "file": rel,
                                            "line": b["line"],
                                            "detail": b["detail"],
                                            "code": _snippet(rel, b["line"]),
                                        }
                                    )
                if not any_gcov:
                    error_msg = "No .gcda/.gcno gcov profiles found (binary not compiled with --coverage)"
            else:
                error_msg = "gcov not installed"
        finally:
            env.rm_rf_tmp(tmp_dir)
    else:
        res = env.run(effective_test_cmd, timeout_s=timeout_s)
        tests_passed = res.returncode == 0
        test_rc = res.returncode
        error_msg = f"Unsupported language for automated coverage: {language}"

    covered_list: list[dict[str, Any]] = []
    uncovered_list: list[dict[str, Any]] = []
    for rel in sorted(target_diff.keys()):
        for ln in sorted(cov_by_file.get(rel, set())):
            covered_list.append({"file": rel, "line": ln, "code": _snippet(rel, ln)})
        for ln in sorted(uncov_by_file.get(rel, set())):
            uncovered_list.append({"file": rel, "line": ln, "code": _snippet(rel, ln)})

    # Deduplicate uncovered branches preserving order
    seen_br: set[tuple[str, int, str]] = set()
    uncov_branches: list[dict[str, Any]] = []
    for b in sorted(uncov_branches_raw, key=lambda x: (x["file"], x["line"], x["detail"])):
        key = (b["file"], b["line"], b["detail"])
        if key not in seen_br:
            seen_br.add(key)
            uncov_branches.append(b)

    total_exec = len(covered_list) + len(uncovered_list)
    cov_pct = (100.0 * len(covered_list) / total_exec) if total_exec > 0 else (100.0 if not error_msg else 0.0)

    highlight_report = _build_highlight_report(
        language=language,
        tool=tool_used,
        tests_passed=tests_passed,
        covered_diff=covered_list,
        uncovered_diff=uncovered_list,
        uncovered_branches=uncov_branches,
        coverage_pct=cov_pct,
        error=error_msg,
        max_lines=25,
    )

    return {
        "language": language,
        "tool": tool_used,
        "test_cmd": effective_test_cmd,
        "tests_passed": tests_passed,
        "no_tests_collected": no_tests_collected,
        "test_returncode": test_rc,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "diff_files": sorted(target_diff.keys()),
        "covered_diff_lines": covered_list,
        "uncovered_diff_lines": uncovered_list,
        "uncovered_branches": uncov_branches,
        "coverage_pct": round(cov_pct, 1),
        "highlight_report": highlight_report,
        "error": error_msg,
    }


# ---------------------------------------------------------------------------
# 3. Layer B — Mechanical Diff-Line Boundary Mutator
# ---------------------------------------------------------------------------

# Operator specs: (op_name, regex, replacement, languages_or_None, priority)
# Lower priority number = selected first when capping at max_mutants.
_MUTATION_RULES: list[tuple[str, re.Pattern[str], str, set[str] | None, int]] = [
    # 1. Boundary flips (< <-> <=, > <-> >=)
    ("boundary_le_to_lt", re.compile(r"(?<![<>=!])<=(?!=)"), "<", None, 1),
    ("boundary_lt_to_le", re.compile(r"(?<![<>=!-])<(?![<=<-])"), "<=", None, 1),
    ("boundary_ge_to_gt", re.compile(r"(?<![<>=!])>=(?!=)"), ">", None, 1),
    ("boundary_gt_to_ge", re.compile(r"(?<![<>=-])>(?![>=])"), ">=", None, 1),
    # 2. Return / guard flips
    ("return_true_to_false", re.compile(r"\breturn\s+True\b"), "return False", {"python"}, 2),
    ("return_false_to_true", re.compile(r"\breturn\s+False\b"), "return True", {"python"}, 2),
    ("return_true_to_false", re.compile(r"\breturn\s+true\b"), "return false", {"go", "js", "cpp"}, 2),
    ("return_false_to_true", re.compile(r"\breturn\s+false\b"), "return true", {"go", "js", "cpp"}, 2),
    # 3. Equality flips (== <-> !=, === <-> !==)
    ("eq_strict_to_ne", re.compile(r"==="), "!==", {"js"}, 3),
    ("ne_strict_to_eq", re.compile(r"!=="), "===", {"js"}, 3),
    ("eq_to_ne", re.compile(r"(?<![=!<>])==(?!=)"), "!=", None, 3),
    ("ne_to_eq", re.compile(r"(?<![=!])!=(?!=)"), "==", None, 3),
    # 4. Boolean logic flips
    ("bool_and_to_or", re.compile(r"(?<=\s)and(?=\s)"), "or", {"python"}, 4),
    ("bool_or_to_and", re.compile(r"(?<=\s)or(?=\s)"), "and", {"python"}, 4),
    ("bool_and_to_or", re.compile(r"&&"), "||", {"go", "js", "cpp"}, 4),
    ("bool_or_to_and", re.compile(r"\|\|"), "&&", {"go", "js", "cpp"}, 4),
    # 5. Off-by-one arithmetic (+ 1 <-> - 1) — conservative: requires preceding operand token
    (
        "arith_plus1_to_minus1",
        re.compile(r"(?<=[\w\)\]])(\s*)\+(\s*)1(?![0-9._a-zA-Z])"),
        r"\1-\2 1",
        None,
        5,
    ),
    (
        "arith_minus1_to_plus1",
        re.compile(r"(?<=[\w\)\]])(\s*)-(\s*)1(?![0-9._a-zA-Z])"),
        r"\1+\2 1",
        None,
        5,
    ),
]


def _code_spans_outside_strings_and_comments(line: str, lang: str) -> list[tuple[int, int]]:
    """Return half-open `[start, end)` character spans that are real code (not strings or comments)."""
    spans: list[tuple[int, int]] = []
    n = len(line)
    i = 0
    seg_start = 0
    in_quote: str | None = None

    while i < n:
        ch = line[i]
        if in_quote is not None:
            if ch == "\\" and in_quote != "`":
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
                seg_start = i + 1
            i += 1
            continue

        # Check line comments
        if lang == "python" and ch == "#":
            if i > seg_start:
                spans.append((seg_start, i))
            return spans
        if lang in ("go", "js", "cpp") and ch == "/" and i + 1 < n and line[i + 1] == "/":
            if i > seg_start:
                spans.append((seg_start, i))
            return spans
        if lang in ("go", "js", "cpp") and ch == "/" and i + 1 < n and line[i + 1] == "*":
            if i > seg_start:
                spans.append((seg_start, i))
            end_blk = line.find("*/", i + 2)
            if end_blk == -1:
                return spans
            i = end_blk + 2
            seg_start = i
            continue

        # Check string start
        if ch in ('"', "'") or (lang in ("go", "js") and ch == "`"):
            if i > seg_start:
                spans.append((seg_start, i))
            in_quote = ch
            i += 1
            continue

        i += 1

    if in_quote is None and n > seg_start:
        spans.append((seg_start, n))
    return spans


def _is_non_mutatable_line(stripped: str, lang: str) -> bool:
    if not stripped:
        return True
    if lang == "python":
        if stripped.startswith(("#", "import ", "from ", "@", '"""', "'''")):
            return True
    else:
        if stripped.startswith(("//", "/*", "*", "*/", "import ", "package ", "#include", "using ")):
            return True
    return False


_UNARY_OP_KEYWORDS = {
    "return",
    "yield",
    "raise",
    "assert",
    "if",
    "elif",
    "else",
    "while",
    "in",
    "is",
    "not",
    "and",
    "or",
    "case",
    "throw",
    "await",
    "typeof",
    "delete",
    "void",
}


def _looks_like_type_or_generic_angle(line: str, match_start: int, match_end: int, lang: str) -> bool:
    """Avoid mutating `<`/`>` inside C++/TS generics, `#include <...>`, or JSX tags."""
    if lang not in ("cpp", "js", "go"):
        return False
    tok = line[match_start:match_end]
    if tok not in ("<", ">"):
        return False
    # Check `#include <...>` or `std::vector<int>` / `Array<string>` / `<Component>`
    before = line[:match_start]
    after = line[match_end:]
    if tok == "<" and re.search(r"[A-Za-z_]\w*$", before) and re.match(r"^[A-Za-z_]", after):
        return True
    if tok == "<" and re.match(r"^/?[A-Z]\w*", after):
        return True
    if tok == ">" and re.search(r"<[^<>]+$", before):
        return True
    return False


@dataclasses.dataclass
class MutantCandidate:
    file: str
    line: int
    op: str
    orig_line: str
    mutated_line: str
    priority: int


def generate_diff_mutants(
    file_contents: dict[str, str],
    diff_lines: dict[str, set[int]],
    *,
    max_mutants: int = 12,
    include_test_files: bool = False,
    skip_lines: dict[str, set[int]] | None = None,
) -> list[MutantCandidate]:
    """Generate up to `max_mutants` surgical single-line mutations strictly inside diff lines."""
    candidates: list[MutantCandidate] = []

    for rel in sorted(diff_lines.keys()):
        if not include_test_files and _is_test_file(rel):
            continue
        lang = _lang_for_file(rel)
        if lang == "unknown":
            continue
        content = file_contents.get(rel)
        if content is None:
            continue
        lines = content.splitlines()
        rel_skip = skip_lines.get(rel, set()) if skip_lines else set()

        # Track Python triple-quoted docstring blocks to skip them
        in_py_doc: str | None = None
        py_doc_lines: set[int] = set()
        if lang == "python":
            for idx, raw_ln in enumerate(lines, start=1):
                s = raw_ln.strip()
                if in_py_doc:
                    py_doc_lines.add(idx)
                    if in_py_doc in s:
                        in_py_doc = None
                else:
                    for q in ('"""', "'''"):
                        if s.startswith(q):
                            py_doc_lines.add(idx)
                            if s.count(q) == 1:
                                in_py_doc = q
                            break

        for ln in sorted(diff_lines[rel]):
            if not (1 <= ln <= len(lines)):
                continue
            if ln in py_doc_lines or ln in rel_skip:
                continue
            raw_line = lines[ln - 1]
            stripped = raw_line.strip()
            if _is_non_mutatable_line(stripped, lang):
                continue

            spans = _code_spans_outside_strings_and_comments(raw_line, lang)
            if not spans:
                continue

            seen_mutated: set[str] = set()
            for op_name, rx, repl, allowed_langs, prio in _MUTATION_RULES:
                if allowed_langs is not None and lang not in allowed_langs:
                    continue
                for sp_start, sp_end in spans:
                    seg = raw_line[sp_start:sp_end]
                    for m in rx.finditer(seg):
                        abs_s = sp_start + m.start()
                        abs_e = sp_start + m.end()
                        if _looks_like_type_or_generic_angle(raw_line, abs_s, abs_e, lang):
                            continue
                        # Preserve tight formatting for `+1`/`-1` vs `+ 1`/`- 1`,
                        # while rejecting unary `return -1` and scientific notation `1e-1`.
                        if op_name in ("arith_plus1_to_minus1", "arith_minus1_to_plus1"):
                            before = raw_line[:abs_s]
                            if m.group(1) == "" and re.search(r"\d[eE]$", before):
                                continue
                            kw_m = re.search(r"([A-Za-z_]\w*)$", before)
                            if kw_m and kw_m.group(1) in _UNARY_OP_KEYWORDS:
                                continue
                            op_ch = "-" if op_name == "arith_plus1_to_minus1" else "+"
                            mut_piece = f"{m.group(1)}{op_ch}{m.group(2)}1"
                        else:
                            mut_piece = m.expand(repl)
                        mut_line = raw_line[:abs_s] + mut_piece + raw_line[abs_e:]
                        if mut_line == raw_line or mut_line in seen_mutated:
                            continue
                        seen_mutated.add(mut_line)
                        candidates.append(
                            MutantCandidate(
                                file=rel,
                                line=ln,
                                op=op_name,
                                orig_line=raw_line,
                                mutated_line=mut_line,
                                priority=prio,
                            )
                        )

    # Sort by priority (boundary flips first), then spread across distinct (file, line)
    candidates.sort(key=lambda c: (c.priority, c.file, c.line, c.op))
    if len(candidates) <= max_mutants:
        return candidates

    # Round-robin across unique lines so we don't spend all budget on one dense line
    by_loc: dict[tuple[str, int], list[MutantCandidate]] = {}
    for c in candidates:
        by_loc.setdefault((c.file, c.line), []).append(c)

    selected: list[MutantCandidate] = []
    locs = list(by_loc.keys())
    while len(selected) < max_mutants and locs:
        next_locs: list[tuple[str, int]] = []
        for loc in locs:
            q = by_loc[loc]
            if q and len(selected) < max_mutants:
                selected.append(q.pop(0))
            if q:
                next_locs.append(loc)
        locs = next_locs
    return selected


def _replace_single_line(orig_content: str, line_no: int, new_line: str) -> str:
    """Replace 1-indexed `line_no` preserving exact original line endings."""
    raw_lines = orig_content.splitlines(keepends=True)
    if not (1 <= line_no <= len(raw_lines)):
        raise IndexError(f"Line {line_no} out of range (1..{len(raw_lines)})")
    old = raw_lines[line_no - 1]
    eol = ""
    if old.endswith("\r\n"):
        eol = "\r\n"
    elif old.endswith("\n"):
        eol = "\n"
    elif old.endswith("\r"):
        eol = "\r"
    raw_lines[line_no - 1] = new_line + eol
    return "".join(raw_lines)


def _format_mutation_report(
    *,
    language: str,
    baseline_passed: bool,
    mutants_tested: int,
    killed: list[dict[str, Any]],
    survived: list[dict[str, Any]],
    compile_err: list[dict[str, Any]],
    timeout: list[dict[str, Any]],
    mutation_score_pct: float,
) -> str:
    if not baseline_passed:
        return (
            f"[DIFF MUTATION] lang={language} SKIPPED — baseline test suite failed. "
            "Fix failing tests before running boundary mutation check."
        )
    header = (
        f"[DIFF MUTATION] lang={language} tested={mutants_tested} "
        f"killed={len(killed)} survived={len(survived)} "
        f"compile_err={len(compile_err)} timeout={len(timeout)} "
        f"score={mutation_score_pct:.1f}%"
    )
    if not survived:
        return f"{header}\n  0 surviving mutants — all tested diff boundaries are guarded by tests."

    lines = [header, "Surviving mutants (tests PASSED despite injected bug):"]
    for m in survived:
        lines.append(f"  {m['file']}:{m['line']}: {m['orig'].strip()} -> {m['mutated'].strip()}")
    return "\n".join(lines)


def run_diff_mutation(
    env_or_workdir: ExecEnv | str | Path = ".",
    *,
    docker_cid: str | None = None,
    test_cmd: str | None = None,
    max_mutants: int = 12,
    timeout_s: float = 15.0,
    base_ref: str | None = None,
    diff_lines: dict[str, set[int]] | None = None,
    check_baseline: bool = True,
    snapshot_dir: str | None = DEFAULT_SNAPSHOT_DIR,
    files: list[str] | None = None,
    skip_lines: dict[str, set[int]] | None = None,
) -> dict[str, Any]:
    """
    Layer B: Mutate strictly changed non-comment/non-test diff lines one at a time,
    restoring every file unconditionally in `try/finally`.
    """
    t0 = time.monotonic()
    env = _coerce_env(env_or_workdir, docker_cid=docker_cid)
    all_diff = (
        diff_lines
        if diff_lines is not None
        else get_diff_changed_lines(
            env, base_ref=base_ref, snapshot_dir=snapshot_dir, files=files
        )
    )
    language = detect_language(env, all_diff)
    effective_test_cmd = test_cmd or detect_default_test_cmd(env, language)

    # Read original contents for non-test changed files
    orig_contents: dict[str, str] = {}
    for rel in all_diff:
        if _is_test_file(rel) or _lang_for_file(rel) == "unknown":
            continue
        txt = env.read_text(rel)
        if txt is not None:
            orig_contents[rel] = txt

    candidates = generate_diff_mutants(
        orig_contents, all_diff, max_mutants=max_mutants, skip_lines=skip_lines
    )

    if check_baseline and candidates:
        base_res = env.run(effective_test_cmd, timeout_s=max(timeout_s, 30.0))
        if base_res.returncode != 0:
            report = _format_mutation_report(
                language=language,
                baseline_passed=False,
                mutants_tested=0,
                killed=[],
                survived=[],
                compile_err=[],
                timeout=[],
                mutation_score_pct=0.0,
            )
            return {
                "language": language,
                "test_cmd": effective_test_cmd,
                "baseline_passed": False,
                "elapsed_s": round(time.monotonic() - t0, 3),
                "mutants_generated": len(candidates),
                "mutants_tested": 0,
                "killed": [],
                "survived": [],
                "compile_err": [],
                "timeout": [],
                "mutation_score_pct": 0.0,
                "mutation_report": report,
            }

    killed: list[dict[str, Any]] = []
    survived: list[dict[str, Any]] = []
    compile_err: list[dict[str, Any]] = []
    timeout_list: list[dict[str, Any]] = []

    # CRITICAL for Python: stale __pycache__/*.pyc files use (int(mtime), size)
    # invalidation — same-size mutations (`==`<->`!=`, `+ 1`<->`- 1`) or rapid
    # back-to-back mutations (`<`->`<=` then `True`->`False`, both size S+1 in
    # the same second!) would execute stale bytecode unless .pyc is cleared and
    # PYTHONDONTWRITEBYTECODE=1 is set!
    mut_env: dict[str, str] | None = None
    if language == "python":
        mut_env = {"PYTHONDONTWRITEBYTECODE": "1"}
        for rel in orig_contents:
            p_rel = Path(rel)
            cache_dir = shlex.quote(str(p_rel.parent / "__pycache__"))
            stem_q = shlex.quote(p_rel.stem)
            env.run(f"rm -f {cache_dir}/{stem_q}.*.pyc", timeout_s=5.0)

    for idx, cand in enumerate(candidates, start=1):
        orig = orig_contents[cand.file]
        mutated_content = _replace_single_line(orig, cand.line, cand.mutated_line)
        mt0 = time.monotonic()
        try:
            env.write_text(cand.file, mutated_content)
            res = env.run(effective_test_cmd, timeout_s=timeout_s, env=mut_env)
        finally:
            # Unconditional restore of original file contents
            env.write_text(cand.file, orig)

        rec: dict[str, Any] = {
            "id": idx,
            "file": cand.file,
            "line": cand.line,
            "op": cand.op,
            "orig": cand.orig_line.strip(),
            "mutated": cand.mutated_line.strip(),
            "elapsed_s": round(time.monotonic() - mt0, 3),
        }
        if res.timed_out:
            rec["status"] = "timeout"
            timeout_list.append(rec)
        elif res.returncode == 0:
            rec["status"] = "survived"
            survived.append(rec)
        elif COMPILE_ERR_RE.search(res.combined_output):
            rec["status"] = "compile_err"
            compile_err.append(rec)
        else:
            rec["status"] = "killed"
            killed.append(rec)

    effective_total = len(killed) + len(survived)
    score = (100.0 * len(killed) / effective_total) if effective_total > 0 else 100.0

    report = _format_mutation_report(
        language=language,
        baseline_passed=True,
        mutants_tested=len(candidates),
        killed=killed,
        survived=survived,
        compile_err=compile_err,
        timeout=timeout_list,
        mutation_score_pct=score,
    )

    return {
        "language": language,
        "test_cmd": effective_test_cmd,
        "baseline_passed": True,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "mutants_generated": len(candidates),
        "mutants_tested": len(candidates),
        "killed": killed,
        "survived": survived,
        "compile_err": compile_err,
        "timeout": timeout_list,
        "mutation_score_pct": round(score, 1),
        "mutation_report": report,
    }


# ---------------------------------------------------------------------------
# 4. Layer C — Oracle Failure Ledger (`OracleLedger`)
# ---------------------------------------------------------------------------


class OracleLedger:
    """
    Persistent JSONL ledger storing structured dead-end attempts outside the
    target repository (`/tmp/swe_oracle_<id>.jsonl` — NEVER inside `/app`).
    """

    def __init__(self, run_id: str | None = None, path: str | Path | None = None) -> None:
        if path is not None:
            resolved = Path(path).resolve()
        else:
            safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", run_id or "default")
            resolved = Path(f"/tmp/swe_oracle_{safe_id}.jsonl").resolve()

        # Hard guard: NEVER allow ledger inside /app git tree
        if str(resolved) == "/app" or str(resolved).startswith("/app/"):
            raise ValueError(f"OracleLedger path must NEVER be inside /app: {resolved}")
        self.path = resolved

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out: list[dict[str, Any]] = []
        for raw in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = raw.strip()
            if not s:
                continue
            try:
                out.append(json.loads(s))
            except json.JSONDecodeError:
                continue
        return out

    def record(
        self,
        *,
        files: list[str],
        approach: str,
        failed_check: str,
        counterexample: str = "",
        attempt: int | None = None,
    ) -> dict[str, Any]:
        existing = self.entries()
        next_attempt = attempt if attempt is not None else (
            max((int(e.get("attempt", 0)) for e in existing), default=0) + 1
        )
        entry = {
            "attempt": next_attempt,
            "ts": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "files": [str(f).strip() for f in files if str(f).strip()],
            "approach": " ".join(approach.split()),
            "failed_check": " ".join(failed_check.split()),
            "counterexample": " ".join(counterexample.split()),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fh.flush()
        return entry

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()

    def format_rewind_card(self, max_entries: int = 5, max_tokens: int = 150) -> str:
        """
        Emit a crisp <= 150-token `[RULED-OUT APPROACHES & VERIFIED CONSTRAINTS]`
        block ready to inject on Zero-RoPE KV rewind.
        """
        rows = self.entries()
        if not rows:
            return ""

        # Deduplicate keeping most recent occurrence, then take last `max_entries`
        deduped: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for row in reversed(rows):
            key = (row.get("approach", ""), row.get("failed_check", ""))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(row)
            if len(deduped) >= max_entries:
                break
        deduped.reverse()

        header = "[RULED-OUT APPROACHES & VERIFIED CONSTRAINTS]"

        def _fmt_row(r: dict[str, Any], max_field: int) -> str:
            att = r.get("attempt", "?")
            files_s = ",".join(r.get("files", [])[:3])
            if len(r.get("files", [])) > 3:
                files_s += ",..."
            app = r.get("approach", "")[:max_field]
            chk = r.get("failed_check", "")[: max(24, max_field // 2)]
            cex = r.get("counterexample", "")[:max_field]
            loc = f"[{files_s}] " if files_s else ""
            tail = f" (ex: {cex})" if cex else ""
            return f"- #{att} {loc}{app} -> FAIL({chk}){tail}"

        # Progressively tighten field lengths until total tokens <= max_tokens
        for max_field in (72, 54, 40, 28, 18):
            lines = [header] + [_fmt_row(r, max_field) for r in deduped]
            card = "\n".join(lines)
            if _estimate_tokens(card) <= max_tokens:
                return card

        # If still over budget (e.g. many entries), drop oldest entries until within budget
        kept = list(deduped)
        while kept:
            lines = [header] + [_fmt_row(r, 24) for r in kept]
            card = "\n".join(lines)
            if _estimate_tokens(card) <= max_tokens:
                return card
            kept.pop(0)
        return header


# ---------------------------------------------------------------------------
# 5. Layer D — Self-Contained CPU Verification Suite (`--self-test`)
# ---------------------------------------------------------------------------


def _git_init_and_commit(repo_dir: Path, files: dict[str, str], msg: str = "initial commit") -> None:
    for rel, content in files.items():
        p = repo_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "oracle@test.local"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Oracle Test"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", msg], cwd=repo_dir, check=True)


def run_self_test() -> int:
    t_all = time.monotonic()
    results: list[tuple[str, bool, float, str]] = []

    def _record(name: str, ok: bool, elapsed: float, detail: str) -> None:
        results.append((name, ok, elapsed, detail))
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name} ({elapsed:.3f}s) — {detail}")

    # ------------------------------------------------------------------
    # Test 1: Python Repo #1 — Stateful Sliding-Window RingBuffer
    # ------------------------------------------------------------------
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="swe_oracle_py1_") as td:
        repo = Path(td)
        _git_init_and_commit(
            repo,
            {
                "ringbuf.py": (
                    "class RingBuffer:\n"
                    "    def __init__(self, capacity: int):\n"
                    "        self.capacity = capacity\n"
                    "        self._items = []\n"
                ),
                "test_ringbuf.py": (
                    "from ringbuf import RingBuffer\n\n"
                    "def test_init():\n"
                    "    rb = RingBuffer(3)\n"
                    "    assert rb.capacity == 3\n"
                ),
            },
        )

        # Apply patch with (a) an untested `else` branch and (b) a `<` vs `<=` boundary
        (repo / "ringbuf.py").write_text(
            "class RingBuffer:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.capacity = capacity\n"
            "        self._items = []\n"
            "\n"
            "    def push(self, value: int) -> bool:\n"
            "        if len(self._items) < self.capacity:\n"
            "            self._items.append(value)\n"
            "            return True\n"
            "        else:\n"
            "            self._items.pop(0)\n"
            "            self._items.append(value)\n"
            "            return False\n"
            "\n"
            "    def window_sum(self) -> int:\n"
            "        if self._items:\n"
            "            return sum(self._items)\n"
            "        else:\n"
            "            return 0\n",
            encoding="utf-8",
        )
        # Weak tests:
        # - Never calls push when len == capacity (misses `<` vs `<=` boundary AND misses `else` branch!)
        # - Never calls window_sum on empty buffer (misses `else: return 0`!)
        (repo / "test_ringbuf.py").write_text(
            "from ringbuf import RingBuffer\n\n"
            "def test_push_below_capacity():\n"
            "    rb = RingBuffer(3)\n"
            "    assert rb.push(10) is True\n"
            "    assert rb.push(20) is True\n"
            "    assert rb.window_sum() == 30\n",
            encoding="utf-8",
        )

        diff_map = get_diff_changed_lines(repo)
        assert "ringbuf.py" in diff_map and 7 in diff_map["ringbuf.py"], f"Unexpected diff_map: {diff_map}"

        cov1 = run_diff_coverage(repo)
        uncov_lines_1 = {x["line"] for x in cov1["uncovered_diff_lines"] if x["file"] == "ringbuf.py"}
        assert cov1["tests_passed"], f"Expected weak tests to pass: {cov1}"
        # Else branch lines (11, 12, 13, 19) MUST be flagged uncovered
        assert {11, 12, 13, 19}.issubset(uncov_lines_1), f"Missing expected uncovered else lines: {uncov_lines_1}"
        assert len(cov1["uncovered_branches"]) >= 2, f"Expected uncovered branches: {cov1['uncovered_branches']}"
        assert len(cov1["highlight_report"].splitlines()) <= 25, "highlight_report exceeded 25 lines"

        mut1 = run_diff_mutation(repo, max_mutants=12, timeout_s=15.0)
        assert mut1["baseline_passed"], "Expected baseline to pass"
        surv_1 = mut1["survived"]
        has_lt_to_le_surv = any(
            m["file"] == "ringbuf.py" and m["line"] == 7 and "<" in m["orig"] and "<=" in m["mutated"]
            for m in surv_1
        )
        assert has_lt_to_le_surv, f"Expected `<` -> `<=` boundary mutant on line 7 to survive! Got: {mut1}"

        # Verify file was cleanly restored after mutation run
        assert "if len(self._items) < self.capacity:" in (repo / "ringbuf.py").read_text(encoding="utf-8")

        # Now strengthen tests to cover exact boundary + both `else` branches
        (repo / "test_ringbuf.py").write_text(
            "from ringbuf import RingBuffer\n\n"
            "def test_empty_window():\n"
            "    rb = RingBuffer(3)\n"
            "    assert rb.window_sum() == 0\n\n"
            "def test_push_boundary_and_eviction():\n"
            "    rb = RingBuffer(2)\n"
            "    assert rb.push(10) is True\n"
            "    assert rb.push(20) is True\n"
            "    # Exact boundary: len == capacity -> must evict oldest and return False\n"
            "    assert rb.push(30) is False\n"
            "    assert rb.window_sum() == 50\n",
            encoding="utf-8",
        )

        cov2 = run_diff_coverage(repo)
        assert cov2["tests_passed"], f"Expected strong tests to pass: {cov2}"
        assert len(cov2["uncovered_diff_lines"]) == 0, f"Expected 0 uncovered lines, got: {cov2['uncovered_diff_lines']}"

        mut2 = run_diff_mutation(repo, max_mutants=12, timeout_s=15.0)
        assert mut2["baseline_passed"]
        assert len(mut2["survived"]) == 0, f"Expected 0 surviving mutants, got: {mut2['survived']}"
        assert len(mut2["killed"]) >= 3, f"Expected >= 3 killed mutants, got: {mut2['killed']}"

        _record(
            "Repo 1 (Python RingBuffer weak->strong)",
            True,
            time.monotonic() - t0,
            (
                f"weak: uncov={len(cov1['uncovered_diff_lines'])} branches={len(cov1['uncovered_branches'])} "
                f"survived={len(surv_1)} (< -> <= caught) | "
                f"strong: uncov=0 survived=0 killed={len(mut2['killed'])}"
            ),
        )

    # ------------------------------------------------------------------
    # Test 2: Repo 2 — Go end-to-end (if `go` installed) OR Python #2 + Go/JS/C++ parser verification
    # ------------------------------------------------------------------
    t0 = time.monotonic()
    if shutil.which("go"):
        with tempfile.TemporaryDirectory(prefix="swe_oracle_go_") as td:
            repo = Path(td)
            _git_init_and_commit(
                repo,
                {
                    "go.mod": "module example.com/win\n\ngo 1.21\n",
                    "win.go": "package win\n\nfunc Version() int { return 1 }\n",
                    "win_test.go": (
                        "package win\n\nimport \"testing\"\n\n"
                        "func TestVersion(t *testing.T) {\n"
                        "\tif Version() != 1 { t.Fatal(\"bad\") }\n"
                        "}\n"
                    ),
                },
            )
            (repo / "win.go").write_text(
                "package win\n\n"
                "func Version() int { return 1 }\n\n"
                "func InLimit(n, max int) bool {\n"
                "\tif n < max {\n"
                "\t\treturn true\n"
                "\t} else {\n"
                "\t\treturn false\n"
                "\t}\n"
                "}\n",
                encoding="utf-8",
            )
            (repo / "win_test.go").write_text(
                "package win\n\nimport \"testing\"\n\n"
                "func TestInLimitWeak(t *testing.T) {\n"
                "\tif !InLimit(1, 5) { t.Fatal(\"expected true\") }\n"
                "}\n",
                encoding="utf-8",
            )
            gcov1 = run_diff_coverage(repo)
            assert gcov1["language"] == "go" and gcov1["tests_passed"]
            assert len(gcov1["uncovered_diff_lines"]) >= 1
            gmut1 = run_diff_mutation(repo, max_mutants=10, timeout_s=15.0)
            assert any("<" in m["orig"] and "<=" in m["mutated"] for m in gmut1["survived"])

            (repo / "win_test.go").write_text(
                "package win\n\nimport \"testing\"\n\n"
                "func TestInLimitStrong(t *testing.T) {\n"
                "\tif !InLimit(4, 5) { t.Fatal(\"expected true\") }\n"
                "\tif InLimit(5, 5) { t.Fatal(\"expected false at boundary\") }\n"
                "}\n",
                encoding="utf-8",
            )
            gcov2 = run_diff_coverage(repo)
            assert len(gcov2["uncovered_diff_lines"]) == 0
            gmut2 = run_diff_mutation(repo, max_mutants=10, timeout_s=15.0)
            assert len(gmut2["survived"]) == 0
            _record(
                "Repo 2 (Go end-to-end coverprofile + mutation)",
                True,
                time.monotonic() - t0,
                f"weak uncov={len(gcov1['uncovered_diff_lines'])} survived={len(gmut1['survived'])} -> strong uncov=0 survived=0",
            )
    else:
        # Python Repo #2 (untracked file, `and`/`or`, `+ 1`/`- 1`, `==`/`!=`, string-literal safety)
        # PLUS direct unit verification of Go coverprofile parser, JS Istanbul/LCOV, C++ gcov, & multi-lang mutator!
        with tempfile.TemporaryDirectory(prefix="swe_oracle_py2_") as td:
            repo = Path(td)
            _git_init_and_commit(
                repo,
                {
                    "README.md": "# demo\n",
                },
            )
            # Untracked new source file + test file (exercises untracked diff discovery + all 5 mutation families)
            (repo / "limiter.py").write_text(
                "def allow_request(count: int, limit: int, active: bool) -> bool:\n"
                "    # comment with < and == and + 1 should NEVER be mutated\n"
                "    label = 'a < b and c == d + 1'\n"
                "    next_count = count + 1\n"
                "    if active and next_count <= limit:\n"
                "        return True\n"
                "    if count == 0:\n"
                "        return False\n"
                "    return False\n",
                encoding="utf-8",
            )
            (repo / "test_limiter.py").write_text(
                "from limiter import allow_request\n\n"
                "def test_weak():\n"
                "    assert allow_request(0, 5, True) is True\n"
                "    assert allow_request(6, 5, True) is False\n",
                encoding="utf-8",
            )
            diff2 = get_diff_changed_lines(repo)
            assert "limiter.py" in diff2, "Untracked source file must be picked up by get_diff_changed_lines"

            c_weak = run_diff_coverage(repo)
            assert c_weak["tests_passed"]
            assert any(x["line"] == 8 for x in c_weak["uncovered_diff_lines"]), f"Line 8 should be uncovered: {c_weak}"

            m_weak = run_diff_mutation(repo, max_mutants=12, timeout_s=15.0)
            # Ensure comments (line 2) and strings (line 3) were NEVER mutated
            all_muts = m_weak["killed"] + m_weak["survived"] + m_weak["compile_err"] + m_weak["timeout"]
            assert all(m["line"] not in (2, 3) for m in all_muts), f"Mutated comment/string line: {all_muts}"
            assert len(m_weak["survived"]) >= 2, f"Expected surviving boundary/boolean mutants: {m_weak}"

            # Strengthen test to hit exact limit boundary, inactive flag, and count == 0 when inactive
            (repo / "limiter.py").write_text(
                "def allow_request(count: int, limit: int, active: bool) -> bool:\n"
                "    # comment with < and == and + 1 should NEVER be mutated\n"
                "    label = 'a < b and c == d + 1'\n"
                "    next_count = count + 1\n"
                "    if active and next_count <= limit:\n"
                "        return True\n"
                "    return False\n",
                encoding="utf-8",
            )
            (repo / "test_limiter.py").write_text(
                "from limiter import allow_request\n\n"
                "def test_strong():\n"
                "    assert allow_request(4, 5, True) is True   # 4 + 1 <= 5 exact boundary\n"
                "    assert allow_request(5, 5, True) is False  # 5 + 1 > 5\n"
                "    assert allow_request(0, 5, False) is False # inactive guard\n",
                encoding="utf-8",
            )
            c_strong = run_diff_coverage(repo)
            assert len(c_strong["uncovered_diff_lines"]) == 0, f"Expected 0 uncovered: {c_strong}"
            m_strong = run_diff_mutation(repo, max_mutants=12, timeout_s=15.0)
            assert len(m_strong["survived"]) == 0, f"Expected 0 survived: {m_strong}"

        # Direct parser + mutator checks for Go, JS/TS, C++ (CPU-only, no external toolchains needed)
        go_profile = (
            "mode: atomic\n"
            "example.com/app/win.go:5.27,7.14 2 3\n"
            "example.com/app/win.go:7.14,9.2 1 0\n"
        )
        g_cov, g_uncov, g_blks = _parse_go_coverprofile(go_profile, "example.com/app", {"win.go"})
        assert g_cov["win.go"] == {5, 6, 7} and g_uncov["win.go"] == {8, 9} and len(g_blks["win.go"]) == 1

        go_muts = generate_diff_mutants(
            {"win.go": "package win\nfunc ok(a, b int) bool {\n\tif a < b && a != 0 {\n\t\treturn true\n\t}\n\treturn false\n}\n"},
            {"win.go": {3, 4, 6}},
        )
        assert any(m.op == "boundary_lt_to_le" for m in go_muts)
        assert any(m.op == "bool_and_to_or" for m in go_muts)
        assert any(m.op == "return_true_to_false" for m in go_muts)

        # Verify unary `-1` and scientific notation `1e-1` are never mangled
        safe_muts = generate_diff_mutants(
            {"safe.py": "def f(x):\n    tol = 1e-1\n    return -1\n"},
            {"safe.py": {2, 3}},
        )
        assert len(safe_muts) == 0, f"Unary -1 or 1e-1 should not be mutated: {safe_muts}"

        js_cov, js_uncov, js_br = _parse_lcov(
            "SF:/app/src/util.ts\nDA:10,2\nDA:11,0\nBRDA:10,0,1,0\nend_of_record\n",
            "/app",
            {"src/util.ts"},
        )
        assert js_cov["src/util.ts"] == {10} and js_uncov["src/util.ts"] == {11} and len(js_br["src/util.ts"]) == 1

        cpp_cov, cpp_uncov, cpp_br = _parse_gcov(
            "        3:   10:    if (x < limit) {\n"
            "branch  0 taken 3\n"
            "branch  1 taken 0\n"
            "    #####:   11:        return false;\n"
        )
        assert cpp_cov == {10} and cpp_uncov == {11} and len(cpp_br) == 1

        _record(
            "Repo 2 (Python #2 untracked/operators + Go/JS/C++ parsers & mutators; `go` not on PATH)",
            True,
            time.monotonic() - t0,
            (
                f"py2 weak survived={len(m_weak['survived'])} -> strong uncov=0 survived=0 killed={len(m_strong['killed'])}; "
                f"Go/JS/C++ parsers & Go mutator ({len(go_muts)} mutants) verified"
            ),
        )

    # ------------------------------------------------------------------
    # Test 3: Layer C — OracleLedger Round-Trip & Token Budget Test
    # ------------------------------------------------------------------
    t0 = time.monotonic()
    run_id = f"selftest_{os.getpid()}_{uuid.uuid4().hex[:6]}"
    ledger = OracleLedger(run_id=run_id)
    try:
        # Verify /app guard
        app_guard_ok = False
        try:
            OracleLedger(path="/app/forbidden.jsonl")
        except ValueError:
            app_guard_ok = True
        assert app_guard_ok, "OracleLedger must reject paths inside /app"

        e1 = ledger.record(
            files=["ringbuf.py"],
            approach="Use list slice self._items[-capacity:] on every push",
            failed_check="diff_mutation",
            counterexample="ringbuf.py:7 `<` -> `<=` survived; off-by-one when len == capacity",
        )
        e2 = ledger.record(
            files=["ringbuf.py", "test_ringbuf.py"],
            approach="Return None on empty window_sum instead of 0",
            failed_check="pytest:test_empty_window",
            counterexample="TypeError: unsupported operand type(s) for +: 'NoneType' and 'int'",
        )
        assert e1["attempt"] == 1 and e2["attempt"] == 2

        # Re-open from disk to prove persistence
        reloaded = OracleLedger(run_id=run_id)
        rows = reloaded.entries()
        assert len(rows) == 2 and rows[0]["attempt"] == 1 and rows[1]["attempt"] == 2

        card = reloaded.format_rewind_card(max_entries=5, max_tokens=150)
        toks = _estimate_tokens(card)
        assert card.startswith("[RULED-OUT APPROACHES & VERIFIED CONSTRAINTS]"), f"Bad header: {card}"
        assert "#1" in card and "#2" in card
        assert toks <= 150, f"Rewind card exceeded 150 tokens ({toks}):\n{card}"

        _record(
            "Layer C (OracleLedger persistence + <=150-token rewind card + /app guard)",
            True,
            time.monotonic() - t0,
            f"path={ledger.path} entries=2 card_tokens={toks}/150",
        )
    finally:
        ledger.clear()

    # ------------------------------------------------------------------
    # Test 4: Layer D — Pairwise Cover, Delta-Debug Shrinker, Stateful Fuzzer, Coverage Dedup
    # ------------------------------------------------------------------
    t0 = time.monotonic()
    axes = {
        "input_kind": ["empty", "single", "dup", "large"],
        "boundary": ["below", "exact", "above", "neg"],
        "mode": ["strict", "lenient", "reset"],
        "surface": ["api", "cli"],
    }
    pw_cases = pairwise_cover(axes)
    cov_pairs, tot_pairs = verify_pairwise_coverage(axes, pw_cases)
    assert cov_pairs == tot_pairs == 62, f"Expected 62/62 pairs, got {cov_pairs}/{tot_pairs}"
    assert len(pw_cases) <= 20, f"Expected compact pairwise cover <= 20 (from 96), got {len(pw_cases)}"

    # Exclude predicate test
    def _excl(row: dict[str, Any]) -> bool:
        return row["input_kind"] == "empty" and row["boundary"] == "above"

    pw_excl = pairwise_cover(axes, exclude=_excl)
    assert all(not _excl(r) for r in pw_excl), "Excluded combo leaked into pairwise_cover"
    ecov, etot = verify_pairwise_coverage(axes, pw_excl, exclude=_excl)
    assert ecov == etot and etot == 61, f"Expected 61/61 valid pairs with exclude, got {ecov}/{etot}"

    # Shrinker test: bug triggers iff ops contains ('a', 1) followed later by ('b', 2)
    def _pair_bug(seq: list[Any]) -> tuple[bool, str]:
        seen_a = False
        for op in seq:
            if op == ("a", 1):
                seen_a = True
            elif seen_a and op == ("b", 2):
                return False, "a->b violation"
        return True, ""

    noisy = [("x", 0), ("y", 9), ("a", 1), ("z", 3), ("w", 4), ("b", 2), ("q", 7)]
    shrunk, sh_detail = shrink_sequence(noisy, _pair_bug)
    assert shrunk == [("a", 1), ("b", 2)] and sh_detail == "a->b violation", f"Bad shrink: {shrunk}"

    # Coverage-signature dedup test
    def _branchy(n: int) -> int:
        if n < 0:
            return -n
        if n == 0:
            return 0
        if n % 2 == 0:
            return n // 2
        return 3 * n + 1

    corpus = [-5, -3, -1, 0, 2, 4, 6, 8, 3, 5, 7, 9]
    dedup_res = dedup_by_coverage(corpus, _branchy)
    assert dedup_res["kept_count"] <= 5, f"Expected <= 5 basis inputs from 12, got {dedup_res}"
    assert dedup_res["dropped_count"] >= 7, f"Expected >= 7 duplicates dropped: {dedup_res}"

    _record(
        "Layer D (pairwise_cover + shrink_sequence + dedup_by_coverage)",
        True,
        time.monotonic() - t0,
        (
            f"pairwise: 96->{len(pw_cases)} ({cov_pairs}/{tot_pairs} pairs, excl={ecov}/{etot}) | "
            f"shrink: 7->{len(shrunk)} | dedup: {len(corpus)}->{dedup_res['kept_count']} "
            f"({dedup_res['reduction_pct']:.1f}% reduction)"
        ),
    )

    # ------------------------------------------------------------------
    # Test 5: Layer D — General Concurrency Polling Fuzzer (`run_concurrency_fuzzer`)
    # ------------------------------------------------------------------
    t0 = time.monotonic()

    class _DualAccount:
        def __init__(self, delays: dict[str, Any] | None = None, atomic: bool = False) -> None:
            self.a = 50
            self.b = 50
            self.delays = delays or {}
            self.atomic = atomic
            self._lock = threading.Lock()

        def transfer_one(self) -> None:
            mid_d = float(self.delays.get("mid_write", 0.0))
            if self.atomic:
                with self._lock:
                    if self.a > 0:
                        self.a -= 1
                        if mid_d > 0:
                            time.sleep(mid_d)
                        self.b += 1
            else:
                if self.a > 0:
                    self.a -= 1
                    if mid_d > 0:
                        time.sleep(mid_d)
                    self.b += 1

        def snapshot(self) -> tuple[int, int]:
            if self.atomic:
                with self._lock:
                    return (self.a, self.b)
            return (self.a, self.b)

    def _inv_total_conserved(snap: tuple[int, int], _wstate: dict[str, Any]) -> None:
        assert snap[0] + snap[1] == 100, f"Torn read observed: {snap} (sum={snap[0] + snap[1]})"

    cf_buggy = run_concurrency_fuzzer(
        make_subject=lambda delays: _DualAccount(delays=delays, atomic=False),
        writer_fn=lambda s: s.transfer_one(),
        reader_fn=lambda s: s.snapshot(),
        invariant_fn=_inv_total_conserved,
        repeats=10,
        duration_s=0.03,
        delay_profiles=[{"mid_write": 0.0}, {"mid_write": 0.002}],
        seed=0,
    )
    assert not cf_buggy["passed"], f"Expected concurrency fuzzer to catch torn read: {cf_buggy}"
    assert cf_buggy["failing_repeat"] is not None
    assert cf_buggy["counterexample"]["phase"] == "mid_flight"

    cf_fixed = run_concurrency_fuzzer(
        make_subject=lambda delays: _DualAccount(delays=delays, atomic=True),
        writer_fn=lambda s: s.transfer_one(),
        reader_fn=lambda s: s.snapshot(),
        invariant_fn=_inv_total_conserved,
        repeats=6,
        duration_s=0.02,
        delay_profiles=[{"mid_write": 0.0}, {"mid_write": 0.001}],
        seed=0,
    )
    assert cf_fixed["passed"], f"Expected atomic subject to pass concurrency fuzzer: {cf_fixed}"
    assert cf_fixed["total_polls"] > 0

    _record(
        "Layer D (run_concurrency_fuzzer torn-read catch -> atomic pass)",
        True,
        time.monotonic() - t0,
        (
            f"buggy: FAIL repeat={cf_buggy['failing_repeat']} phase={cf_buggy['counterexample']['phase']} "
            f"delays={cf_buggy['delay_profile']} | "
            f"atomic: PASS {cf_fixed['repeats_run']}/{cf_fixed['repeats_run']} ({cf_fixed['total_polls']} polls)"
        ),
    )

    # ------------------------------------------------------------------
    # Test 6: Layer D — Malformed Wire / Command-Matrix Fuzzer (`run_wire_command_fuzzer`)
    # ------------------------------------------------------------------
    t0 = time.monotonic()
    # Synthetic framed bit-packed wire format:
    #   byte 0..1: magic b"WF"
    #   byte 2:    payload len L (4)
    #   byte 3..6: payload bytes
    #   byte 7:    bit-packed flags where low 3 bits MUST be zero (pad bits == 0)
    valid_wire = b"WF\x04TEST\x80"

    def _strict_decode(data: bytes) -> tuple[int, str, str]:
        if len(data) < 4 or data[:2] != b"WF":
            return (1, "", "bad header")
        plen = data[2]
        if len(data) != 3 + plen + 1:
            return (1, "", "length/trailing mismatch")
        if (data[-1] & 0x07) != 0:
            return (1, "", "nonzero trailing pad bits")
        return (0, data[3 : 3 + plen].decode("latin1"), "")

    def _buggy_decode(data: bytes) -> tuple[int, str, str]:
        # BUG: ignores trailing extra bytes AND ignores nonzero trailing pad bits!
        if len(data) < 4 or data[:2] != b"WF":
            return (1, "", "bad header")
        plen = data[2]
        if len(data) < 3 + plen + 1:
            return (1, "", "truncated")
        return (0, data[3 : 3 + plen].decode("latin1"), "")

    wf_buggy = run_wire_command_fuzzer(
        valid_wire,
        {
            "ref_unpack": _strict_decode,
            "cand_unpack": _buggy_decode,
            "ref_list": lambda b: (0, "1", "") if _strict_decode(b)[0] == 0 else (1, "", "err"),
            "cand_list": lambda b: (0, "1", "") if _buggy_decode(b)[0] == 0 else (1, "", "err"),
        },
        max_cases=32,
        seed=0,
    )
    assert not wf_buggy["passed"], f"Expected wire fuzzer to catch ref vs cand divergence: {wf_buggy}"
    assert any("trail_" in m["case"] for m in wf_buggy["mismatches"]), f"Missing trailing-byte catch: {wf_buggy['mismatches']}"
    assert any("padflip_" in m["case"] for m in wf_buggy["mismatches"]), f"Missing pad-bit catch: {wf_buggy['mismatches']}"

    wf_fixed = run_wire_command_fuzzer(
        valid_wire,
        {
            "ref_unpack": _strict_decode,
            "cand_unpack": _strict_decode,
        },
        max_cases=32,
        seed=0,
    )
    assert wf_fixed["passed"] and len(wf_fixed["mismatches"]) == 0, f"Expected fixed wire check to pass: {wf_fixed}"

    # Standalone command-matrix cross-divergence check (list accepts what unpack rejects)
    wf_matrix = run_wire_command_fuzzer(
        valid_wire,
        {"list": _buggy_decode, "unpack": _strict_decode},
        max_cases=20,
        seed=0,
    )
    assert len(wf_matrix["cross_command_divergences"]) >= 1

    _record(
        "Layer D (run_wire_command_fuzzer trailing/padbit catch -> strict pass)",
        True,
        time.monotonic() - t0,
        (
            f"buggy: {len(wf_buggy['mismatches'])} mismatches across {wf_buggy['cases_tested']} cases "
            f"(caught trail + padflip) | fixed: 0 mismatches | "
            f"matrix cross_div={len(wf_matrix['cross_command_divergences'])}"
        ),
    )

    total_s = time.monotonic() - t_all
    all_ok = all(ok for _, ok, _, _ in results)
    print(f"\nSelf-test summary: {sum(ok for _, ok, _, _ in results)}/{len(results)} passed in {total_s:.3f}s")
    return 0 if all_ok else 1


# ---------------------------------------------------------------------------
# 6. Layer D — Differential Property Fuzzer & Coverage-Signature Minimizer
# ---------------------------------------------------------------------------


def _pair_is_feasible(
    keys: list[str],
    vals_list: list[list[Any]],
    i: int,
    vi: int,
    j: int,
    vj: int,
    exclude: Callable[[dict[str, Any]], bool],
) -> bool:
    """Return True iff there exists at least one non-excluded full row with keys[i]=vi, keys[j]=vj."""
    k = len(keys)
    other_axes = [idx for idx in range(k) if idx not in (i, j)]
    row: dict[str, Any] = {keys[i]: vals_list[i][vi], keys[j]: vals_list[j][vj]}

    def _dfs(pos: int) -> bool:
        if pos == len(other_axes):
            return not exclude(row)
        ax = other_axes[pos]
        for v in vals_list[ax]:
            row[keys[ax]] = v
            if _dfs(pos + 1):
                return True
        return False

    return _dfs(0)


def verify_pairwise_coverage(
    axes: dict[str, list[Any]],
    cases: list[dict[str, Any]],
    *,
    exclude: Callable[[dict[str, Any]], bool] | None = None,
) -> tuple[int, int]:
    """Return `(covered_valid_pairs, total_valid_pairs)` for a covering array."""
    keys = list(axes.keys())
    vals_list = [list(axes[k]) for k in keys]
    if len(keys) < 2 or any(not vs for vs in vals_list):
        return (0, 0)

    valid_pairs: set[tuple[int, int, int, int]] = set()
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            for vi in range(len(vals_list[i])):
                for vj in range(len(vals_list[j])):
                    if exclude is None or _pair_is_feasible(keys, vals_list, i, vi, j, vj, exclude):
                        valid_pairs.add((i, vi, j, vj))

    val_to_idx = [{v: idx for idx, v in enumerate(vs)} for vs in vals_list]
    covered: set[tuple[int, int, int, int]] = set()
    for row in cases:
        if exclude is not None and exclude(row):
            continue
        idxs = [val_to_idx[a][row[keys[a]]] for a in range(len(keys))]
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                pair = (i, idxs[i], j, idxs[j])
                if pair in valid_pairs:
                    covered.add(pair)
    return (len(covered), len(valid_pairs))


def pairwise_cover(
    axes: dict[str, list[Any]],
    *,
    exclude: Callable[[dict[str, Any]], bool] | None = None,
    seed: int = 0,
    candidates_per_row: int = 12,
) -> list[dict[str, Any]]:
    """
    Pure-Python greedy t=2 (pairwise / AETG) covering-array generator.
    Covers 100% of all valid 2-way pairs across `axes` while avoiding excluded
    combinations (`exclude(combo) == True`).
    """
    if not axes:
        return []
    keys = list(axes.keys())
    vals_list = [list(axes[k]) for k in keys]
    if any(not vs for vs in vals_list):
        return []
    if len(keys) == 1:
        k0 = keys[0]
        return [{k0: v} for v in vals_list[0] if exclude is None or not exclude({k0: v})]

    rng = random.Random(seed)
    k = len(keys)

    # Enumerate all feasible 2-way pairs
    uncovered: set[tuple[int, int, int, int]] = set()
    for i in range(k):
        for j in range(i + 1, k):
            for vi in range(len(vals_list[i])):
                for vj in range(len(vals_list[j])):
                    if exclude is None or _pair_is_feasible(keys, vals_list, i, vi, j, vj, exclude):
                        uncovered.add((i, vi, j, vj))

    if not uncovered:
        return []

    def _pair_key(a: int, va: int, b: int, vb: int) -> tuple[int, int, int, int]:
        return (a, va, b, vb) if a < b else (b, vb, a, va)

    def _row_new_pairs(assign: list[int]) -> list[tuple[int, int, int, int]]:
        hit: list[tuple[int, int, int, int]] = []
        for i in range(k):
            for j in range(i + 1, k):
                pk = (i, assign[i], j, assign[j])
                if pk in uncovered:
                    hit.append(pk)
        return hit

    def _complete_valid(assign: list[int | None], order: list[int], pos: int) -> list[int] | None:
        if pos == len(order):
            full = [int(x) for x in assign]
            if exclude is not None:
                row_d = {keys[a]: vals_list[a][full[a]] for a in range(k)}
                if exclude(row_d):
                    return None
            return full
        ax = order[pos]
        # Score each value of `ax` by newly covered pairs against already-assigned axes
        assigned_axes = [a for a in range(k) if assign[a] is not None]
        scored: list[tuple[int, float, int]] = []
        for v_idx in range(len(vals_list[ax])):
            gain = 0
            for prev_ax in assigned_axes:
                if _pair_key(ax, v_idx, prev_ax, int(assign[prev_ax])) in uncovered:
                    gain += 1
            scored.append((gain, rng.random(), v_idx))
        scored.sort(key=lambda x: (-x[0], x[1]))
        for _, _, v_idx in scored:
            assign[ax] = v_idx
            res = _complete_valid(assign, order, pos + 1)
            if res is not None:
                return res
        assign[ax] = None
        return None

    rows: list[dict[str, Any]] = []
    while uncovered:
        # Pick (axis, val) involved in the maximum number of uncovered pairs
        freq: dict[tuple[int, int], int] = {}
        for i, vi, j, vj in uncovered:
            freq[(i, vi)] = freq.get((i, vi), 0) + 1
            freq[(j, vj)] = freq.get((j, vj), 0) + 1
        max_f = max(freq.values())
        top_seeds = [av for av, cnt in freq.items() if cnt == max_f]
        seed_ax, seed_vi = top_seeds[0]

        best_assign: list[int] | None = None
        best_hits: list[tuple[int, int, int, int]] = []

        rem_axes = [a for a in range(k) if a != seed_ax]
        for trial in range(candidates_per_row):
            order = list(rem_axes)
            if trial > 0:
                rng.shuffle(order)
            assign_init: list[int | None] = [None] * k
            assign_init[seed_ax] = seed_vi
            cand = _complete_valid(assign_init, order, 0)
            if cand is None:
                continue
            hits = _row_new_pairs(cand)
            if len(hits) > len(best_hits):
                best_hits = hits
                best_assign = cand

        if best_assign is None or not best_hits:
            # Exact backtracking fallback targeting one specific uncovered pair
            i, vi, j, vj = next(iter(uncovered))
            assign_init = [None] * k
            assign_init[i] = vi
            assign_init[j] = vj
            order = [a for a in range(k) if a not in (i, j)]
            best_assign = _complete_valid(assign_init, order, 0)
            if best_assign is None:
                uncovered.discard((i, vi, j, vj))
                continue
            best_hits = _row_new_pairs(best_assign)

        rows.append({keys[a]: vals_list[a][best_assign[a]] for a in range(k)})
        for pk in best_hits:
            uncovered.discard(pk)

    return rows


def shrink_sequence(
    ops: list[Any],
    check_fn: Callable[[list[Any]], Any],
    *,
    max_iters: int = 250,
) -> tuple[list[Any], Any]:
    """
    General delta-debugging (`ddmin` + prefix binary search + 1-minimal pass)
    sequence shrinker. `check_fn(seq)` returns either `bool` (`False` = fails/bug)
    or `(passed: bool, detail: Any)`.
    Returns `(minimal_failing_ops, failure_detail)`.
    """
    calls = 0

    def _eval(seq: list[Any]) -> tuple[bool, Any]:
        nonlocal calls
        calls += 1
        res = check_fn(seq)
        if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], bool):
            return res[0], res[1]
        return bool(res), None

    cur = list(ops)
    passed, cur_detail = _eval(cur)
    if passed:
        return cur, cur_detail

    # Phase 1: Binary search shortest failing prefix (cuts trailing noise immediately)
    lo, hi = 1, len(cur)
    while lo < hi and calls < max_iters:
        mid = (lo + hi) // 2
        ok, det = _eval(cur[:mid])
        if not ok:
            hi = mid
            cur_detail = det
        else:
            lo = mid + 1
    cur = cur[:hi]

    # Phase 2: Zeller's ddmin chunk reduction
    n = 2
    while len(cur) >= 2 and calls < max_iters:
        chunk_size = max(1, len(cur) // n)
        chunks = [cur[i : i + chunk_size] for i in range(0, len(cur), chunk_size)]
        reduced = False

        # Try single chunks first
        for ch in chunks:
            if not ch or len(ch) == len(cur) or calls >= max_iters:
                continue
            ok, det = _eval(ch)
            if not ok:
                cur = list(ch)
                cur_detail = det
                n = 2
                reduced = True
                break
        if reduced:
            continue

        # Try complements (removing one chunk at a time)
        for idx in range(len(chunks)):
            if calls >= max_iters:
                break
            comp = [item for j, ch in enumerate(chunks) if j != idx for item in ch]
            if not comp or len(comp) == len(cur):
                continue
            ok, det = _eval(comp)
            if not ok:
                cur = comp
                cur_detail = det
                n = max(n - 1, 2)
                reduced = True
                break
        if reduced:
            continue

        if n >= len(cur):
            break
        n = min(len(cur), n * 2)

    # Phase 3: Exact 1-minimal deletion fixed-point pass
    changed = True
    while changed and len(cur) > 1 and calls < max_iters:
        changed = False
        for idx in range(len(cur) - 1, -1, -1):
            if calls >= max_iters:
                break
            cand = cur[:idx] + cur[idx + 1 :]
            ok, det = _eval(cand)
            if not ok:
                cur = cand
                cur_detail = det
                changed = True
                break

    return cur, cur_detail


def _invoke_with_arity(fn: Callable[..., Any], all_args: tuple[Any, ...]) -> Any:
    """Invoke callback matching its positional parameter count gracefully."""
    try:
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
            return fn(*all_args)
        pos_count = sum(
            1
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
        return fn(*all_args[:pos_count])
    except (TypeError, ValueError):
        return fn(*all_args)


def _default_apply_op(obj: Any, op: Any) -> Any:
    if callable(op):
        return op(obj)
    if isinstance(op, tuple) and len(op) >= 1 and isinstance(op[0], str) and hasattr(obj, op[0]):
        return getattr(obj, op[0])(*op[1:])
    if hasattr(obj, "apply") and callable(obj.apply):
        return obj.apply(op)
    raise TypeError(f"Cannot dispatch op {op!r} on {type(obj).__name__}; pass apply_op=")


def _safe_state_repr(obj: Any, max_len: int = 180) -> str:
    if obj is None:
        return "None"
    for attr in ("snapshot_state", "state", "debug_state"):
        if hasattr(obj, attr) and callable(getattr(obj, attr)):
            try:
                s = repr(getattr(obj, attr)())
                return s[:max_len] + ("..." if len(s) > max_len else "")
            except Exception:
                pass
    try:
        s = repr(obj)
    except Exception:
        s = f"<{type(obj).__name__}>"
    return s[:max_len] + ("..." if len(s) > max_len else "")


def run_stateful_fuzzer(
    make_sys: Callable[[], Any],
    make_ref: Callable[[], Any] | None,
    gen_op: Callable[..., Any],
    check_invariant: Callable[..., Any] | None = None,
    *,
    apply_op: Callable[[Any, Any], Any] | None = None,
    n_trials: int = 200,
    max_len: int = 16,
    seed: int = 42,
    ledger: OracleLedger | None = None,
    ledger_files: list[str] | None = None,
    ledger_approach: str = "stateful_differential_fuzz",
) -> dict[str, Any]:
    """
    Run `n_trials` random operation sequences up to `max_len` steps against
    `(real_impl, pure_ref_model)` asserting both behavioral equivalence and
    explicit invariants after every step. On first failure, delta-debug shrinks
    to a minimal counterexample and optionally appends to `OracleLedger`.
    """
    t0 = time.monotonic()
    rng = random.Random(seed)
    exec_op = apply_op or _default_apply_op

    def _run_sequence(ops: list[Any]) -> tuple[bool, dict[str, Any] | None]:
        real = make_sys()
        ref = make_ref() if make_ref is not None else None
        for step_idx, op in enumerate(ops):
            real_exc: Exception | None = None
            ref_exc: Exception | None = None
            real_res: Any = None
            ref_res: Any = None

            try:
                real_res = exec_op(real, op)
            except Exception as exc:
                real_exc = exc

            if ref is not None:
                try:
                    ref_res = exec_op(ref, op)
                except Exception as exc:
                    ref_exc = exc

                if (real_exc is None) != (ref_exc is None):
                    err = (
                        f"Exception mismatch at step {step_idx} on {op!r}: "
                        f"real={real_exc!r} vs ref={ref_exc!r}"
                    )
                    return False, {
                        "step_idx": step_idx,
                        "error": err,
                        "real_state": _safe_state_repr(real),
                        "ref_state": _safe_state_repr(ref),
                    }
                if real_exc is None and real_res != ref_res:
                    err = (
                        f"Return mismatch at step {step_idx} on {op!r}: "
                        f"real={real_res!r} != ref={ref_res!r}"
                    )
                    return False, {
                        "step_idx": step_idx,
                        "error": err,
                        "real_state": _safe_state_repr(real),
                        "ref_state": _safe_state_repr(ref),
                    }
            elif real_exc is not None:
                return False, {
                    "step_idx": step_idx,
                    "error": f"Unhandled exception at step {step_idx} on {op!r}: {real_exc!r}",
                    "real_state": _safe_state_repr(real),
                    "ref_state": "None",
                }

            if check_invariant is not None:
                try:
                    inv = _invoke_with_arity(check_invariant, (real, ref, op, step_idx))
                    if inv is False:
                        return False, {
                            "step_idx": step_idx,
                            "error": f"Invariant returned False at step {step_idx} after {op!r}",
                            "real_state": _safe_state_repr(real),
                            "ref_state": _safe_state_repr(ref),
                        }
                    if isinstance(inv, tuple) and len(inv) == 2 and inv[0] is False:
                        return False, {
                            "step_idx": step_idx,
                            "error": f"Invariant failed at step {step_idx} after {op!r}: {inv[1]}",
                            "real_state": _safe_state_repr(real),
                            "ref_state": _safe_state_repr(ref),
                        }
                except AssertionError as exc:
                    return False, {
                        "step_idx": step_idx,
                        "error": f"Invariant AssertionError at step {step_idx} after {op!r}: {exc}",
                        "real_state": _safe_state_repr(real),
                        "ref_state": _safe_state_repr(ref),
                    }
        return True, None

    for trial in range(1, n_trials + 1):
        real = make_sys()
        ref = make_ref() if make_ref is not None else None
        seq_len = rng.randint(1, max_len)
        ops: list[Any] = []
        failed_info: dict[str, Any] | None = None

        for step_idx in range(seq_len):
            op = _invoke_with_arity(gen_op, (rng, step_idx, ref if ref is not None else real))
            ops.append(op)
            real_exc: Exception | None = None
            ref_exc: Exception | None = None
            real_res: Any = None
            ref_res: Any = None

            try:
                real_res = exec_op(real, op)
            except Exception as exc:
                real_exc = exc

            if ref is not None:
                try:
                    ref_res = exec_op(ref, op)
                except Exception as exc:
                    ref_exc = exc
                if (real_exc is None) != (ref_exc is None):
                    failed_info = {"step_idx": step_idx, "error": f"Exception mismatch: real={real_exc!r} vs ref={ref_exc!r}"}
                    break
                if real_exc is None and real_res != ref_res:
                    failed_info = {"step_idx": step_idx, "error": f"Return mismatch: real={real_res!r} != ref={ref_res!r}"}
                    break
            elif real_exc is not None:
                failed_info = {"step_idx": step_idx, "error": f"Unhandled exception: {real_exc!r}"}
                break

            if check_invariant is not None:
                try:
                    inv = _invoke_with_arity(check_invariant, (real, ref, op, step_idx))
                    if inv is False or (isinstance(inv, tuple) and len(inv) == 2 and inv[0] is False):
                        failed_info = {"step_idx": step_idx, "error": str(inv)}
                        break
                except AssertionError as exc:
                    failed_info = {"step_idx": step_idx, "error": str(exc)}
                    break

        if failed_info is not None:
            shrunk_ops, shrunk_det = shrink_sequence(ops, _run_sequence)
            # Re-verify shrunk sequence once to guarantee fresh detail fields
            ok_verify, verify_det = _run_sequence(shrunk_ops)
            final_det = verify_det if (not ok_verify and verify_det) else (shrunk_det or failed_info)
            cex = {
                "ops": shrunk_ops,
                "step_idx": int(final_det.get("step_idx", len(shrunk_ops) - 1)),
                "error": str(final_det.get("error", "")),
                "real_state": str(final_det.get("real_state", "")),
                "ref_state": str(final_det.get("ref_state", "")),
            }
            if ledger is not None:
                ledger.record(
                    files=ledger_files or [],
                    approach=ledger_approach,
                    failed_check=f"stateful_fuzzer(trial={trial},len={len(shrunk_ops)})",
                    counterexample=f"ops={shrunk_ops!r} -> {cex['error'][:100]}",
                )
            elapsed = round(time.monotonic() - t0, 3)
            report = "\n".join(
                [
                    f"[STATEFUL FUZZER] FAIL at trial {trial}/{n_trials} in {elapsed:.3f}s (shrunk {len(ops)} -> {len(shrunk_ops)} ops)",
                    f"  ops: {shrunk_ops!r}",
                    f"  step {cex['step_idx']}: {cex['error'][:160]}",
                    f"  real_state: {cex['real_state'][:140]}",
                    f"  ref_state:  {cex['ref_state'][:140]}",
                ]
            )
            return {
                "passed": False,
                "trials_run": trial,
                "seed": seed,
                "elapsed_s": elapsed,
                "original_len": len(ops),
                "shrunk_len": len(shrunk_ops),
                "counterexample": cex,
                "report": report,
            }

    elapsed = round(time.monotonic() - t0, 3)
    return {
        "passed": True,
        "trials_run": n_trials,
        "seed": seed,
        "elapsed_s": elapsed,
        "original_len": 0,
        "shrunk_len": 0,
        "counterexample": None,
        "report": f"[STATEFUL FUZZER] PASS {n_trials}/{n_trials} trials (max_len={max_len}, seed={seed}) in {elapsed:.3f}s",
    }


def dedup_by_coverage(
    cases: list[Any],
    run_one_fn: Callable[[Any], Any],
    *,
    track_paths: list[str] | None = None,
    track_branches: bool = True,
) -> dict[str, Any]:
    """
    AFL-style coverage-signature corpus minimizer.
    Traces executed lines + branch arcs per case via `sys.settrace` and uses
    greedy set-cover to return the minimal basis of inputs covering 100% of
    observed lines/branches.
    """
    t0 = time.monotonic()
    if not cases:
        return {
            "total_cases": 0,
            "kept_count": 0,
            "dropped_count": 0,
            "reduction_pct": 0.0,
            "total_features": 0,
            "kept_indices": [],
            "kept_cases": [],
            "per_case_new_features": [],
            "elapsed_s": 0.0,
        }

    this_file = os.path.realpath(__file__)
    stdlib_prefixes = tuple(
        {
            os.path.realpath(sys.prefix) + os.sep,
            os.path.realpath(sys.base_prefix) + os.sep,
        }
    )
    norm_track = [os.path.realpath(p) for p in track_paths] if track_paths else None
    file_ok_cache: dict[str, bool] = {}

    def _should_trace(filename: str) -> bool:
        cached = file_ok_cache.get(filename)
        if cached is not None:
            return cached
        if not filename or filename.startswith("<"):
            file_ok_cache[filename] = False
            return False
        real = os.path.realpath(filename)
        if norm_track is not None:
            ok = any(real == tp or real.startswith(tp.rstrip(os.sep) + os.sep) for tp in norm_track)
        else:
            if real == this_file:
                # Allow functions defined in caller code; if run_one_fn itself lives inside
                # swe_oracle.py (e.g. during self-test), allow tracing run_one_fn's own file
                # only when run_one_fn's code object belongs to this_file!
                fn_code = getattr(run_one_fn, "__code__", None)
                ok = bool(fn_code and os.path.realpath(fn_code.co_filename) == this_file)
            elif "site-packages" in real or real.startswith(stdlib_prefixes):
                ok = False
            else:
                ok = True
        file_ok_cache[filename] = ok
        return ok

    signatures: list[frozenset[tuple[Any, ...]]] = []
    all_features: set[tuple[Any, ...]] = set()
    prev_trace = sys.gettrace()

    for case in cases:
        feats: set[tuple[Any, ...]] = set()
        prev_ln_by_frame: dict[int, int] = {}

        def _tracer(frame: Any, event: str, arg: Any) -> Any:
            fn = frame.f_code.co_filename
            if event == "call":
                if not _should_trace(fn):
                    return None
                prev_ln_by_frame[id(frame)] = frame.f_lineno
                return _tracer
            if event == "line":
                if not _should_trace(fn):
                    return None
                ln = frame.f_lineno
                feats.add(("L", fn, ln))
                if track_branches:
                    fid = id(frame)
                    prev_ln = prev_ln_by_frame.get(fid)
                    if prev_ln is not None and prev_ln != ln:
                        feats.add(("B", fn, prev_ln, ln))
                    prev_ln_by_frame[fid] = ln
                return _tracer
            if event == "return":
                prev_ln_by_frame.pop(id(frame), None)
            return _tracer

        try:
            sys.settrace(_tracer)
            try:
                run_one_fn(case)
            except Exception:
                pass
        finally:
            sys.settrace(prev_trace)

        sig = frozenset(feats)
        signatures.append(sig)
        all_features.update(sig)

    # Greedy set-cover for minimal coverage basis
    uncovered = set(all_features)
    remaining = set(range(len(cases)))
    kept_indices: list[int] = []
    per_case_new: list[int] = []

    while uncovered and remaining:
        best_idx = -1
        best_gain = 0
        for idx in sorted(remaining):
            gain = len(signatures[idx] & uncovered)
            if gain > best_gain:
                best_gain = gain
                best_idx = idx
        if best_idx < 0 or best_gain == 0:
            break
        kept_indices.append(best_idx)
        per_case_new.append(best_gain)
        uncovered -= signatures[best_idx]
        remaining.remove(best_idx)

    kept_cases = [cases[i] for i in kept_indices]
    dropped = len(cases) - len(kept_cases)
    reduction = (100.0 * dropped / len(cases)) if cases else 0.0
    return {
        "total_cases": len(cases),
        "kept_count": len(kept_cases),
        "dropped_count": dropped,
        "reduction_pct": round(reduction, 1),
        "total_features": len(all_features),
        "kept_indices": kept_indices,
        "kept_cases": kept_cases,
        "per_case_new_features": per_case_new,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def _call_make_subject(
    make_subject: Callable[..., Any],
    delay_profile: dict[str, Any] | None,
    rng: random.Random,
) -> Any:
    """Invoke `make_subject` with `(delay_profile, rng)`, `(delay_profile,)`, or `()`."""
    try:
        sig = inspect.signature(make_subject)
        params = list(sig.parameters.values())
        if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
            return make_subject(delay_profile, rng)
        pos = [
            p
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(pos) == 0:
            return make_subject()
        if len(pos) == 1:
            return make_subject(delay_profile)
        return make_subject(delay_profile, rng)
    except (TypeError, ValueError):
        return make_subject(delay_profile) if delay_profile is not None else make_subject()


def run_concurrency_fuzzer(
    make_subject: Callable[..., Any],
    writer_fn: Callable[..., Any],
    reader_fn: Callable[..., Any],
    invariant_fn: Callable[..., Any],
    *,
    repeats: int = 15,
    duration_s: float = 0.05,
    delay_profiles: list[dict[str, Any]] | None = None,
    seed: int = 0,
    ledger: OracleLedger | None = None,
    ledger_files: list[str] | None = None,
    ledger_approach: str = "concurrency_fuzzer",
) -> dict[str, Any]:
    """
    General stdlib-only concurrency / mid-flight snapshot polling fuzzer.

    Spawns a writer thread and a high-frequency mid-flight reader/snapshot polling
    thread synchronized by a `threading.Barrier` across `repeats` runs (cycling
    optional asymmetric `delay_profiles` passed to `make_subject(delays)`).
    Checks `invariant_fn(reader_result, writer_state)` on every mid-flight poll
    and once more post-join, stopping immediately on first violation.
    """
    t0 = time.monotonic()
    rng = random.Random(seed)
    profiles: list[dict[str, Any] | None] = (
        list(delay_profiles) if delay_profiles else [None]
    )
    total_runs = max(repeats, len(profiles))
    total_polls = 0

    def _check_inv(
        reader_res: Any, writer_state: dict[str, Any], subject: Any
    ) -> tuple[bool, str]:
        try:
            res = _invoke_with_arity(invariant_fn, (reader_res, writer_state, subject))
        except AssertionError as exc:
            return False, f"AssertionError: {exc}"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"
        if res is False:
            return False, "invariant_fn returned False"
        if isinstance(res, tuple) and len(res) == 2 and res[0] is False:
            return False, str(res[1])
        return True, ""

    for run_idx in range(1, total_runs + 1):
        profile = profiles[(run_idx - 1) % len(profiles)]
        run_seed = rng.randint(0, 2**31 - 1)
        subject = _call_make_subject(make_subject, profile, random.Random(run_seed))

        stop_evt = threading.Event()
        barrier = threading.Barrier(2)
        viol_lock = threading.Lock()
        violation: dict[str, Any] | None = None
        run_polls = 0
        writer_state: dict[str, Any] = {
            "repeat": run_idx,
            "started": False,
            "done": False,
            "steps": 0,
            "result": None,
            "error": None,
            "delay_profile": profile,
        }

        def _record_violation(phase: str, err: str, reader_res: Any) -> None:
            nonlocal violation
            with viol_lock:
                if violation is None:
                    violation = {
                        "phase": phase,
                        "repeat": run_idx,
                        "poll": run_polls,
                        "delay_profile": profile,
                        "error": err,
                        "reader_result": repr(reader_res)[:200],
                        "writer_state": repr(dict(writer_state))[:200],
                    }
                    stop_evt.set()

        def _writer_loop() -> None:
            w_rng = random.Random(run_seed ^ 0x5A5A)
            try:
                barrier.wait(timeout=2.0)
            except threading.BrokenBarrierError:
                return
            writer_state["started"] = True
            deadline = time.monotonic() + max(duration_s, 0.0)
            step = 0
            try:
                while not stop_evt.is_set():
                    res = _invoke_with_arity(writer_fn, (subject, writer_state, step, w_rng))
                    step += 1
                    writer_state["steps"] = step
                    writer_state["result"] = res
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0)
            except Exception as exc:
                writer_state["error"] = f"{type(exc).__name__}: {exc}"
                _record_violation("writer_exception", writer_state["error"], None)
            finally:
                writer_state["done"] = True
                stop_evt.set()

        def _reader_loop() -> None:
            nonlocal run_polls
            try:
                barrier.wait(timeout=2.0)
            except threading.BrokenBarrierError:
                return
            while not stop_evt.is_set():
                try:
                    r_res = _invoke_with_arity(reader_fn, (subject, writer_state))
                except Exception as exc:
                    _record_violation(
                        "reader_exception", f"{type(exc).__name__}: {exc}", None
                    )
                    return
                run_polls += 1
                ok, err = _check_inv(r_res, writer_state, subject)
                if not ok:
                    _record_violation("mid_flight", err, r_res)
                    return
                time.sleep(0)

        t_w = threading.Thread(target=_writer_loop, daemon=True)
        t_r = threading.Thread(target=_reader_loop, daemon=True)
        t_w.start()
        t_r.start()
        join_timeout = max(duration_s * 10.0, 5.0)
        t_w.join(timeout=join_timeout)
        stop_evt.set()
        t_r.join(timeout=join_timeout)
        total_polls += run_polls

        if violation is None:
            try:
                final_res = _invoke_with_arity(reader_fn, (subject, writer_state))
            except Exception as exc:
                _record_violation("post_join_reader_exception", f"{type(exc).__name__}: {exc}", None)
            else:
                total_polls += 1
                ok, err = _check_inv(final_res, writer_state, subject)
                if not ok:
                    _record_violation("post_join", err, final_res)

        if violation is not None:
            elapsed = round(time.monotonic() - t0, 3)
            if ledger is not None:
                ledger.record(
                    files=ledger_files or [],
                    approach=ledger_approach,
                    failed_check=f"concurrency_fuzzer(repeat={run_idx},phase={violation['phase']})",
                    counterexample=f"delays={profile!r} -> {violation['error'][:100]}",
                )
            report = "\n".join(
                [
                    f"[CONCURRENCY FUZZER] FAIL at repeat {run_idx}/{total_runs} ({violation['phase']}) "
                    f"after {total_polls} polls in {elapsed:.3f}s",
                    f"  delay_profile: {profile!r}",
                    f"  error: {violation['error'][:160]}",
                    f"  reader_result: {violation['reader_result'][:140]}",
                    f"  writer_state:  {violation['writer_state'][:140]}",
                ]
            )
            return {
                "passed": False,
                "repeats_run": run_idx,
                "total_polls": total_polls,
                "elapsed_s": elapsed,
                "failing_repeat": run_idx,
                "delay_profile": profile,
                "counterexample": violation,
                "report": report,
            }

    elapsed = round(time.monotonic() - t0, 3)
    return {
        "passed": True,
        "repeats_run": total_runs,
        "total_polls": total_polls,
        "elapsed_s": elapsed,
        "failing_repeat": None,
        "delay_profile": None,
        "counterexample": None,
        "report": (
            f"[CONCURRENCY FUZZER] PASS {total_runs}/{total_runs} repeats "
            f"({total_polls} polls, profiles={len(profiles)}) in {elapsed:.3f}s"
        ),
    }


def _generate_wire_mutations(
    valid_bytes: bytes, *, max_cases: int = 64, seed: int = 0
) -> list[tuple[str, bytes]]:
    """
    Generate systematic, deduplicated malformed wire payloads from `valid_bytes`:
      - Truncations (0, 1, quarter, half, 3/4, len-2, len-1)
      - Extra trailing byte(s) (+0x00, +0xff, +0x01, +0x0000, +0xffff)
      - Nonzero trailing bit-padding flips (low/high bits of last & near-end bytes)
      - Single-byte bitflips across header, middle, and tail
    """
    rng = random.Random(seed)
    n = len(valid_bytes)
    cases: list[tuple[str, bytes]] = []
    seen: set[bytes] = {valid_bytes}

    def _add(label: str, data: bytes) -> None:
        if len(cases) >= max_cases or data in seen:
            return
        seen.add(data)
        cases.append((label, data))

    # 1. Truncations
    trunc_lens = [0, 1]
    if n > 2:
        trunc_lens.extend([max(1, n // 4), max(1, n // 2), max(1, (3 * n) // 4), n - 2, n - 1])
    elif n == 2:
        trunc_lens.append(1)
    for tl in trunc_lens:
        if 0 <= tl < n:
            lbl = "trunc_empty" if tl == 0 else (f"trunc_len_minus_{n - tl}" if n - tl <= 2 else f"trunc_{tl}")
            _add(lbl, valid_bytes[:tl])

    # 2. Extra trailing byte(s) appended
    for lbl, suffix in (
        ("trail_00", b"\x00"),
        ("trail_ff", b"\xff"),
        ("trail_01", b"\x01"),
        ("trail_0000", b"\x00\x00"),
        ("trail_ffff", b"\xff\xff"),
    ):
        _add(lbl, valid_bytes + suffix)

    # 3. Nonzero trailing bit-padding flips (last byte & near-end bytes)
    if n > 0:
        for offset in (n - 1, n - 2, n - 3):
            if offset < 0:
                continue
            masks = (0x01, 0x03, 0x07, 0x80) if offset == n - 1 else (0x01, 0x0F)
            for mask in masks:
                b = bytearray(valid_bytes)
                b[offset] ^= mask
                _add(f"padflip_off{offset}_m{mask:02x}", bytes(b))

    # 4. Single-byte bitflips across header / middle / tail
    if n > 0:
        key_positions: list[int] = []
        for pos in (0, 1, 2, 3, n // 4, n // 2, (3 * n) // 4, n - 4, n - 3, n - 2, n - 1):
            if 0 <= pos < n and pos not in key_positions:
                key_positions.append(pos)
        for pos in key_positions:
            for mask in (0x01, 0x80, 0xFF):
                b = bytearray(valid_bytes)
                b[pos] ^= mask
                _add(f"bitflip_pos{pos}_m{mask:02x}", bytes(b))
                if len(cases) >= max_cases:
                    break
            if len(cases) >= max_cases:
                break

        # Fill remaining budget up to max_cases with seeded random single-byte bitflips
        attempts = 0
        while len(cases) < max_cases and attempts < max_cases * 4:
            attempts += 1
            pos = rng.randrange(n)
            bit = 1 << rng.randrange(8)
            b = bytearray(valid_bytes)
            b[pos] ^= bit
            _add(f"randflip_pos{pos}_m{bit:02x}", bytes(b))

    return cases


def _normalize_wire_outcome(raw: Any) -> dict[str, Any]:
    """Normalize command return value into `{rc, stdout, stderr, exc}`."""
    if isinstance(raw, CmdResult):
        return {"rc": int(raw.returncode), "stdout": raw.stdout, "stderr": raw.stderr, "exc": None}
    if isinstance(raw, subprocess.CompletedProcess):
        out = raw.stdout.decode("utf-8", errors="replace") if isinstance(raw.stdout, bytes) else (raw.stdout or "")
        err = raw.stderr.decode("utf-8", errors="replace") if isinstance(raw.stderr, bytes) else (raw.stderr or "")
        return {"rc": int(raw.returncode), "stdout": out, "stderr": err, "exc": None}
    if isinstance(raw, tuple) and len(raw) == 3 and isinstance(raw[0], int):
        out = raw[1].decode("utf-8", errors="replace") if isinstance(raw[1], bytes) else str(raw[1])
        err = raw[2].decode("utf-8", errors="replace") if isinstance(raw[2], bytes) else str(raw[2])
        return {"rc": raw[0], "stdout": out, "stderr": err, "exc": None}
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], int):
        out = raw[1].decode("utf-8", errors="replace") if isinstance(raw[1], bytes) else str(raw[1])
        return {"rc": raw[0], "stdout": out, "stderr": "", "exc": None}
    return {"rc": 0, "stdout": repr(raw), "stderr": "", "exc": None}


def run_wire_command_fuzzer(
    valid_bytes: bytes,
    commands_dict: dict[str, Callable[[bytes], Any]],
    *,
    max_cases: int = 64,
    seed: int = 0,
    ledger: OracleLedger | None = None,
    ledger_files: list[str] | None = None,
    ledger_approach: str = "wire_command_fuzzer",
) -> dict[str, Any]:
    """
    General malformed wire / command-matrix fuzzer.

    Generates systematic malformed wire mutations from `valid_bytes` (truncations,
    trailing bytes, nonzero trailing bit-padding flips, and header/middle/tail
    single-byte bitflips), executes every command callable in `commands_dict`,
    and reports:
      - `mismatches`: any divergence between `ref_<cmd>` and `cand_<cmd>` pairs
      - `exceptions`: any unhandled exceptions raised by any command
      - `cross_command_divergences`: accept/reject disagreements across standalone commands
    """
    t0 = time.monotonic()
    cases = _generate_wire_mutations(valid_bytes, max_cases=max_cases, seed=seed)
    cmd_names = list(commands_dict.keys())

    # Identify `ref_<cmd>` / `cand_<cmd>` differential pairs automatically
    paired_bases: list[str] = []
    for name in cmd_names:
        if name.startswith("ref_"):
            base = name[4:]
            if f"cand_{base}" in commands_dict:
                paired_bases.append(base)
    paired_set = {f"ref_{b}" for b in paired_bases} | {f"cand_{b}" for b in paired_bases}
    standalone_cmds = [c for c in cmd_names if c not in paired_set]

    mismatches: list[dict[str, Any]] = []
    exceptions: list[dict[str, Any]] = []
    cross_divergences: list[dict[str, Any]] = []
    case_summaries: list[dict[str, Any]] = []

    for case_name, payload in cases:
        outcomes: dict[str, dict[str, Any]] = {}
        for cname, fn in commands_dict.items():
            try:
                raw = fn(payload)
                rec = _normalize_wire_outcome(raw)
            except Exception as exc:
                rec = {
                    "rc": -1,
                    "stdout": "",
                    "stderr": f"{type(exc).__name__}: {exc}",
                    "exc": f"{type(exc).__name__}: {exc}",
                }
                exceptions.append(
                    {
                        "case": case_name,
                        "command": cname,
                        "payload_len": len(payload),
                        "payload_hex": payload[:32].hex(),
                        "exception": rec["exc"],
                    }
                )
            outcomes[cname] = rec

        # Check differential ref_<cmd> vs cand_<cmd> pairs
        for base in paired_bases:
            ref_r = outcomes[f"ref_{base}"]
            cand_r = outcomes[f"cand_{base}"]
            ref_ok = ref_r["exc"] is None and ref_r["rc"] == 0
            cand_ok = cand_r["exc"] is None and cand_r["rc"] == 0
            reason: str | None = None
            if (ref_r["exc"] is None) != (cand_r["exc"] is None):
                reason = f"exception parity mismatch: ref={ref_r['exc']!r} vs cand={cand_r['exc']!r}"
            elif ref_ok != cand_ok:
                reason = f"accept/reject mismatch: ref_rc={ref_r['rc']} vs cand_rc={cand_r['rc']}"
            elif ref_ok and cand_ok and ref_r["stdout"] != cand_r["stdout"]:
                reason = f"stdout mismatch on accepted payload: ref={ref_r['stdout'][:60]!r} vs cand={cand_r['stdout'][:60]!r}"
            if reason is not None:
                mismatches.append(
                    {
                        "case": case_name,
                        "command": base,
                        "payload_len": len(payload),
                        "payload_hex": payload[:32].hex(),
                        "ref": ref_r,
                        "cand": cand_r,
                        "reason": reason,
                    }
                )

        # Check cross-command accept/reject consistency for standalone commands (e.g., list vs unpack)
        if len(standalone_cmds) >= 2:
            accepted = [c for c in standalone_cmds if outcomes[c]["exc"] is None and outcomes[c]["rc"] == 0]
            rejected = [c for c in standalone_cmds if outcomes[c]["exc"] is not None or outcomes[c]["rc"] != 0]
            if accepted and rejected:
                cross_divergences.append(
                    {
                        "case": case_name,
                        "payload_len": len(payload),
                        "payload_hex": payload[:32].hex(),
                        "accepted": accepted,
                        "rejected": rejected,
                    }
                )

        case_summaries.append(
            {
                "case": case_name,
                "payload_len": len(payload),
                "outcomes": {
                    k: {"rc": v["rc"], "exc": v["exc"]} for k, v in outcomes.items()
                },
            }
        )

    elapsed = round(time.monotonic() - t0, 3)
    passed = (len(mismatches) == 0) and (len(exceptions) == 0)

    if not passed and ledger is not None:
        first_msg = (
            f"{mismatches[0]['case']}[{mismatches[0]['command']}]: {mismatches[0]['reason']}"
            if mismatches
            else f"{exceptions[0]['case']}[{exceptions[0]['command']}]: {exceptions[0]['exception']}"
        )
        ledger.record(
            files=ledger_files or [],
            approach=ledger_approach,
            failed_check=f"wire_command_fuzzer(mismatches={len(mismatches)},exc={len(exceptions)})",
            counterexample=first_msg[:120],
        )

    status = "PASS" if passed else "FAIL"
    rep_lines = [
        f"[WIRE COMMAND FUZZER] {status} cases={len(cases)} cmds={len(cmd_names)} "
        f"mismatches={len(mismatches)} exceptions={len(exceptions)} "
        f"cross_div={len(cross_divergences)} in {elapsed:.3f}s"
    ]
    for m in mismatches[:6]:
        rep_lines.append(
            f"  MISMATCH {m['case']} ({m['command']}, len={m['payload_len']}): {m['reason'][:110]}"
        )
    if len(mismatches) > 6:
        rep_lines.append(f"  ... (+{len(mismatches) - 6} more mismatches)")
    for ex in exceptions[:4]:
        rep_lines.append(
            f"  EXC {ex['case']} ({ex['command']}, len={ex['payload_len']}): {ex['exception'][:110]}"
        )
    if cross_divergences and not mismatches:
        for cd in cross_divergences[:4]:
            rep_lines.append(
                f"  CROSS-DIV {cd['case']} (len={cd['payload_len']}): accepted={cd['accepted']} rejected={cd['rejected']}"
            )

    return {
        "passed": passed,
        "cases_tested": len(cases),
        "commands": cmd_names,
        "paired_commands": paired_bases,
        "elapsed_s": elapsed,
        "mismatches": mismatches,
        "exceptions": exceptions,
        "cross_command_divergences": cross_divergences,
        "results": case_summaries,
        "report": "\n".join(rep_lines[:15]),
    }


# ---------------------------------------------------------------------------
# 7. Realistic 3-Class Pre-Validation Suite (`--validate-oracle`)
# ---------------------------------------------------------------------------

DEFAULT_GO_DOCKER_IMAGE = (
    "public.ecr.aws/d3j8x8q7/swe-bench-202605:kh731cskx45z0t0961464d9ezx8220nt-v1.1"
)


def run_validate_oracle(*, run_docker_go: bool = True) -> int:
    """
    Realistic 3-class pre-validation of the FULL mechanical oracle toolset
    (`diff_coverage` + `diff_mutation` + `pairwise_cover` + `run_stateful_fuzzer`
    + `dedup_by_coverage` + `OracleLedger`) in `/tmp/` + 1 disposable Go Docker
    container unconditionally cleaned up in `finally`.
    """
    t_all = time.monotonic()
    hits = 0
    total = 0

    def _report_class(title: str, ok: bool, elapsed: float, summary: str) -> None:
        nonlocal hits, total
        total += 1
        if ok:
            hits += 1
        tag = "HIT" if ok else "MISS"
        print(f"[{tag}] {title} ({elapsed:.3f}s)")
        for ln in summary.splitlines():
            print(f"      {ln}")

    # ==================================================================
    # Class 1: Stateful Ordering / Durability Prefix Bug (Multi-File Python in /tmp/)
    # ==================================================================
    t0 = time.monotonic()
    c1_ledger = OracleLedger(run_id=f"val_c1_{os.getpid()}_{uuid.uuid4().hex[:6]}")
    try:
        with tempfile.TemporaryDirectory(prefix="swe_val_c1_") as td:
            repo = Path(td)
            _git_init_and_commit(
                repo,
                {
                    "log_writer.py": "class AppendLog:\n    pass\n",
                    "coordinator.py": "class CommitCoordinator:\n    pass\n",
                    "test_log.py": "def test_placeholder():\n    assert True\n",
                },
            )
            # Multi-file patch: AppendLog + CommitCoordinator with:
            #  (1) Out-of-order durability prefix bug (commits tx N even when tx N-1 is unflushed!)
            #  (2) Untested `else` branch (max_pending overflow rejection)
            #  (3) Untested `<` vs `<=` boundary (`len(self.pending) < self.max_pending`)
            (repo / "log_writer.py").write_text(
                "class AppendLog:\n"
                "    def __init__(self):\n"
                "        self.entries = []\n"
                "        self.flushed = set()\n"
                "\n"
                "    def append(self, tx_id: int, val: int) -> None:\n"
                "        self.entries.append((tx_id, val))\n"
                "\n"
                "    def flush(self, tx_id: int) -> bool:\n"
                "        if any(t == tx_id for t, _ in self.entries):\n"
                "            self.flushed.add(tx_id)\n"
                "            return True\n"
                "        return False\n"
                "\n"
                "    def is_flushed(self, tx_id: int) -> bool:\n"
                "        return tx_id in self.flushed\n"
                "\n"
                "    def recover_contiguous_prefix(self) -> list[tuple[int, int]]:\n"
                "        out = []\n"
                "        for tx_id, val in self.entries:\n"
                "            if tx_id not in self.flushed:\n"
                "                break\n"
                "            out.append((tx_id, val))\n"
                "        return out\n",
                encoding="utf-8",
            )
            (repo / "coordinator.py").write_text(
                "from log_writer import AppendLog\n\n"
                "class CommitCoordinator:\n"
                "    def __init__(self, max_pending: int = 4):\n"
                "        self.max_pending = max_pending\n"
                "        self.log = AppendLog()\n"
                "        self.pending = []\n"
                "        self.committed = []\n"
                "\n"
                "    def prepare(self, tx_id: int, val: int) -> bool:\n"
                "        if tx_id in self.pending or any(t == tx_id for t, _ in self.log.entries):\n"
                "            return False\n"
                "        if len(self.pending) < self.max_pending:\n"
                "            self.log.append(tx_id, val)\n"
                "            self.pending.append(tx_id)\n"
                "            return True\n"
                "        else:\n"
                "            return False\n"
                "\n"
                "    def flush(self, tx_id: int) -> bool:\n"
                "        return self.log.flush(tx_id)\n"
                "\n"
                "    def commit(self, tx_id: int) -> bool:\n"
                "        # BUG: checks only tx_id flushed, ignores earlier unflushed prefix!\n"
                "        if tx_id in self.pending and self.log.is_flushed(tx_id):\n"
                "            self.pending.remove(tx_id)\n"
                "            self.committed.append(tx_id)\n"
                "            return True\n"
                "        return False\n"
                "\n"
                "    def crash_and_recover(self) -> list[int]:\n"
                "        durable = [t for t, _ in self.log.recover_contiguous_prefix()]\n"
                "        self.pending = []\n"
                "        return durable\n",
                encoding="utf-8",
            )
            # Happy-path test passes 100% (never hits out-of-order flush, max_pending boundary, or overflow else)
            (repo / "test_log.py").write_text(
                "from coordinator import CommitCoordinator\n\n"
                "def test_happy_path_sequential():\n"
                "    cc = CommitCoordinator(max_pending=4)\n"
                "    assert cc.prepare(1, 100) is True\n"
                "    assert cc.flush(1) is True\n"
                "    assert cc.commit(1) is True\n"
                "    assert cc.crash_and_recover() == [1]\n",
                encoding="utf-8",
            )

            cov = run_diff_coverage(repo)
            mut = run_diff_mutation(repo, max_mutants=12, timeout_s=15.0)
            assert cov["tests_passed"], f"Happy path tests should pass: {cov}"
            assert any(
                x["file"] == "coordinator.py" and x["line"] == 18
                for x in cov["uncovered_diff_lines"]
            ), f"Expected coordinator.py:18 else branch uncovered: {cov['uncovered_diff_lines']}"
            assert any(
                m["file"] == "coordinator.py" and m["line"] == 13 and "<" in m["orig"] and "<=" in m["mutated"]
                for m in mut["survived"]
            ), f"Expected `<` -> `<=` mutant at coordinator.py:13 to survive: {mut['survived']}"

            # Import the synthetic patch into Python and run stateful differential fuzzer
            sys.path.insert(0, str(repo))
            try:
                for mod_name in ("log_writer", "coordinator"):
                    sys.modules.pop(mod_name, None)
                import coordinator as _coord_mod  # type: ignore

                class _RefCoordinator:
                    def __init__(self, max_pending: int = 4) -> None:
                        self.max_pending = max_pending
                        self.entries: list[tuple[int, int]] = []
                        self.flushed: set[int] = set()
                        self.pending: list[int] = []
                        self.committed: list[int] = []

                    def prepare(self, tx_id: int, val: int) -> bool:
                        if tx_id in self.pending or any(t == tx_id for t, _ in self.entries):
                            return False
                        if len(self.pending) < self.max_pending:
                            self.entries.append((tx_id, val))
                            self.pending.append(tx_id)
                            return True
                        return False

                    def flush(self, tx_id: int) -> bool:
                        if any(t == tx_id for t, _ in self.entries):
                            self.flushed.add(tx_id)
                            return True
                        return False

                    def commit(self, tx_id: int) -> bool:
                        if tx_id not in self.pending:
                            return False
                        # Pure spec: tx_id may commit ONLY if every prior entry is also flushed
                        for t, _ in self.entries:
                            if t not in self.flushed:
                                return False
                            if t == tx_id:
                                break
                        self.pending.remove(tx_id)
                        self.committed.append(tx_id)
                        return True

                    def crash_and_recover(self) -> list[int]:
                        durable = []
                        for t, _ in self.entries:
                            if t not in self.flushed:
                                break
                            durable.append(t)
                        self.pending = []
                        return durable

                    def state(self) -> dict[str, Any]:
                        return {"flushed": sorted(self.flushed), "committed": list(self.committed)}

                def _gen_c1_op(r: random.Random, step: int, _st: Any) -> tuple[Any, ...]:
                    choice = r.choice(["prepare", "prepare", "flush", "commit", "recover"])
                    tx = r.randint(1, 3)
                    if choice == "prepare":
                        return ("prepare", tx, step * 10)
                    if choice == "flush":
                        return ("flush", tx)
                    if choice == "commit":
                        return ("commit", tx)
                    return ("crash_and_recover",)

                def _inv_durable_prefix(real: Any, _ref: Any, op: Any, _idx: int) -> None:
                    if op == ("crash_and_recover",):
                        durable = set(t for t, _ in real.log.recover_contiguous_prefix())
                        for c_tx in real.committed:
                            assert c_tx in durable, f"Committed tx {c_tx} lost on crash! durable={sorted(durable)}"

                fuzz1 = run_stateful_fuzzer(
                    make_sys=lambda: _coord_mod.CommitCoordinator(max_pending=4),
                    make_ref=lambda: _RefCoordinator(max_pending=4),
                    gen_op=_gen_c1_op,
                    check_invariant=_inv_durable_prefix,
                    n_trials=200,
                    max_len=14,
                    seed=42,
                    ledger=c1_ledger,
                    ledger_files=["log_writer.py", "coordinator.py"],
                    ledger_approach="Commit on per-tx flush without contiguous prefix check",
                )
            finally:
                sys.path.remove(str(repo))
                for mod_name in ("log_writer", "coordinator"):
                    sys.modules.pop(mod_name, None)

            assert not fuzz1["passed"], "Fuzzer MUST catch out-of-order durability prefix bug!"
            assert fuzz1["shrunk_len"] <= 4, f"Expected shrunk counterexample <= 4 ops, got {fuzz1['shrunk_len']}: {fuzz1['counterexample']}"
            card1 = c1_ledger.format_rewind_card()
            assert _estimate_tokens(card1) <= 150

            _report_class(
                "Class 1 — Stateful Ordering / Prefix Bug (Multi-File Python)",
                True,
                time.monotonic() - t0,
                (
                    f"diff_cov={cov['coverage_pct']:.1f}% (uncov={len(cov['uncovered_diff_lines'])}, "
                    f"branches={len(cov['uncovered_branches'])}) | "
                    f"diff_mut: survived={len(mut['survived'])} (caught coordinator.py:13 `<`->`<=`)\n"
                    f"fuzzer: FAIL at trial {fuzz1['trials_run']} in {fuzz1['elapsed_s']:.3f}s, "
                    f"shrunk {fuzz1['original_len']} -> {fuzz1['shrunk_len']} ops: {fuzz1['counterexample']['ops']}\n"
                    f"error: {fuzz1['counterexample']['error']} | ledger card={_estimate_tokens(card1)}/150 tok"
                ),
            )
    finally:
        c1_ledger.clear()

    # ==================================================================
    # Class 2: Retention / Resource Budget Bug (Multi-File Python in /tmp/)
    # ==================================================================
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="swe_val_c2_") as td:
        repo = Path(td)
        _git_init_and_commit(
            repo,
            {
                "version_store.py": "class VersionStore:\n    pass\n",
                "flusher.py": "class CompactionFlusher:\n    pass\n",
                "test_store.py": "def test_placeholder():\n    assert True\n",
            },
        )
        (repo / "version_store.py").write_text(
            "class VersionStore:\n"
            "    def __init__(self):\n"
            "        self.ts = 0\n"
            "        self.versions = {}  # key -> list[(ts, val)]\n"
            "        self.active_snaps = []\n"
            "\n"
            "    def put(self, key: str, val: int) -> int:\n"
            "        self.ts += 1\n"
            "        self.versions.setdefault(key, []).append((self.ts, val))\n"
            "        return self.ts\n"
            "\n"
            "    def open_snapshot(self) -> int:\n"
            "        self.active_snaps.append(self.ts)\n"
            "        return self.ts\n"
            "\n"
            "    def close_snapshot(self, snap_ts: int) -> bool:\n"
            "        if snap_ts in self.active_snaps:\n"
            "            self.active_snaps.remove(snap_ts)\n"
            "            return True\n"
            "        return False\n"
            "\n"
            "    def get(self, key: str, snap_ts: int | None = None):\n"
            "        horizon = self.ts if snap_ts is None else snap_ts\n"
            "        for v_ts, val in reversed(self.versions.get(key, [])):\n"
            "            if v_ts <= horizon:\n"
            "                return val\n"
            "        return None\n",
            encoding="utf-8",
        )
        (repo / "flusher.py").write_text(
            "class CompactionFlusher:\n"
            "    def compact(self, store) -> int:\n"
            "        # BUG: preserves ALL versions <= oldest_snap instead of keeping ONLY the\n"
            "        # newest version <= oldest_snap, so superseded versions leak forever!\n"
            "        horizon = min(store.active_snaps) if store.active_snaps else store.ts\n"
            "        dropped = 0\n"
            "        for key, vers in list(store.versions.items()):\n"
            "            if not store.active_snaps:\n"
            "                if len(vers) > 1:\n"
            "                    dropped += len(vers) - 1\n"
            "                    store.versions[key] = [vers[-1]]\n"
            "            else:\n"
            "                # Buggy retention: keeps every version <= horizon!\n"
            "                kept = [v for v in vers if v[0] <= horizon or v[0] > horizon]\n"
            "                dropped += len(vers) - len(kept)\n"
            "                store.versions[key] = kept\n"
            "        return dropped\n",
            encoding="utf-8",
        )
        # Visibility tests pass 100% despite retention leak!
        (repo / "test_store.py").write_text(
            "from version_store import VersionStore\n"
            "from flusher import CompactionFlusher\n\n"
            "def test_visibility():\n"
            "    s = VersionStore()\n"
            "    f = CompactionFlusher()\n"
            "    s.put('k', 1)\n"
            "    snap = s.open_snapshot()\n"
            "    s.put('k', 2)\n"
            "    f.compact(s)\n"
            "    assert s.get('k', snap) == 1\n"
            "    assert s.get('k') == 2\n",
            encoding="utf-8",
        )

        # Verify pairwise_cover + dedup_by_coverage + stateful retention invariant fuzzer (<1s!)
        axes2 = {
            "key_space": ["k1", "k2", "k3", "k4"],
            "writes_before_snap": [0, 1, 2, 3],
            "snap_state": ["none", "open", "closed"],
            "compact_call": [False, True],
        }
        pw2 = pairwise_cover(axes2)
        pw2_cov, pw2_tot = verify_pairwise_coverage(axes2, pw2)
        assert pw2_cov == pw2_tot == 62 and len(pw2) <= 20

        sys.path.insert(0, str(repo))
        try:
            for mod_name in ("version_store", "flusher"):
                sys.modules.pop(mod_name, None)
            import version_store as _vs_mod  # type: ignore
            import flusher as _fl_mod  # type: ignore

            class _StoreSystem:
                def __init__(self) -> None:
                    self.store = _vs_mod.VersionStore()
                    self.flusher = _fl_mod.CompactionFlusher()
                    self.last_snap: int | None = None

                def put(self, key: str, val: int) -> int:
                    return self.store.put(key, val)

                def open_snapshot(self) -> int:
                    self.last_snap = self.store.open_snapshot()
                    return self.last_snap

                def close_last(self) -> bool:
                    if self.last_snap is None:
                        return False
                    ok = self.store.close_snapshot(self.last_snap)
                    self.last_snap = None
                    return ok

                def compact(self) -> int:
                    self.flusher.compact(self.store)
                    return 0

                def get(self, key: str) -> Any:
                    return self.store.get(key)

                def state(self) -> dict[str, Any]:
                    return {
                        "active_snaps": list(self.store.active_snaps),
                        "versions": {k: list(v) for k, v in self.store.versions.items()},
                    }

            def _gen_c2_op(r: random.Random, step: int, _st: Any) -> tuple[Any, ...]:
                kind = r.choice(["put", "put", "open_snapshot", "close_last", "compact", "get"])
                key = r.choice(["a", "b"])
                if kind == "put":
                    return ("put", key, step)
                if kind == "get":
                    return ("get", key)
                return (kind,)

            def _inv_retention_budget(real: Any, _ref: Any, op: Any, _idx: int) -> None:
                if op != ("compact",):
                    return
                horizon = min(real.store.active_snaps) if real.store.active_snaps else real.store.ts
                for k, vers in real.store.versions.items():
                    below_or_eq = [v for v in vers if v[0] <= horizon]
                    assert len(below_or_eq) <= 1, (
                        f"Over-retained {len(below_or_eq)} versions <= horizon {horizon} for key {k!r}: {below_or_eq}"
                    )

            fuzz2 = run_stateful_fuzzer(
                make_sys=_StoreSystem,
                make_ref=None,
                gen_op=_gen_c2_op,
                check_invariant=_inv_retention_budget,
                n_trials=200,
                max_len=14,
                seed=7,
            )

            # Coverage-signature dedup on a 32-case pairwise-expanded corpus
            def _run_c2_case(row: dict[str, Any]) -> None:
                st = _StoreSystem()
                for idx in range(row["writes_before_snap"]):
                    st.put(row["key_space"], idx)
                if row["snap_state"] in ("open", "closed"):
                    st.open_snapshot()
                if row["snap_state"] == "closed":
                    st.close_last()
                if row["compact_call"]:
                    st.compact()
                st.get(row["key_space"])

            dedup2 = dedup_by_coverage(pw2 * 2, _run_c2_case, track_paths=[str(repo)])
        finally:
            sys.path.remove(str(repo))
            for mod_name in ("version_store", "flusher"):
                sys.modules.pop(mod_name, None)

        assert not fuzz2["passed"], "Fuzzer MUST catch over-retention below active snapshot horizon!"
        assert fuzz2["elapsed_s"] < 1.0, f"Class 2 fuzz took too long: {fuzz2['elapsed_s']}s"
        assert fuzz2["shrunk_len"] <= 5, f"Expected shrunk len <= 5, got {fuzz2['shrunk_len']}"
        assert dedup2["kept_count"] < dedup2["total_cases"] and dedup2["dropped_count"] > 0

        _report_class(
            "Class 2 — Retention / Resource Budget Bug (Multi-File Python)",
            True,
            time.monotonic() - t0,
            (
                f"pairwise: 96->{len(pw2)} ({pw2_cov}/{pw2_tot} pairs) | "
                f"dedup_by_coverage: {dedup2['total_cases']}->{dedup2['kept_count']} "
                f"({dedup2['reduction_pct']:.1f}% dropped, {dedup2['total_features']} features)\n"
                f"fuzzer: FAIL at trial {fuzz2['trials_run']} in {fuzz2['elapsed_s']:.3f}s (<1s!), "
                f"shrunk {fuzz2['original_len']} -> {fuzz2['shrunk_len']} ops: {fuzz2['counterexample']['ops']}\n"
                f"error: {fuzz2['counterexample']['error']}"
            ),
        )

    # ==================================================================
    # Class 3: Multi-File Go SGR State Machine / Reset-Reapply + Boundary Bug (Disposable Docker)
    # ==================================================================
    if run_docker_go:
        t0 = time.monotonic()
        img_check = subprocess.run(
            ["docker", "image", "inspect", DEFAULT_GO_DOCKER_IMAGE, "--format", "{{.Id}}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if img_check.returncode != 0:
            _report_class(
                "Class 3 — Go SGR State Machine Bug (Disposable Docker)",
                False,
                time.monotonic() - t0,
                f"Docker/image unavailable in this environment: {img_check.stderr.strip()[:140]}",
            )
        else:
            cid: str | None = None
            cname = f"swe-oracle-val-c3-{os.getpid()}-{uuid.uuid4().hex[:6]}"
            try:
                cid = subprocess.check_output(
                    [
                        "docker", "run", "-d", "--name", cname,
                        "--platform", "linux/amd64", "--network", "none",
                        DEFAULT_GO_DOCKER_IMAGE, "sleep", "300",
                    ],
                    text=True,
                ).strip()
                env = ExecEnv(workdir="/app", docker_cid=cid)

                # Multi-file ~60-line Go patch: sgr_state.go + sgr_rewrite.go + sgr_rewrite_test.go
                env.write_text(
                    "sgr_state.go",
                    "package termenv\n\n"
                    "import \"strings\"\n\n"
                    "type sgrState struct {\n"
                    "\tactive   []string\n"
                    "\tmaxDepth int\n"
                    "}\n\n"
                    "func newSGRState(maxDepth int) *sgrState {\n"
                    "\treturn &sgrState{maxDepth: maxDepth}\n"
                    "}\n\n"
                    "func (s *sgrState) push(code string) bool {\n"
                    "\tif len(s.active) < s.maxDepth {\n"
                    "\t\ts.active = append(s.active, code)\n"
                    "\t\treturn true\n"
                    "\t} else {\n"
                    "\t\treturn false\n"
                    "\t}\n"
                    "}\n\n"
                    "func (s *sgrState) resetAndReapply(outer []string) string {\n"
                    "\ts.active = append([]string{}, outer...)\n"
                    "\tif len(s.active) == 0 {\n"
                    "\t\treturn \"\\x1b[0m\"\n"
                    "\t}\n"
                    "\treturn \"\\x1b[0m\\x1b[\" + strings.Join(s.active, \";\") + \"m\"\n"
                    "}\n",
                )
                env.write_text(
                    "sgr_rewrite.go",
                    "package termenv\n\n"
                    "import \"strings\"\n\n"
                    "func rewriteSGRSequence(seq string, outer []string, maxDepth int) string {\n"
                    "\tst := newSGRState(maxDepth)\n"
                    "\tfor _, code := range outer {\n"
                    "\t\tst.push(code)\n"
                    "\t}\n"
                    "\tif seq == \"\\x1b[0m\" {\n"
                    "\t\treturn st.resetAndReapply(outer)\n"
                    "\t}\n"
                    "\tif seq == \"\\x1b[m\" {\n"
                    "\t\t// Bare implicit reset branch — untested by basic test!\n"
                    "\t\treturn st.resetAndReapply(outer)\n"
                    "\t}\n"
                    "\tif strings.HasPrefix(seq, \"\\x1b[\") && strings.HasSuffix(seq, \"m\") {\n"
                    "\t\tbody := seq[2 : len(seq)-1]\n"
                    "\t\tif st.push(body) {\n"
                    "\t\t\treturn seq\n"
                    "\t\t}\n"
                    "\t\treturn \"\"\n"
                    "\t}\n"
                    "\treturn seq\n"
                    "}\n",
                )
                # Weak Go test: tests only explicit `\x1b[0m` and push strictly below maxDepth
                env.write_text(
                    "sgr_rewrite_test.go",
                    "package termenv\n\n"
                    "import \"testing\"\n\n"
                    "func TestSGRRewriteBasic(t *testing.T) {\n"
                    "\tgot := rewriteSGRSequence(\"\\x1b[0m\", []string{\"1\"}, 3)\n"
                    "\tif got != \"\\x1b[0m\\x1b[1m\" {\n"
                    "\t\tt.Fatalf(\"got %q\", got)\n"
                    "\t}\n"
                    "\tgot2 := rewriteSGRSequence(\"\\x1b[31m\", []string{\"1\"}, 3)\n"
                    "\tif got2 != \"\\x1b[31m\" {\n"
                    "\t\tt.Fatalf(\"got %q\", got2)\n"
                    "\t}\n"
                    "}\n",
                )

                t_chk = time.monotonic()
                cov_go = run_diff_coverage(
                    env, test_cmd="go test -run TestSGRRewrite .", timeout_s=30.0
                )
                uncov_skip: dict[str, set[int]] = {}
                for item in cov_go["uncovered_diff_lines"]:
                    uncov_skip.setdefault(item["file"], set()).add(item["line"])
                mut_go = run_diff_mutation(
                    env,
                    test_cmd="go test -run TestSGRRewrite .",
                    max_mutants=6,
                    timeout_s=15.0,
                    check_baseline=not cov_go["tests_passed"],
                    skip_lines=uncov_skip,
                )
                chk_elapsed = time.monotonic() - t_chk

                cov_lines = cov_go["highlight_report"].splitlines()
                mut_lines = mut_go["mutation_report"].splitlines()
                caught_branch = any(
                    x["file"] == "sgr_rewrite.go" and "resetAndReapply" in x["code"]
                    for x in cov_go["uncovered_diff_lines"]
                ) or any(
                    x["file"] == "sgr_state.go" and "return false" in x["code"]
                    for x in cov_go["uncovered_diff_lines"]
                )
                caught_boundary = any(
                    m["file"] == "sgr_state.go" and "<" in m["orig"] and "<=" in m["mutated"]
                    for m in mut_go["survived"]
                )
                ok_c3 = (
                    cov_go["tests_passed"]
                    and caught_branch
                    and caught_boundary
                    and len(cov_lines) <= 15
                    and len(mut_lines) <= 15
                )
                _report_class(
                    "Class 3 — Multi-File Go SGR State Machine / Boundary Bug (Disposable Docker)",
                    ok_c3,
                    chk_elapsed,
                    (
                        f"check_time={chk_elapsed:.3f}s | cov_lines={len(cov_lines)} (<=15) | mut_lines={len(mut_lines)} (<=15)\n"
                        f"{cov_go['highlight_report']}\n"
                        f"{mut_go['mutation_report']}"
                    ),
                )
            finally:
                if cid:
                    subprocess.run(
                        ["docker", "rm", "-f", cid],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )

    total_s = time.monotonic() - t_all
    hit_rate = (100.0 * hits / total) if total else 0.0
    print(f"\nOracle Pre-Validation Summary: {hits}/{total} hits ({hit_rate:.1f}% hit rate) in {total_s:.3f}s")
    return 0 if hits == total else 1


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="swe_oracle.py",
        description="100% Mechanical, Zero-LLM SWE Diff-Oracle (Diff Coverage, Boundary Mutation, Failure Ledger, Differential Fuzzer).",
    )
    p.add_argument("--self-test", action="store_true", help="Run self-contained CPU verification suite in /tmp/")
    p.add_argument("--validate-oracle", action="store_true", help="Run realistic 3-class pre-validation suite (/tmp/ + disposable Go Docker)")
    p.add_argument("--no-docker", action="store_true", help="Skip Docker-based Class 3 during --validate-oracle")
    sub = p.add_subparsers(dest="cmd")

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--workdir", default=".", help="Local repo path (or container path when --docker-cid is set)")
        sp.add_argument("--docker-cid", default=None, help="Optional Docker container ID (defaults workdir to /app)")
        sp.add_argument("--base-ref", default=None, help="Optional git base ref for diff (default: HEAD + untracked)")
        sp.add_argument("--snapshot-dir", default=DEFAULT_SNAPSHOT_DIR, help="Baseline snapshot dir under /tmp/ for non-git workdirs")
        sp.add_argument("--files", default=None, help="Optional comma-separated target files (bypasses git/snapshot diff)")
        sp.add_argument("--json", action="store_true", help="Emit JSON output")

    sp_snap = sub.add_parser("snapshot", help="Capture baseline snapshot under /tmp/ for non-git containers")
    sp_snap.add_argument("--workdir", default=".")
    sp_snap.add_argument("--docker-cid", default=None)
    sp_snap.add_argument("--snapshot-dir", default=DEFAULT_SNAPSHOT_DIR)
    sp_snap.add_argument("--json", action="store_true")

    sp_diff = sub.add_parser("diff", help="Show changed/added line numbers per file")
    _add_common(sp_diff)

    sp_cov = sub.add_parser("coverage", help="Layer A: Diff branch & line coverage highlighter")
    _add_common(sp_cov)
    sp_cov.add_argument("--test-cmd", default=None, help="Override test command")
    sp_cov.add_argument("--timeout", type=float, default=60.0, help="Test timeout in seconds")
    sp_cov.add_argument("--include-tests", action="store_true", help="Include test files in diff coverage report")

    sp_mut = sub.add_parser("mutate", help="Layer B: Diff-line boundary mutator")
    _add_common(sp_mut)
    sp_mut.add_argument("--test-cmd", default=None, help="Override test command")
    sp_mut.add_argument("--max-mutants", type=int, default=12, help="Max mutants to test (default: 12)")
    sp_mut.add_argument("--timeout", type=float, default=15.0, help="Per-mutant test timeout in seconds")

    sp_chk = sub.add_parser("check", help="Run Layer A (coverage) + Layer B (mutation) together")
    _add_common(sp_chk)
    sp_chk.add_argument("--test-cmd", default=None, help="Override test command")
    sp_chk.add_argument("--max-mutants", type=int, default=12, help="Max mutants to test (default: 12)")
    sp_chk.add_argument("--timeout", type=float, default=15.0, help="Per-mutant test timeout in seconds")

    sp_led = sub.add_parser("ledger", help="Layer C: Oracle Failure Ledger")
    led_sub = sp_led.add_subparsers(dest="ledger_cmd", required=True)

    sp_lrec = led_sub.add_parser("record", help="Record a dead-end attempt")
    sp_lrec.add_argument("--run-id", required=True, help="Ledger identifier (/tmp/swe_oracle_<id>.jsonl)")
    sp_lrec.add_argument("--files", default="", help="Comma-separated touched files")
    sp_lrec.add_argument("--approach", required=True, help="Short description of ruled-out approach")
    sp_lrec.add_argument("--failed-check", required=True, help="Check that failed")
    sp_lrec.add_argument("--counterexample", default="", help="Exact failing witness or surviving mutant")

    sp_lshow = led_sub.add_parser("show", help="Print <= 150-token rewind card")
    sp_lshow.add_argument("--run-id", required=True, help="Ledger identifier")
    sp_lshow.add_argument("--max-entries", type=int, default=5)
    sp_lshow.add_argument("--max-tokens", type=int, default=150)
    sp_lshow.add_argument("--json", action="store_true")

    sp_lclr = led_sub.add_parser("clear", help="Delete ledger file")
    sp_lclr.add_argument("--run-id", required=True)

    sp_pidx = sub.add_parser("plan-index", help="Layer 0: Fast Symbol/Constant Index + Dependency Graph + Requirement-Driven Context Mount + 2-Change Auto-Splitter")
    sp_pidx.add_argument("--workdir", default=".", help="Local repo directory")
    sp_pidx.add_argument("--docker-cid", default=None, help="Docker container ID (runs inside /app)")
    sp_pidx.add_argument("--max-files-single", type=int, default=3, help="Max core files before auto-splitting into 2 changes")
    sp_pidx.add_argument("--max-lines-single", type=int, default=450, help="Max core LOC before auto-splitting into 2 changes")
    sp_pidx.add_argument("--mount-budget", type=int, default=0, help="If >0, mount verbatim graph+requirement closure files up to N chars inside <<< KV_MOUNT >>> blocks")
    sp_pidx.add_argument("--prompt-file", default=None, help="Optional host file containing the task requirement prompt for relevance-seeded graph closure")
    sp_pidx.add_argument("--json", action="store_true")

    return p


def _plan_index_script() -> str:
    """Self-contained stdlib Python repo indexer + dependency graph + topological 2-change splitter (<50ms)."""
    return r'''
import json, os, re, shutil, subprocess, sys

root = sys.argv[1]
max_files_single = int(sys.argv[2])
max_lines_single = int(sys.argv[3])
mount_budget = int(sys.argv[4]) if len(sys.argv) > 4 else 0
req_text = sys.stdin.read() if not sys.stdin.isatty() else ""

CODE_EXTS = {".py", ".go", ".ts", ".tsx", ".js", ".jsx", ".rs", ".cc", ".cpp", ".c", ".h", ".hpp"}
DOC_EXTS = {".md", ".txt"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".pytest_cache", "dist", "build", "target", ".venv", "venv", "vendor", "input", "artifacts", "htmlcov", "_build", "site-packages"}

# Phase 0: Deterministic Live Container Test-Runner Ground-Truth Probe (makes rc=127 impossible!)
def _probe_cmd_ok(cmd_args, cwd=root, timeout=3):
    try:
        p = subprocess.run(cmd_args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        return p.returncode == 0
    except Exception:
        return False

verified_runners = []
has_makefile = os.path.isfile(os.path.join(root, "Makefile")) or os.path.isfile(os.path.join(root, "GNUmakefile"))
make_targets = []
if has_makefile and shutil.which("make"):
    mk_path = os.path.join(root, "Makefile") if os.path.isfile(os.path.join(root, "Makefile")) else os.path.join(root, "GNUmakefile")
    try:
        mk_txt = open(mk_path, errors="ignore").read()
        make_targets = sorted(set(re.findall(r"^([A-Za-z0-9_.-]+)\s*:", mk_txt, re.M)))[:20]
    except Exception:
        pass
    for tgt in ("test", "check", "repro", "unit"):
        if tgt in make_targets:
            verified_runners.append(f"make -C /app {tgt}")
if shutil.which("pytest") and _probe_cmd_ok(["pytest", "--version"]):
    verified_runners.append("pytest <test_file> -q")
if shutil.which("python3") and _probe_cmd_ok(["python3", "-m", "pytest", "--version"]):
    verified_runners.append("python3 -m pytest <test_file> -q")
if shutil.which("python") and _probe_cmd_ok(["python", "-m", "pytest", "--version"]):
    verified_runners.append("python -m pytest <test_file> -q")
if shutil.which("stestr") and _probe_cmd_ok(["stestr", "--version"]):
    verified_runners.append("stestr run <test_regex>")
if shutil.which("python3") and _probe_cmd_ok(["python3", "-m", "unittest", "--help"]):
    verified_runners.append("python3 -m unittest <test_module_or_path>")
if shutil.which("python") and _probe_cmd_ok(["python", "-m", "unittest", "--help"]):
    verified_runners.append("python -m unittest <test_module_or_path>")
if shutil.which("go") and os.path.isfile(os.path.join(root, "go.mod")):
    verified_runners.append("go test ./...")
if shutil.which("cargo") and os.path.isfile(os.path.join(root, "Cargo.toml")):
    verified_runners.append("cargo test")
if shutil.which("ctest") and os.path.isfile(os.path.join(root, "CMakeLists.txt")):
    verified_runners.append("ctest --output-on-failure")
if shutil.which("bun") and os.path.isfile(os.path.join(root, "package.json")):
    verified_runners.append("bun test")
if shutil.which("npm") and os.path.isfile(os.path.join(root, "package.json")):
    verified_runners.append("npm test")
if shutil.which("python3"):
    verified_runners.append("python3 <script.py>")
elif shutil.which("python"):
    verified_runners.append("python <script.py>")
# Deduplicate preserving order
verified_runners = list(dict.fromkeys(verified_runners))

SYM_RE = re.compile(
    r"^\s*(?:export\s+)?(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?"
    r"(?:def|class|func|type|struct|enum|interface|fn)\s+"
    r"(?:\([^)]*\)\s+)?([A-Za-z_][A-Za-z0-9_]*)"
)
CONST_RE = re.compile(
    r"^\s*(?:export\s+)?(?:pub\s+)?(?:const|constexpr|static\s+const)?\s*"
    r"([A-Z][A-Za-z0-9_]{2,}|k[A-Z][A-Za-z0-9_]{2,})\s*(?::[^=]+)?=\s*([^;\n]{1,60})"
)
GO_CONST_LINE = re.compile(r"^\s*([A-Z][A-Za-z0-9_]{1,})\s*(?:[A-Za-z0-9_\[\]\*]+)?\s*=\s*([^\n/]{1,60})")
IMP_PY = re.compile(r"^\s*(?:from\s+([A-Za-z0-9_.]+)\s+import|import\s+([A-Za-z0-9_.]+))")
IMP_JS = re.compile(r"""(?:from|require\()\s*['"]([^'"]+)['"]""")
IMP_CPP = re.compile(r'^\s*#include\s+"([^"]+)"')
IMP_GO = re.compile(r'^\s*(?:[A-Za-z_]\w*\s+)?"([^"]+)"')

docs = []
files_info = {}
symbol_defs = {}  # sym -> set(rel)

# Fast file discovery: `git ls-files` (<40ms even on 5,000-file repos!) with pruned os.walk fallback.
all_rels = []
try:
    gl = subprocess.run(["git", "-c", "safe.directory=*", "ls-files"], cwd=root, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=4)
    if gl.returncode == 0 and gl.stdout.strip():
        for rel in gl.stdout.splitlines():
            rel = rel.strip()
            if not rel:
                continue
            parts = rel.split("/")
            if any(pt in SKIP_DIRS or pt.startswith(".") for pt in parts[:-1]):
                continue
            if os.path.isfile(os.path.join(root, rel)):
                all_rels.append(rel)
except Exception:
    pass
if not all_rels:
    for r, ds, fs in os.walk(root):
        ds[:] = sorted(d for d in ds if d not in SKIP_DIRS and not d.startswith("."))
        for fn in sorted(fs):
            p = os.path.join(r, fn)
            all_rels.append(os.path.relpath(p, root))

# On huge repos (>260 code files), pre-rank paths against req_text so scan finishes in <1.5s!
req_low_fast = req_text.lower()
req_toks_fast = set(re.findall(r"[a-z_][a-z0-9_]{3,}", req_low_fast))
code_rels = [rel for rel in all_rels if os.path.splitext(rel)[1].lower() in CODE_EXTS]
doc_rels = [rel for rel in all_rels if os.path.splitext(rel)[1].lower() in DOC_EXTS]

if len(code_rels) > 260:
    def _path_prio(rel):
        rl = rel.lower()
        bn = os.path.basename(rl)
        stem = os.path.splitext(bn)[0]
        sc = 0
        if rl in req_low_fast or bn in req_low_fast:
            sc += 40
        elif len(stem) >= 4 and stem in req_low_fast:
            sc += 18
        for tk in list(req_toks_fast)[:80]:
            if tk in rl:
                sc += 5
        is_t = ("test" in rl) or rl.startswith("tests/") or bn.endswith("_test.go")
        return (-sc, 1 if is_t else 0, len(rl), rl)
    code_rels = sorted(code_rels, key=_path_prio)[:260]

for rel in doc_rels[:80]:
    fn = os.path.basename(rel)
    p = os.path.join(root, rel)
    try:
        if os.path.getsize(p) <= 32768 and (
            fn.lower() in ("design.md", "crash_report.txt", "readme.md", "spec.md", "architecture.md", "notes.md")
            or any(k in fn.lower() for k in ("compat", "design", "spec", "report", "crash", "bug", "arch"))
        ):
            txt_d = open(p, errors="ignore").read()
            docs.append({"file": rel, "lines": len(txt_d.splitlines()), "text": txt_d})
    except Exception:
        pass

for rel in code_rels:
    p = os.path.join(root, rel)
    fn = os.path.basename(rel)
    ext = os.path.splitext(fn)[1].lower()
    if True:
        try:
            text = open(p, errors="ignore").read()
        except Exception:
            continue
        lines = text.splitlines()
        is_test = ("test" in rel.lower()) or rel.lower().startswith("tests/") or fn.lower().endswith("_test.go")
        syms = []
        consts = []
        raw_imps = []
        in_go_const = False
        for i, ln in enumerate(lines, 1):
            s = ln.strip()
            if ext == ".go":
                if s.startswith("const ("):
                    in_go_const = True
                    continue
                if in_go_const:
                    if s.startswith(")"):
                        in_go_const = False
                        continue
                    mc = GO_CONST_LINE.match(ln)
                    if mc and len(consts) < 8:
                        consts.append(f"{mc.group(1)}={mc.group(2).strip()}:{i}")
            m = SYM_RE.match(ln)
            if m:
                nm = m.group(1)
                if len(syms) < 12:
                    syms.append(f"{nm}:{i}")
                if not is_test and len(nm) >= 3:
                    symbol_defs.setdefault(nm, set()).add(rel)
            mc = CONST_RE.match(ln)
            if mc and len(consts) < 8 and not s.startswith(("if ", "for ", "while ", "return ")):
                val = mc.group(2).strip()
                if not val.startswith(("function", "class", "{")):
                    consts.append(f"{mc.group(1)}={val}:{i}")
            if ext == ".py":
                mi = IMP_PY.match(ln)
                if mi:
                    raw_imps.append(mi.group(1) or mi.group(2))
            elif ext in (".ts", ".tsx", ".js", ".jsx"):
                for mi in IMP_JS.findall(ln):
                    raw_imps.append(mi)
            elif ext in (".cc", ".cpp", ".c", ".h", ".hpp"):
                mi = IMP_CPP.match(ln)
                if mi:
                    raw_imps.append(mi.group(1))
            elif ext == ".go":
                mi = IMP_GO.match(ln)
                if mi:
                    raw_imps.append(mi.group(1))
        files_info[rel] = {
            "file": rel,
            "lines": len(lines),
            "is_test": is_test,
            "symbols": syms,
            "constants": consts,
            "raw_imports": raw_imps,
            "text_sample": text[:16000],
        }

core_files = sorted(f for f, info in files_info.items() if not info["is_test"])
test_files = sorted(f for f, info in files_info.items() if info["is_test"])

# Build directed dependency graph between core files (imports + cross-file symbol references)
deps = {f: set() for f in core_files}
rev_deps = {f: set() for f in core_files}
stem_map = {}
for f in core_files:
    stem = os.path.splitext(os.path.basename(f))[0]
    stem_map.setdefault(stem, []).append(f)

# O(N) symbol lookup table (avoids O(N*M) regex explosion on 5,000-file repos like IPython!)
uniq_sym_defs = {sym: defs for sym, defs in symbol_defs.items() if len(defs) <= 3}
uniq_sym_keys = set(uniq_sym_defs.keys())
IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")

for f in core_files:
    info = files_info[f]
    # 1. Explicit import/include edges (O(1) stem lookup)
    for imp in info["raw_imports"]:
        tok = imp.replace("\\", "/").split("/")[-1].split(".")[-1]
        for cand in stem_map.get(tok, ()):
            if cand != f:
                deps[f].add(cand)
                rev_deps[cand].add(f)
    # 2. O(N) cross-file exported symbol references
    txt = info["text_sample"]
    for sym in (set(IDENT_RE.findall(txt)) & uniq_sym_keys):
        defs = uniq_sym_defs[sym]
        if f in defs:
            continue
        for target in defs:
            if target in deps and target != f:
                deps[f].add(target)
                rev_deps[target].add(f)

# Topological ordering: foundational leaves (fewest outgoing deps, most callers) first!
ordered = sorted(core_files, key=lambda f: (len(deps[f]), -len(rev_deps[f]), files_info[f]["lines"], f))
total_core_lines = sum(files_info[f]["lines"] for f in core_files)
needs_split = (len(core_files) > max_files_single) or (total_core_lines > max_lines_single)

changes = []
if not core_files:
    changes = []
elif not needs_split:
    changes = [{"change": 1, "label": "Single Atomic Change (all connected core files)", "files": ordered}]
else:
    # Split cleanly at ~50% cumulative LOC keeping leaves in Change 1 and callers/integration in Change 2
    half_loc = total_core_lines / 2.0
    c1, c2 = [], []
    acc = 0
    for f in ordered:
        if not c1 or (acc < half_loc and len(c1) < max(2, len(ordered) - 1)):
            c1.append(f)
            acc += files_info[f]["lines"]
        else:
            c2.append(f)
    if not c2 and len(c1) > 1:
        c2.append(c1.pop())
    changes = [
        {"change": 1, "label": "Change 1 — Core / Leaf Modules (edit, unit-test, checkpoint commit)", "files": c1},
        {"change": 2, "label": "Change 2 — Callers / Integration Layer (wire into Change 1, full test + Sheriff)", "files": c2},
    ]

# Format compact, LLM-ready report (<= 500 tokens!)
out_lines = []
out_lines.append(f"[ORACLE PLAN-INDEX & IMPACT GRAPH — {len(core_files)} core files ({total_core_lines}L), {len(test_files)} test files]")
if docs:
    out_lines.append("DOCS: " + ", ".join(f"{d['file']} ({d['lines']}L)" for d in docs))
all_consts = []
for f in ordered:
    for c in files_info[f]["constants"][:4]:
        all_consts.append(f"{f}:{c}")
if all_consts:
    out_lines.append("CANONICAL CONSTANTS (reuse verbatim!): " + " | ".join(all_consts[:12]))
out_lines.append("DEPENDENCY GRAPH (file -> depends_on | used_by):")
for f in ordered[:18]:
    d_list = sorted(deps[f])[:4]
    r_list = sorted(rev_deps[f])[:4]
    syms_s = ", ".join(files_info[f]["symbols"][:6])
    edge_s = f"deps=[{','.join(d_list)}] callers=[{','.join(r_list)}]" if (d_list or r_list) else "leaf/standalone"
    out_lines.append(f"  - {f} ({files_info[f]['lines']}L) {edge_s}" + (f" | syms: {syms_s}" if syms_s else ""))
if len(ordered) > 18:
    out_lines.append(f"  ... (+{len(ordered)-18} more core files)")
out_lines.append(f"SPLIT DECISION (threshold: <={max_files_single} files & <={max_lines_single}L): {'SPLIT INTO 2 ATOMIC CHANGES' if needs_split else '1 ATOMIC CHANGE'}")
for ch in changes:
    out_lines.append(f"  * {ch['label']}: {', '.join(ch['files'])}")

# Deterministic <20ms Interacting-FSM / Shared-State Guard & House-Convention Extractor
fsm_pat = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*(?:state|status|phase|mode|frontier|watermark|epoch|lsn|seq|sequence|budget|limit|quota|cap|slot|slots|permit|lease|tombstone|retract|fired|closed|opened|flush|compact|evict|idle|active|depth|buffer|queue|cursor|offset))\b",
    re.I,
)
fsm_files: dict[str, set[str]] = {}
for f in core_files:
    txt = files_info[f]["text_sample"]
    for m in fsm_pat.finditer(txt):
        tok = m.group(1)
        if len(tok) < 4 or tok.lower() in {"state", "status", "mode", "limit", "active", "closed", "buffer", "queue", "offset"}:
            continue
        fsm_files.setdefault(tok, set()).add(f)
shared_fsms = sorted(
    [(tok, sorted(fs)) for tok, fs in fsm_files.items() if len(fs) >= 2],
    key=lambda x: (-len(x[1]), x[0]),
)[:8]
if shared_fsms:
    out_lines.append("INTERACTING FSMs & TARGETED COUNCIL LENSES (verify cross-file transitions & 2-constraint invariants!):")
    for tok, fs in shared_fsms:
        tl = tok.lower()
        lenses = []
        if any(k in tl for k in ("state", "status", "phase", "mode", "fired", "retract", "closed", "opened", "idle", "active")):
            lenses.append("Khourshid/Lamport: explicit FSM + liveness")
        if any(k in tl for k in ("frontier", "budget", "limit", "quota", "cap", "compact", "evict", "flush", "tombstone")):
            lenses.append("Kleppmann/CALM: storage budget + non-monotonic floor")
        if any(k in tl for k in ("slot", "permit", "lease", "queue", "depth", "buffer")):
            lenses.append("Brooker/Nygard: bounded queue + no leaked permits")
        if any(k in tl for k in ("epoch", "lsn", "seq", "watermark", "offset", "cursor")):
            lenses.append("Jepsen/TigerBeetle: replay order + monotonic barrier")
        if not lenses:
            lenses.append("Wlaschin/Ousterhout: narrow invariant boundary")
        out_lines.append(f"  - `{tok}` [{', '.join(fs[:5])}] => {' | '.join(lenses[:2])}")

conv_hints = []
if sum(1 for f in core_files if re.search(r"\b(clock|monotonic|now_fn|time_source)\b", files_info[f]["text_sample"], re.I)) >= 2:
    conv_hints.append("Injected clock/time source used across sibling files (avoid raw wall-clock calls)")
if sum(1 for f in core_files if re.search(r"\b(Err[A-Z]\w+|ErrorCode|StatusOr|Outcome|Result<)\b", files_info[f]["text_sample"])) >= 2:
    conv_hints.append("Explicit Result/ErrorCode sentinel returns used across sibling files (avoid unexpected throws/panics)")
if sum(1 for f in core_files if re.search(r"\b(deepcopy|clone\(|CopyOnWrite|copy_on_write|frozen=True)\b", files_info[f]["text_sample"])) >= 2:
    conv_hints.append("Defensive copy/immutability convention used across sibling files (do not mutate caller inputs in place)")
const_mods = [f for f in core_files if len(rev_deps.get(f, ())) >= 2 and len(files_info[f]["constants"]) >= 2]
if const_mods:
    conv_hints.append(f"Shared canonical constants module(s): {', '.join(const_mods[:3])} (import verbatim, avoid magic literals)")
if conv_hints:
    out_lines.append("HOUSE CONVENTIONS DETECTED (follow strictly across all edits!):")
    for h in conv_hints[:4]:
        out_lines.append(f"  - {h}")

# Deterministic <10ms Memory-Safety (C/C++ alloc/FD) & Unsafe-Rust Surface Flagging
mem_flags = []
c_alloc_pat = re.compile(r"\b(malloc|calloc|realloc|free|fopen|fdopen|mmap)\s*\(")
realloc_clobber_pat = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:\([^)]*\)\s*)?realloc\s*\(\s*\1\b")
rs_unsafe_pat = re.compile(r"\b(unsafe\s*\{|unsafe\s+fn\b|from_raw_parts(?:_mut)?\b|transmute\b|set_len\s*\(|get_unchecked(?:_mut)?\b|Box::(?:into_raw|from_raw)|copy_nonoverlapping\b)")
js_hazard_pat = re.compile(r"(\.forEach\s*\(\s*async\b|\buseEffect\s*\(|path\.join\s*\(|\bdangerouslySetInnerHTML\b|\b(?:exec|execSync|eval)\s*\(|(?:secret|token|signature|hmac)\s*===?)")
for f in core_files:
    ext = os.path.splitext(f)[1].lower()
    txt = files_info[f]["text_sample"]
    if ext in (".c", ".h", ".cc", ".cpp", ".hpp"):
        if realloc_clobber_pat.search(txt):
            mem_flags.append(f"{f}: POTENTIAL `p = realloc(p, ...)` NULL-clobber leak — verify temp pointer!")
        elif c_alloc_pat.search(txt):
            ops = sorted({m.group(1) for m in c_alloc_pat.finditer(txt)})[:4]
            mem_flags.append(f"{f}: manual C/C++ memory/FD ops [{', '.join(ops)}] — audit error-path cleanup, UAF, double-free & alloc-size overflow")
    elif ext == ".rs":
        hits = sorted({m.group(1).strip().rstrip("(") for m in rs_unsafe_pat.finditer(txt)})[:4]
        if hits:
            mem_flags.append(f"{f}: `unsafe` Rust surface [{', '.join(hits)}] — audit aliasing, uninit reads, provenance, alignment & panic-unwind safety")
    elif ext in (".js", ".jsx", ".ts", ".tsx", ".mjs"):
        hits = sorted({m.group(1).strip().rstrip("(") for m in js_hazard_pat.finditer(txt)})[:4]
        if hits:
            mem_flags.append(f"{f}: JS/React/Node hazard [{', '.join(hits)}] — audit effect cleanup/StrictMode races, async error swallowing, path traversal & constant-time auth")
if mem_flags:
    out_lines.append("MEMORY-SAFETY & UNSAFE SURFACES (audit ownership, error paths & UB strictly!):")
    for mf in mem_flags[:8]:
        out_lines.append(f"  - {mf}")

# Phase 0 Ground-Truth Test-Runner & Environment Contract (makes rc=127 impossible!)
out_lines.append("=== VERIFIED ENVIRONMENT & TEST RUNNERS (USE ONLY THESE COMMANDS!) ===")
out_lines.append("VERIFIED_TEST_RUNNERS: " + (" | ".join(verified_runners) if verified_runners else "python3 -m unittest"))
if has_makefile:
    out_lines.append("MAKEFILE_TARGETS: " + (", ".join(make_targets[:12]) if make_targets else "(present)"))
else:
    out_lines.append("MAKEFILE_TARGETS: NONE (DO NOT call `make` — no Makefile in /app!)")
if test_files:
    out_lines.append("EXISTING_TEST_FILES: " + ", ".join(test_files[:12]))

# Deterministic <5ms Spec-Surface Parity Extractor (literal routes, CLI flags, backticked public APIs from spec)
if req_text.strip():
    all_src_blob = "\n".join(files_info[f]["text_sample"] for f in core_files)
    raw_routes = re.findall(r"(?:(?<=[\s`'\"(])/(?:api|v[0-9]|status|health|metrics|admin|graphql|ws)[A-Za-z0-9_./-]*)", req_text)
    spec_routes = sorted(set(
        r.rstrip(".:,;/") for r in raw_routes
        if len(r.rstrip(".:,;/")) >= 6 and "<" not in r and "{" not in r and not r.rstrip(".").endswith("/:")
    ))
    spec_flags = sorted(set(re.findall(r"(?<=[\s`'\"(])--[a-z][a-z0-9-]{2,}", req_text)))
    spec_syms = sorted(set(
        m for m in re.findall(r"`([A-Za-z_][A-Za-z0-9_.-]{3,48})`", req_text)
        if not m.startswith(("-", "/", ".")) and m.lower() not in {"true", "false", "none", "null", "json", "yaml", "html", "http", "https", "utf-8", "bash", "python", "python3", "pytest", "git"}
        and ("_" in m or any(c.isupper() for c in m[1:]) or "." in m)
    ))
    missing_surfaces = []
    present_surfaces = []
    for item in (spec_routes[:10] + spec_flags[:8] + spec_syms[:12]):
        if item in all_src_blob:
            present_surfaces.append(item)
        else:
            missing_surfaces.append(item)
    if missing_surfaces or spec_routes:
        out_lines.append("SPEC-SURFACE PARITY CHECKLIST (EVERY literal route/flag/API named in spec MUST be wired & tested before finishing!):")
        if missing_surfaces:
            out_lines.append("  - NOT YET IN REPO (must implement & wire): " + ", ".join(missing_surfaces[:16]))
        if present_surfaces:
            out_lines.append("  - EXISTING SURFACES REFERENCED: " + ", ".join(present_surfaces[:10]))

out_lines.append("RULE: Audit ALL connected files in the graph (including unmodified callers/leaves) before finishing; do NOT re-read files already mounted below.")

mounted_files = []
unmounted_files = []
mounted_blocks = []
if mount_budget > 0:
    # Requirement + File Scan -> Relevance-Seeded 2-Hop Graph Closure -> Verbatim <<< KV_MOUNT >>>!
    req_low = req_text.lower()
    req_toks = set(
        t for t in re.findall(r"[a-z_][a-z0-9_]{2,}", req_low)
        if t not in {"the", "and", "for", "with", "that", "this", "from", "into", "when", "should", "must", "not", "all", "are", "file", "files", "code", "test", "tests", "run", "make", "return", "true", "false", "none", "null", "void", "const", "func", "def", "class"}
    )
    scores = {}
    for f in core_files:
        info = files_info[f]
        sc = 0
        bn = os.path.basename(f).lower()
        stem = os.path.splitext(bn)[0]
        if f.lower() in req_low or bn in req_low:
            sc += 30
        elif len(stem) >= 4 and stem in req_low:
            sc += 12
        for sym in info["symbols"]:
            if sym.lower() in req_toks:
                sc += 4
        if req_toks:
            txt_low = info["text_sample"].lower()
            hits = sum(1 for t in list(req_toks)[:60] if t in txt_low)
            sc += min(hits, 10)
        sc += min(len(deps[f]) + len(rev_deps[f]), 6)
        scores[f] = sc

    # Seed closure: if small/medium repo (<= 14 core files), include ALL core files; otherwise top scored seeds + 2-hop graph closure!
    if len(core_files) <= 14:
        closure = set(core_files)
    else:
        ranked = sorted(core_files, key=lambda f: (-scores[f], len(deps[f]), files_info[f]["lines"], f))
        seeds = [f for f in ranked[:6] if scores[f] > 0] or ranked[:4]
        closure = set(seeds)
        frontier = set(seeds)
        for _hop in range(2):
            nxt = set()
            for f in frontier:
                nxt.update(deps.get(f, ()))
                nxt.update(rev_deps.get(f, ()))
            closure.update(nxt)
            frontier = nxt

    # Prioritize: 1) Spec docs (crash_report, DESIGN, compat, README), 2) Graph-closure core files sorted by relevance + topo order
    mount_used = 0
    doc_prio = sorted(docs, key=lambda d: (0 if d["file"].lower() != "readme.md" else 1, d["lines"], d["file"]))
    for d in doc_prio:
        txt = d.get("text", "").strip()
        if not txt:
            continue
        if len(txt) > 5000:
            txt = txt[:4000] + "\n... (truncated)"
        numbered = "\n".join(f"{i+1:>4}: {ln}" for i, ln in enumerate(txt.splitlines()))
        blk = f"<<< KV_MOUNT /app/{d['file']} >>>\n{numbered}\n<<< END_KV_MOUNT /app/{d['file']} >>>"
        if mount_used + len(blk) <= mount_budget:
            mounted_blocks.append(blk)
            mounted_files.append(d["file"])
            mount_used += len(blk)

    closure_ordered = sorted(
        closure,
        key=lambda f: (-scores.get(f, 0), len(deps[f]), -len(rev_deps[f]), files_info[f]["lines"], f),
    )
    for f in closure_ordered:
        p_full = os.path.join(root, f)
        try:
            txt = open(p_full, errors="ignore").read()
        except Exception:
            continue
        rem = mount_budget - mount_used
        # Uncapped per-file limit when high-memory budget is active (no 9K truncation guillotine!)
        max_f_chars = min(64000, max(24000, mount_budget // 3)) if mount_budget >= 32000 else 14000
        if len(mounted_blocks) < 2 and rem >= 2400 and len(txt) + 400 > rem:
            max_f_chars = max(2000, rem - 500)
        if len(txt) > max_f_chars:
            h_len = int(max_f_chars * 0.72)
            t_len = max(400, max_f_chars - h_len - 120)
            txt = txt[:h_len] + "\n... (truncated — call missing_info if you need omitted lines)\n" + txt[-t_len:]
        numbered = "\n".join(f"{i+1:>4}: {ln}" for i, ln in enumerate(txt.splitlines()))
        blk = f"<<< KV_MOUNT /app/{f} >>>\n{numbered}\n<<< END_KV_MOUNT /app/{f} >>>"
        if mount_used + len(blk) <= mount_budget:
            mounted_blocks.append(blk)
            mounted_files.append(f)
            mount_used += len(blk)
        else:
            unmounted_files.append(f)
    # In High-Memory Plan mode (mount_budget >= 40000), also mount 1-2 highest-relevance existing sibling test files verbatim!
    if mount_budget >= 40000 and test_files:
        scored_tests = sorted(
            test_files,
            key=lambda tf: (
                -sum(1 for t in list(req_toks)[:40] if t in tf.lower() or t in files_info[tf]["text_sample"].lower()),
                files_info[tf]["lines"],
                tf,
            ),
        )
        for tf in scored_tests[:2]:
            p_full = os.path.join(root, tf)
            try:
                txt = open(p_full, errors="ignore").read()[:14000]
            except Exception:
                continue
            numbered = "\n".join(f"{i+1:>4}: {ln}" for i, ln in enumerate(txt.splitlines()))
            blk = f"<<< KV_MOUNT /app/{tf} >>>\n{numbered}\n<<< END_KV_MOUNT /app/{tf} >>>"
            if mount_used + len(blk) <= mount_budget:
                mounted_blocks.append(blk)
                mounted_files.append(tf)
                mount_used += len(blk)
    for f in core_files:
        if f not in closure and f not in mounted_files:
            unmounted_files.append(f)

    if mounted_blocks:
        out_lines.append(
            f"[ORACLE AUTO-MOUNTED CONTEXT — {len(mounted_files)} files ({mount_used} chars) ALREADY LOADED VERBATIM BELOW; DO NOT re-read these unmodified files!]"
        )
        if unmounted_files:
            out_lines.append("UNMOUNTED CORE FILES (flag missing_info if you need any of these): " + ", ".join(unmounted_files[:24]))
        out_lines.append("\n".join(mounted_blocks))

docs_clean = [{"file": d["file"], "lines": d["lines"]} for d in docs]
print(json.dumps({
    "n_core_files": len(core_files),
    "total_core_lines": total_core_lines,
    "n_test_files": len(test_files),
    "verified_runners": verified_runners,
    "has_makefile": has_makefile,
    "make_targets": make_targets,
    "example_test_files": test_files[:12],
    "docs": docs_clean,
    "needs_split": needs_split,
    "changes": changes,
    "deps": {k: sorted(v) for k, v in deps.items()},
    "rev_deps": {k: sorted(v) for k, v in rev_deps.items()},
    "mounted_files": mounted_files,
    "unmounted_files": unmounted_files,
    "report": "\n".join(out_lines),
}, indent=2))
'''


def run_plan_index(
    workdir: str = ".",
    *,
    docker_cid: str | None = None,
    max_files_single: int = 3,
    max_lines_single: int = 450,
    mount_budget: int = 0,
    prompt_text: str = "",
) -> dict[str, Any]:
    """Layer 0: Fast (<60ms) Symbol/Constant Index + Directed Dependency Graph + Requirement-Driven Context Mount + 2-Change Auto-Splitter."""
    script = _plan_index_script()
    target = "/app" if docker_cid else str(Path(workdir).resolve())
    cmd = (
        ["docker", "exec", "-i", docker_cid, "python3", "-c", script, target, str(max_files_single), str(max_lines_single), str(mount_budget)]
        if docker_cid
        else [sys.executable, "-c", script, target, str(max_files_single), str(max_lines_single), str(mount_budget)]
    )
    proc = subprocess.run(cmd, input=prompt_text, capture_output=True, text=True, timeout=15)
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"ok": False, "error": proc.stderr.strip(), "report": ""}
    data = json.loads(proc.stdout)
    data["ok"] = True
    return data


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.validate_oracle:
        return run_validate_oracle(run_docker_go=not args.no_docker)

    if not args.cmd:
        parser.print_help()
        return 0

    if args.cmd == "plan-index":
        ptxt = ""
        if args.prompt_file and Path(args.prompt_file).exists():
            ptxt = Path(args.prompt_file).read_text(errors="ignore")
        res = run_plan_index(
            args.workdir,
            docker_cid=args.docker_cid,
            max_files_single=args.max_files_single,
            max_lines_single=args.max_lines_single,
            mount_budget=args.mount_budget,
            prompt_text=ptxt,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(res.get("report", ""))
        return 0 if res.get("ok") else 1

    if args.cmd == "snapshot":
        res = create_snapshot(
            args.workdir, docker_cid=args.docker_cid, snapshot_dir=args.snapshot_dir
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"[SNAPSHOT] dir={res['snapshot_dir']} files={res['files_copied']} ok={res['ok']}")
        return 0 if res["ok"] else 1

    explicit_files = (
        [f.strip() for f in args.files.split(",") if f.strip()]
        if getattr(args, "files", None)
        else None
    )

    if args.cmd == "diff":
        diff_map = get_diff_changed_lines(
            args.workdir,
            docker_cid=args.docker_cid,
            base_ref=args.base_ref,
            snapshot_dir=args.snapshot_dir,
            files=explicit_files,
        )
        serial = {k: sorted(v) for k, v in sorted(diff_map.items())}
        if args.json:
            print(json.dumps(serial, indent=2))
        else:
            for k, lns in serial.items():
                print(f"{k}: {lns}")
        return 0

    if args.cmd == "coverage":
        res = run_diff_coverage(
            args.workdir,
            docker_cid=args.docker_cid,
            test_cmd=args.test_cmd,
            base_ref=args.base_ref,
            timeout_s=args.timeout,
            include_test_files=args.include_tests,
            snapshot_dir=args.snapshot_dir,
            files=explicit_files,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(res["highlight_report"])
        return 0 if res["tests_passed"] else 1

    if args.cmd == "mutate":
        res = run_diff_mutation(
            args.workdir,
            docker_cid=args.docker_cid,
            test_cmd=args.test_cmd,
            max_mutants=args.max_mutants,
            timeout_s=args.timeout,
            base_ref=args.base_ref,
            snapshot_dir=args.snapshot_dir,
            files=explicit_files,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(res["mutation_report"])
        return 0 if (res["baseline_passed"] and len(res["survived"]) == 0) else 1

    if args.cmd == "check":
        cov = run_diff_coverage(
            args.workdir,
            docker_cid=args.docker_cid,
            test_cmd=args.test_cmd,
            base_ref=args.base_ref,
            timeout_s=max(args.timeout * 2, 30.0),
            snapshot_dir=args.snapshot_dir,
            files=explicit_files,
        )
        if cov.get("no_tests_collected"):
            mut = {
                "baseline_passed": True,
                "mutants_tested": 0,
                "killed": [],
                "survived": [],
                "mutation_report": "[DIFF MUTATION] skipped (NO_TESTS: no repo test suite collected — use standalone adversarial probe)",
            }
            if args.json:
                print(json.dumps({"coverage": cov, "mutation": mut}, indent=2))
            else:
                print(cov["highlight_report"])
                print()
                print(mut["mutation_report"])
            return 0
        uncov_skip: dict[str, set[int]] = {}
        for item in cov["uncovered_diff_lines"]:
            uncov_skip.setdefault(item["file"], set()).add(item["line"])
        mut = run_diff_mutation(
            args.workdir,
            docker_cid=args.docker_cid,
            test_cmd=args.test_cmd,
            max_mutants=args.max_mutants,
            timeout_s=args.timeout,
            base_ref=args.base_ref,
            check_baseline=not cov["tests_passed"],
            snapshot_dir=args.snapshot_dir,
            files=explicit_files,
            skip_lines=uncov_skip,
        )
        if args.json:
            print(json.dumps({"coverage": cov, "mutation": mut}, indent=2))
        else:
            print(cov["highlight_report"])
            print()
            print(mut["mutation_report"])
        ok = cov["tests_passed"] and len(cov["uncovered_diff_lines"]) == 0 and len(mut["survived"]) == 0
        return 0 if ok else 1

    if args.cmd == "ledger":
        ledger = OracleLedger(run_id=args.run_id)
        if args.ledger_cmd == "record":
            files = [f.strip() for f in args.files.split(",") if f.strip()]
            entry = ledger.record(
                files=files,
                approach=args.approach,
                failed_check=args.failed_check,
                counterexample=args.counterexample,
            )
            print(json.dumps(entry))
            return 0
        if args.ledger_cmd == "show":
            if args.json:
                print(json.dumps(ledger.entries(), indent=2))
            else:
                print(ledger.format_rewind_card(max_entries=args.max_entries, max_tokens=args.max_tokens))
            return 0
        if args.ledger_cmd == "clear":
            ledger.clear()
            return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
