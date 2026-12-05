#!/usr/bin/env python3
"""Unified 4-Tier Adaptive Meta-Sheriff Runtime + Tinker SFT/RL Trace Logger.

Implements 4 resource-scaled configurations chosen dynamically by the Meta-Sheriff
so easy tasks never over-allocate and math keeps its single `dyn_x` VarLoop thread:

  T0 (`chat_direct`)             — Single fast turn (standing/memory adapter, 0 spawns, <1s)
  T1 (`math_single_plus_review`) — Single `dyn_x` VarLoop thread (`varloop_round4c_s012.ilora`
                                   + `wb_check`/`wb_bench`) + optional cold Sheriff check ONLY on low confidence
  T2 (`swe_builder_oracle`)      — Calm Builder (<=20 tools) + Mechanical Oracle v2 (`swe_oracle.py`)
                                   + 1 Cold Sheriff sign-off (fresh KV -> <=150-tok `[SHERIFF LEDGER]`)
  T3 (`swe_full_sheriff_swarm`)  — Meta-Sheriff selects oracle lenses -> Calm Builder Phase 1 (<=22 tools)
                                   -> Mechanical Oracle v2 + Cold Sheriff Red-Team Review (fresh KV,
                                   collapsed to <=150-tok `[SHERIFF LEDGER]`) -> Calm Builder Phase 2
                                   (<=12 tools) -> Final Cold Sheriff Sign-Off

Every checkpoint collapses the Sheriff's own KV context down to the compact `[SHERIFF LEDGER]`
(discarding raw file dumps and build logs) so each review is cold, fast (~2-4K tok), and free
of sunk-cost bias.

Works over BOTH:
  - Standing `:8787` `ikv-daemon` (`/v1/chat/completions` with `<0.1 ms` `AdapterPool` swaps) for T0/Sheriff turns
  - Native Rust `inkling varloop-bench` (Docker SWE / VarLoop Math) for T1/T2/T3 execution
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop")
INKLING_BIN = REPO_ROOT / "target/release/inkling"
SWE_ORACLE_PY = REPO_ROOT / "tools/varloop/swe_oracle.py"
DEFAULT_MODEL = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf"
DEFAULT_DSPARK = "/Users/tima/erisinky/models/varloop-mtp.safetensors"
DEFAULT_MATH_LORA = "/Users/tima/erisinky/experiments/erisinky-turbo-varloop/runs/varloop_round4c/varloop_round4c_s012.ilora"
IKV_DAEMON_URL = "http://127.0.0.1:8787/v1/chat/completions"

# Engine policies per tier (ZERO regression on T1 math/single-file!)
TIER_POLICIES: dict[str, dict[str, Any]] = {
    "T0": {
        "name": "chat_direct",
        "policy": "2L+ws5p+dspark+loopcd:0.25+dyn_think+fast_emit",
        "effort": "0.10",
        "max_tools": 0,
        "sheriff_rounds": 0,
        "oracle_enabled": False,
        "adapter_alias": "code",
    },
    "T1": {
        "name": "math_single_plus_review",
        "policy": "4L+ws5p+dspark+loopcd:0.25+dyn_think+tool+l17_ctrl+fast_emit+sample_check",
        "effort": "0.60",
        "max_tools": 24,
        "sheriff_rounds": 1,  # Only invoked if sample_check / confidence flags uncertainty
        "oracle_enabled": False,
        "adapter_alias": "math",
    },
    "T2": {
        "name": "swe_builder_oracle",
        "policy": "3L+ws5p+dspark+loopcd:0.25+tool+swe_pi+swe_oracle+swe_dyn_cap",
        "effort": "0.40",
        "max_tools": 22,
        "fix_tools": 10,
        "sheriff_rounds": 1,
        "oracle_enabled": True,
        "adapter_alias": "swe_builder",
    },
    "T3": {
        "name": "swe_full_sheriff_swarm",
        "policy": "3L+ws5p+dspark+loopcd:0.25+tool+swe_pi+swe_oracle+swe_dyn_cap",
        "effort": "0.50",
        "max_tools": 25,
        "fix_tools": 12,
        "sheriff_rounds": 2,
        "oracle_enabled": True,
        "adapter_alias": "swe_builder",
    },
}


@dataclass
class SheriffRoute:
    tier: str  # T0, T1, T2, T3
    config_name: str
    oracle_lenses: list[str] = field(default_factory=list)
    reason: str = ""
    latency_ms: float = 0.0
    raw_output: str = ""


@dataclass
class SheriffLedger:
    status: str  # "GREEN" or "RED"
    round_idx: int
    findings: list[str] = field(default_factory=list)
    checked_summary: str = ""
    raw_text: str = ""
    latency_ms: float = 0.0

    def to_compact_card(self, max_chars: int = 900) -> str:
        lines = [f"[SHERIFF LEDGER — Round {self.round_idx} | STATUS: {self.status}]"]
        if self.checked_summary:
            lines.append(f"Checked: {self.checked_summary[:220]}")
        for idx, f in enumerate(self.findings[:5], 1):
            lines.append(f"{idx}. [RED] {f.strip()[:200]}")
        if not self.findings and self.status == "GREEN":
            lines.append("SIGN-OFF: GREEN — all spec clauses and invariants verified.")
        text = "\n".join(lines)
        return text[:max_chars]


# ---------------- Prompts (Compact, Anti-Anxiety, Zero Ceremony) ----------------

ROUTER_SYSTEM_PROMPT = (
    "You are the Meta-Sheriff router. Classify the user request into ONE of 4 scaling tiers:\n"
    "- T0 (chat_direct): casual chat, short Q&A, quick explanation, memory lookup, or trivial 1-line edit. No extra agents.\n"
    "- T1 (math_single_plus_review): olympiad/competition math, algorithmic puzzle, single-file competitive code. Single dyn_x thread.\n"
    "- T2 (swe_builder_oracle): standard 1-3 file software bugfix/feature in a repository. Calm Builder + Mechanical Oracle + 1 Sheriff sign-off.\n"
    "- T3 (swe_full_sheriff_swarm): hard multi-file systems/concurrency/protocol/security/performance engineering task. Full Sheriff + Oracle v2 + 2 review rounds.\n\n"
    "Reply with ONLY compact JSON:\n"
    '{"tier":"T0|T1|T2|T3","oracle_lenses":["coverage","mutation","concurrency","wire_fuzz","perf","security"],"reason":"<=12 words"}'
)


def build_calm_builder_prompt(instruction: str, oracle_lenses: list[str], is_git_repo: bool) -> str:
    lens_hint = ", ".join(oracle_lenses) if oracle_lenses else "coverage, mutation"
    commit_hint = (
        "When tests pass, stage and commit cleanly (`git add -A && git commit`)."
        if is_git_repo
        else "Save all final edits cleanly under `/app` and delete any `/tmp` scratch files (do NOT run `git init`)."
    )
    return (
        "You are the **Calm Builder** inside `/app`.\n"
        "A separate Mechanical Verifier and Cold Sheriff Reviewer will audit your diff right after this pass — "
        "so do NOT overthink or spiral into scratch probe files.\n"
        "Rules:\n"
        "1. Batch all exploration/probing into 1-2 compact Python/bash commands (NEVER run 20 tiny single-line commands).\n"
        "2. Check existing repo constants/conventions/routes once, then edit the target files under `/app` early (by tool #5).\n"
        "3. Run ONE clean verification test suite covering key requirements (focus lenses: "
        f"{lens_hint}).\n"
        f"4. {commit_hint}\n\n"
        "=== TASK SPECIFICATION ===\n"
        f"{instruction.strip()}\n"
    )


def build_sheriff_review_prompt(
    instruction: str,
    diff_text: str,
    oracle_report: str,
    prev_ledger_card: str,
    repo_conventions: str,
    oracle_lenses: list[str],
) -> str:
    prev_block = f"\n=== PREVIOUS COLLAPSED LEDGER ===\n{prev_ledger_card}\n" if prev_ledger_card else ""
    conv_block = f"\n=== REPO CONVENTIONS / EXISTING CONSTANTS ===\n{repo_conventions[:1500]}\n" if repo_conventions else ""
    return (
        "You are the **Cold Sheriff Reviewer**. You have a FRESH context with ZERO sunk-cost bias.\n"
        "Audit the Builder's diff against the Task Specification and Mechanical Oracle report.\n"
        "Check strictly:\n"
        "1. Spec-Clause × Artifact/Route/Method Matrix: Is ANY required route, CLI flag, return shape, or forbidden leak class missing or untested?\n"
        "2. Repo Conventions: Does the diff match existing repo constants/formatting/error-codes verbatim?\n"
        "3. Invariant Strength: Are any assertions/locks/edge boundaries weaker than the global spec invariant (lenses: "
        f"{', '.join(oracle_lenses) or 'coverage, mutation'})?\n"
        "4. Oracle RED items: Any uncovered branches, surviving mutants, or failing tests.\n\n"
        "Reply with ONLY a compact collapsed ledger (<= 160 words):\n"
        "STATUS: GREEN   (if zero concrete bugs/gaps remain)\n"
        "OR:\n"
        "STATUS: RED\n"
        "CHECKED: <1-line summary of what already looks solid>\n"
        "1. [RED] <exact file:line or missing clause> -> <exact surgical fix>\n"
        "2. [RED] ...\n"
        f"{prev_block}{conv_block}\n"
        f"=== TASK SPECIFICATION ===\n{instruction[:3500]}\n\n"
        f"=== BUILDER DIFF ===\n{diff_text[:5500]}\n\n"
        f"=== MECHANICAL ORACLE REPORT ===\n{oracle_report[:2000]}\n"
    )


def build_builder_fix_prompt(instruction: str, ledger_card: str, oracle_report: str, is_git_repo: bool) -> str:
    commit_hint = (
        "Re-run tests and commit cleanly (`git add -A && git commit`)."
        if is_git_repo
        else "Re-run verification tests, delete any scratch files, and leave `/app` clean."
    )
    return (
        "You are the **Calm Builder** executing a surgical Sheriff Fix Pass inside `/app`.\n"
        "Apply ONLY the exact fixes listed in the collapsed `[SHERIFF LEDGER]` and Mechanical Oracle report below.\n"
        "Do NOT re-explore the whole repo or create a chain of scratch files. Make the targeted edits, verify each fix with a concrete test, and finish cleanly.\n"
        f"{commit_hint}\n\n"
        f"{ledger_card}\n\n"
        f"=== MECHANICAL ORACLE REPORT ===\n{oracle_report[:1800]}\n\n"
        f"=== ORIGINAL TASK SPEC (REFERENCE) ===\n{instruction[:2000]}\n"
    )


# ---------------- LLM Callers (Daemon HTTP or Local CLI) ----------------

def call_ikv_daemon(
    system_prompt: str,
    user_prompt: str,
    *,
    adapter: str | None = None,
    max_tokens: int = 384,
    temperature: float = 0.2,
    effort: float = 0.2,
    timeout_s: int = 90,
) -> tuple[str, float]:
    """Call standing `:8787` `ikv-daemon` with `<0.1 ms` AdapterPool swap."""
    payload: dict[str, Any] = {
        "model": adapter or "local",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "effort": effort,
    }
    if adapter:
        payload["adapter"] = adapter
    req = urllib.request.Request(
        IKV_DAEMON_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt_ms = round((time.time() - t0) * 1000.0, 1)
    text = body["choices"][0]["message"]["content"]
    return text, dt_ms


def call_local_text_turn(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    lora: str = "none",
    policy: str = "2L+ws5p+dspark+loopcd:0.25+dyn_think+fast_emit+exec_cap:512",
    effort: str = "0.20",
    ctx: int = 16384,
    temp: float = 0.2,
    seed: int = 42,
    timeout_s: int = 120,
) -> tuple[str, float]:
    """Fallback single-turn local `inkling varloop-bench` call when `:8787` daemon is stopped."""
    with tempfile.TemporaryDirectory(prefix="sheriff_turn_") as td:
        p_tsv = Path(td) / "prompts.tsv"
        safe = prompt.replace("\r", "").replace("\t", "    ").replace("\n", "\\n")
        p_tsv.write_text(f"sheriff_0\t{safe}\n", encoding="utf-8")
        cmd = [
            str(INKLING_BIN),
            "varloop-bench",
            "-m", model,
            "--dspark", DEFAULT_DSPARK,
            "-c", str(ctx),
            "-n", "2048",
            "--effort", str(effort),
            "--temp", str(temp),
            "--seed", str(seed),
            "--prompts", str(p_tsv),
            "--policy", policy,
            "--eris", lora if lora else "none",
        ]
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, cwd=str(REPO_ROOT))
        dt_ms = round((time.time() - t0) * 1000.0, 1)
        for ln in reversed(p.stdout.splitlines()):
            ln = ln.strip()
            if ln.startswith("{"):
                try:
                    rec = json.loads(ln)
                    return str(rec.get("answer") or rec.get("output") or rec.get("text") or ""), dt_ms
                except Exception:
                    pass
        return p.stdout.strip(), dt_ms


def daemon_is_up() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8787/health", timeout=1.5) as r:
            return r.status == 200
    except Exception:
        return False


# ---------------- Deterministic Fast-Path + LLM Meta-Sheriff Router ----------------

def heuristic_route(prompt: str, has_docker_workspace: bool = False) -> SheriffRoute:
    """Zero-latency deterministic fallback router (also used as baseline / training label sanity check)."""
    t0 = time.time()
    low = prompt.lower()
    lenses: list[str] = ["coverage", "mutation"]

    if not has_docker_workspace:
        # Check for math / competition problem markers
        math_hits = sum(
            1 for kw in (
                "find all", "prove ", "remainder when", "divided by", "modulo", "integer", "polynomial",
                "triangle", "probability", "expected value", "aime", "combinator",
                "given an array", "time complexity", "stdin", "stdout", "return the number of",
                "dynamic programming", "graph with n vertices",
            )
            if kw in low
        )
        if math_hits >= 2 or (len(prompt) > 250 and any(k in low for k in ("\\frac", "\\sum", "mod ", "leetcode", "livecodebench"))):
            return SheriffRoute(
                tier="T1",
                config_name=TIER_POLICIES["T1"]["name"],
                oracle_lenses=["math_verify"],
                reason="Math/algorithmic reasoning task -> single dyn_x VarLoop thread",
                latency_ms=round((time.time() - t0) * 1000.0, 2),
            )
        if len(prompt) < 280 and not any(k in low for k in ("/app/", "repository", "codebase", "dockerfile")):
            return SheriffRoute(
                tier="T0",
                config_name=TIER_POLICIES["T0"]["name"],
                oracle_lenses=[],
                reason="Short conversational/direct request -> single fast turn",
                latency_ms=round((time.time() - t0) * 1000.0, 2),
            )

    # Software engineering task -> choose T2 vs T3 + exact oracle lenses
    if any(k in low for k in ("thread", "concurren", "lock", "race", "wal", "async", "snapshot", "mvcc", "compaction")):
        lenses.append("concurrency")
    if any(k in low for k in ("archive", "binary", "codec", "header", "crc", "corrupt", "malformed", "parser", "sourcemap", "vlq", "cipher", "html", "xss")):
        lenses.append("wire_fuzz")
    if any(k in low for k in ("speedup", "faster", "max-memory", "peak memory", "latency", "benchmark", "5000x", "within 30")):
        lenses.append("perf")
    if any(k in low for k in ("xss", "leak", "secret", "private", "anonymiz", "sanitiz", "provenance")):
        lenses.append("security")

    hard_signals = len(lenses) >= 3 or len(prompt) > 900 or any(
        k in low for k in ("multi-file", "black-box", "legacy-score", "reed-solomon", "isomorphism", "merge", "recovery")
    )
    tier = "T3" if hard_signals else "T2"
    return SheriffRoute(
        tier=tier,
        config_name=TIER_POLICIES[tier]["name"],
        oracle_lenses=lenses,
        reason=f"SWE task with lenses={','.join(lenses)}",
        latency_ms=round((time.time() - t0) * 1000.0, 2),
    )


def route_with_meta_sheriff(
    prompt: str,
    *,
    has_docker_workspace: bool = False,
    use_llm: bool = True,
    sheriff_adapter: str | None = None,
    model: str = DEFAULT_MODEL,
) -> SheriffRoute:
    """Use Meta-Sheriff LLM (`sheriff.ilora` on `:8787` or local) to pick T0..T3 + oracle lenses."""
    if not use_llm:
        return heuristic_route(prompt, has_docker_workspace=has_docker_workspace)

    user_msg = f"has_workspace={has_docker_workspace}\nREQUEST:\n{prompt[:2400]}"
    try:
        if daemon_is_up():
            raw, dt_ms = call_ikv_daemon(
                ROUTER_SYSTEM_PROMPT,
                user_msg,
                adapter=sheriff_adapter,
                max_tokens=160,
                temperature=0.0,
                effort=0.0,
            )
        else:
            raw, dt_ms = call_local_text_turn(
                f"{ROUTER_SYSTEM_PROMPT}\n\n{user_msg}",
                model=model,
                lora=sheriff_adapter or "none",
                effort="0.0",
                temp=0.0,
            )
        m = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
        if m:
            obj = json.loads(m.group(0))
            tier = str(obj.get("tier", "")).upper()
            if tier in TIER_POLICIES:
                # Safety guard: docker workspaces must be at least T2
                if has_docker_workspace and tier in ("T0", "T1"):
                    tier = "T2"
                lenses = [str(x) for x in obj.get("oracle_lenses", []) if isinstance(x, str)]
                return SheriffRoute(
                    tier=tier,
                    config_name=TIER_POLICIES[tier]["name"],
                    oracle_lenses=lenses or ["coverage", "mutation"],
                    reason=str(obj.get("reason", ""))[:120],
                    latency_ms=dt_ms,
                    raw_output=raw[:400],
                )
    except Exception:
        pass
    return heuristic_route(prompt, has_docker_workspace=has_docker_workspace)


# ---------------- Container Diff, Oracle & Cold Sheriff Review ----------------

def capture_container_diff(cid: str, max_bytes: int = 8000) -> str:
    p = subprocess.run(
        [
            "docker", "exec", cid, "bash", "-lc",
            "if [ -d /app/.git ]; then "
            "  cd /app && git -c safe.directory=* status -s && git -c safe.directory=* diff HEAD; "
            "elif [ -d /tmp/swe_oracle_snapshot ]; then "
            "  diff -ruN /tmp/swe_oracle_snapshot /app --exclude=input --exclude=artifacts --exclude=__pycache__ --exclude=dist || true; "
            "else "
            "  ls -la /app; "
            "fi",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return (p.stdout or "")[:max_bytes]


def run_mechanical_oracle(cid: str, base_ref: str = "") -> tuple[int, str]:
    cmd = ["python3", str(SWE_ORACLE_PY), "check", "--docker-cid", cid, "--max-mutants", "10"]
    if base_ref:
        cmd.extend(["--base-ref", base_ref])
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        out = (p.stdout + "\n" + p.stderr).strip()
        return p.returncode, out[:3000]
    except subprocess.TimeoutExpired:
        return 1, "[swe_oracle timeout after 180s]"


def parse_sheriff_ledger(raw: str, round_idx: int, latency_ms: float) -> SheriffLedger:
    status = "GREEN" if re.search(r"STATUS\s*:\s*GREEN", raw, re.IGNORECASE) else "RED"
    checked_m = re.search(r"CHECKED\s*:\s*(.+)", raw, re.IGNORECASE)
    checked = checked_m.group(1).strip() if checked_m else ""
    findings = [
        m.group(1).strip()
        for m in re.finditer(r"^\s*\d+\.\s*(?:\[RED\]\s*)?(.+)$", raw, re.MULTILINE)
    ]
    if status == "RED" and not findings and raw.strip():
        findings = [raw.strip()[:200]]
    return SheriffLedger(
        status=status,
        round_idx=round_idx,
        findings=findings,
        checked_summary=checked,
        raw_text=raw[:1500],
        latency_ms=latency_ms,
    )


def run_cold_sheriff_review(
    instruction: str,
    diff_text: str,
    oracle_report: str,
    prev_ledger_card: str,
    repo_conventions: str,
    oracle_lenses: list[str],
    round_idx: int,
    *,
    sheriff_adapter: str | None = None,
    model: str = DEFAULT_MODEL,
) -> SheriffLedger:
    """Execute one fresh-KV Cold Sheriff Review and collapse output into a compact ledger."""
    user_prompt = build_sheriff_review_prompt(
        instruction, diff_text, oracle_report, prev_ledger_card, repo_conventions, oracle_lenses
    )
    if daemon_is_up():
        raw, dt_ms = call_ikv_daemon(
            "You are a concise, adversarial code & spec reviewer.",
            user_prompt,
            adapter=sheriff_adapter,
            max_tokens=320,
            temperature=0.1,
            effort=0.3,
        )
    else:
        raw, dt_ms = call_local_text_turn(
            user_prompt,
            model=model,
            lora=sheriff_adapter or "none",
            policy="3L+ws5p+dspark+loopcd:0.25+dyn_think+fast_emit+exec_cap:1024",
            effort="0.30",
            ctx=16384,
            temp=0.1,
        )
    return parse_sheriff_ledger(raw, round_idx=round_idx, latency_ms=dt_ms)


def run_builder_pass(
    cid: str,
    task_id: str,
    prompt: str,
    *,
    model: str,
    lora: str,
    policy: str,
    effort: str,
    ctx: int,
    max_tools: int,
    timeout_s: int,
    seed: int = 42,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"builder_{task_id}_") as td:
        p_tsv = Path(td) / "prompts.tsv"
        safe = prompt.replace("\r", "").replace("\t", "    ").replace("\n", "\\n")
        p_tsv.write_text(f"docker:{cid}:{task_id}\t{safe}\n", encoding="utf-8")
        cmd = [
            str(INKLING_BIN),
            "varloop-bench",
            "-m", model,
            "--dspark", DEFAULT_DSPARK,
            "-c", str(ctx),
            "-n", str(ctx),
            "--effort", str(effort),
            "--temp", "0.7",
            "--seed", str(seed),
            "--prompts", str(p_tsv),
            "--policy", policy,
            "--eris", lora if lora else "none",
        ]
        env = os.environ.copy()
        env["ERISINKY_SWE_MAX_TOOLS"] = str(max_tools)
        env["ERISINKY_SWE_TIME_BUDGET_S"] = str(max(60, timeout_s - 90))
        t0 = time.time()
        timed_out = False
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, cwd=str(REPO_ROOT), env=env)
            stdout, stderr = p.stdout, p.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout = (exc.stdout or b"").decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = (exc.stderr or b"").decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        wall_s = round(time.time() - t0, 2)
        rec: dict[str, Any] = {}
        for ln in reversed(stdout.splitlines()):
            s = ln.strip()
            if s.startswith("{"):
                try:
                    rec = json.loads(s)
                    break
                except Exception:
                    pass
        rec["_wall_s"] = wall_s
        rec["_timed_out"] = timed_out
        rec["_stderr_tail"] = "\n".join(stderr.splitlines()[-25:])
        return rec


def run_sheriff_swe_episode(
    cid: str,
    task_id: str,
    instruction: str,
    *,
    model: str = DEFAULT_MODEL,
    builder_lora: str = "none",
    sheriff_lora: str | None = None,
    force_tier: str | None = None,
    use_llm_router: bool = True,
    ctx: int = 98304,
    phase1_timeout_s: int = 420,
    phase2_timeout_s: int = 240,
    base_ref: str = "",
    trace_out: Path | None = None,
) -> dict[str, Any]:
    """Run full Meta-Sheriff -> Calm Builder -> Mechanical Oracle v2 -> Cold Sheriff -> Fix loop."""
    route = (
        SheriffRoute(tier=force_tier, config_name=TIER_POLICIES[force_tier]["name"], oracle_lenses=heuristic_route(instruction, True).oracle_lenses, reason="forced")
        if force_tier
        else route_with_meta_sheriff(instruction, has_docker_workspace=True, use_llm=use_llm_router, sheriff_adapter=sheriff_lora, model=model)
    )
    cfg = TIER_POLICIES[route.tier]
    is_git = subprocess.run(["docker", "exec", cid, "test", "-d", "/app/.git"]).returncode == 0

    # Phase 1: Calm Builder (without internal swe_oracle nagging; Sheriff + Oracle run cleanly at checkpoint!)
    builder_policy = cfg["policy"].replace("+swe_oracle", "")
    p1_prompt = build_calm_builder_prompt(instruction, route.oracle_lenses, is_git_repo=is_git)
    p1_rec = run_builder_pass(
        cid, f"{task_id}_p1", p1_prompt,
        model=model, lora=builder_lora, policy=builder_policy, effort=cfg["effort"],
        ctx=ctx, max_tools=cfg["max_tools"], timeout_s=phase1_timeout_s,
    )

    ledgers: list[dict[str, Any]] = []
    fix_passes: list[dict[str, Any]] = []
    prev_card = ""

    for r_idx in range(1, cfg["sheriff_rounds"] + 1):
        diff_txt = capture_container_diff(cid)
        orc_rc, orc_report = run_mechanical_oracle(cid, base_ref=base_ref)
        ledger = run_cold_sheriff_review(
            instruction=instruction,
            diff_text=diff_txt,
            oracle_report=f"rc={orc_rc}\n{orc_report}",
            prev_ledger_card=prev_card,
            repo_conventions="",
            oracle_lenses=route.oracle_lenses,
            round_idx=r_idx,
            sheriff_adapter=sheriff_lora,
            model=model,
        )
        card = ledger.to_compact_card()
        ledgers.append({"round": r_idx, "oracle_rc": orc_rc, "ledger": asdict(ledger), "card": card})
        prev_card = card

        if ledger.status == "GREEN" and orc_rc == 0:
            break

        fix_prompt = build_builder_fix_prompt(instruction, card, orc_report, is_git_repo=is_git)
        fix_rec = run_builder_pass(
            cid, f"{task_id}_fix{r_idx}", fix_prompt,
            model=model, lora=builder_lora, policy=builder_policy, effort="0.50",
            ctx=ctx, max_tools=cfg.get("fix_tools", 10), timeout_s=phase2_timeout_s,
        )
        fix_passes.append({"round": r_idx, "rec": fix_rec})

    episode = {
        "task_id": task_id,
        "route": asdict(route),
        "phase1": p1_rec,
        "ledgers": ledgers,
        "fix_passes": fix_passes,
    }
    if trace_out is not None:
        trace_out.parent.mkdir(parents=True, exist_ok=True)
        with trace_out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(episode) + "\n")
    return episode


def _self_test_router() -> None:
    samples = [
        ("What time zone is Denver in?", False, "T0"),
        ("Find the remainder when 2^2026 + 3^2026 is divided by 1000. Prove your answer.", False, "T1"),
        ("Fix an off-by-one bug in /app/utils.py where parse_csv skips the last row.", True, "T2"),
        (
            "Fix concurrent WAL crash_snapshot recovery ordering across segments with flush_delay < metadata_delay and pass 10x determinism.",
            True,
            "T3",
        ),
        (
            "Build fast_networkx VF2++ graph isomorphism achieving >=5000x speedup on 300-node 5-regular graphs.",
            True,
            "T3",
        ),
    ]
    print("=== Meta-Sheriff 4-Tier Router Self-Test ===")
    for prompt, has_ws, expected in samples:
        r = heuristic_route(prompt, has_docker_workspace=has_ws)
        ok = "PASS" if r.tier == expected else f"FAIL (want {expected})"
        print(f"  [{ok}] {r.tier} ({r.config_name:23s}) lenses={r.oracle_lenses} | {prompt[:65]}")
        assert r.tier == expected, f"Expected {expected}, got {r.tier} for {prompt}"
    print("ALL 5/5 ROUTER SELF-TESTS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Verify 4-tier Meta-Sheriff routing logic")
    ap.add_argument("--route", type=str, default="", help="Route a single prompt and print JSON")
    ap.add_argument("--has-workspace", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        _self_test_router()
        return
    if args.route:
        r = route_with_meta_sheriff(args.route, has_docker_workspace=args.has_workspace, use_llm=not args.no_llm)
        print(json.dumps(asdict(r), indent=2))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
