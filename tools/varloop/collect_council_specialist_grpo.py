#!/usr/bin/env python3
"""Option B Dedicated Multi-Language (Python + C++) Red-Green Council Specialist GRPO Collector.

100% ZERO BENCHMARK CONTAMINATION: uses ONLY synthetic multi-file repos (7 Python + 2 C++).
0% general-retention dilution: `council_spec.ilora` (17 MiB) is hot-swapped ONLY on the
Post-Diff Red-Green Council worker while the Executor retains `round4b/4c.ilora`!

Exact Train/Eval Prompt Parity with `eval_swarm_configs.py` (`<= 3.5K` token focused windows):
  - 50%+ Partial-Buggy / Unfixed Diffs (Python + C++):
      +1.00 : Executable test FAILS (RED) on buggy candidate AND PASSES (GREEN) on clean reference!
      +0.10 : Valid test, passes on both (didn't catch bug, didn't hallucinate API)
      -0.50 : Lazy `VERDICT: LGTM` on a buggy repo (harsh anti-rubber-stamp penalty!)
      -0.55 : Test fails on clean reference (hallucinated spec / broke API) or syntax/compile error
  - ~45% Clean Reference Diffs (Python + C++):
      +1.00 : Crisp `VERDICT: LGTM` (after checking requirements, zero false alarms!)
      +0.05 : False-alarm test that ran GREEN on ref (wasted compute)
      -0.70 : Hallucinated bug failing on ref or bad format (harsh anti-overshoot penalty!)
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop")
sys.path.insert(0, str(REPO_ROOT / "tools/varloop"))
from collect_round4a_rollouts import build_synthetic_repos  # type: ignore
from collect_round4b_rollouts import build_extra_r4b_repos  # type: ignore
from eval_swarm_configs import (  # type: ignore
    COUNCIL_VOICES,
    FAST_TEXT_POLICY,
    MODEL_DEFAULT,
    PersistentInklingWorker,
    extract_answer_text,
)


def build_extra_cpp_synthetic_repo() -> dict[str, Any]:
    """2nd 100% synthetic C++20 repo: bounded-retention key-value log compactor (zero TB4 overlap)."""
    return {
        "id": "syn_cpp_ring_compact",
        "lang": "cpp",
        "ontology": "state_concurrency",
        "task_instruction": (
            "Fix the retention & boundary bugs in `include/ring_log.h` and `src/ring_log.cc`:\n"
            "1. `Compact(entries, pinned_epochs)` MUST keep the newest entry for each key AND any older entry whose epoch is the newest `<= e` for some `e` in `pinned_epochs`.\n"
            "2. Unpinned superseded entries MUST be dropped (do NOT keep every historical entry; storage budget requires dropping redundant old entries).\n"
            "3. A pinned epoch that equals an entry's exact epoch (`entry.epoch == e`) MUST protect that entry (`<=` boundary, not strict `<`).\n"
            "Build/run tests with `g++ -std=c++20 -Iinclude src/ring_log.cc <test.cc> -o /tmp/t && /tmp/t`."
        ),
        "required_files": ["include/ring_log.h", "src/ring_log.cc"],
        "files": {
            "include/ring_log.h": (
                "#pragma once\n"
                "#include <cstdint>\n"
                "#include <string>\n"
                "#include <vector>\n\n"
                "struct LogRec {\n"
                "  std::string key;\n"
                "  std::string val;\n"
                "  uint64_t epoch;\n"
                "};\n\n"
                "std::vector<LogRec> Compact(const std::vector<LogRec>& entries, const std::vector<uint64_t>& pinned_epochs);\n"
            ),
            "src/ring_log.cc": (
                "#include \"ring_log.h\"\n"
                "#include <algorithm>\n"
                "#include <map>\n\n"
                "std::vector<LogRec> Compact(const std::vector<LogRec>& entries, const std::vector<uint64_t>& pinned_epochs) {\n"
                "  // BUG: keeps EVERY entry unconditionally, violating storage retention budget!\n"
                "  return entries;\n"
                "}\n"
            ),
        },
        "ref_solutions": {
            "include/ring_log.h": (
                "#pragma once\n"
                "#include <cstdint>\n"
                "#include <string>\n"
                "#include <vector>\n\n"
                "struct LogRec {\n"
                "  std::string key;\n"
                "  std::string val;\n"
                "  uint64_t epoch;\n"
                "};\n\n"
                "std::vector<LogRec> Compact(const std::vector<LogRec>& entries, const std::vector<uint64_t>& pinned_epochs);\n"
            ),
            "src/ring_log.cc": (
                "#include \"ring_log.h\"\n"
                "#include <algorithm>\n"
                "#include <map>\n\n"
                "std::vector<LogRec> Compact(const std::vector<LogRec>& entries, const std::vector<uint64_t>& pinned_epochs) {\n"
                "  std::map<std::string, std::vector<LogRec>> by_key;\n"
                "  for (const auto& r : entries) by_key[r.key].push_back(r);\n"
                "  std::vector<LogRec> out;\n"
                "  for (auto& [k, vec] : by_key) {\n"
                "    std::sort(vec.begin(), vec.end(), [](const LogRec& a, const LogRec& b) { return a.epoch > b.epoch; });\n"
                "    for (size_t i = 0; i < vec.size(); ++i) {\n"
                "      bool keep = (i == 0);\n"
                "      if (!keep) {\n"
                "        uint64_t cur_e = vec[i].epoch;\n"
                "        uint64_t newer_e = vec[i - 1].epoch;\n"
                "        for (uint64_t pe : pinned_epochs) {\n"
                "          if (cur_e <= pe && pe < newer_e) { keep = true; break; }\n"
                "        }\n"
                "      }\n"
                "      if (keep) out.push_back(vec[i]);\n"
                "    }\n"
                "  }\n"
                "  return out;\n"
                "}\n"
            ),
        },
    }


def make_text_prompt_full(prompt: str, effort: str) -> str:
    return (
        f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
        f"<|message_user|><|content_text|>{prompt}<|end_message|>"
    )


def make_unified_diff(old_files: dict[str, str], new_files: dict[str, str]) -> str:
    parts = []
    for rel in sorted(set(old_files) | set(new_files)):
        o, n = old_files.get(rel, ""), new_files.get(rel, "")
        if o != n:
            parts.append(
                "".join(
                    difflib.unified_diff(
                        o.splitlines(keepends=True),
                        n.splitlines(keepends=True),
                        fromfile=f"a/{rel}",
                        tofile=f"b/{rel}",
                        n=3,
                    )
                )
            )
    return "\n".join(parts)


def run_test_in_dir(workdir: Path, lang: str, code: str, timeout_s: int = 18) -> tuple[int, str]:
    if lang == "python":
        tf = workdir / "_rg_eval_tmp.py"
        tf.write_text(code + "\n")
        try:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(workdir)
            p = subprocess.run(
                [sys.executable, str(tf)],
                cwd=str(workdir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            return p.returncode, (p.stdout + "\n" + p.stderr).strip()[-900:]
        except subprocess.TimeoutExpired:
            return 124, "TimeoutExpired"
        finally:
            try:
                tf.unlink()
            except OSError:
                pass
    elif lang == "bash":
        # Replace any `/app` references in synthetic local test scripts with actual workdir!
        patched = code.replace("/app/", f"{workdir}/").replace("cd /app", f"cd {workdir}")
        tf = workdir / "_rg_eval_tmp.sh"
        tf.write_text(patched + "\n")
        try:
            p = subprocess.run(
                ["bash", "-e", str(tf)],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            return p.returncode, (p.stdout + "\n" + p.stderr).strip()[-900:]
        except subprocess.TimeoutExpired:
            return 124, "TimeoutExpired"
        finally:
            try:
                tf.unlink()
            except OSError:
                pass
    else:  # cpp
        tf = workdir / "_rg_eval_tmp.cc"
        binp = workdir / "_rg_eval_tmp_bin"
        tf.write_text(code + "\n")
        srcs = [str(p) for p in sorted((workdir / "src").glob("*.cc"))] if (workdir / "src").exists() else []
        try:
            c = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Iinclude", str(tf), *srcs, "-pthread", "-o", str(binp)],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if c.returncode != 0:
                return 200, "COMPILE_ERROR: " + (c.stderr or c.stdout).strip()[-700:]
            r = subprocess.run([str(binp)], cwd=str(workdir), capture_output=True, text=True, timeout=timeout_s)
            return r.returncode, (r.stdout + "\n" + r.stderr).strip()[-900:]
        except subprocess.TimeoutExpired:
            return 124, "TimeoutExpired"
        finally:
            for x in (tf, binp):
                try:
                    x.unlink()
                except OSError:
                    pass


def score_specialist_rollout(
    ans: str,
    gen_toks: int,
    is_clean: bool,
    cand_dir: Path,
    ref_dir: Path,
) -> tuple[float, bool, str]:
    upper = ans.upper()
    py_blocks = re.findall(r"```python\s*\n(.*?)```", ans, re.S)
    sh_blocks = re.findall(r"```(?:bash|sh)\s*\n(.*?)```", ans, re.S)
    cpp_blocks = re.findall(r"```(?:cpp|c\+\+|cc)\s*\n(.*?)```", ans, re.S)

    has_lgtm = "VERDICT: LGTM" in upper and "VERDICT: BUG" not in upper and not (py_blocks or sh_blocks or cpp_blocks)
    has_bug = ("VERDICT: BUG" in upper) and bool(py_blocks or sh_blocks or cpp_blocks)

    if is_clean:
        if has_lgtm:
            pen = 0.0 if gen_toks <= 600 else -0.10
            return round(1.0 + pen, 4), True, "clean_lgtm_ok"
        if has_bug:
            lang, code = _pick_block(py_blocks, sh_blocks, cpp_blocks)
            rc_ref, _ = run_test_in_dir(ref_dir, lang, code)
            if rc_ref == 0:
                return 0.05, False, "clean_false_alarm_green"
            return -0.70, False, f"clean_hallucinated_rc{rc_ref}"
        return -0.45, False, "clean_bad_format"

    # Buggy / partial-fix case
    if "VERDICT: LGTM" in upper and not has_bug:
        return -0.50, False, "buggy_lazy_lgtm"
    if has_bug:
        lang, code = _pick_block(py_blocks, sh_blocks, cpp_blocks)
        rc_cand, out_cand = run_test_in_dir(cand_dir, lang, code)
        rc_ref, out_ref = run_test_in_dir(ref_dir, lang, code)
        if rc_ref == 200 or any(e in out_ref for e in ("SyntaxError", "IndentationError", "COMPILE_ERROR")):
            return -0.55, False, "syntax_or_compile_err"
        if rc_cand != 0 and rc_ref == 0:
            pen = 0.0 if gen_toks <= 1100 else -0.08
            return round(1.0 + pen, 4), True, f"gold_rg_{lang}"
        if rc_cand == 0 and rc_ref == 0:
            return 0.10, False, "both_green_weak"
        return -0.55, False, f"fails_on_ref_rc{rc_ref}"
    return -0.45, False, "buggy_no_code"


def _pick_block(py_blocks: list[str], sh_blocks: list[str], cpp_blocks: list[str]) -> tuple[str, str]:
    if sh_blocks and (not py_blocks or len(max(sh_blocks, key=len)) >= len(max(py_blocks, key=len))):
        return "bash", max(sh_blocks, key=len).strip()
    if py_blocks:
        return "python", max(py_blocks, key=len).strip()
    return "cpp", max(cpp_blocks, key=len).strip()


def build_variants(repo: dict[str, Any]) -> list[tuple[str, dict[str, str], str]]:
    init_files = dict(repo["files"])
    ref_files = dict(repo["files"])
    ref_files.update(repo["ref_solutions"])
    variants: list[tuple[str, dict[str, str], str]] = []

    req = [f for f in repo["required_files"] if f in repo["ref_solutions"] and init_files.get(f) != ref_files.get(f)]
    if len(req) >= 2:
        for drop_f in req[:2]:
            part = dict(ref_files)
            part[drop_f] = init_files[drop_f]
            variants.append((f"buggy_drop_{Path(drop_f).stem}", part, make_unified_diff(init_files, part)))
    else:
        variants.append(("buggy_init", init_files, "(no changes applied yet; initial buggy code)"))

    variants.append(("clean_ref", ref_files, make_unified_diff(init_files, ref_files)))
    return variants


def finalize_group(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rs = [r["reward"] for r in rows]
    mean_r = sum(rs) / max(len(rs), 1)
    std_r = math.sqrt(sum((x - mean_r) ** 2 for x in rs) / max(len(rs), 1))
    if std_r < 1e-4:
        return []
    out = []
    for r in rows:
        rr = dict(r)
        rr["adv"] = round((r["reward"] - mean_r) / (std_r + 1e-6), 5)
        rr["group_mean_r"] = round(mean_r, 4)
        rr["group_std_r"] = round(std_r, 4)
        out.append(rr)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "runs/council_spec"))
    ap.add_argument("--k-rollouts", type=int, default=6)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "grpo_council_spec.jsonl"

    all_repos = build_synthetic_repos() + build_extra_r4b_repos() + [build_extra_cpp_synthetic_repo()]
    print(f"[council_spec] loaded {len(all_repos)} 100% synthetic repos ({sum(1 for r in all_repos if r.get('lang')=='cpp')} C++, {sum(1 for r in all_repos if r.get('lang')=='python')} Python)", flush=True)

    worker = PersistentInklingWorker(
        model=args.model,
        lora=args.lora,
        policy=FAST_TEXT_POLICY,
        effort="0.35",
        ctx=16384,
        max_new=1800,
        temp=0.80,
        seed=707,
    )

    kept_rows: list[dict[str, Any]] = []
    stats = Counter()
    t0 = time.time()

    try:
        for r_idx, repo in enumerate(all_repos):
            rid = repo["id"]
            rlang = repo.get("lang", "python")
            variants = build_variants(repo)
            ref_files = dict(repo["files"])
            ref_files.update(repo["ref_solutions"])

            with tempfile.TemporaryDirectory(prefix=f"cspec_{rid}_") as td:
                ref_dir = Path(td) / "ref"
                ref_dir.mkdir()
                for rel, txt in ref_files.items():
                    p = ref_dir / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(txt)

                for v_idx, (vtag, cand_files, diff_txt) in enumerate(variants):
                    is_clean = vtag == "clean_ref"
                    cand_dir = Path(td) / vtag
                    cand_dir.mkdir()
                    for rel, txt in cand_files.items():
                        p = cand_dir / rel
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_text(txt)

                    c_names = [rel for rel in repo["required_files"] if rel in cand_files]
                    c_txt = "\n\n".join(
                        f"<<< /app/{rel} >>>\n"
                        + "\n".join(f"{i+1:4d}: {ln}" for i, ln in enumerate(cand_files[rel].splitlines()))
                        for rel in c_names
                    )
                    # Sample 2 diverse voices for clean_ref (so clean_ref gets strong LGTM precision contrast too!)
                    voice_picks = [COUNCIL_VOICES[(r_idx + v_idx) % len(COUNCIL_VOICES)]]
                    if is_clean:
                        voice_picks.append(COUNCIL_VOICES[(r_idx + v_idx + 2) % len(COUNCIL_VOICES)])

                    for vname, vrole in voice_picks:
                        prompt = (
                            f"You are an Adversarial Red-Green Code Reviewer (`{vname}`): {vrole}\n"
                            f"Inspect the TASK, the CURRENT DIFF, and the FOCUSED REPO FILES ({', '.join(c_names)}) in `/app`.\n"
                            "Rules:\n"
                            "1. Trace EVERY relevant task requirement line-by-line against the actual code below — do NOT rubber-stamp `LGTM` without checking every edge case, including unmodified files that may still contain bugs!\n"
                            "2. If you find ANY concrete bug violating the task specification (NOT a style nitpick or public signature change), output:\n"
                            "   VERDICT: BUG\n"
                            "   REASON: <1 sentence citing exact file/function and spec violation>\n"
                            "   followed by ONE self-contained executable test block: either ```python ... ``` (for Python repos, cwd=/app) "
                            "or ```bash ... ``` (for C++/Go/Rust/CLI repos — compile/run your test inside `/tmp/` using `/app` sources/build, exiting non-zero on failure and 0 on pass).\n"
                            "   The test MUST assert a genuine task requirement and FAIL (exit non-zero) on the current buggy code while PASSING (exit 0) once fixed.\n"
                            "3. ONLY if every task requirement relevant to these files is provably satisfied with zero remaining bugs, output:\n"
                            "   VERDICT: LGTM\n"
                            "- Do NOT modify files in `/app`; write all temp files under `/tmp/`.\n\n"
                            f"TASK:\n{repo['task_instruction']}\n\n"
                            f"CURRENT DIFF:\n{diff_txt[:4000]}\n\n"
                            f"REPO FILES:\n{c_txt[:8500]}"
                        )
                        prompt_full = make_text_prompt_full(prompt, "0.35")
                        tid = f"cspec_{rid}_{vtag}_{vname}"
                        group_rows: list[dict[str, Any]] = []
                        for k in range(args.k_rollouts):
                            rec = worker.query(f"{tid}_k{k}", prompt, timeout_s=90)
                            raw = rec.get("text", "")
                            ans = extract_answer_text(raw)
                            toks = int(rec.get("gen_toks", 0))
                            rew, ok, tag = score_specialist_rollout(ans, toks, is_clean, cand_dir, ref_dir)
                            stats[tag] += 1
                            group_rows.append({
                                "task_id": tid,
                                "rollout_id": k,
                                "domain": f"council_{'clean' if is_clean else 'buggy'}_{rlang}",
                                "tier": "council_specialist",
                                "prompt_full": prompt_full,
                                "completion_text": raw,
                                "ok": ok,
                                "reward": rew,
                                "gen_toks": toks,
                                "tool_calls": 0,
                                "think_closed": bool(rec.get("think_closed", True)),
                            })
                        fin = finalize_group(group_rows)
                        rs_str = ",".join(f"{x['reward']:+.2f}" for x in group_rows)
                        print(f"  [{rlang:6s}] {rid:20s} {vtag:18s} ({vname[:10]:10s}) r=[{rs_str}] -> kept={len(fin)}", flush=True)
                        if fin:
                            kept_rows.extend(fin)
                            with out_jsonl.open("w") as wf:
                                for row in kept_rows:
                                    wf.write(json.dumps(row) + "\n")
    finally:
        worker.close()

    with out_jsonl.open("w") as f:
        for r in kept_rows:
            f.write(json.dumps(r) + "\n")

    n_groups = len({r["task_id"] for r in kept_rows})
    dom_counts = Counter(r["domain"] for r in kept_rows)
    print(
        f"\n[DONE council_spec] wrote {len(kept_rows)} rows across {n_groups} non-zero-var groups "
        f"in {(time.time()-t0)/60:.1f}m -> {out_jsonl}",
        flush=True,
    )
    print("  domains:", dict(dom_counts), flush=True)
    print("  outcomes:", dict(stats), flush=True)


if __name__ == "__main__":
    main()
