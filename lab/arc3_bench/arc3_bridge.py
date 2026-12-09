#!/usr/bin/env python3
"""Blind CLI bridge for official ARC-AGI-3 local games (`ARCEngine`).

Keeps game source files isolated in `/tmp/arc3_private_envs` and exposes ONLY:
  - frame state, score (`levels_completed / win_levels`), available actions
  - compact connected-component object summary (`color, bbox, area`)
  - exact step-to-step pixel/region diff
  - 32x32 downsampled ASCII map (or exact 64x64 / crop on demand)

Usage:
  arc3_bridge.py start ls20 --session /tmp/s1.json
  arc3_bridge.py step --session /tmp/s1.json --action 1 [--x 10 --y 20] [--repeat 1]
  arc3_bridge.py show --session /tmp/s1.json [--full | --crop r0:r1,c0:c1]
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("ARC_SILENT", "1")
logging.disable(logging.CRITICAL)

import arc_agi
from arcengine import GameAction

ENVS_DIR = "/tmp/arc3_private_envs"
HEX = "0123456789abcdef"


def get_action(num: int) -> GameAction:
    m = {
        1: GameAction.ACTION1,
        2: GameAction.ACTION2,
        3: GameAction.ACTION3,
        4: GameAction.ACTION4,
        5: GameAction.ACTION5,
        6: GameAction.ACTION6,
        7: GameAction.ACTION7,
    }
    if num not in m:
        raise ValueError(f"invalid action {num}; expected 1..7")
    return m[num]


def replay(game_id: str, moves: list[dict]):
    arc = arc_agi.Arcade(environments_dir=ENVS_DIR, operation_mode=arc_agi.OperationMode.OFFLINE)
    env = arc.make(game_id)
    prev_obs = None
    obs = env.reset()
    for mv in moves:
        prev_obs = obs
        act = get_action(int(mv["action"]))
        if act == GameAction.ACTION6:
            obs = env.step(act, data={"x": int(mv.get("x", 0)), "y": int(mv.get("y", 0))})
        else:
            obs = env.step(act)
    return env, prev_obs, obs


def grid_of(obs) -> list[list[int]]:
    if obs is None or not getattr(obs, "frame", None):
        return []
    f = obs.frame[-1]
    return [[int(v) for v in row] for row in f]


def bg_color(g: list[list[int]]) -> int:
    cnt = collections.Counter(v for r in g for v in r)
    return cnt.most_common(1)[0][0] if cnt else 0


def summarize_objects(g: list[list[int]], max_objs: int = 24) -> list[str]:
    if not g:
        return []
    h, w = len(g), len(g[0])
    bg = bg_color(g)
    seen = [[False] * w for _ in range(h)]
    objs = []
    for r in range(h):
        for c in range(w):
            v = g[r][c]
            if v == bg or seen[r][c]:
                continue
            q = collections.deque([(r, c)])
            seen[r][c] = True
            r0 = r1 = r
            c0 = c1 = c
            area = 0
            while q:
                cr, cc = q.popleft()
                area += 1
                if cr < r0: r0 = cr
                if cr > r1: r1 = cr
                if cc < c0: c0 = cc
                if cc > c1: c1 = cc
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not seen[nr][nc] and g[nr][nc] == v:
                        seen[nr][nc] = True
                        q.append((nr, nc))
            objs.append((area, v, r0, r1, c0, c1))
    # Sort smaller/actor-like objects alongside major structures
    objs.sort(key=lambda x: (x[1], x[2], x[4]))
    lines = [f"BG_COLOR={HEX[bg]} (grid={h}x{w}, non_bg_blobs={len(objs)}):"]
    for area, v, r0, r1, c0, c1 in objs[:max_objs]:
        lines.append(f"  c={HEX[v]} bbox=({r0}..{r1},{c0}..{c1}) center=({(r0+r1)//2},{(c0+c1)//2}) area={area}")
    if len(objs) > max_objs:
        lines.append(f"  ... ({len(objs)-max_objs} more blobs; use `show --crop r0:r1,c0:c1`)")
    return lines


def summarize_diff(g_prev: list[list[int]], g_cur: list[list[int]]) -> str:
    if not g_prev or not g_cur:
        return "DIFF: (initial frame)"
    h, w = len(g_cur), len(g_cur[0])
    changed = []
    by_pair: dict[tuple[int, int], list[tuple[int, int]]] = collections.defaultdict(list)
    for r in range(h):
        for c in range(w):
            a, b = g_prev[r][c], g_cur[r][c]
            if a != b:
                changed.append((r, c))
                by_pair[(a, b)].append((r, c))
    if not changed:
        return "DIFF: NO_CHANGE (0 pixels changed)"
    r0 = min(r for r, _ in changed)
    r1 = max(r for r, _ in changed)
    c0 = min(c for _, c in changed)
    c1 = max(c for _, c in changed)
    parts = [f"DIFF: {len(changed)} px changed in bbox=({r0}..{r1},{c0}..{c1})"]
    for (a, b), pts in sorted(by_pair.items(), key=lambda kv: -len(kv[1]))[:6]:
        pr0, pr1 = min(r for r, _ in pts), max(r for r, _ in pts)
        pc0, pc1 = min(c for _, c in pts), max(c for _, c in pts)
        parts.append(f"  {HEX[a]}->{HEX[b]} ({len(pts)}px @ ({pr0}..{pr1},{pc0}..{pc1}))")
    return "\n".join(parts)


def render_ascii(g: list[list[int]], full: bool = False, crop: str | None = None) -> str:
    if not g:
        return "(empty frame)"
    h, w = len(g), len(g[0])
    if crop:
        rp, cp = crop.split(",")
        r0, r1 = [int(x) for x in rp.split(":")]
        c0, c1 = [int(x) for x in cp.split(":")]
        r0, r1 = max(0, r0), min(h, r1)
        c0, c1 = max(0, c0), min(w, c1)
        rows = [f"CROP r={r0}:{r1} c={c0}:{c1}:"]
        for r in range(r0, r1):
            rows.append(f"{r:2d}|" + "".join(HEX[g[r][c]] for c in range(c0, c1)))
        return "\n".join(rows)
    if full:
        rows = ["FULL 64x64:"]
        for r in range(h):
            rows.append(f"{r:2d}|" + "".join(HEX[g[r][c]] for c in range(w)))
        return "\n".join(rows)
    # 2x2 downsampled 32x32 overview (prefer non-background pixel inside each 2x2 cell so small sprites never vanish!)
    bg = bg_color(g)
    rows = ["MAP 32x32 (2x2 downsample, coords*2):"]
    for r in range(0, h, 2):
        line = []
        for c in range(0, w, 2):
            cell = [g[r][c], g[r][min(c + 1, w - 1)], g[min(r + 1, h - 1)][c], g[min(r + 1, h - 1)][min(c + 1, w - 1)]]
            non_bg = [x for x in cell if x != bg]
            v = non_bg[0] if non_bg else bg
            line.append("." if v == bg else HEX[v])
        rows.append(f"{r:2d}|" + "".join(line))
    return "\n".join(rows)


def print_obs(game_id: str, moves: list[dict], env, prev_obs, obs, full: bool = False, crop: str | None = None, include_map: bool = True) -> None:
    acts = [a.name for a in env.action_space]
    state = getattr(obs, "state", "?")
    lvl = getattr(obs, "levels_completed", 0)
    win = getattr(obs, "win_levels", "?")
    g_prev = grid_of(prev_obs)
    g_cur = grid_of(obs)
    print(f"GAME={game_id} | step={len(moves)} | state={state} | levels={lvl}/{win} | actions={acts}")
    print(summarize_diff(g_prev, g_cur))
    for ln in summarize_objects(g_cur):
        print(ln)
    if include_map or full or crop:
        print(render_ascii(g_cur, full=full, crop=crop))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_st = sub.add_parser("start")
    p_st.add_argument("game_id")
    p_st.add_argument("--session", required=True)

    p_mv = sub.add_parser("step")
    p_mv.add_argument("--session", required=True)
    p_mv.add_argument("--action", type=int, required=True)
    p_mv.add_argument("--x", type=int, default=0)
    p_mv.add_argument("--y", type=int, default=0)
    p_mv.add_argument("--repeat", type=int, default=1)
    p_mv.add_argument("--no-map", action="store_true")

    p_sh = sub.add_parser("show")
    p_sh.add_argument("--session", required=True)
    p_sh.add_argument("--full", action="store_true")
    p_sh.add_argument("--crop", default=None)

    args = ap.parse_args()
    sp = Path(args.session)

    if args.cmd == "start":
        sess = {"game_id": args.game_id, "moves": []}
        env, prev_obs, obs = replay(args.game_id, [])
        sess["levels_completed"] = int(getattr(obs, "levels_completed", 0))
        sess["win_levels"] = int(getattr(obs, "win_levels", 0))
        sp.write_text(json.dumps(sess, indent=2))
        print_obs(args.game_id, [], env, prev_obs, obs, include_map=True)
    elif args.cmd == "step":
        sess = json.loads(sp.read_text())
        for _ in range(max(1, min(args.repeat, 10))):
            sess["moves"].append({"action": args.action, "x": args.x, "y": args.y})
        env, prev_obs, obs = replay(sess["game_id"], sess["moves"])
        sess["levels_completed"] = int(getattr(obs, "levels_completed", 0))
        sess["win_levels"] = int(getattr(obs, "win_levels", 0))
        sp.write_text(json.dumps(sess, indent=2))
        print_obs(sess["game_id"], sess["moves"], env, prev_obs, obs, include_map=not args.no_map)
    elif args.cmd == "show":
        sess = json.loads(sp.read_text())
        env, prev_obs, obs = replay(sess["game_id"], sess["moves"])
        print_obs(sess["game_id"], sess["moves"], env, prev_obs, obs, full=args.full, crop=args.crop, include_map=True)


if __name__ == "__main__":
    main()
