#!/usr/bin/env python3

"""
Run the planners on the Go1 in MuJoCo (convex MPC trot underneath).

Watch one run in the viewer:
    python scripts/run_planner_sim.py --world path --planner mdp
    python scripts/run_planner_sim.py --world maze --planner astar
    python scripts/run_planner_sim.py --random 3 --planner astar-shortest     # random map, seed 3

Headless comparison of all planners (runs in parallel, writes results/sim/):
    python scripts/run_planner_sim.py --eval                       # 5 hand-made + 5 random maps
    python scripts/run_planner_sim.py --eval --random-maps 10 --seeds 3 --jobs 8

Planners: mdp, astar (terrain costs, walk), astar-fast (terrain costs, fast),
astar-shortest (terrain ignored, walk).
"""

from __future__ import annotations
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np  # noqa: E402
import path_planner.mdp as mdp  # noqa: E402
import scripts.make_world as mw  # noqa: E402
from path_planner.evaluate import COLORS, HANDMADE, PLANNERS, _style  # noqa: E402
from path_planner.follow import run_in_sim  # noqa: E402
from scripts.random_maps import random_layout  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `python scripts/run_planner_sim.py` finds the packages

KEYS = {"mdp": "MDP", "astar": "A* terrain (walk)", "astar-fast": "A* terrain (fast)",
        "astar-shortest": "A* shortest (walk)"}


def world_for(name: str, layout: list[str]) -> Path:
    """World file for a layout, (re)written so it always matches the layout."""
    return mw.write_world(name, layout)


def run_job(job):
    name, layout, planner, seed = job
    terrain, start, goal, _, _ = mdp.load_map(layout)
    agent = PLANNERS[planner](terrain, start, goal)
    t0 = time.perf_counter()
    res = run_in_sim(mw.WORLD_DIR/f"{name}.world.xml", layout, agent, seed=seed)
    return res, time.perf_counter() - t0


def summarize(results) -> list[dict]:
    out = []
    for p in PLANNERS:
        rs = [r for r in results if r.planner == p]
        if not rs:
            continue
        ok = [r for r in rs if r.outcome == "goal"]
        out.append(dict(
            planner=p, runs=len(rs),
            success=np.mean([r.outcome == "goal" for r in rs]),
            fell=np.mean([r.outcome == "fell" for r in rs]),
            timeout=np.mean([r.outcome == "timeout" for r in rs]),
            time_to_goal=np.mean([r.time for r in ok]) if ok else np.nan,
            ice_time=np.mean([r.ice_time for r in rs]),
            slip_distance=np.mean([r.slip_distance for r in rs]),
            off_plan_moves=np.mean([r.off_plan_moves for r in rs]),
            max_tilt_deg=np.mean([r.max_tilt_deg for r in rs]),
        ))
    return out


def markdown(summary, results) -> str:
    lines = ["| planner | runs | success | fell | timeout | time to goal (s) | time on ice (s) | "
             "foot slip (m) | off-plan cell moves | max tilt (deg) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        lines.append(f"| {r['planner']} | {r['runs']} | {r['success']:.0%} | {r['fell']:.0%} | "
                     f"{r['timeout']:.0%} | {r['time_to_goal']:.1f} | {r['ice_time']:.1f} | "
                     f"{r['slip_distance']:.2f} | {r['off_plan_moves']:.2f} | "
                     f"{r['max_tilt_deg']:.1f} |")
    lines += ["", "Per run:", "", "| map | planner | seed | outcome | time (s) | ice (s) | "
              "slip (m) |", "|---|---|---|---|---|---|---|"]
    for r in sorted(results, key=lambda r: (r.world, list(PLANNERS).index(r.planner), r.seed)):
        lines.append(f"| {r.world} | {r.planner} | {r.seed} | {r.outcome} | {r.time:.1f} | "
                     f"{r.ice_time:.1f} | {r.slip_distance:.2f} |")
    return "\n".join(lines)


def plot_summary(summary, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    names = [r["planner"] for r in summary]
    panels = [("success", "Reached the goal (%)", 100), ("fell", "Fell (%)", 100),
              ("time_to_goal", "Time to goal when reached (s)", 1)]
    for ax, (key, title, k) in zip(axes, panels):
        vals = [r[key]*k for r in summary]
        bars = ax.bar(range(len(names)), vals, 0.7, color=[COLORS[n] for n in names],
                      edgecolor="white", linewidth=1)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width()/2, b.get_height(), f"{v:.0f}",
                        ha="center", va="bottom", fontsize=8, color="#2b2b2b")
        ax.set_xticks(range(len(names)), [n.replace(" (", "\n(") for n in names], fontsize=8)
        ax.set_title(title, fontsize=11, loc="left", color="#1d1d1d")
        _style(ax)
    fig.suptitle("Go1 in MuJoCo with the convex MPC, all maps", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_traces(name: str, layout: list[str], results, path: Path) -> None:
    """Trunk trajectories of every planner on one map, over the terrain."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    terrain, start, goal, rows, cols = mdp.load_map(layout)
    fig, ax = plt.subplots(figsize=(1.5 + 0.7*cols, 1.2 + 0.7*rows))
    ax.imshow(terrain, cmap=ListedColormap(mdp.TERRAIN_COLORS), vmin=0, vmax=3,
              extent=(0, cols*mw.TILE, 0, rows*mw.TILE))
    names = list(PLANNERS)
    for j, p in enumerate(names):
        off = (j - (len(names) - 1)/2)*0.08  # small shift so overlapping routes stay visible
        z = 5 if p == "MDP" else 3
        for r in [r for r in results if r.world == name and r.planner == p]:
            xs, ys = (np.array(v) + off for v in zip(*r.trace))
            ax.plot(xs, ys, "-", color=COLORS[p], lw=2, alpha=0.9, zorder=z,
                    label=f"{p}: {r.outcome}, {r.time:.0f} s" if r.seed == 0 else None)
            if r.outcome == "fell":
                ax.plot(xs[-1], ys[-1], "x", color="#1d1d1d", ms=12, mew=3, zorder=6)
    sx, sy = mdp.coord_grid(*start, rows)
    gx, gy = mdp.coord_grid(*goal, rows)
    ax.plot(sx, sy, "s", color="#2f6fff", ms=12)
    ax.plot(gx, gy, "*", color="#2fd96b", ms=16)
    ax.set_title(f"MuJoCo trajectories on '{name}' (x = fell)", loc="left")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def evaluate(args) -> None:
    layouts = {} if args.no_handmade else {n: mw.WORLDS[n] for n in HANDMADE if n in mw.WORLDS}
    for s in range(args.random_maps):
        layouts[f"random_{s}"] = random_layout(s)
    for name, layout in layouts.items():
        world_for(name, layout)
    if not layouts:
        sys.exit("no maps to run: drop --no-handmade or set --random-maps")
    planners = [KEYS[k] for k in args.planners]
    jobs = [(n, lay, p, seed) for n, lay in layouts.items() for p in planners
            for seed in range(args.seeds)]
    print(f"{len(jobs)} MuJoCo runs ({len(layouts)} maps x {len(planners)} planners x "
          f"{args.seeds} seeds) on {args.jobs} processes", flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            r, wall = f.result()
            results.append(r)
            print(f"  [{i}/{len(jobs)}] {r.world:10s} {r.planner:20s} seed {r.seed}: "
                  f"{r.outcome:7s} {r.time:6.1f} s sim, {wall:5.1f} s wall", flush=True)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = [r.row() for r in results]
    with (out/"sim_runs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out/"traces.json").write_text(json.dumps(
        [dict(world=r.world, planner=r.planner, seed=r.seed, outcome=r.outcome, time=r.time,
              trace=[[round(x, 3), round(y, 3)] for x, y in r.trace]) for r in results]))
    summary = summarize(results)
    table = markdown(summary, results)
    (out/"summary.md").write_text(f"# MuJoCo evaluation\n\n{len(layouts)} maps, "
                                  f"{args.seeds} seed(s) per map and planner.\n\n{table}\n")
    plot_summary(summary, out/"summary.png")
    for name in layouts:
        if name in ("path", "split", "icefield", "random_3"):
            plot_traces(name, layouts[name], results, out/f"traces_{name}.png")
    print(table.split("\n\nPer run")[0])
    print(f"\nwrote {out}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--world", default="path", help="hand-made world name (make_world.WORLDS)")
    p.add_argument("--random", type=int, metavar="SEED", help="use random map SEED instead")
    p.add_argument("--planner", choices=list(KEYS), default="mdp")
    p.add_argument("--fast", action="store_true", help="don't slow the viewer to real time")
    p.add_argument("--eval", action="store_true", help="headless comparison of all planners")
    p.add_argument("--planners", nargs="+", choices=list(KEYS), default=list(KEYS))
    p.add_argument("--random-maps", type=int, default=5)
    p.add_argument("--no-handmade", action="store_true")
    p.add_argument("--seeds", type=int, default=1, help="runs per map and planner")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--out", type=Path, default=ROOT/"results"/"sim")
    args = p.parse_args(argv)

    if args.eval:
        evaluate(args)
        return

    if args.random is not None:
        name, layout = f"random_{args.random}", random_layout(args.random)
    else:
        name, layout = args.world, mw.WORLDS[args.world]
    print("\n".join(layout))
    world = world_for(name, layout)
    terrain, start, goal, _, _ = mdp.load_map(layout)
    agent = PLANNERS[KEYS[args.planner]](terrain, start, goal)
    res = run_in_sim(world, layout, agent, viewer=True, realtime=not args.fast)
    print({k: v for k, v in res.row().items()})


if __name__ == "__main__":
    main()