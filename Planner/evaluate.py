"""
Grid-level comparison of the MDP planner and the A* baselines.

Every planner gets the same maps. Each plan is then run many times through the MDP's
stochastic step model (slip left/right, fall), so the comparison measures what happens when
the robot does not always go where it is told:

  MDP                 value-iteration policy (picks direction and speed per tile)
  A* terrain (walk)   cheapest path under the MDP's terrain costs, walking, replans after a slip
  A* terrain (fast)   same at fast speed
  A* shortest (walk)  shortest path, terrain ignored, replans after a slip

Note: under the nominal model (slip scale 1.0) the MDP is solving exactly the problem it is
scored on, so it should win on expected reward. The slip-scale runs (e.g. 1.5 = the world
is 50% more slippery than the MDP assumed) check how it holds up when its model is wrong; the
MuJoCo runs (scripts/run_planner_sim.py) check it against real physics.

    python -m Planner.evaluate                              # 30 random maps + the 5 hand-made ones
    python -m Planner.evaluate --maps 50 --episodes 500 --out results/grid
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

import Planner.AStar_Planner as astar
import Planner.MDP_Planner as mdp
import scripts.make_world as mw
from scripts.random_maps import random_layouts

ROOT = Path(__file__).resolve().parents[1]

PLANNERS = {
    "MDP": lambda t, s, g: mdp.MDPAgent(t, s, g, name="MDP"),
    "A* terrain (walk)": lambda t, s, g: astar.AStarAgent(t, s, g, "walk", "terrain"),
    "A* terrain (fast)": lambda t, s, g: astar.AStarAgent(t, s, g, "fast", "terrain"),
    "A* shortest (walk)": lambda t, s, g: astar.AStarAgent(t, s, g, "walk", "shortest"),
}
# fixed categorical order (validated palette); the colour follows the planner everywhere
COLORS = {"MDP": "#257de0", "A* terrain (walk)": "#f47230",
          "A* terrain (fast)": "#00b894", "A* shortest (walk)": "#f2a600"}
HANDMADE = ["path", "icefield", "gates", "maze", "split"]


@dataclass
class Episode:
    map: str
    planner: str
    slip_scale: float
    episode: int
    outcome: str  # "goal", "fell" or "timeout"
    steps: int
    time: float  # s, sum of TILE / speed over the steps taken
    ret: float  # undiscounted sum of MDP rewards
    ice_steps: int
    mud_steps: int
    replans: int


def rollout(agent, terrain, start, goal, rng, model=None, max_steps=None) -> dict:
    """Run one episode of `agent` through the MDP step model."""
    rows, cols = terrain.shape
    max_steps = max_steps or 4*rows*cols
    agent.reset()
    cell, steps, t, ret, ice, mud = tuple(start), 0, 0.0, 0.0, 0, 0
    outcome = "timeout"
    while steps < max_steps:
        action = agent.act(cell)
        outs = mdp.transition(cell, action, terrain, goal, rows, cols, model)
        u, acc = rng.random(), 0.0
        for p, nxt, r in outs:  # sample one outcome
            acc += p
            if u < acc:
                break
        steps += 1
        t += mw.TILE / mdp.speed[action[1]]
        ret += r
        ice += terrain[cell] == mdp.I
        mud += terrain[cell] == mdp.M
        if nxt == mdp.FALLEN:
            outcome = "fell"
            break
        cell = nxt
        if cell == goal:
            outcome = "goal"
            break
    return dict(outcome=outcome, steps=steps, time=t, ret=ret, ice_steps=int(ice),
                mud_steps=int(mud), replans=agent.replans)


def evaluate(layouts: dict[str, list[str]], episodes: int = 200, seed: int = 0,
             slip_scales=(1.0, 1.5), planners=None, progress: bool = True):
    """Returns (episode rows, planning rows)."""
    planners = planners or PLANNERS
    ep_rows, plan_rows = [], []
    for i, (name, layout) in enumerate(layouts.items()):
        terrain, start, goal, _, _ = mdp.load_map(layout)
        agents = {}
        for pname, make in planners.items():
            t0 = time.perf_counter()
            agents[pname] = make(terrain, start, goal)
            plan_rows.append(dict(map=name, planner=pname,
                                  plan_ms=(time.perf_counter() - t0)*1e3))
        for scale in slip_scales:
            model = mdp.scaled_uncertainty(scale)
            for pname, agent in agents.items():
                rng = np.random.default_rng([seed, i, int(scale*100)])  # same per planner
                for e in range(episodes):
                    r = rollout(agent, terrain, start, goal, rng, model)
                    ep_rows.append(asdict(Episode(name, pname, scale, e, **r)))
        if progress:
            print(f"  [{i + 1}/{len(layouts)}] {name}", flush=True)
    return ep_rows, plan_rows


def summarize(ep_rows, plan_rows, per_map: bool = False) -> list[dict]:
    """One row per (slip scale, planner), averaged over all maps and episodes
    (per_map=True: one row per (slip scale, map, planner))."""
    plan_ms = defaultdict(list)
    for r in plan_rows:
        plan_ms[(r["map"], r["planner"]) if per_map else r["planner"]].append(r["plan_ms"])
    groups = defaultdict(list)
    for r in ep_rows:
        groups[(r["slip_scale"], r["map"] if per_map else None, r["planner"])].append(r)
    out = []
    for (scale, mname, pname), rows in groups.items():
        ok = [r for r in rows if r["outcome"] == "goal"]
        out.append(dict(
            slip_scale=scale, **({"map": mname} if per_map else {}), planner=pname,
            episodes=len(rows),
            success=np.mean([r["outcome"] == "goal" for r in rows]),
            fell=np.mean([r["outcome"] == "fell" for r in rows]),
            timeout=np.mean([r["outcome"] == "timeout" for r in rows]),
            time_to_goal=np.mean([r["time"] for r in ok]) if ok else np.nan,
            ret=np.mean([r["ret"] for r in rows]),
            ice_steps=np.mean([r["ice_steps"] for r in rows]),
            replans=np.mean([r["replans"] for r in rows]),
            plan_ms=np.mean(plan_ms[(mname, pname) if per_map else pname]),
        ))
    return out


def per_map_success(ep_rows) -> dict:
    """{(scale, map, planner): success rate} for paired, map-by-map comparisons."""
    acc = defaultdict(list)
    for r in ep_rows:
        acc[(r["slip_scale"], r["map"], r["planner"])].append(r["outcome"] == "goal")
    return {k: float(np.mean(v)) for k, v in acc.items()}


def head_to_head(ep_rows, base="MDP") -> list[dict]:
    """On how many maps the base planner's success rate beats / ties / loses to each other."""
    s = per_map_success(ep_rows)
    scales = sorted({k[0] for k in s})
    maps = sorted({k[1] for k in s})
    others = sorted({k[2] for k in s} - {base})
    out = []
    for scale in scales:
        for o in others:
            d = [s[(scale, m, base)] - s[(scale, m, o)] for m in maps]
            out.append(dict(slip_scale=scale, versus=o, maps=len(maps),
                            better=sum(x > 0.005 for x in d), tie=sum(abs(x) <= 0.005 for x in d),
                            worse=sum(x < -0.005 for x in d)))
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def markdown_table(summary, h2h) -> str:
    lines = ["| slip scale | planner | success | fell | timeout | time to goal (s) | "
             "mean reward | ice tiles | replans | plan time (ms) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        lines.append(f"| {r['slip_scale']:.1f} | {r['planner']} | {r['success']:.1%} | "
                     f"{r['fell']:.1%} | {r['timeout']:.1%} | {r['time_to_goal']:.1f} | "
                     f"{r['ret']:.1f} | {r['ice_steps']:.2f} | {r['replans']:.2f} | "
                     f"{r['plan_ms']:.2f} |")
    lines += ["", "MDP success rate vs each baseline, map by map (better / tie / worse):", "",
              "| slip scale | versus | better | tie | worse |", "|---|---|---|---|---|"]
    for r in h2h:
        lines.append(f"| {r['slip_scale']:.1f} | {r['versus']} | {r['better']} | {r['tie']} | "
                     f"{r['worse']} |")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------ plots
def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#9c9c9c")
    ax.spines["bottom"].set_color("#9c9c9c")
    ax.tick_params(colors="#4a4a4a", labelsize=9)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def plot_summary(summary, path: Path) -> None:
    """Success rate, fall rate and time to goal per planner, one panel each, grouped by
    slip scale. Every bar carries its value label."""
    import matplotlib.pyplot as plt

    scales = sorted({r["slip_scale"] for r in summary})
    names = [p for p in PLANNERS if any(r["planner"] == p for r in summary)]
    get = {(r["slip_scale"], r["planner"]): r for r in summary}
    metrics = [("success", "Reached the goal", True), ("fell", "Fell", True),
               ("time_to_goal", "Time to goal when reached (s)", False)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    width = 0.8 / len(names)
    x = np.arange(len(scales))
    for ax, (key, title, pct) in zip(axes, metrics):
        for j, p in enumerate(names):
            vals = [get[(s, p)][key] for s in scales]
            vals = [v*100 for v in vals] if pct else vals
            bars = ax.bar(x + (j - (len(names) - 1)/2)*width, vals, width*0.92,
                          color=COLORS[p], label=p, edgecolor="white", linewidth=1)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width()/2, b.get_height(),
                        f"{v:.0f}%" if pct else f"{v:.0f}", ha="center", va="bottom",
                        fontsize=7.5, color="#2b2b2b")
        ax.set_xticks(x, [f"slip x{s:g}" + ("\n(MDP's own model)" if s == 1 else "\n(world more slippery)"
                                             if s > 1 else "\n(world less slippery)")
                          for s in scales])
        ax.set_title(title, fontsize=11, color="#1d1d1d", loc="left")
        if pct:
            ax.set_ylim(0, 105 if key == "success" else None)
            ax.set_ylabel("% of episodes", color="#4a4a4a")
        else:
            ax.set_ylabel("seconds", color="#4a4a4a")
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(names), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_example(name: str, layout: list[str], path: Path) -> None:
    """MDP policy (arrows + nominal path) next to the A* paths on one map."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    terrain, start, goal, _, _ = mdp.load_map(layout)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(2 + 1.1*terrain.shape[1], 1.5 + 0.55*terrain.shape[0]))
    policy, V, _, _ = mdp.plan(terrain, goal)
    mdp.plot_policy(terrain, start, goal, policy, V, ax=a1,
                    title=f"MDP policy on '{name}' (arrow length = speed)")
    a2.imshow(terrain, cmap=ListedColormap(mdp.TERRAIN_COLORS), vmin=0, vmax=3)
    offsets = {"A* terrain (walk)": -0.12, "A* terrain (fast)": 0.0, "A* shortest (walk)": 0.12}
    for p, off in offsets.items():
        agent = PLANNERS[p](terrain, start, goal)
        rs, cs = zip(*agent.path)
        a2.plot(np.array(cs) + off, np.array(rs) + off, "-", color=COLORS[p], lw=2.2, label=p)
    a2.plot(start[1], start[0], "s", color="#2f6fff", ms=12)
    a2.plot(goal[1], goal[0], "*", color="#2fd96b", ms=16)
    a2.set_title(f"A* paths on '{name}'")
    a2.set_xticks([])
    a2.set_yticks([])
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--maps", type=int, default=30, help="number of random maps")
    p.add_argument("--seed", type=int, default=0, help="first random-map seed")
    p.add_argument("--episodes", type=int, default=300, help="episodes per map and planner")
    p.add_argument("--slip-scales", type=float, nargs="+", default=[1.0, 1.5])
    p.add_argument("--no-handmade", action="store_true", help="skip the 5 hand-made maps")
    p.add_argument("--out", type=Path, default=ROOT/"results"/"grid")
    args = p.parse_args(argv)

    layouts = {} if args.no_handmade else {n: mw.WORLDS[n] for n in HANDMADE if n in mw.WORLDS}
    layouts |= random_layouts(args.maps, args.seed)
    print(f"evaluating {len(PLANNERS)} planners on {len(layouts)} maps, "
          f"{args.episodes} episodes each, slip scales {args.slip_scales}")
    ep_rows, plan_rows = evaluate(layouts, args.episodes, args.seed, tuple(args.slip_scales))
    summary = summarize(ep_rows, plan_rows)
    h2h = head_to_head(ep_rows)

    out = args.out
    write_csv(out/"per_map.csv", summarize(ep_rows, plan_rows, per_map=True))
    write_csv(out/"summary.csv", summary)
    write_csv(out/"head_to_head.csv", h2h)
    table = markdown_table(summary, h2h)
    (out/"summary.md").write_text(f"# Grid evaluation\n\n{len(layouts)} maps "
                                  f"({', '.join(list(layouts)[:6])}, ...), {args.episodes} "
                                  f"episodes per map, planner and slip scale.\n\n{table}\n")
    plot_summary(summary, out/"summary.png")
    for name in ("path", "random_0"):
        if name in layouts:
            plot_example(name, layouts[name], out/f"example_{name}.png")
    print(table)
    print(f"\nwrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}/")


if __name__ == "__main__":
    main()
