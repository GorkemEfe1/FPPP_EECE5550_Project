"""
MDP path planner for the Go1 friction maps.

State   one grid cell (plus a terminal FALLEN state).
Action  (direction, speed): 4 directions x 3 speeds.
Model   the robot moves the intended way, drifts left/right, or falls, with probabilities that
        depend on the terrain it is standing on and the speed (see `uncertainty`). Moving into
        an obstacle or the map edge leaves the robot where it is.
Reward  -(time to cross the tile) - terrain penalty per step, +100 at the goal, -100 for a fall.

Solved with value iteration; the policy is greedy in the converged values.

Run from the repo root:
    python -m Planner.MDP_Planner                 # plan on the "path" world and print the policy
    python -m Planner.MDP_Planner maze --plot
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import scripts.make_world as mw

# terrain codes
norm, M, I, OBS = 0, 1, 2, 3
TERRAIN_NAMES = {norm: "normal", M: "mud", I: "ice", OBS: "obstacle"}
TILE_CODES = {".": norm, "S": norm, "G": norm, "m": M, "i": I, "o": OBS}


def load_map(layout):
    """Text layout -> (terrain, start, goal, rows, cols). terrain holds the codes above."""
    map_array = np.array([list(row) for row in layout])
    bad = set(np.unique(map_array)) - TILE_CODES.keys()
    if bad:
        raise ValueError(f"unknown tile characters {sorted(bad)}")
    start = tuple(int(v) for v in np.argwhere(map_array == "S")[0])
    goal = tuple(int(v) for v in np.argwhere(map_array == "G")[0])
    terrain = np.vectorize(TILE_CODES.get)(map_array).astype(int)
    rows, cols = map_array.shape
    return terrain, start, goal, rows, cols


def coord_grid(row, col, rows):
    """Cell -> world (x, y) of the tile centre, in metres."""
    x = (col + .5)*mw.TILE
    y = (rows - 1 - row + .5)*mw.TILE
    return x, y


def robot_pos(x, y, rows):
    """World (x, y) in metres -> the cell under it."""
    col = int(np.floor(x/mw.TILE))
    row = rows - 1 - int(np.floor(y/mw.TILE))
    return row, col


# MDP

Goal_Reward = 100
Fall_Reward = -100
FALLEN = "fallen"

direction = {"up": (-1, 0),
             "down": (1, 0),
             "left": (0, -1),
             "right": (0, 1)}

drift = {"up": ("left", "right"), "down": ("right", "left"),
         "left": ("down", "up"), "right": ("up", "down")}

speed = {"slow": 0.2,
         "walk": 0.4,
         "fast": 0.6}

actions = [(d, s) for d in direction for s in speed]


def next_cell(row, col, d, rows, cols, terrain=None):
    """The cell reached by one step in direction d. The map edge and obstacles block the
    move, leaving the robot where it is."""
    dr, dc = direction[d]
    nr = min(max(row + dr, 0), rows - 1)
    nc = min(max(col + dc, 0), cols - 1)
    if terrain is not None and terrain[nr, nc] == OBS:
        return row, col
    return nr, nc


# sets uncertainty values based on terrain and speed
uncertainty = {
    norm: {"slow": {"intended": .98, "drift left": .01, "drift right": .01, "fall": 0},
           "walk": {"intended": .98, "drift left": .01, "drift right": .01, "fall": 0},
           "fast": {"intended": .96, "drift left": .02, "drift right": .02, "fall": 0}},
    M: {"slow": {"intended": .9, "drift left": .05, "drift right": .05, "fall": 0},
        "walk": {"intended": .85, "drift left": .07, "drift right": .07, "fall": .01},
        "fast": {"intended": .8, "drift left": .09, "drift right": .09, "fall": .02}},
    I: {"slow": {"intended": .78, "drift left": .1, "drift right": .1, "fall": .02},
        "walk": {"intended": .7, "drift left": .12, "drift right": .12, "fall": .06},
        "fast": {"intended": .55, "drift left": .17, "drift right": .17, "fall": .11}},
}

# check to make sure all probabilities add up to one
for _t, _speeds in uncertainty.items():
    for _s, _outcomes in _speeds.items():
        assert np.isclose(sum(_outcomes.values()), 1), f"terrain {_t} speed {_s} does not sum to 1"


def scaled_uncertainty(scale: float) -> dict:
    """A copy of `uncertainty` with drift and fall probabilities multiplied by `scale`
    (the intended-move probability takes up the difference). Used to test planners when the
    real world is more (scale > 1) or less slippery than the model they planned with."""
    out = {}
    for t, speeds in uncertainty.items():
        out[t] = {}
        for s, u in speeds.items():
            bad = {k: min(v*scale, 1.0) for k, v in u.items() if k != "intended"}
            total = sum(bad.values())
            if total > 1:
                bad = {k: v/total for k, v in bad.items()}
                total = 1.0
            out[t][s] = {"intended": 1.0 - total, **bad}
    return out


# reward function
def reward(t, s):
    rw = -mw.TILE / speed[s]
    if t == norm:
        rw = rw
    elif t == M:
        rw = rw - 2
    elif t == I:
        rw = rw - 5
    return rw


# transition function that defines the reward from the next cell
def transition(cell, action, terrain, goal, rows, cols, model=None):
    """[(probability, next_state, reward)] for taking `action` in `cell`."""
    model = uncertainty if model is None else model
    row, col = cell
    d, s = action
    t = terrain[row, col]
    u = model[t][s]
    rw = reward(t, s)
    left_d, right_d = drift[d]
    out = []
    for p, dd in ((u["intended"], d), (u["drift left"], left_d), (u["drift right"], right_d)):
        nxt = next_cell(row, col, dd, rows, cols, terrain)
        out.append((p, nxt, rw + Goal_Reward if nxt == goal else rw))
    out.append((u["fall"], FALLEN, rw + Fall_Reward))
    return out


# determines if the robots state is terminal
def is_terminal(state, goal):
    return state == goal or state == FALLEN


# Value iteration

def _tables(terrain, goal, rows, cols, model=None):
    """Transition model as arrays over (action, cell, outcome) for fast value iteration.
    Next-state index rows*cols stands for FALLEN, whose value is always 0."""
    n = rows*cols
    nA = len(actions)
    P = np.zeros((nA, n, 4))
    R = np.zeros((nA, n, 4))
    NXT = np.full((nA, n, 4), n)
    for row in range(rows):
        for col in range(cols):
            i = row*cols + col
            if terrain[row, col] == OBS or (row, col) == goal:
                continue
            for a, action in enumerate(actions):
                for k, (p, nxt, r) in enumerate(transition((row, col), action, terrain, goal,
                                                           rows, cols, model)):
                    P[a, i, k], R[a, i, k] = p, r
                    if nxt != FALLEN:
                        NXT[a, i, k] = nxt[0]*cols + nxt[1]
    return P, R, NXT


def _q_values(V, P, R, NXT, discount):
    Vx = np.append(V.ravel(), 0.0)  # FALLEN = 0
    return (P*(R + discount*Vx[NXT])).sum(axis=2)  # (actions, cells)


def value_iteration(terrain, goal, rows, cols, discount=.99, stop_t=.001, model=None):
    """Returns (V, sweeps). Goal, FALLEN and obstacle cells keep value 0."""
    P, R, NXT = _tables(terrain, goal, rows, cols, model)
    active = (terrain.ravel() != OBS)
    active[goal[0]*cols + goal[1]] = False
    V = np.zeros(rows*cols)
    sweeps = 0
    while True:
        new = np.where(active, _q_values(V, P, R, NXT, discount).max(axis=0), 0.0)
        change = np.abs(new - V).max()
        V = new
        sweeps += 1
        if change < stop_t:
            break
    return V.reshape(rows, cols), sweeps


def value_iteration_reference(terrain, goal, rows, cols, discount=.99, stop_t=.001):
    """The original loop-based value iteration, kept to check the fast version in tests."""
    V = np.zeros((rows, cols))
    sweeps = 0
    while True:
        change = 0
        for row in range(rows):
            for col in range(cols):
                if is_terminal((row, col), goal) or terrain[row, col] == OBS:
                    continue
                values = []
                for action in actions:
                    total = 0
                    for p, next_state, r in transition((row, col), action, terrain, goal, rows, cols):
                        next_value = 0 if next_state == FALLEN else V[next_state]
                        total += p * (r + discount * next_value)
                    values.append(total)
                best = max(values)
                change = max(change, abs(best - V[row, col]))
                V[row, col] = best
        sweeps += 1
        if change < stop_t:
            break
    return V, sweeps


def policy_extraction(V, terrain, goal, rows, cols, discount=.99, model=None):
    """Greedy policy {cell: (direction, speed)} for every free, non-goal cell."""
    P, R, NXT = _tables(terrain, goal, rows, cols, model)
    best = _q_values(V, P, R, NXT, discount).argmax(axis=0)
    policy = {}
    for row in range(rows):
        for col in range(cols):
            if is_terminal((row, col), goal) or terrain[row, col] == OBS:
                continue
            policy[(row, col)] = actions[best[row*cols + col]]
    return policy


def plan(terrain, goal, discount=.99, stop_t=.001):
    """Value iteration + policy extraction. Returns (policy, V, sweeps, seconds)."""
    t0 = time.perf_counter()
    rows, cols = terrain.shape
    V, sweeps = value_iteration(terrain, goal, rows, cols, discount, stop_t)
    policy = policy_extraction(V, terrain, goal, rows, cols, discount)
    return policy, V, sweeps, time.perf_counter() - t0


def greedy_path(policy, terrain, start, goal):
    """Cells visited if every step goes the intended way (the policy's 'nominal' path)."""
    rows, cols = terrain.shape
    cell, path = tuple(start), [tuple(start)]
    for _ in range(rows*cols):
        if cell == goal or cell not in policy:
            break
        cell = next_cell(*cell, policy[cell][0], rows, cols, terrain)
        if cell in path:
            break  # the policy would loop without slipping; stop drawing
        path.append(cell)
    return path


class MDPAgent:
    """Follows a precomputed MDP policy: act(cell) -> (direction, speed)."""

    def __init__(self, terrain, start, goal, name="MDP (value iteration)", **kw):
        self.name = name
        self.goal = goal
        self.policy, self.V, self.sweeps, self.plan_time = plan(terrain, goal, **kw)
        self.replans = 0

    def reset(self):
        pass

    def act(self, cell):
        return self.policy[cell]


def plot_policy(terrain, start, goal, policy, V=None, ax=None, title="MDP policy"):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    if ax is None:
        _, ax = plt.subplots(figsize=(1 + 0.6*terrain.shape[1], 1 + 0.6*terrain.shape[0]))
    ax.imshow(terrain, cmap=ListedColormap(TERRAIN_COLORS), vmin=0, vmax=3)
    size = {"slow": 0.2, "walk": 0.3, "fast": 0.4}
    for (r, c), (d, s) in policy.items():
        dr, dc = direction[d]
        L = size[s]
        ax.arrow(c - dc*L/2, r - dr*L/2, dc*L, dr*L, head_width=0.15, head_length=0.1,
                 length_includes_head=True, color="#1d1d1d", lw=0.8)
    path = greedy_path(policy, terrain, start, goal)
    rs, cs = zip(*path)
    ax.plot(cs, rs, "-", color="#d6336c", lw=2, alpha=0.8)
    ax.plot(start[1], start[0], "s", color="#2f6fff", ms=12)
    ax.plot(goal[1], goal[0], "*", color="#2fd96b", ms=16)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


# normal, mud, ice, obstacle
TERRAIN_COLORS = ["#8a7e70", "#6b4a2b", "#bfe6ff", "#2b2b2b"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("world", nargs="?", default="path", help="name in make_world.WORLDS")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--save", help="save the plot to this file")
    args = p.parse_args(argv)

    terrain, start, goal, rows, cols = load_map(mw.WORLDS[args.world])
    policy, V, sweeps, secs = plan(terrain, goal)
    print(f"value iteration: {sweeps} sweeps, {secs*1e3:.1f} ms; V(start) = {V[start]:.2f}")
    print("nominal path:", " ".join(f"{c}:{policy[c][0][0]}{policy[c][1][0]}"
                                    for c in greedy_path(policy, terrain, start, goal)[:-1]))
    if args.plot or args.save:
        import matplotlib.pyplot as plt
        plot_policy(terrain, start, goal, policy, V, title=f"MDP policy on '{args.world}'")
        if args.save:
            plt.savefig(args.save, dpi=150, bbox_inches="tight")
        else:
            plt.show()


if __name__ == "__main__":
    main()
