# MDP Path Planner for MIT Cheetah

import scripts.make_world as mw
import numpy as np
import matplotlib.pyplot as plt

# creates the map array and defines the individual variables
def load_map(layout):
    map_array = np.array([list(row) for row in layout])
    obs = (map_array == "o").astype(int)
    start = tuple(np.argwhere(map_array == "S")[0])
    goal = tuple(np.argwhere(map_array == "G")[0])
    ice = (map_array == "i").astype(int)
    ground = np.isin(map_array, [".", "S", "G"]).astype(int)

    #build terrain
    terrain = norm*ground + O*obs + I*ice

    #define rows and cols
    rows, cols = map_array.shape

    return terrain, start, goal, rows, cols

# map code
norm, O, I = 0, 1, 2


def coord_grid(row, col, rows):
    x = (col + .5)*mw.TILE
    y = (rows - 1 - row + .5)*mw.TILE
    return x,y

def robot_pos(x, y, rows):
    col = int(np.floor(x//mw.TILE))
    row = rows -1 - int(np.floor(y//mw.TILE))
    return row,col


#MDP

Goal_Reward = 100
Fall_Reward = -100
FALLEN ="fallen"

direction = { "up": (-1, 0),
              "down": (1, 0),
              "left": (0, -1),
              "right": (0, 1)}

drift = {"up": ("left", "right"), "down": ("right", "left"),
         "left":("down", "up"), "right":("up", "down")}

speed = { "slow": 0.2,
          "walk": 0.4,
          "fast": 0.6}

actions = []
for d in direction:
    for s in speed:
        actions.append((d,s,))
print(actions)

# takes the current cell and direction and outputs the next cell
def next_cell(row, col, d, rows, cols, terrain):
    dr, dc = direction[d]
    nr = min(max(row + dr, 0), rows - 1)
    nc = min(max(col + dc, 0), cols - 1)
    if terrain[nr,nc] == O:
        return (row, col)
    return nr, nc

# sets uncertainty values based on terrain and speed
uncertainty = { norm:{"slow":{"intended": .98, "drift left": .01, "drift right": .01, "fall": 0},
"walk": {"intended": .98, "drift left": .01, "drift right": .01,  "fall": 0},
"fast": {"intended": .96, "drift left": .02, "drift right": .02,"fall": 0}, },
I:{"slow":{"intended": .78, "drift left": .1, "drift right": .1, "fall": .02},
"walk": {"intended": .7, "drift left": .12, "drift right": .12, "fall": .06},
"fast": {"intended": .55, "drift left": .17, "drift right": .17, "fall": .11},}
}

# check to make sure all probabilities add up to one
for t, speeds in uncertainty.items():
    for s, outcomes in speeds.items():
        total = sum(outcomes.values())
        if not np.isclose(total, 1):
            print(f"Error Total not 1 it is{total} because of terrain {t} and speed {s}")

#reward function
def reward( t, s):
    rw = -mw.TILE / speed[s]
    if t == norm:
        rw = rw
    elif t == I:
        rw = rw - 5
    return rw

# transistion function that defines the reward from the next cell
def transition(cell, action, terrain, goal, rows, cols):
    row, col = cell
    d, s = action
    t = terrain[row,col]
    u = uncertainty[t][s]
    rw = reward(t, s)
    left_d, right_d = drift[d]
    nr, nc = next_cell(row, col, d, rows, cols, terrain)
    nrl, ncl = next_cell(row, col, left_d, rows, cols, terrain)
    nrr, ncr = next_cell(row, col, right_d, rows, cols, terrain)

    if (nr,nc) == goal:
        rint = rw + Goal_Reward
    else:
        rint = rw

    if (nrl, ncl) == goal:
        rleft = rw + Goal_Reward
    else:
        rleft = rw

    if (nrr, ncr) == goal:
        rright = rw + Goal_Reward
    else:
        rright = rw
    return [(u["intended"], (nr, nc), rint),
            (u["drift left"], (nrl, ncl), rleft),
            (u["drift right"], (nrr, ncr), rright),
            (u["fall"], FALLEN, rw + Fall_Reward)]

# determines if the robots state is terminal
def is_terminal(state, goal):
    if state == goal or state == FALLEN:
        return True
    else:
        return False

# Value iteration

def value_iteration(terrain, goal, rows, cols, discount = .99, stop_t = .001):
    V = np.zeros((rows, cols))
    sweeps = 0
    while True:
        change = 0
        for row in range(rows):
            for col in range(cols):
                if is_terminal((row, col), goal) or terrain[row, col] == O:
                    continue
                else:
                    values = []
                    for action in actions:
                        outcomes = transition((row,col), action, terrain, goal, rows, cols)
                        total = 0
                        for p, next_state, r in outcomes:
                            if next_state == FALLEN:
                                next_value = 0
                            else:
                                next_value = V[next_state]
                            total += p * (r + discount * next_value)
                        values.append(total)
                    best = max(values)
                    change = max(change, abs(best - V[row,col]))
                    V[row,col] = best

        sweeps +=1
        if change < stop_t:
            break
    return V, sweeps

def policy_extraction(V, terrain, goal, rows, cols, discount = .99):
    policy = {}
    for row in range(rows):
        for col in range(cols):
            if is_terminal((row, col), goal) or terrain[row, col] == O:
                continue
            values = []
            for action in actions:
                outcomes = transition((row, col), action, terrain, goal, rows, cols)
                total = 0
                for p, next_state, r in outcomes:
                    if next_state == FALLEN:
                        next_value = 0
                    else:
                        next_value = V[next_state]
                    total += p * (r + discount * next_value)
                values.append(total)
            best_index = values.index(max(values))
            policy[(row, col)] = actions[best_index]
    return policy





#check
for name, layout in mw.WORLDS.items():
    if not name.startswith("random"):
        continue
    terrain, start, goal, rows, cols = load_map(layout)
    V, sweeps = value_iteration(terrain, goal, rows, cols)
    policy = policy_extraction(V, terrain, goal, rows, cols)
    print(sweeps, V[start], len(policy), policy[start])