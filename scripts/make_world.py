#!/usr/bin/env python3

"""
Generates friction-map worlds for the Go1

    python scripts/make_world.py            # build every world in WORLDS
    python scripts/make_world.py path       # build just one (or several: path other_map)
    python scripts/make_world.py --list     # show the available names

Row 0 of a layout is the TOP (far +y). Each character = one TILE x TILE floor tile.
  .  normal ground     m  mud      i  ice     o  obstacle (1 m cube on normal ground)
  S  start (normal)    G  goal (normal)

Random maps for the planner comparison come from scripts/random_maps.py.
"""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # repo root
ROBOT_DIR = ROOT/"models"/"go1"
WORLD_DIR = ROBOT_DIR/"worlds"

TILE = 1.0          # metres per tile
WALL_H = 0.15       # border curb height (m) so the robot can't walk off the edge

FRICTION = {        # sliding friction coefficient per tile type
    ".": 1.0,
    "S": 1.0,
    "G": 1.0,
    "m": 0.4,
    "i": 0.15,
    "o": 1.0,       # floor under an obstacle; the robot can't reach it anyway
}

COLOR = {
    ".": "0.45 0.40 0.35 1",
    "S": "0.45 0.40 0.35 1",
    "G": "0.45 0.40 0.35 1",
    "m": "0.35 0.25 0.15 1",
    "i": "0.75 0.90 1.00 1",
    "o": "0.20 0.20 0.20 1",
}

# name -> layout. Each name becomes models/go1/worlds/<name>.world.xml
WORLDS = {
    "path": [
        "...oooooo....G",
        "...oooooo.....",
        ".....iiiiii...",
        "....iiiiiiii..",
        "...iiiiiiiii..",
        "...iiiiooiii..",
        "..iiiiiiiii...",
        "..iiiiiiii....",
        "..............",
        "S.o.iiiiiiii..",
    ],
        # Mostly ice: a winding lane of normal ground, or straight across the ice.
    "icefield": [
        "iiiiiiiii....G",
        "iiioiiiii.iiii",
        "iiiiiiiii.ioii",
        "iiii......iiii",
        "iioi.iiiiiiooi",
        "iiii.iiiiiiiii",
        "i.....iioiiiii",
        "i.iiiiiiiiiiii",
        "i.iiiioiiiiiii",
        "S.iiiiiiiiiiii",
    ],
    # Obstacle walls with gaps; some gaps are icy.
    "gates": [
        "iiii.........G",
        "iiii..........",
        "oooo.oooooo.oo",
        "..............",
        "....iiiiii....",
        "oooiiooooo.ooo",
        "...ii.........",
        "..............",
        ".o.ooooo.ooooo",
        "S.......iiiiii",
    ],
    # Maze of obstacles with small ice patches.
    "maze": [
        ".....o.......G",
        ".ooo.o.ooooo..",
        ".o...o.o...o.o",
        ".o.ooo.o.o.o..",
        ".o.i...o.o.oo.",
        ".o.ooooo.o..i.",
        ".i.......oo.o.",
        ".ooooo.o..o.o.",
        "......io.o....",
        "S.oo.o...o.oo.",
    ],
    # Central obstacle block: go round the left on normal ground or the right on ice.
    "split": [
        ".............G",
        "............ii",
        "..oooooooo..ii",
        "..oooooooo..ii",
        "..oo....oo..ii",
        "..oo.ii.oo..ii",
        "..oooooooo..ii",
        "..oooooooo....",
        "..............",
        "S.......iiiiii",
    ],
}


def build_xml(name: str, layout: list[str]) -> tuple[str, tuple, tuple]:
    rows, cols = len(layout), len(layout[0])
    assert all(len(r) == cols for r in layout), f"{name}: every row must be the same length"
    bad = {ch for r in layout for ch in r} - FRICTION.keys()
    assert not bad, f"{name}: unknown tile characters {sorted(bad)}"

    W, H = cols*TILE, rows*TILE
    h = TILE/2
    tiles, start, goal = [], None, None

    for r, line in enumerate(layout):
        for c, ch in enumerate(line):
            x = (c + 0.5) * TILE
            y = (rows - 1 - r + 0.5) * TILE   # flip so row 0 is far +y
            if ch == "S":
                start = (x, y)
            if ch == "G":
                goal = (x, y)
            tiles.append(
                f'    <geom name="tile_r{r}_c{c}_{ch}" type="box" size="{h} {h} 0.05" '
                f'pos="{x:.3f} {y:.3f} -0.05" friction="{FRICTION[ch]} 0.005 0.0001" '
                # priority 2: the tile's friction wins over the foot's in a contact
                f'priority="2" rgba="{COLOR[ch]}"/>'
            )
            if ch == "o":
                tiles.append(
                    f'    <geom name="obstacle_r{r}_c{c}" type="box" size="{h} {h} {h}" '
                    f'pos="{x:.3f} {y:.3f} {h:.3f}" rgba="{COLOR[ch]}"/>'
                )
    # Border curbs (thin boxes around the rectangle)
    t = 0.05
    walls = [
        (W / 2, -t, W / 2 + 2 * t, t),
        (W / 2, H + t, W / 2 + 2 * t, t),
        (-t, H / 2, t, H / 2),
        (W + t, H / 2, t, H / 2),
    ]
    wall_xml = [
        f'    <geom name="wall_{i}" type="box" size="{sx} {sy} {WALL_H/2}" '
        f'pos="{x} {y} {WALL_H/2}" rgba="0.3 0.3 0.3 1"/>'
        for i, (x, y, sx, sy) in enumerate(walls)
    ]

    # Sites are visual markers only; they never collide.
    markers = []
    if start:
        markers.append(f'    <site name="start" type="cylinder" size="0.3 0.005" '
                       f'pos="{start[0]} {start[1]} 0.005" rgba="0.2 0.4 1 1"/>')
    if goal:
        markers.append(f'    <site name="goal" type="cylinder" size="0.3 0.005" '
                       f'pos="{goal[0]} {goal[1]} 0.005" rgba="0.2 0.9 0.3 1"/>')

    # MuJoCo resolves include and meshdir paths relative to THIS file's folder (worlds/),
    # so point back up to go1.xml and its assets. The compiler line must come after the
    # include so it overrides go1.xml's own meshdir.
    xml = f"""<mujoco model="{name}">
  <include file="../go1.xml"/>
  <compiler meshdir="../assets"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual><headlight ambient="0.4 0.4 0.4" diffuse="0.6 0.6 0.6"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.6 0.7 0.9" rgb2="0.1 0.1 0.2" width="512" height="512"/>
  </asset>
  <worldbody>
    <light pos="{W/2} {H/2} 15" dir="0 0 -1" directional="true"/>
{chr(10).join(tiles)}
{chr(10).join(wall_xml)}
{chr(10).join(markers)}
  </worldbody>
</mujoco>
"""
    return xml, (W, H, rows * cols), (start, goal)


def write_world(name: str, layout: list[str]) -> Path:
    """Build a layout and write it to models/go1/worlds/<name>.world.xml."""
    xml, _, _ = build_xml(name, layout)
    WORLD_DIR.mkdir(parents=True, exist_ok=True)
    out = WORLD_DIR / f"{name}.world.xml"
    out.write_text(xml)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", help="worlds to build (default: all)")
    p.add_argument("--list", action="store_true", help="list available world names")
    args = p.parse_args(argv)

    if args.list:
        print("\n".join(WORLDS))
        return

    names = args.names or list(WORLDS)
    unknown = [n for n in names if n not in WORLDS]
    if unknown:
        p.error(f"unknown world(s): {', '.join(unknown)}. Available: {', '.join(WORLDS)}")

    WORLD_DIR.mkdir(parents=True, exist_ok=True)
    for name in names:
        xml, (W, H, n_tiles), (start, goal) = build_xml(name, WORLDS[name])
        out = WORLD_DIR / f"{name}.world.xml"
        out.write_text(xml)
        print(f"wrote {out.relative_to(ROOT)}  ({W} m x {H} m, {n_tiles} tiles)  "
              f"start={start} goal={goal}")


if __name__ == "__main__":
    main()