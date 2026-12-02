"""
Generates path_world.xml: a flat rectangular friction map for path planning.
Edit LAYOUT / FRICTION and rerun:  python make_path_world.py

Row 0 of LAYOUT is the TOP (far +y). Each character = one TILE x TILE floor tile.
  .  normal ground     i  ice     m  mud
  S  start (normal)    G  goal (normal)
"""

TILE = 1.0          # metres per tile
WALL_H = 0.15       # border curb height (m) so the robot can't walk off the edge

FRICTION = {        # sliding friction coefficient per tile type
    ".": 1.0,
    "S": 1.0,
    "G": 1.0,
    "m": 0.4,
    "i": 0.05,
}

COLOR = {
    ".": "0.45 0.40 0.35 1",
    "S": "0.45 0.40 0.35 1",
    "G": "0.45 0.40 0.35 1",
    "m": "0.35 0.25 0.15 1",
    "i": "0.75 0.90 1.00 1",
}

LAYOUT = [
    "...mmmmmm....G",
    "...mmmmmm.....",
    ".....iiiiii...",
    "....iiiiiiii..",
    "...iiiiiiiii..",
    "...iiiimmiii..",
    "..iiiiiiiii...",
    "..iiiiiiii....",
    "..............",
    "S...iiiiiiii..",
]


def main():
    rows, cols = len(LAYOUT), len(LAYOUT[0])
    assert all(len(r) == cols for r in LAYOUT), "every LAYOUT row must be the same length"

    W, H = cols * TILE, rows * TILE
    h = TILE / 2
    tiles, start, goal = [], None, None

    for r, line in enumerate(LAYOUT):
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
                f'priority="1" rgba="{COLOR[ch]}"/>'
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

    # Visual-only markers: contype/conaffinity 0 = no collisions
    markers = []
    if start:
        markers.append(f'    <site name="start" type="cylinder" size="0.3 0.005" '
                       f'pos="{start[0]} {start[1]} 0.005" rgba="0.2 0.4 1 1"/>')
    if goal:
        markers.append(f'    <site name="goal" type="cylinder" size="0.3 0.005" '
                       f'pos="{goal[0]} {goal[1]} 0.005" rgba="0.2 0.9 0.3 1"/>')

    xml = f"""<mujoco model="path_world">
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
    with open("path_world.xml", "w") as f:
        f.write(xml)
    print(f"wrote path_world.xml  ({W} m x {H} m, {rows*cols} tiles)")
    print(f"start = {start}   goal = {goal}")


if __name__ == "__main__":
    main()
