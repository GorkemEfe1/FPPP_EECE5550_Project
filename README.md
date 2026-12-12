### Steps for setup
```sh
source <path to u virtual env>/bin/activate
mkdir go1_ws
cd go1_ws/
pip install -e ".[dev]"
unset PYTHONPATH   
pytest -q
```

## Repository structure

```text
go1_ws/
├── controller_mpc
│   ├── controller.py
│   ├── __init__.py
│   ├── model.py
│   ├── mpc.py
│   └── sim.py
├── models
│   └── go1
│       ├── assets
│       │   ├── calf.stl
│       │   ├── hip.stl
│       │   ├── thigh_mirror.stl
│       │   ├── thigh.stl
│       │   └── trunk.stl
│       ├── go1.xml
│       ├── LICENSE
│       └── worlds
│           ├── path.world.xml
│           └── test.world.xml
├── pyproject.toml
├── research
│   ├── Mit_cheetah_MPC.pdf
│   └── MPC on MiT Cheetah_notes.pdf
├── scripts
│   ├── launch_world.py
│   └── make_world.py
└── tests
    ├── test_mpc.py
    └── test_sim.py
```


### To run the map generator script
```sh
source <path to u virtual env>/bin/activate
cd go1_ws/
python scripts/make_world.py
```
### To make map changes,

Edit LAYOUT (or FRICTION, TILE) in the script.
Run python make_world.py.
Hit Reload in the viewer. It rereads the XML from disk, so you don't need to restart the viewer.

3 different terrains
normal
mud
ice

ice has the lowest mud is a bit better normal is normal.

We have an editable map, by changing the text symbols in LAYOUT, we can create any rectangle map configuration.

To launch go1 in test.world.xml **(default)**
```sh
cd go1_ws
python scripts/launch_world.py

```
To launch go1 in other world file

```sh
python scripts/launch_world.py --world models/go1/worlds/path.world.xml
```
To launch go1 with velocity (m/s)
```sh
python scripts/launch_world.py --world models/go1/worlds/path.world.xml --command 0.5
```
### MAP 

Run this script to go over the different maps obv we would have, a tester script that takes the maps and iterates through
```sh
for w in models/go1/worlds/*.world.xml; do echo "=== $w"; python scripts/launch_world.py --world "$w"; sleep 1 || break; done
```
### References

[GO1 model](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go1) \
[MIT Cheetah 3 Convex Model-Predictive Control](https://dspace.mit.edu/entities/publication/bc8c7e1e-5830-443f-a879-787947111fcf)
