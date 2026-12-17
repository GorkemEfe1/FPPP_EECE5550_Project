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
│           └── test.world.xml
├── path_planner
│   ├── astar.py
│   ├── evaluate.py
│   ├── follow.py
│   ├── mdp.py
├── pyproject.toml
├── scripts
│   ├── launch_world.py
│   └── make_world.py
│   ├── random_maps.py
│   └── run_planner_sim.py
└── tests
    ├── test_astar.py
    ├── test_evaluate.py
    ├── test_follow.py
    ├── test_mpc.py
    ├── test_random_maps.py
    └── test_sim.py

```


### To run the map generator script
```sh
source <path to your virtual env>/bin/activate
cd go1_ws/

# build the map world files
python scripts/make_world.py
python scripts/random_maps.py --n 5 --write

# planners on a map
python -m path_planner.mdp maze --plot
python -m path_planner.astar maze --plot                 # normal A*, all three speeds
python -m path_planner.astar maze --cost terrain --plot  # terrain-aware A*
python -m path_planner.astar maze --cost risk --plot     # risk-aware A*

# watch a planner drive the robot in MuJoCo
python scripts/run_planner_sim.py --world split --planner mdp
python scripts/run_planner_sim.py --random 2 --planner astar-slow
#   planners: mdp
#             astar-slow | astar-walk | astar-fast
#             astar-terrain-slow | astar-terrain-walk | astar-terrain-fast
#             astar-risk

# full comparisons between all 8 planners
python -m path_planner.evaluate --maps 30 --episodes 300           
python scripts/run_planner_sim.py --eval --random-maps 5 --seeds 3 
```

To launch go1 in test.world.xml **(default)**
```sh
cd go1_ws
python scripts/launch_world.py
```

To launch go1 in other world file
```sh
python scripts/launch_world.py --world models/go1/worlds/<world file>
```

To launch go1 with velocity (m/s)
```sh
python scripts/launch_world.py --world models/go1/worlds/<world file> --command 0.5
```

### References

[GO1 model](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go1) \
[MIT Cheetah 3 Convex Model-Predictive Control](https://dspace.mit.edu/entities/publication/bc8c7e1e-5830-443f-a879-787947111fcf)
