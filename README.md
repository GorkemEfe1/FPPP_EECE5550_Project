To run the map script:

cd ~/Projects/cheetah_project
source mr_proj/bin/activate
python make_path_world.py
python -m mujoco.viewer --mjcf=path_world.xml

To make map changes,

Edit LAYOUT (or FRICTION, TILE) in the script.
Run python make_path_world.py.
Hit Reload in the viewer. It rereads the XML from disk, so you don't need to restart the viewer.

3 different terrains
normal
mud
ice

ice has the lowest mud is a bit better normal is normal.

We have an editable map, by changing the text symbols in LAYOUT, we can create any rectangle map configuration.

To launch go2 in **test_scene.xml**
```sh
cd go2_ws
python -m mujoco.viewer --mjcf=models/go2/test_scene.xml 
```
### References

GO1 model: [https://github.com/google-deepmind/mujoco_menagerie \](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go1)
[MIT Cheetah 3 Convex Model-Predictive Control](https://dspace.mit.edu/entities/publication/bc8c7e1e-5830-443f-a879-787947111fcf)
