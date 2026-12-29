# evolutionsim
My evolution simulator

## Rocky world

The world is a sphere with six concentric layers. From the surface inward, they are the upper crust, lower crust, upper mantle, lower mantle, upper core, and lower core. The default radius is 3,000 km. The crust is deliberately thick so you can see both layers in the cutaway.

## Run the viewer

Use Python 3.10 or newer with Tkinter installed. Run these commands from the repository directory.

```sh
python -m pip install -r requirements.txt
python main.py
```

Move the pointer over the cutaway to see the depth below the surface and highlight the corresponding layer. The rocky side shows the surface at zero depth. Press Space or click the button to switch between the cutaway and the full globe.

## Use the world in Python

The model in `world.py` uses only the standard library. Coordinates are in kilometers relative to the center.

```python
from world import World

world = World()
print(world.layer_at_depth(120).name)  # Lower crust
print(world.layer_at(0, 0, 0).name)    # Lower core
print(world.layer_at(3100, 0, 0))      # None, outside the sphere
```

To change the size of the world, edit the six thicknesses in `World.layers`. The radius is their sum. A point exactly on a shared boundary belongs to the deeper layer.
