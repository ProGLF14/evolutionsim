# evolutionsim
My evolution simulator

## Rocky world

The world has a 3,000 km reference radius and a rocky surface with basins, plateaus, and mountain ranges. The terrain comes from 3D noise sampled on a sphere. The default seed of 42 produces elevations from about −6,958 m to +7,584 m. Change `World(seed=42)` to another nonnegative integer seed to generate a different landscape.

Water initially fills basins up to zero elevation. Small enclosed pools become low coastal plains. The land and seabed are bare reddish-brown rock. The six layers run from the upper crust through the lower crust, upper mantle, lower mantle, upper core, and lower core. Terrain changes the thickness of the upper crust. The deeper boundaries stay spherical.

## Rain and surface water

Cloud bands drift around the planet at 5 km above the reference radius. Rain wets and darkens the rock, collects in depressions, and drains downhill. Water evaporates at up to 0.8 mm per simulated hour. Rain falling on the ocean and runoff reaching it raise sea level. The orbit view shows the change in sea level in millimeters.

The model advances 15 simulated minutes per second on a 256 × 129 grid. It uses a prescribed rainfall field of up to 30 mm/h. The atmosphere supplies rain and receives evaporated water without tracking its own water inventory. The grid stores average surface water depths. The close-up puddles and ripples show that water at finer scales.

## Run the viewer

Use Python 3.10 or newer and a graphics driver with OpenGL 3.3 support. Run these commands from the repository directory.

```sh
python -m pip install -r requirements.txt
python main.py
```

Drag with the left mouse button to rotate the globe. Point at a spot and scroll in to approach it. The viewer adds finer rock detail close to the ground.

Over water, keep scrolling in to dive toward the seabed. Hold the **right mouse button** underwater to look up at the surface, then release to look down. Scroll out to rise. Press **R** to reset the view.

The bottom readout shows the coordinates and ground elevation or total water depth at the pointer. The top readout shows the camera's depth below the water surface during a dive. The viewer uses clear water and extra lighting so the seabed remains visible at depth.

## Free camera

Zoom to within 40 km of the ground or seabed, then press **F**. The camera can fly through the water surface and stays between 10 m and 40 km above the rock.

- Move the mouse to look around. You can turn a full circle and look straight up or down.
- Use **W/S** to fly forward or backward along your line of sight and **A/D** to move sideways.
- Use **Q/E** to descend or rise, or use **Ctrl/Space**.
- Scroll to adjust the flight speed. Hold **Shift** for four times the displayed speed.
- Press **F** or **Esc** to return to the globe view at your current location. Press **R** to reset the view.

## Hydrothermal vents

Press **V** to visit the nearest underwater vent field. Press **V** again to move to the next field. The readout shows the number of outlets and the selected vent's source depth, temperature, flow in liters per second, and heat output in megawatts. Press **F** to fly around the chimneys or **M** to inspect the hot fluid at the outlet.

The simulation places heat sources in the lower mantle, between the base of the upper mantle and the top of the core. On the default world these boundaries are 750 and 1,800 km below the reference radius. The probability of a source rises linearly toward the core. A conduit connects each source to a submerged outlet on the seabed. Each field has at most ten outlets. The separation between fields prevents any 100-yard-radius circle from containing more than ten.

Each vent continuously releases heat and fluid containing sulfide, iron, and silica. The local mixing model spreads the plume as it rises and dilutes the dissolved chemicals and heat with distance. The microscope reports temperature in °C and concentrations in mg/L at its focal point. The source depths and flow rates are simulation parameters.

## Microscope

Point at a location and keep scrolling in past the close-up view, or press **M** to jump directly to a 1 mm field of view. In free camera mode, **M** selects the rock under the center of the view, or the ground below you when looking away from the surface.

Scroll down to a field width of 10 µm and drag to pan. The scale bar shows the distance across the sample. Use **E** to raise the focal plane into water and **Q** to move it back toward the rock. Press **M** or **Esc** to return to the same location in the globe view.

The microscope draws procedural mineral grains and suspended particles. It uses the selected surface location, local offsets in meters, and height above the bed as coordinates for future life. The world currently contains no cells.

## Use the world in Python

Coordinates are in kilometers relative to the center. The positive Y axis points north and the positive Z axis points toward the equator at zero longitude.

```python
from world import World

world = World(seed=42)
world.advance(1)                          # One second of viewing, 15 simulated minutes
print(world.water_cycle.at((0, 0, 1)))     # Rain in mm/h and retained water in mm
print(world.terrain.elevation_at(0, 0, 1))  # Elevation in km
print(world.water_depth_km(0, 0, 1))       # Ocean depth or rainwater depth in km
vent = world.vents[0]
print(vent.source_depth_km, vent.heat_kw, vent.chemicals_g_s)
print(world.vent_field.sample(vent.direction, vent.height_m))  # Fluid at the mouth
print(world.gravity_at(0, 0, 3000))         # Acceleration vector in m/s²
print(world.layer_at_depth(120).name)  # Lower crust
print(world.layer_at(0, 0, 0).name)    # Lower core
print(world.layer_at(3100, 0, 0))      # None, outside the sphere
```

The reference radius is the sum of the six thicknesses in `World.layers`. The `layer_at_depth` method measures depth from that radius. The `layer_at` method accounts for terrain and returns `None` above the local surface. A shared boundary belongs to the deeper layer.

Gravity points toward the center. At zero elevation it is 12.748645 m/s², or 1.3 times [standard Earth gravity](https://physics.nist.gov/cgi-bin/cuu/Value?gn). The model assumes a uniform spherical mass. Gravity decreases with the square of distance above the reference radius and falls linearly to zero toward the center.
