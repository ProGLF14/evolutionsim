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

## Timeline and evolution

Use the buttons along the bottom or keys **1–7** for **1×, 2×, 4×, 8×, 50×, 100×, and 1000×**. Press **P** or the pause button to pause and resume. The clock shows elapsed simulation time. Camera movement uses real time. Press **R** to reset the view without restarting the simulation.

Press **C** or click the stage at the right end of the timeline to follow the largest animal lineage at a vent. Before animals appear, the viewer follows the largest living group or land form. From orbit, the viewer selects the nearest vent. You can also select a vent with **V** first. Press **C** again to cycle through the living groups, fungi, bushes, trees and animal lineages that have developed. Drag to orbit, scroll to zoom, and use **Esc** to return. The thin line above the controls tracks size on a logarithmic scale.

Cells that stay connected for five simulated seconds form a multicellular group. Members share energy, including through indirect connections. A group can split if a bond breaks or a member dies. Division produces another cell.

An animal lineage can start from a living multicellular group. Each founding cell contributes one unit of energy. A hunter group also needs feeder descendants to hunt. The viewer shows one representative of each population. In water, feeder descendants depend on the cell population. On land they feed on bushes. Hunter descendants consume feeder animals.

Each well-fed lineage can reproduce once per 120 simulated seconds. Its descendants inherit traits with small mutations and retain more cells as they grow. The body plan progresses from a cell chain to a swimmer at 1 mm, a finned animal at 5 cm, a shore crawler at 25 cm, and a dinosaur-like animal at 2 m. At 1.3 g the maximum lengths are 6 m for feeder descendants and 8 m for hunters. The timing depends on group formation, food and inherited traits.

Multicellular feeder groups build up the capacity to establish land lineages. The model compresses dispersal and development into a measure of time spent feeding together. At full activity, fungi can establish after 300 simulated seconds with dead material available, bushes after 1,500 seconds and trees after 4,500 seconds. Smaller groups take longer. Fungi use nutrients from settled bodies. Bushes and trees continue to grow after establishment. Each lineage inherits traits from its founding group and mutates across generations.

The terrain changes every 300 simulation seconds. Regional uplift and erosion from runoff change elevations and coastlines. Ochre fungal patches and green vegetation spread across lowlands as feeder descendants grow. The simulation recalculates water drainage on the evolving surface.

The growth model scales maximum height inversely with surface gravity. At the default 1.3 g, the tallest trees reach 6 m, with broad crowns and thick trunks. Dead cells settle faster in stronger gravity.

At 50× and above the viewer uses longer steps for cells and rainfall to keep the simulation responsive. The results can differ from a slower run, especially for hunting and survival.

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

Press **F** in the microscope to fly in three dimensions. Look with the mouse, move with **WASD**, descend with **Q**, and rise with **E**. Hold **Shift** to move faster. Scroll to zoom. Press **F** or **Esc** to return to the overhead microscope view. The corner map shows the wider scene from the 60 m close-up camera. The yellow dot marks the current location. The raised blue rock marks vent chimneys.

## Cells

Press **V**, then **M** to inspect a colony at a vent mouth. The first visit starts 32 teal feeders and 4 coral hunters. The colony continues to evolve when you leave the microscope. Pressing **R** resets the camera. A depleted colony stays depleted.

- **Type 1** feeders draw energy from the local vent plume. The available energy is shared among the feeders.
- **Type 2** hunters pursue nearby feeders and gain energy when they catch and consume one. They digest each meal before hunting again.

Each founder has a 65% chance of being able to form bonds. When two eligible cells of the same type come within 45 µm, they have a **10% chance** to swim together. They get another chance if they separate and meet again. Their membranes press together on contact and the attached cells move as one group. Each direct bond adds 2 HP. A pair gets 1 extra attack per cell and has gold rims in the microscope.

Groups of three or more assign roles by distance from the group's 3D center. The outermost cell sets the radius. Roles update when cells join or leave.

- **Outer** cells in the outer third have amber rims and gain 3 attack.
- **Middle** cells have pale rims, gain 2 attack and 1 additional HP, and spend 10% less energy on upkeep.
- **Core** cells in the inner third have blue rims, gain 1 attack and 2 additional HP, and spend 20% less energy on upkeep.

Hunters strike on contact. A feeder that survives strikes back. Both types gradually recover HP. Hunters gain energy only when they kill and eat a feeder.

Dead cells leave bodies at their last positions, including after a hunt. The bodies sink onto the vent surface and appear as broken brown membranes. White fungal nodes sprout on settled remains while at least one cell is alive. Each new node connects to the nearest existing node with a thin white strand. A node starts at 10 µm across, slightly smaller than a founding feeder at 12 µm. Each fungus consumes dead feeders and hunters within 50 µm, taking eight simulated seconds per body. The body shrinks as the node grows, up to 20 µm across.

The colony's fungi and strands disappear when the last living cell dies or the last body is eaten. Fungi leave no remains. If the colony dies out, any uneaten cell bodies stay on the vent. Otherwise, new deaths can start another network. The microscope counts remaining bodies, fungal nodes and actively feeding nodes.

Both types spend energy to stay alive and move. A cell with enough energy can divide, paying a small cost and splitting its remaining energy between the two cells. Cells die when energy or HP runs out. The counters show the colony's current population, cumulative births, and captures.

Each daughter inherits its parent's type, ability to form bonds, radius, speed, upkeep, and energy efficiency. One of the four numerical traits changes by 1–3% relative to the parent. The model keeps each trait within 30% of its founder value. Size affects capture distance, speed affects movement, upkeep affects survival, and efficiency affects the energy gained from a vent or a meal.

When an ordinary feeder divides, its daughter has a 20% chance to acquire one of two defensive mutations. Descendants inherit the mutation. The microscope counts each type and tracks successful dodges.

- **Dodge** (purple ring) gives the feeder a 30% chance to evade an incoming strike. It bursts away from the hunter with its bonded group, spending 0.5 energy plus the cost of movement.
- **Armor** (orange ring) adds 4 HP and 1 attack, letting the feeder survive a normal hit and strike back. Armor increases upkeep by 20%. Bond bonuses stack with armor.

When an ordinary hunter divides, its daughter has a 20% chance to acquire one of three mutations. Descendants inherit that mutation. A cyan ring identifies these hunters in the microscope. The panel shows the latest hunter trait and the number of twin births.

- **Twins** gives a 25% chance of two daughters at a division, including the birth when the mutation first appears. The parent pays the division cost for each daughter and splits the remaining energy equally among all three cells.
- **Long sight** extends prey detection from 130 to 165 µm.
- **Fast digestion** reduces the wait after a meal from 12 to 10 simulated seconds.

Long sight and fast digestion increase a hunter's upkeep by 50%.

The microscope shows the latest offspring's generation and the change from its parent. Founders are generation zero. Each daughter is one generation beyond its parent.

Cell positions are measured in micrometers relative to the vent mouth. The model uses game energy units and normally advances in 0.1-second steps of simulation time. Weather advances 15 simulated minutes per simulation second.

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
colony = world.colony_at(vent)
print(colony.counts())                     # Feeders and hunters
world.advance(300, accelerated=True)       # Fast-forward the planet and colony
print(colony.ecosystem.groups)             # Living multicellular groups
print(colony.ecosystem.growth.keys())      # Established land forms
print(colony.ecosystem.animals)            # Animal lineages by founder type
print(len(colony.bodies))                  # Cell remains
print(vent.source_depth_km, vent.heat_kw, vent.chemicals_g_s)
print(world.vent_field.sample(vent.direction, vent.height_m))  # Fluid at the mouth
print(world.gravity_at(0, 0, 3000))         # Acceleration vector in m/s²
print(world.layer_at_depth(120).name)  # Lower crust
print(world.layer_at(0, 0, 0).name)    # Lower core
print(world.layer_at(3100, 0, 0))      # None, outside the sphere
```

The reference radius is the sum of the six thicknesses in `World.layers`. The `layer_at_depth` method measures depth from that radius. The `layer_at` method accounts for terrain and returns `None` above the local surface. A shared boundary belongs to the deeper layer.

Gravity points toward the center. At zero elevation it is 12.748645 m/s², or 1.3 times [standard Earth gravity](https://physics.nist.gov/cgi-bin/cuu/Value?gn). The model assumes a uniform spherical mass. Gravity decreases with the square of distance above the reference radius and falls linearly to zero toward the center.
