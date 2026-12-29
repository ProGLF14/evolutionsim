"""Deep heat sources, underwater outlets and their local mixing plumes."""

from dataclasses import dataclass
from math import exp, pi

import numpy as np


LIMIT_RADIUS_M = 100 * 0.9144
MAX_VENTS = 10
FIELD_RADIUS_M = 24.0
AMBIENT_C = 3.0


@dataclass(frozen=True)
class Fluid:
    temperature_c: float
    sulfide_mg_l: float
    iron_mg_l: float
    silica_mg_l: float


@dataclass(frozen=True)
class Vent:
    direction: tuple[float, float, float]
    source_depth_km: float
    height_m: float
    flow_l_s: float
    fluid: Fluid

    def plume_strength(self, horizontal_m, rise_m):
        width = 0.7 + 0.22 * max(0, rise_m) * (self.flow_l_s / 10)**0.5
        return exp(-0.5 * (horizontal_m / width)**2 - abs(rise_m) / (12 if rise_m >= 0 else 1.2))

    @property
    def heat_kw(self):
        """Heat flow above ambient, using a constant heat capacity for water."""
        return 4.18 * self.flow_l_s * (self.fluid.temperature_c - AMBIENT_C)

    @property
    def chemicals_g_s(self):
        return {name: self.flow_l_s * getattr(self.fluid, name + "_mg_l") / 1000
                for name in ("sulfide", "iron", "silica")}


def spawn_probability(depth_km, mantle_top_km, core_top_km):
    """Only lower-mantle sources feed vents. Probability rises toward the core."""
    if not mantle_top_km <= depth_km < core_top_km:
        return 0.0
    return (depth_km - mantle_top_km) / (core_top_km - mantle_top_km)


class VentField:
    def __init__(self, world):
        self.world = world
        self.radius_m = world.radius_km * 1000
        self.groups = self.generate()
        self.centers = np.array([group[0].direction for group in self.groups]).reshape(-1, 3)

    def generate(self):
        depths = {layer.name: sum(item.thickness_km for item in self.world.layers[:i])
                  for i, layer in enumerate(self.world.layers)}
        if "Lower mantle" not in depths or "Upper core" not in depths:
            return ()
        top, bottom = depths["Lower mantle"], depths["Upper core"]
        rng = np.random.default_rng([self.world.seed, 801])
        groups = []
        centers = []
        # Any two outlets sharing a 100-yard circle can be at most two radii apart.
        min_separation = 2 * (LIMIT_RADIUS_M + FIELD_RADIUS_M) / self.radius_m
        for direction in rng.normal(size=(1800, 3)):
            direction /= np.linalg.norm(direction)
            if self.world.terrain.elevation_at(*direction) >= -0.1:
                continue
            if centers and np.any(np.linalg.norm(centers - direction, axis=1) <= min_separation):
                continue
            east = np.cross([0, 1, 0], direction)
            east /= np.linalg.norm(east)
            north = np.cross(direction, east)
            vents = []
            for _ in range(MAX_VENTS):
                depth = rng.uniform(top, bottom)
                if rng.random() >= spawn_probability(depth, top, bottom):
                    continue
                if not vents:
                    outlet = direction
                else:
                    angle = rng.uniform(0, 2 * pi)
                    distance = rng.uniform(5, FIELD_RADIUS_M)
                    offset = distance * (east * np.cos(angle) + north * np.sin(angle))
                    outlet = direction + offset / self.radius_m
                    outlet /= np.linalg.norm(outlet)
                if self.world.terrain.detailed_elevation(outlet, self.world.radius_km) >= 0:
                    continue
                if any(np.linalg.norm(outlet - v.direction) * self.radius_m < 3 for v in vents):
                    continue
                fluid = Fluid(rng.uniform(250, 380), rng.uniform(40, 100),
                              rng.uniform(5, 25), rng.uniform(80, 160))
                vents.append(Vent(tuple(map(float, outlet)), depth, rng.uniform(2, 7),
                                  rng.uniform(5, 20), fluid))
            if vents:
                groups.append(tuple(vents))
                centers.append(direction)
        return tuple(groups)

    def nearest(self, direction):
        if not self.groups:
            return (), float("inf")
        distances = np.linalg.norm(self.centers - direction, axis=1) * self.radius_m
        index = distances.argmin()
        return self.groups[index], float(distances[index])

    def sample(self, direction, height_m):
        """Mix continuously emitted fluid into ambient water at a height above the bed."""
        group, distance = self.nearest(direction)
        if height_m < 0 or distance > 150 or self.world.water_depth_km(*direction) * 1000 <= height_m:
            return None
        weight = 0.0
        heat = sulfide = iron = silica = 0.0
        for vent in group:
            horizontal = np.linalg.norm(np.asarray(direction) - vent.direction) * self.radius_m
            rise = height_m - vent.height_m
            strength = vent.plume_strength(horizontal, rise)
            weight += strength
            heat += (vent.fluid.temperature_c - AMBIENT_C) * strength
            sulfide += vent.fluid.sulfide_mg_l * strength
            iron += vent.fluid.iron_mg_l * strength
            silica += vent.fluid.silica_mg_l * strength
        dilution = max(1, weight)
        return Fluid(AMBIENT_C + heat / dilution, sulfide / dilution,
                     iron / dilution, silica / dilution)
