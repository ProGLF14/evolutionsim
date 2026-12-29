"""Rocky world geometry and gravity. Distances are in kilometers."""

from dataclasses import dataclass
from functools import cached_property
from math import hypot, isfinite

from cells import Colony
from evolution import BUSH, FUNGI, TREE
from hydrology import WaterCycle
from terrain import Terrain
from vents import VentField


# Standard gravity in m/s², https://physics.nist.gov/cgi-bin/cuu/Value?gn
EARTH_GRAVITY = 9.80665


@dataclass(frozen=True)
class Layer:
    name: str
    thickness_km: float

    def __post_init__(self):
        if not isfinite(self.thickness_km) or self.thickness_km <= 0:
            raise ValueError("Layer thickness must be finite and positive")


@dataclass(frozen=True)
class World:
    # Ordered from the surface to the center.
    layers: tuple[Layer, ...] = (
        Layer("Upper crust", 90),
        Layer("Lower crust", 150),
        Layer("Upper mantle", 510),
        Layer("Lower mantle", 1050),
        Layer("Upper core", 720),
        Layer("Lower core", 480),
    )
    seed: int = 42
    surface_gravity: float = 1.3 * EARTH_GRAVITY

    def __post_init__(self):
        if not self.layers or not isfinite(self.radius_km):
            raise ValueError("A world needs layers and a finite radius")
        if not isfinite(self.surface_gravity) or self.surface_gravity <= 0:
            raise ValueError("Surface gravity must be finite and positive")

    @property
    def radius_km(self) -> float:
        """Reference radius at zero elevation."""
        return sum(layer.thickness_km for layer in self.layers)

    @cached_property
    def terrain(self) -> Terrain:
        return Terrain(self.seed)

    @cached_property
    def water_cycle(self) -> WaterCycle:
        return WaterCycle(self.terrain, self.radius_km)

    @cached_property
    def vent_field(self) -> VentField:
        return VentField(self)

    @property
    def vents(self):
        return tuple(vent for group in self.vent_field.groups for vent in group)

    @cached_property
    def colonies(self):
        return {}

    def colony_at(self, vent):
        if vent not in self.colonies:
            seed = [self.seed, int(vent.source_depth_km * 1_000_000)]
            self.colonies[vent] = Colony(vent, seed, self.surface_gravity / EARTH_GRAVITY)
        return self.colonies[vent]

    @property
    def time(self):
        return self.water_cycle.time + self.water_cycle.elapsed

    def advance(self, seconds, accelerated=False):
        self.water_cycle.advance(seconds, accelerated)
        for colony in self.colonies.values():
            colony.advance(seconds, accelerated)
        epoch = int(self.time // 300)
        if epoch != self.terrain.epoch:
            self.terrain.epoch = epoch
            growth = [colony.ecosystem.growth for colony in self.colonies.values()]
            fungi = max((forms[FUNGI].length_m for forms in growth if FUNGI in forms), default=0)
            plants = max((forms[stage].length_m for forms in growth
                          for stage in (BUSH, TREE) if stage in forms), default=0)
            self.terrain.evolve(self.time, min(1, plants / 2), min(0.25, self.water_cycle.erosion),
                                min(1, fungi / 0.3), self.sea_level_km)
            self.water_cycle.update_routes()

    @property
    def sea_level_km(self):
        return self.water_cycle.sea_level_mm / 1_000_000

    def water_depth_km(self, x: float, y: float, z: float) -> float:
        """Depth of the ocean or the local rain film over the rock."""
        ground = self.terrain.elevation_at(x, y, z)
        if ground < self.sea_level_km:
            return self.sea_level_km - ground
        return self.water_cycle.at((x, y, z))[1] / 1_000_000

    def gravity_at(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        """Acceleration toward the center in m/s², using a uniform spherical mass."""
        distance = hypot(x, y, z)
        if distance == 0:
            return (0.0, 0.0, 0.0)
        ratio = distance / self.radius_km
        strength = self.surface_gravity * (ratio if ratio < 1 else ratio ** -2)
        return tuple(-strength * component / distance for component in (x, y, z))

    def layer_at_depth(self, depth_km: float) -> Layer:
        """A shared boundary belongs to the deeper layer."""
        if not 0 <= depth_km <= self.radius_km:
            raise ValueError("Depth must be between the surface and center")
        boundary = 0
        for layer in self.layers:
            boundary += layer.thickness_km
            if depth_km < boundary:
                return layer
        return self.layers[-1]

    def layer_at(self, x: float, y: float, z: float) -> Layer | None:
        """The terrain changes the upper crust. Deeper boundaries stay spherical."""
        distance = hypot(x, y, z)
        depth = self.radius_km - distance
        if depth >= self.layers[0].thickness_km:
            return self.layer_at_depth(depth)
        elevation = self.terrain.elevation_at(x, y, z)
        return self.layers[0] if distance <= self.radius_km + elevation else None
