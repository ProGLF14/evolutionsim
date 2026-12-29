"""Concentric spherical shells, measured in kilometers from the surface."""

from dataclasses import dataclass
from math import hypot, isfinite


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

    def __post_init__(self):
        if not self.layers or not isfinite(self.radius_km):
            raise ValueError("A world needs layers and a finite radius")

    @property
    def radius_km(self) -> float:
        return sum(layer.thickness_km for layer in self.layers)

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
        """Look up a point relative to the center. Outside the sphere returns None."""
        depth = self.radius_km - hypot(x, y, z)
        return self.layer_at_depth(depth) if depth >= 0 else None
