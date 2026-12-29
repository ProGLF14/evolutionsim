"""Rainfall, runoff and evaporation on a spherical grid. Water depths are in mm."""

import numpy as np


def sample_grain(grain, coordinates, channel):
    """Match the renderer's repeating, trilinear 3D texture."""
    size = grain.shape[0]
    texel = coordinates * size - 0.5
    low = np.floor(texel).astype(np.int32)
    u, v, w = np.moveaxis(texel - low, -1, 0)
    x, y, z = np.moveaxis(low % size, -1, 0)
    nx, ny, nz = (x + 1) % size, (y + 1) % size, (z + 1) % size
    grid = grain[..., channel]

    def plane(row):
        a = grid[row, y, x] * (1 - u) + grid[row, y, nx] * u
        b = grid[row, ny, x] * (1 - u) + grid[row, ny, nx] * u
        return a * (1 - v) + b * v

    return (plane(z) * (1 - w) + plane(nz) * w) / 255 - 0.5


def rainfall(grain, directions, radius, time):
    """Rain rate in mm/hour beneath the drifting cloud bands."""
    p = directions.copy()
    angle = time * 0.00021 * (1 - 0.6 * p[..., 1]**2)
    c, s = np.cos(angle), np.sin(angle)
    x, z = directions[..., 0], directions[..., 2]
    p[..., 0], p[..., 2] = c * x + s * z, c * z - s * x
    warp = np.stack([sample_grain(grain, p * 0.09, i) for i in range(3)], axis=-1)
    q = p + 0.09 * warp
    density = 0.12 * np.sin(13 * q[..., 1] + 3 * warp[..., 0])
    for scale, channel, weight in ((0.13, 0, 1), (0.32, 1, 0.52), (0.82, 2, 0.30),
                                   (2.5, 0, 0.16), (7.0, 1, 0.08)):
        density += weight * sample_grain(grain, q * scale, channel)
    km = directions * radius + np.array([0.025, 0, 0.013]) * time
    warp = np.stack([sample_grain(grain, km * 0.005, i) for i in range(3)], axis=-1)
    q = km + 4 * warp
    for scale, channel, weight in ((0.011, 0, 1), (0.029, 1, 0.48),
                                   (0.082, 2, 0.22), (0.18, 0, 0.1)):
        density += 0.45 * weight * sample_grain(grain, q * scale, channel)
    shower = np.clip((density - 0.29) / 0.19, 0, 1)
    return 30 * shower**2 * (3 - 2 * shower)


class WaterCycle:
    """One real second advances a quarter hour of the surface water model."""

    def __init__(self, terrain, radius_km):
        self.terrain = terrain
        self.radius_km = radius_km
        self.directions = terrain.directions[::4, ::4]
        self.land = terrain.heights[::4, ::4] > 0
        self.water_mm = np.zeros(self.land.shape)
        self.rain_mm_h = rainfall(terrain.grain, self.directions, radius_km, 0)
        self.time = 0
        self.elapsed = 0.0
        self.sea_level_mm = 0.0

        # Precompute the steepest downhill route. Leave depressions without an outlet.
        height = terrain.heights[::4, ::4]
        self.area = np.hypot(self.directions[..., 0], self.directions[..., 2])
        # Polar rows represent half-width latitude bands, not zero-area points.
        self.area[[0, -1]] = np.pi / (8 * (height.shape[0] - 1))
        self.ocean_area = self.area[~self.land].sum()
        ids = np.arange(height.size).reshape(height.shape)
        self.destination = ids.copy()
        steepest = np.zeros_like(height)
        for axis, offset in ((0, 1), (0, -1), (1, 1), (1, -1)):
            drop = height - np.roll(height, offset, axis=axis)
            if axis == 0:
                drop[0 if offset == 1 else -1] = 0
            else:
                drop /= self.area
            better = drop > steepest
            steepest[better] = drop[better]
            self.destination[better] = np.roll(ids, offset, axis=axis)[better]
        self.drainage = np.clip(steepest * 2, 0, 1) * 0.45

    def advance(self, seconds):
        if not np.isfinite(seconds) or seconds < 0:
            raise ValueError("Elapsed seconds must be finite and nonnegative")
        self.elapsed += seconds
        while self.elapsed >= 1:
            self.elapsed -= 1
            self.time += 1
            self.step(self.rain_mm_h, 0.25)
            self.rain_mm_h = rainfall(self.terrain.grain, self.directions, self.radius_km, self.time)

    def step(self, rain_mm_h, hours):
        """Move excess water downhill and return evaporated water to the atmosphere."""
        water = self.water_mm + rain_mm_h * hours
        water = np.maximum(0, water - 0.8 * hours)
        flow = np.maximum(0, water - 1.0) * self.drainage * self.land
        incoming = np.bincount(self.destination.ravel(), weights=(flow * self.area).ravel(),
                               minlength=water.size).reshape(water.shape)
        water += incoming / self.area - flow
        if self.ocean_area:
            self.sea_level_mm += np.sum(water[~self.land] * self.area[~self.land]) / self.ocean_area
        self.water_mm = np.where(self.land, water, 0.0)

    def at(self, direction):
        """Return local rain rate and retained surface water using the same map as the viewer."""
        return (self.terrain.interpolate(self.rain_mm_h, *direction),
                self.terrain.interpolate(self.water_mm, *direction))
