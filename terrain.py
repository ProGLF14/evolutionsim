"""Seeded rocky relief sampled on a sphere."""

from math import atan2, hypot, pi

import numpy as np


# Grain frequency, color channel and displacement in kilometers.
ROCK_DETAIL = ((0.018, 0, 0.10), (0.11, 1, 0.025), (0.9, 2, 0.006), (6.0, 0, 0.0011))


def fill_small_basins(heights, minimum_cells):
    """Raise small, disconnected pools to low ground. Longitude wraps at the seam."""
    unvisited = heights < 0
    rows, columns = heights.shape
    for row, column in zip(*np.nonzero(unvisited)):
        if not unvisited[row, column]:
            continue
        unvisited[row, column] = False
        component = [(row, column)]
        for y, x in component:
            neighbors = ((y - 1, x), (y + 1, x), (y, (x - 1) % columns), (y, (x + 1) % columns))
            for ny, nx in neighbors:
                if 0 <= ny < rows and unvisited[ny, nx]:
                    unvisited[ny, nx] = False
                    component.append((ny, nx))
        if len(component) < minimum_cells:
            for y, x in component:
                heights[y, x] = 0.08


def noise(grid, x, y, z):
    """Smoothly interpolate a repeating 3D grid of random heights."""
    indices = []
    weights = []
    for coordinate in (x, y, z):
        cell = np.floor(coordinate).astype(int)
        fraction = coordinate - cell
        indices.append(cell)
        weights.append(fraction**2 * (3 - 2 * fraction))

    def mix(a, b, weight):
        return a + (b - a) * weight

    i, j, k = indices
    u, v, w = weights
    size = grid.shape[0]

    def plane(offset):
        def row(dy):
            a = grid[i % size, (j + dy) % size, (k + offset) % size]
            b = grid[(i + 1) % size, (j + dy) % size, (k + offset) % size]
            return mix(a, b, u)

        return mix(row(0), row(1), v)

    return mix(plane(0), plane(1), w)


class Terrain:
    def __init__(self, seed: int, width: int = 1024):
        # Include both poles and wrap longitude at the last column.
        longitude = np.linspace(-pi, pi, width, endpoint=False)
        latitude = np.linspace(-pi / 2, pi / 2, width // 2 + 1)[:, None]
        x = np.cos(latitude) * np.sin(longitude)
        y = np.broadcast_to(np.sin(latitude), x.shape)
        z = np.cos(latitude) * np.cos(longitude)
        self.directions = np.stack((x, y, z), axis=-1)

        self.grain = np.random.default_rng(seed).integers(0, 256, (64, 64, 64, 3), dtype=np.uint8)
        grid = np.random.default_rng(seed).standard_normal((64, 64, 64))

        def sample(frequency):
            return noise(grid, frequency * x, frequency * y, frequency * z)

        # Broad plateaus and low coastal plains. Keep the fine noise away from sea level.
        land = sample(2.4) + 0.48 * sample(5) + 0.17 * sample(11) + 0.055 * sample(23)
        land -= np.percentile(land, 62)
        ridges = np.exp(-2 * np.abs(sample(9) + 0.25 * sample(21)))
        highlands = np.clip(land - 0.35, 0, 1)
        relief = np.where(land > 0, 1.65 * land, 2.6 * land)
        relief += highlands * (2.8 * ridges + 0.12 * sample(45))
        fill_small_basins(relief, max(1, width * width // 4096))
        self.heights = np.clip(relief, -10.2, 8.6)
        self.original = self.heights.copy()
        self.uplift = sample(1.7) + 0.4 * sample(4.0)
        self.uplift /= np.max(np.abs(self.uplift))
        self.cover = np.zeros_like(self.heights)
        self.epoch = 0

    def evolve(self, time, vegetation, erosion, fungi=0, sea_level=0):
        """Move broad landforms, erode the highlands and spread vent-fed ground cover."""
        drift = np.sin(time / 12000)
        self.heights[:] = self.original + 0.75 * drift * self.uplift
        self.heights -= np.maximum(self.original, 0) * erosion
        # The deep vent sites remain submerged as the shore moves.
        self.heights[self.original < -0.1] = np.minimum(self.heights[self.original < -0.1], -0.08)
        lowland = np.clip(1 - self.heights / 2.3, 0, 1)
        # Fungal patches are ochre, with green cover spreading as plants establish.
        self.cover[:] = np.clip(vegetation * (0.45 + 0.8 * lowland + 0.35 * self.uplift), 0, 1)
        self.cover -= fungi * 0.55 * lowland * (1 - self.cover)
        self.cover[self.heights < sea_level] = 0

    def elevation_at(self, x: float, y: float, z: float) -> float:
        """Interpolate the elevation in km along a direction from the center."""
        return self.interpolate(self.heights, x, y, z)

    @staticmethod
    def interpolate(values, x, y, z):
        rows, columns = values.shape
        u = (atan2(x, z) / (2 * pi) + 0.5) * columns
        v = (atan2(y, hypot(x, z)) / pi + 0.5) * (rows - 1)
        i, j = int(u), min(int(v), rows - 2)
        left, right = i % columns, (i + 1) % columns
        fraction = u - i
        edge = values[j:j + 2, left] * (1 - fraction)
        edge += values[j:j + 2, right] * fraction
        return float(edge[0] + (edge[1] - edge[0]) * (v - j))

    def detailed_elevation(self, direction, radius_km):
        """Sample the same repeating, trilinear rock texture as the close-up mesh."""
        height = self.elevation_at(*direction)
        # Fade rock detail at sea level so it cannot punch new holes in the coast.
        coastal = min(abs(height) / 0.1, 1.0)
        fade = coastal**2 * (3 - 2 * coastal)
        size = self.grain.shape[0]
        for frequency, channel, amplitude in ROCK_DETAIL:
            coords = np.asarray(direction) * (radius_km * frequency * size) - 0.5
            cell = np.floor(coords).astype(int)
            u, v, w = coords - cell
            x, y, z = cell % size
            values = self.grain[np.ix_([z, (z + 1) % size], [y, (y + 1) % size],
                                       [x, (x + 1) % size])][..., channel]
            sample = np.array([1 - w, w]) @ (values @ [1 - u, u]) @ [1 - v, v]
            height += fade * amplitude * (sample / 255 - 0.5)
        return float(height)
