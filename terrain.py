"""Seeded rocky relief sampled on a sphere."""

from math import atan2, hypot, pi

import numpy as np


# Grain frequency, color channel and displacement in kilometers.
ROCK_DETAIL = ((0.018, 0, 0.32), (0.11, 1, 0.065), (0.9, 2, 0.009), (6.0, 0, 0.0011))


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

        # Large basins and plateaus, with narrow mountain belts on the high ground.
        land = sample(2.4) + 0.48 * sample(5) + 0.24 * sample(11) + 0.12 * sample(23)
        land -= np.percentile(land, 62)
        ridges = np.exp(-3 * np.abs(sample(9) + 0.45 * sample(21) + 0.2 * sample(52)))
        highlands = np.clip(land, 0, 1)
        relief = 2.6 * land + 5.8 * highlands * ridges
        relief += 0.38 * sample(45) + 0.19 * sample(96) + 0.09 * sample(190)
        self.heights = np.clip(relief, -10.2, 8.6)

    def elevation_at(self, x: float, y: float, z: float) -> float:
        """Interpolate the elevation in km along a direction from the center."""
        rows, columns = self.heights.shape
        u = (atan2(x, z) / (2 * pi) + 0.5) * columns
        v = (atan2(y, hypot(x, z)) / pi + 0.5) * (rows - 1)
        i, j = int(u), min(int(v), rows - 2)
        left, right = i % columns, (i + 1) % columns
        fraction = u - i
        edge = self.heights[j:j + 2, left] * (1 - fraction)
        edge += self.heights[j:j + 2, right] * fraction
        return float(edge[0] + (edge[1] - edge[0]) * (v - j))

    def detailed_elevation(self, direction, radius_km):
        """Sample the same repeating, trilinear rock texture as the close-up mesh."""
        height = self.elevation_at(*direction)
        size = self.grain.shape[0]
        for frequency, channel, amplitude in ROCK_DETAIL:
            coords = np.asarray(direction) * (radius_km * frequency * size) - 0.5
            cell = np.floor(coords).astype(int)
            u, v, w = coords - cell
            x, y, z = cell % size
            values = self.grain[np.ix_([z, (z + 1) % size], [y, (y + 1) % size],
                                       [x, (x + 1) % size])][..., channel]
            sample = np.array([1 - w, w]) @ (values @ [1 - u, u]) @ [1 - v, v]
            height += amplitude * (sample / 255 - 0.5)
        return float(height)
