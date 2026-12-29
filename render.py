"""Orthographic views of a rocky world."""

import numpy as np
from PIL import Image

from world import World


COLORS = ("#c2b4a1", "#826355", "#cc522f", "#f48334", "#ffba3d", "#fff1a3")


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

    def plane(offset):
        def row(dy):
            a = grid[i % 64, (j + dy) % 64, (k + offset) % 64]
            b = grid[(i + 1) % 64, (j + dy) % 64, (k + offset) % 64]
            return mix(a, b, u)

        return mix(row(0), row(1), v)

    return mix(plane(0), plane(1), w)


def rock(x, y, z, grid):
    # Sample the sphere itself so the texture follows the curvature.
    relief = noise(grid, 3 * x, 3 * y, 3 * z)
    for frequency in (8, 17, 35, 72, 150):
        detail = noise(grid, frequency * x, frequency * y, frequency * z)
        relief += detail * (3 / frequency) ** 0.8

    # Impact basins have a depressed floor and a raised rim.
    for cx, cy, width in [(-0.38, -0.32, 0.15), (-0.62, 0.12, 0.09),
                          (-0.21, 0.43, 0.07), (-0.66, -0.5, 0.055)]:
        cz = np.sqrt(1 - cx**2 - cy**2)
        distance = np.sqrt((x - cx)**2 + (y - cy)**2 + (z - cz)**2) / width
        floor = np.maximum(0, 1 - distance**2)
        rim = np.exp(-((distance - 1) / 0.17)**2)
        relief += 3 * width * (rim - 2 * floor)

    dy, dx = np.gradient(relief)
    scale = x.shape[0] / 2
    light = -0.6 * x - 0.72 * y + 0.35 * z
    light += (0.6 * dx + 0.72 * dy) * scale * 0.018 * z
    shade = 0.1 + np.maximum(light, 0) ** 0.8
    stone = np.clip(0.6 + 0.16 * relief + 0.06 * detail, 0.22, 1)
    rgb = (shade * stone)[..., None] * np.array([230, 205, 176])
    return rgb + (1 - z[..., None])**4 * np.array([38, 40, 44])


def section(world, x, y, radius, grid):
    depth = world.radius_km * (1 - radius)
    grain = noise(grid, x * 42, y * 42, radius * 12)
    grain += 0.45 * noise(grid, x * 120, y * 120, radius * 40)
    rgb = np.zeros((*x.shape, 3))
    top = 0
    for layer, color in zip(world.layers, COLORS, strict=True):
        bottom = top + layer.thickness_km
        mask = (depth >= top) & (depth < bottom)
        position = (depth[mask] - top) / layer.thickness_km
        tint = np.array(list(bytes.fromhex(color[1:])))
        brightness = 0.86 + 0.18 * position + 0.05 * grain[mask]
        rgb[mask] = brightness[:, None] * tint
        top = bottom
    rgb[depth == world.radius_km] = list(bytes.fromhex(COLORS[-1][1:]))
    return rgb


def render(world: World, size: int, seed: int = 42) -> tuple[Image.Image, Image.Image]:
    """Return a full globe and a half-cutaway with matching terrain."""
    axis = (np.arange(size) + 0.5) * (2 / size) - 1
    x, y = np.meshgrid(axis, axis)
    radius = np.hypot(x, y)
    z = np.sqrt(np.maximum(0, 1 - radius**2))
    grid = np.random.default_rng(seed).standard_normal((64, 64, 64))
    surface = rock(x, y, z, grid)
    inside = section(world, x, y, radius, grid)
    alpha = np.clip((1 - radius) * size / 2 + 0.5, 0, 1) * 255
    alpha[radius > 1] = 0

    def image(rgb):
        pixels = np.dstack((np.clip(rgb, 0, 255), alpha))
        return Image.fromarray(pixels.astype(np.uint8))

    return image(surface), image(np.where((x >= 0)[..., None], inside, surface))
