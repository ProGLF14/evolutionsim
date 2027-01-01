"""Procedural fungal caps, branching shrubs and low, broad trees."""

from math import atan2, cos, hypot, sin, tau

import moderngl
import numpy as np

from evolution import FUNGI, TREE


VERTEX = """
#version 330
uniform mat4 projection_view;
uniform vec3 center, east, north, light;
uniform float radius, ground, sea_level, span;
uniform bool flying, specimen;
uniform sampler2D elevations;
uniform sampler3D grain;
uniform vec3 layers[4];
in vec3 point, normal, tint;
in vec4 plant;
out vec3 color;
out vec3 surface;
out float shade;
"""

VERTEX_END = """
void main() {
    vec3 offset = east * plant.x + north * plant.y;
    vec3 direction = normalize(center + offset / radius);
    float altitude = local_height(direction);
    if (altitude <= sea_level) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    float reference = specimen ? local_height(center) : ground;
    float c = cos(plant.w), s = sin(plant.w);
    vec3 axis = east * c + north * s;
    vec3 side = north * c - east * s;
    vec3 base = offset + center * (altitude - reference - dot(offset, offset) / (2.0 * radius));
    vec3 p = base + plant.z * (axis * point.x + side * point.y + center * point.z);
    vec3 n = axis * normal.x + side * normal.y + center * normal.z;
    shade = 0.36 + 0.72 * max(0.0, dot(n, light));
    surface = point + plant.w;
    color = tint;
    gl_Position = projection_view * vec4(p, 1.0);
}
"""

FRAGMENT = """
#version 330
uniform sampler3D grain;
in vec3 color, surface;
in float shade;
out vec4 pixel;
void main() {
    float grainy = texture(grain, surface * 1.3).r - 0.5;
    float fine = texture(grain, surface * 5.0).g - 0.5;
    pixel = vec4(color * shade * (1.0 + 0.37 * grainy + 0.24 * fine), 1.0);
}
"""


STRAND_VERTEX = """
in float width;
out float brightness;
void main() {
    // Two vertices per step make a narrow, gently curved strand between stems.
    float t = float(gl_VertexID / 2) / 24.0;
    float side = float(gl_VertexID % 2) * 2.0 - 1.0;
    vec2 delta = tip.xy - root.xy;
    vec2 across = normalize(vec2(-delta.y, delta.x));
    float bend = min(length(delta) * 0.04, 5.0 * width);
    float wave = sin(3.14159 * t) * (0.6 + sin(8.0 * t));
    vec3 p = mix(root, tip, t);
    p.xy += across * (bend * wave + side * width * 0.5);
    p.z += width * (0.5 + 2.0 * sin(3.14159 * t));
    brightness = 0.94 + 0.06 * side;
    gl_Position = projection_view * vec4(strand_position(p, t), 1.0);
}
"""

STRAND_FRAGMENT = """
#version 330
in float brightness;
out vec4 pixel;
void main() {
    pixel = vec4(vec3(brightness), 1.0);
}
"""


class FungalStrands:
    def __init__(self, context, terrain_shader=None):
        if terrain_shader:
            vertex = VERTEX + terrain_shader + """
                in vec3 root, tip;
                float stem_height(vec2 location) {
                    vec3 offset = east * location.x + north * location.y;
                    return local_height(normalize(center + offset / radius));
                }
                vec3 strand_position(vec3 p, float t) {
                    // Match the two stem bases without following every rock grain.
                    float reference = specimen ? local_height(center) : ground;
                    float height = mix(stem_height(root.xy), stem_height(tip.xy), t);
                    return east * p.x + north * p.y + center * (height - reference + p.z);
                }
            """
        else:
            vertex = """
                #version 330
                uniform mat4 projection_view;
                in vec3 root, tip;
                vec3 strand_position(vec3 p, float t) { return p; }
            """
        self.program = context.program(vertex_shader=vertex + STRAND_VERTEX, fragment_shader=STRAND_FRAGMENT)
        if terrain_shader:
            self.program["grain"].value = 0
            self.program["elevations"].value = 1
        self.data = context.buffer(reserve=7 * 4)
        self.strands = context.vertex_array(self.program, [(self.data, "3f 3f 1f /i", "root", "tip", "width")])

    def draw(self, links):
        if not links:
            return
        payload = np.asarray(links, dtype="f4").tobytes()
        if len(payload) > self.data.size:
            self.data.orphan(len(payload))
        self.data.write(payload)
        self.strands.render(moderngl.TRIANGLE_STRIP, vertices=50, instances=len(links))


def plant_mesh(stage, cap_segments=64):
    """Use a unit height so the model can scale each individual as it grows."""
    parts = []
    rng = np.random.default_rng(84)

    def ring(points, normals, colors):
        vertices = np.concatenate((points, normals, np.broadcast_to(colors, points.shape)), axis=-1)
        a, b = vertices[:-1, :-1], vertices[:-1, 1:]
        c, d = vertices[1:, :-1], vertices[1:, 1:]
        parts.append(np.stack((a, b, c, b, d, c), axis=-2).reshape(-1, 9))

    def stem(start, end, base, tip, color):
        axis = np.subtract(end, start)
        axis /= np.linalg.norm(axis)
        tangent = np.cross(axis, (0, 1, 0))
        tangent /= np.linalg.norm(tangent)
        angles = np.linspace(0, tau, 10)[:, None]
        normals = np.cos(angles) * tangent + np.sin(angles) * np.cross(axis, tangent)
        points = np.stack((start + normals * base, end + normals * tip))
        ring(points, np.broadcast_to(normals, points.shape), color)

    def crown(center, radii, tint):
        lat = np.linspace(-np.pi / 2, np.pi / 2, 7)[:, None]
        lon = np.linspace(0, tau, 11)[None, :]
        unit = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                         np.broadcast_to(np.sin(lat), (7, 11))), axis=-1)
        # Fold the foliage into irregular lobes.
        shape = 1 + 0.09 * np.sin(lon * 4 + lat * 3) + 0.06 * np.cos(lon * 3 - lat * 4)
        points = center + unit * shape[..., None] * radii
        normals = unit / radii
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        ring(points, normals, np.asarray(tint) * (0.83 + 0.2 * unit[..., 2:]))

    if stage == FUNGI:
        stem((0, 0, -0.08), (0.045, 0, 0.82), 0.12, 0.065, (0.94, 0.95, 0.97))
        # The underside fans out into pale, radial gills beneath the white cap.
        angle = np.linspace(0, tau, cap_segments + 1)[None, :]
        profile = np.array([(0.01, 0.80), (0.38, 0.63), (0.46, 0.64), (0.43, 0.76),
                            (0.32, 0.89), (0.17, 0.98), (0.01, 1.0)])
        r, z = profile.T[:, :, None]
        r = r * (1 + 0.07 * np.sin(5 * angle))
        points = np.stack((0.045 + r * np.cos(angle), r * np.sin(angle),
                           z + 0.025 * np.sin(3 * angle)), axis=-1)
        normals = np.cross(np.gradient(points, axis=1), np.gradient(points, axis=0))
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        colors = np.array([(0.86, 0.88, 0.90), (0.93, 0.94, 0.96), (0.96, 0.97, 0.98),
                           (0.98, 0.99, 1.0), (1.0, 1.0, 1.0), (1.0, 1.0, 1.0),
                           (1.0, 1.0, 1.0)])[:, None, :]
        colors = np.broadcast_to(colors, points.shape).copy()
        colors[:2] *= (0.83 + 0.17 * np.cos(cap_segments // 2 * angle))[..., None]
        ring(points, normals, colors)
    else:
        bark = (0.34, 0.19, 0.095)
        tree = stage == TREE
        trunk = (0, 0, 0.36 if tree else 0.06)
        stem((0, 0, -0.12), trunk, 0.095 if tree else 0.045, 0.059 if tree else 0.032, bark)
        for i in range(9):
            angle = i * 2.4
            radial = np.array([cos(angle), sin(angle), 0])
            reach = rng.uniform(0.20, 0.42) if i else 0.03
            height = 0.83 if i == 0 else rng.uniform(0.54, 0.77)
            if not tree:
                reach *= 1.45
                height *= 0.75
            end = radial * reach + (0, 0, height)
            fork = (np.array(trunk) + end) / 2 + radial * 0.05
            width = 0.043 if tree else 0.019
            stem(trunk, fork, width, width * 0.7, bark)
            stem(fork, end, width * 0.7, width * 0.25, bark)
            color = np.array((0.18, 0.39, 0.12) if tree else (0.38, 0.52, 0.12))
            for j in range(3):
                offset = rng.uniform(-0.12, 0.12, 3)
                offset[2] = -0.06 * j
                spread = 0.17 if tree else 0.24
                crown(end + offset, (spread, spread, 0.14 if tree else 0.17),
                      color * rng.uniform(0.72, 1.25))
    mesh = np.concatenate(parts).astype("f4")
    mesh[:, :3] /= mesh[:, 2].max()
    return mesh


def local_stand(direction, radius, stage, height):
    """Anchor plants to the planet, so flying past them does not move the stand."""
    x, y, z = direction
    latitude = atan2(y, hypot(x, z))
    longitude = atan2(x, z)
    spacing = 0.009
    row = round(latitude * radius / spacing)
    plants = []
    for j in range(row - 5, row + 6):
        scale = radius * cos(j * spacing / radius)
        if scale <= 0:
            continue
        columns = max(1, round(tau * scale / spacing))
        column = round(longitude * columns / tau)
        for i in range(column - 5, column + 6):
            # A stable offset within each plot, including across the longitude seam.
            seed = (j * 19349663 + (i % columns) * 73856093 + len(stage) * 83492791) & 0xffffffff
            seed ^= seed >> 16
            east = (i * tau / columns - longitude) * scale + spacing * ((seed & 255) / 255 - 0.5)
            north = j * spacing - latitude * radius + spacing * (((seed >> 8) & 255) / 255 - 0.5)
            size = height * (0.45 + 0.55 * ((seed >> 16) & 255) / 255)
            plants.append((east, north, size, tau * (seed >> 24) / 255))
    return plants


class VegetationRenderer:
    def __init__(self, context, terrain_shader):
        self.context = context
        self.program = context.program(vertex_shader=VERTEX + terrain_shader + VERTEX_END,
                                       fragment_shader=FRAGMENT)
        self.program["grain"].value = 0
        self.program["elevations"].value = 1
        self.instances = context.buffer(reserve=4 * 4 * 128)
        self.meshes = {}
        self.strands = FungalStrands(context, terrain_shader)

    def mesh(self, stage):
        if stage not in self.meshes:
            vertices = self.context.buffer(plant_mesh(stage).tobytes())
            self.meshes[stage] = self.context.vertex_array(
                self.program, [(vertices, "3f 3f 3f", "point", "normal", "tint"),
                               (self.instances, "4f /i", "plant")])
        return self.meshes[stage]

    def draw(self, terrain, light, forms, specimen):
        if not forms:
            return
        for name in ("projection_view", "center", "east", "north", "radius", "ground",
                     "span", "sea_level", "flying", "specimen", "layers"):
            value = terrain[name].read()
            self.program[name].write(value)
            if FUNGI in forms and name in self.strands.program:
                self.strands.program[name].write(value)
        self.program["light"].value = tuple(light)
        self.context.disable(moderngl.CULL_FACE)
        for stage, form in forms.items():
            height = form.length_m / 1000
            if specimen:
                if stage != specimen.stage:
                    continue
                # Keep the specimen centered with smaller descendants nearby.
                plants = [(0, 0, height, 0.3)]
                for i in range(1, 8):
                    angle = 2.4 * i
                    distance = height * (1.1 + i * 0.18)
                    plants.append((distance * cos(angle), distance * abs(sin(angle)),
                                   height * (0.35 + 0.1 * (i % 5)), angle))
            else:
                if height < terrain["clearance"].value / 100:
                    continue
                plants = local_stand(terrain["center"].value, terrain["radius"].value, stage, height)
            self.instances.write(np.asarray(plants, dtype="f4").tobytes())
            self.mesh(stage).render(instances=len(plants))
            if stage == FUNGI:
                links = []
                for i, plant in enumerate(plants[1:], 1):
                    x, y = plant[:2]
                    neighbor = min(plants[:i], key=lambda p: hypot(x - p[0], y - p[1]))
                    links.append((x, y, 0, *neighbor[:2], 0, height * 0.025))
                self.strands.draw(links)
        self.context.enable(moderngl.CULL_FACE)
