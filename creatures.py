"""Procedural animal meshes and local habitat positions for evolved lineages."""

from math import cos, sin

from evolution import HUNTER

import numpy as np


VERTEX = """
#version 330
uniform mat4 projection_view;
uniform vec3 origin, east, north, outward, light;
uniform float size, phase, heading;
in vec3 point, normal, tint;
in float stride;
out vec3 skin;
out vec3 location;
out float shade;
void main() {
    vec3 p = point;
    // Animate the tail, legs and feet around the hips.
    float swing = stride * sin(phase);
    p.x += swing * max(0.0, 0.25 - p.z);
    p.z += abs(stride) * max(0.0, swing) * 0.035;
    p.y += 0.14 * sin(phase * 0.5) * pow(max(0.0, -p.x), 2.0);
    vec3 axis = east * cos(heading) + north * sin(heading);
    vec3 side = cross(outward, axis);
    vec3 world = origin + size * (axis * p.x + side * p.y + outward * p.z);
    vec3 n = normal.x * axis + normal.y * side + normal.z * outward;
    shade = 0.33 + 0.75 * max(dot(n, light), 0.0);
    skin = tint;
    location = point;
    gl_Position = projection_view * vec4(world, 1.0);
}
"""

FRAGMENT = """
#version 330
uniform sampler3D grain;
in vec3 skin;
in vec3 location;
in float shade;
out vec4 color;
void main() {
    float flecks = texture(grain, location * 0.7).r - 0.5;
    float stripe = sin(location.x * 75.0 + location.z * 23.0 + 4.0 * flecks);
    float scales = texture(grain, location * 3.7).g - 0.5;
    float ridge = smoothstep(0.24, 0.34, location.z);
    vec3 pattern = skin * (1.0 + 0.28 * scales + 0.16 * flecks);
    pattern *= 1.0 - 0.32 * ridge * smoothstep(0.4, 0.85, stripe);
    color = vec4(pattern * shade, 1.0);
}
"""


def animal_mesh(hunter, stage):
    """Build a body in coordinates measured as fractions of its length."""
    parts = []
    skin = (0.61, 0.29, 0.13) if hunter else (0.32, 0.52, 0.32)
    back = (0.33, 0.15, 0.09) if hunter else (0.17, 0.30, 0.17)
    belly = (0.84, 0.69, 0.45)
    nail = (0.29, 0.22, 0.16)

    def oval(center, radii, color, stride=0, tilt=0):
        lat = np.linspace(-np.pi / 2, np.pi / 2, 11)[:, None]
        lon = np.linspace(0, 2 * np.pi, 17)[None, :]
        unit = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                         np.broadcast_to(np.sin(lat), (11, 17))), axis=-1)
        rotation = np.array([[cos(tilt), 0, sin(tilt)], [0, 1, 0], [-sin(tilt), 0, cos(tilt)]])
        points = (unit * radii) @ rotation.T + center
        normals = (unit / radii) @ rotation.T
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        vertices = np.concatenate((points, normals, np.broadcast_to(color, points.shape),
                                   np.full((11, 17, 1), stride)), axis=-1)
        a, b = vertices[:-1, :-1], vertices[:-1, 1:]
        c, d = vertices[1:, :-1], vertices[1:, 1:]
        parts.append(np.stack((a, b, c, b, d, c), axis=-2).reshape(-1, 10))

    def limb(start, end, width, color, stride=0):
        delta = np.subtract(end, start)
        length = np.linalg.norm(delta)
        tilt = np.arctan2(-delta[2], delta[0])
        oval(np.add(start, end) / 2, (length * 0.56 + width * 0.4, width, width), color, stride, tilt)

    if stage == "Cell chain":
        # An early chain of attached cells, before a distinct head or limbs.
        for i in range(12):
            t = i / 11
            radius = 0.08 + 0.06 * sin(t * np.pi)
            oval((t - 0.5, 0.06 * sin(t * 6.28), 0.23), (0.10, radius, radius),
                 skin if i % 2 else back)
            oval((t - 0.5, -0.1, 0.23), (0.037, 0.025, 0.035), belly)
        mesh = np.concatenate(parts).astype("f4")
        mesh[:, :3] /= np.ptp(mesh[:, 0])
        return mesh

    if stage == "Swimmer":
        oval((0, 0, 0.22), (0.37, 0.13, 0.14), skin)
        oval((0.23, 0, 0.23), (0.17, 0.11, 0.11), back)
        oval((-0.37, 0, 0.22), (0.18, 0.015, 0.09), skin)
        for side in (-1, 1):
            oval((0.28, side * 0.1, 0.25), (0.03, 0.02, 0.03), nail)
            oval((0.05, side * 0.14, 0.2), (0.15, 0.08, 0.014), belly)
        return np.concatenate(parts).astype("f4")

    land = stage in ("Shore crawler", "Dinosaur-like")
    adult = stage == "Dinosaur-like"
    z = 0.26 if land else 0.15
    oval((0.01, 0, z), (0.225, 0.091, 0.104), skin, tilt=-0.10)
    oval((0.035, 0, z - 0.04), (0.18, 0.08, 0.069), belly)
    # A tapered, counterbalancing tail.
    for i in range(14):
        t = i / 13
        x = -0.12 - 0.40 * t
        r = 0.079 * (1 - t) + 0.008
        oval((x, 0, z - 0.012 + 0.035 * sin(4 * t)), (0.045 + 0.05 * (1 - t), r, r), skin)
    neck_z = z + (0.13 if land else 0.03)
    limb((0.12, 0, z + 0.02), (0.26, 0, neck_z), 0.065, skin)
    oval((0.30, 0, neck_z), (0.107, 0.071, 0.068), skin)
    oval((0.39, 0, neck_z - 0.013), (0.098, 0.052, 0.043), skin)
    oval((0.37, 0, neck_z - 0.047), (0.113, 0.047, 0.024), belly, tilt=0.09 if hunter else 0.0)
    for side in (-1, 1):
        y = side * 0.063
        oval((0.32, y, neck_z + 0.027), (0.018, 0.013, 0.018), (0.96, 0.72, 0.16))
        oval((0.325, y * 1.11, neck_z + 0.028), (0.010, 0.008, 0.012), (0.015, 0.013, 0.009))
        oval((0.435, side * 0.031, neck_z + 0.019), (0.009, 0.009, 0.006), nail)
        if not land:
            oval((0.02, side * 0.12, z - 0.03), (0.11, 0.074, 0.017), back, tilt=0.5)
            continue
        stride = 0.35 * side
        hip = (-0.075, y, z)
        knee = (0.012, y, 0.142)
        ankle = (-0.076, y, 0.052)
        limb(hip, knee, 0.055, skin, stride)
        limb(knee, ankle, 0.029, back, stride)
        limb(ankle, (-0.01, y, 0.019), 0.022, skin, stride)
        for toe in (-1, 0, 1):
            end = (0.06, y + toe * 0.022, 0.009)
            limb((-0.015, y, 0.019), end, 0.012, skin, stride)
            limb(end, (0.078, end[1], 0.006), 0.006, nail, stride)
        shoulder = (0.135, y, z)
        elbow = (0.104, y, z - 0.07)
        paw = (0.174, y, z - 0.10) if hunter else (0.16, y, 0.018)
        limb(shoulder, elbow, 0.03, skin, -stride)
        limb(elbow, paw, 0.019, skin, -stride)
        for claw in (-1, 1):
            limb(paw, (paw[0] + 0.035, y + claw * 0.01, paw[2] - 0.013), 0.007, nail, -stride)
        if adult and hunter:
            for i in range(5):
                x = 0.345 + i * 0.022
                limb((x, side * 0.036, neck_z - 0.027),
                     (x + 0.004, side * 0.036, neck_z - 0.045), 0.004, belly)
        if adult and not hunter:
            limb((0.29, y, neck_z + 0.035), (0.36, y, neck_z + 0.11), 0.016, belly)
    if adult:
        for i in range(9):
            x = -0.21 + i * 0.048
            height = z + 0.09 * (1 - abs(x) * 2.2)
            oval((x, 0, height), (0.032, 0.016, 0.055 if not hunter else 0.025), back, tilt=0.4)
    mesh = np.concatenate(parts).astype("f4")
    # The length readout measures snout to tail.
    mesh[:, :3] /= np.ptp(mesh[:, 0])
    return mesh


class CreatureRenderer:
    def __init__(self, context):
        self.context = context
        self.program = context.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self.program["grain"].value = 0
        self.meshes = {}

    def mesh(self, lineage):
        shape = (lineage.kind == HUNTER, lineage.stage)
        if shape not in self.meshes:
            buf = self.context.buffer(animal_mesh(*shape).tobytes())
            self.meshes[shape] = self.context.vertex_array(
                self.program, [(buf, "3f 3f 3f 1f", "point", "normal", "tint", "stride")]
            )
        return self.meshes[shape]

    def draw(self, lineage, projection, frame, light, time, origin):
        self.program["projection_view"].value = tuple(projection)
        for name, value in zip(("outward", "east", "north", "light"), (*frame, light)):
            self.program[name].value = tuple(value)
        self.program["size"].value = lineage.length_m / 1000
        self.program["origin"].value = tuple(origin)
        self.program["heading"].value = 0.15 + 0.3 * sin(time * 0.35)
        self.program["phase"].value = time * 3.5 * lineage.traits.speed_um_s / lineage.founder.speed_um_s
        self.mesh(lineage).render()
