"""Draw vent chimneys and moving mineral plumes in the local underwater view."""

import moderngl
import numpy as np

from vents import MAX_VENTS


CHIMNEY_VERTEX = """
#version 330
uniform mat4 projection_view;
uniform vec3 east, north, outward;
in vec3 base;
in vec3 settings;
out vec3 normal;
out vec3 rock;
out float lip;

void main() {
    // Stack irregular rings, then fold the last ring inward to make a rim.
    int segment = (gl_VertexID / 2) % 33;
    int band = gl_VertexID / 66 + gl_VertexID % 2;
    float a = 6.2831853 * float(segment) / 32.0;
    float seed = settings.y;
    float t = min(1.0, float(band) / 8.0);
    float shape = 1.0 + 0.18 * sin(5.0 * a + seed + t * 4.0)
                + 0.11 * cos(11.0 * a - seed + t * 11.0);
    float width = (0.47 + 0.27 * settings.x * pow(1.0 - t, 2.5)) * shape;
    width += 0.09 * sin(seed + t * 22.0) + 0.17 * sin(seed + t * 6.0);
    if (band == 9) width *= 0.55;
    vec3 radial = east * cos(a) + north * sin(a);
    float height = mix(-1.5, settings.x, t) + 0.18 * sin(a * 3.0 + seed);
    rock = radial * width + outward * height + east * (0.24 * sin(t * 7.0 + seed) * (1.0 - t));
    normal = normalize(radial + 0.2 * outward);
    lip = float(band) / 9.0;
    gl_Position = projection_view * vec4(base + rock * 0.001, 1.0);
}
"""

CHIMNEY_FRAGMENT = """
#version 330
uniform sampler3D grain;
uniform vec3 light;
in vec3 normal;
in vec3 rock;
in float lip;
out vec4 color;
void main() {
    vec3 grit = texture(grain, rock * 0.16).rgb - 0.5;
    float shade = max(0.0, dot(normalize(normal + grit), light));
    vec3 mineral = mix(vec3(0.11, 0.09, 0.075), vec3(0.48, 0.25, 0.09), grit.x + 0.5);
    vec3 surface = mineral * (0.42 + 0.9 * shade);
    surface += vec3(0.66, 0.23, 0.035) * smoothstep(0.88, 1.0, lip + grit.y * 0.05);
    color = vec4(surface, 1.0);
}
"""

PLUME_VERTEX = """
#version 330
uniform mat4 projection_view;
uniform vec3 east, north, outward;
uniform float time, focal;
in vec3 base;
in vec3 settings;
out float age;
out float density;

float random(float value) {
    return fract(sin(value * 43.31) * 4365.52);
}

void main() {
    float id = float(gl_VertexID) + settings.y * 350.0;
    age = fract(random(id) + time * (0.055 + 0.03 * random(id + 1.0)));
    float rise = age * 28.0;
    float angle = random(id + 2.0) * 6.2831853;
    float spread = (0.27 + 0.19 * rise) * sqrt(random(id + 3.0));
    vec3 drift = east * (spread * cos(angle) + 0.08 * rise * sin(time * 0.6 + age * 6.0))
               + north * spread * sin(angle);
    vec3 point = base + (outward * (settings.x + rise) + drift) * 0.001;
    gl_Position = projection_view * vec4(point, 1.0);
    gl_PointSize = clamp((0.75 + rise * 0.21) * 0.001 * focal / max(0.001, gl_Position.w), 1.0, 210.0);
    density = settings.z * (0.55 + 0.45 * random(id + 4.0));
}
"""

PLUME_FRAGMENT = """
#version 330
in float age;
in float density;
out vec4 color;
void main() {
    float r = length(gl_PointCoord - 0.5) * 2.0;
    float opacity = (1.0 - smoothstep(0.0, 1.0, r)) * (1.0 - age) * density;
    vec3 mineral = mix(vec3(0.075, 0.08, 0.085), vec3(0.40, 0.51, 0.54), age);
    color = vec4(mineral, opacity);
}
"""


class VentRenderer:
    def __init__(self, context, world):
        self.context = context
        self.world = world
        self.chimney = context.program(vertex_shader=CHIMNEY_VERTEX, fragment_shader=CHIMNEY_FRAGMENT)
        self.plume = context.program(vertex_shader=PLUME_VERTEX, fragment_shader=PLUME_FRAGMENT)
        self.chimney["grain"].value = 0
        self.instances = context.buffer(reserve=MAX_VENTS * 6 * 4)
        data = [(self.instances, "3f 3f /i", "base", "settings")]
        self.rocks = context.vertex_array(self.chimney, data)
        self.particles = context.vertex_array(self.plume, data)

    def draw(self, projection, frame, ground, light, time):
        group, distance = self.world.vent_field.nearest(frame[0])
        if distance > 1500:
            return
        origin = np.asarray(frame[0]) * (self.world.radius_km + ground)
        data = []
        for vent in group:
            bed = self.world.terrain.detailed_elevation(vent.direction, self.world.radius_km)
            base = np.asarray(vent.direction) * (self.world.radius_km + bed) - origin
            data.append((*base, vent.height_m, vent.source_depth_km * 0.01, vent.flow_l_s * 0.024))
        self.instances.write(np.asarray(data, dtype="f4").tobytes())
        for program in (self.chimney, self.plume):
            program["projection_view"].value = tuple(projection)
            for name, value in zip(("outward", "east", "north"), frame):
                program[name].value = tuple(value)
        self.chimney["light"].value = tuple(light)
        self.context.disable(moderngl.CULL_FACE)
        for band in range(9):
            self.rocks.render(moderngl.TRIANGLE_STRIP, vertices=66, first=band * 66, instances=len(group))
        self.context.enable(moderngl.CULL_FACE)
        self.plume["time"].value = time
        self.plume["focal"].value = self.context.viewport[3] * np.linalg.norm(projection[1:12:4]) * 0.5
        self.context.enable(moderngl.PROGRAM_POINT_SIZE | moderngl.BLEND)
        self.context.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.context.screen.depth_mask = False
        self.particles.render(moderngl.POINTS, vertices=440, instances=len(group))
        self.context.screen.depth_mask = True
        self.context.disable(moderngl.PROGRAM_POINT_SIZE | moderngl.BLEND)
