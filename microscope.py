"""A local, meter-based view of a selected patch of the world's surface."""

from math import atan2, cos, floor, log10, sin

from pyglet.math import Vec3

from vents import AMBIENT_C


def distance_label(meters):
    if meters >= 1:
        return f"{meters:.3g} m"
    if meters >= 0.001:
        return f"{meters * 1000:.3g} mm"
    return f"{meters * 1_000_000:.3g} µm"


class Microscope:
    """Local east/north offsets in meters, with zero height at the rock bed."""

    MIN_WIDTH = 0.00001
    MAX_WIDTH = 120.0

    def __init__(self, world, direction, width_m):
        self.world = world
        self.origin = direction.normalize()
        lon = atan2(direction.x, direction.z)
        self.east = Vec3(cos(lon), 0, -sin(lon))
        self.north = self.origin.cross(self.east)
        self.width_m = width_m
        self.x_m = self.y_m = self.height_m = 0.0

    def direction_at(self, x_m, y_m):
        tangent = self.east * x_m + self.north * y_m
        return (self.origin + tangent / (self.world.radius_km * 1000)).normalize()

    @property
    def direction(self):
        return self.direction_at(self.x_m, self.y_m)

    def water_m(self):
        return self.world.water_depth_km(*self.direction) * 1000

    def zoom(self, steps):
        width = self.width_m * 0.55**steps
        self.width_m = max(self.MIN_WIDTH, min(width, self.MAX_WIDTH))
        return width > self.MAX_WIDTH

    def pan(self, dx, dy, pixels):
        self.x_m -= dx * self.width_m / pixels
        self.y_m -= dy * self.width_m / pixels

    def focus(self, sign):
        self.height_m = max(0, min(self.water_m(), self.height_m + sign * self.width_m * 0.1))

    def scale_bar(self, pixels):
        maximum = self.width_m * 0.18
        unit = 10**floor(log10(maximum))
        size = max(n * unit for n in (1, 2, 5) if n * unit <= maximum)
        return size * pixels / self.width_m, distance_label(size)


VERTEX_SHADER = """
#version 330
out vec2 uv;
void main() {
    uv = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
    gl_Position = vec4(uv, 0.0, 1.0);
}
"""


FRAGMENT_SHADER = """
#version 330
uniform sampler3D grain;
uniform vec2 offset_m;
uniform vec3 site;
uniform float width_m;
uniform float aspect;
uniform float water_m;
uniform float height_m;
uniform float rain;
uniform float plume;
uniform float time;
in vec2 uv;
out vec4 color;

// Each scale is fixed in the local coordinate system, even while zooming.
vec3 mineral(vec2 p, float size, float salt) {
    vec2 cell = floor(p / size);
    vec2 f = fract(p / size);
    float nearest = 10.0;
    float second = 10.0;
    vec3 stone = vec3(0.0);
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            vec2 neighbor = vec2(i, j);
            vec3 r = textureLod(grain, (vec3(cell + neighbor, salt) + 0.5) / 64.0, 0.0).rgb;
            vec2 delta = neighbor + 0.1 + 0.8 * r.xy - f;
            float d = dot(delta, delta);
            if (d < nearest) {
                second = nearest;
                nearest = d;
                stone = r;
            } else {
                second = min(second, d);
            }
        }
    }
    float boundary = smoothstep(0.0, 0.08, second - nearest);
    float shine = smoothstep(0.74, 1.0, stone.z);
    vec3 rock = mix(vec3(0.32, 0.12, 0.065), vec3(0.73, 0.36, 0.18), stone.x);
    rock += vec3(0.31, 0.34, 0.27) * shine;
    float facets = 0.9 + 0.2 * dot(f - 0.5, stone.xy - 0.5);
    return rock * (0.54 + 0.46 * boundary) * (0.78 + 0.4 * stone.y) * facets;
}

void main() {
    vec2 p = offset_m + uv * width_m * 0.5 * vec2(1, aspect);
    float pixel = width_m * fwidth(uv.x) * 0.5;
    vec3 rock = vec3(0.48, 0.215, 0.12);
    // Follow the rock from broad fractures down to submicron mineral grains.
    for (int i = 0; i < 11; ++i) {
        float size = 8.6 * pow(0.16, float(i));
        float weight = smoothstep(1.5, 6.0, size / pixel)
                     * (1.0 - smoothstep(0.22, 0.9, size / width_m));
        if (weight > 0.0) {
            vec2 fracture = texture(grain, site + vec3(p / (size * 24.0), 0)).rg - 0.5;
            vec2 q = p + (site.xy * 64.0 + 0.13 * fracture) * size;
            rock = mix(rock, mineral(q, size, site.z * 64.0 + float(i)), 0.57 * weight);
        }
    }
    vec3 rough = texture(grain, site + vec3(p * 0.06, 0)).rgb - 0.5;
    vec3 flecks = texture(grain, site + vec3(p * 27.0, 0)).rgb - 0.5;
    vec3 dust = texture(grain, site + vec3(p * 14000.0, 0)).rgb - 0.5;
    vec3 crystal = texture(grain, site + vec3(p * 220000.0, 0)).rgb - 0.5;
    rock *= 1.0 + 0.5 * rough.x + 0.35 * flecks.y + 0.24 * dust.z + 0.18 * crystal.x;
    float wetness = smoothstep(0.0, 0.003, water_m);
    if (water_m > 0.0) {
        float haze = 1.0 - exp(-height_m / max(0.000001, width_m * 0.24));
        vec3 water = vec3(0.018, 0.22, 0.27) + 0.09 * rough;
        vec3 floor_color = rock * vec3(0.51, 0.75, 0.84) + vec3(0.025, 0.13, 0.16);
        rock = mix(rock, floor_color, wetness);
        rock = mix(rock, water, haze);
        float ripple = texture(grain, site + vec3(p * 0.8, time * 0.1)).g - 0.5;
        float glint = pow(max(0.0, 1.0 - abs(ripple + 0.6 * flecks.y) * 8.0), 3.0);
        rock += vec3(0.05, 0.12, 0.14) * glint * wetness * (1.0 - haze);
        // Suspended mineral specks at the current focal height.
        vec3 sediment = texture(grain, site + vec3(p * 3000.0, height_m * 3000.0)).rgb;
        sediment += 0.35 * crystal;
        rock += vec3(0.5, 0.53, 0.42) * smoothstep(0.78, 0.95, sediment.r) * haze;
        if (plume > 0.0) {
            vec3 current = texture(grain, site + vec3(p / width_m * 0.18, time * 0.07)).rgb;
            rock = mix(rock, vec3(0.13, 0.13, 0.12) + 0.18 * current, 0.85 * plume);
            rock += vec3(0.65, 0.40, 0.16) * plume * smoothstep(0.73, 0.9, current.r);
        }
        if (rain > 0.0 && water_m - height_m < 0.02) {
            vec2 tile = p * 4.0;
            vec3 seed = textureLod(grain, (vec3(floor(tile), 0) + 0.5) / 64.0, 0.0).rgb;
            float phase = fract(time + seed.z);
            float ring = abs(length(fract(tile) - seed.xy) - phase * 0.5);
            rock += vec3(0.45) * (1.0 - smoothstep(0.005, 0.025, ring))
                    * (1.0 - phase) * rain / 30.0;
        }
    }
    color = vec4(rock, 1.0);
}
"""


class MicroscopeRenderer:
    def __init__(self, context):
        self.program = context.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)
        self.program["grain"].value = 0
        self.screen = context.vertex_array(self.program, [])

    def draw(self, scope, aspect, time, fluid):
        water = scope.water_m()
        scope.height_m = min(water, scope.height_m)
        self.program["offset_m"].value = (scope.x_m, scope.y_m)
        self.program["site"].value = tuple(scope.origin * 7.43)
        self.program["width_m"].value = scope.width_m
        self.program["aspect"].value = aspect
        self.program["water_m"].value = water
        self.program["height_m"].value = scope.height_m
        self.program["rain"].value = scope.world.water_cycle.at(scope.direction)[0]
        self.program["plume"].value = min(1.0, (fluid.temperature_c - AMBIENT_C) / 300) if fluid else 0
        self.program["time"].value = time
        self.screen.render(vertices=3)
