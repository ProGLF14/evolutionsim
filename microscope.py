"""A local, meter-based view of a selected patch of the world's surface."""

from math import atan, atan2, cos, degrees, floor, hypot, log10, pi, sin
import moderngl
import numpy as np

from pyglet.math import Mat4, Vec3
from pyglet.window import key

from cells import ARMOR, DODGE
from evolution import FUNGI
from vegetation import FungalStrands, plant_mesh
from vents import AMBIENT_C, MAX_VENTS

NEAR, FAR = 0.001, 32
FEEDER_MARKERS = {DODGE: 2, ARMOR: 3}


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
        self.free = False
        self.yaw = 0.0
        self.pitch = -pi / 2
        self.vents = []
        self.colony = None
        self.colony_center = None
        group, distance = world.vent_field.nearest(self.origin)
        if distance < 200:
            for vent in group:
                offset = (Vec3(*vent.direction) - self.origin) * (world.radius_km * 1000)
                self.vents.append((offset.dot(self.east), offset.dot(self.north), vent.height_m))
            nearest = min(range(len(group)), key=lambda i: hypot(*self.vents[i][:2]))
            self.colony = world.colony_at(group[nearest])
            self.colony_center = Vec3(*self.vents[nearest])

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
        return width > self.MAX_WIDTH and not self.free

    def pan(self, dx, dy, pixels):
        self.translate(Vec3(-dx * self.width_m / pixels, -dy * self.width_m / pixels, 0))

    def focus(self, sign):
        self.translate(Vec3(0, 0, sign * self.width_m * 0.1))

    def turn(self, dx, dy):
        self.yaw += dx * 0.003
        self.pitch = max(-pi / 2, min(pi / 2, self.pitch + dy * 0.003))

    def axes(self):
        right = Vec3(cos(self.yaw), -sin(self.yaw), 0)
        forward = Vec3(sin(self.yaw) * cos(self.pitch), cos(self.yaw) * cos(self.pitch), sin(self.pitch))
        return forward, right, right.cross(forward)

    def toggle_flight(self):
        if self.free:
            # Return the center of the view to a point ahead of the camera.
            target = self.axes()[0] * self.width_m
            self.pitch = -pi / 2
            self.yaw = 0
        else:
            self.pitch = -0.65
            target = -self.axes()[0] * self.width_m
        self.free = not self.free
        self.translate(target)

    def translate(self, shift):
        self.x_m = max(-60, min(60, self.x_m + shift.x))
        self.y_m = max(-60, min(60, self.y_m + shift.y))
        floor_height = 0.0
        for x, y, height in self.vents:
            base = 0.45 + height * 0.27
            # Pyglet's Vec3 multiplication expects a Python scalar for the map pin.
            distance = hypot(self.x_m - x, self.y_m - y)
            taper = max(0.0, min(1.0, (base - distance) / (base - 0.45)))
            floor_height = max(floor_height, height * (1 - (1 - taper)**0.65))
        if self.free:
            floor_height += 0.2 * self.width_m
        limit = self.water_m() if not self.free else max(self.water_m(), self.width_m * 2)
        self.height_m = max(floor_height, min(limit, self.height_m + shift.z))

    def move(self, keys, dt):
        forward, right, _ = self.axes()
        travel = forward * (int(key.W in keys) - int(key.S in keys))
        travel += right * (int(key.D in keys) - int(key.A in keys))
        travel += Vec3(0, 0, int(key.E in keys) - int(key.Q in keys))
        if travel.length() == 0:
            return
        speed = self.width_m * (1.8 if key.LSHIFT in keys or key.RSHIFT in keys else 0.45)
        shift = travel.normalize() * (speed * min(dt, 0.1))
        self.translate(shift)

    def projection(self, aspect):
        # Render in field widths relative to the focus for precision at 10 µm.
        forward, _, up = self.axes()
        eye = Vec3(0, 0, 0 if self.free else 1)
        view = Mat4.look_at(eye, eye + forward, up)
        projection = Mat4.perspective_projection(1 / aspect, NEAR, FAR, 2 * degrees(atan(aspect / 2)))
        return projection @ view

    def scale_bar(self, pixels):
        maximum = self.width_m * 0.18
        unit = 10**floor(log10(maximum))
        size = max(n * unit for n in (1, 2, 5) if n * unit <= maximum)
        return size * pixels / self.width_m, distance_label(size)


VERTEX_SHADER = """
#version 330
uniform mat4 projection_view;
uniform vec2 offset_m;
uniform float width_m;
uniform float height_m;
uniform bool free_cam;
uniform sampler3D grain;
uniform vec3 site;
uniform int vent_count;
uniform vec3 vents[10];
in vec2 grid;
out vec2 terrain_m;
out float mineral_rock;
out float depth;
out vec3 mesh_point;

void main() {
    vec2 delta = grid * width_m * 4.0;
    if (free_cam) {
        // Keep the nearby surface dense and extend the outer edge beyond the horizon.
        delta *= 1.0 + 4.0 * grid * grid;
    }
    terrain_m = offset_m + delta;
    float raised = 0.0;
    mineral_rock = 0.0;
    for (int i = 0; i < vent_count; ++i) {
        vec3 vent = vents[i];
        vec2 relative = terrain_m - vent.xy;
        float distance = length(relative);
        float base = 0.45 + vent.z * 0.27;
        float taper = clamp((base - distance) / (base - 0.45), 0.0, 1.0);
        float height = vent.z * (1.0 - pow(1.0 - taper, 0.65));
        float rim = smoothstep(0.08, 0.35, distance) * (1.0 - smoothstep(0.35, 0.52, distance));
        height += rim * (0.19 + 0.08 * sin(9.0 * atan(relative.y, relative.x)));
        raised = max(raised, height);
        mineral_rock = max(mineral_rock, 1.0 - smoothstep(base, base + 0.2, distance));
    }
    float relief = 0.0;
    for (int i = 0; i < 9; ++i) {
        float scale = 0.3 * pow(0.2, float(i));
        float period = scale / width_m;
        if (period > 0.01 && period < 2.0) {
            float n = textureLod(grain, site + vec3(terrain_m / (64.0 * scale), 0.0), 0.0).r;
            relief += (n - 0.5) * period * mix(0.20, 0.45, mineral_rock);
        }
    }
    mesh_point = vec3(delta / width_m, (raised - height_m) / width_m + relief);
    depth = length(mesh_point - vec3(0, 0, free_cam ? 0.0 : 1.0));
    gl_Position = projection_view * vec4(mesh_point, 1.0);
}
"""


FRAGMENT_SHADER = """
#version 330
uniform sampler3D grain;
uniform vec3 site;
uniform float width_m;
uniform float water_m;
uniform float rain;
uniform float plume;
uniform float time;
in vec2 terrain_m;
in float mineral_rock;
in float depth;
in vec3 mesh_point;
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
    vec2 p = terrain_m;
    float pixel = max(length(dFdx(p)), length(dFdy(p)));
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
    vec3 normal = normalize(cross(dFdx(mesh_point), dFdy(mesh_point)));
    normal = normalize(mix(normal, vec3(0, 0, 1), 0.38));
    float light = 0.46 + 0.68 * max(0.0, dot(normal, normalize(vec3(-0.65, 0.4, 0.72))));
    rock = mix(rock, vec3(0.14, 0.25, 0.33) + 0.35 * rock.bgr, mineral_rock);
    rock += mineral_rock * vec3(0.75, 0.4, 0.06) * smoothstep(0.20, 0.40, dust.r + crystal.g);
    rock *= light;
    float wetness = smoothstep(0.0, 0.003, water_m);
    if (water_m > 0.0) {
        float haze = 1.0 - exp(-0.22 * max(0.0, depth - 1.0));
        vec3 water = vec3(0.018, 0.22, 0.27) + 0.09 * rough;
        vec3 floor_color = rock * vec3(0.51, 0.75, 0.84) + vec3(0.025, 0.13, 0.16);
        rock = mix(rock, floor_color, wetness * (1.0 - mineral_rock));
        rock = mix(rock, water, haze);
        float ripple = texture(grain, site + vec3(p * 0.8, time * 0.1)).g - 0.5;
        float glint = pow(max(0.0, 1.0 - abs(ripple + 0.6 * flecks.y) * 8.0), 3.0);
        rock += vec3(0.05, 0.12, 0.14) * glint * wetness * (1.0 - haze);
        // Suspended mineral specks at the current focal height.
        vec3 sediment = texture(grain, site + vec3(p * 3000.0, depth * 0.02)).rgb;
        sediment += 0.35 * crystal;
        rock += vec3(0.5, 0.53, 0.42) * smoothstep(0.78, 0.95, sediment.r) * haze;
        if (plume > 0.0) {
            vec3 current = texture(grain, site + vec3(p / width_m * 0.18, time * 0.07)).rgb;
            rock += vec3(0.30, 0.16, 0.05) * plume * smoothstep(0.73, 0.9, current.r);
        }
        if (rain > 0.0 && water_m < 0.02) {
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


CELL_VERTEX = """
#version 330
uniform mat4 projection_view;
uniform float pixels;
in vec3 center;
in float radius;
in float kind;
in float energy;
in float linked;
in float health;
in float mutated;
out float species;
out float reserve;
flat out float bonded;
out float hp;
flat out float mutant;
out float depth;
out float size;
void main() {
    gl_Position = projection_view * vec4(center, 1.0);
    depth = gl_Position.w;
    size = radius;
    gl_PointSize = clamp(2.0 * pixels * radius / max(0.001, gl_Position.w), 1.0, 1024.0);
    species = kind;
    reserve = energy;
    bonded = linked;
    hp = health;
    mutant = mutated;
}
"""

CELL_FRAGMENT = """
#version 330
in float species;
in float reserve;
flat in float bonded;
in float hp;
flat in float mutant;
in float depth;
in float size;
uniform float depth_scale;
out vec4 color;
void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r = length(p);
    if (hp == 0.0) {
        gl_FragDepth = gl_FragCoord.z;
        // The torn membrane shrinks as the fungus consumes the body.
        float edge = 0.86 + 0.08 * sin(7.0 * atan(p.y, p.x)) + 0.06 * sin(17.0 * p.x);
        if (r > edge || (r < 0.65 && p.x + 0.45 * p.y > 0.05)) discard;
        vec3 husk = mix(vec3(0.38, 0.33, 0.27), vec3(0.78, 0.68, 0.49), reserve);
        color = vec4(husk * (0.67 + 0.55 * smoothstep(0.55, edge, r)), 1.0);
        return;
    }
    if (r > 1.0) discard;
    float z = sqrt(1.0 - r * r);
    // Resolve overlapping membranes by their curved surface, not their centers.
    float front = max(0.001, depth - size * z);
    gl_FragDepth = gl_FragCoord.z - depth_scale * (1.0 / front - 1.0 / depth);
    vec3 normal = vec3(p, z);
    vec3 tint = species < 1.5 ? vec3(0.12, 0.98, 0.71) : vec3(1.0, 0.32, 0.22);
    float glow = pow(1.0 - z, 2.0);
    float shading = 0.54 + 0.45 * max(0.0, dot(normal, normalize(vec3(-0.5, -0.4, 1.0))));
    vec3 cell = tint * shading * (0.72 + 0.28 * reserve);
    cell *= 1.0 - 0.46 * (1.0 - smoothstep(0.23, 0.31, length(p - vec2(0.13, 0.1))));
    float membrane = smoothstep(0.78, 0.94, r);
    cell += 0.25 * glow + 0.72 * pow(max(0, dot(normal, normalize(vec3(-0.46, -0.4, 0.8)))), 36.0);
    cell += tint * (0.18 + 0.32 * reserve) * membrane;
    if (species > 1.5) cell *= 1.0 - 0.36 * smoothstep(0.2, 0.7, sin(20.0 * r));
    if (mutant > 0.0) {
        float ring = smoothstep(0.48, 0.53, r) * (1.0 - smoothstep(0.62, 0.67, r));
        vec3 marker = vec3(0.45, 0.94, 1.0);
        if (mutant > 1.5) marker = vec3(0.86, 0.52, 1.0);
        if (mutant > 2.5) marker = vec3(1.0, 0.52, 0.17);
        cell = mix(cell, marker, ring);
    }
    if (bonded > 0.0) {
        float ring = smoothstep(0.75, 0.90, r) * (1.0 - smoothstep(0.94, 1.0, r));
        vec3 rim = vec3(1.0, 0.84, 0.28);
        if (bonded == 2.0) rim = vec3(0.38, 0.71, 1.0);
        if (bonded == 3.0) rim = vec3(1.0, 0.96, 0.80);
        if (bonded == 4.0) rim = vec3(1.0, 0.66, 0.08);
        cell = mix(cell, rim, 0.88 * ring);
    }
    if (hp < 0.999 && r > 0.75 && atan(p.y, p.x) > 6.2831853 * hp - 3.14159265) {
        cell *= 0.25;
    }
    color = vec4(cell, 1.0);
}
"""


FUNGUS_VERTEX = """
#version 330
uniform mat4 projection_view;
in vec3 point, normal, tint;
in vec4 base;
out vec3 skin;
void main() {
    vec3 p = base.xyz + point * base.w;
    gl_Position = projection_view * vec4(p, 1.0);
    float light = 0.58 + 0.42 * max(0.0, dot(normal, normalize(vec3(-0.5, 0.4, 1.0))));
    skin = tint * light;
}
"""

FUNGUS_FRAGMENT = """
#version 330
in vec3 skin;
out vec4 color;
void main() {
    color = vec4(skin, 1.0);
}
"""


class MicroscopeRenderer:
    def __init__(self, context):
        self.context = context
        self.program = context.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)
        self.program["grain"].value = 0
        n = 321
        axis = np.linspace(-1, 1, n, dtype="f4")
        coords = np.stack(np.meshgrid(axis, axis), axis=-1)
        left = np.arange(n * n, dtype="u4").reshape(n, n)[:-1, :-1]
        indices = np.stack((left, left + 1, left + n, left + 1, left + 1 + n, left + n), axis=-1)
        self.surface = context.vertex_array(
            self.program, [(context.buffer(coords.tobytes()), "2f", "grid")],
            context.buffer(indices.tobytes()),
        )
        self.cell_program = context.program(vertex_shader=CELL_VERTEX, fragment_shader=CELL_FRAGMENT)
        self.cell_program["depth_scale"].value = NEAR * FAR / (FAR - NEAR)
        self.cell_data = context.buffer(reserve=9 * 4)
        self.spheres = context.vertex_array(
            self.cell_program,
            [(self.cell_data, "3f 1f 1f 1f 1f 1f 1f", "center", "radius", "kind", "energy",
              "linked", "health", "mutated")]
        )
        self.fungus_program = context.program(vertex_shader=FUNGUS_VERTEX, fragment_shader=FUNGUS_FRAGMENT)
        self.fungus_data = context.buffer(reserve=4 * 4)
        self.strands = FungalStrands(context)
        mesh = context.buffer(plant_mesh(FUNGI).tobytes())
        self.nodes = context.vertex_array(
            self.fungus_program, [(mesh, "3f 3f 3f", "point", "normal", "tint"),
                                  (self.fungus_data, "4f /i", "base")]
        )

    def draw_cells(self, scope, matrix):
        if not scope.colony:
            return
        offset = Vec3(scope.x_m, scope.y_m, scope.height_m)
        origin = np.array(scope.colony_center - offset)
        data = []
        nodes = []
        links = []
        for cell in scope.colony.cells:
            center = (origin + cell.position_um * 1e-6) / scope.width_m
            radius = cell.radius_um * 1e-6 / scope.width_m
            mutation = FEEDER_MARKERS.get(cell.feeder_mutation, bool(cell.hunter_mutation))
            data.append((*center, radius, cell.kind, min(1.0, cell.energy / 20),
                         cell.bond_role + bool(cell.partners), cell.hp / cell.max_hp, mutation))
        for body in scope.colony.bodies:
            radius = body.radius_um * body.nutrients ** (1 / 3) * 1e-6 / scope.width_m
            if not scope.free and (abs(origin[0] + body.position_um[0] * 1e-6) > scope.width_m * (0.5 + radius)
                                   or abs(origin[1] + body.position_um[1] * 1e-6) > scope.width_m * (0.5 + radius)):
                continue
            center = (origin + body.position_um * 1e-6) / scope.width_m
            data.append((*center, radius, body.kind, body.nutrients, 0, 0, 0))
        if not data:
            return
        payload = np.asarray(data, dtype="f4").tobytes()
        if self.cell_data.size < len(payload):
            self.cell_data.orphan(len(payload))
        self.cell_data.write(payload)
        self.cell_program["projection_view"].value = tuple(matrix)
        self.cell_program["pixels"].value = self.context.viewport[2]
        self.context.enable(moderngl.PROGRAM_POINT_SIZE)
        self.spheres.render(moderngl.POINTS, vertices=len(data))
        self.context.disable(moderngl.PROGRAM_POINT_SIZE)
        for fungus in scope.colony.ecosystem.fungi:
            size = fungus.diameter_um * 1e-6 / scope.width_m
            if size * self.context.viewport[2] < 1:
                continue
            base = (origin + fungus.position_um * 1e-6) / scope.width_m
            if fungus.parent:
                root = (origin + fungus.parent.position_um * 1e-6) / scope.width_m
                root[2] += 0.5 * fungus.parent.diameter_um * 1e-6 / scope.width_m
                width = max(0.7e-6 / scope.width_m, 1 / self.context.viewport[2])
                links.append((*root, *base[:2], base[2] + 0.5 * size, width))
            if not scope.free and max(abs(base[0]), abs(base[1])) > 0.5 + size:
                continue
            nodes.append((*base, size))
        self.strands.program["projection_view"].value = tuple(matrix)
        self.strands.draw(links)
        if nodes:
            payload = np.asarray(nodes, dtype="f4").tobytes()
            if self.fungus_data.size < len(payload):
                self.fungus_data.orphan(len(payload))
            self.fungus_data.write(payload)
            self.fungus_program["projection_view"].value = tuple(matrix)
            self.nodes.render(instances=len(nodes))

    def draw(self, scope, aspect, time, fluid):
        water = scope.water_m()
        if not scope.free:
            scope.height_m = min(water, scope.height_m)
        self.context.clear(*(0.023, 0.16, 0.20) if water else (0.16, 0.14, 0.13))
        self.context.enable(moderngl.DEPTH_TEST)
        matrix = scope.projection(aspect)
        self.program["projection_view"].value = tuple(matrix)
        self.program["free_cam"].value = scope.free
        self.program["vent_count"].value = len(scope.vents)
        vents = np.zeros((MAX_VENTS, 3), dtype="f4")
        vents[:len(scope.vents)] = np.asarray(scope.vents).reshape(-1, 3)
        self.program["vents"].write(vents.tobytes())
        self.program["offset_m"].value = (scope.x_m, scope.y_m)
        self.program["site"].value = tuple(scope.origin * 7.43)
        self.program["width_m"].value = scope.width_m
        self.program["water_m"].value = water
        self.program["height_m"].value = scope.height_m
        self.program["rain"].value = scope.world.water_cycle.at(scope.direction)[0]
        self.program["plume"].value = min(1.0, (fluid.temperature_c - AMBIENT_C) / 300) if fluid else 0
        self.program["time"].value = time
        self.surface.render()
        self.draw_cells(scope, matrix)
        self.context.disable(moderngl.DEPTH_TEST)
