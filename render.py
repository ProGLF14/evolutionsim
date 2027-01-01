"""Build and draw the rocky surface and its water layer with OpenGL."""

import moderngl
import numpy as np

from evolution import FUNGI, Growth
from flight import LOCAL_RANGE_KM
from terrain import ROCK_DETAIL
from vegetation import VegetationRenderer
from vent_render import VentRenderer
from weather import RAY_VERTEX_SHADER, SURFACE_MAP, Weather

SKY_FRAGMENT_SHADER = """
#version 330
uniform vec3 outward;
uniform vec3 light;
in vec3 direction;
out vec4 color;

void main() {
    vec3 ray = normalize(direction);
    float elevation = max(0.0, dot(ray, outward));
    vec3 sky = mix(vec3(0.62, 0.60, 0.56), vec3(0.16, 0.32, 0.47), sqrt(elevation));
    float sun = max(0.0, dot(ray, light));
    sky += vec3(0.45, 0.36, 0.22) * pow(sun, 18.0);
    color = vec4(sky, 1.0);
}
"""


VERTEX_SHADER = """
#version 330
uniform mat4 projection_view;
uniform bool water;
uniform float sea_level;
uniform float radius;
in vec3 position;
in vec3 normal;
in float elevation;
out vec3 point;
out vec3 surface_normal;
out float height;

void main() {
    point = water ? normalize(position) * (1.0 + sea_level / radius) : position;
    surface_normal = normal;
    height = elevation;
    gl_Position = projection_view * vec4(point, 1.0);
}
"""

TERRAIN_SHADER = """
float rock_relief(vec3 km) {
    float relief = 0.0;
    for (int i = 0; i < 4; ++i) {
        vec3 layer = layers[i];
        relief += (texture(grain, km * layer.x)[int(layer.y)] - 0.5) * layer.z;
    }
    return relief;
}

float elevation_at(vec3 direction) {
    vec2 uv = vec2(atan(direction.x, direction.z) / 6.2831853 + 0.5,
                   asin(clamp(direction.y, -1.0, 1.0)) / 3.14159265 + 0.5);
    vec2 size = vec2(textureSize(elevations, 0));
    uv = (uv * vec2(size.x, size.y - 1.0) + 0.5) / size;
    return texture(elevations, uv).r;
}

float local_height(vec3 direction) {
    float bed = elevation_at(direction);
    float detail = smoothstep(0.0, 0.1, abs(bed));
    if (!flying) detail *= 1.0 - smoothstep(80.0, 160.0, span);
    float relief = rock_relief(direction * radius);
    return bed + detail * (flying || specimen ? relief : clamp(relief, -0.09 * span, 0.09 * span));
}
"""

LOCAL_VERTEX_SHADER = """
#version 330
uniform float sea_level;
uniform mat4 projection_view;
uniform sampler2D elevations;
uniform sampler3D grain;
uniform vec3 center;
uniform vec3 east;
uniform vec3 north;
uniform float radius;
uniform float span;
uniform float ground;
uniform bool flying;
uniform bool specimen;
uniform vec3 layers[4];
uniform bool water;
in vec2 offset;
out vec3 point;
out vec3 surface_normal;
out float height;
""" + TERRAIN_SHADER + """
void main() {
    // A dense patch follows the camera, including across the poles and seam.
    vec2 delta = offset * span;
    if (flying || specimen) {
        // Spread the outer vertices out to the horizon while retaining detail nearby.
        float range = log(1.0 + 0.4 * radius / span);
        delta = sign(offset) * span * (exp(abs(offset) * range) - 1.0);
    }
    vec3 direction = normalize(center + (delta.x * east + delta.y * north) / radius);
    height = local_height(direction);
    // Roughness at scales smaller than the global elevation grid.
    vec3 km = direction * radius;
    float detail = smoothstep(0.0, 0.1, abs(height));
    if (!flying) detail *= 1.0 - smoothstep(80.0, 160.0, span);
    // Project relative to the selected ground point, in kilometers. This
    // preserves meter-scale detail even when the planet is thousands of km wide.
    float altitude = water ? sea_level : height;
    float distance = length(center * radius + delta.x * east + delta.y * north);
    float scale = (radius + altitude) / distance;
    float drop = dot(delta, delta) * scale / (radius + distance);
    float reference = specimen ? local_height(center) : ground;
    point = scale * (delta.x * east + delta.y * north) + center * (altitude - reference - drop);
    float step_km = flying ? max(0.001, length(delta) / 24.0) : span / 160.0;
    float dx = rock_relief(km + east * step_km) - rock_relief(km - east * step_km);
    float dy = rock_relief(km + north * step_km) - rock_relief(km - north * step_km);
    surface_normal = normalize(direction - (east * dx + north * dy) * detail / (2.0 * step_km));
    gl_Position = projection_view * vec4(point, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 330
""" + SURFACE_MAP + """
uniform float sea_level;
uniform vec3 eye;
uniform vec3 light;
uniform sampler3D grain;
uniform float radius;
uniform float clearance;
uniform float eye_height;
uniform bool water;
uniform bool local;
uniform bool flying;
uniform bool specimen;
uniform vec3 origin;
uniform float time;
uniform sampler2D cover;
uniform bool fungi_present;
in vec3 point;
in vec3 surface_normal;
in float height;
out vec4 color;

void main() {
    vec3 view = normalize(eye - point);
    vec3 km = local ? origin + point : point * radius;
    vec3 radial = normalize(km);
    vec2 wet = surface_water(radial);
    float distance_km = length(eye - point) * (local ? 1.0 : radius);
    float closeup = 1.0 - smoothstep(2.0, 120.0, clearance);
    float fog = flying ? 1.0 - exp(-distance_km / (5.0 + 1.4 * clearance)) : 0.0;
    vec3 sky = vec3(0.62, 0.60, 0.56);
    vec3 coarse = texture(grain, km * 0.002).rgb - 0.5;
    vec3 medium = texture(grain, km * 0.029).rgb - 0.5;
    vec3 fine = texture(grain, km * 0.32).rgb - 0.5;
    vec3 chips = texture(grain, km * 2.8).rgb - 0.5;
    vec3 grit = texture(grain, km * 14.0).rgb - 0.5;
    vec3 sand = texture(grain, km * 57.0).rgb - 0.5;
    vec3 detail = coarse + medium * 0.8 + fine * 0.65 + chips * 0.45 + grit * 0.32 + sand * 0.24;

    if (water) {
        if (height >= sea_level) discard;
        vec3 ripples = texture(grain, km * 1.7 + vec3(time * 0.06, 0, 0)).rgb - 0.5;
        vec3 rain = texture(grain, km * 15.0 + vec3(time * 0.5, 0, 0)).rgb - 0.5;
        vec3 waves = normalize(radial + 0.16 * (fine + ripples + grit * 0.55)
                               + 0.3 * rain * wet.x / 30.0);
        float facing = abs(dot(view, waves));
        float reflection = pow(1.0 - facing, 4.0);
        float sparkle = pow(max(0.0, dot(reflect(-light, waves), view)), 70.0);
        if (eye_height < 0.0) {
            vec3 refracted = normalize(-view + (waves - radial) * 1.3);
            float light_in = max(0.0, dot(refracted, light));
            vec3 ceiling = vec3(0.08, 0.52, 0.68) + vec3(0.54, 0.64, 0.54) * pow(light_in, 6.0);
            ceiling *= 0.9 + 0.45 * (ripples.x + grit.y);
            ceiling += vec3(0.18, 0.33, 0.36) * pow(1.0 - abs(ripples.y + fine.z), 16.0);
            float mist = 1.0 - exp(-0.3 * distance_km);
            color = vec4(mix(ceiling, vec3(0.012, 0.21, 0.30), mist), 1.0);
            return;
        }
        float depth = smoothstep(0.0, 4.0, sea_level - height);
        vec3 sea = mix(vec3(0.035, 0.52, 0.57), vec3(0.012, 0.13, 0.26), depth);
        sea *= 0.4 + 0.7 * max(dot(radial, light), 0.0);
        sea += vec3(0.34, 0.49, 0.57) * reflection + sparkle * 0.7;
        float opacity = mix(0.76 + 0.22 * depth, 0.51 + 0.19 * depth, closeup);
        color = vec4(mix(sea, sky, fog), min(1.0, opacity + reflection * 0.55 + sparkle + fog));
        return;
    }

    // Iron-rich bare rock. Fine fractures and mineral flecks remain fixed in place.
    vec3 rock = mix(vec3(0.40, 0.18, 0.10), vec3(0.76, 0.37, 0.20),
                    smoothstep(-2.0, 5.0, height + 0.7 * coarse.x));
    rock *= 1.0 + 0.46 * detail.x;
    rock *= 1.0 + 0.22 * (sand.g + grit.r);
    float cracks = 1.0 - smoothstep(0.0, 0.05, abs(fine.y + 0.4 * chips.y + 0.3 * grit.y));
    rock *= 1.0 - 0.28 * cracks;
    vec3 normal = surface_normal;
    if (local) {
        vec3 slope = normalize(cross(dFdx(point), dFdy(point)));
        normal = normalize(mix(surface_normal, slope, 0.18));
    }
    vec3 n = normalize(normal + 0.24 * detail);
    float sun = max(dot(n, light), 0.0);
    float edge = pow(1.0 - max(dot(view, radial), 0.0), 4.0);
    vec3 lit = rock * (0.13 + 1.05 * sun) + edge * vec3(0.12, 0.14, 0.16);
    if (height >= sea_level) {
        vec2 coordinates = vec2(atan(radial.x, radial.z) / 6.2831853 + 0.5,
                                asin(clamp(radial.y, -1.0, 1.0)) / 3.14159265 + 0.5);
        float growth = texture(cover, coordinates).r;
        float fungi = fungi_present ? smoothstep(0.1, 0.55, -growth * (1.0 + medium.x + fine.y)) : 0.0;
        lit = mix(lit, vec3(0.65, 0.43, 0.19) * (0.3 + 0.8 * sun), fungi);
        float green = smoothstep(0.24, 0.72, growth + growth * (medium.x + fine.y) * 0.65);
        vec3 plants = mix(vec3(0.09, 0.24, 0.105), vec3(0.39, 0.48, 0.14), coarse.x + 0.5);
        lit = mix(lit, plants * (0.25 + 0.88 * sun) * (1.0 + 0.4 * detail.x), green);
        // Rain darkens the bedrock. Excess water collects in low spots.
        float damp = smoothstep(0.0, 3.0, wet.y) * (1.0 - smoothstep(30.0, 300.0, clearance));
        float pool = smoothstep(2.0, 14.0, wet.y - 16.0 * (0.5 + fine.x));
        pool *= 1.0 - smoothstep(1.0, 30.0, clearance);
        float sheen = pow(max(0.0, dot(reflect(-light, n), view)), 20.0);
        lit *= 1.0 - 0.42 * damp;
        lit += damp * sheen * vec3(0.48, 0.53, 0.57);
        lit = mix(lit, vec3(0.05, 0.19, 0.24) + vec3(0.13) * sheen, pool * 0.85);
        if (specimen) {
            float shadow = length(point / clearance * vec3(1.0, 2.6, 0.0));
            lit *= 0.58 + 0.42 * smoothstep(0.025, 0.16, shadow);
        }
    }
    if (eye_height < 0.0) {
        // Underwater, distant rock fades into blue water. Keep the nearby bed visible.
        float haze = 1.0 - exp(-0.24 * distance_km);
        float caustic = texture(grain, km * 1.5 + vec3(time * 0.04, 0, 0)).g - 0.5;
        float glint = pow(max(0.0, 1.0 - abs(fine.x + caustic + grit.z * 0.3) * 7.0), 3.0);
        lit = lit * vec3(0.72, 1.15, 1.35) + vec3(0.025, 0.11, 0.14);
        lit += vec3(0.14, 0.26, 0.25) * glint * exp(0.4 * height);
        lit = mix(lit, vec3(0.012, 0.21, 0.30), haze);
    } else {
        lit = mix(lit, sky, fog);
    }
    color = vec4(lit, 1.0);
}
"""


def triangles(rows, columns, wrap):
    ids = np.arange(rows * columns, dtype=np.uint32).reshape(rows, columns)
    left = ids[:-1] if wrap else ids[:-1, :-1]
    right = np.roll(left, -1, axis=1) if wrap else ids[:-1, 1:]
    return np.stack((left, right, left + columns,
                     right, right + columns, left + columns), axis=-1)


def mesh(world):
    terrain = world.terrain
    heights = terrain.heights
    # Use the reference radius as one scene unit. Keep actual elevation ratios.
    points = terrain.directions * (1 + heights[..., None] / world.radius_km)
    east = np.roll(points, -1, axis=1) - np.roll(points, 1, axis=1)
    north = np.gradient(points, axis=0)
    normals = np.cross(east, north)
    normals[[0, -1]] = terrain.directions[[0, -1]]
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    vertices = np.concatenate((points, normals, heights[..., None]), axis=-1)

    # Connect each longitude to the next, including the seam.
    return vertices.astype("f4"), triangles(*heights.shape, wrap=True)


class Globe:
    def __init__(self, context, world):
        self.context = context
        self.world = world
        self.weather = Weather(context, world.radius_km)
        self.vent_renderer = VentRenderer(context, world)
        self.sky_program = context.program(vertex_shader=RAY_VERTEX_SHADER,
                                           fragment_shader=SKY_FRAGMENT_SHADER)
        self.sky = context.vertex_array(self.sky_program, [])
        self.program = context.program(vertex_shader=VERTEX_SHADER,
                                       fragment_shader=FRAGMENT_SHADER)
        self.local_program = context.program(vertex_shader=LOCAL_VERTEX_SHADER,
                                             fragment_shader=FRAGMENT_SHADER)
        self.vegetation = VegetationRenderer(context, TERRAIN_SHADER)
        grain = world.terrain.grain
        self.grain = context.texture3d((64, 64, 64), 3, grain.tobytes())
        self.grain.build_mipmaps()
        self.surface_map = context.texture(world.water_cycle.land.shape[::-1], 2, dtype="f4")
        self.surface_map.repeat_y = False
        self.update_water()
        self.local_program["layers"].write(np.array(ROCK_DETAIL, dtype="f4").tobytes())
        for program in (self.program, self.local_program):
            program["grain"].value = 0
            program["hydrology"].value = 2
            program["radius"].value = world.radius_km
        self.program["local"].value = False
        self.local_program["local"].value = True
        vertices, indices = mesh(world)
        self.vertex_buffer = context.buffer(vertices.tobytes())
        index_buffer = context.buffer(indices.tobytes())
        self.surface = context.vertex_array(
            self.program,
            [(self.vertex_buffer, "3f 3f 1f", "position", "normal", "elevation")],
            index_buffer,
        )

        heights = world.terrain.heights.astype("f4")
        self.elevations = context.texture(heights.shape[::-1], 1, heights.tobytes(), dtype="f4")
        self.elevations.repeat_y = False
        self.cover = context.texture(heights.shape[::-1], 1, world.terrain.cover.astype("f4").tobytes(), dtype="f4")
        self.cover.repeat_y = False
        self.program["cover"].value = 3
        self.local_program["cover"].value = 3
        self.local_program["elevations"].value = 1
        axis = np.linspace(-1, 1, 481, dtype="f4")
        offsets = np.stack(np.meshgrid(axis, axis), axis=-1)
        self.patch = context.vertex_array(
            self.local_program,
            [(context.buffer(offsets.tobytes()), "2f", "offset")],
            context.buffer(triangles(len(axis), len(axis), wrap=False).tobytes()),
        )

    def update_terrain(self):
        vertices, _ = mesh(self.world)
        self.vertex_buffer.write(vertices.tobytes())
        self.elevations.write(self.world.terrain.heights.astype("f4").tobytes())
        self.cover.write(self.world.terrain.cover.astype("f4").tobytes())

    def update_water(self):
        cycle = self.world.water_cycle
        data = np.stack((cycle.rain_mm_h, cycle.water_mm), axis=-1).astype("f4")
        self.surface_map.write(data.tobytes())

    def draw_sky(self, outward, forward, right, up, light):
        for name, value in zip(("outward", "forward", "right", "up", "light"),
                               (outward, forward, right, up, light)):
            self.sky_program[name].value = tuple(value)
        self.sky.render(vertices=3)

    def draw(self, projection_view, eye, light, frame, clearance, eye_height, time, looking_up,
             flight=None, specimen=None):
        self.grain.use(location=0)
        self.surface_map.use(location=2)
        self.cover.use(location=3)
        if flight is not None or (clearance <= LOCAL_RANGE_KM and not looking_up):
            program, surface = self.local_program, self.patch
            self.elevations.use(location=1)
            for name, vector in zip(("center", "east", "north"), frame):
                program[name].value = tuple(vector)
            ground = flight.ground if flight else self.world.terrain.elevation_at(*frame[0])
            program["ground"].value = ground
            program["origin"].value = tuple(frame[0] * (self.world.radius_km + ground))
            program["span"].value = clearance if flight or specimen else 4 * clearance
        else:
            program, surface = self.program, self.surface
        program["projection_view"].value = tuple(projection_view)
        program["eye"].value = tuple(eye)
        program["light"].value = tuple(light)
        program["clearance"].value = clearance
        program["sea_level"].value = self.world.sea_level_km
        program["eye_height"].value = eye_height
        program["time"].value = time
        program["flying"].value = flight is not None
        program["specimen"].value = specimen is not None
        # The cover texture updates every 300 seconds. Hide extinct patches immediately.
        program["fungi_present"].value = any(FUNGI in colony.ecosystem.growth
                                             for colony in self.world.colonies.values())
        if not looking_up:
            program["water"].value = False
            surface.render()
            if program is self.local_program:
                if not specimen:
                    self.vent_renderer.draw(projection_view, frame, ground, light, time)
                if eye_height >= 0 and clearance < 0.2 and (not specimen or isinstance(specimen, Growth)):
                    forms = {stage: form for colony in self.world.colonies.values()
                             for stage, form in colony.ecosystem.growth.items()}
                    if specimen:
                        forms[specimen.stage] = specimen
                    self.vegetation.draw(program, light, forms, specimen)
        if eye_height < 0 and (looking_up or flight):
            program["water"].value = True
            self.context.cull_face = "front"
            surface.render()
            self.context.cull_face = "back"
        elif eye_height >= 0:
            program["water"].value = True
            self.context.enable(moderngl.BLEND)
            self.context.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            surface.render()
            self.context.disable(moderngl.BLEND)
