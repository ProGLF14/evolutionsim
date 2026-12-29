"""Animated clouds and showers shared by the orbital and surface cameras."""

import moderngl


SURFACE_MAP = """
uniform sampler2D hydrology;
vec2 surface_water(vec3 p) {
    vec2 uv = vec2(atan(p.x, p.z) / 6.2831853 + 0.5,
                   asin(clamp(p.y, -1.0, 1.0)) / 3.14159265 + 0.5);
    vec2 size = vec2(textureSize(hydrology, 0));
    uv = (uv * vec2(size.x, size.y - 1.0) + 0.5) / size;
    return textureLod(hydrology, uv, 0.0).rg;
}
"""

RAY_VERTEX_SHADER = """
#version 330
uniform vec3 forward;
uniform vec3 right;
uniform vec3 up;
out vec3 direction;

void main() {
    vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
    direction = forward + p.x * right + p.y * up;
    gl_Position = vec4(p, 0.0, 1.0);
}
"""

WEATHER_SHADER = """
#version 330
""" + SURFACE_MAP + """
uniform sampler3D grain;
uniform vec3 eye_km;
uniform vec3 light;
uniform vec2 clip_km;
uniform float radius;
uniform float time;
in vec3 direction;
out vec4 color;

// Sample a common wind field on the sphere, including across the longitude seam.
float clouds(vec3 p) {
    float angle = time * 0.00021 * (1.0 - 0.6 * p.y * p.y);
    float c = cos(angle), s = sin(angle);
    p.xz = mat2(c, -s, s, c) * p.xz;
    vec3 warp = textureLod(grain, p * 0.09, 0.0).rgb - 0.5;
    vec3 q = p + 0.09 * warp;
    float bands = 0.12 * sin(13.0 * q.y + 3.0 * warp.x);
    float cover = textureLod(grain, q * 0.13, 0.0).r - 0.5;
    cover += 0.52 * (textureLod(grain, q * 0.32, 0.0).g - 0.5);
    cover += 0.30 * (textureLod(grain, q * 0.82, 0.0).b - 0.5);
    cover += 0.16 * (textureLod(grain, q * 2.5, 0.0).r - 0.5);
    cover += 0.08 * (textureLod(grain, q * 7.0, 0.0).g - 0.5);
    return cover + bands;
}

float local_clouds(vec3 p) {
    // Smaller clouds within the larger weather systems, shaped by the local wind.
    vec3 drift = vec3(time * 0.025, 0.0, time * 0.013);
    vec3 km = p * radius + drift;
    vec3 warp = textureLod(grain, km * 0.005, 0.0).rgb - 0.5;
    vec3 q = km + 4.0 * warp;
    float billows = textureLod(grain, q * 0.011, 0.0).r - 0.5;
    billows += 0.48 * (textureLod(grain, q * 0.029, 0.0).g - 0.5);
    billows += 0.22 * (textureLod(grain, q * 0.082, 0.0).b - 0.5);
    billows += 0.10 * (textureLod(grain, q * 0.18, 0.0).r - 0.5);
    return billows;
}

float rain(vec3 ray, vec3 outward) {
    // Streaks fall along local gravity, also when the camera looks away from the horizon.
    vec3 east = normalize(cross(vec3(0.0, 1.0, 0.001), outward));
    vec3 north = cross(outward, east);
    vec2 wind = vec2(dot(ray, east), dot(ray, north));
    float azimuth = atan(wind.x, wind.y);
    float elevation = asin(clamp(dot(ray, outward), -1.0, 1.0));
    vec2 cells = vec2(azimuth * 165.0, elevation * 26.0 + time * 19.0);
    cells.x += 3.5 * elevation;
    cells.y += fract(sin(floor(cells.x) * 21.1) * 327.1);
    vec2 id = floor(cells);
    float random = fract(sin(dot(id, vec2(23.34, 42.98))) * 1754.5);
    vec2 uv = fract(cells) - 0.5;
    float streak = 1.0 - smoothstep(0.025, 0.20, abs(uv.x));
    return streak * smoothstep(0.91, 1.0, random) * (1.0 - smoothstep(0.05, 0.44, abs(uv.y)));
}

void main() {
    vec3 ray = normalize(direction);
    vec3 outward = normalize(eye_km);
    float altitude = length(eye_km) - radius;
    float cloud_height = 5.0;
    bool below = altitude < cloud_height;
    float along = dot(eye_km, ray);
    float d = along * along + (cloud_height - altitude) * (2.0 * radius + cloud_height + altitude);
    float range = -along + (below ? 1.0 : -1.0) * sqrt(max(0.0, d));
    float alpha = 0.0;
    vec3 tint = vec3(0.0);
    float depth = 1.0;
    if (d >= 0.0 && range > 0.0) {
        vec3 p = normalize(eye_km + range * ray);
        float density = clouds(p);
        float relief = density - clouds(normalize(p + 0.004 * light));
        float sun = max(0.0, dot(light, p));
        float detail = 0.0;
        float nearby = 1.0 - smoothstep(40.0, 240.0, range);
        if (nearby > 0.0) {
            detail = local_clouds(p);
            density += nearby * (0.64 * detail + 0.06);
            relief += nearby * (detail - local_clouds(normalize(p + 0.00045 * light)));
        }
        if (below) {
            float storm = smoothstep(0.26, 0.62, density);
            tint = mix(vec3(0.96, 0.97, 0.99), vec3(0.30, 0.34, 0.40), storm);
            tint += 0.18 * detail + 0.55 * relief;
        } else {
            tint = vec3(0.77, 0.82, 0.90) * (0.3 + 0.8 * sun) + 1.2 * relief;
            tint += detail * 0.09;
        }
        alpha = smoothstep(0.07, 0.34, density) * 0.92;
        // Match the depth buffer so mountains can rise through the clouds.
        float z = range / length(direction);
        depth = clip_km.y * (1.0 - clip_km.x / max(z, clip_km.x)) / (clip_km.y - clip_km.x);
    }
    if (below && altitude < 4.9 && dot(outward, ray) < 0.98) {
        float shower = surface_water(outward).x / 30.0;
        float drop = shower * rain(ray, outward) * 0.46;
        if (drop > 0.005) {
            // Blend rain over clouds only when the sky is in front of the terrain.
            if (dot(ray, outward) < 0.0) alpha = 0.0;
            float combined = drop + alpha * (1.0 - drop);
            tint = mix(tint, vec3(0.82, 0.88, 0.96), drop / combined);
            alpha = combined;
            depth = 0.0;
        }
    }
    if (alpha < 0.005) discard;
    gl_FragDepth = depth;
    color = vec4(tint, alpha);
}
"""


class Weather:
    def __init__(self, context, radius_km):
        self.context = context
        self.program = context.program(vertex_shader=RAY_VERTEX_SHADER, fragment_shader=WEATHER_SHADER)
        self.program["radius"].value = radius_km
        self.program["grain"].value = 0
        self.program["hydrology"].value = 2
        self.screen = context.vertex_array(self.program, [])

    def draw(self, eye_km, forward, right, up, light, clip_km, time):
        for name, value in zip(("eye_km", "forward", "right", "up", "light", "clip_km"),
                               (eye_km, forward, right, up, light, clip_km)):
            self.program[name].value = tuple(value)
        self.program["time"].value = time
        self.context.enable(moderngl.BLEND)
        self.context.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.screen.render(vertices=3)
        self.context.disable(moderngl.BLEND)
