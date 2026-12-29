"""Build and draw a displaced, lit globe with OpenGL."""

import numpy as np


VERTEX_SHADER = """
#version 330
uniform mat4 projection_view;
in vec3 position;
in vec3 normal;
in float elevation;
out vec3 point;
out vec3 surface_normal;
out float height;

void main() {
    point = position;
    surface_normal = normal;
    height = elevation;
    gl_Position = projection_view * vec4(position, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 330
uniform vec3 eye;
uniform vec3 light;
uniform sampler3D grain;
in vec3 point;
in vec3 surface_normal;
in float height;
out vec4 color;

void main() {
    // Rock colors follow elevation in kilometers.
    vec3 rock = mix(vec3(0.10, 0.15, 0.22), vec3(0.27, 0.39, 0.43),
                    smoothstep(-6.0, -0.6, height));
    rock = mix(rock, vec3(0.56, 0.49, 0.35), smoothstep(-0.7, 0.5, height));
    rock = mix(rock, vec3(0.66, 0.39, 0.23), smoothstep(0.5, 3.0, height));
    rock = mix(rock, vec3(0.96, 0.91, 0.81), smoothstep(3.0, 7.0, height));

    // Fine surface texture stays fixed to the rock as the camera moves.
    vec3 grain1 = texture(grain, point * 5.0).rgb - 0.5;
    vec3 grain2 = texture(grain, point * 22.0).rgb - 0.5;
    vec3 grain3 = texture(grain, point * 95.0).rgb - 0.5;
    vec3 detail = grain1 + grain2 * 0.65 + grain3 * 0.4;
    rock *= 1.0 + 0.45 * detail.x;
    vec3 n = normalize(surface_normal + 0.36 * detail);
    vec3 view = normalize(eye - point);
    float sun = max(dot(n, light), 0.0);
    float edge = pow(1.0 - max(dot(view, normalize(point)), 0.0), 4.0);
    vec3 lit = rock * (0.13 + 1.05 * sun) + edge * vec3(0.12, 0.14, 0.16);
    color = vec4(lit, 1.0);
}
"""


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
    ids = np.arange(heights.size, dtype=np.uint32).reshape(heights.shape)
    left = ids[:-1]
    right = np.roll(left, -1, axis=1)
    stride = heights.shape[1]
    triangles = np.stack((left, right, left + stride,
                          right, right + stride, left + stride), axis=-1)
    return vertices.astype("f4"), triangles


class Globe:
    def __init__(self, context, world):
        self.program = context.program(vertex_shader=VERTEX_SHADER,
                                       fragment_shader=FRAGMENT_SHADER)
        rng = np.random.default_rng(world.seed)
        grain = rng.integers(0, 256, (64, 64, 64, 3), dtype=np.uint8)
        self.grain = context.texture3d((64, 64, 64), 3, grain.tobytes())
        self.grain.build_mipmaps()
        self.program["grain"].value = 0
        vertices, triangles = mesh(world)
        vertex_buffer = context.buffer(vertices.tobytes())
        index_buffer = context.buffer(triangles.tobytes())
        self.surface = context.vertex_array(
            self.program,
            [(vertex_buffer, "3f 3f 1f", "position", "normal", "elevation")],
            index_buffer,
        )

    def draw(self, projection_view, eye, light):
        self.grain.use(location=0)
        self.program["projection_view"].value = tuple(projection_view)
        self.program["eye"].value = tuple(eye)
        self.program["light"].value = tuple(light)
        self.surface.render()
