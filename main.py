"""Explore the rocky world in 3D."""

from math import atan, atan2, cos, degrees, hypot, pi, sin, sqrt

import moderngl
import pyglet
from pyglet.math import Mat4, Vec3
from pyglet.window import key, mouse

from render import Globe
from world import EARTH_GRAVITY, World


class Viewer(pyglet.window.Window):
    def __init__(self, world: World):
        super().__init__(width=1080, height=760, caption="Evolution Simulator",
                         resizable=True, visible=False)
        self.set_minimum_size(620, 440)
        self.world = world
        self.gl = moderngl.create_context()
        self.globe = Globe(self.gl, world)
        self.title = pyglet.text.Label("Rocky world", font_size=15, weight="bold")
        self.stats = pyglet.text.Label(
            f"{world.radius_km:,.0f} km radius    ·    "
            f"{world.surface_gravity / EARTH_GRAVITY:.1f} g    "
            f"({world.surface_gravity:.3f} m/s²)", font_size=11,
        )
        self.readout = pyglet.text.Label("", font_size=12, anchor_x="center")
        self.controls = pyglet.text.Label(
            "Drag to rotate     ·     Scroll to zoom     ·     R to reset",
            font_size=11, color=(160, 177, 193, 255), anchor_x="center",
        )
        self.header = pyglet.shapes.Rectangle(0, 0, 0, 40, color=(11, 15, 22, 210))
        self.footer = pyglet.shapes.Rectangle(0, 0, 0, 65, color=(11, 15, 22, 210))
        self.pointer = None
        self.reset_view()
        self.set_visible(True)

    def reset_view(self):
        self.longitude = 0.0
        self.latitude = 0.22
        self.distance = 3.1

    @property
    def pixel_scale(self):
        """Keep the globe between the labels when the window changes size."""
        return 0.72 / min(self.width - 20, self.height - 140)

    def camera(self):
        lon, lat = self.longitude, self.latitude
        outward = Vec3(sin(lon) * cos(lat), sin(lat), cos(lon) * cos(lat))
        right = Vec3(cos(lon), 0, -sin(lon))
        return outward, right, outward.cross(right)

    def on_draw(self):
        self.gl.viewport = (0, 0, *self.get_framebuffer_size())
        self.gl.clear(0.043, 0.059, 0.085)
        self.gl.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        outward, right, up = self.camera()
        eye = outward * self.distance
        light = (outward - right * 1.1 + up * 0.85).normalize()
        view = Mat4.look_at(eye, Vec3(0, 0, 0), up)
        fov = 2 * degrees(atan(self.height * self.pixel_scale / 2))
        projection = Mat4.perspective_projection(self.width / self.height, 0.01, 20, fov)
        self.globe.draw(projection @ view, eye, light)
        self.gl.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

        self.header.y = self.height - self.header.height
        self.header.width = self.footer.width = self.width
        self.header.draw()
        self.footer.draw()
        self.title.position = (20, self.height - 27, 0)
        self.stats.position = (self.width - self.stats.content_width - 20, self.height - 25, 0)
        self.readout.position = (self.width // 2, 41, 0)
        self.controls.position = (self.width // 2, 15, 0)
        readout = self.inspect()
        if readout != self.readout.text:
            self.readout.text = readout
        for label in (self.title, self.stats, self.readout, self.controls):
            label.draw()

    def inspect(self):
        if self.pointer is None:
            return ""
        x, y = self.pointer
        if y < self.footer.height or y >= self.header.y:
            return ""
        outward, right, up = self.camera()
        scale = self.pixel_scale
        ray = (right * ((x - self.width / 2) * scale)
               + up * ((y - self.height / 2) * scale) - outward).normalize()
        eye = outward * self.distance
        # Intersect the viewing ray with the local radius, refining for terrain.
        closest = -eye.dot(ray)
        radius = 1.0
        for _ in range(3):
            discriminant = closest**2 - self.distance**2 + radius**2
            if discriminant < 0:
                return ""
            point = eye + ray * (closest - sqrt(discriminant))
            elevation = self.world.terrain.elevation_at(*point)
            radius = 1 + elevation / self.world.radius_km

        latitude = degrees(atan2(point.y, hypot(point.x, point.z)))
        longitude = degrees(atan2(point.x, point.z))
        return f"{latitude:+.1f}° lat    {longitude:+.1f}° lon    {elevation * 1000:+,.0f} m"

    def on_mouse_motion(self, x, y, dx, dy):
        self.pointer = (x, y)

    def on_mouse_leave(self, x, y):
        self.pointer = None

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        self.pointer = (x, y)
        if buttons & mouse.LEFT:
            speed = (self.distance - 1) * self.pixel_scale
            self.longitude -= dx * speed
            self.latitude = max(-pi / 2, min(pi / 2, self.latitude - dy * speed))

    def on_mouse_scroll(self, x, y, scroll_x, scroll_y):
        self.pointer = (x, y)
        distance = 1 + (self.distance - 1) * 0.8**scroll_y
        self.distance = max(1.05, min(6, distance))

    def on_key_press(self, symbol, modifiers):
        if symbol == key.R:
            self.reset_view()
        else:
            super().on_key_press(symbol, modifiers)


if __name__ == "__main__":
    Viewer(World())
    pyglet.app.run()
