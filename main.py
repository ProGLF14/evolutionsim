"""Explore the rocky world in 3D."""

from math import atan, atan2, cos, degrees, hypot, pi, radians, sin, sqrt
from time import monotonic

import moderngl
import pyglet
from pyglet.math import Mat4, Vec3
from pyglet.window import key, mouse

from render import Globe, LOCAL_RANGE_KM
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
            "Drag to rotate     ·     Scroll to zoom or dive     ·     R to reset",
            font_size=11, color=(160, 177, 193, 255), anchor_x="center",
        )
        self.header = pyglet.shapes.Rectangle(0, 0, 0, 40, color=(11, 15, 22, 210))
        self.footer = pyglet.shapes.Rectangle(0, 0, 0, 65, color=(11, 15, 22, 210))
        self.pointer = None
        self.started = monotonic()
        self.reset_view()
        self.set_visible(True)

    def reset_view(self):
        self.longitude = 0.0
        self.latitude = 0.22
        self.clearance = 2.1 * self.world.radius_km
        self.look_up = False
        self.zoom_target = None

    @property
    def pixel_scale(self):
        """Keep the globe between the labels when the window changes size."""
        return 0.72 / min(self.width - 20, self.height - 140)

    def camera(self):
        lon, lat = self.longitude, self.latitude
        outward = Vec3(sin(lon) * cos(lat), sin(lat), cos(lon) * cos(lat))
        right = Vec3(cos(lon), 0, -sin(lon))
        north = outward.cross(right)
        ground = self.world.terrain.elevation_at(*outward)
        radius = self.world.radius_km
        # Approach the selected rock, including when it lies below sea level.
        # Turn from an overhead view to an oblique one as the ground gets closer.
        tilt = radians(52) / (1 + self.clearance / 3)
        backward = outward * cos(tilt) - north * sin(tilt)
        target = outward * (1 + ground / radius)
        eye = target + backward * (self.clearance / radius)
        return eye, backward, right, backward.cross(right), (outward, right, north)

    def on_draw(self):
        self.gl.viewport = (0, 0, *self.get_framebuffer_size())
        eye, backward, right, up, frame = self.camera()
        eye_height = (eye.length() - 1) * self.world.radius_km
        if eye_height < 0:
            self.gl.clear(0.012, 0.21, 0.30)
        else:
            self.gl.clear(0.043, 0.059, 0.085)
        self.gl.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        outward, _, north = frame
        light = (outward - right * 1.1 + north * 0.85).normalize()
        # Use the surface point as the origin of the detailed mesh.
        looking_up = self.look_up and eye_height < 0
        if looking_up:
            backward = -outward
            up = north
            near, far = 0.0000001, 4
        elif self.clearance < LOCAL_RANGE_KM:
            eye = backward * self.clearance
            near, far = self.clearance * 0.04, self.clearance * 12
        else:
            near, far = min(0.01, self.clearance / self.world.radius_km * 0.04), 20
        view = Mat4.look_at(eye, eye - backward, up)
        fov = 2 * degrees(atan(self.height * self.pixel_scale / 2))
        projection = Mat4.perspective_projection(self.width / self.height, near, far, fov)
        self.globe.draw(projection @ view, eye, light, frame, self.clearance,
                        eye_height, monotonic() - self.started, looking_up)
        self.gl.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

        self.header.y = self.height - self.header.height
        self.header.width = self.footer.width = self.width
        self.header.draw()
        self.footer.draw()
        title = "Rocky world"
        if eye_height < 0:
            title = f"Underwater   {abs(eye_height) * 1000:,.0f} m deep"
        elif self.clearance < LOCAL_RANGE_KM:
            title = f"Altitude   {eye_height * 1000:,.0f} m"
        if title != self.title.text:
            self.title.text = title
        controls = ("Hold right mouse to look up     ·     Scroll to dive or rise     ·     R to reset"
                    if eye_height < 0 else "Drag to rotate     ·     Scroll to zoom or dive     ·     R to reset")
        if self.controls.text != controls:
            self.controls.text = controls
        self.title.position = (20, self.height - 27, 0)
        self.stats.position = (self.width - self.stats.content_width - 20, self.height - 25, 0)
        self.readout.position = (self.width // 2, 41, 0)
        self.controls.position = (self.width // 2, 15, 0)
        readout = "Water surface" if looking_up else self.inspect()
        if readout != self.readout.text:
            self.readout.text = readout
        for label in (self.title, self.stats, self.readout, self.controls):
            label.draw()

    def pick(self, x, y):
        if y < self.footer.height or y >= self.height - self.header.height:
            return None
        eye, backward, right, up, frame = self.camera()
        scale = self.pixel_scale
        ray = (right * ((x - self.width / 2) * scale)
               + up * ((y - self.height / 2) * scale) - backward).normalize()
        # Start at the focal elevation so picking also works below sea level.
        radius = 1 + self.world.terrain.elevation_at(*frame[0]) / self.world.radius_km
        closest = -eye.dot(ray)
        for _ in range(3):
            discriminant = closest**2 - eye.dot(eye) + radius**2
            if discriminant < 0:
                return None
            distance = closest - sqrt(discriminant)
            if distance <= 0:
                return None
            point = eye + ray * distance
            elevation = self.world.terrain.elevation_at(*point)
            radius = 1 + elevation / self.world.radius_km
        return point.normalize()

    def inspect(self):
        if self.pointer is None:
            return ""
        point = self.pick(*self.pointer)
        if point is None:
            return ""
        elevation = self.world.terrain.elevation_at(*point)
        latitude = degrees(atan2(point.y, hypot(point.x, point.z)))
        longitude = degrees(atan2(point.x, point.z))
        if elevation < 0:
            height = f"Water depth  {-elevation * 1000:,.0f} m"
        else:
            height = f"Ground  +{elevation * 1000:,.0f} m"
        return f"{latitude:+.2f}° lat    {longitude:+.2f}° lon    {height}"

    def on_mouse_motion(self, x, y, dx, dy):
        if self.pointer != (x, y):
            self.zoom_target = None
        self.pointer = (x, y)

    def on_mouse_leave(self, x, y):
        self.pointer = None
        self.look_up = False
        self.zoom_target = None

    def on_mouse_press(self, x, y, button, modifiers):
        if button == mouse.RIGHT:
            self.look_up = True

    def on_mouse_release(self, x, y, button, modifiers):
        if button == mouse.RIGHT:
            self.look_up = False

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        self.pointer = (x, y)
        self.zoom_target = None
        if buttons & mouse.LEFT:
            speed = self.clearance / self.world.radius_km * self.pixel_scale
            self.longitude -= dx * speed / max(0.05, cos(self.latitude))
            self.latitude = max(-pi / 2, min(pi / 2, self.latitude - dy * speed))

    def on_mouse_scroll(self, x, y, scroll_x, scroll_y):
        if self.pointer != (x, y) or scroll_y < 0:
            self.zoom_target = None
        self.pointer = (x, y)
        new_clearance = max(0.06, min(5 * self.world.radius_km, self.clearance * 0.8**scroll_y))
        if new_clearance < self.clearance and not self.look_up:
            if self.zoom_target is None:
                self.zoom_target = self.pick(x, y)
            if self.zoom_target is not None:
                # Preserve the original destination throughout a sequence of scrolls.
                fraction = 1 - new_clearance / self.clearance
                target = self.camera()[-1][0].lerp(self.zoom_target, fraction)
                self.latitude = atan2(target.y, hypot(target.x, target.z))
                self.longitude = atan2(target.x, target.z)
        self.clearance = new_clearance

    def on_key_press(self, symbol, modifiers):
        if symbol == key.R:
            self.reset_view()
        else:
            super().on_key_press(symbol, modifiers)


if __name__ == "__main__":
    Viewer(World())
    pyglet.app.run()
