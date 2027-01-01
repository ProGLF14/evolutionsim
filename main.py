"""Explore the rocky world in 3D."""

from math import atan, atan2, cos, degrees, hypot, pi, radians, sin, sqrt

import moderngl
import numpy as np
import pyglet
from pyglet.math import Mat4, Vec3
from pyglet.window import key, mouse

from cells import ARMOR, DODGE, FEEDER
from creatures import CreatureRenderer
from evolution import Animal, Multicellular
from flight import Flight, LOCAL_RANGE_KM
from microscope import Microscope, MicroscopeRenderer, distance_label
from render import Globe
from timeline import HEIGHT, Timeline
from vents import AMBIENT_C
from world import EARTH_GRAVITY, World


class Viewer(pyglet.window.Window):
    def __init__(self, world: World):
        super().__init__(width=1080, height=760, caption="Evolution Simulator",
                         resizable=True, visible=False)
        self.set_minimum_size(620, 440)
        self.world = world
        self.gl = moderngl.create_context()
        self.globe = Globe(self.gl, world)
        self.micro_renderer = MicroscopeRenderer(self.gl)
        self.creature_renderer = CreatureRenderer(self.gl)
        self.timeline = Timeline()
        self.watched = None
        self.following = False
        self.study_stage = None
        self.shore = None
        self.orbit_angle = 0.0
        self.camera_zoom = 1.0
        self.scope = None
        self.vent_target = None
        self.scale_line = pyglet.shapes.Rectangle(0, 0, 1, 3, color=(240, 245, 250))
        self.scale_text = pyglet.text.Label("", font_size=10, anchor_x="center")
        self.map_border = pyglet.shapes.Rectangle(0, 0, 1, 1, color=(190, 210, 221))
        self.map_pin = pyglet.shapes.Circle(0, 0, 4, color=(255, 235, 157))
        self.feeder_count = pyglet.text.Label("", font_size=11, color=(70, 239, 185, 255))
        self.feeder_trait = pyglet.text.Label("", font_size=10, color=(130, 239, 206, 255))
        self.hunter_count = pyglet.text.Label("", font_size=11, color=(255, 130, 105, 255))
        self.hunter_trait = pyglet.text.Label("", font_size=10, color=(255, 174, 141, 255))
        self.events = pyglet.text.Label("", font_size=10, color=(225, 235, 245, 255))
        self.bands = pyglet.text.Label("", font_size=10, color=(255, 222, 104, 255))
        self.fungi = pyglet.text.Label("", font_size=10, color=(255, 255, 255, 255))
        self.mutation = pyglet.text.Label("", font_size=10, color=(225, 235, 245, 255))
        self.colony_panel = pyglet.shapes.Rectangle(10, 0, 174, 79, color=(10, 22, 35, 200))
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
        self.footer = pyglet.shapes.Rectangle(0, 0, 0, 65 + HEIGHT, color=(11, 15, 22, 210))
        self.pointer = None
        self.flight = None
        self.pressed = set()
        self.hint = ""
        self.reset_view()
        pyglet.clock.schedule(self.update_water)
        self.set_visible(True)

    def update_water(self, dt):
        if self.timeline.paused:
            return
        speed = self.timeline.speed
        if speed > 1 and self.watched is None:
            group, _ = self.world.vent_field.nearest(self.camera()[-1][0])
            if group:
                self.watched = self.world.colony_at(group[0])
        last_tick = self.world.water_cycle.time
        last_epoch = self.world.terrain.epoch
        self.world.advance(dt * speed, accelerated=speed >= 50)
        if last_epoch != self.world.terrain.epoch:
            self.globe.update_terrain()
            if self.flight:
                self.flight.update_ground()
            if self.shore is not None:
                dry = self.world.terrain.elevation_at(*self.shore) > self.world.sea_level_km + 0.1
                if not dry or self.world.water_cycle.at(self.shore)[1] > 4:
                    self.shore = None
        if last_tick != self.world.water_cycle.time:
            self.globe.update_water()

    def reset_view(self):
        self.following = False
        if self.scope:
            self.end_scope()
        self.vent_target = None
        self.end_flight()
        self.longitude = 0.0
        self.latitude = 0.22
        self.clearance = 2.1 * self.world.radius_km
        self.look_up = False
        self.zoom_target = None
        self.hint = ""

    def start_flight(self):
        if self.clearance > LOCAL_RANGE_KM:
            self.hint = "Zoom closer to use free camera"
            return
        eye, backward, _, _, _ = self.camera()
        self.flight = Flight(self.world, eye, backward)
        self.hint = ""
        self.look_up = False
        self.zoom_target = None
        self.vent_target = None
        self.set_exclusive_mouse(True)
        pyglet.clock.schedule(self.update_flight)

    def visit_vent(self):
        self.following = False
        if self.scope:
            self.end_scope()
        if self.flight:
            self.end_flight()
        group, distance = self.world.vent_field.nearest(self.camera()[-1][0])
        if not group:
            self.hint = "No underwater vent fields"
            return
        if distance < 1:
            groups = self.world.vent_field.groups
            group = groups[(groups.index(group) + 1) % len(groups)]
        self.vent_target = group[0]
        self.watched = self.world.colony_at(self.vent_target)
        x, y, z = self.vent_target.direction
        self.longitude = atan2(x, z)
        self.latitude = atan2(y, hypot(x, z))
        self.clearance = 0.06
        self.zoom_target = None
        self.look_up = False
        self.hint = ""

    def start_scope(self, width_m, target=None):
        self.following = False
        if self.flight:
            target = self.pick(self.width / 2, self.height / 2)
            if target is None:
                target = self.flight.frame[0]
            self.end_flight()
        elif self.vent_target:
            target = Vec3(*self.vent_target.direction)
        elif target is None:
            target = self.pick(*self.pointer) if self.pointer else None
            if target is None:
                target = self.camera()[-1][0]
        self.scope = Microscope(self.world, target, width_m)
        if self.scope.colony:
            self.watched = self.scope.colony
        if self.scope.colony_center and hypot(*self.scope.colony_center[:2]) < 0.45:
            self.scope.height_m = float(self.scope.colony_center.z)
        if self.vent_target:
            self.vent_target = None
        self.look_up = False
        self.zoom_target = None
        self.hint = ""

    def end_scope(self):
        self.following = False
        if self.scope.free:
            self.toggle_micro_flight()
        target = self.scope.direction
        self.longitude = atan2(target.x, target.z)
        self.latitude = atan2(target.y, hypot(target.x, target.z))
        self.clearance = 0.06
        self.scope = None
        self.zoom_target = None

    def toggle_micro_flight(self):
        self.scope.toggle_flight()
        self.pressed.clear()
        self.set_exclusive_mouse(self.scope.free)
        if self.scope.free:
            pyglet.clock.schedule(self.update_flight)
        else:
            pyglet.clock.unschedule(self.update_flight)

    def draw_map(self, elapsed):
        # Render the same camera and scene as the last non-microscope zoom.
        scope = self.scope
        width = min(220, self.width // 4)
        height = round(width * self.height / self.width)
        x, y = self.width - width - 18, self.height - height - 55
        self.map_border.position = (x - 2, y - 2)
        self.map_border.width, self.map_border.height = width + 4, height + 4
        self.map_border.draw()
        fw, fh = self.get_framebuffer_size()
        rect = (round(x * fw / self.width), round(y * fh / self.height),
                round(width * fw / self.width), round(height * fh / self.height))
        self.gl.viewport = rect
        self.gl.scissor = rect
        self.gl.clear(0.012, 0.21, 0.30)
        self.gl.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        frame = scope.origin, scope.east, scope.north
        clearance = 0.06
        tilt = radians(52) / (1 + clearance / 3)
        backward = scope.origin * cos(tilt) - scope.north * sin(tilt)
        eye = backward * clearance
        view = Mat4.look_at(eye, Vec3(0, 0, 0), backward.cross(scope.east))
        fov = 2 * degrees(atan(self.height * self.pixel_scale / 2))
        projection = Mat4.perspective_projection(self.width / self.height, 0.0024, 0.72, fov)
        light = (scope.origin - scope.east * 1.1 + scope.north * 0.85).normalize()
        altitude = self.world.terrain.elevation_at(*scope.origin) + clearance * cos(tilt)
        self.globe.draw(projection @ view, eye, light, frame, clearance, altitude, elapsed, False)
        self.gl.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.gl.scissor = None
        self.gl.viewport = (0, 0, fw, fh)
        position = scope.east * scope.x_m + scope.north * scope.y_m + scope.origin * scope.height_m
        loc = projection @ view @ pyglet.math.Vec4(*(position / 1000), 1)
        pin_x = 0.5 + 0.5 * loc.x / loc.w if loc.w > 0 else 0.5
        pin_y = 0.5 + 0.5 * loc.y / loc.w if loc.w > 0 else 1.0
        self.map_pin.position = (x + width * max(0.025, min(0.975, pin_x)),
                                 y + height * max(0.035, min(0.965, pin_y)))
        self.map_pin.draw()

    def draw_scope(self):
        scope = self.scope
        self.globe.grain.use(location=0)
        fluid = self.world.vent_field.sample(scope.direction, scope.height_m)
        elapsed = self.world.time
        self.micro_renderer.draw(scope, self.height / self.width, elapsed, fluid)
        self.draw_map(elapsed)
        self.header.y = self.height - self.header.height
        self.header.width = self.footer.width = self.width
        self.header.draw()
        self.footer.draw()
        self.title.text = f"Microscope    {distance_label(scope.width_m)} across"
        self.title.position = (20, self.height - 27, 0)
        width, label = scope.scale_bar(self.width)
        self.scale_line.width = width
        self.scale_line.position = (self.width - width - 24, self.height - 21)
        self.scale_text.text = label
        self.scale_text.position = (self.width - width - 72, self.height - 25, 0)
        self.scale_line.draw()
        self.scale_text.draw()
        if scope.colony:
            mutation = scope.colony.last_mutation
            if mutation:
                kind, generation, name, change = mutation
                species = "Feeder" if kind == FEEDER else "Hunter"
                trait = {"radius_um": "Size", "speed_um_s": "Speed",
                         "upkeep": "Upkeep", "efficiency": "Energy gain"}[name]
                self.mutation.text = f"{species} G{generation}   ·   {trait} {change:+.1f}%"
                self.mutation.position = (20, self.height - 183, 0)
            linked = sum(bool(cell.partners) for cell in scope.colony.cells)
            groups = len(scope.colony.ecosystem.groups)
            self.bands.text = f"Linked  {linked}    ·    Groups  {groups}"
            self.events.text = (f"Births  {scope.colony.births}   ·   Eaten  {scope.colony.meals}"
                                f"   ·   Bodies  {len(scope.colony.bodies)}")
            self.bands.position = (20, self.height - 137, 0)
            ecosystem = scope.colony.ecosystem
            self.fungi.text = f"Fungi  {len(ecosystem.fungi)}    ·    Feeding  {len(ecosystem.feeding)}"
            self.fungi.position = (20, self.height - 160, 0)
            hunter_trait = scope.colony.last_hunter_mutation
            dodgers = sum(cell.feeder_mutation == DODGE for cell in scope.colony.cells)
            armored = sum(cell.feeder_mutation == ARMOR for cell in scope.colony.cells)
            show_feeder = dodgers or armored or scope.colony.dodges
            if show_feeder:
                self.feeder_trait.text = (f"Dodgers  {dodgers}   ·   Armored  {armored}"
                                          f"   ·   Dodges  {scope.colony.dodges}")
                self.feeder_trait.position = (20, self.height - 206, 0)
            if hunter_trait:
                self.hunter_trait.text = f"Hunter   ·   {hunter_trait}   ·   Twin births  {scope.colony.twin_births}"
                self.hunter_trait.position = (20, self.height - (229 if show_feeder else 206), 0)
            self.colony_panel.width = max(self.events.content_width, self.bands.content_width,
                                          self.fungi.content_width,
                                          self.feeder_trait.content_width if show_feeder else 0,
                                          self.hunter_trait.content_width if hunter_trait else 0,
                                          self.mutation.content_width if mutation else 0) + 20
            self.colony_panel.height = 149 if mutation else 125
            if show_feeder:
                self.colony_panel.height += 23
            if hunter_trait:
                self.colony_panel.height += 23
            self.colony_panel.y = self.height - 51 - self.colony_panel.height
            self.colony_panel.draw()
            feeders, hunters = scope.colony.counts()
            self.feeder_count.text = f"Feeders  {feeders}"
            self.hunter_count.text = f"Hunters  {hunters}"
            self.feeder_count.position = (20, self.height - 66, 0)
            self.hunter_count.position = (20, self.height - 89, 0)
            self.events.position = (20, self.height - 113, 0)
            self.feeder_count.draw()
            self.hunter_count.draw()
            self.events.draw()
            self.bands.draw()
            self.fungi.draw()
            if mutation:
                self.mutation.draw()
            if show_feeder:
                self.feeder_trait.draw()
            if hunter_trait:
                self.hunter_trait.draw()
        water = scope.water_m()
        rain = self.world.water_cycle.at(scope.direction)[0]
        if fluid and fluid.temperature_c > AMBIENT_C + 0.01:
            status = (f"{fluid.temperature_c:.1f} °C   ·   Sulfide {fluid.sulfide_mg_l:.1f}"
                      f"   ·   Iron {fluid.iron_mg_l:.1f}   ·   Silica {fluid.silica_mg_l:.1f} mg/L")
        elif water > 0:
            status = f"Water  {distance_label(water)}    ·    Focus  {distance_label(scope.height_m)} above rock"
        else:
            status = "Dry rock"
        if rain > 0.05 and not fluid:
            status += f"    ·    Rain  {rain:.1f} mm/h"
        self.readout.text = status
        self.readout.position = (self.width // 2, 41 + HEIGHT, 0)
        if scope.free:
            self.controls.text = "Mouse look   ·   WASD move   ·   Q/E down/up   ·   Shift faster   ·   F exit flight"
        else:
            self.controls.text = "Scroll zoom   ·   Drag pan   ·   Q/E focus   ·   F free camera   ·   M or Esc exit"
        self.controls.position = (self.width // 2, 15 + HEIGHT, 0)
        for label in (self.title, self.readout, self.controls):
            label.draw()

    def end_flight(self):
        if self.flight is None:
            return
        outward = self.flight.frame[0]
        self.longitude = atan2(outward.x, outward.z)
        self.latitude = atan2(outward.y, hypot(outward.x, outward.z))
        self.clearance = max(0.06, self.flight.clearance)
        self.flight = None
        self.pressed.clear()
        self.set_exclusive_mouse(False)
        pyglet.clock.unschedule(self.update_flight)

    def update_flight(self, dt):
        if self.scope and self.scope.free:
            self.scope.move(self.pressed, dt)
        elif self.flight:
            self.flight.move(self.pressed, dt)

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
        subject = self.study_subject() if self.watched else None
        if self.following and not self.scope and (subject is None or isinstance(subject, Multicellular)):
            self.vent_target = self.watched.vent
            self.start_scope(0.00045)
            self.following = True
        if self.following and subject and not isinstance(subject, Multicellular):
            self.scope = None
            self.draw_growth(subject)
        elif self.scope:
            if self.following and subject:
                center = np.asarray(self.scope.colony_center) + subject.center_um * 1e-6
                self.scope.x_m, self.scope.y_m, self.scope.height_m = map(float, center)
            self.draw_scope()
        else:
            self.draw_world()
        self.timeline.draw(self.width, self.world.time, subject)

    def study_subject(self):
        ecosystem = self.watched.ecosystem
        if self.following and self.study_stage is not None:
            selected = ecosystem.subjects.get(self.study_stage)
            if selected:
                return selected
        return ecosystem.featured

    def follow_life(self):
        current = self.study_subject() if self.following else None
        if self.scope:
            self.end_scope()
        if self.flight:
            self.end_flight()
        if self.watched is None:
            self.visit_vent()
        if self.watched is None:
            return
        self.shore = None
        self.camera_zoom = 1
        self.orbit_angle = 0
        self.study_stage = None
        if current:
            ecosystem = self.watched.ecosystem
            stages = list(ecosystem.subjects)
            key = current.kind if isinstance(current, Animal) else current.stage
            self.study_stage = stages[(stages.index(key) + 1) % len(stages)]
        subject = self.watched.ecosystem.subjects.get(self.study_stage, self.watched.ecosystem.featured)
        if subject is None or isinstance(subject, Multicellular):
            self.vent_target = self.watched.vent
            self.start_scope(0.00045)
        else:
            self.vent_target = None
        self.following = True

    def find_shore(self):
        terrain = self.world.terrain
        # Select a low, dry patch near the ancestral vent.
        level = self.world.sea_level_km
        # Allow for the extra close-up rock relief and avoid flooded rain basins.
        heights = terrain.heights[::4, ::4]
        dry = (heights > level + 0.10) & (self.world.water_cycle.water_mm < 4)
        candidates = self.world.water_cycle.directions[dry & (heights < level + 0.4)]
        if not len(candidates):
            candidates = self.world.water_cycle.directions[dry]
        if not len(candidates):
            candidates = terrain.directions[terrain.heights > level]
        if not len(candidates):
            return None
        return Vec3(*map(float, candidates[np.argmax(candidates @ self.watched.vent.direction)]))

    def draw_growth(self, form):
        animal = isinstance(form, Animal)
        land = not animal or form.on_land
        if land and self.shore is None:
            self.shore = self.find_shore()
        if land and self.shore is None:
            self.hint = "No dry land remains"
            self.following = False
            self.draw_world()
            return
        outward = self.shore if land else Vec3(*self.watched.vent.direction)
        self.latitude = atan2(outward.y, hypot(outward.x, outward.z))
        self.longitude = atan2(outward.x, outward.z)
        east = Vec3(cos(self.longitude), 0, -sin(self.longitude))
        north = outward.cross(east)
        frame = (outward, east, north)
        light = (outward - east * 0.65 - north * 0.85).normalize()
        size = float(form.length_m) / 1000
        distance = size * (1.85 if animal else 2.8) * self.camera_zoom
        right = east * cos(self.orbit_angle) + north * sin(self.orbit_angle)
        backward = (outward * 0.34 - outward.cross(right)).normalize()
        up = backward.cross(right)
        origin = outward * (0 if land else self.watched.vent.height_m / 1000 + 0.001)
        target = origin + outward * ((0.23 if animal else 0.48) * size)
        eye = target + backward * distance
        view = Mat4.look_at(eye, target, up)
        fov = 2 * degrees(atan(self.height * self.pixel_scale / 2))
        projection = Mat4.perspective_projection(self.width / self.height,
                                                  distance * 0.01, distance * 80, fov)
        self.gl.clear(0.012, 0.21, 0.30)
        if land:
            self.globe.draw_sky(outward, -backward, right * (self.width * self.pixel_scale / 2),
                                up * (self.height * self.pixel_scale / 2), light)
        self.gl.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.globe.draw(projection @ view, eye, light, frame, distance,
                        1 if land else -1, self.world.time, False, specimen=form)
        if animal:
            self.creature_renderer.draw(form, projection @ view, frame, light, self.world.time, origin)
        self.gl.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.header.y = self.height - self.header.height
        self.header.width = self.footer.width = self.width
        self.header.draw()
        self.footer.draw()
        self.title.text = f"{form.stage}    {distance_label(form.length_m)}"
        self.title.position = (20, self.height - 27, 0)
        self.stats.position = (self.width - self.stats.content_width - 20, self.height - 25, 0)
        kind = "Hunter" if animal and form.kind != FEEDER else "Feeder"
        self.readout.text = f"{kind} lineage   ·   {form.founder_cells} founding cells   ·   Generation {form.generation}"
        if animal:
            self.readout.text += f"   ·   Population {form.population}"
        self.readout.position = (self.width // 2, 41 + HEIGHT, 0)
        self.controls.text = "Drag to orbit   ·   Scroll to zoom   ·   C next stage   ·   Esc return"
        self.controls.position = (self.width // 2, 15 + HEIGHT, 0)
        for label in (self.title, self.stats, self.readout, self.controls):
            label.draw()

    def draw_world(self):
        if self.flight:
            frame = self.flight.frame
            forward, right, up = self.flight.view()
            backward = -forward
            clearance = self.flight.clearance
            eye_height = self.flight.altitude - self.world.sea_level_km
            eye = frame[0] * clearance
            eye_km = self.flight.position
        else:
            eye, backward, right, up, frame = self.camera()
            clearance = self.clearance
            eye_height = (eye.length() - 1) * self.world.radius_km - self.world.sea_level_km
            eye_km = eye * self.world.radius_km
        if eye_height < 0:
            self.gl.clear(0.012, 0.21, 0.30)
        else:
            self.gl.clear(0.043, 0.059, 0.085)
        outward, east, north = frame
        light = (outward - east * 1.1 + north * 0.85).normalize()
        looking_up = self.look_up and eye_height < 0
        local = self.flight or (clearance <= LOCAL_RANGE_KM and not looking_up)
        screen_right = right * (self.width * self.pixel_scale / 2)
        screen_up = up * (self.height * self.pixel_scale / 2)
        if self.flight:
            near, far = min(0.02, clearance * 0.04), 2 * self.world.radius_km
            if eye_height >= 0:
                self.globe.draw_sky(outward, forward, screen_right, screen_up, light)
        elif looking_up:
            backward = -outward
            up = north
            near, far = 0.0000001, 4
        elif clearance <= LOCAL_RANGE_KM:
            eye = backward * clearance
            near, far = clearance * 0.04, clearance * 12
        else:
            near, far = min(0.01, clearance / self.world.radius_km * 0.04), 20
        self.gl.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        view = Mat4.look_at(eye, eye - backward, up)
        fov = 2 * degrees(atan(self.height * self.pixel_scale / 2))
        projection = Mat4.perspective_projection(self.width / self.height, near, far, fov)
        elapsed = self.world.time
        self.globe.draw(projection @ view, eye, light, frame, clearance,
                        eye_height, elapsed, looking_up, self.flight)
        if eye_height >= 0:
            units = 1 if local else self.world.radius_km
            weather_time = self.world.time
            self.globe.weather.draw(eye_km, -backward, screen_right, screen_up, light,
                                    (near * units, far * units), weather_time)
        self.gl.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.draw_labels(eye_height, looking_up)

    def draw_labels(self, eye_height, looking_up):
        self.header.y = self.height - self.header.height
        self.header.width = self.footer.width = self.width
        self.header.draw()
        self.footer.draw()
        title = f"Sea level   +{self.world.water_cycle.sea_level_mm:,.1f} mm"
        if eye_height < 0:
            title = f"Underwater   {abs(eye_height) * 1000:,.0f} m deep"
        elif self.flight or self.clearance <= LOCAL_RANGE_KM:
            title = f"Altitude   {eye_height * 1000:,.0f} m"
        if title != self.title.text:
            self.title.text = title
        if self.vent_target:
            controls = "M inspect outlet   ·   V next field   ·   F free camera   ·   R reset"
        elif self.flight:
            controls = "Mouse to look   ·   WASD to move   ·   Q/E down/up   ·   M microscope   ·   F or Esc to exit"
        elif eye_height < 0:
            controls = "Hold right mouse to look up   ·   F free camera   ·   M microscope   ·   R reset"
        elif self.clearance <= LOCAL_RANGE_KM:
            controls = "Drag to rotate   ·   Scroll to zoom   ·   F free camera   ·   M microscope   ·   R reset"
        else:
            controls = "Drag to rotate   ·   Scroll to zoom   ·   V visit vents   ·   M microscope   ·   R reset"
        if self.controls.text != controls:
            self.controls.text = controls
        self.title.position = (20, self.height - 27, 0)
        self.stats.position = (self.width - self.stats.content_width - 20, self.height - 25, 0)
        self.readout.position = (self.width // 2, 41 + HEIGHT, 0)
        self.controls.position = (self.width // 2, 15 + HEIGHT, 0)
        if self.vent_target:
            vent = self.vent_target
            group, _ = self.world.vent_field.nearest(vent.direction)
            readout = (f"{len(group)} vents   ·   Source {vent.source_depth_km:,.0f} km deep"
                       f"   ·   {vent.fluid.temperature_c:.0f} °C   ·   {vent.flow_l_s:.1f} L/s"
                       f"   ·   {vent.heat_kw / 1000:.1f} MW")
        elif self.flight:
            readout = (f"Free camera    ·    {self.flight.clearance * 1000:,.0f} m above rock"
                       f"    ·    Scroll for speed  {self.flight.speed * 1000:,.0f} m/s")
        else:
            readout = self.hint or ("Water surface" if looking_up else self.inspect())
        if readout != self.readout.text:
            self.readout.text = readout
        for label in (self.title, self.stats, self.readout, self.controls):
            label.draw()

    def pick(self, x, y):
        if y < self.footer.height or y >= self.height - self.header.height:
            return None
        if self.flight:
            eye = self.flight.position / self.world.radius_km
            forward, right, up = self.flight.view()
            backward = -forward
            frame = self.flight.frame
        else:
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
        rain, retained = self.world.water_cycle.at(point)
        if elevation < self.world.sea_level_km:
            height = f"Water depth  {self.world.water_depth_km(*point) * 1000:,.0f} m"
        else:
            height = f"Ground  +{elevation * 1000:,.0f} m"
            if retained > 0.05:
                height += f"    Water  {retained:.1f} mm"
        if rain > 0.05:
            height += f"    Rain  {rain:.1f} mm/h"
        return f"{latitude:+.2f}° lat    {longitude:+.2f}° lon    {height}"

    def on_mouse_motion(self, x, y, dx, dy):
        if self.scope and self.scope.free:
            self.scope.turn(dx, dy)
            return
        if self.flight:
            self.flight.turn(dx, dy)
            return
        self.hint = ""
        if self.pointer != (x, y):
            self.zoom_target = None
        self.pointer = (x, y)

    def on_mouse_leave(self, x, y):
        self.pointer = None
        self.look_up = False
        self.zoom_target = None

    def on_mouse_press(self, x, y, button, modifiers):
        if button == mouse.LEFT and y < HEIGHT and x >= self.timeline.stage.x - self.timeline.stage.content_width:
            self.follow_life()
            return
        if button == mouse.LEFT and self.timeline.click(x, y):
            return
        if self.following:
            return
        if button == mouse.RIGHT and not self.flight and not self.scope:
            self.look_up = True

    def on_mouse_release(self, x, y, button, modifiers):
        if button == mouse.RIGHT:
            self.look_up = False

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        if self.following and not self.scope:
            if buttons & mouse.LEFT:
                self.orbit_angle -= dx * 0.008
            return
        if self.scope:
            if self.scope.free:
                self.scope.turn(dx, dy)
            elif buttons & mouse.LEFT:
                self.following = False
                self.scope.pan(dx, dy, self.width)
            return
        if self.flight:
            self.flight.turn(dx, dy)
            return
        self.pointer = (x, y)
        self.zoom_target = None
        if buttons & mouse.LEFT:
            self.vent_target = None
            speed = self.clearance / self.world.radius_km * self.pixel_scale
            self.longitude -= dx * speed / max(0.05, cos(self.latitude))
            self.latitude = max(-pi / 2, min(pi / 2, self.latitude - dy * speed))

    def on_mouse_scroll(self, x, y, scroll_x, scroll_y):
        if self.following and not self.scope:
            self.camera_zoom = max(0.55, min(3, self.camera_zoom * 0.85**scroll_y))
            return
        if self.scope:
            if self.scope.zoom(scroll_y):
                self.end_scope()
            return
        if self.flight:
            self.flight.adjust_speed(scroll_y)
            return
        self.hint = ""
        if self.pointer != (x, y) or scroll_y < 0:
            self.zoom_target = None
        self.pointer = (x, y)
        if scroll_y > 0 and self.clearance <= 0.06 and not self.look_up:
            target = self.zoom_target if self.zoom_target is not None else self.pick(x, y)
            if self.vent_target:
                target = Vec3(*self.vent_target.direction)
            if target is not None:
                self.start_scope(Microscope.MAX_WIDTH, target)
                self.scope.zoom(scroll_y)
            return
        self.vent_target = None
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
        if self.timeline.key_press(symbol):
            return
        if symbol == key.R:
            self.reset_view()
        elif symbol == key.V:
            self.visit_vent()
        elif symbol == key.C:
            self.follow_life()
        elif self.following and not self.scope:
            if symbol == key.ESCAPE:
                self.following = False
                self.clearance = 0.06
                self.vent_target = None
        elif self.scope:
            if symbol == key.F or (symbol == key.ESCAPE and self.scope.free):
                self.following = False
                self.toggle_micro_flight()
            elif symbol in (key.M, key.ESCAPE):
                self.end_scope()
            elif self.scope.free:
                self.pressed.add(symbol)
            elif symbol in (key.Q, key.E):
                self.following = False
                self.scope.focus(1 if symbol == key.E else -1)
        elif symbol == key.M:
            self.start_scope(0.001)
        elif self.flight:
            if symbol in (key.F, key.ESCAPE):
                self.end_flight()
            else:
                self.pressed.add(symbol)
        elif symbol == key.F:
            self.start_flight()
        else:
            super().on_key_press(symbol, modifiers)

    def on_key_release(self, symbol, modifiers):
        self.pressed.discard(symbol)

    def on_deactivate(self):
        if self.scope and self.scope.free:
            self.toggle_micro_flight()
        self.end_flight()

    def on_close(self):
        if self.scope and self.scope.free:
            self.toggle_micro_flight()
        self.end_flight()
        pyglet.clock.unschedule(self.update_water)
        super().on_close()


if __name__ == "__main__":
    Viewer(World())
    pyglet.app.run()
