"""Free flight in kilometers, using the planet's radial direction as up."""

from math import asin, atan2, cos, pi, sin

from pyglet.math import Vec3
from pyglet.window import key


LOCAL_RANGE_KM = 40


class Flight:
    def __init__(self, world, eye, backward):
        self.world = world
        self.position = eye * world.radius_km
        self.update_ground()
        self.speed = max(0.008, min(1.0, self.clearance * 0.25))
        outward, east, north = self.frame
        self.yaw = atan2(-backward.dot(east), -backward.dot(north))
        self.pitch = asin(max(-1, min(1, -backward.dot(outward))))

    def update_ground(self):
        outward = self.position.normalize()
        longitude = atan2(outward.x, outward.z)
        east = Vec3(cos(longitude), 0, -sin(longitude))
        self.frame = outward, east, outward.cross(east)
        self.ground = self.world.terrain.detailed_elevation(outward, self.world.radius_km)
        distance = self.position.length() - self.world.radius_km - self.ground
        self.clearance = max(0.01, min(LOCAL_RANGE_KM, distance))
        self.altitude = self.ground + self.clearance
        self.position = outward * (self.world.radius_km + self.altitude)

    def adjust_speed(self, steps):
        self.speed = max(0.001, min(2.0, self.speed * 1.25**steps))

    def turn(self, dx, dy):
        self.yaw = (self.yaw + dx * 0.003) % (2 * pi)
        self.pitch = max(-pi / 2, min(pi / 2, self.pitch + dy * 0.003))

    def view(self):
        outward, east, north = self.frame
        heading = north * cos(self.yaw) + east * sin(self.yaw)
        right = east * cos(self.yaw) - north * sin(self.yaw)
        forward = heading * cos(self.pitch) + outward * sin(self.pitch)
        return forward, right, right.cross(forward)

    def move(self, pressed, dt):
        forward, right, _ = self.view()
        longitudinal = int(key.W in pressed) - int(key.S in pressed)
        lateral = int(key.D in pressed) - int(key.A in pressed)
        rise = key.E in pressed or key.SPACE in pressed
        descend = key.Q in pressed or key.LCTRL in pressed or key.RCTRL in pressed
        vertical = int(rise) - int(descend)
        travel = forward * longitudinal + right * lateral + self.frame[0] * vertical
        if travel.length() < 1e-8:
            return
        speed = self.speed
        if key.LSHIFT in pressed or key.RSHIFT in pressed:
            speed *= 4
        self.position += travel.normalize() * (speed * min(dt, 0.1))
        self.update_ground()
