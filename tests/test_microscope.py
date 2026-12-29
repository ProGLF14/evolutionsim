"""Regression test for the corner map when the focus hits a sloping vent wall."""

import unittest

from pyglet.math import Vec3

from microscope import Microscope
from world import World


class MicroscopeMapTest(unittest.TestCase):
    def test_vent_wall_keeps_camera_height_a_python_scalar(self):
        world = World(seed=42)
        vent = world.vents[0]
        scope = Microscope(world, Vec3(*vent.direction), 1.31)
        scope.height_m = vent.height_m
        scope.pan(-660, 0, 1080)
        for _ in range(60):
            scope.focus(-1)

        self.assertGreater(scope.height_m, 0)
        self.assertLess(scope.height_m, vent.height_m)
        self.assertIs(type(scope.height_m), float)
        # The map projects the camera height along the planet's radial direction.
        self.assertAlmostEqual((scope.origin * scope.height_m).length(), scope.height_m)
