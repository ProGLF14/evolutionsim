import unittest
from unittest.mock import Mock

import numpy as np

from cells import Body, Cell, Colony, FEEDER, HUNTER
from evolution import BUSH, FUNGI, TREE, Ecosystem, GENERATION_SECONDS, MATURATION_SECONDS


def cell(x, kind=FEEDER):
    return Cell(kind, np.array([float(x), 0., 50.]), np.zeros(3), 10, can_band=True)


def link(a, b):
    a.partners.append(b)
    b.partners.append(a)


class EvolutionTest(unittest.TestCase):
    def test_division_does_not_found_a_lineage(self):
        colony = Colony(None, 42)
        parent = cell(0)
        child = colony.divide(parent)
        colony.ecosystem.advance(5000, [parent, child], [])
        self.assertIsNone(colony.ecosystem.largest)
        self.assertFalse(colony.ecosystem.growth)
        self.assertFalse(colony.ecosystem.animals)

    def test_connected_cells_share_energy_and_split(self):
        ecosystem = Ecosystem(1.3, 42)
        a, b, c = cell(0), cell(20), cell(40)
        a.energy = 20
        link(a, b)
        link(b, c)
        ecosystem.advance(MATURATION_SECONDS - 1, [a, b, c], [])
        self.assertFalse(ecosystem.groups)
        ecosystem.advance(1, [a, b, c], [])
        self.assertEqual(ecosystem.groups[0].members, (a, b, c))
        animal = ecosystem.animals[FEEDER]
        self.assertEqual(animal.founder_cells, 3)
        self.assertAlmostEqual(a.energy + b.energy + c.energy + animal.energy, 40)
        self.assertGreater(c.energy + animal.energy / animal.founder_cells, 10)
        a.unlink(b)
        ecosystem.advance(1, [a, b, c], [])
        self.assertEqual(ecosystem.groups[0].members, (b, c))
        b.unlink(c)
        ecosystem.advance(1, [a, b, c], [])
        self.assertFalse(ecosystem.groups)
        self.assertIs(ecosystem.animals[FEEDER], animal)

    def test_hunters_need_prey_to_found_an_animal_lineage(self):
        ecosystem = Ecosystem(1.3, 42)
        a, b = cell(0, HUNTER), cell(10, HUNTER)
        link(a, b)
        ecosystem.advance(50000, [a, b], [])
        self.assertEqual(ecosystem.largest.stage, "Multicellular")
        self.assertFalse(ecosystem.growth)
        self.assertFalse(ecosystem.animals)

    def test_animal_stages_require_a_mature_group_and_food(self):
        ecosystem = Ecosystem(1.3, 42)
        a, b = cell(0), cell(10)
        link(a, b)
        cells = [a, b] + [cell(100 + i) for i in range(30)]
        ecosystem.advance(MATURATION_SECONDS - 1, cells, [])
        self.assertFalse(ecosystem.animals)
        ecosystem.advance(1, cells, [])
        animal = ecosystem.animals[FEEDER]
        self.assertEqual(animal.founder_cells, 2)
        self.assertEqual(animal.stage, "Cell chain")
        stages = []
        for _ in range(150):
            ecosystem.advance(GENERATION_SECONDS, cells, [])
            if animal.stage not in stages:
                stages.append(animal.stage)
            if animal.length_m == animal.limit_m:
                break
        self.assertEqual(stages, ["Cell chain", "Swimmer", "Finned", "Shore crawler", "Dinosaur-like"])
        self.assertEqual(animal.length_m, 6.0)
        self.assertIn(BUSH, ecosystem.growth)
        self.assertIs(ecosystem.featured, animal)

    def test_hunter_animal_consumes_feeder_descendants(self):
        ecosystem = Ecosystem(1.3, 42)
        a, b = cell(0), cell(10)
        c, d = cell(20, HUNTER), cell(30, HUNTER)
        link(a, b)
        link(c, d)
        ecosystem.advance(GENERATION_SECONDS, [a, b, c, d], [])
        self.assertEqual(ecosystem.animals[FEEDER].population, 1)
        self.assertEqual(ecosystem.animals[HUNTER].generation, 1)
        self.assertEqual(ecosystem.animals[HUNTER].limit_m, 8.0)

    def test_fungi_disappear_when_the_last_living_cell_dies(self):
        vent = Mock(heat_kw=20000)
        vent.plume_strength.return_value = 1
        colony = Colony(vent, 42)
        prey, hunter = cell(0), cell(10, HUNTER)
        colony.cells = [prey, hunter]
        colony.step()
        self.assertEqual(colony.meals, 1)
        self.assertEqual(len(colony.bodies), 1)
        colony.advance(6)
        self.assertEqual(len(colony.ecosystem.feeding), 1)
        self.assertEqual(len(colony.ecosystem.fungi), 1)
        remaining = colony.bodies[0].nutrients
        self.assertLess(remaining, 1)
        hunter.energy = 0
        colony.step()
        self.assertEqual(colony.counts(), (0, 0))
        self.assertEqual([body.kind for body in colony.bodies], [FEEDER, HUNTER])
        self.assertFalse(colony.ecosystem.fungi)
        self.assertFalse(colony.ecosystem.feeding)
        self.assertTrue(all(body.fungus is None for body in colony.bodies))
        colony.advance(40, accelerated=True)
        self.assertTrue(all(body.settled for body in colony.bodies))
        self.assertEqual([body.nutrients for body in colony.bodies], [remaining, 1])
        self.assertFalse(colony.ecosystem.fungi)

    def test_feeder_branches_and_gravity(self):
        limits = []
        for gravity in (1, 1.3):
            ecosystem = Ecosystem(gravity, 42)
            a, b = cell(0), cell(20)
            link(a, b)
            body = Body(FEEDER, np.array([0., 0., 50.]), 6)
            body.sink(1, gravity)
            self.assertAlmostEqual(body.position_um[2], 50 - 8 * gravity)
            body.sink(10, gravity)
            ecosystem.advance(2000, [a, b], [])
            bodies = [body]
            ecosystem.advance(4, [a, b], bodies)
            self.assertEqual(list(ecosystem.growth), [FUNGI])
            self.assertTrue(body.settled)
            ecosystem.advance(1, [], bodies)
            self.assertNotIn(FUNGI, ecosystem.growth)
            self.assertFalse(ecosystem.fungi)
            ecosystem.advance(5000, [a, b], bodies)
            self.assertEqual(body.nutrients, 0)
            self.assertEqual(list(ecosystem.growth), [BUSH])
            ecosystem.advance(15000, [a, b], bodies)
            self.assertEqual(list(ecosystem.growth), [BUSH, TREE])
            self.assertTrue(all(form.founder_cells >= 2 for form in ecosystem.growth.values()))
            limits.append(ecosystem.growth[TREE].length_m)
        self.assertAlmostEqual(limits[1] * 1.3, limits[0])

    def test_fungal_strands_connect_each_new_node_to_its_nearest_neighbor(self):
        ecosystem = Ecosystem(1.3, 42)
        bodies = [Body(FEEDER, np.array([x, 0., 6.]), 6) for x in (0, 160, 65, 225)]
        ecosystem.advance(1, [cell(0)], bodies)
        a, b, c, d = ecosystem.fungi
        self.assertLess(a.diameter_um, 2 * cell(0).radius_um)
        self.assertIsNone(a.parent)
        self.assertIs(b.parent, a)
        self.assertIs(c.parent, a)
        self.assertIs(d.parent, b)

    def test_fungus_grows_only_when_feeding_on_settled_bodies(self):
        for dt in (0.1, 4.0):
            ecosystem = Ecosystem(1.3, 42)
            falling = Body(HUNTER, np.array([100., 0., 50.]), 10)
            feeder = Body(FEEDER, np.array([0., 0., 6.]), 6)
            living = [cell(0)]
            bodies = [falling, feeder]
            for _ in range(round(4 / dt)):
                ecosystem.advance(dt, living, bodies)
            self.assertEqual(len(ecosystem.fungi), 1)
            fungus = ecosystem.fungi[0]
            self.assertAlmostEqual(feeder.nutrients, 0.5)
            self.assertEqual(falling.nutrients, 1)
            self.assertGreater(fungus.diameter_um, 10)
            half_size = fungus.diameter_um
            ecosystem.advance(4, living, bodies)
            self.assertGreater(fungus.diameter_um, half_size)
            self.assertEqual(feeder.nutrients, 0)
            self.assertEqual(bodies, [falling])
            full_size = fungus.diameter_um
            ecosystem.advance(10, living, bodies)
            self.assertEqual(fungus.diameter_um, full_size)
            self.assertFalse(ecosystem.feeding)
            bodies.append(Body(HUNTER, np.array([20., 0., 10.]), 10))
            falling.sink(5, 1.3)
            ecosystem.advance(4, living, bodies)
            self.assertEqual(len(ecosystem.fungi), 2)
            self.assertIsNone(fungus.parent)
            self.assertIs(ecosystem.fungi[1].parent, fungus)
            self.assertGreater(fungus.diameter_um, full_size)
            ecosystem.advance(4, living, bodies)
            self.assertAlmostEqual(ecosystem.fungal_nutrients, 3)
            self.assertFalse(bodies)
            self.assertFalse(ecosystem.fungi)
            bodies.append(Body(FEEDER, np.array([0., 0., 6.]), 6))
            ecosystem.advance(dt, living, bodies)
            self.assertEqual(len(ecosystem.fungi), 1)
            self.assertIsNone(ecosystem.fungi[0].parent)
            self.assertLess(ecosystem.fungi[0].diameter_um, full_size)
