import unittest
from unittest.mock import Mock

import numpy as np

from cells import (DIVISION_COST, FAST_DIGESTION, FEEDER, HUNTER, LONG_SIGHT,
                   TWINS, Cell, Colony)


def cell(kind=HUNTER, x=0, mutation=None):
    return Cell(kind, np.array([float(x), 0., 50.]), np.zeros(3), 40,
                age=10, hunter_mutation=mutation)


class HunterMutationTest(unittest.TestCase):
    def setUp(self):
        vent = Mock(heat_kw=20000)
        vent.plume_strength.return_value = 1.0
        self.colony = Colony(vent, 42)
        self.colony.mutation_rng = Mock()

    def test_twins_share_energy_and_inherit_the_mutation(self):
        parent = cell()
        self.colony.mutation_rng.random.side_effect = [0.01, 0.01]
        self.colony.mutation_rng.choice.return_value = TWINS
        self.colony.cells = [parent]
        self.colony.step()
        self.assertEqual(self.colony.counts(), (0, 3))
        self.assertEqual(self.colony.births, 2)
        self.assertEqual(self.colony.twin_births, 1)
        a, b = self.colony.cells[1:]
        self.assertEqual(a.hunter_mutation, TWINS)
        self.assertEqual(b.hunter_mutation, TWINS)
        self.assertEqual(a.generation, 1)
        self.assertEqual(a.energy, b.energy)
        self.assertEqual(a.energy, parent.energy)
        self.assertGreater(np.linalg.norm(a.position_um - b.position_um), a.radius_um + b.radius_um)
        self.assertIsNot(a.partners, b.partners)
        self.colony.mutation_rng.random.side_effect = [0.99]
        a.energy = 40
        offspring = self.colony.reproduce(a)
        self.assertEqual(len(offspring), 1)
        self.assertEqual(offspring[0].hunter_mutation, TWINS)
        self.assertAlmostEqual(a.energy + offspring[0].energy, 40 - DIVISION_COST)

    def test_twin_birth_pays_for_both_daughters(self):
        parent = cell(mutation=TWINS)
        self.colony.mutation_rng.random.return_value = 0.01
        children = self.colony.reproduce(parent)
        self.assertEqual(len(children), 2)
        self.assertAlmostEqual(parent.energy + sum(c.energy for c in children), 40 - 2 * DIVISION_COST)

    def test_feeders_do_not_roll_hunter_mutations(self):
        offspring = self.colony.reproduce(cell(FEEDER))
        self.assertEqual(len(offspring), 1)
        self.assertIsNone(offspring[0].hunter_mutation)
        self.colony.mutation_rng.random.assert_not_called()

    def test_long_sight_tracks_prey_beyond_normal_range(self):
        hunter = cell(mutation=LONG_SIGHT)
        hunter.energy = 10
        prey = cell(FEEDER, 160)
        self.colony.cells = [hunter, prey]
        self.colony.step()
        self.assertGreater(hunter.position_um[0], 2)
        self.assertEqual(cell().sight_um, 130)

    def test_fast_digestion_shortens_the_wait_after_a_kill(self):
        hunter = cell(mutation=FAST_DIGESTION)
        hunter.energy = 10
        self.colony.cells = [hunter, cell(FEEDER, 10)]
        self.colony.step()
        self.assertEqual(self.colony.meals, 1)
        self.assertEqual(hunter.digesting, 10)
        self.assertEqual(cell().digestion_seconds, 12)
