import unittest
from unittest.mock import Mock

import numpy as np

from cells import (ARMOR, DODGE, DODGE_COST, FEEDER, HUNTER, LONG_SIGHT,
                   MOVE_COST, Cell, Colony)


def cell(kind, x, mutation=None):
    return Cell(kind, np.array([float(x), 0., 50.]), np.zeros(3), 10, feeder_mutation=mutation)


class FeederMutationTest(unittest.TestCase):
    def setUp(self):
        vent = Mock(heat_kw=20000)
        vent.plume_strength.return_value = 1.0
        self.colony = Colony(vent, 42)
        self.colony.feeder_rng = Mock()

    def test_new_trait_is_inherited_by_later_generations(self):
        for mutation in (DODGE, ARMOR):
            parent = cell(FEEDER, 0)
            self.colony.feeder_rng.random.return_value = 0.19
            self.colony.feeder_rng.choice.return_value = mutation
            child = self.colony.divide(parent)
            self.assertIsNone(parent.feeder_mutation)
            self.assertEqual(child.feeder_mutation, mutation)
            self.assertIsNone(child.hunter_mutation)
            self.colony.feeder_rng.random.reset_mock()
            grandchild = self.colony.divide(child)
            self.assertEqual(grandchild.feeder_mutation, mutation)
            self.colony.feeder_rng.random.assert_not_called()

    def test_dodge_avoids_a_strike_at_both_step_sizes(self):
        for dt in (0.1, 4.0):
            prey, hunter = cell(FEEDER, 0, DODGE), cell(HUNTER, 10)
            hunter.hunter_mutation = LONG_SIGHT
            self.colony.cells = [prey, hunter]
            self.colony.feeder_rng.random.return_value = 0.29
            self.colony.step(dt)
            self.assertEqual(prey.hp, prey.max_hp)
            self.assertEqual(hunter.hp, hunter.max_hp)
            self.assertEqual(self.colony.meals, 0)
            self.assertGreater(hunter.attack_cooldown, 0)
            self.assertGreaterEqual(np.linalg.norm(prey.position_um - hunter.position_um),
                                    prey.radius_um + hunter.radius_um - 1e-9)
        self.assertEqual(self.colony.dodges, 2)

    def test_dodge_preserves_bonds_and_costs_energy(self):
        prey, partner, hunter = cell(FEEDER, 0, DODGE), cell(FEEDER, -11), cell(HUNTER, 10)
        prey.partners.append(partner)
        partner.partners.append(prey)
        self.colony.feeder_rng.random.return_value = 0
        self.assertTrue(self.colony.dodge(prey, hunter, [prey, partner]))
        np.testing.assert_allclose(prey.position_um - partner.position_um, [11, 0, 0])
        self.assertAlmostEqual(prey.energy, 10 - DODGE_COST - MOVE_COST * 16)
        prey.energy = 0.1
        self.assertFalse(self.colony.dodge(prey, hunter, [prey, partner]))

    def test_failed_dodge_allows_the_hunter_to_eat(self):
        self.colony.feeder_rng.random.return_value = 0.30
        self.colony.cells = [cell(FEEDER, 0, DODGE), cell(HUNTER, 10)]
        self.colony.step()
        self.assertEqual(self.colony.meals, 1)
        self.assertEqual(self.colony.dodges, 0)

    def test_armor_improves_survival_and_counterattack(self):
        prey, hunter = cell(FEEDER, 0, ARMOR), cell(HUNTER, 10)
        self.colony.cells = [prey, hunter]
        self.colony.step()
        self.assertEqual(prey.hp, 4)
        self.assertEqual(hunter.hp, 10)
        self.assertEqual(self.colony.meals, 0)
        self.assertGreater(prey.upkeep, prey.traits.upkeep)
        self.colony.feeder_rng.random.assert_not_called()
