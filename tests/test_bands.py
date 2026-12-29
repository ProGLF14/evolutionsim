import unittest
from unittest.mock import Mock

import numpy as np

from cells import Cell, Colony, FEEDER, HUNTER


def cell(x, kind=FEEDER, eligible=True):
    return Cell(kind, np.array([float(x), 0., 50.]), np.zeros(3), 10, can_band=eligible)


class BandTest(unittest.TestCase):
    def setUp(self):
        vent = Mock(heat_kw=20000)
        vent.plume_strength.return_value = 1.0
        self.colony = Colony(vent, 42)
        self.colony.band_rng = Mock()
        self.colony.band_rng.random.return_value = 0.05

    def test_one_roll_per_encounter(self):
        a, b = cell(0), cell(20)
        roll = self.colony.band_rng.random
        roll.side_effect = [0.10, 0.099]
        for _ in range(100):
            self.colony.form_bands(FEEDER, [a, b])
        roll.assert_called_once()
        self.assertFalse(a.partners)

        b.position_um[0] = 50
        self.colony.form_bands(FEEDER, [a, b])
        b.position_um[0] = 20
        self.colony.form_bands(FEEDER, [a, b])
        self.assertEqual(a.partners, [b])
        self.assertEqual(b.partners, [a])
        self.assertEqual((a.attack, a.hp), (2, 8))

        b.position_um[0] = 100
        self.colony.move(a)
        for member in (a, b):
            self.assertFalse(member.partners)
            self.assertEqual((member.attack, member.hp), (1, 6))

    def test_ineligible_cells_and_different_types_cannot_join(self):
        self.colony.cells = [cell(0), cell(10, eligible=False), cell(5, HUNTER)]
        self.colony.step()
        self.colony.band_rng.random.assert_not_called()
        self.assertFalse(any(member.partners for member in self.colony.cells))

    def test_inheritance(self):
        for eligible in (True, False):
            child = self.colony.divide(cell(0, eligible=eligible))
            self.assertEqual(child.can_band, eligible)
            self.assertFalse(child.partners)

    def test_bond_changes_combat_and_ends_on_death(self):
        prey, partner, hunter = cell(0), cell(-25), cell(12, HUNTER)
        self.colony.cells = [prey, partner, hunter]
        self.colony.step()
        self.assertEqual(prey.hp, 2)
        self.assertEqual(hunter.hp, 10)
        self.assertEqual(self.colony.meals, 0)
        self.colony.advance(1)
        self.assertEqual(self.colony.meals, 1)
        self.assertNotIn(prey, self.colony.cells)
        self.assertFalse(partner.partners)
        self.assertEqual(partner.max_hp, 6)
