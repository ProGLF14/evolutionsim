import unittest
from unittest.mock import Mock

import numpy as np

from cells import ARMOR, CORE, MIDDLE, OUTER, Cell, Colony, FEEDER, HUNTER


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
        self.colony.move_cells(FEEDER, [a, b], 0.1)
        self.assertFalse(a.partners)
        self.assertLess(np.linalg.norm(a.position_um - b.position_um), 20)
        self.colony.move_cells(FEEDER, [a, b], 1)
        self.assertEqual(a.partners, [b])
        self.assertEqual(b.partners, [a])
        self.assertEqual((a.attack, a.hp), (2, 8))

        a.unlink(b)
        for member in (a, b):
            self.assertFalse(member.partners)
            self.assertEqual((member.attack, member.hp), (1, 6))

    def test_membranes_stay_in_contact_during_motion_and_division(self):
        for dt in (0.1, 4.0):
            a, b = cell(0), cell(12)
            a.position_um[2] = a.radius_um
            b.position_um[2] = 30
            self.colony.form_bands(FEEDER, [a, b])
            self.colony.move_cells(FEEDER, [a, b], 4)
            self.assertEqual(a.partners, [b])
            offset = b.position_um - a.position_um
            self.assertLess(np.linalg.norm(offset), a.radius_um + b.radius_um)
            self.colony.divide(a)
            a.velocity[:] = [10, 0, -2]
            b.velocity[:] = [-1, 4, -4]
            self.colony.move_cells(FEEDER, [a, b], dt)
            np.testing.assert_allclose(b.position_um - a.position_um, offset)
            self.assertGreaterEqual(a.position_um[2], a.radius_um)
            self.assertGreaterEqual(b.position_um[2], b.radius_um)

    def test_ineligible_cells_and_different_types_cannot_join(self):
        self.colony.cells = [cell(0), cell(10, eligible=False), cell(5, HUNTER)]
        self.colony.step()
        self.colony.band_rng.random.assert_not_called()
        self.assertFalse(any(member.partners for member in self.colony.cells))

    def test_group_roles_follow_3d_position_and_split(self):
        for kind in (FEEDER, HUNTER):
            members = [cell(0, kind) for _ in range(5)]
            spacing = 1.8 * members[0].radius_um
            for i, member in enumerate(members):
                member.position_um[2] += (i - 2) * spacing
            for a, b in zip(members, members[1:]):
                self.colony.approaching[kind].add((a, b))
                self.colony.move_cells(kind, members, 0.1)
            left, middle, core, right, end = members
            self.assertEqual([m.bond_role for m in members], [OUTER, MIDDLE, CORE, MIDDLE, OUTER])
            self.assertGreater(left.attack, middle.attack)
            self.assertGreater(middle.attack, core.attack)
            self.assertGreater(core.max_hp, middle.max_hp)
            self.assertLess(core.upkeep, middle.upkeep)
            self.assertLess(middle.upkeep, left.upkeep)
            for member in members:
                member.velocity[:] = (5, -1, 2)
            self.colony.move_cells(kind, members, 4)
            self.assertEqual(core.bond_role, CORE)
            core.unlink(right)
            self.assertEqual([m.bond_role for m in members], [OUTER, CORE, OUTER, 0, 0])
            self.assertEqual(right.attack, end.attack)
            self.assertEqual(right.upkeep, right.traits.upkeep)
            self.assertEqual(right.max_hp, end.max_hp)

    def test_armor_stacks_with_position_bonuses(self):
        a, b, c = cell(-11), cell(0), cell(11)
        b.feeder_mutation = ARMOR
        for member in (a, c):
            self.colony.approaching[FEEDER].add((b, member))
            self.colony.move_cells(FEEDER, [a, b, c], 0.1)
        self.assertEqual(b.bond_role, CORE)
        self.assertEqual(b.max_hp, 6 + 4 + 4 + 2)
        self.assertEqual(b.attack, 1 + 1 + 1)
        self.assertAlmostEqual(b.upkeep, b.traits.upkeep * 1.2 * 0.8)

    def test_inheritance(self):
        for eligible in (True, False):
            child = self.colony.divide(cell(0, eligible=eligible))
            self.assertEqual(child.can_band, eligible)
            self.assertFalse(child.partners)

    def test_bond_changes_combat_and_ends_on_death(self):
        prey, partner, hunter = cell(0), cell(-12), cell(12, HUNTER)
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
