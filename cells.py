"""Two simulated cell types in the water above a vent mouth.

Positions are local east, north and up in micrometers. Energies are game units.
"""

from dataclasses import dataclass

import numpy as np


FEEDER = 1
HUNTER = 2
RADII_UM = {FEEDER: 6.0, HUNTER: 10.0}
STEP = 0.1
UPKEEP = 0.24
MOVE_COST = 0.001
DIVISION_COST = 1.5
DIVISION_ENERGY = {FEEDER: 28.0, HUNTER: 32.0}


@dataclass
class Cell:
    kind: int
    position_um: np.ndarray
    velocity: np.ndarray
    energy: float
    age: float = 0
    digesting: float = 0

    @property
    def radius_um(self):
        return RADII_UM[self.kind]


class Colony:
    def __init__(self, vent, seed):
        self.vent = vent
        self.rng = np.random.default_rng(seed)
        self.cells = []
        self.births = self.meals = self.starved = 0
        self.elapsed = 0.0
        for kind, count in ((FEEDER, 32), (HUNTER, 4)):
            for _ in range(count):
                position = self.rng.uniform([-320, -320, 15], [320, 320, 165])
                velocity = self.rng.normal(size=3)
                self.cells.append(Cell(kind, position, velocity, self.rng.uniform(10, 24)))
        # Start the view near a feeder, with a hunter close enough to give chase.
        self.cells[0].position_um[:] = (0, 0, 30)
        self.cells[-1].position_um[:] = (90, 30, 45)

    def advance(self, seconds):
        self.elapsed += seconds
        while self.elapsed >= STEP - 1e-10:
            self.elapsed -= STEP
            self.step()

    def step(self):
        feeders = [cell for cell in self.cells if cell.kind == FEEDER]
        hunters = [cell for cell in self.cells if cell.kind == HUNTER]
        # The vent supplies a finite energy flux, shared among nearby feeders.
        supply = self.vent.heat_kw / 20000
        share = min(1.0, 28 / max(1, len(feeders)))
        for cell in feeders:
            p = cell.position_um
            exposure = self.vent.plume_strength(np.hypot(*p[:2]) * 1e-6, p[2] * 1e-6)
            cell.energy += STEP * 0.93 * supply * exposure * share
            drift = self.rng.normal(size=3)
            cell.velocity = 0.94 * cell.velocity + 2.4 * drift - 0.002 * p
            self.move(cell, 12.0)

        for hunter in hunters:
            hunter.digesting = max(0, hunter.digesting - STEP)
            if feeders and hunter.digesting == 0 and hunter.energy < 26:
                offsets = np.array([prey.position_um - hunter.position_um for prey in feeders])
                distances = np.linalg.norm(offsets, axis=1)
                index = distances.argmin()
            else:
                index = None
            if index is not None and distances[index] <= 130:
                hunter.velocity = offsets[index]
                self.move(hunter, 22.0)
                prey = feeders[index]
                if np.linalg.norm(prey.position_um - hunter.position_um) <= prey.radius_um + hunter.radius_um:
                    hunter.energy += max(0, prey.energy) * 0.33
                    hunter.digesting = 12.0
                    feeders.pop(index)
                    self.meals += 1
            else:
                hunter.velocity = 0.95 * hunter.velocity + self.rng.normal(size=3)
                self.move(hunter, 8.0)

        self.cells = []
        for cell in feeders + hunters:
            if cell.energy <= 0:
                self.starved += 1
                continue
            self.cells.append(cell)
            if cell.energy >= DIVISION_ENERGY[cell.kind] and cell.age >= 8:
                cell.energy = (cell.energy - DIVISION_COST) / 2
                cell.age = 0
                shift = self.rng.normal(size=3)
                shift *= cell.radius_um / np.linalg.norm(shift)
                cell.position_um -= shift
                child = Cell(cell.kind, cell.position_um + 2 * shift, -cell.velocity, cell.energy)
                cell.position_um[2] = max(cell.radius_um, cell.position_um[2])
                child.position_um[2] = max(child.radius_um, child.position_um[2])
                self.cells.append(child)
                self.births += 1

    def move(self, cell, max_speed):
        speed = np.linalg.norm(cell.velocity)
        if speed > max_speed:
            cell.velocity *= max_speed / speed
        delta = cell.velocity * STEP
        cell.position_um += delta
        if cell.position_um[2] < cell.radius_um:
            cell.position_um[2] = cell.radius_um
            cell.velocity[2] = abs(cell.velocity[2])
        cell.energy -= STEP * UPKEEP + MOVE_COST * np.linalg.norm(delta)
        cell.age += STEP

    def counts(self):
        feeders = sum(cell.kind == FEEDER for cell in self.cells)
        return feeders, len(self.cells) - feeders
