"""A compressed, individual-lineage model for multicellular descendants."""

from dataclasses import dataclass
from math import sqrt

import numpy as np


GENERATION_SECONDS = 120
SHORE_LENGTH_M = 0.25
DINOSAUR_LENGTH_M = 2.0


@dataclass
class Lineage:
    kind: int
    traits: object
    founder: object
    generation: int
    length_m: float
    energy: float
    population: int = 1

    @property
    def stage(self):
        if self.length_m < 0.001:
            return "Multicellular"
        if self.length_m < 0.05:
            return "Swimmer"
        if self.length_m < SHORE_LENGTH_M:
            return "Finned"
        if self.length_m < DINOSAUR_LENGTH_M:
            return "Shore crawler"
        return "Dinosaur-like"

    def reproduce(self, rng):
        # A descendant retains more cells after division. Body size can therefore
        # grow across generations even though individual cell size is bounded.
        self.traits, _, _ = self.traits.inherit(self.founder, rng)
        self.generation += 1
        self.population = min(12, self.population + 1)
        self.energy -= 1.0
        limit = 6.0 if self.kind == 1 else 8.0
        growth = rng.uniform(1.13, 1.21) * sqrt(self.traits.radius_um / self.founder.radius_um)
        self.length_m = min(limit, self.length_m * growth)


class Ecosystem:
    """Track the descendant branches of cells that survive long enough to divide."""

    def __init__(self, vent, seed):
        self.vent = vent
        self.rng = np.random.default_rng([*np.atleast_1d(seed).tolist(), 91])
        self.lineages = {}
        self.elapsed = self.age = 0.0
        self.captures = 0

    def seed(self, parent, cell):
        if cell.kind in self.lineages:
            return
        # A new branch buds from the first successful division of its kind.
        parent.energy -= 1.0
        cell.energy -= 1.0
        self.lineages[cell.kind] = Lineage(cell.kind, cell.traits, cell.traits,
                                           cell.generation, cell.radius_um * 2e-6, 2.0)

    def advance(self, seconds):
        if not self.lineages:
            return
        self.age += seconds
        self.elapsed += seconds
        while self.elapsed >= GENERATION_SECONDS:
            self.elapsed -= GENERATION_SECONDS
            self.step()

    def step(self):
        prey = self.lineages.get(1)
        hunter = self.lineages.get(2)
        if prey and prey.population:
            # The vent supports the feeding lineage; denser populations share the supply.
            supply = sqrt(self.vent.heat_kw / 20000) * min(1, 10 / prey.population)
            prey.energy += 1.7 * supply * prey.traits.efficiency
            self.spend(prey)
        if hunter and hunter.population:
            if prey and prey.population > 1:
                prey.population -= 1
                self.captures += 1
                hunter.energy += 4.2 * hunter.traits.efficiency
            self.spend(hunter)

    def spend(self, lineage):
        lineage.energy -= lineage.traits.upkeep + 0.04 * lineage.traits.speed_um_s / lineage.founder.speed_um_s
        if lineage.energy <= 0:
            lineage.population -= 1
            lineage.energy = 0
        elif lineage.energy >= 1:
            lineage.reproduce(self.rng)
        # Reserve is per representative, not a stockpile for the whole population.
        lineage.energy = min(lineage.energy, 2.0)

    @property
    def largest(self):
        return max((lineage for lineage in self.lineages.values() if lineage.population),
                   key=lambda lineage: lineage.length_m, default=None)
