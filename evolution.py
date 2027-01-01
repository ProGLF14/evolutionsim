"""Living cell groups and their animal, fungal and plant descendants."""

from dataclasses import dataclass, field
from math import hypot, sqrt

import numpy as np


FEEDER = 1
HUNTER = 2
MATURATION_SECONDS = 5
GENERATION_SECONDS = 120
SHORE_LENGTH_M = 0.25
DINOSAUR_LENGTH_M = 2.0
FUNGI = "Fungi"
BUSH = "Bush"
TREE = "Tree"
FUNGUS_REACH_UM = 50
# Required active feeder tissue time, then maximum height under Earth gravity.
GROWTH = {FUNGI: (300, 0.21), BUSH: (1500, 1.6), TREE: (4500, 7.8)}


def connected_group(cell, allowed=None):
    """Follow direct and indirect bonds, optionally restricting the walk to mature cells."""
    members = [cell]
    seen = {cell}
    for member in members:
        for partner in member.partners:
            if partner not in seen and (allowed is None or partner in allowed):
                seen.add(partner)
                members.append(partner)
    return members


def connected_cells(cells):
    """Walk each connected component once, including isolated cells."""
    remaining = set(cells)
    for cell in cells:
        if cell in remaining:
            members = connected_group(cell, remaining)
            remaining.difference_update(members)
            yield members


@dataclass
class Multicellular:
    """A connected component of living cells, including all indirect partners."""

    members: tuple
    stage = "Multicellular"

    @property
    def center_um(self):
        return np.mean([cell.position_um for cell in self.members], axis=0)

    @property
    def length_m(self):
        positions = np.array([cell.position_um for cell in self.members])
        radii = np.array([cell.radius_um for cell in self.members])[:, None]
        span = (positions + radii).max(axis=0) - (positions - radii).min(axis=0)
        return float(span.max()) * 1e-6

    def share_energy(self, seconds):
        # Equal and opposite transfers conserve the group's total energy.
        mean = sum(cell.energy for cell in self.members) / len(self.members)
        fraction = min(1.0, seconds * 0.15)
        for cell in self.members:
            cell.energy += (mean - cell.energy) * fraction


@dataclass
class Animal:
    """A representative descendant of a living, energy-sharing group."""

    kind: int
    traits: object
    founder: object
    founder_cells: int
    length_m: float
    limit_m: float
    energy: float
    generation: int = 0
    population: int = 1
    elapsed: float = 0.0

    @property
    def on_land(self):
        return self.length_m >= SHORE_LENGTH_M

    @property
    def stage(self):
        if self.length_m < 0.001:
            return "Cell chain"
        if self.length_m < 0.05:
            return "Swimmer"
        if not self.on_land:
            return "Finned"
        if self.length_m < DINOSAUR_LENGTH_M:
            return "Shore crawler"
        return "Dinosaur-like"

    def reproduce(self, rng):
        self.traits, _, _ = self.traits.inherit(self.founder, rng)
        self.generation += 1
        self.population = min(12, self.population + 1)
        self.energy -= 1.0
        # Descendants retain more cells after division. The inherited cell size
        # influences the rate, while the load on the skeleton limits body length.
        growth = rng.uniform(1.13, 1.21) * sqrt(self.traits.radius_um / self.founder.radius_um)
        self.length_m = min(self.limit_m, self.length_m * growth)


@dataclass(eq=False)
class Fungus:
    """A microscopic decomposer anchored where its first meal settled."""

    position_um: np.ndarray
    parent: "Fungus | None" = field(default=None, repr=False)
    nutrients: float = 0.0

    def distance_to(self, body):
        return hypot(*(self.position_um[:2] - body.position_um[:2]))

    @property
    def diameter_um(self):
        # Each meal adds one starting node's volume, up to eight times that volume.
        return 10 * min(8, 1 + self.nutrients) ** (1 / 3)

    def feed(self, body, seconds):
        absorbed = min(body.nutrients, seconds / 8 + 1e-14)
        body.nutrients -= absorbed
        self.nutrients += absorbed
        return absorbed


@dataclass
class Growth:
    stage: str
    limit_m: float
    traits: object
    founder: object
    founder_cells: int
    age: float = 0.0
    nutrients: float = 0.0

    @property
    def length_m(self):
        return self.limit_m * min(1.0, 0.25 + 0.75 * self.age / (5 * GENERATION_SECONDS))

    @property
    def generation(self):
        return 1 + int(self.age // GENERATION_SECONDS)

    def advance(self, seconds, rng):
        previous = self.generation
        self.age += seconds
        for _ in range(self.generation - previous):
            self.traits, _, _ = self.traits.inherit(self.founder, rng)


class Ecosystem:
    def __init__(self, gravity_g, seed):
        self.gravity_g = gravity_g
        self.rng = np.random.default_rng([*np.atleast_1d(seed).tolist(), 91])
        self.animal_rng = np.random.default_rng([*np.atleast_1d(seed).tolist(), 92])
        self.groups = []
        self.growth = {}
        self.animals = {}
        self.development = 0.0
        self.fungi = []
        self.feeding = set()
        self.fungal_nutrients = 0.0

    @property
    def subjects(self):
        """Use the lineage's kind as its stable key across changes of body plan."""
        options = {}
        if self.groups:
            options[Multicellular.stage] = max(self.groups, key=lambda group: len(group.members))
        options.update(self.growth)
        options.update(self.animals)
        return options

    @property
    def largest(self):
        return max(self.subjects.values(), key=lambda form: form.length_m, default=None)

    @property
    def featured(self):
        if self.animals:
            return max(self.animals.values(), key=lambda animal: animal.length_m)
        return self.largest

    def update_groups(self, cells, seconds):
        self.groups.clear()
        for cell in cells:
            cell.bond_age = cell.bond_age + seconds if cell.partners else 0.0
        mature = [cell for cell in cells if cell.bond_age >= MATURATION_SECONDS - 1e-10]
        for members in connected_cells(mature):
            if len(members) >= 2:
                group = Multicellular(tuple(members))
                group.share_energy(seconds)
                self.groups.append(group)

    def advance(self, seconds, cells, bodies):
        self.update_groups(cells, seconds)
        self.advance_animals(seconds, cells)
        if cells and bodies:
            self.feed_fungi(seconds, bodies)
        if not cells or not bodies:
            # Extinction ends the network even if it was still digesting a cell.
            for body in bodies:
                body.fungus = None
            self.feeding.clear()
            self.fungi.clear()
            self.growth.pop(FUNGI, None)
        # Only feeder groups contribute to the growth of land vegetation.
        feeders = [group for group in self.groups if group.members[0].kind == FEEDER]
        if feeders:
            tissue = sum(cell.traits.efficiency for group in feeders for cell in group.members)
            self.development += seconds * min(1.0, tissue / 7.4)
            for stage, (threshold, height) in GROWTH.items():
                if stage in self.growth or self.development < threshold:
                    continue
                if stage == FUNGI and not self.fungi:
                    continue
                members = max(feeders, key=lambda group: len(group.members)).members
                traits = members[0].traits
                # A stem of fixed strength supports less height under greater load.
                self.growth[stage] = Growth(stage, height / self.gravity_g, traits, traits, len(members))

        for form in self.growth.values():
            if form.stage == FUNGI:
                # Land growth uses the nutrients already absorbed at the vent.
                form.nutrients = self.fungal_nutrients
                form.advance(max(0, min(seconds, form.nutrients * 30 - form.age)), self.rng)
            else:
                # Once established, rooted plants grow independently of the vent.
                form.advance(seconds, self.rng)

    def feed_fungi(self, seconds, bodies):
        self.feeding.clear()
        remaining = []
        for body in bodies:
            if not body.settled:
                remaining.append(body)
                continue
            if body.fungus is None:
                # Nearby remains feed the same mycelium. A new spore takes root
                # only when the body lies beyond every existing colony's reach.
                fungus = min(self.fungi, key=lambda f: f.distance_to(body), default=None)
                if fungus is None or fungus.distance_to(body) > FUNGUS_REACH_UM:
                    fungus = Fungus(body.position_um.copy(), parent=fungus)
                    self.fungi.append(fungus)
                body.fungus = fungus
            self.fungal_nutrients += body.fungus.feed(body, seconds)
            if body.nutrients > 0:
                self.feeding.add(body.fungus)
                remaining.append(body)
        bodies[:] = remaining

    def advance_animals(self, seconds, cells):
        for group in self.groups:
            kind = group.members[0].kind
            if kind in self.animals or (kind == HUNTER and FEEDER not in self.animals):
                continue
            # A new branch needs energy from the entire connected group.
            if any(cell.energy < 2 for cell in group.members):
                continue
            for cell in group.members:
                cell.energy -= 1
            traits = group.members[0].traits
            limit = (7.8 if kind == FEEDER else 10.4) / self.gravity_g
            self.animals[kind] = Animal(kind, traits, traits, len(group.members),
                                        group.length_m, limit, float(len(group.members)))

        for kind in (FEEDER, HUNTER):
            animal = self.animals.get(kind)
            if not animal:
                continue
            animal.elapsed += seconds
            while animal.elapsed >= GENERATION_SECONDS:
                animal.elapsed -= GENERATION_SECONDS
                self.feed_animal(animal, cells)
                animal.energy -= animal.traits.upkeep + 0.04 * animal.traits.speed_um_s / animal.founder.speed_um_s
                if animal.energy <= 0:
                    del self.animals[kind]
                    break
                if animal.energy >= 1:
                    animal.reproduce(self.animal_rng)
                animal.energy = min(animal.energy, 2.0)

    def feed_animal(self, animal, cells):
        if animal.kind == HUNTER:
            prey = self.animals.get(FEEDER)
            if prey and prey.population > 1:
                prey.population -= 1
                animal.energy += 4.2 * animal.traits.efficiency
        else:
            if animal.on_land:
                supply = 1.0 if BUSH in self.growth else 0.0
            else:
                supply = min(1.0, sum(cell.kind == FEEDER for cell in cells) / 28)
            animal.energy += 1.7 * supply * animal.traits.efficiency
