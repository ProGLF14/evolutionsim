"""Living cell groups and the feeder lineages they can establish on land."""

from dataclasses import dataclass

import numpy as np


FEEDER = 1
HUNTER = 2
MATURATION_SECONDS = 5
GENERATION_SECONDS = 120
FUNGI = "Fungi"
BUSH = "Bush"
TREE = "Tree"
# Required active feeder tissue time, then maximum height under Earth gravity.
GROWTH = {FUNGI: (300, 0.42), BUSH: (1500, 1.6), TREE: (4500, 7.8)}


def connected_cells(cells):
    """Walk each connected component once, including isolated cells."""
    remaining = set(cells)
    for cell in cells:
        if cell not in remaining:
            continue
        members = [cell]
        remaining.remove(cell)
        for member in members:
            for partner in member.partners:
                if partner in remaining:
                    remaining.remove(partner)
                    members.append(partner)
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
        self.groups = []
        self.growth = {}
        self.development = 0.0
        self.next_body = 0

    @property
    def largest(self):
        if self.growth:
            return max(self.growth.values(), key=lambda form: form.length_m)
        return max(self.groups, key=lambda group: len(group.members), default=None)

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
        # The founding cells must be alive, attached and feeding. Bare divisions
        # and hunter groups never contribute to the growth of land lineages.
        feeders = [group for group in self.groups if group.members[0].kind == FEEDER]
        if feeders:
            tissue = sum(cell.traits.efficiency for group in feeders for cell in group.members)
            self.development += seconds * min(1.0, tissue / 7.4)
            for stage, (threshold, height) in GROWTH.items():
                if stage in self.growth or self.development < threshold:
                    continue
                if stage == FUNGI and not bodies:
                    continue
                members = max(feeders, key=lambda group: len(group.members)).members
                traits = members[0].traits
                # A stem of fixed strength supports less height under greater load.
                self.growth[stage] = Growth(stage, height / self.gravity_g, traits, traits, len(members))

        for form in self.growth.values():
            if form.stage == FUNGI:
                # Decomposition consumes the organic fraction, leaving a shell.
                available = seconds / 30
                while available > 0 and self.next_body < len(bodies):
                    body = bodies[self.next_body]
                    if not body.settled:
                        break
                    consumed = min(available, body.nutrients)
                    body.nutrients -= consumed
                    form.nutrients += consumed
                    available -= consumed
                    if body.nutrients <= 0:
                        self.next_body += 1
                form.advance(max(0, min(seconds, form.nutrients * 30 - form.age)), self.rng)
            else:
                # Once established, rooted plants grow independently of the vent.
                form.advance(seconds, self.rng)
