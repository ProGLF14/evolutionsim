"""Two simulated cell types in the water above a vent mouth.

Positions are local east, north and up in micrometers. Energies are game units.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from evolution import Ecosystem, FEEDER, HUNTER

STEP = 0.1
UPKEEP = 0.24
MOVE_COST = 0.001
DIVISION_COST = 1.5
DIVISION_ENERGY = {FEEDER: 28.0, HUNTER: 32.0}
ELIGIBLE_FRACTION = 0.65
JOIN_CHANCE = 0.10
JOIN_RANGE_UM = 45.0
BASE_HP = {FEEDER: 6, HUNTER: 12}
BASE_ATTACK = {FEEDER: 1, HUNTER: 6}


@dataclass(frozen=True)
class Traits:
    radius_um: float
    speed_um_s: float
    upkeep: float
    efficiency: float

    def inherit(self, baseline, rng):
        """Copy the parent, changing one trait by 1–3% of its inherited value."""
        name = rng.choice(("radius_um", "speed_um_s", "upkeep", "efficiency"))
        value = getattr(self, name)
        original = getattr(baseline, name)
        delta = value * rng.uniform(0.01, 0.03)
        proposed = float(value + delta * rng.choice((-1, 1)))
        if not 0.7 * original <= proposed <= 1.3 * original:
            proposed = 2 * value - proposed
        return replace(self, **{name: proposed}), name, 100 * (proposed / value - 1)


FOUNDERS = {
    FEEDER: Traits(6.0, 12.0, UPKEEP, 0.93),
    HUNTER: Traits(10.0, 22.0, UPKEEP, 0.33),
}


@dataclass(eq=False)
class Cell:
    kind: int
    position_um: np.ndarray
    velocity: np.ndarray
    energy: float
    age: float = 0
    digesting: float = 0
    traits: Traits | None = None
    generation: int = 0
    can_band: bool = False
    partners: list = field(default_factory=list, repr=False)
    damage: float = 0.0
    attack_cooldown: float = 0.0
    bond_age: float = 0.0

    def __post_init__(self):
        if self.traits is None:
            self.traits = FOUNDERS[self.kind]

    @property
    def radius_um(self):
        return self.traits.radius_um

    @property
    def attack(self):
        return BASE_ATTACK[self.kind] + len(self.partners)

    @property
    def max_hp(self):
        return BASE_HP[self.kind] + 2 * len(self.partners)

    @property
    def hp(self):
        return max(0, self.max_hp - self.damage)

    def unlink(self, other):
        for cell, partner in ((self, other), (other, self)):
            alive = cell.hp > 0
            cell.partners.remove(partner)
            if not cell.partners:
                cell.bond_age = 0
            if alive:
                cell.damage = min(cell.damage, cell.max_hp - 1)


@dataclass
class Body:
    kind: int
    position_um: np.ndarray
    radius_um: float
    nutrients: float = 1.0

    @property
    def settled(self):
        return self.position_um[2] <= self.radius_um

    def sink(self, seconds, gravity_g):
        # Terminal settling in water scales with gravity and the square of radius.
        speed = 8 * gravity_g * (self.radius_um / 6)**2
        self.position_um[2] = max(self.radius_um, self.position_um[2] - seconds * speed)


class Colony:
    def __init__(self, vent, seed, gravity_g=1.3):
        self.vent = vent
        self.rng = np.random.default_rng(seed)
        self.band_rng = np.random.default_rng([*np.atleast_1d(seed).tolist(), 21])
        self.encounters = {FEEDER: set(), HUNTER: set()}
        self.ecosystem = Ecosystem(gravity_g, seed)
        self.cells = []
        self.bodies = []
        self.sinking = []
        self.births = self.meals = self.starved = 0
        self.last_mutation = None
        self.elapsed = 0.0
        for kind, count in ((FEEDER, 32), (HUNTER, 4)):
            for _ in range(count):
                position = self.rng.uniform([-320, -320, 15], [320, 320, 165])
                velocity = self.rng.normal(size=3)
                self.cells.append(Cell(kind, position, velocity, self.rng.uniform(10, 24),
                                       can_band=self.band_rng.random() < ELIGIBLE_FRACTION))
        # Start the view near a feeder, with a hunter close enough to give chase.
        self.cells[0].position_um[:] = (0, 0, 30)
        self.cells[-1].position_um[:] = (90, 30, 45)

    def advance(self, seconds, accelerated=False):
        self.elapsed += seconds
        dt = 4.0 if accelerated else STEP
        while self.elapsed >= dt - 1e-10:
            self.elapsed -= dt
            self.step(dt)

    def form_bands(self, kind, cells):
        """Roll once when a pair meets, never once per frame of the same encounter."""
        eligible = [cell for cell in cells if cell.can_band]
        nearby = set()
        if len(eligible) > 1:
            positions = np.array([cell.position_um for cell in eligible])
            offsets = positions[:, None] - positions[None, :]
            squared = np.einsum("ijk,ijk->ij", offsets, offsets)
            rows, cols = np.nonzero(np.triu(squared <= JOIN_RANGE_UM**2, k=1))
            for i, j in zip(rows, cols):
                a, b = eligible[i], eligible[j]
                pair = (a, b)
                nearby.add(pair)
                if pair not in self.encounters[kind] and b not in a.partners:
                    if self.band_rng.random() < JOIN_CHANCE:
                        a.partners.append(b)
                        b.partners.append(a)
        self.encounters[kind] = nearby

    def step(self, dt=STEP):
        if self.sinking:
            for body in self.sinking:
                body.sink(dt, self.ecosystem.gravity_g)
            self.sinking = [body for body in self.sinking if not body.settled]
        feeders = [cell for cell in self.cells if cell.kind == FEEDER]
        hunters = [cell for cell in self.cells if cell.kind == HUNTER]
        self.form_bands(FEEDER, feeders)
        self.form_bands(HUNTER, hunters)
        for cell in self.cells:
            cell.attack_cooldown = max(0, cell.attack_cooldown - dt)
            cell.damage = max(0, cell.damage - 0.3 * dt)
        # The vent supplies a finite energy flux, shared among nearby feeders.
        supply = self.vent.heat_kw / 20000
        share = min(1.0, 28 / max(1, len(feeders)))
        for cell in feeders:
            p = cell.position_um
            exposure = self.vent.plume_strength(np.hypot(*p[:2]) * 1e-6, p[2] * 1e-6)
            cell.energy += dt * cell.traits.efficiency * supply * exposure * share
            drift = self.rng.normal(size=3)
            cell.velocity = 0.94 * cell.velocity + 2.4 * drift - 0.002 * p
            self.move(cell, dt=dt)

        for hunter in hunters:
            hunter.digesting = max(0, hunter.digesting - dt)
            if feeders and hunter.digesting == 0 and hunter.energy < 26:
                offsets = np.array([prey.position_um - hunter.position_um for prey in feeders])
                distances = np.linalg.norm(offsets, axis=1)
                index = distances.argmin()
            else:
                index = None
            if index is not None and distances[index] <= 130:
                hunter.velocity = offsets[index]
                self.move(hunter, dt=dt, target_distance=distances[index])
                prey = feeders[index]
                contact = np.linalg.norm(prey.position_um - hunter.position_um)
                if contact <= prey.radius_um + hunter.radius_um and hunter.attack_cooldown == 0:
                    hunter.attack_cooldown = 0.5
                    prey.damage += hunter.attack
                    if prey.hp == 0:
                        hunter.energy += max(0, prey.energy) * hunter.traits.efficiency
                        hunter.digesting = 12.0
                        feeders.pop(index)
                        self.meals += 1
                    else:
                        hunter.damage += prey.attack
            else:
                hunter.velocity = 0.95 * hunter.velocity + self.rng.normal(size=3)
                self.move(hunter, wandering=True, dt=dt)

        for cell in self.cells:
            if cell.energy <= 0 or cell.hp <= 0:
                body = Body(cell.kind, cell.position_um.copy(), cell.radius_um)
                self.bodies.append(body)
                if not body.settled:
                    self.sinking.append(body)
                for partner in tuple(cell.partners):
                    cell.unlink(partner)
        self.cells = []
        for cell in feeders + hunters:
            if cell.energy <= 0 or cell.hp <= 0:
                self.starved += int(cell.energy <= 0)
                continue
            self.cells.append(cell)
            if cell.energy >= DIVISION_ENERGY[cell.kind] and cell.age >= 8:
                child = self.divide(cell)
                self.cells.append(child)
                self.births += 1
        self.ecosystem.advance(dt, self.cells, self.bodies)

    def divide(self, parent):
        parent.energy = (parent.energy - DIVISION_COST) / 2
        parent.age = 0
        traits, name, change = parent.traits.inherit(FOUNDERS[parent.kind], self.rng)
        shift = self.rng.normal(size=3)
        shift *= (parent.radius_um + traits.radius_um) / (2 * np.linalg.norm(shift))
        parent.position_um -= shift
        child = Cell(parent.kind, parent.position_um + 2 * shift, -parent.velocity,
                     parent.energy, traits=traits, generation=parent.generation + 1,
                     can_band=parent.can_band)
        parent.position_um[2] = max(parent.radius_um, parent.position_um[2])
        child.position_um[2] = max(child.radius_um, child.position_um[2])
        self.last_mutation = (child.kind, child.generation, name, change)
        return child

    def move(self, cell, wandering=False, dt=STEP, target_distance=None):
        for partner in tuple(cell.partners):
            offset = partner.position_um - cell.position_um
            distance = np.linalg.norm(offset)
            if distance > 2 * JOIN_RANGE_UM:
                cell.unlink(partner)
            elif distance > 0:
                # Stay close without pulling the two cell centers into each other.
                spacing = cell.radius_um + partner.radius_um + 4
                cell.velocity += 0.15 * (distance - spacing) * offset / (distance * len(cell.partners))
        max_speed = cell.traits.speed_um_s
        if wandering:
            max_speed *= 8 / FOUNDERS[HUNTER].speed_um_s
        speed = np.linalg.norm(cell.velocity)
        if speed > max_speed:
            cell.velocity *= max_speed / speed
        delta = cell.velocity * dt
        if target_distance is not None and np.linalg.norm(delta) > target_distance:
            delta *= target_distance / np.linalg.norm(delta)
        cell.position_um += delta
        if cell.position_um[2] < cell.radius_um:
            cell.position_um[2] = cell.radius_um
            cell.velocity[2] = abs(cell.velocity[2])
        cell.energy -= dt * cell.traits.upkeep + MOVE_COST * np.linalg.norm(delta)
        cell.age += dt

    def counts(self):
        feeders = sum(cell.kind == FEEDER for cell in self.cells)
        return feeders, len(self.cells) - feeders
