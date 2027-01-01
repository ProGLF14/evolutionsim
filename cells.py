"""Two simulated cell types in the water above a vent mouth.

Positions are local east, north and up in micrometers. Energies are game units.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from evolution import Ecosystem, FEEDER, HUNTER, Fungus, connected_cells, connected_group

STEP = 0.1
UPKEEP = 0.24
MOVE_COST = 0.001
DIVISION_COST = 1.5
DIVISION_ENERGY = {FEEDER: 28.0, HUNTER: 32.0}
ELIGIBLE_FRACTION = 0.65
JOIN_CHANCE = 0.10
JOIN_RANGE_UM = 45.0
# Soft membranes flatten slightly where they touch.
CONTACT_FRACTION = 0.90
CORE, MIDDLE, OUTER = 1, 2, 3
BASE_HP = {FEEDER: 6, HUNTER: 12}
BASE_ATTACK = {FEEDER: 1, HUNTER: 6}
TWINS = "Twins"
LONG_SIGHT = "Long sight"
FAST_DIGESTION = "Fast digestion"
HUNTER_MUTATION_CHANCE = 0.20
TWIN_CHANCE = 0.25
DODGE = "Dodge"
ARMOR = "Armor"
FEEDER_MUTATION_CHANCE = 0.20
DODGE_CHANCE = 0.30
DODGE_COST = 0.5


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
    hunter_mutation: str | None = None
    feeder_mutation: str | None = None
    bond_role: int = 0

    def __post_init__(self):
        if self.traits is None:
            self.traits = FOUNDERS[self.kind]

    @property
    def radius_um(self):
        return self.traits.radius_um

    @property
    def sight_um(self):
        return 165 if self.hunter_mutation == LONG_SIGHT else 130

    @property
    def digestion_seconds(self):
        return 10.0 if self.hunter_mutation == FAST_DIGESTION else 12.0

    @property
    def upkeep(self):
        # Maintaining a larger sensory field or quicker digestion consumes energy.
        upkeep = self.traits.upkeep
        if self.hunter_mutation in (LONG_SIGHT, FAST_DIGESTION):
            upkeep *= 1.5
        if self.feeder_mutation == ARMOR:
            upkeep *= 1.2
        if self.bond_role:
            upkeep *= 1 - 0.1 * (OUTER - self.bond_role)
        return upkeep

    @property
    def attack(self):
        bonus = self.bond_role or len(self.partners)
        return BASE_ATTACK[self.kind] + bonus + (self.feeder_mutation == ARMOR)

    @property
    def max_hp(self):
        shelter = OUTER - self.bond_role if self.bond_role else 0
        return BASE_HP[self.kind] + 2 * len(self.partners) + 4 * (self.feeder_mutation == ARMOR) + shelter

    @property
    def hp(self):
        return max(0, self.max_hp - self.damage)

    def update_bond_roles(self):
        """Assign roles from the group's actual 3D shape after a bond changes."""
        members = connected_group(self)
        if len(members) < 3:
            for cell in members:
                cell.bond_role = 0
            return
        positions = np.array([cell.position_um for cell in members])
        distances = np.linalg.norm(positions - positions.mean(axis=0), axis=1)
        radius = distances.max()
        for cell, distance in zip(members, distances):
            alive = cell.hp > 0
            if distance < radius / 3:
                cell.bond_role = CORE
            elif distance < 2 * radius / 3:
                cell.bond_role = MIDDLE
            else:
                cell.bond_role = OUTER
            if alive:
                cell.damage = min(cell.damage, cell.max_hp - 1)

    def unlink(self, other):
        living = [cell for cell in (self, other) if cell.hp > 0]
        for cell, partner in ((self, other), (other, self)):
            cell.partners.remove(partner)
            if not cell.partners:
                cell.bond_age = 0
        self.update_bond_roles()
        other.update_bond_roles()
        for cell in living:
            cell.damage = min(cell.damage, cell.max_hp - 1)


@dataclass
class Body:
    kind: int
    position_um: np.ndarray
    radius_um: float
    nutrients: float = 1.0
    fungus: Fungus | None = field(default=None, repr=False)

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
        self.mutation_rng = np.random.default_rng([*np.atleast_1d(seed).tolist(), 37])
        self.feeder_rng = np.random.default_rng([*np.atleast_1d(seed).tolist(), 38])
        self.encounters = {FEEDER: set(), HUNTER: set()}
        self.approaching = {FEEDER: set(), HUNTER: set()}
        self.ecosystem = Ecosystem(gravity_g, seed)
        self.cells = []
        self.bodies = []
        self.births = self.meals = self.starved = 0
        self.last_mutation = None
        self.last_hunter_mutation = None
        self.twin_births = 0
        self.dodges = 0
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
                        self.approaching[kind].add(pair)
        self.encounters[kind] = nearby
        self.approaching[kind].intersection_update(nearby)

    def move_cells(self, kind, cells, dt):
        """Translate each attached group together and close successful encounters."""
        groups = list(connected_cells(cells))
        membership = {cell: group for group in groups for cell in group}
        for group in groups:
            if len(group) > 1:
                velocity = np.mean([cell.velocity for cell in group], axis=0)
                for cell in group:
                    cell.velocity = velocity.copy()

        # A group can approach only one partner at a time. Keep the closest
        # successful encounter so competing directions cannot pull it apart.
        moving = set()
        joined = []
        pairs = sorted(self.approaching[kind],
                       key=lambda pair: np.linalg.norm(pair[0].position_um - pair[1].position_um))
        for a, b in pairs:
            left, right = membership[a], membership[b]
            if left is right:
                self.approaching[kind].remove((a, b))
                continue
            if a in moving or b in moving:
                continue
            offset = b.position_um - a.position_um
            distance = np.linalg.norm(offset)
            direction = offset / distance if distance else np.array([1., 0., 0.])
            contact = CONTACT_FRACTION * (a.radius_um + b.radius_um)
            speed = min(a.traits.speed_um_s, b.traits.speed_um_s)
            travel = min(speed * dt, (distance - contact) / 2)
            # Raise both sides equally if one would otherwise hit the rock.
            shift = direction * travel
            lift = max(0, max(cell.radius_um - cell.position_um[2] - shift[2] for cell in left),
                       max(cell.radius_um - cell.position_um[2] + shift[2] for cell in right))
            for group, sign in ((left, 1), (right, -1)):
                delta = shift * sign
                delta[2] += lift
                for cell in group:
                    cell.velocity = delta / dt
                    moving.add(cell)
            if distance - 2 * travel <= contact + 1e-9:
                a.partners.append(b)
                b.partners.append(a)
                joined.append(a)
                self.approaching[kind].remove((a, b))

        for group in groups:
            delta = group[0].velocity * dt
            floor = max(cell.radius_um - cell.position_um[2] for cell in group)
            delta[2] = max(delta[2], floor)
            if group[0].velocity[2] < 0 and delta[2] == floor:
                for cell in group:
                    cell.velocity[2] = abs(cell.velocity[2])
            distance = np.linalg.norm(delta)
            for cell in group:
                cell.position_um += delta
                cell.energy -= dt * cell.upkeep + MOVE_COST * distance
                cell.age += dt
        # Positions are now at contact. Rigid motion preserves the roles until
        # the next bond change, so the calculation is unnecessary on other ticks.
        for cell in joined:
            cell.update_bond_roles()

    def step(self, dt=STEP):
        for body in self.bodies:
            if not body.settled:
                body.sink(dt, self.ecosystem.gravity_g)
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
            self.limit_speed(cell)
        self.move_cells(FEEDER, feeders, dt)

        targets = {}
        for hunter in hunters:
            hunter.digesting = max(0, hunter.digesting - dt)
            if feeders and hunter.digesting == 0 and hunter.energy < 26:
                offsets = np.array([prey.position_um - hunter.position_um for prey in feeders])
                distances = np.linalg.norm(offsets, axis=1)
                index = distances.argmin()
            else:
                index = None
            if index is not None and distances[index] <= hunter.sight_um:
                hunter.velocity = offsets[index] / dt
                self.limit_speed(hunter)
                targets[hunter] = feeders[index]
            else:
                hunter.velocity = 0.95 * hunter.velocity + self.rng.normal(size=3)
                self.limit_speed(hunter, wandering=True)
        self.move_cells(HUNTER, hunters, dt)
        for hunter, prey in targets.items():
            if prey.hp > 0:
                contact = np.linalg.norm(prey.position_um - hunter.position_um)
                if contact <= prey.radius_um + hunter.radius_um and hunter.attack_cooldown == 0:
                    hunter.attack_cooldown = 0.5
                    if self.dodge(prey, hunter):
                        continue
                    prey.damage += hunter.attack
                    if prey.hp == 0:
                        hunter.energy += max(0, prey.energy) * hunter.traits.efficiency
                        hunter.digesting = hunter.digestion_seconds
                        feeders.remove(prey)
                        self.meals += 1
                    else:
                        hunter.damage += prey.attack

        for cell in self.cells:
            if cell.energy <= 0 or cell.hp <= 0:
                body = Body(cell.kind, cell.position_um.copy(), cell.radius_um)
                self.bodies.append(body)
                for partner in tuple(cell.partners):
                    cell.unlink(partner)
        self.cells = []
        for cell in feeders + hunters:
            if cell.energy <= 0 or cell.hp <= 0:
                self.starved += int(cell.energy <= 0)
                continue
            self.cells.append(cell)
            if cell.energy >= DIVISION_ENERGY[cell.kind] and cell.age >= 8:
                offspring = self.reproduce(cell)
                self.cells.extend(offspring)
                self.births += len(offspring)
        self.ecosystem.advance(dt, self.cells, self.bodies)

    def dodge(self, prey, hunter):
        if prey.feeder_mutation != DODGE:
            return False
        travel = prey.radius_um + hunter.radius_um
        if prey.energy <= DODGE_COST + MOVE_COST * travel:
            return False
        if self.feeder_rng.random() >= DODGE_CHANCE:
            return False
        # A short horizontal burst keeps the group above the rock and preserves
        # every membrane contact, including indirect bonds.
        away = prey.position_um[:2] - hunter.position_um[:2]
        distance = np.linalg.norm(away)
        direction = away / distance if distance else np.array([1., 0.])
        members = connected_group(prey)
        for member in members:
            member.position_um[:2] += travel * direction
            member.energy -= MOVE_COST * travel
        prey.energy -= DODGE_COST
        self.dodges += 1
        return True

    def reproduce(self, parent):
        child = self.divide(parent)
        if child.hunter_mutation != TWINS or self.mutation_rng.random() >= TWIN_CHANCE:
            return [child]

        # A second daughter costs another division. All three share the reserve.
        energy = (parent.energy + child.energy - DIVISION_COST) / 3
        parent.energy = child.energy = energy
        # Place the twin beside the parent, perpendicular to the first daughter.
        offset = child.position_um - parent.position_um
        side = np.array([-offset[1], offset[0], 0.0])
        if not np.any(side):
            side[0] = 1.0
        side *= (parent.radius_um + child.radius_um) / np.linalg.norm(side)
        twin = Cell(HUNTER, parent.position_um + side, parent.velocity.copy(), energy,
                    traits=child.traits, generation=child.generation, can_band=child.can_band,
                    hunter_mutation=child.hunter_mutation)
        twin.position_um[2] = max(twin.radius_um, twin.position_um[2])
        self.twin_births += 1
        self.last_hunter_mutation = TWINS
        return [child, twin]

    def divide(self, parent):
        parent.energy = (parent.energy - DIVISION_COST) / 2
        parent.age = 0
        traits, name, change = parent.traits.inherit(FOUNDERS[parent.kind], self.rng)
        shift = self.rng.normal(size=3)
        shift *= (parent.radius_um + traits.radius_um) / (2 * np.linalg.norm(shift))
        # An attached parent stays in place while the daughter buds outward.
        if not parent.partners:
            parent.position_um -= shift
        child = Cell(parent.kind, parent.position_um + 2 * shift, -parent.velocity,
                     parent.energy, traits=traits, generation=parent.generation + 1,
                     can_band=parent.can_band, hunter_mutation=parent.hunter_mutation,
                     feeder_mutation=parent.feeder_mutation)
        if parent.kind == FEEDER and child.feeder_mutation is None:
            if self.feeder_rng.random() < FEEDER_MUTATION_CHANCE:
                child.feeder_mutation = str(self.feeder_rng.choice((DODGE, ARMOR)))
        if parent.kind == HUNTER and child.hunter_mutation is None:
            if self.mutation_rng.random() < HUNTER_MUTATION_CHANCE:
                child.hunter_mutation = str(self.mutation_rng.choice((TWINS, LONG_SIGHT, FAST_DIGESTION)))
                self.last_hunter_mutation = child.hunter_mutation
        parent.position_um[2] = max(parent.radius_um, parent.position_um[2])
        child.position_um[2] = max(child.radius_um, child.position_um[2])
        self.last_mutation = (child.kind, child.generation, name, change)
        return child

    def limit_speed(self, cell, wandering=False):
        max_speed = cell.traits.speed_um_s
        if wandering:
            max_speed *= 8 / FOUNDERS[HUNTER].speed_um_s
        speed = np.linalg.norm(cell.velocity)
        if speed > max_speed:
            cell.velocity *= max_speed / speed

    def counts(self):
        feeders = sum(cell.kind == FEEDER for cell in self.cells)
        return feeders, len(self.cells) - feeders
