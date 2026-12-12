"""Executable fixed-plant rules for the crossing experiments.

The simulator supplies the geometry, entry stop and reconnection acknowledgement.
This module works only with stage indices and finite resource sets, as defined in
the paper. Each operation returns a new allocation or refuses it without changing
the caller's allocation.
"""

from dataclasses import dataclass, replace


class AdmissionError(ValueError):
    """The proposed transition has no permission to proceed in this state."""


@dataclass(frozen=True, order=True)
class Token:
    kind: str
    value: str

    @classmethod
    def guard(cls, stage):
        return cls("guard", stage)

    @classmethod
    def zone(cls, cell):
        return cls("zone", cell)


@dataclass(frozen=True)
class Stage:
    name: str
    robot: str
    resources: frozenset[str]

    @property
    def cover(self):
        return {Token("resource", r) for r in self.resources} | {Token.guard(self.name)}


@dataclass(frozen=True)
class Model:
    routes: dict[str, tuple[Stage, ...]]
    zones: frozenset[str]

    def stage(self, robot, index):
        return self.routes[robot][index]


@dataclass(frozen=True)
class Maneuver:
    robot: str
    reconnect: int
    nominal: frozenset[Token]
    zones: frozenset[Token]
    foreign_stages: frozenset[str]

    @property
    def cover(self):
        return self.nominal | self.zones


@dataclass(frozen=True)
class Episode:
    target: int | None


@dataclass(frozen=True)
class State:
    q: dict[str, int]
    episode: dict[str, Episode]
    maneuver: dict[str, Maneuver | None]
    owner: dict[Token, str]


def initial_state(model):
    owners = {}
    seen = set()
    for robot, route in model.routes.items():
        if not route or route[0].resources or route[-1].resources:
            raise ValueError("routes require private initial and final stages")
        for stage in route:
            if stage.robot != robot or stage.name in seen:
                raise ValueError("each stage must uniquely identify its robot and position")
            seen.add(stage.name)
        owners[Token.guard(route[0].name)] = robot
    return State(
        dict.fromkeys(model.routes, 0),
        {robot: Episode(None) for robot in model.routes},
        dict.fromkeys(model.routes),
        owners,
    )


def active_robots(state):
    return {robot for robot, episode in state.episode.items() if episode.target is not None}


def claim(model, state, robot):
    """Nominal stages still needed after the present cover, through the private target."""
    target = state.episode[robot].target
    if target is None:
        return set()
    maneuver = state.maneuver[robot]
    start = maneuver.reconnect if maneuver is not None else state.q[robot]
    return {token for stage in model.routes[robot][start + 1 : target + 1] for token in stage.cover}


def can_finish(model, state, robot, completed):
    return all(
        state.owner.get(token) in (None, robot) or state.owner[token] in completed
        for token in claim(model, state, robot)
    )


def check_safe_order(model, state, order):
    if len(order) != len(set(order)) or set(order) != active_robots(state):
        return False
    completed = set()
    for robot in order:
        if not can_finish(model, state, robot, completed):
            return False
        completed.add(robot)
    return True


def find_safe_order(model, state):
    remaining = active_robots(state)
    completed = set()
    order = []
    while remaining:
        for robot in sorted(remaining):
            if can_finish(model, state, robot, completed):
                break
        else:
            return None
        order.append(robot)
        completed.add(robot)
        remaining.remove(robot)
    return order


def require_safe(model, proposal):
    if find_safe_order(model, proposal) is None:
        raise AdmissionError("unsafe_allocation")
    return proposal


def commit_episode(model, state, robot):
    index = state.q[robot]
    if state.episode[robot].target is not None or model.stage(robot, index).resources:
        raise AdmissionError("episode_requires_parked_private_stage")
    route = model.routes[robot]
    target = next((k for k in range(index + 1, len(route)) if not route[k].resources), None)
    if target is None:
        raise AdmissionError("no_later_private_stage")
    return require_safe(model, replace(state, episode=state.episode | {robot: Episode(target)}))


def transfer(model, state, robot, index, maneuver):
    cover = maneuver.cover if maneuver is not None else model.stage(robot, index).cover
    if any(state.owner.get(t) not in (None, robot) for t in cover):
        raise AdmissionError("occupied_token")
    owners = {token: owner for token, owner in state.owner.items() if owner != robot}
    owners.update(dict.fromkeys(cover, robot))
    target = state.episode[robot].target
    if maneuver is None and index == target:
        target = None
    proposal = State(
        state.q | {robot: index},
        state.episode | {robot: Episode(target)},
        state.maneuver | {robot: maneuver},
        owners,
    )
    return require_safe(model, proposal)


def advance(model, state, robot):
    if state.episode[robot].target is None or state.maneuver[robot] is not None:
        raise AdmissionError("nominal_advance_requires_open_episode")
    return transfer(model, state, robot, state.q[robot] + 1, None)


def start_maneuver(model, state, maneuver):
    robot = maneuver.robot
    index = state.q[robot]
    target = state.episode[robot].target
    if state.maneuver[robot] is not None or target is None or not index < maneuver.reconnect <= target:
        raise AdmissionError("reconnection_outside_open_episode")
    foreign = {s.name for name, route in model.routes.items() if name != robot for s in route}
    if not maneuver.foreign_stages <= foreign:
        raise AdmissionError("unknown_foreign_stage")
    required = model.stage(robot, maneuver.reconnect).cover | {
        Token.guard(s) for s in maneuver.foreign_stages
    }
    if maneuver.nominal != required or any(
        t.kind != "zone" or t.value not in model.zones for t in maneuver.zones
    ):
        raise AdmissionError("invalid_maneuver_cover")
    return transfer(model, state, robot, index, maneuver)


def finish_maneuver(model, state, robot):
    maneuver = state.maneuver[robot]
    if maneuver is None:
        raise AdmissionError("no_active_maneuver")
    return transfer(model, state, robot, maneuver.reconnect, None)
