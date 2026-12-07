from bisect import bisect_right
from collections import deque
from dataclasses import dataclass

from control.petri_nets.Marking import Marking
from control.petri_nets.PetriNet import PetriNet, StateSpaceLimitError

POSITION_EPS = 1e-9
ACQUIRE = "acquire"
RELEASE = "release"


@dataclass(frozen=True)
class Block:
    """Contiguous stretch [s_l, s_u] of collision sectors on a robot path, entered as one unit."""
    s_l: float
    s_u: float
    resources: frozenset
    parts: tuple = ()

    def exits(self, gradual: bool) -> dict:
        """Per resource: where the robot stops needing it. The block end or, with gradual
        release, the end of the last original (unmerged) sector of the block using it."""
        exits = dict.fromkeys(self.resources, self.s_u)
        if gradual:
            last = {}
            for _, s_u, ids in self.parts:
                for res_id in ids:
                    last[res_id] = max(last.get(res_id, s_u), s_u)
            exits.update(last)
        return exits


@dataclass(frozen=True)
class Stage:
    robot_id: int
    index: int
    place: str
    s_start: float
    s_end: float
    resources: frozenset


@dataclass
class RobotRoute:
    robot_id: int
    blocks: list[Block]
    stages: list[Stage]
    transitions: list[str]
    # Resources the robot still has to acquire from each stage to the end of its path
    suffix_need: list[frozenset]

    @property
    def final_stage(self) -> Stage:
        return self.stages[-1]


@dataclass(frozen=True)
class FeasibilityReport:
    verdict: str  # "feasible", "infeasible" or "invalid"
    reason: str = ""
    order: tuple | None = None
    sequence: tuple | None = None

    @property
    def feasible(self) -> bool:
        return self.verdict == "feasible"


@dataclass
class _Event:
    s: float
    kind: str
    resources: set
    ref_s: float


def braking_distance(agv) -> float:
    return agv.state.max_v ** 2 / (2 * agv.state.max_a)


def path_blocks(agv) -> list[Block]:
    """Collision sectors of the path in the global coordinate s, touching ones joined into blocks."""
    pieces = []
    for curve_idx, sectors in agv.path_sectors.items():
        for sector in sectors:
            if sector.is_private:
                continue
            parts = tuple((agv.coord.s(curve_idx, t_l), agv.coord.s(curve_idx, t_u), frozenset(ids))
                          for t_l, t_u, ids in sector.parts)
            pieces.append((agv.coord.s(curve_idx, sector.t_l[0]), agv.coord.s(curve_idx, sector.t_u[0]),
                           frozenset(sector.resource_ids), parts))
    pieces.sort(key=lambda piece: (piece[0], piece[1]))

    blocks = []
    for s_l, s_u, resources, parts in pieces:
        if blocks and s_l <= blocks[-1].s_u + POSITION_EPS:
            last = blocks[-1]
            blocks[-1] = Block(last.s_l, max(last.s_u, s_u), last.resources | resources, last.parts + parts)
        else:
            blocks.append(Block(s_l, s_u, resources, parts))
    return blocks


def route_events(blocks: list[Block], lookahead: float, total: float,
                 gradual_release: bool = True) -> tuple[frozenset, list[_Event]]:
    """Resources held at the start and the ordered acquire/release events along the path.

    A block is acquired whole lookahead before its entry. Its resources are released at
    its exit, or with gradual release each one past the last original sector using it.
    A block containing the start is held from the beginning; a resource needed up to the
    path end is never released. A resource whose next use is acquired before its previous
    release is kept.
    """
    spans = {}
    for block in blocks:
        acquire = None if block.s_l <= POSITION_EPS else max(0.0, block.s_l - lookahead)
        exits = block.exits(gradual_release)
        for res_id in block.resources:
            release = None if exits[res_id] >= total - POSITION_EPS else exits[res_id]
            resource_spans = spans.setdefault(res_id, [])
            if resource_spans and (resource_spans[-1][2] is None or (acquire or 0.0) <= resource_spans[-1][2]):
                if resource_spans[-1][2] is not None:
                    resource_spans[-1][2] = release
            else:
                resource_spans.append([acquire, block.s_l, release])

    initial = frozenset(r for r, resource_spans in spans.items() if resource_spans[0][0] is None)
    raw = []
    for res_id, resource_spans in spans.items():
        for acquire, entry, release in resource_spans:
            if acquire is not None:
                raw.append((acquire, 1, res_id, entry))
            if release is not None:
                raw.append((release, 0, res_id, release))
    # Releases come before acquisitions at the same position
    raw.sort(key=lambda event: (event[0], event[1], event[2]))

    events = []
    for s, order, res_id, ref_s in raw:
        kind = ACQUIRE if order else RELEASE
        if events and events[-1].kind == kind and s - events[-1].s <= POSITION_EPS:
            events[-1].resources.add(res_id)
            events[-1].ref_s = min(events[-1].ref_s, ref_s)
        else:
            events.append(_Event(s, kind, {res_id}, ref_s))
    return initial, events


class MMRSNet:
    """Petri net of the multi-robot resource allocation system (S3PR-like).

    Each robot is a chain of stage places, one token moving along it; a stage records
    the collision resources the robot holds there. Every transition either acquires or
    releases resources, each resource place holds one token while the resource is free.
    Valid scenarios start and end every path in a private sector, so robots hold no
    resources at the start and at the end.
    """

    def __init__(self, net: PetriNet, routes: dict[int, RobotRoute]):
        self.net = net
        self.routes = routes

    @classmethod
    def from_agvs(cls, agvs, acquire_lookahead: float | None = None, gradual_release: bool = True) -> "MMRSNet":
        """Build the net from prepared sectors; lookahead defaults to each robot's braking distance."""
        plans = []
        held_at_start = set()
        for agv in agvs:
            lookahead = braking_distance(agv) if acquire_lookahead is None else acquire_lookahead
            blocks = path_blocks(agv)
            initial, events = route_events(blocks, lookahead, agv.coord.total, gradual_release)
            plans.append((agv.id, blocks, initial, events, agv.coord.total))
            held_at_start |= initial

        net = PetriNet("MMRS")
        for res_id in sorted({r for _, blocks, *_ in plans for block in blocks for r in block.resources}):
            net.add_place(res_id, tokens=0 if res_id in held_at_start else 1, capacity=1, kind="resource")
        routes = {robot_id: cls._add_route(net, robot_id, blocks, initial, events, total)
                  for robot_id, blocks, initial, events, total in plans}
        return cls(net, routes)

    @staticmethod
    def _add_route(net, robot_id, blocks, initial, events, total) -> RobotRoute:
        held = [frozenset(initial)]
        for event in events:
            change = frozenset(event.resources)
            held.append(held[-1] | change if event.kind == ACQUIRE else held[-1] - change)
        bounds = [0.0] + [event.s for event in events] + [total]
        stages = [Stage(robot_id, k, f"agv{robot_id}_s{k}", bounds[k], bounds[k + 1], resources)
                  for k, resources in enumerate(held)]
        for stage in stages:
            net.add_place(stage.place, tokens=1 if stage.index == 0 else 0, capacity=1, kind="stage",
                          robot=robot_id, index=stage.index, resources=stage.resources)

        transitions = []
        for k, event in enumerate(events):
            name = f"agv{robot_id}_t{k}"
            resources = sorted(event.resources)
            current, following = stages[k].place, stages[k + 1].place
            if event.kind == ACQUIRE:
                net.add_transition(name, [current, *resources], [following], robot=robot_id, kind=ACQUIRE,
                                   s=event.s, entry_s=event.ref_s, resources=frozenset(resources))
            else:
                net.add_transition(name, [current], [following, *resources], robot=robot_id, kind=RELEASE,
                                   s=event.s, exit_s=event.ref_s, resources=frozenset(resources))
            transitions.append(name)

        suffix_need = [frozenset()] * len(stages)
        need = frozenset()
        for k in range(len(events) - 1, -1, -1):
            if events[k].kind == ACQUIRE:
                need = need | events[k].resources
            suffix_need[k] = need
        return RobotRoute(robot_id, blocks, stages, transitions, suffix_need)

    @property
    def resources(self) -> list[str]:
        return [name for name, place in self.net.places.items() if place.data.get("kind") == "resource"]

    @property
    def final_marking(self) -> Marking:
        """Every robot at the end of its path; resources it parks on stay taken."""
        tokens = {route.final_stage.place: 1 for route in self.routes.values()}
        parked = set().union(*(route.final_stage.resources for route in self.routes.values()))
        tokens.update({res_id: 1 for res_id in self.resources if res_id not in parked})
        return Marking(tokens)

    def stage_index(self, robot_id: int, marking: Marking | None = None) -> int:
        m = self.net.marking if marking is None else marking
        for stage in self.routes[robot_id].stages:
            if m[stage.place]:
                return stage.index
        raise ValueError(f"robot {robot_id} has no token in {m}")

    def stage(self, robot_id: int, marking: Marking | None = None) -> Stage:
        return self.routes[robot_id].stages[self.stage_index(robot_id, marking)]

    def stage_at(self, robot_id: int, s: float) -> Stage:
        """Stage reached once every transition positioned at or before s has fired."""
        stages = self.routes[robot_id].stages
        starts = [stage.s_start for stage in stages[1:]]
        return stages[bisect_right(starts, s)]

    def held_resources(self, robot_id: int, marking: Marking | None = None) -> frozenset:
        return self.stage(robot_id, marking).resources

    def mutual_exclusion_invariants(self) -> dict[str, dict[str, int]]:
        """Per resource r: r + (stages holding r) = 1."""
        invariants = {res_id: {res_id: 1} for res_id in self.resources}
        for route in self.routes.values():
            for stage in route.stages:
                for res_id in stage.resources:
                    invariants[res_id][stage.place] = 1
        return invariants

    def robot_invariants(self) -> dict[int, dict[str, int]]:
        """Per robot: its stage places hold exactly one token."""
        return {robot_id: {stage.place: 1 for stage in route.stages} for robot_id, route in self.routes.items()}

    def invariant_violations(self, marking: Marking | None = None) -> list[str]:
        violations = []
        for res_id, weights in self.mutual_exclusion_invariants().items():
            if (total := self.net.weighted_sum(weights, marking)) != 1:
                violations.append(f"resource {res_id}: {total} instead of 1")
        for robot_id, weights in self.robot_invariants().items():
            if (total := self.net.weighted_sum(weights, marking)) != 1:
                violations.append(f"robot {robot_id}: {total} stage tokens")
        return violations

    def endpoint_violations(self) -> list[str]:
        """Robots whose path starts or ends inside a collision zone."""
        violations = []
        for robot_id, route in self.routes.items():
            if route.stages[0].resources:
                violations.append(f"robot {robot_id} starts in a collision zone")
            if route.final_stage.resources:
                violations.append(f"robot {robot_id} ends in a collision zone")
        return violations

    def _past_releases(self, robot_id: int, index: int) -> int:
        """Stage reached by firing the release transitions directly ahead of a stage."""
        transitions = self.routes[robot_id].transitions
        while index < len(transitions) and self.net.transitions[transitions[index]].data["kind"] == RELEASE:
            index += 1
        return index

    def sequential_order(self, marking: Marking | None = None) -> list[int] | None:
        """Banker's check: order in which the robots can drive to their ends one at a time.

        Every robot first passes the releases directly ahead of it, which need no resources.
        A robot can finish when no other robot holds what it still has to acquire. A finished
        robot holds nothing, so the greedy choice finds an order whenever one exists. None if
        there is no order; an order proves that the final marking is reachable.
        """
        m = self.net.marking if marking is None else marking
        current = {robot_id: self._past_releases(robot_id, self.stage_index(robot_id, m)) for robot_id in self.routes}
        held = {robot_id: self.routes[robot_id].stages[k].resources for robot_id, k in current.items()}
        remaining = list(self.routes)
        order = []
        # Stays empty unless a path breaks the private start/end rule
        parked = set()
        while remaining:
            for robot_id in remaining:
                others = parked.union(*(held[o] for o in remaining if o != robot_id))
                if self.routes[robot_id].suffix_need[current[robot_id]].isdisjoint(others):
                    break
            else:
                return None
            remaining.remove(robot_id)
            order.append(robot_id)
            parked |= self.routes[robot_id].final_stage.resources
        return order

    def order_sequence(self, order: list[int], marking: Marking | None = None) -> list[str]:
        """Firing sequence realising a sequential order found by sequential_order."""
        m = self.net.marking if marking is None else marking
        sequence = []
        start = {}
        for robot_id, route in self.routes.items():
            index = self.stage_index(robot_id, m)
            start[robot_id] = self._past_releases(robot_id, index)
            sequence.extend(route.transitions[index:start[robot_id]])
        for robot_id in order:
            sequence.extend(self.routes[robot_id].transitions[start[robot_id]:])
        return sequence

    def find_completion(self, marking: Marking | None = None, max_states: int = 50_000) -> list[str] | None:
        """Shortest firing sequence to the final marking, None if it is unreachable.

        Exact search over the reachable markings; only the next transition of each robot
        chain can be enabled, and the marking is identified by the robots' stage indices.
        """
        start = self.net.marking if marking is None else marking
        robots = list(self.routes)
        lengths = [len(self.routes[r].transitions) for r in robots]
        start_key = tuple(self.stage_index(r, start) for r in robots)
        parents = {start_key: None}
        queue = deque([(start_key, start)])
        while queue:
            key, m = queue.popleft()
            if all(k == n for k, n in zip(key, lengths)):
                sequence = []
                while parents[key] is not None:
                    key, name = parents[key]
                    sequence.append(name)
                return sequence[::-1]
            for i, robot_id in enumerate(robots):
                if key[i] == lengths[i]:
                    continue
                name = self.routes[robot_id].transitions[key[i]]
                if not self.net.is_enabled(name, m):
                    continue
                successor = key[:i] + (key[i] + 1,) + key[i + 1:]
                if successor in parents:
                    continue
                if len(parents) >= max_states:
                    raise StateSpaceLimitError(f"more than {max_states} reachable markings")
                parents[successor] = (key, name)
                queue.append((successor, self.net.fire(name, m)))
        return None

    def check_feasibility(self) -> FeasibilityReport:
        """Whether all robots can reach the ends of their paths from the initial marking."""
        if violations := self.endpoint_violations():
            return FeasibilityReport("invalid", "; ".join(violations) + " (paths must start and end in private sectors)")
        order = self.sequential_order()
        if order is None:
            return FeasibilityReport("infeasible", "no robot can finish without resources held by the others")
        return FeasibilityReport("feasible", "robots can finish one after another", order=tuple(order),
                                 sequence=tuple(self.order_sequence(order)))
