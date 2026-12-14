import math
from collections import Counter, deque
from dataclasses import dataclass

from control.CollisionSectorDetector import is_convoy_cell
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


@dataclass
class RouteEvent:
    """Acquisition requested at s for a block entered at ref_s, or release when passing s."""
    s: float
    kind: str
    resources: set
    ref_s: float


@dataclass(frozen=True)
class Stage:
    """Robot state after its first `acquired` acquisitions and first `released` releases.

    acquire and release name the transitions leaving the stage; None when no such event
    is left or the other kind has to happen first.
    """
    robot_id: int
    index: int
    place: str
    acquired: int
    released: int
    resources: frozenset
    acquire: str | None = None
    release: str | None = None


@dataclass
class RobotRoute:
    robot_id: int
    blocks: list[Block]
    acquisitions: list[RouteEvent]
    releases: list[RouteEvent]
    stages: list[Stage]
    # Stage each transition of the robot leads to
    targets: dict[str, Stage]
    # Resources the robot still has to acquire, per number of acquisitions done
    suffix_need: list[frozenset]

    @property
    def final_stage(self) -> Stage:
        return self.stages[-1]

    @property
    def transitions(self) -> list[str]:
        """Firing sequence along the whole path when every request is granted at once."""
        return self.path(self.stages[0])

    def horizon(self, stage: Stage) -> float:
        """Entry of the next acquisition, which the robot may not pass before it is granted."""
        return self.acquisitions[stage.acquired].ref_s if stage.acquired < len(self.acquisitions) else math.inf

    def release_closure(self, stage: Stage) -> tuple[list[str], Stage]:
        """Releases the robot passes before its next acquisition and the stage it then reaches."""
        names = []
        while stage.release is not None:
            names.append(stage.release)
            stage = self.targets[stage.release]
        return names, stage

    def path(self, stage: Stage) -> list[str]:
        """Firing sequence from a stage to the path end when every request is granted at once.

        When both an acquisition and a release leave a stage, the request comes first.
        """
        names = []
        while (name := stage.acquire or stage.release) is not None:
            names.append(name)
            stage = self.targets[name]
        return names

    def stage_at(self, s: float) -> Stage:
        """Stage on the path of `transitions` once every event at or before s has happened."""
        counts = (sum(e.s <= s for e in self.acquisitions), sum(e.s <= s for e in self.releases))
        return next(stage for stage in self.stages if (stage.acquired, stage.released) == counts)

    def stage_with(self, acquired: int, released: int) -> Stage | None:
        return next((stage for stage in self.stages if (stage.acquired, stage.released) == (acquired, released)), None)

    def occupancy_stage(self, s: float) -> Stage | None:
        """Stage of a robot at s that holds only the blocks it is inside: every block entered
        before s acquired, every release at or before s passed unless it is at or behind the
        entry of the next block. None if no stage matches."""
        acquired = sum(e.ref_s + POSITION_EPS < s for e in self.acquisitions)
        entry = self.acquisitions[acquired].ref_s if acquired < len(self.acquisitions) else math.inf
        released = sum(e.s - POSITION_EPS <= s and e.s < entry - POSITION_EPS for e in self.releases)
        return self.stage_with(acquired, released)


@dataclass(frozen=True)
class FeasibilityReport:
    verdict: str  # "feasible", "infeasible" or "invalid"
    reason: str = ""
    order: tuple | None = None
    sequence: tuple | None = None

    @property
    def feasible(self) -> bool:
        return self.verdict == "feasible"


def braking_distance(agv) -> float:
    return agv.state.max_v ** 2 / (2 * agv.state.max_a)


def path_blocks(agv, groups: bool = True, gradual_release: bool = True) -> list[Block]:
    """Collision zones of the path in the global coordinate s, joined into blocks.

    The zones are the merged collision sectors or, with groups, the original sectors inside
    them, so original sectors separated by a gap are entered as separate blocks. A zone joins
    every block that still holds a resource where the zone starts, except a block holding only
    convoy cells there. So convoy cells, with groups, are entered one after another, and a
    robot waiting for a block holds nothing but convoy cells.
    """
    pieces = []
    for curve_idx, sectors in agv.path_sectors.items():
        for sector in sectors:
            if sector.is_private:
                continue
            parts = tuple((agv.coord.s(curve_idx, t_l), agv.coord.s(curve_idx, t_u), frozenset(ids))
                          for t_l, t_u, ids in sector.parts)
            if groups:
                pieces += [(*part, (part,)) for part in parts]
            else:
                pieces.append((agv.coord.s(curve_idx, sector.t_l[0]), agv.coord.s(curve_idx, sector.t_u[0]),
                               frozenset(sector.resource_ids), parts))
    pieces.sort(key=lambda piece: (piece[0], piece[1]))

    def held_until(block: Block) -> float:
        exits = block.exits(gradual_release)
        return max((s for res_id, s in exits.items() if not (groups and is_convoy_cell(res_id))), default=-math.inf)

    blocks, open_blocks = [], []
    for s_l, s_u, resources, parts in pieces:
        joined, still_open = [Block(s_l, s_u, resources, parts)], []
        for block, held in open_blocks:
            if held >= s_l - POSITION_EPS:
                joined.append(block)
            elif block.s_l < s_l - POSITION_EPS:
                blocks.append(block)
            else:
                still_open.append((block, held))
        block = Block(min(b.s_l for b in joined), max(b.s_u for b in joined),
                      frozenset().union(*(b.resources for b in joined)),
                      tuple(sorted((part for b in joined for part in b.parts), key=lambda part: part[:2])))
        open_blocks = still_open + [(block, held_until(block))]
    blocks += [block for block, _ in open_blocks]
    return sorted(blocks, key=lambda block: (block.s_l, block.s_u))


def route_events(blocks: list[Block], lookahead: float, total: float,
                 gradual_release: bool = True) -> tuple[frozenset, list[RouteEvent], list[RouteEvent]]:
    """Resources held at the start, the acquisitions and the releases along the path, each in path order.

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

    acquisitions, releases = [], []
    for s, order, res_id, ref_s in raw:
        events = acquisitions if order else releases
        if events and s - events[-1].s <= POSITION_EPS:
            events[-1].resources.add(res_id)
            events[-1].ref_s = min(events[-1].ref_s, ref_s)
        else:
            events.append(RouteEvent(s, ACQUIRE if order else RELEASE, {res_id}, ref_s))
    return initial, acquisitions, releases


class MMRSNet:
    """Petri net of the multi-robot resource allocation system (S3PR-like).

    Each robot is a state machine of stage places with one token; a stage counts the
    acquisitions and releases the robot has done and records the resources it holds.
    Acquisitions are requested ahead of a block and granted by the supervisor, releases
    happen when the robot passes them, also while a request is pending, so both orders
    of a request and a release it can pass are in the machine. Every transition either
    acquires or releases resources, each resource place holds one token while the
    resource is free. Valid scenarios start and end every path in a private sector, so
    robots hold no resources at the start and at the end.
    """

    def __init__(self, net: PetriNet, routes: dict[int, RobotRoute]):
        self.net = net
        self.routes = routes

    @classmethod
    def from_agvs(cls, agvs, acquire_lookahead: float | None = None, gradual_release: bool = True,
                  group_acquisition: bool = True) -> "MMRSNet":
        """Build the net from prepared sectors; lookahead defaults to each robot's braking distance."""
        plans = []
        held_at_start = set()
        for agv in agvs:
            lookahead = braking_distance(agv) if acquire_lookahead is None else acquire_lookahead
            blocks = path_blocks(agv, group_acquisition, gradual_release)
            initial, acquisitions, releases = route_events(blocks, lookahead, agv.coord.total, gradual_release)
            plans.append((agv.id, blocks, initial, acquisitions, releases))
            held_at_start |= initial

        net = PetriNet("MMRS")
        for res_id in sorted({r for _, blocks, *_ in plans for block in blocks for r in block.resources}):
            net.add_place(res_id, tokens=0 if res_id in held_at_start else 1, capacity=1, kind="resource")
        routes = {plan[0]: cls._add_route(net, *plan) for plan in plans}
        return cls(net, routes)

    @staticmethod
    def _add_route(net, robot_id, blocks, initial, acquisitions, releases) -> RobotRoute:
        # A release passed before a request precedes the acquisition, a release at or behind the
        # entry of a block follows it, as a robot standing at the entry is still in the zone ending
        # there; in between the robot can meet them in either order
        released_before = [sum(rel.s <= acq.s and rel.s < acq.ref_s - POSITION_EPS for rel in releases)
                           for acq in acquisitions]
        acquired_before = [sum(acq.ref_s <= rel.s + POSITION_EPS for acq in acquisitions) for rel in releases]
        counts = [(a, b) for a in range(len(acquisitions) + 1) for b in range(len(releases) + 1)
                  if (a == 0 or b >= released_before[a - 1]) and (b == 0 or a >= acquired_before[b - 1])]
        places = {(a, b): f"agv{robot_id}_a{a}r{b}" for a, b in counts}

        stages = {}
        for index, (a, b) in enumerate(counts):
            held = Counter(initial)
            for event in acquisitions[:a]:
                held.update(event.resources)
            for event in releases[:b]:
                held.subtract(event.resources)
            place = places[(a, b)]
            stages[(a, b)] = Stage(robot_id, index, place, a, b, frozenset(r for r, n in held.items() if n > 0),
                                   acquire=f"{place}_acq" if (a + 1, b) in places else None,
                                   release=f"{place}_rel" if (a, b + 1) in places else None)
            net.add_place(place, tokens=1 if index == 0 else 0, capacity=1, kind="stage", robot=robot_id,
                          acquired=a, released=b, resources=stages[(a, b)].resources)

        targets = {}
        for (a, b), stage in stages.items():
            if stage.acquire is not None:
                event, target = acquisitions[a], stages[(a + 1, b)]
                net.add_transition(stage.acquire, [stage.place, *sorted(event.resources)], [target.place],
                                   robot=robot_id, kind=ACQUIRE, s=event.s, entry_s=event.ref_s,
                                   resources=frozenset(event.resources))
                targets[stage.acquire] = target
            if stage.release is not None:
                event, target = releases[b], stages[(a, b + 1)]
                net.add_transition(stage.release, [stage.place], [target.place, *sorted(event.resources)],
                                   robot=robot_id, kind=RELEASE, s=event.s, exit_s=event.ref_s,
                                   resources=frozenset(event.resources))
                targets[stage.release] = target

        suffix_need = [frozenset()]
        for event in reversed(acquisitions):
            suffix_need.insert(0, suffix_need[0] | event.resources)
        return RobotRoute(robot_id, blocks, acquisitions, releases, list(stages.values()), targets, suffix_need)

    @property
    def resources(self) -> list[str]:
        return [name for name, place in self.net.places.items() if place.data.get("kind") == "resource"]

    @property
    def final_marking(self) -> Marking:
        """Every robot at the end of its path; resources it parks on stay taken."""
        return self.marking_of({robot_id: route.final_stage for robot_id, route in self.routes.items()})

    def marking_of(self, stages: dict[int, Stage]) -> Marking:
        """Marking with every robot in the given stage and every resource it does not hold free."""
        tokens = {stage.place: 1 for stage in stages.values()}
        held = set().union(*(stage.resources for stage in stages.values()))
        tokens.update({res_id: 1 for res_id in self.resources if res_id not in held})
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
        """Stage reached once every event positioned at or before s has happened."""
        return self.routes[robot_id].stage_at(s)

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

    def sequential_order(self, marking: Marking | None = None) -> list[int] | None:
        """Banker's check: order in which the robots can drive to their ends one at a time.

        Every robot first passes the releases ahead of its next acquisition, which need no resources.
        A robot can finish when no other robot holds what it still has to acquire. A finished
        robot holds nothing, so the greedy choice finds an order whenever one exists. None if
        there is no order; an order proves that the final marking is reachable.
        """
        m = self.net.marking if marking is None else marking
        current = {robot_id: route.release_closure(self.stage(robot_id, m))[1] for robot_id, route in self.routes.items()}
        held = {robot_id: stage.resources for robot_id, stage in current.items()}
        remaining = list(self.routes)
        order = []
        # Stays empty unless a path breaks the private start/end rule
        parked = set()
        while remaining:
            for robot_id in remaining:
                others = parked.union(*(held[o] for o in remaining if o != robot_id))
                if self.routes[robot_id].suffix_need[current[robot_id].acquired].isdisjoint(others):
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
            releases, start[robot_id] = route.release_closure(self.stage(robot_id, m))
            sequence.extend(releases)
        for robot_id in order:
            sequence.extend(self.routes[robot_id].path(start[robot_id]))
        return sequence

    def find_completion(self, marking: Marking | None = None, max_states: int = 50_000) -> list[str] | None:
        """Shortest firing sequence to the final marking, None if it is unreachable.

        Exact search over the reachable markings; at most two transitions leave the stage of
        each robot, and the marking is identified by the robots' stage indices.
        """
        start = self.net.marking if marking is None else marking
        robots = list(self.routes)
        final_key = tuple(self.routes[r].final_stage.index for r in robots)
        start_key = tuple(self.stage_index(r, start) for r in robots)
        parents = {start_key: None}
        queue = deque([(start_key, start)])
        while queue:
            key, m = queue.popleft()
            if key == final_key:
                sequence = []
                while parents[key] is not None:
                    key, name = parents[key]
                    sequence.append(name)
                return sequence[::-1]
            for i, robot_id in enumerate(robots):
                route = self.routes[robot_id]
                stage = route.stages[key[i]]
                for name in (stage.release, stage.acquire):
                    if name is None or not self.net.is_enabled(name, m):
                        continue
                    successor = key[:i] + (route.targets[name].index,) + key[i + 1:]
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
