import copy
import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from control.MMRSNet import POSITION_EPS, MMRSNet, Stage
from control.NetSupervisor import NetSupervisor

# A split this close to a curve end keeps the whole curve
SPLIT_EPS = 1e-6
ACCEPTED = "accepted"


def _point(p) -> tuple:
    return tuple(float(x) for x in p)


def quadratic_point(verts, t: float) -> np.ndarray:
    p0, p1, p2 = (np.asarray(v, dtype=float) for v in verts)
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def quadratic_tangent(verts, t: float) -> np.ndarray:
    p0, p1, p2 = (np.asarray(v, dtype=float) for v in verts)
    d = 2 * ((1 - t) * (p1 - p0) + t * (p2 - p1))
    norm = np.linalg.norm(d)
    return d / norm if norm > 1e-12 else (p2 - p0) / max(np.linalg.norm(p2 - p0), 1e-12)


def split_quadratic(verts, t: float) -> tuple[list, list]:
    """De Casteljau split of a quadratic Bezier curve at t."""
    p0, p1, p2 = (np.asarray(v, dtype=float) for v in verts)
    a, b = p0 + t * (p1 - p0), p1 + t * (p2 - p1)
    m = a + t * (b - a)
    return [_point(p0), _point(a), _point(m)], [_point(m), _point(b), _point(p2)]


def quadratic_bspline(points) -> list[list]:
    """Quadratic Bezier pieces of the open quadratic B-spline of a control polygon (at least 3 points).

    The chain starts at the first and ends at the last point, tangent to the first and the
    last edge, and its tangent is continuous at the joints, the midpoints of the inner edges.
    """
    points = [np.asarray(p, dtype=float) for p in points]
    last = len(points) - 3
    pieces = []
    for i in range(last + 1):
        start = points[0] if i == 0 else (points[i] + points[i + 1]) / 2
        end = points[-1] if i == last else (points[i + 1] + points[i + 2]) / 2
        pieces.append([_point(start), _point(points[i + 1]), _point(end)])
    return pieces


def path_frame(path, coord, s: float) -> tuple[np.ndarray, np.ndarray]:
    """Point and unit tangent of a path at the coordinate s."""
    curve_idx, t = coord.locate(s)
    return quadratic_point(path[curve_idx], t), quadratic_tangent(path[curve_idx], t)


def bypass_polygon(path, coord, s0: float, s_l: float, s_u: float, offset: float, side: int,
                   max_turn: float, max_points: int) -> tuple[list | None, float]:
    """Control polygon of a detour that leaves the path at s0, passes the zone [s_l, s_u]
    offset to one side (+1 left, -1 right) and rejoins the path, and the s where it rejoins.

    The detour leaves and rejoins the path along its tangent. None if the polygon turns
    by more than max_turn at a vertex.
    """
    ramp_in = s_l - s0
    s1 = min(s_u + max(ramp_in, 1.5 * offset), coord.total)
    ramp_out = s1 - s_u
    start, start_tangent = path_frame(path, coord, s0)
    end, end_tangent = path_frame(path, coord, s1)

    n = int(np.clip(math.ceil((s_u - s_l) / offset) + 1, 2, max_points))
    shifted = []
    for sigma in np.linspace(s_l, s_u, n):
        point, tangent = path_frame(path, coord, sigma)
        shifted.append(point + side * offset * np.array([-tangent[1], tangent[0]]))

    polygon = []
    for point in [start, start + ramp_in / 3 * start_tangent, *shifted, end - ramp_out / 3 * end_tangent, end]:
        if not polygon or np.linalg.norm(point - polygon[-1]) > SPLIT_EPS:
            polygon.append(point)
    if len(polygon) < 3:
        return None, s1
    for a, b, c in zip(polygon, polygon[1:], polygon[2:]):
        u, v = b - a, c - b
        if np.dot(u, v) < math.cos(max_turn) * np.linalg.norm(u) * np.linalg.norm(v):
            return None, s1
    return polygon, s1


def replace_fragment(path, labels, smooth_joints, coord, s0: float, s1: float, curves,
                     new_label) -> tuple[list, list, set, int]:
    """Path with its stretch [s0, s1] replaced by curves, the labels of its curves, its smooth
    joints and the index of the first replacing curve. Split curves get new labels; the
    joints made by the split and between the replacing curves are smooth."""
    k, t0 = coord.locate(s0)
    j, t1 = coord.locate(s1)
    old = [(curve, label, i in smooth_joints) for i, (curve, label) in enumerate(zip(path, labels))]
    head = old[:k]
    if t0 >= 1 - SPLIT_EPS:
        head.append(old[k])
    elif t0 > SPLIT_EPS:
        head.append((split_quadratic(path[k], t0)[0], new_label(), True))
    if t1 <= SPLIT_EPS:
        tail, rejoin_smooth = old[j:], j > 0 and old[j - 1][2]
    elif t1 < 1 - SPLIT_EPS:
        tail, rejoin_smooth = [(split_quadratic(path[j], t1)[1], new_label(), old[j][2]), *old[j + 1:]], True
    else:
        tail, rejoin_smooth = old[j + 1:], old[j][2]
    middle = [(curve, new_label(), True) for curve in curves]
    middle[-1] = (middle[-1][0], middle[-1][1], rejoin_smooth)
    new = head + middle + tail
    return ([curve for curve, _, _ in new], [label for _, label, _ in new],
            {i for i, (_, _, smooth) in enumerate(new) if smooth}, len(head))


@dataclass
class Reconfiguration:
    """Candidate net and layout with a bypass of one robot, and the stages the robots take in it."""
    robot_id: int
    curves: list
    labels: list
    first: int
    robots: dict
    mmrs: MMRSNet
    stages: dict[int, Stage]


class RouteBypass:
    """Dynamic reconfiguration: a detour inserted into the MMRS net as one transaction.

    When a request of a robot holding nothing is refused before the robot reaches the
    blocked zone, a detour around the zone may replace the stretch of its path up to a
    point past the zone. It is tried only if the robot would otherwise wait at the zone
    longer than the detour takes in addition. The detour's conflicts are detected, the
    sector layouts of the robots it concerns and the net are rebuilt, and every robot is
    mapped to a stage of the new net by its position: it holds the zones it is inside and
    keeps the permission it had.
    The new net is committed only if no resource is needed by two robots, no permission is
    revoked, the marking is safe (banker's check) and the robot can go on along the detour
    with free resources; otherwise it is discarded and nothing changes.
    """

    # Detour offsets as multiples of the largest conflict distance of the robot, tried in order
    OFFSETS = (1.0, 2.0)
    SIDES = (1, -1)
    MAX_TURN = math.radians(75)
    MAX_OFFSET_POINTS = 24

    def __init__(self, sup):
        self.sup = sup
        # Labels are never reused, so conflicts computed for one curve stay valid
        self._labels = 0
        self.reset()

    def reset(self) -> None:
        self.stats = Counter()
        # Committed detour curves per robot, for drawing
        self.curves: dict[int, list] = {}
        self._attempted = set()
        self._route_version = Counter()

    def _new_label(self) -> str:
        self._labels += 1
        return f"b{self._labels}"

    def update(self) -> bool:
        """Try a bypass for every robot with a refused request; True if the net was replaced."""
        changed = False
        for robot_id in list(self.sup.net_supervisor.requests):
            changed |= self.try_bypass(robot_id)
        return changed

    def try_bypass(self, robot_id: int) -> bool:
        supervisor = self.sup.net_supervisor
        if robot_id not in supervisor.requests:
            return False
        agv = supervisor.agvs[robot_id]
        stage = supervisor.stages[robot_id]
        route = supervisor.mmrs.routes[robot_id]
        event = route.acquisitions[stage.acquired]
        s0 = agv.get_s()
        if stage.resources or event.ref_s - s0 < agv.radius:
            return False
        zone_end = max((block.s_u for block in route.blocks if abs(block.s_l - event.ref_s) <= POSITION_EPS),
                       default=None)
        key = (robot_id, self._route_version[robot_id], stage.acquired)
        if zone_end is None or key in self._attempted:
            return False
        self._attempted.add(key)
        delay = self.expected_delay(robot_id, event.resources, event.ref_s)
        if delay <= 0.0:
            self.stats["short_wait"] += 1
            return False
        self.stats["attempts"] += 1

        reach = agv.safety_radius + max(other.safety_radius for other in self.sup.agvs)
        for factor in self.OFFSETS:
            for side in self.SIDES:
                verdict, reconfiguration = self.evaluate(agv, s0, event.ref_s, zone_end, factor * reach, side,
                                                         delay)
                self.stats[verdict] += 1
                if reconfiguration is not None:
                    self.commit(reconfiguration)
                    return True
        return False

    def expected_delay(self, robot_id: int, resources: set, entry_s: float) -> float:
        """Lower bound of how long the robot would wait at the entry of a zone: the time the
        robots holding its resources need at full speed to pass the releases, less the time
        it needs to reach the entry. Infinite if no robot holds them (a safety denial)."""
        supervisor = self.sup.net_supervisor
        free_at = None
        for other_id, stage in supervisor.stages.items():
            needed = stage.resources & resources
            if other_id == robot_id or not needed:
                continue
            other = supervisor.agvs[other_id]
            releases = supervisor.mmrs.routes[other_id].releases[stage.released:]
            exit_s = max(next((event.s for event in releases if res_id in event.resources), math.inf)
                         for res_id in needed)
            free_at = max(free_at or 0.0, (exit_s - other.get_s()) / other.state.max_v)
        if free_at is None:
            return math.inf
        agv = supervisor.agvs[robot_id]
        return free_at - (entry_s - agv.get_s()) / agv.state.max_v

    def evaluate(self, agv, s0: float, s_l: float, s_u: float, offset: float, side: int,
                 max_extra_time: float = math.inf) -> tuple[str, Reconfiguration | None]:
        """Build the candidate net for a detour of agv around [s_l, s_u] and check it; the
        current layout and net are not changed."""
        sup = self.sup
        robot_id = agv.id
        polygon, s1 = bypass_polygon(agv.path, agv.coord, s0, s_l, s_u, offset, side,
                                     self.MAX_TURN, self.MAX_OFFSET_POINTS)
        if polygon is None:
            return "rejected_geometry", None
        curves = quadratic_bspline(polygon)
        extra = sum(agv.calculate_bezier_length(curve) for curve in curves) - (s1 - s0)
        if extra / agv.state.max_v >= max_extra_time:
            return "rejected_cost", None
        path, labels, smooth_joints, first = replace_fragment(agv.path, sup.curve_labels[robot_id],
                                                              agv.smooth_joints, agv.coord, s0, s1,
                                                              curves, self._new_label)

        robot = copy.copy(agv)
        robot.path, robot.smooth_joints = path, smooth_joints
        robot.init_path_lengths()
        all_labels = {**sup.curve_labels, robot_id: labels}
        paths = {robot_id: path}
        robot.path_sectors, partners = sup.raw_sectors(robot, all_labels, paths)
        partners |= sup.raw_sectors(agv, sup.curve_labels)[1]
        robots = {robot_id: robot}
        for other in sup.agvs:
            if other.id in partners:
                robots[other.id] = copy.copy(other)
                robots[other.id].path_sectors = sup.raw_sectors(other, all_labels, paths)[0]
        for candidate in robots.values():
            sup.layout_sectors(candidate)
        mmrs = MMRSNet.from_agvs([robots.get(other.id, other) for other in sup.agvs],
                                 gradual_release=sup.gradual_release, group_acquisition=sup.group_acquisition)
        if mmrs.endpoint_violations():
            return "rejected_endpoint", None

        positions = {other.id: other.get_s() for other in sup.agvs}
        positions[robot_id] = robot.coord.s(first, 0.0)
        verdict, stages = self.map_stages(mmrs, robots, positions, robot_id)
        if stages is None:
            return verdict, None
        verdict = self.check(mmrs, stages, robot_id, robot.coord.s(first + len(curves) - 1, 1.0))
        if verdict != ACCEPTED:
            return verdict, None
        return ACCEPTED, Reconfiguration(robot_id, curves, labels, first, robots, mmrs, stages)

    @staticmethod
    def check(mmrs: MMRSNet, stages: dict[int, Stage], robot_id: int, end_s: float) -> str:
        """Verdict on the robots' stages in a candidate net: no resource is held twice, the
        marking is safe and the rerouted robot can go on up to end_s with free resources."""
        owners = {}
        for other_id, stage in stages.items():
            for res_id in stage.resources:
                if res_id in owners:
                    return "rejected_occupied"
                owners[res_id] = other_id
        marking = mmrs.marking_of(stages)
        if mmrs.sequential_order(marking) is None:
            return "rejected_unsafe"

        route, stage = mmrs.routes[robot_id], stages[robot_id]
        taken = set(owners) - stage.resources
        ahead = [event for event in route.acquisitions[stage.acquired:] if event.ref_s < end_s]
        if any(event.resources & taken for event in ahead):
            return "rejected_blocked"
        if ahead and (stage.acquire is None
                      or mmrs.sequential_order(mmrs.net.fire(stage.acquire, marking)) is None):
            return "rejected_blocked"
        return ACCEPTED

    def map_stages(self, mmrs: MMRSNet, robots: dict, positions: dict,
                   bypassing: int) -> tuple[str, dict | None]:
        """Stages of the robots in the candidate net. A robot whose layout is unchanged keeps
        its stage; another one holds the zones it is inside and, except the bypassing robot,
        is granted acquisitions until its permitted horizon is as far as before."""
        supervisor = self.sup.net_supervisor
        stages = {}
        for robot_id, route in mmrs.routes.items():
            if robot_id in robots:
                stage = route.occupancy_stage(positions[robot_id])
            else:
                old = supervisor.stages[robot_id]
                stage = route.stage_with(old.acquired, old.released)
            if stage is None:
                return "rejected_inconsistent", None
            stages[robot_id] = stage

        for robot_id in robots:
            if robot_id == bypassing:
                continue
            route = mmrs.routes[robot_id]
            old_horizon = supervisor.horizon(robot_id)
            while route.horizon(stages[robot_id]) < old_horizon - POSITION_EPS:
                stage = stages[robot_id]
                taken = set().union(*(other.resources for other_id, other in stages.items() if other_id != robot_id))
                if stage.acquire is None or route.acquisitions[stage.acquired].resources & taken:
                    return "rejected_revoke", None
                stages[robot_id] = route.targets[stage.acquire]
        return ACCEPTED, stages

    def commit(self, reconfiguration: Reconfiguration) -> None:
        sup = self.sup
        robot_id = reconfiguration.robot_id
        robot = reconfiguration.robots[robot_id]
        for agv in sup.agvs:
            if agv.id in reconfiguration.robots:
                agv.path_sectors = reconfiguration.robots[agv.id].path_sectors
            if agv.id == robot_id:
                agv.path, agv.path_lengths, agv.coord = robot.path, robot.path_lengths, robot.coord
                agv.smooth_joints = robot.smooth_joints
                agv.update_position(0.0, reconfiguration.first)
        sup.curve_labels[robot_id] = reconfiguration.labels

        previous = sup.net_supervisor
        sup.mmrs_net = reconfiguration.mmrs
        sup.net_supervisor = NetSupervisor(reconfiguration.mmrs, sup.agvs)
        sup.net_supervisor.take_over(previous, reconfiguration.stages, dropped=robot_id)
        self.curves.setdefault(robot_id, []).extend(reconfiguration.curves)
        self._route_version[robot_id] += 1
        sup.dynamic_reconfig_count += 1
