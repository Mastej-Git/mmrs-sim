from control.AGV import AGV
from control.PathGenerator import PathGenerator
from control import Bezier
from control.CollisionSectorDetector import CollisionSectorDetector, Sector
from control.RandomMarkedStatesGenerator import RandomMarkedStatesGenerator
from control.MMRSNet import FeasibilityReport, MMRSNet
from control.NetSupervisor import NetSupervisor
from control.RouteBypass import RouteBypass
from control.TubeMonitor import TubeMonitor
import numpy as np

from enum import Enum
from itertools import combinations


class ControlMethod(Enum):
    """Collision/deadlock handling strategies, selectable from the UI radio box.

    The integer values match the radio-button ids in ControlPanel.
    """
    DEFAULT = 0          # Petri net supervisor, no path reconfiguration
    DYNAMIC = 1          # Petri net supervisor + bypasses inserted into the net at run time
    NO_COLLISION = 2     # no coordination; robots drive their paths freely (lower time bound)


class StageTransitionControl:

    def __init__(self):
        self.agvs = []
        self.ran_marked_states_gen = RandomMarkedStatesGenerator()

        self.path_creator = PathGenerator()
        self.col_det_alg = CollisionSectorDetector()

        self.control_method: ControlMethod = ControlMethod.DEFAULT

        # Physical-collision tracking: count distinct collision events (a pair
        # is counted once when its bodies start overlapping, not every frame).
        self.collision_count: int = 0
        self._colliding_pairs: set = set()
        self._collisions_by_pair: dict = {}
        self._summary_printed: bool = False

        # Dynamic reconfiguration tracking: bypasses committed during the run.
        self.dynamic_reconfig_count: int = 0

        self.sim_time: float = 0.0
        self.finish_times: dict[int, float] = {}

        self.mmrs_net: MMRSNet | None = None
        self.feasibility: FeasibilityReport | None = None
        self.net_supervisor: NetSupervisor | None = None
        # Curve labels used in resource ids, kept by a curve when the path around it changes
        self.curve_labels: dict[int, list[str]] = {}
        # Conflict zones per robot pair (in robot order) and curve label pair
        self._conflicts: dict[tuple[int, int], dict[tuple[str, str], list[tuple]]] = {}
        self.bypass = RouteBypass(self)
        self.tube_monitor = TubeMonitor(self)
        # Paths, layouts and net before any bypass, restored on reset
        self._initial_layout = None
        # Release each resource of a merged block once its original sector is passed,
        # not at the block exit; read when the net is built
        self.gradual_release: bool = True
        # Enter each group of touching original sectors on its own, not the whole merged
        # block that also spans short gaps and curve joints; read when the net is built
        self.group_acquisition: bool = True
        # Cut the clusters two robots drive the same way into cells entered one after another,
        # so that a robot follows another one through a shared stretch; read when the sectors are detected
        self.convoy: bool = True
        self.convoy_cell: float = 0.24

    def set_control_method(self, method: ControlMethod) -> None:
        self.control_method = method

    def prepare_simulation(self) -> None:
        """Build the sector layout and the MMRS net for the currently selected control method.

        Called from the load flow after paths are created. Without coordination
        (NO_COLLISION) the robots get no sectors and no net.
        """
        self.mmrs_net = None
        self.feasibility = None
        self.net_supervisor = None
        self._initial_layout = None
        if self.control_method == ControlMethod.NO_COLLISION:
            for agv in self.agvs:
                agv.path_sectors = {}
            return

        self.detec_col_sectors()
        self.merge_agv_sectors()
        self.merge_agv_sectors1()
        self.global_merge()
        self.build_mmrs_net()

    def build_mmrs_net(self) -> None:
        self.mmrs_net = MMRSNet.from_agvs(self.agvs, gradual_release=self.gradual_release,
                                          group_acquisition=self.group_acquisition)
        self.feasibility = self.mmrs_net.check_feasibility()
        if not self.feasibility.feasible:
            print(f"[MMRS net] {self.feasibility.verdict}: {self.feasibility.reason}")
        # Invalid scenarios are not simulated by the net supervisor
        if self.feasibility.verdict != "invalid":
            self.net_supervisor = NetSupervisor(self.mmrs_net, self.agvs)
        self._initial_layout = (
            {agv.id: (agv.path, agv.coord, agv.path_sectors)
             for agv in self.agvs},
            {robot_id: list(labels) for robot_id, labels in self.curve_labels.items()},
            self.mmrs_net, self.net_supervisor)
        self.bypass.reset()

    def _restore_initial_layout(self) -> None:
        if self._initial_layout is None:
            return
        layouts, labels, self.mmrs_net, self.net_supervisor = self._initial_layout
        for agv in self.agvs:
            agv.path, agv.coord, agv.path_sectors = layouts[agv.id]
        self.curve_labels = {robot_id: list(robot_labels) for robot_id, robot_labels in labels.items()}

    def create_paths(self) -> None:
        for agv in self.agvs:
            if agv.path == []:
                path = self.path_creator.create_path(agv.marked_states.copy(), agv.orientation, agv.radius)
                # print(path)
                agv.path = path

    def detec_col_sectors(self):
        self.curve_labels = {agv.id: [str(i) for i in range(len(agv.path))] for agv in self.agvs}
        self._conflicts = {}
        for agv in self.agvs:
            agv.path_sectors = {}

        for agv1, agv2 in combinations(self.agvs, 2):
            for i in range(len(agv1.path)):
                for j in range(len(agv2.path)):
                    label1, label2 = self.curve_labels[agv1.id][i], self.curve_labels[agv2.id][j]
                    zones = self._curve_conflicts(agv1, label1, agv1.path[i], agv2, label2, agv2.path[j])
                    for k, cell, (tl, tu, vl, vu) in zones:
                        rid = self.col_det_alg.get_resource_key(agv1.id, label1, agv2.id, label2, k, cell)
                        agv1.add_sector_to_curve(i, Sector((tl, i), (tu, i), [rid]))
                        agv2.add_sector_to_curve(j, Sector((vl, j), (vu, j), [rid]))

    def _curve_conflicts(self, agv1, label1, verts1, agv2, label2, verts2) -> list[tuple]:
        """Conflict zones (cluster, cell, box) of two labelled curves, agv1 before agv2 in the robot
        list; computed once."""
        pair = self._conflicts.setdefault((agv1.id, agv2.id), {})
        if (label1, label2) not in pair:
            pair[(label1, label2)] = self.col_det_alg.curve_pair_zones(
                verts1, verts2, agv1.safety_radius + agv2.safety_radius, self.convoy_cell if self.convoy else None)
        return pair[(label1, label2)]

    def raw_sectors(self, agv, labels: dict[int, list[str]], paths: dict[int, list] | None = None) -> tuple[dict, set]:
        """Unmerged collision sectors of a robot path against the paths of all other robots,
        and the robots it conflicts with.

        labels and paths override the current curves of some robots, e.g. of a planned
        bypass; conflicts of curves met before are not computed again.
        """
        paths = paths or {}
        order = {other.id: n for n, other in enumerate(self.agvs)}
        mine = labels[agv.id]
        sectors, partners = {}, set()
        for other in self.agvs:
            if other.id == agv.id:
                continue
            theirs = labels[other.id]
            first = order[agv.id] < order[other.id]
            own_path, other_path = paths.get(agv.id, agv.path), paths.get(other.id, other.path)
            for i, label in enumerate(mine):
                for j, other_label in enumerate(theirs):
                    if first:
                        zones = self._curve_conflicts(agv, label, own_path[i], other, other_label, other_path[j])
                    else:
                        zones = self._curve_conflicts(other, other_label, other_path[j], agv, label, own_path[i])
                    for k, cell, box in zones:
                        lo, hi = box[:2] if first else box[2:]
                        rid = self.col_det_alg.get_resource_key(agv.id, label, other.id, other_label, k, cell)
                        sectors.setdefault(i, []).append(Sector((lo, i), (hi, i), [rid]))
                        partners.add(other.id)
        return sectors, partners

    def layout_sectors(self, agv) -> None:
        """Turn the raw collision sectors in agv.path_sectors into the merged layout."""
        self._merge_agv_sectors(agv)
        self._merge_agv_sectors1(agv)
        self._global_merge(agv)

    def get_agvs_number(self) -> int:
        return len(self.agvs)
    
    def load_agvs(self, loaded_agvs: dict[str, AGV]) -> None:
        for agv in loaded_agvs.values():
            self.agvs.append(agv)

    def trigger_path_creation(self) -> None:
        self.create_paths()
        for agv in self.agvs:
            agv.init_path_lengths()

    def merge_agv_sectors(self):
        for agv in self.agvs:
            self._merge_agv_sectors(agv)

    def _merge_agv_sectors(self, agv):
        for curve_idx in agv.path_sectors:
            raw_sectors = agv.path_sectors[curve_idx]
            merged = self.col_det_alg.merge_sectors(raw_sectors)
            agv.path_sectors[curve_idx] = merged

    def merge_agv_sectors1(self):
        for agv in self.agvs:
            self._merge_agv_sectors1(agv)

    def _merge_agv_sectors1(self, agv):
        for curve_idx in agv.path_sectors:
            raw_sectors = agv.path_sectors[curve_idx]
            arc = agv.coord.arcs[curve_idx]
            merged = self.col_det_alg.merge_sectors(raw_sectors, 2 * agv.safety_radius,
                                                    lambda t_u, t_l, arc=arc: arc.s(t_l) - arc.s(t_u))
            agv.path_sectors[curve_idx] = merged

    def global_merge(self):
        for agv in self.agvs:
            self._global_merge(agv)

    def _global_merge(self, agv):
        n = len(agv.path)
        mutations = []

        # Paths are open: the last curve is not joined back to the first one
        for i in range(n - 1):
            next_i = i + 1
            if i not in agv.path_sectors or next_i not in agv.path_sectors:
                continue

            curr_s = max(agv.path_sectors[i], key=lambda x: x.t_u[0]) if agv.path_sectors[i] else None
            next_s = min(agv.path_sectors[next_i], key=lambda x: x.t_l[0]) if agv.path_sectors[next_i] else None

            if curr_s and next_s:
                pt_curr = Bezier.point(agv.path[i], curr_s.t_u[0])
                pt_next = Bezier.point(agv.path[next_i], next_s.t_l[0])
                dist = np.linalg.norm(pt_curr - pt_next)
                if set(curr_s.resource_ids) & set(next_s.resource_ids) or \
                        dist < 2 * agv.safety_radius:
                    mutations.append((curr_s, next_s))

        if not mutations:
            return

        sector_map = {}
        adj = {}
        for curr_s, next_s in mutations:
            for s in (curr_s, next_s):
                sector_map[id(s)] = s
                adj.setdefault(id(s), [])
            adj[id(curr_s)].append(id(next_s))
            adj[id(next_s)].append(id(curr_s))

        visited = set()
        for start_id in list(sector_map.keys()):
            if start_id in visited:
                continue
            component = []
            queue = [start_id]
            while queue:
                sid = queue.pop(0)
                if sid in visited:
                    continue
                visited.add(sid)
                component.append(sid)
                for neighbor in adj.get(sid, []):
                    if neighbor not in visited:
                        queue.append(neighbor)
            union_res = list({r for sid in component for r in sector_map[sid].resource_ids})
            for sid in component:
                sector_map[sid].resource_ids = union_res

        extended_right = set()
        extended_left = set()
        for curr_s, next_s in mutations:
            if id(curr_s) not in extended_right:
                curr_s.t_u = (1.0, curr_s.t_u[1])
                extended_right.add(id(curr_s))
            if id(next_s) not in extended_left:
                next_s.t_l = (0.0, next_s.t_l[1])
                extended_left.add(id(next_s))


    def reset_all(self) -> None:
        self._restore_initial_layout()
        for agv in self.agvs:
            agv.reset()
        if self.net_supervisor is not None:
            self.net_supervisor.reset()
        self.bypass.reset()
        self.tube_monitor.reset()

        self.collision_count = 0
        self._colliding_pairs = set()
        self._collisions_by_pair = {}
        self._summary_printed = False
        self.dynamic_reconfig_count = 0
        self.sim_time = 0.0
        self.finish_times = {}

    def reset_supervisor(self) -> None:
        self.agvs = []
        self.mmrs_net = None
        self.feasibility = None
        self.net_supervisor = None
        self._initial_layout = None
        self.bypass.reset()
        self.tube_monitor.reset()
        self.collision_count = 0
        self._colliding_pairs = set()
        self._collisions_by_pair = {}
        self._summary_printed = False
        self.dynamic_reconfig_count = 0
        self.sim_time = 0.0
        self.finish_times = {}
            
    def _check_physical_collisions(self) -> None:
        """Count distinct physical collisions (real body overlap, radius based).

        A pair is counted once, on the frame its circles begin to overlap; the
        pair must separate before it can be counted again. A pair of two already
        finished (parked) robots is ignored. Counts are summarised at the end of
        the run via print_collision_summary().
        """
        for agv_a, agv_b in combinations(self.agvs, 2):
            if agv_a.state.status == "finished" and agv_b.state.status == "finished":
                continue

            dist = np.linalg.norm(agv_a.get_render_pos() - agv_b.get_render_pos())
            overlapping = dist < (agv_a.radius + agv_b.radius)

            key = tuple(sorted((agv_a.id, agv_b.id)))
            if overlapping and key not in self._colliding_pairs:
                self._colliding_pairs.add(key)
                self.collision_count += 1
                self._collisions_by_pair[key] = self._collisions_by_pair.get(key, 0) + 1
            elif not overlapping and key in self._colliding_pairs:
                self._colliding_pairs.discard(key)

    def all_finished(self) -> bool:
        """True when every robot has reached the end of its path."""
        return bool(self.agvs) and all(
            agv.state.status == "finished" for agv in self.agvs
        )

    def print_collision_summary(self) -> None:
        """Print the run's collision and dynamic reconfiguration totals (once)."""
        if self._summary_printed:
            return
        self._summary_printed = True

        print("=" * 48)
        print("Simulation ended")
        print(f"  dynamic reconfigurations: {self.dynamic_reconfig_count}")
        print(f"  collisions detected:      {self.collision_count}")
        if self.collision_count:
            for (a, b), n in sorted(self._collisions_by_pair.items()):
                times = "time" if n == 1 else "times"
                print(f"      {a} <-> {b}: {n} {times}")
        print("=" * 48)

    def step_all(self, dt):
        if self.control_method != ControlMethod.NO_COLLISION:
            # Invalid scenarios have no supervisor and are not simulated
            if self.net_supervisor is None:
                return
            self.net_supervisor.update()
            if self.control_method == ControlMethod.DYNAMIC and self.bypass.update():
                self.net_supervisor.update()
            self.tube_monitor.update()
        self.sim_time += dt
        for agv in self.agvs:
            agv.step(dt)
            if agv.state.status == "finished":
                self.finish_times.setdefault(agv.id, self.sim_time)
        self._check_physical_collisions()
