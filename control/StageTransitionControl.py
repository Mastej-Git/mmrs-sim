from control.AGV import AGV
from control.PathCreationAlgorithm import PathCreationAlgorithm
from control.CollisionSectorAlgorithm import CollisionSectorAlgorithm, Sector
from control.RandomMarkedStatesGenerator import RandomMarkedStatesGenerator
from control.OfflinePathReconfigurationAlg import OfflinePathReconfigurationAlg
from control.BypassPathPlanner import BypassPathPlanner
from .Resource import Resource
import copy
import numpy as np

from enum import Enum
from itertools import combinations


class ControlMethod(Enum):
    """Available collision/deadlock handling strategies, selectable from the UI."""
    METHOD_1 = 0
    METHOD_2 = 1
    METHOD_3 = 2
    METHOD_4 = 3

class RAM:

    def __init__(self):
        self.global_resources = {}
        self.private_resources = {}

    def register_collision_pair(self, res_id, agv1_id, agv2_id):
        if res_id not in self.global_resources:
            self.global_resources[res_id] = Resource(res_id, agv1_id, agv2_id)
        return res_id

    def register_private_sector(self, agv_id, curve_idx, sector: Sector):
        if agv_id not in self.private_resources:
            self.private_resources[agv_id] = {}
        if curve_idx not in self.private_resources[agv_id]:
            self.private_resources[agv_id][curve_idx] = []
        self.private_resources[agv_id][curve_idx].append(sector)
    
class StageTransitionControl:

    def __init__(self):
        self.agvs = []
        self.col_sectors = []
        self.ram = RAM()
        self.ran_marked_states_gen = RandomMarkedStatesGenerator()

        self.path_creator = PathCreationAlgorithm()
        self.col_det_alg = CollisionSectorAlgorithm()
        self.off_path_rec = OfflinePathReconfigurationAlg()

        self._bypass_planner = BypassPathPlanner()
        self._current_dt: float = 0.05

        self.control_method: ControlMethod = ControlMethod.METHOD_1

    def set_control_method(self, method: ControlMethod) -> None:
        self.control_method = method

    def create_paths(self) -> None:
        for agv in self.agvs:
            if agv.path == []:
                path = self.path_creator.create_path(agv.marked_states.copy(), agv.orientation, agv.radius)
                # print(path)
                agv.path = path

    def detec_col_sectors(self):
        self.ram = RAM()
        for agv in self.agvs:
            agv.path_sectors = {}

        for agv1, agv2 in combinations(self.agvs, 2):
            for i in range(len(agv1.path)):
                for j in range(len(agv2.path)):
                    curveA = agv1.path[i]
                    curveB = agv2.path[j]

                    s1_list, s2_list = self.col_det_alg.process_curve_pair_multi(
                        agv1.id, i, curveA, agv2.id, j, curveB,
                        agv2.radius, agv1.radius, emergency_factor=1.1
                    )

                    for s1, s2 in zip(s1_list, s2_list):
                        for rid in s1.resource_ids:
                            self.ram.register_collision_pair(rid, agv1.id, agv2.id)
                        agv1.add_sector_to_curve(i, s1)
                        agv2.add_sector_to_curve(j, s2)
                        # print(s1)
                        # print(s2)

    def process_agv_step(self, agv):

        if agv.bypass_reconnect:
            self._handle_bypass_reconnect(agv)

        if agv.bypass_active:
            self._update_bypass(agv)
            return

        if agv.state.current_t >= 1.0 - 1e-9 and agv.state.status != "finished":
            next_curve_idx = agv.state.current_curve_idx + 1
            if next_curve_idx < len(agv.path):
                boundary_resources = [
                    r
                    for sector in agv.path_sectors.get(next_curve_idx, [])
                    if not sector.is_private and sector.t_l[0] <= 1e-9
                    for r in sector.resource_ids
                    if r not in agv.state.PH
                ]
                if boundary_resources:
                    self._request_resources(agv, boundary_resources)
                    return

        current_sectors = agv.get_current_curve_sectors()

        # print(f"AGV{agv.id}: t={agv.state.current_t:.2f}, curve={agv.state.current_curve_idx}, "
        #     f"status={agv.state.status}, R={agv.state.R}, PH={agv.state.PH}")

        if agv.state.is_inside_owned_sector(current_sectors):
            agv.state.status = "running"
            self._check_release(agv, current_sectors)

        is_inside, sector = agv.state.is_inside_any_sector(current_sectors)
        if is_inside and not all(r in agv.state.PH for r in sector.resource_ids):
            agv.state.status = "iddling"
            self._request_resources(agv, sector.resource_ids)
            return

        event, data = agv.state.check_for_events(current_sectors, agv.path_sectors, len(agv.path))

        if event == "EVENT_RELEASE":
            self._release_resources(agv, data)
            agv.state.status = "running"

        elif event == "EVENT_GET_ACCESS":
            self._request_resources(agv, data)

        elif event == "EVENT_BRAKE":
            agv.state.status = "iddling"

        elif event is None:
            if not agv.state.R or all(r in agv.state.PH for r in agv.state.R):
                agv.state.status = "running"

        if agv.state.status == "iddling" and agv.state.R:
            self._try_acquire_resources(agv)

        if agv.state.status == "iddling" and agv.state.R:
            self._try_activate_bypass(agv)

    def _request_resources(self, agv, resource_ids):
        for res_id in resource_ids:
            if res_id not in agv.state.R and res_id in self.ram.global_resources:
                self.ram.global_resources[res_id].get_access(agv.id)
                agv.state.R.add(res_id)

        self._try_acquire_resources(agv)

    def _try_acquire_resources(self, agv):
        pending = [r for r in agv.state.R if r not in agv.state.PH]

        if not pending:
            agv.state.status = "running"
            return

        can_go_collision = self.check_collision_safety(agv.id, pending)
        can_go_deadlock = self.is_state_safe(agv.id, pending, [])

        if can_go_collision and can_go_deadlock:
            agv.state.PH.update(pending)
            agv.state.status = "running"
        else:
            agv.state.status = "iddling"

    def _release_resources(self, agv, resource_ids):
        for res_id in resource_ids:
            if res_id in agv.state.PH and res_id in self.ram.global_resources:
                self.ram.global_resources[res_id].release(agv.id)
                agv.state.PH.discard(res_id)
                agv.state.R.discard(res_id)

    def _check_release(self, agv, current_sectors):
        event, data = agv.state.check_for_events(current_sectors, agv.path_sectors, len(agv.path))
        if event == "EVENT_RELEASE":
            self._release_resources(agv, data)

    def _bezier_tangent(self, verts, t: float) -> np.ndarray:
        p0, p1, p2 = map(np.array, verts)
        d = 2 * ((t - 1) * p0 + (1 - 2 * t) * p1 + t * p2)
        norm = np.linalg.norm(d)
        return d / norm if norm > 1e-9 else np.array([1.0, 0.0])

    def _find_blocking_sector(self, agv):
        curve_idx = agv.state.current_curve_idx
        for sector in sorted(agv.path_sectors.get(curve_idx, []), key=lambda s: s.t_l[0]):
            if sector.is_private:
                continue
            if any(r in agv.state.R and r not in agv.state.PH
                   for r in sector.resource_ids):
                return sector
        return None

    def _try_activate_bypass(self, agv) -> None:

        if agv.bypass_active:
            return

        sector = self._find_blocking_sector(agv)
        if sector is None:
            return

        if sector.t_u[0] > 0.9:
            return

        curve_idx = agv.state.current_curve_idx
        verts = agv.path[curve_idx]

        t_entry = agv.state.current_t
        P0 = np.array(self._bezier_point(verts, t_entry))
        T0 = self._bezier_tangent(verts, t_entry)

        t_reconnect = min(sector.t_u[0] + 0.15, 0.99)
        P3 = np.array(self._bezier_point(verts, t_reconnect))
        T3 = self._bezier_tangent(verts, t_reconnect)

        t_mid = (sector.t_l[0] + sector.t_u[0]) / 2.0
        obs_center = np.array(self._bezier_point(verts, t_mid))
        T_mid = self._bezier_tangent(verts, t_mid)
        safe_dist = agv.radius * 2.0 * 1.1 + agv.radius

        bypass_segs = self._bypass_planner.plan_two_cubics(
            P0, P3, obs_center, safe_dist, T0, T3, T_mid
        )
        len1 = self.calculate_bezier_length(bypass_segs[0])
        len2 = self.calculate_bezier_length(bypass_segs[1])
        bypass_length = len1 + len2
        bypass_split = len1 / bypass_length if bypass_length > 1e-6 else 0.5

        agv.bypass_active = True
        agv.bypass_reconnect = False
        agv.bypass_t = 0.0
        agv.bypass_curve = bypass_segs
        agv.bypass_curve_length = bypass_length
        agv.bypass_split = bypass_split
        agv.bypass_reconnect_t = t_reconnect
        agv.bypass_reconnect_ci = curve_idx

    def _update_bypass(self, agv) -> None:
        return

    def _handle_bypass_reconnect(self, agv) -> None:
        for res_id in list(agv.state.R):
            if res_id in self.ram.global_resources:
                self.ram.global_resources[res_id].release(agv.id)
        agv.state.R.clear()
        agv.state.PH.clear()

        agv.state.current_curve_idx = agv.bypass_reconnect_ci
        agv.state.current_t = agv.bypass_reconnect_t
        agv.state.status = "running"
        agv.t = agv.bypass_reconnect_t

        agv.bypass_active = False
        agv.bypass_reconnect = False
        agv.bypass_virtual_stopped = False
        agv.bypass_t = 0.0
        agv.bypass_curve = None
        agv.bypass_split = 0.5

    def _cancel_bypass(self, agv) -> None:
        agv.bypass_active = False
        agv.bypass_reconnect = False
        agv.bypass_virtual_stopped = False
        agv.bypass_t = 0.0
        agv.bypass_curve = None
        agv.bypass_split = 0.5

    def get_agvs_number(self) -> int:
        return len(self.agvs)
    
    def calculate_control_points(self, agv, sector, curve_length):
        braking_dist = (agv.state.max_v ** 2) / (2 * agv.state.max_a)
        delta_t_braking = braking_dist / curve_length
        sector.t_critical = max(0.0, sector.t_l[0] - delta_t_braking)
        sector.t_query = max(0.0, sector.t_critical - 0.1)

    def load_agvs(self, loaded_agvs: dict[str, AGV]) -> None:
        for agv in loaded_agvs.values():
            self.agvs.append(agv)

    def trigger_path_creation(self) -> None:
        self.create_paths()
        for agv in self.agvs:
            agv.init_path_lengths()

    def check_collision_safety(self, robot_id, requested_resource_ids):
        for res_id in requested_resource_ids:
            resource = self.ram.global_resources.get(res_id)
            if resource is None:
                continue
            if not resource.is_first(robot_id):
                return False
        return True
    
    def _get_agv_by_id(self, robot_id):
        for agv in self.agvs:
            if agv.id == robot_id:
                return agv
        return None

    def can_reach_private_state(self, robot_id, temp_resources_map):
        agv = self._get_agv_by_id(robot_id)
        current_sectors = agv.get_current_curve_sectors()
        
        if agv.state.in_private_sector(current_sectors):
            return True
        
        future_sectors = agv.state.get_sectors_until_next_private(agv.path_sectors, len(agv.path))
        
        for sector in future_sectors:
            for res_id in sector.resource_ids:
                if res_id not in temp_resources_map:
                    continue
                res = temp_resources_map[res_id]
                if not res.is_first(robot_id):
                    return False
        
        return True
    
    def is_state_safe(self, robot_id, res_to_access, res_to_release):
        temp_ram = copy.deepcopy(self.ram)

        for res_id in res_to_access:
            if res_id in temp_ram.global_resources:
                temp_ram.global_resources[res_id].get_access(robot_id)
        for res_id in res_to_release:
            if res_id in temp_ram.global_resources:
                temp_ram.global_resources[res_id].release(robot_id)

        remaining_robots = [agv.id for agv in self.agvs if agv.state.status != "finished"]
        max_iterations = len(remaining_robots)

        for _ in range(max_iterations):
            progress = False

            for r_id in remaining_robots[:]:
                if self.can_reach_private_state(r_id, temp_ram.global_resources):
                    for res in temp_ram.global_resources.values():
                        res.release(r_id)
                    remaining_robots.remove(r_id)
                    progress = True

            if not progress:
                break

        return len(remaining_robots) == 0
    
    def _bezier_point(self, verts, t):
        p0, p1, p2 = map(np.array, verts)
        return (1 - t)**2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2

    def calculate_bezier_length(self, verts, steps=100):
        pts_arr = [np.array(v) for v in verts]
        length = 0.0
        prev_pt = pts_arr[0]
        for i in range(1, steps + 1):
            t = i / steps
            curr_pt = self._eval_bezier(pts_arr, t)
            length += np.linalg.norm(curr_pt - prev_pt)
            prev_pt = curr_pt
        return length

    @staticmethod
    def _eval_bezier(pts, t):
        if len(pts) == 4:
            p0, p1, p2, p3 = pts
            return (1-t)**3*p0 + 3*(1-t)**2*t*p1 + 3*(1-t)*t**2*p2 + t**3*p3
        p0, p1, p2 = pts
        return (1-t)**2*p0 + 2*(1-t)*t*p1 + t**2*p2
    
    def get_all_control_points(self):
        for agv in self.agvs:
            for curve_idx, sectors in agv.path_sectors.items():
                verts = agv.path[curve_idx]
                curve_len = self.calculate_bezier_length(verts)

                for sector in sectors:
                    if not sector.is_private:
                        self.calculate_control_points(agv, sector, curve_len)

    def merge_agv_sectors(self):
        for agv in self.agvs:
            for curve_idx in agv.path_sectors:
                raw_sectors = agv.path_sectors[curve_idx]
                merged = self.col_det_alg.merge_sectors(raw_sectors)   
                agv.path_sectors[curve_idx] = merged

    def merge_agv_sectors1(self):
        for agv in self.agvs:
            for curve_idx in agv.path_sectors:
                raw_sectors = agv.path_sectors[curve_idx]
                curve_len = self.calculate_bezier_length(agv.path[curve_idx])
                gap_tolerance = (2 * agv.radius * 1.1) / curve_len if curve_len > 0 else 1e-9
                merged = self.col_det_alg.merge_sectors(raw_sectors, gap_tolerance)
                agv.path_sectors[curve_idx] = merged

    def build_private_sectors(self):
        for agv in self.agvs:
            for curve_idx in range(len(agv.path)):
                collision_sectors = sorted(
                    agv.path_sectors.get(curve_idx, []),
                    key=lambda s: s.t_l[0]
                )

                private = []
                prev_end = 0.0

                for s in collision_sectors:
                    if s.t_l[0] > prev_end + 1e-9:
                        private.append(Sector((prev_end, curve_idx), (s.t_l[0], curve_idx), []))
                    prev_end = s.t_u[0]

                if prev_end < 1.0 - 1e-9:
                    private.append(Sector((prev_end, curve_idx), (1.0, curve_idx), []))

                if not collision_sectors:
                    private = [Sector((0.0, curve_idx), (1.0, curve_idx), [])]

                for sector in private:
                    self.ram.register_private_sector(agv.id, curve_idx, sector)
                    agv.add_sector_to_curve(curve_idx, sector)

    def global_merge(self):
        for agv in self.agvs:
            n = len(agv.path)
            mutations = []

            for i in range(n):
                next_i = (i + 1) % n
                if next_i == i:
                    continue
                if i not in agv.path_sectors or next_i not in agv.path_sectors:
                    continue

                curr_s = max(agv.path_sectors[i], key=lambda x: x.t_u[0]) if agv.path_sectors[i] else None
                next_s = min(agv.path_sectors[next_i], key=lambda x: x.t_l[0]) if agv.path_sectors[next_i] else None

                if curr_s and next_s:
                    pt_curr = self._bezier_point(agv.path[i], curr_s.t_u[0])
                    pt_next = self._bezier_point(agv.path[next_i], next_s.t_l[0])
                    dist = np.linalg.norm(pt_curr - pt_next)
                    if set(curr_s.resource_ids) & set(next_s.resource_ids) or \
                            dist < (agv.radius + agv.radius) * 1.1:
                        mutations.append((curr_s, next_s))

            if not mutations:
                continue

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


    # def _split_bezier_at(self, verts, t):
    #     """Split a quadratic Bézier at parameter t using de Casteljau."""
    #     p0, p1, p2 = map(np.array, verts)
    #     m01 = p0 + t * (p1 - p0)
    #     m12 = p1 + t * (p2 - p1)
    #     mid = m01 + t * (m12 - m01)
    #     left  = [tuple(p0.tolist()), tuple(m01.tolist()), tuple(mid.tolist())]
    #     right = [tuple(mid.tolist()), tuple(m12.tolist()), tuple(p2.tolist())]
    #     return left, right

    # def _split_curve_at_points(self, verts, split_points):
    #     """Split a quadratic Bézier at multiple sorted t values in (0, 1)."""
    #     sub_curves = []
    #     remaining = verts
    #     accumulated = 0.0
    #     for t in split_points:
    #         span = 1.0 - accumulated
    #         t_local = (t - accumulated) / span if span > 1e-9 else 0.5
    #         left, right = self._split_bezier_at(remaining, t_local)
    #         sub_curves.append(left)
    #         remaining = right
    #         accumulated = t
    #     sub_curves.append(remaining)
    #     return sub_curves

    # def split_multi_sector_curves(self):
    #     """
    #     Split any curve that carries more than one distinct collision sector into
    #     sub-curves so each sub-curve has at most one. Splits at the midpoint of
    #     the private gap between consecutive sectors. Re-runs detec_col_sectors
    #     when any split occurs. Returns True if any path was modified.
    #     """
    #     modified = False
    #     for agv in self.agvs:
    #         for curve_idx in sorted(agv.path_sectors.keys(), reverse=True):
    #             collision_sectors = sorted(
    #                 [s for s in agv.path_sectors[curve_idx] if not s.is_private],
    #                 key=lambda s: s.t_l[0],
    #             )
    #             if len(collision_sectors) <= 1:
    #                 continue

    #             split_points = []
    #             for i in range(len(collision_sectors) - 1):
    #                 gap_mid = (collision_sectors[i].t_u[0] + collision_sectors[i + 1].t_l[0]) / 2.0
    #                 if 0.01 < gap_mid < 0.99:
    #                     split_points.append(gap_mid)

    #             if not split_points:
    #                 continue

    #             sub_curves = self._split_curve_at_points(agv.path[curve_idx], split_points)
    #             agv.path = agv.path[:curve_idx] + sub_curves + agv.path[curve_idx + 1:]
    #             modified = True

    #     if modified:
    #         for agv in self.agvs:
    #             agv.path_sectors = {}
    #             agv.path_lengths = []
    #             agv.init_path_lengths()
    #         self.detec_col_sectors()

    #     return modified

    def apply_offline_reconfiguration(self):
        modified = self.off_path_rec.reconfigure_paths(self.agvs, self.ram)
        if modified:
            for agv in self.agvs:
                agv.init_path_lengths()
            self.detec_col_sectors()
            self.merge_agv_sectors()
            self.merge_agv_sectors1()
            self.global_merge()
            self.build_private_sectors()
            self.get_all_control_points()

    def reset_all(self) -> None:
        for agv in self.agvs:
            agv.reset()

        for res_obj in self.ram.global_resources.values():
            res_obj.priority_list = []

    def reset_supervisor(self) -> None:
        self.agvs = []
        self.col_sectors = []
        self.ram = RAM()
            
    def _break_priority_deadlock(self):
        for agv in self.agvs:
            if agv.state.status != "iddling":
                continue
            if agv.bypass_active:
                continue
            pending = [r for r in agv.state.R if r not in agv.state.PH]
            if not pending:
                continue
            if any(r in a.state.PH for r in pending for a in self.agvs if a.id != agv.id):
                continue
            blocked_by_running = False
            for res_id in pending:
                if res_id not in self.ram.global_resources:
                    continue
                pl = self.ram.global_resources[res_id].priority_list
                if agv.id not in pl:
                    continue
                agv_pos = pl.index(agv.id)
                for higher_id in pl[:agv_pos]:
                    higher_agv = self._get_agv_by_id(higher_id)
                    if higher_agv and higher_agv.state.status == "running":
                        blocked_by_running = True
                        break
                if blocked_by_running:
                    break
            if blocked_by_running:
                continue
            for res_id in pending:
                if res_id not in self.ram.global_resources:
                    continue
                pl = self.ram.global_resources[res_id].priority_list
                if agv.id in pl:
                    pl.remove(agv.id)
                pl.insert(0, agv.id)
            agv.state.PH.update(pending)
            agv.state.status = "running"
            break

    def _check_virtual_collisions(self) -> None:

        VIRTUAL_FACTOR = 1.7

        active = [a for a in self.agvs if a.state.status != "finished"]

        for agv in active:
            if agv.bypass_active:
                agv.bypass_virtual_stopped = False

        for agv_a, agv_b in combinations(active, 2):
            if not agv_a.bypass_active and not agv_b.bypass_active:
                continue

            pos_a = agv_a.get_render_pos()
            pos_b = agv_b.get_render_pos()
            dist = np.linalg.norm(pos_a - pos_b)
            safe = (agv_a.radius + agv_b.radius) * VIRTUAL_FACTOR

            if dist < safe:
                if agv_a.bypass_active and agv_b.bypass_active:
                    if agv_a.bypass_t <= agv_b.bypass_t:
                        agv_a.bypass_virtual_stopped = True
                    else:
                        agv_b.bypass_virtual_stopped = True
                elif agv_a.bypass_active:
                    agv_a.bypass_virtual_stopped = True
                else:
                    agv_b.bypass_virtual_stopped = True

    def step_all(self, dt):
        self._current_dt = dt
        for agv in self.agvs:
            if agv.state.status != "finished":
                self.process_agv_step(agv)

        self._check_virtual_collisions()

        non_finished = [a for a in self.agvs if a.state.status != "finished"]
        if any(a.state.status == "iddling" for a in non_finished):
            self._break_priority_deadlock()

        for agv in self.agvs:
            agv.step(dt)
