from control.AGV import AGV
from control.PathCreationAlgorithm import PathCreationAlgorithm
from control.CollisionSectorAlgorithm import CollisionSectorAlgorithm, Sector
from control.RandomMarkedStatesGenerator import RandomMarkedStatesGenerator
from control.OfflinePathReconfigurationAlg import OfflinePathReconfigurationAlg
from control.BypassPathPlanner import BypassPathPlanner
from .Resource import Resource
import copy
import numpy as np

from itertools import combinations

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
        # ── Bypass reconnection ──────────────────────────────────────────────
        # step() sets this flag when the bypass position reaches the target;
        # clean up resource state and snap back to the Bezier curve.
        if agv.bypass_reconnect:
            self._handle_bypass_reconnect(agv)

        # ── Active bypass ────────────────────────────────────────────────────
        # Update the bypass velocity each step; if the resource became free
        # in the meantime, cancel the bypass and proceed normally.
        if agv.bypass_active:
            self._update_bypass(agv)
            return

        # ── Normal supervisor logic (unchanged) ──────────────────────────────
        # Boundary look-ahead: when the AGV is held at the curve-end boundary
        # (AGV.step blocked the transition), request resources for the next curve's
        # t=0 collision sectors before the physical crossing happens.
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

        # ── MPC bypass activation ────────────────────────────────────────────
        # If still iddling after resource acquisition attempt, try to plan a
        # 2D spatial detour around the blocking collision sector.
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

    # ── MPC 2D bypass helpers ────────────────────────────────────────────────

    def _bezier_tangent(self, verts, t: float) -> np.ndarray:
        """Unit tangent of the quadratic Bezier at parameter t."""
        p0, p1, p2 = map(np.array, verts)
        d = 2 * ((t - 1) * p0 + (1 - 2 * t) * p1 + t * p2)
        norm = np.linalg.norm(d)
        return d / norm if norm > 1e-9 else np.array([1.0, 0.0])

    def _find_blocking_sector(self, agv):
        """Return the first collision sector whose resources are in R but not in PH."""
        curve_idx = agv.state.current_curve_idx
        for sector in sorted(agv.path_sectors.get(curve_idx, []), key=lambda s: s.t_l[0]):
            if sector.is_private:
                continue
            if any(r in agv.state.R and r not in agv.state.PH
                   for r in sector.resource_ids):
                return sector
        return None

    def _try_activate_bypass(self, agv) -> None:
        """
        Plan a temporary Bezier bypass arc around the blocking collision sector
        and activate bypass mode.

        The bypass arc connects:
          P0 – current position on the original curve (before the sector)
          P1 – lateral control point computed by BypassPathPlanner
          P2 – reconnect point just past the sector exit on the original curve

        Skip if the sector covers the end of the curve (no room for a reconnect
        point on the same curve segment).
        """
        if agv.bypass_active:
            return

        sector = self._find_blocking_sector(agv)
        if sector is None:
            return

        # Don't try to bypass a sector that ends within 10 % of the curve end
        if sector.t_u[0] > 0.9:
            return

        curve_idx = agv.state.current_curve_idx
        verts = agv.path[curve_idx]

        t_entry = agv.state.current_t
        P0 = np.array(self._bezier_point(verts, t_entry))
        T0 = self._bezier_tangent(verts, t_entry)          # heading at bypass entry

        # Reconnect point: 15 % of curve past the sector exit
        t_reconnect = min(sector.t_u[0] + 0.15, 0.99)
        P3 = np.array(self._bezier_point(verts, t_reconnect))
        T3 = self._bezier_tangent(verts, t_reconnect)      # heading at bypass exit

        # Obstacle centroid, junction tangent, and safe clearance
        t_mid = (sector.t_l[0] + sector.t_u[0]) / 2.0
        obs_center = np.array(self._bezier_point(verts, t_mid))
        T_mid = self._bezier_tangent(verts, t_mid)         # tangent at lateral peak
        safe_dist = agv.radius * 2.0 * 1.1 + agv.radius   # sector radius + own radius

        # Plan two-cubic bypass: C1 at entry, junction (Pm), and exit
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
        """
        Called each step while a bypass is active.

        The bypass always runs to completion once started.  The robot has
        already moved along the arc and cannot reverse or teleport back to
        the original curve, so early cancellation is never performed here.
        Velocity on the arc is handled entirely by AGV.step().
        """
        return

    def _handle_bypass_reconnect(self, agv) -> None:
        """
        Called by process_agv_step when AGV.step() sets bypass_reconnect.

        Cancels all pending resource requests (the robot bypassed the sector
        without ever entering it), then snaps current_t to the reconnect point
        so normal Bezier tracking resumes seamlessly.
        """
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
        """Abort an early bypass (sector freed before the arc committed)."""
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
        """Evaluate quadratic (3 pts) or cubic (4 pts) Bezier at t."""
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

        self.off_path_rec.assign_priorities(self.agvs, self.ram)
        self._offline_priorities = {
            res_id: list(res.priority_list)
            for res_id, res in self.ram.global_resources.items()
        }

    def reset_all(self) -> None:
        for agv in self.agvs:
            agv.reset()

        for res_id, res_obj in self.ram.global_resources.items():
            if hasattr(self, '_offline_priorities') and res_id in self._offline_priorities:
                res_obj.priority_list = list(self._offline_priorities[res_id])
            else:
                res_obj.priority_list = []

    def reset_supervisor(self) -> None:
        self.agvs = []
        self.col_sectors = []
        self.ram = RAM()
            
    def _break_priority_deadlock(self):
        """
        Finds the first iddling AGV that is in a TRUE priority deadlock:
          - all pending resources are physically free (no other AGV holds them)
          - no higher-priority AGV for any pending resource is currently running
            (if a running AGV has priority, it will naturally release — not a deadlock)
        Promotes the AGV to position 0 in each resource's priority list before
        granting so that is_first() blocks all other robots via check_collision_safety.
        Only one AGV is unblocked per call.
        """
        for agv in self.agvs:
            if agv.state.status != "iddling":
                continue
            if agv.bypass_active:
                continue  # bypass robots are on a finite arc; not a true deadlock
            pending = [r for r in agv.state.R if r not in agv.state.PH]
            if not pending:
                continue
            if any(r in a.state.PH for r in pending for a in self.agvs if a.id != agv.id):
                continue
            # Check whether any higher-priority AGV for any pending resource is running.
            # If so, this is a legitimate wait, not a deadlock.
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
        """
        Runtime collision guard for bypass arcs.

        Uses a virtual radius of 1.5× the physical radius.  When any robot on
        a bypass arc comes within the combined virtual radii of another robot,
        it is flagged as bypass_virtual_stopped, which causes AGV.step() to
        decelerate it smoothly until the gap reopens.

        Only bypass robots are ever stopped here — normal robots are protected
        by the pre-computed collision sectors and are not interfered with.

        Priority when both are bypassing: the one that has made less progress
        along its arc (lower bypass_t) yields, giving way to the robot that is
        closer to reconnecting.
        """
        VIRTUAL_FACTOR = 1.7

        active = [a for a in self.agvs if a.state.status != "finished"]

        # Reset all bypass stop-flags each frame; re-set only for active collisions
        for agv in active:
            if agv.bypass_active:
                agv.bypass_virtual_stopped = False

        for agv_a, agv_b in combinations(active, 2):
            if not agv_a.bypass_active and not agv_b.bypass_active:
                continue  # normal-vs-normal: handled by sector system

            pos_a = agv_a.get_render_pos()
            pos_b = agv_b.get_render_pos()
            dist = np.linalg.norm(pos_a - pos_b)
            safe = (agv_a.radius + agv_b.radius) * VIRTUAL_FACTOR

            if dist < safe:
                if agv_a.bypass_active and agv_b.bypass_active:
                    # Both bypassing: the one with less arc progress yields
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

        # Virtual-radius guard: must run after process_agv_step (positions are
        # final for this frame) but before step() (which advances positions)
        self._check_virtual_collisions()

        non_finished = [a for a in self.agvs if a.state.status != "finished"]
        if any(a.state.status == "iddling" for a in non_finished):
            self._break_priority_deadlock()

        for agv in self.agvs:
            agv.step(dt)
