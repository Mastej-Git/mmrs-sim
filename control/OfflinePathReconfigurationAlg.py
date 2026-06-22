import numpy as np
from control.PathCreationAlgorithm import PathCreationAlgorithm


class OfflinePathReconfigurationAlg:

    def __init__(self):
        self._path_creator = PathCreationAlgorithm()

    def reconfigure_paths(self, agvs, ram):
        arrival_times = self._compute_arrival_times(agvs)
        conflicts     = self._compute_conflicts(agvs, ram, arrival_times)

        agv_map = {a.id: a for a in agvs}

        # Phase 1 - planning. For each conflicting resource decide which single
        # AGV+curve to detour. Prefer the waiter (later arrival), but if its
        # detour is infeasible - e.g. its collision sector sits right at a curve
        # endpoint, which a detour pinned to that endpoint can never clear - fall
        # back to detouring the leader, whose sector for the same resource is
        # usually mid-curve and clearable. planned[(agv_id, curve_idx)] holds the
        # merged (t_l, t_u) span to detour around.
        planned = {}
        for competitors in conflicts:
            # competitors sorted by arrival: [0] is leader, [1:] are waiters.
            # Try every waiter (last-arriving first) and only then the leader.
            candidates = list(reversed(competitors[1:])) + [competitors[0]]
            for _, agv_id, curve_idx, t_l, t_u in candidates:
                agv = agv_map[agv_id]
                other_agvs = [a for a in agvs if a.id != agv_id]
                if self._find_detour(agv, curve_idx, t_l, t_u, other_agvs) is not None:
                    key = (agv_id, curve_idx)
                    if key in planned:
                        o_l, o_u = planned[key]
                        planned[key] = (min(o_l, t_l), max(o_u, t_u))
                    else:
                        planned[key] = (t_l, t_u)
                    break

        # Phase 2 - apply. Group by AGV and mutate in descending curve index
        # order so inserting detour sub-curves never shifts an index still to be
        # processed.
        detour_count = 0
        by_agv = {}
        for (agv_id, curve_idx), (t_l, t_u) in planned.items():
            by_agv.setdefault(agv_id, []).append((curve_idx, t_l, t_u))

        for agv_id, items in by_agv.items():
            agv = agv_map[agv_id]
            other_agvs = [a for a in agvs if a.id != agv_id]
            agv_modified = False
            for curve_idx, t_l, t_u in sorted(items, reverse=True):
                detour = self._find_detour(agv, curve_idx, t_l, t_u, other_agvs)
                if detour is not None:
                    agv.path = agv.path[:curve_idx] + detour + agv.path[curve_idx + 1:]
                    agv_modified = True
                    detour_count += 1

            if agv_modified:
                agv.path_sectors = {}
                agv.path_lengths  = []

        # Number of curves detoured (0 = no change). Truthy when anything moved,
        # so existing `if modified:` callers keep working.
        return detour_count

    def assign_priorities(self, agvs, ram):
        arrival_times = self._compute_arrival_times(agvs)
        self._assign_priorities(agvs, ram, arrival_times)
        self._resolve_deadlocks(ram, arrival_times)

    def _compute_arrival_times(self, agvs):
        times = {}
        for agv in agvs:
            v = max(agv.state.max_v, 1e-9)
            cumulative = 0.0
            for curve_idx in range(len(agv.path)):
                curve_len = (agv.path_lengths[curve_idx]
                             if curve_idx < len(agv.path_lengths) else 1.0)
                for sector in agv.path_sectors.get(curve_idx, []):
                    if sector.is_private:
                        continue
                    enter = (cumulative + sector.t_l[0] * curve_len) / v
                    exit_ = (cumulative + sector.t_u[0] * curve_len) / v
                    for res_id in sector.resource_ids:
                        key = (agv.id, res_id)
                        if key not in times:
                            times[key] = (enter, exit_)
                        else:
                            old_enter, old_exit = times[key]
                            times[key] = (min(old_enter, enter), max(old_exit, exit_))
                cumulative += curve_len
        return times

    def _compute_conflicts(self, agvs, ram, arrival_times):
        """
        For every contended global resource return the list of competing AGVs as
        tuples (arrival_time, agv_id, curve_idx, t_l, t_u), sorted by arrival
        time so element [0] is the leader and [1:] are the waiters. The full span
        of every AGV's collision with the resource (across all its curves) is
        used, so a detour can be planned around the whole conflict at once.
        """
        conflicts = []
        for res_id in ram.global_resources:
            competitors = []
            for agv in agvs:
                hit_curve = None
                t_l = 1.0
                t_u = 0.0
                for curve_idx in sorted(agv.path_sectors.keys()):
                    for sector in agv.path_sectors[curve_idx]:
                        if not sector.is_private and res_id in sector.resource_ids:
                            if hit_curve is None:
                                hit_curve = curve_idx
                            if curve_idx == hit_curve:
                                t_l = min(t_l, sector.t_l[0])
                                t_u = max(t_u, sector.t_u[0])
                if hit_curve is not None:
                    t = arrival_times.get((agv.id, res_id), (float('inf'),))[0]
                    competitors.append((t, agv.id, hit_curve, t_l, t_u))

            if len(competitors) < 2:
                continue

            competitors.sort()
            conflicts.append(competitors)

        return conflicts

    def _find_detour(self, agv, curve_idx, t_l, t_u, other_agvs):
        verts = agv.path[curve_idx]

        P_entry = self._bezier_point(verts, t_l)
        P_exit  = self._bezier_point(verts, t_u)
        T_mid   = self._bezier_tangent(verts, (t_l + t_u) / 2.0)

        norm_T = np.linalg.norm(T_mid)
        if norm_T < 1e-9:
            return None
        T_unit = T_mid / norm_T

        normals = [
            np.array([-T_unit[1],  T_unit[0]]),
            np.array([ T_unit[1], -T_unit[0]]),
        ]

        safe_dist = (agv.radius
                     + max((a.radius for a in other_agvs), default=agv.radius)) * 1.1

        if curve_idx == 0:
            init_orient = tuple(float(x) for x in agv.orientation)
        else:
            init_orient = self._path_creator.bezier_tangent(1, agv.path[curve_idx - 1])

        curve_start = np.array(verts[0])
        curve_end   = np.array(verts[2])

        original_total = sum(
            agv.path_lengths[i] if i < len(agv.path_lengths)
            else self._bezier_length(agv.path[i])
            for i in range(len(agv.path))
        )
        original_curve_len = (
            agv.path_lengths[curve_idx] if curve_idx < len(agv.path_lengths)
            else self._bezier_length(agv.path[curve_idx])
        )

        for normal in normals:
            # try gentle offsets first, then progressively wider ones; generated
            # (non-hand-tuned) paths often need a larger lateral push than 5x to
            # clear a conflict that sits close to a curve endpoint
            for d_mult in [1.5, 2, 3, 4, 5, 6, 7, 8]:
                d_offset = d_mult * safe_dist

                W1 = P_entry + d_offset * normal
                W2 = P_exit  + d_offset * normal

                sub_wpts = [
                    tuple(curve_start.tolist()),
                    (float(W1[0]), float(W1[1])),
                    (float(W2[0]), float(W2[1])),
                    tuple(curve_end.tolist()),
                ]

                try:
                    sub_path = self._path_creator.create_path(
                        list(sub_wpts), init_orient, agv.radius
                    )
                except ValueError:
                    # Degenerate offset (e.g. a near-U-turn against the incoming
                    # tangent) - skip this candidate and try the next offset.
                    continue

                if not self._is_clear_of_paths(sub_path, safe_dist, other_agvs):
                    continue

                detour_len = sum(self._bezier_length(c) for c in sub_path)
                new_total  = original_total - original_curve_len + detour_len
                if new_total > 1.5 * original_total:
                    continue

                return sub_path

        return None

    def _is_clear_of_paths(self, sub_path, min_dist, other_agvs, n_samples=20):
        ts = np.linspace(0.0, 1.0, n_samples)
        for curve in sub_path:
            pts = np.array([self._bezier_point(curve, t) for t in ts])
            for other in other_agvs:
                for other_curve in other.path:
                    other_pts = np.array([self._bezier_point(other_curve, s) for s in ts])
                    dists = np.linalg.norm(
                        pts[:, None, :] - other_pts[None, :, :], axis=-1
                    )
                    if dists.min() < min_dist:
                        return False
        return True


    def _find_agvs_for_resource(self, res_id, agvs):
        result = []
        for agv in agvs:
            for sectors in agv.path_sectors.values():
                if any(res_id in s.resource_ids for s in sectors):
                    result.append(agv.id)
                    break
        return result

    def _assign_priorities(self, agvs, ram, arrival_times):
        for res_id, resource in ram.global_resources.items():
            competitors = self._find_agvs_for_resource(res_id, agvs)
            competitors.sort(
                key=lambda aid: arrival_times.get((aid, res_id), (float('inf'),))[0]
            )
            resource.priority_list = competitors

    def _build_waits_for_graph(self, ram, arrival_times):
        edges = {}
        for res_id, resource in ram.global_resources.items():
            pl = resource.priority_list
            if len(pl) < 2:
                continue
            leader   = pl[0]
            t_leader = arrival_times.get((leader, res_id))
            if t_leader is None:
                continue
            for waiter in pl[1:]:
                t_waiter = arrival_times.get((waiter, res_id))
                if t_waiter is None:
                    continue
                if t_waiter[0] < t_leader[1]:
                    edges[(waiter, leader)] = res_id
        return edges

    def _find_cycle(self, edges):
        adj = {}
        for waiter, blocker in edges:
            adj.setdefault(waiter, []).append(blocker)

        visited   = set()
        rec_stack = set()

        def dfs(node, path):
            visited.add(node)
            rec_stack.add(node)
            path = path + [node]
            for neighbor in adj.get(node, []):
                if neighbor not in visited:
                    result = dfs(neighbor, path)
                    if result is not None:
                        return result
                elif neighbor in rec_stack:
                    idx         = path.index(neighbor)
                    cycle_nodes = path[idx:]
                    cycle_edges = []
                    for i in range(len(cycle_nodes)):
                        b = cycle_nodes[i]
                        a = cycle_nodes[(i + 1) % len(cycle_nodes)]
                        if (b, a) in edges:
                            cycle_edges.append(((b, a), edges[(b, a)]))
                    return cycle_edges
            rec_stack.discard(node)
            return None

        nodes = set(w for w, _ in edges) | set(b for _, b in edges)
        for node in nodes:
            if node not in visited:
                result = dfs(node, [])
                if result is not None:
                    return result
        return None

    def _resolve_deadlocks(self, ram, arrival_times):
        for _ in range(len(ram.global_resources)):
            edges = self._build_waits_for_graph(ram, arrival_times)
            cycle = self._find_cycle(edges)
            if cycle is None:
                break

            def arrival_gap(item):
                (waiter, blocker), res_id = item
                t_w = arrival_times.get((waiter,  res_id), (float('inf'),))[0]
                t_b = arrival_times.get((blocker, res_id), (float('inf'),))[0]
                return abs(t_w - t_b)

            _, best_res_id = min(cycle, key=arrival_gap)
            ram.global_resources[best_res_id].priority_list = list(
                reversed(ram.global_resources[best_res_id].priority_list)
            )

    def _bezier_point(self, verts, t):
        p0, p1, p2 = [np.array(v) for v in verts]
        return (1 - t)**2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2

    def _bezier_tangent(self, verts, t):
        p0, p1, p2 = [np.array(v) for v in verts]
        return 2 * (1 - t) * (p1 - p0) + 2 * t * (p2 - p1)

    def _bezier_length(self, verts, steps=50):
        p0, p1, p2 = [np.array(v) for v in verts]
        length = 0.0
        prev   = p0.copy()
        for i in range(1, steps + 1):
            t    = i / steps
            curr = (1 - t)**2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2
            length += np.linalg.norm(curr - prev)
            prev = curr
        return length
