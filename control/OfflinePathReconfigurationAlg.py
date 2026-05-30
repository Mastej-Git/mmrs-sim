import numpy as np
from control.PathCreationAlgorithm import PathCreationAlgorithm


class OfflinePathReconfigurationAlg:

    def __init__(self):
        self._path_creator = PathCreationAlgorithm()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reconfigure_paths(self, agvs, ram):
        """
        For each lower-priority AGV, tries to reroute around ALL of its blocking
        collision sectors by inserting two lateral waypoints (detour).
        Falls back to splitting the curve at the sector entry if no valid
        detour exists within 150% of the original path length.
        Sectors are processed in descending curve-index order so that inserting
        extra curves for a later sector does not shift the indices of earlier ones.
        Returns True if any agv.path was modified.
        """
        arrival_times = self._compute_arrival_times(agvs)
        assignments   = self._compute_waiting_assignments(agvs, ram, arrival_times)

        modified = False
        for agv_id, blocking_sectors in assignments.items():
            agv = next((a for a in agvs if a.id == agv_id), None)
            if agv is None:
                continue
            other_agvs = [a for a in agvs if a.id != agv_id]

            agv_modified = False
            for curve_idx, t_l, t_u in blocking_sectors:  # descending by curve_idx
                detour = self._find_detour(agv, curve_idx, t_l, t_u, other_agvs)
                if detour is not None:
                    agv.path = agv.path[:curve_idx] + detour + agv.path[curve_idx + 1:]
                    agv_modified = True
                elif t_l >= 0.02:
                    left, right = self._split_bezier(agv.path[curve_idx], t_l)
                    agv.path = agv.path[:curve_idx] + [left, right] + agv.path[curve_idx + 1:]
                    agv_modified = True

            if agv_modified:
                agv.path_sectors = {}
                agv.path_lengths  = []
                modified = True

        return modified

    def assign_priorities(self, agvs, ram):
        """
        Pre-populates resource.priority_list from estimated arrival times on
        the (possibly reconfigured) paths, then resolves deadlock cycles.
        """
        arrival_times = self._compute_arrival_times(agvs)
        self._assign_priorities(agvs, ram, arrival_times)
        self._resolve_deadlocks(ram, arrival_times)

    # ------------------------------------------------------------------
    # Arrival-time estimation
    # ------------------------------------------------------------------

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

    def _compute_waiting_assignments(self, agvs, ram, arrival_times):
        """Returns {agv_id: [(curve_idx, t_l, t_u), ...]} — all blocking sectors
        per waiter sorted descending by (curve_idx, t_l) so callers can process
        from the last curve first, avoiding index-shift issues."""
        per_agv = {}
        for res_id in ram.global_resources:
            competitors = []
            for agv in agvs:
                for curve_idx in sorted(agv.path_sectors.keys()):
                    for sector in agv.path_sectors[curve_idx]:
                        if not sector.is_private and res_id in sector.resource_ids:
                            t = arrival_times.get((agv.id, res_id), (float('inf'),))[0]
                            competitors.append((t, agv.id, curve_idx,
                                                sector.t_l[0], sector.t_u[0]))
                            break
                    else:
                        continue
                    break

            if len(competitors) < 2:
                continue

            competitors.sort()
            for _, agv_id, curve_idx, t_l, t_u in competitors[1:]:
                per_agv.setdefault(agv_id, set()).add((curve_idx, t_l, t_u))

        return {
            agv_id: sorted(waits, reverse=True)
            for agv_id, waits in per_agv.items()
        }

    # ------------------------------------------------------------------
    # Detour generation
    # ------------------------------------------------------------------

    def _find_detour(self, agv, curve_idx, t_l, t_u, other_agvs):
        """
        Attempts to replace agv.path[curve_idx] with a detour that avoids the
        collision sector [t_l, t_u].  Two lateral waypoints W1 (near sector
        entry) and W2 (near sector exit) are offset perpendicular to the path.
        Both left and right directions are tried at four increasing distances.
        Returns replacement curves or None if no valid detour is found.
        """
        verts = agv.path[curve_idx]

        P_entry = self._bezier_point(verts, t_l)
        P_exit  = self._bezier_point(verts, t_u)
        T_mid   = self._bezier_tangent(verts, (t_l + t_u) / 2.0)

        norm_T = np.linalg.norm(T_mid)
        if norm_T < 1e-9:
            return None
        T_unit = T_mid / norm_T

        normals = [
            np.array([-T_unit[1],  T_unit[0]]),   # left
            np.array([ T_unit[1], -T_unit[0]]),    # right
        ]

        safe_dist = (agv.radius
                     + max((a.radius for a in other_agvs), default=agv.radius)) * 1.1

        # Initial orientation for the sub-path (tangent at end of previous curve)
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
            for d_mult in [2, 3, 4, 5]:
                d_offset = d_mult * safe_dist

                W1 = P_entry + d_offset * normal
                W2 = P_exit  + d_offset * normal

                sub_wpts = [
                    tuple(curve_start.tolist()),
                    (float(W1[0]), float(W1[1])),
                    (float(W2[0]), float(W2[1])),
                    tuple(curve_end.tolist()),
                ]

                sub_path = self._path_creator.create_path(
                    list(sub_wpts), init_orient, agv.radius
                )

                if not self._is_clear_of_paths(sub_path, safe_dist, other_agvs):
                    continue

                detour_len = sum(self._bezier_length(c) for c in sub_path)
                new_total  = original_total - original_curve_len + detour_len
                if new_total > 1.5 * original_total:
                    continue

                return sub_path

        return None

    def _is_clear_of_paths(self, sub_path, min_dist, other_agvs, n_samples=20):
        """Returns True iff every point on sub_path stays at least min_dist away
        from every curve of every other AGV."""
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

    # ------------------------------------------------------------------
    # Fallback: de Casteljau split at sector entry
    # ------------------------------------------------------------------

    def _split_bezier(self, verts, t):
        p0, p1, p2 = [np.array(v) for v in verts]
        m01 = p0 + t * (p1 - p0)
        m12 = p1 + t * (p2 - p1)
        mid  = m01 + t * (m12 - m01)
        left  = [tuple(p0.tolist()),  tuple(m01.tolist()), tuple(mid.tolist())]
        right = [tuple(mid.tolist()), tuple(m12.tolist()), tuple(p2.tolist())]
        return left, right

    # ------------------------------------------------------------------
    # Priority assignment
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Bezier utilities
    # ------------------------------------------------------------------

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
