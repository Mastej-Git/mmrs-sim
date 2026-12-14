import math
import re

import numpy as np
from scipy.ndimage import label

from control import Bezier

_CELL_SUFFIX = re.compile(r"_c\d+$")


def is_convoy_cell(res_id: str) -> bool:
    """Whether a resource is a cell of a cluster cut by CollisionSectorDetector.convoy_cells."""
    return _CELL_SUFFIX.search(res_id) is not None


class Sector:
    def __init__(self, t_l: tuple, t_u: tuple, resource_ids, parts=None):
        self.t_l = t_l
        self.t_u = t_u
        self.resource_ids = resource_ids
        self.is_private = len(resource_ids) == 0
        # Original (unmerged) collision sectors covered by this one: (t_l, t_u, resource_ids)
        if parts is None:
            parts = [] if self.is_private else [(t_l[0], t_u[0], list(resource_ids))]
        self.parts = parts

    def __str__(self) -> str:
        return f"t_l: {self.t_l}, t_u: {self.t_u}, resource_id: {self.resource_ids}, is_private: {self.is_private}"

class CollisionSectorDetector:

    def get_resource_key(self, agv1_id, curve1_idx, agv2_id, curve2_idx, cluster_idx=0, cell_idx=None):
        pair = sorted([(agv1_id, curve1_idx), (agv2_id, curve2_idx)])
        key = f"res_{pair[0][0]}_{pair[0][1]}_x_{pair[1][0]}_{pair[1][1]}_{cluster_idx}"
        return key if cell_idx is None else f"{key}_c{cell_idx}"

    def merge_sectors(self, sectors: list[Sector], gap_tolerance: float = 1e-9, gap_length=None) -> list[Sector]:
        """Join sectors of a curve whose gap is at most gap_tolerance; gap_length(t_u, t_l)
        measures a gap, by default as the difference of the parameters."""
        if not sectors:
            return []

        sorted_s = sorted(sectors, key=lambda x: x.t_l[0])
        merged = []

        if sorted_s:
            current_sector = Sector(
                t_l=sorted_s[0].t_l,
                t_u=sorted_s[0].t_u,
                resource_ids=list(sorted_s[0].resource_ids),
                parts=list(sorted_s[0].parts)
            )

            for next_s in sorted_s[1:]:
                gap = (next_s.t_l[0] - current_sector.t_u[0] if gap_length is None
                       else gap_length(current_sector.t_u[0], next_s.t_l[0]))
                if gap <= gap_tolerance:
                    if next_s.t_u[0] > current_sector.t_u[0]:
                        current_sector.t_u = next_s.t_u
                    for rid in next_s.resource_ids:
                        if rid not in current_sector.resource_ids:
                            current_sector.resource_ids.append(rid)
                    current_sector.parts.extend(next_s.parts)
                else:
                    merged.append(current_sector)
                    current_sector = Sector(
                        t_l=next_s.t_l,
                        t_u=next_s.t_u,
                        resource_ids=list(next_s.resource_ids),
                        parts=list(next_s.parts)
                    )
            
            merged.append(current_sector)
        return merged

    def process_curve_pair_multi(self, agv1_id, c1_idx, verts1, agv2_id, c2_idx, verts2, min_dist: float):
        """Conflict clusters of two curves as paired sectors, one resource per cluster.

        sectors1[k] and sectors2[k] are the parameter ranges of cluster k on curve 1
        and curve 2.
        """
        sectors1, sectors2 = [], []
        for k, (tl, tu, vl, vu) in enumerate(self.curve_pair_boxes(verts1, verts2, min_dist)):
            resource_id = self.get_resource_key(agv1_id, c1_idx, agv2_id, c2_idx, k)
            sectors1.append(Sector((tl, c1_idx), (tu, c1_idx), [resource_id]))
            sectors2.append(Sector((vl, c2_idx), (vu, c2_idx), [resource_id]))

        return sectors1, sectors2

    def curve_pair_boxes(self, verts1, verts2, min_dist: float) -> list[tuple]:
        """Parameter boxes (tl, tu, vl, vu) of the conflict clusters of two curves.

        A coarse grid finds windows around every cluster and a fine grid inside each
        window bounds it. Both grids flag a node when the distance is below min_dist plus the
        Lipschitz margin of the grid spacing, so every point closer than min_dist lies inside
        a returned box (the bounds are conservative by at most about FINE_MARGIN metres).
        """
        aabb1_min, aabb1_max = Bezier.aabb(verts1, padding=min_dist)
        aabb2_min, aabb2_max = Bezier.aabb(verts2)
        if not (np.all(aabb1_max >= aabb2_min) and np.all(aabb2_max >= aabb1_min)):
            return []

        speed1, speed2 = Bezier.max_speed(verts1), Bezier.max_speed(verts2)
        windows = self._cluster_boxes(verts1, verts2, min_dist, speed1, speed2,
                                      (0.0, 1.0), (0.0, 1.0), self.COARSE_GRID_N, self.COARSE_GRID_N)

        boxes = []
        for t_win, v_win in ((b[:2], b[2:]) for b in windows):
            n_t = self._fine_grid_n(t_win, speed1)
            n_v = self._fine_grid_n(v_win, speed2)
            boxes += self._cluster_boxes(verts1, verts2, min_dist, speed1, speed2, t_win, v_win, n_t, n_v)
        return self._merge_overlapping_boxes(boxes)

    COARSE_GRID_N = 40
    FINE_MARGIN = 0.02
    MAX_FINE_GRID_N = 500
    # Largest mean angle between the headings of two robots in a cluster they drive the same way
    CONVOY_ANGLE = math.radians(80)

    def curve_pair_zones(self, verts1, verts2, min_dist: float, cell: float | None = None) -> list[tuple]:
        """Conflict zones (cluster, cell, box) of two curves, each one resource.

        A zone is a whole cluster of curve_pair_boxes, its cell None, or with a cell length one
        of the convoy cells of a cluster the robots drive the same way.
        """
        zones = []
        for k, box in enumerate(self.curve_pair_boxes(verts1, verts2, min_dist)):
            cells = self.convoy_cells(verts1, verts2, box, min_dist, cell) if cell else []
            zones += [(k, j, c) for j, c in enumerate(cells)] or [(k, None, box)]
        return zones

    def convoy_cells(self, verts1, verts2, box, min_dist: float, cell: float) -> list[tuple]:
        """Boxes (tl, tu, vl, vu) of the convoy cells of a conflict cluster, [] unless the robots
        drive it the same way.

        They do when their headings in the cluster differ by less than CONVOY_ANGLE on average;
        in the arc lengths s1, s2 of the curves the cluster then runs along s1 = s2. It is cut
        across into cells `cell` long along (s1 + s2) / 2, so that a robot can follow another one
        through it a few cells behind. The cells are bounded on a fine grid like the clusters, so
        every point of the cluster closer than min_dist lies in one of them.
        """
        tl, tu, vl, vu = box
        speed1, speed2 = Bezier.max_speed(verts1), Bezier.max_speed(verts2)
        t = np.linspace(tl, tu, self._fine_grid_n((tl, tu), speed1))
        v = np.linspace(vl, vu, self._fine_grid_n((vl, vu), speed2))
        pts1, pts2, mask, dt, dv = self._grid(verts1, verts2, min_dist, speed1, speed2, t, v)
        ti, vi = np.nonzero(mask)
        if not len(ti):
            return []
        tangent1, tangent2 = Bezier.derivative(verts1, t), Bezier.derivative(verts2, v)
        tangent1 /= np.maximum(np.linalg.norm(tangent1, axis=1), 1e-12)[:, None]
        tangent2 /= np.maximum(np.linalg.norm(tangent2, axis=1), 1e-12)[:, None]
        if np.mean(np.sum(tangent1[ti] * tangent2[vi], axis=1)) < math.cos(self.CONVOY_ANGLE):
            return []

        s1 = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts1, axis=0), axis=1))])
        s2 = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts2, axis=0), axis=1))])
        along = s1[ti] + s2[vi]
        index = ((along - along.min()) / (2 * cell)).astype(int)
        cells = []
        for j in np.unique(index):
            ct, cv = t[ti[index == j]], v[vi[index == j]]
            cells.append((float(max(tl, ct.min() - dt)), float(min(tu, ct.max() + dt)),
                          float(max(vl, cv.min() - dv)), float(min(vu, cv.max() + dv))))
        return cells

    def _fine_grid_n(self, window, speed) -> int:
        n = np.ceil((window[1] - window[0]) * speed / self.FINE_MARGIN) + 1
        return int(np.clip(n, 2, self.MAX_FINE_GRID_N))

    @staticmethod
    def _grid(verts1, verts2, R, speed1, speed2, t, v):
        """Points of the grid nodes on both curves, the nodes closer than R plus the Lipschitz
        margin of the grid spacing, and the spacing."""
        pts1 = Bezier.point(verts1, t)
        pts2 = Bezier.point(verts2, v)
        dist_sq = np.sum((pts1[:, None, :] - pts2[None, :, :])**2, axis=2)

        dt = t[1] - t[0] if len(t) > 1 else 0.0
        dv = v[1] - v[0] if len(v) > 1 else 0.0
        margin = (speed1 * dt + speed2 * dv) / 2
        return pts1, pts2, dist_sq < (R + margin)**2, dt, dv

    @classmethod
    def _cluster_boxes(cls, verts1, verts2, R, speed1, speed2, t_win, v_win, n_t, n_v):
        """Bounding boxes (tl, tu, vl, vu) of the conflict clusters inside a window."""
        t = np.linspace(t_win[0], t_win[1], n_t)
        v = np.linspace(v_win[0], v_win[1], n_v)
        _, _, mask, dt, dv = cls._grid(verts1, verts2, R, speed1, speed2, t, v)
        if not np.any(mask):
            return []

        labeled_array, num_features = label(mask, structure=np.ones((3, 3)))
        boxes = []
        for i in range(1, num_features + 1):
            ti, vi = np.nonzero(labeled_array == i)
            boxes.append((max(0.0, t[ti.min()] - dt), min(1.0, t[ti.max()] + dt),
                          max(0.0, v[vi.min()] - dv), min(1.0, v[vi.max()] + dv)))
        return boxes

    @staticmethod
    def _merge_overlapping_boxes(boxes):
        """Join clusters whose (t, v) boxes overlap on both curves into one resource."""
        merged = []
        for box in sorted(boxes):
            box = list(box)
            joined = True
            while joined:
                joined = False
                for other in merged:
                    if (box[0] <= other[1] and other[0] <= box[1]
                            and box[2] <= other[3] and other[2] <= box[3]):
                        merged.remove(other)
                        box = [min(box[0], other[0]), max(box[1], other[1]),
                               min(box[2], other[2]), max(box[3], other[3])]
                        joined = True
                        break
            merged.append(box)
        return sorted(tuple(float(x) for x in b) for b in merged)
