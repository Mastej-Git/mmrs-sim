import numpy as np
from scipy.ndimage import label


def bezier_point(verts, t: float) -> np.ndarray:
    p0, p1, p2 = map(np.array, verts)
    return (1 - t)**2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2


def bezier_max_speed(verts) -> float:
    """Upper bound of |dB/dt| on [0, 1] for a quadratic Bezier curve."""
    p0, p1, p2 = map(np.array, verts)
    return 2.0 * max(np.linalg.norm(p1 - p0), np.linalg.norm(p2 - p1))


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

        self.t_query = None
        self.t_critical = None

    def __str__(self) -> str:
        return f"t_l: {self.t_l}, t_u: {self.t_u}, resource_id: {self.resource_ids}, is_private: {self.is_private}"

class CollisionSectorDetector:

    def get_resource_key(self, agv1_id, curve1_idx, agv2_id, curve2_idx, cluster_idx=0):
        pair = sorted([(agv1_id, curve1_idx), (agv2_id, curve2_idx)])
        return f"res_{pair[0][0]}_{pair[0][1]}_x_{pair[1][0]}_{pair[1][1]}_{cluster_idx}"

    def get_bezier_aabb(self, verts, padding=0.0):
        p0, p1, p2 = map(np.array, verts)
        denom = p0 - 2*p1 + p2
        num = p0 - p1
        
        with np.errstate(divide='ignore', invalid='ignore'):
            t_ext = np.where(np.abs(denom) > 1e-12, num / denom, -1.0)
        
        candidates = [p0, p2]
        for i in range(2):
            if 0 < t_ext[i] < 1:
                t = t_ext[i]
                pt = (1-t)**2 * p0 + 2*(1-t)*t * p1 + t**2 * p2
                candidates.append(pt)
                
        pts = np.array(candidates)
        return np.min(pts, axis=0) - padding, np.max(pts, axis=0) + padding
    
    def merge_sectors(self, sectors: list[Sector], gap_tolerance: float = 1e-9) -> list[Sector]:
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
                if next_s.t_l[0] <= current_sector.t_u[0] + gap_tolerance:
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

    def process_curve_pair_multi(self, agv1_id, c1_idx, verts1, agv2_id, c2_idx, verts2, r1: float, r2: float, emergency_factor: float=1.1):
        """Conflict clusters of two curves as paired sectors, one resource per cluster.

        sectors1[k] and sectors2[k] are the parameter ranges of cluster k on curve 1
        and curve 2.
        """
        sectors1, sectors2 = [], []
        for k, (tl, tu, vl, vu) in enumerate(self.curve_pair_boxes(verts1, verts2, r1, r2, emergency_factor)):
            resource_id = self.get_resource_key(agv1_id, c1_idx, agv2_id, c2_idx, k)
            sectors1.append(Sector((tl, c1_idx), (tu, c1_idx), [resource_id]))
            sectors2.append(Sector((vl, c2_idx), (vu, c2_idx), [resource_id]))

        return sectors1, sectors2

    def curve_pair_boxes(self, verts1, verts2, r1: float, r2: float, emergency_factor: float = 1.1) -> list[tuple]:
        """Parameter boxes (tl, tu, vl, vu) of the conflict clusters of two curves.

        A coarse grid finds windows around every cluster and a fine grid inside each
        window bounds it. Both grids flag a node when the distance is below R plus the
        Lipschitz margin of the grid spacing, so every point closer than R lies inside
        a returned box (the bounds are conservative by at most about FINE_MARGIN metres).
        """
        R = (r1 + r2) * emergency_factor

        aabb1_min, aabb1_max = self.get_bezier_aabb(verts1, padding=R)
        aabb2_min, aabb2_max = self.get_bezier_aabb(verts2)
        if not (np.all(aabb1_max >= aabb2_min) and np.all(aabb2_max >= aabb1_min)):
            return []

        speed1, speed2 = bezier_max_speed(verts1), bezier_max_speed(verts2)
        windows = self._cluster_boxes(verts1, verts2, R, speed1, speed2,
                                      (0.0, 1.0), (0.0, 1.0), self.COARSE_GRID_N, self.COARSE_GRID_N)

        boxes = []
        for t_win, v_win in ((b[:2], b[2:]) for b in windows):
            n_t = self._fine_grid_n(t_win, speed1)
            n_v = self._fine_grid_n(v_win, speed2)
            boxes += self._cluster_boxes(verts1, verts2, R, speed1, speed2, t_win, v_win, n_t, n_v)
        return self._merge_overlapping_boxes(boxes)

    COARSE_GRID_N = 40
    FINE_MARGIN = 0.02
    MAX_FINE_GRID_N = 500

    def _fine_grid_n(self, window, speed) -> int:
        n = np.ceil((window[1] - window[0]) * speed / self.FINE_MARGIN) + 1
        return int(np.clip(n, 2, self.MAX_FINE_GRID_N))

    @staticmethod
    def _cluster_boxes(verts1, verts2, R, speed1, speed2, t_win, v_win, n_t, n_v):
        """Bounding boxes (tl, tu, vl, vu) of the conflict clusters inside a window."""
        t = np.linspace(t_win[0], t_win[1], n_t)
        v = np.linspace(v_win[0], v_win[1], n_v)
        pts1 = np.array([bezier_point(verts1, x) for x in t])
        pts2 = np.array([bezier_point(verts2, x) for x in v])
        dist_sq = np.sum((pts1[:, None, :] - pts2[None, :, :])**2, axis=2)

        dt = t[1] - t[0] if n_t > 1 else 0.0
        dv = v[1] - v[0] if n_v > 1 else 0.0
        margin = (speed1 * dt + speed2 * dv) / 2
        mask = dist_sq < (R + margin)**2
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
