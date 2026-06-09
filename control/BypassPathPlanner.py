import numpy as np


class BypassPathPlanner:
    """
    Plans a C1-continuous detour around a collision sector using two cubic
    Bezier segments that share a lateral junction point Pm.

    Geometry
    --------
    Segment 1:  P0 → P1 → P2 → Pm
        P1 = P0 + lam1 * T0          entry handle  — preserves heading T0
        P2 = Pm - lam_m * T_mid      approach Pm along the path tangent at
                                     the obstacle midpoint

    Segment 2:  Pm → Q1 → Q2 → P3
        Q1 = Pm + lam_m * T_mid      = 2·Pm − P2   → exact C1 at junction
        Q2 = P3 - lam2 * T3          exit handle   — preserves heading T3

    Pm is placed at  obs_center + clearance * n,  where n is the unit normal
    perpendicular to T0 pointing toward the bypass side.  T_mid is the
    tangent of the original curve at the obstacle centre; it is the natural
    travel direction at the lateral peak of the detour.

    This gives full C1 continuity at P0, Pm, and P3 with bounded handle
    lengths (≈ chord / 3 per segment), so the arc stays close to the
    original path and never blows up.
    """

    def __init__(self, length_margin: float = 1.0) -> None:
        self.length_margin = length_margin

    # ------------------------------------------------------------------
    # Main public API
    # ------------------------------------------------------------------

    def plan_two_cubics(
        self,
        P0: np.ndarray,
        P3: np.ndarray,
        obs_center: np.ndarray,
        safe_dist: float,
        T0: np.ndarray,
        T3: np.ndarray,
        T_mid: np.ndarray,
    ) -> list:
        """
        Plan the two-segment cubic bypass.

        Parameters
        ----------
        P0, P3      : start and reconnect positions on the original curve
        obs_center  : centroid of the collision sector (2-D)
        safe_dist   : required clearance radius (sector radius + robot radius)
        T0, T3      : unit tangents of the original curve at P0 and P3
        T_mid       : unit tangent at the obstacle centre (used as the
                      junction tangent direction at Pm)

        Returns
        -------
        [seg1, seg2] where each segment is a list of four [x, y] lists.
        """
        n = self._bypass_normal(P0, obs_center, T0)
        clearance = safe_dist * self.length_margin

        # Lateral junction point — on the clearance circle, bypass side
        Pm = obs_center + clearance * n

        # Handle lengths: ~1/3 of the chord for each segment, bounded
        chord1 = max(float(np.linalg.norm(Pm - P0)), 1e-6)
        chord2 = max(float(np.linalg.norm(P3 - Pm)), 1e-6)
        lam1  = min(max(chord1 / 3.0, 0.3), 2.0)
        lam2  = min(max(chord2 / 3.0, 0.3), 2.0)
        lam_m = min(max((chord1 + chord2) / 6.0, 0.3), 2.0)

        # Segment 1 inner handles
        P1 = P0 + lam1 * T0          # entry: tangent T0
        P2 = Pm - lam_m * T_mid      # approach Pm along T_mid

        # Segment 2 inner handles (Q1 = 2·Pm − P2 → exact C1 at Pm)
        Q1 = Pm + lam_m * T_mid
        Q2 = P3 - lam2 * T3          # exit: tangent T3

        seg1 = [P0.tolist(), P1.tolist(), P2.tolist(), Pm.tolist()]
        seg2 = [Pm.tolist(), Q1.tolist(), Q2.tolist(), P3.tolist()]
        return [seg1, seg2]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _bypass_normal(
        self, P0: np.ndarray, obs_center: np.ndarray, T0: np.ndarray
    ) -> np.ndarray:
        """Unit normal ⊥ T0 pointing toward the bypass side (away from obstacle)."""
        perp = np.array([-T0[1], T0[0]])
        side = np.sign(np.dot(P0 - obs_center, perp))
        if side == 0:
            side = 1.0
        return perp * side
