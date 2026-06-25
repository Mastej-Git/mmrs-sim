import numpy as np


class DynamicPathReconfigurator:

    def __init__(self, length_margin: float = 1.0) -> None:
        self.length_margin = length_margin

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

        n = self._bypass_normal(P0, obs_center, T0)
        clearance = safe_dist * self.length_margin

        Pm = obs_center + clearance * n

        chord1 = max(float(np.linalg.norm(Pm - P0)), 1e-6)
        chord2 = max(float(np.linalg.norm(P3 - Pm)), 1e-6)
        lam1  = min(max(chord1 / 3.0, 0.3), 2.0)
        lam2  = min(max(chord2 / 3.0, 0.3), 2.0)
        lam_m = min(max((chord1 + chord2) / 6.0, 0.3), 2.0)

        P1 = P0 + lam1 * T0
        P2 = Pm - lam_m * T_mid

        Q1 = Pm + lam_m * T_mid
        Q2 = P3 - lam2 * T3

        seg1 = [P0.tolist(), P1.tolist(), P2.tolist(), Pm.tolist()]
        seg2 = [Pm.tolist(), Q1.tolist(), Q2.tolist(), P3.tolist()]
        return [seg1, seg2]


    def _bypass_normal(
        self, P0: np.ndarray, obs_center: np.ndarray, T0: np.ndarray
    ) -> np.ndarray:
        perp = np.array([-T0[1], T0[0]])
        side = np.sign(np.dot(P0 - obs_center, perp))
        if side == 0:
            side = 1.0
        return perp * side
