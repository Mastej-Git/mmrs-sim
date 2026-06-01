import numpy as np
import cvxpy as cp


class BypassPathPlanner:
    """
    Computes a temporary quadratic Bezier bypass path that avoids a circular
    obstacle (the collision sector region) while respecting the Bezier-curve
    motion model of the simulation.

    The bypass arc connects:
      P0 – current position on the original curve (just before the sector)
      P1 – control point, offset laterally to clear the obstacle
      P2 – reconnect point on the original curve (just past the sector exit)

    The midpoint of the bypass Bezier is
        B(0.5) = 0.25·P0 + 0.5·P1 + 0.25·P2

    We need  n · (B(0.5) − obs_center) ≥ safe_dist, where n is the unit
    bypass-side normal.  Solving for the required lateral offset d of P1
    gives a single linear inequality, which is solved analytically (closed
    form) rather than with an iterative solver.

    A CVXPY problem is still built so the planner can be extended to handle
    multiple simultaneous obstacles or add cost terms (e.g. arc length
    minimisation) without refactoring the interface.
    """

    def __init__(self, length_margin: float = 1.2) -> None:
        self.length_margin = length_margin   # extra clearance factor on top of safe_dist

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plan(
        self,
        P0: np.ndarray,
        P2: np.ndarray,
        obs_center: np.ndarray,
        safe_dist: float,
        curve_tangent: np.ndarray,
    ) -> np.ndarray:
        """
        Return the Bezier control point P1 for a bypass arc.

        Parameters
        ----------
        P0           : start of bypass (2-D)
        P2           : end of bypass / reconnect point (2-D)
        obs_center   : centroid of the collision sector in XY (2-D)
        safe_dist    : minimum required clearance (obstacle radius + robot radius)
        curve_tangent: unit tangent of the original curve at obs_center

        Returns
        -------
        P1 (2-D): the Bezier control point that places the arc safely past the obstacle
        """
        perp = np.array([-curve_tangent[1], curve_tangent[0]])

        # Choose bypass side: whichever side P0 is on relative to the obstacle
        side = np.sign(np.dot(P0 - obs_center, perp))
        if side == 0:
            side = 1.0
        n = perp * side   # unit normal toward bypass side

        M = (P0 + P2) / 2.0   # midpoint of chord

        # B(0.5) = M + 0.5*(P1 - M) = M + 0.5*d*n
        # Need:  n·(B(0.5) − obs_center) ≥ safe_dist·margin
        clearance_target = safe_dist * self.length_margin
        current_clearance = np.dot(n, M - obs_center)
        d_required = 2.0 * (clearance_target - current_clearance)
        d = max(d_required, clearance_target)   # always some positive offset

        return M + n * d

    def plan_cvxpy(
        self,
        P0: np.ndarray,
        P2: np.ndarray,
        obs_center: np.ndarray,
        safe_dist: float,
        curve_tangent: np.ndarray,
    ) -> np.ndarray:
        """
        CVXPY formulation of the same problem.  Minimises arc length proxy
        (offset d) subject to the half-plane clearance constraint.
        Fallback to analytic plan() if the solver fails.

        This serves as the extensible entry-point: add more obstacles or cost
        terms here without changing the AGV / supervisor interface.
        """
        perp = np.array([-curve_tangent[1], curve_tangent[0]])
        side = np.sign(np.dot(P0 - obs_center, perp))
        if side == 0:
            side = 1.0
        n = perp * side
        M = (P0 + P2) / 2.0
        clearance_target = safe_dist * self.length_margin

        d = cp.Variable(nonneg=True, name="d")
        P1_expr = M + n * d

        # B(0.5) = 0.25*P0 + 0.5*P1_expr + 0.25*P2
        B_mid = 0.25 * P0 + 0.5 * P1_expr + 0.25 * P2
        clearance_constraint = n @ (B_mid - obs_center) >= clearance_target

        prob = cp.Problem(cp.Minimize(d), [clearance_constraint, d >= clearance_target])
        try:
            prob.solve(solver=cp.CLARABEL)
        except Exception:
            return self.plan(P0, P2, obs_center, safe_dist, curve_tangent)

        if d.value is None:
            return self.plan(P0, P2, obs_center, safe_dist, curve_tangent)

        return M + n * float(d.value)
