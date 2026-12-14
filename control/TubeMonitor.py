import math

import numpy as np


class TubeMonitor:
    """Watches that every robot keeps within its tracking tolerance of its path, the tube the collision
    sectors allow for. It knows the robots only by their pose estimates, so a robot is in its tube while
    its estimate is within the tracking tolerance less the localization tolerance of its path. A robot
    that leaves its tube creeps on, so that its controller can bring it back, until it is within its
    controller tolerance of its reference again.

    Meanwhile the sectors no longer keep it apart from the others, so wherever one of two robots is out
    of its tube, neither moves to where it could come closer to the other's body than both their
    safety margins, nor closer than it already is; it brakes before that as hard as it may. A robot in
    its tube is taken to stay in it, one out of it to stay no further from its path than now. If the
    stray robot cannot get back to its path that way, the robots stand still rather than collide.
    """

    # Share of its reference speed a robot out of its tube creeps at
    CREEP_RATIO = 0.2

    def __init__(self, sup):
        self.sup = sup
        self.out: set[int] = set()
        self.exits = 0

    def reset(self) -> None:
        self.out = set()
        self.exits = 0

    def update(self) -> None:
        """Called after the supervisor has handed out the horizons, before the robots move."""
        agvs = [agv for agv in self.sup.agvs if agv.path]
        for agv in agvs:
            state, profile = agv.state, agv.profile
            inside = profile.tracking_tolerance - profile.localization_tolerance
            if state.status == "finished":
                self.out.discard(agv.id)
            elif agv.id in self.out:
                if state.path_error <= inside and state.reference_error <= profile.controller_tolerance:
                    self.out.discard(agv.id)
            elif state.path_error > inside:
                self.out.add(agv.id)
                self.exits += 1
            agv.speed_cap = self.CREEP_RATIO * profile.reference_speed if agv.id in self.out else math.inf
        if not self.out:
            return
        bodies = {agv.id: np.array([agv.pose.x, agv.pose.y]) for agv in agvs}
        for agv in agvs:
            if agv.state.status == "finished":
                continue
            stray = agv.id in self.out
            profile = agv.profile
            spread = profile.tracking_tolerance
            if stray:
                spread = max(agv.state.path_error + profile.localization_tolerance, spread)
            for other in agvs:
                if other is not agv and (stray or other.id in self.out):
                    reach = (agv.radius + spread + profile.safety_margin + other.radius
                             + other.profile.safety_margin + other.profile.localization_tolerance)
                    self._keep_away(agv, bodies[other.id], reach)

    @staticmethod
    def _keep_away(agv, body: np.ndarray, reach: float) -> None:
        """Pulls the horizon of the robot back before the first point of its path within reach of body
        that is also closer to it than the robot's own point."""
        reference, stage_pass = agv.reference, agv.stage_pass
        here = float(reference.path_s(agv.state.reference_s))
        ahead = (reference.sample_path_s >= here) & (reference.sample_path_s <= agv.horizon_s)
        path_s = reference.sample_path_s[ahead]
        if not len(path_s):
            return
        distance = np.hypot(*(reference.path_points[ahead] - body).T)
        closer = np.flatnonzero(distance < min(reach, distance[0]))
        if not len(closer):
            return
        braking = stage_pass.speed_profile.stopping_point(stage_pass.target_s, stage_pass.target_v)
        agv.horizon_s = min(agv.horizon_s, max(path_s[closer[0] - 1], float(reference.path_s(braking))))
