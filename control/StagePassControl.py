import math

from control.MMRSNet import POSITION_EPS
from control.SpeedProfile import SpeedProfile


class StagePassControl:
    """Plans the motion of the robot along its reference from the supervisor state: as fast as its
    speed profile lets it, always able to stop at the permitted horizon, robot.horizon_s mapped from
    the path coordinate onto the reference, and no faster than robot.speed_cap. RobotMotionControl
    steers the robot after the plan.
    """

    def __init__(self, robot):
        self.robot = robot
        # Arc length along the reference and speed planned for the robot
        self.target_s = 0.0
        self.target_v = 0.0
        # Time left of a turn in place at a stop of the reference
        self.turning = 0.0
        self._profile = None
        self._limit = None

    @property
    def speed_profile(self) -> SpeedProfile:
        reference = self.robot.reference
        if self._profile is None or self._profile[0] is not reference:
            self._profile = (reference, SpeedProfile(reference, self.robot.profile))
        return self._profile[1]

    def horizon(self) -> float:
        """Arc length along the reference up to which the robot may move."""
        horizon_s = self.robot.horizon_s
        return math.inf if math.isinf(horizon_s) else float(self.robot.reference.reference_s(horizon_s))

    def advance(self, dt: float) -> float:
        """Moves the plan on by dt and returns the speed along the reference at which the robot is to
        move over dt: the one of the plan, changed by what makes up the lag of the robot behind the
        plan within dt or, if that is faster, by the speed from which the acceleration the plan leaves
        to feedback just stops the robot at the plan. A plan at a stop waits for the robot to reach it."""
        robot = self.robot
        s, start = robot.state.reference_s, self.target_s
        if robot.state.status in ("iddling", "finished") or (self.turning > 0 and s < start - POSITION_EPS):
            self.target_v = 0.0
        else:
            profile, horizon = self.speed_profile, self.horizon()
            if self._limit is None or self._limit[0] is not profile or self._limit[1] != horizon:
                self._limit = (profile, horizon, profile.limit(horizon))
            self.target_s, self.target_v, self.turning = profile.advance(start, self.target_v, dt, self._limit[2],
                                                                         self.turning, robot.speed_cap)
        lag = start - s
        spare = robot.profile.max_acceleration - robot.profile.reference_acceleration
        return (self.target_s - start) / dt + math.copysign(min(abs(lag) / dt, math.sqrt(2 * spare * abs(lag))), lag)

    def remaining_turn(self) -> float | None:
        """Signed angle the plan still turns in place at a stop, None when it does not turn."""
        return self.speed_profile.remaining_turn(self.target_s, self.turning) if self.turning > 0 else None

    def reset(self):
        self.target_s = 0.0
        self.target_v = 0.0
        self.turning = 0.0
        self._limit = None
