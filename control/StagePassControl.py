import math

from control.SpeedProfile import SpeedProfile


class StagePassControl:
    """Sets the motion of the robot along its reference from the supervisor state: as fast as its
    speed profile lets it, always able to stop at the permitted horizon, robot.horizon_s mapped from
    the path coordinate onto the reference.
    """

    def __init__(self, robot):
        self.robot = robot
        self.target_v = 0.0
        self._profile = None
        self._limit = None
        # Time left of a turn in place at a stop of the reference
        self._turning = 0.0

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

    def advance(self, dt: float) -> tuple[float, float]:
        """Arc length along the reference and speed the robot reaches after dt."""
        s = self.robot.state.reference_s
        if self.robot.state.status in ("iddling", "finished"):
            self.target_v = 0.0
            return s, 0.0
        profile, horizon = self.speed_profile, self.horizon()
        if self._limit is None or self._limit[0] is not profile or self._limit[1] != horizon:
            self._limit = (profile, horizon, profile.limit(horizon))
        s, self.target_v, self._turning = profile.advance(s, self.robot.motion_controller.current_velocity, dt,
                                                          self._limit[2], self._turning)
        return s, self.target_v

    def reset(self):
        self.target_v = 0.0
        self._limit = None
        self._turning = 0.0
