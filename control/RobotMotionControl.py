import math


class RobotMotionControl:
    """Steers the robot along its reference with Samson's path following law.

    At the reference point closest to the robot, at arc length s, with curvature k, the robot is d to
    the left of the reference and its heading differs from the reference one by e. Moving its closest
    point at the speed p that StagePassControl sets, it drives at
        v = p (1 - k d) / cos e
    and steers the curvature
        c = k' cos e / (1 - k d) - k2 d sin(e) / e - k3 sign(v) e,
    omega = c v, k' the curvature of the reference halfway through the step. Then d²/2 + e²/(2 k2)
    never grows (Samson, 1995) and for small errors d decays with the distance travelled as a critically
    damped oscillator, k2 = 1/L², k3 = 2/L for L = CONVERGENCE_LENGTH. The law depends on the path and
    not on time, so where the wheels or the turn rate cannot follow, the robot slows down along c.
    At a stop of the reference the robot turns in place to the heading of the plan. The robot knows its
    pose only from its localization, its speeds from its wheels.
    """

    CONVERGENCE_LENGTH = 0.1

    def __init__(self, robot):
        self.robot = robot
        self.current_velocity = 0.0

    def follow(self, progress: float, turn: float | None, dt: float) -> None:
        """Steers the robot over dt so that its closest point on the reference moves at the speed
        progress; standing at a stop, turns it to the heading turn short of the one after the stop."""
        robot = self.robot
        reference, plant, pose, s = robot.reference, robot.plant, robot.pose, robot.state.reference_s
        if turn is not None and progress <= 0:
            heading = reference.frame(s)[2] - turn
            plant.apply(0.0, math.remainder(heading - pose.heading, math.tau) / dt, dt)
        else:
            x, y, heading, curvature = reference.frame(s)
            d = math.cos(heading) * (pose.y - y) - math.sin(heading) * (pose.x - x)
            e = math.remainder(pose.heading - heading, math.tau)
            v = progress * (1 - curvature * d) / math.cos(e)
            gain, ahead = 1 / self.CONVERGENCE_LENGTH, reference.frame(s + progress * dt / 2)[3]
            steering = (ahead * math.cos(e) / (1 - curvature * d)
                        - gain ** 2 * d * (math.sin(e) / e if e else 1.0) - 2 * gain * (e if v >= 0 else -e))
            # Over the step the robot turns relative to the reference by twice this
            turn = (steering * v - ahead * progress) * dt / 2
            v = progress * (1 - curvature * d) / (math.cos(e + turn) * (math.sin(turn) / turn if turn else 1.0))
            v = self._feasible(v, steering, dt)
            plant.apply(v, steering * v, dt)
        self.current_velocity = plant.v

    def _feasible(self, v: float, steering: float, dt: float) -> float:
        """Speed nearest to v at which the robot steering the curvature keeps its wheels and turn rate
        within their limits; v if there is none."""
        profile, plant = self.robot.profile, self.robot.plant
        half = profile.wheel_separation / 2
        top = profile.max_wheel_speed / (1 + half * abs(steering))
        if steering:
            top = min(top, profile.max_angular_speed / abs(steering))
        low, high = -top, top
        change = profile.max_acceleration * dt
        for side in (1.0, -1.0):
            factor = 1 + side * half * steering
            if factor:
                wheel = plant.v + side * half * plant.omega
                bounds = ((wheel - change) / factor, (wheel + change) / factor)
                low, high = max(low, min(bounds)), min(high, max(bounds))
        return min(max(v, low), high) if low <= high else v

    def reset(self):
        self.current_velocity = 0.0
