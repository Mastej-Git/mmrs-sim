import math

from control.RobotProfile import RobotProfile


class DifferentialDrive:
    """Kinematic model of a differential-drive robot, its pose (x, y, heading).

    The robot drives at the linear and angular speed commanded for a step as far as its actuators
    let it: each wheel at most at the maximum wheel speed and changing it at most at the maximum
    acceleration, the robot turning at most at the maximum angular speed. Over the step it moves
    exactly along the circular arc of the speeds it reaches, v and omega.
    """

    def __init__(self, profile: RobotProfile, x: float, y: float, heading: float):
        self.profile = profile
        self.x, self.y, self.heading = x, y, heading
        self.v = 0.0
        self.omega = 0.0

    def apply(self, v: float, omega: float, dt: float) -> None:
        profile = self.profile
        half = profile.wheel_separation / 2
        omega = min(max(omega, -profile.max_angular_speed), profile.max_angular_speed)
        change = profile.max_acceleration * dt
        wheels = []
        for side in (1.0, -1.0):
            current = self.v + side * half * self.omega
            wheel = min(max(v + side * half * omega, current - change), current + change)
            wheels.append(min(max(wheel, -profile.max_wheel_speed), profile.max_wheel_speed))
        self.v, self.omega = (wheels[0] + wheels[1]) / 2, (wheels[0] - wheels[1]) / (2 * half)

        turn = self.omega * dt / 2
        chord = self.v * dt * (math.sin(turn) / turn if abs(turn) > 1e-6 else 1 - turn * turn / 6)
        self.x += chord * math.cos(self.heading + turn)
        self.y += chord * math.sin(self.heading + turn)
        self.heading += 2 * turn
