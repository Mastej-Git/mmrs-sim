class RobotMotionControl:
    """Moves the robot along its reference as StagePassControl sets it, for now exactly: the robot is
    where the reference is and moves at the set speed, current_velocity."""

    def __init__(self, robot):
        self.robot = robot
        self.current_velocity = 0.0

    def follow(self, reference_s: float, speed: float) -> None:
        self.current_velocity = speed
        self.robot.move_to(reference_s)

    def reset(self):
        self.current_velocity = 0.0
