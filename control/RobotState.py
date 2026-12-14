class RobotState:

    def __init__(self, robot_id, radius, max_v, max_a):
        self.id = robot_id
        self.radius = radius
        self.max_v = max_v
        self.max_a = max_a

        # Arc length of the robot along its reference
        self.reference_s = 0.0
        # Largest distances of the robot from its reference and from its path so far, the latest ones of
        # its pose estimate, which control acts on, and its latest true one from its path
        self.max_reference_error = 0.0
        self.max_path_error = 0.0
        self.reference_error = 0.0
        self.path_error = 0.0
        self.true_path_error = 0.0
        self.current_t = 0.0
        self.current_curve_idx = 0
        self.status = "running"

        self.R = set()
        self.PH = set()

    def reset(self):
        self.reference_s = 0.0
        self.max_reference_error = 0.0
        self.max_path_error = 0.0
        self.reference_error = 0.0
        self.path_error = 0.0
        self.true_path_error = 0.0
        self.current_t = 0.0
        self.current_curve_idx = 0
        self.status = "running"
        self.R = set()
        self.PH = set()
