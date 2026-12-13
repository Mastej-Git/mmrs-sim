import math

import matplotlib.patches as patches
from control import Bezier
from control.DifferentialDrive import DifferentialDrive
from control.MMRSNet import POSITION_EPS
from control.RobotProfile import RobotProfile
from control.RobotState import RobotState
from control.StagePassControl import StagePassControl
from control.RobotMotionControl import RobotMotionControl
from control.PathCoordinate import PathCoordinate
from control.TubeReference import TubeReference
import numpy as np


class AGV:

    def __init__(
            self, 
            agv_id: int, 
            marked_states: list[tuple[int, int]], 
            orientation: tuple[int, int], 
            profile: RobotProfile,
            color: str, 
            path_color: str,
            start_offset: tuple[float, float] = (0.0, 0.0)
        ):
        if not abs(start_offset[1]) < math.pi / 2:
            raise ValueError("the start heading offset must be below a right angle, the robot has to face along its path")
        self.id = agv_id
        self.marked_states = marked_states
        self.orientation = orientation
        self.profile = profile
        self.radius = profile.radius
        self.safety_radius = profile.safety_radius
        self.color = color
        self.path_color = path_color
        # Start of the robot to the left of its path and its heading relative to the path's
        self.start_offset = start_offset

        self.path = []
        self.path_sectors = {}
        self.coord = PathCoordinate([])
        self._reference = None
        self._plant = None
        self._position = None
        # Furthest s the net supervisor permits; unlimited when the robots are not coordinated
        self.horizon_s: float = math.inf
        # Speed along the reference the tube monitor lets the robot plan
        self.speed_cap: float = math.inf

        self.state = RobotState(agv_id, profile.radius, profile.reference_speed, profile.reference_acceleration)
        self.stage_pass = StagePassControl(self)
        self.motion_controller = RobotMotionControl(self)

        self.render = patches.Circle(self.marked_states[0], self.radius, color=self.color)

    def __str__(self):
        return f"AGV: marked_states: {self.marked_states}, radius: {self.radius}, color: {self.color}, path_color: {self.path_color}"
    
    @staticmethod
    def start_heading(marked_states) -> tuple[float, float]:
        """Unit vector from the first marked state towards the next distinct one, the robot's initial heading."""
        start = np.asarray(marked_states[0], dtype=float)
        for state in marked_states[1:]:
            direction = np.asarray(state, dtype=float) - start
            norm = float(np.linalg.norm(direction))
            if norm > 1e-9:
                return float(direction[0]) / norm, float(direction[1]) / norm
        return 1.0, 0.0

    def init_path_lengths(self):
        self.coord = PathCoordinate(self.path)
        self._plant = None
        self._position = None

    @property
    def reference(self) -> TubeReference:
        """Reference the motion controller tracks, built for the current path when first needed."""
        if self._reference is None or self._reference[0] is not self.coord:
            self._reference = (self.coord, TubeReference(self.path, self.coord, self.marked_states, self.profile))
        return self._reference[1]

    @property
    def plant(self) -> DifferentialDrive:
        """Body of the robot, at the start of its reference offset by start_offset, when first needed."""
        if self._plant is None:
            x, y, heading, _ = self.reference.frame(0.0)
            lateral, turn = self.start_offset
            self._plant = DifferentialDrive(self.profile, x - lateral * math.sin(heading),
                                            y + lateral * math.cos(heading), heading + turn)
        return self._plant

    def reroute(self, path: list, coord: PathCoordinate, reference: TubeReference) -> None:
        """Follow a path that is the current one up to the robot and beyond, from where the robot is."""
        old, stage_pass = self.reference, self.stage_pass
        self.path, self.coord = path, coord
        self._reference = (coord, reference)
        stage_pass.target_s = float(reference.reference_s(old.path_s(stage_pass.target_s)))
        self.state.reference_s = float(reference.reference_s(old.path_s(self.state.reference_s)))
        self.locate()

    def get_s(self) -> float:
        return self.coord.s(self.state.current_curve_idx, self.state.current_t)
    
    def add_sector_to_curve(self, curve_idx, sector):
        if curve_idx not in self.path_sectors:
            self.path_sectors[curve_idx] = []
        self.path_sectors[curve_idx].append(sector)

    def update_position(self, new_t, curve_idx):
        self.state.current_t = new_t
        self.state.current_curve_idx = curve_idx

    def locate(self) -> None:
        """Find the robot on its reference, the arc length of its closest point, and on its path, the
        path coordinate matching that point; record how far it is from both. The robot has finished
        when the plan has reached the end and the robot is within the controller tolerance of it."""
        reference, state, plant, stage_pass = self.reference, self.state, self.plant, self.stage_pass
        s = reference.project(plant.x, plant.y, state.reference_s)
        if stage_pass.turning > 0 and s >= stage_pass.target_s - POSITION_EPS:
            # At the corner where two pieces of the reference meet, turning to the next one
            s = stage_pass.target_s
        state.reference_s = s
        self._position = np.array([plant.x, plant.y])
        x, y, _, _ = reference.frame(s)
        error = math.hypot(plant.x - x, plant.y - y)
        end = reference.frame(reference.length)
        if (stage_pass.target_s >= reference.length
                and math.hypot(plant.x - end[0], plant.y - end[1]) <= self.profile.controller_tolerance):
            self.update_position(1.0, len(self.path) - 1)
            state.status = "finished"
        else:
            curve_idx, t = self.coord.locate(float(reference.path_s(s)))
            self.update_position(t, curve_idx)
        path_x, path_y = Bezier.point(self.path[state.current_curve_idx], state.current_t)
        state.path_error = math.hypot(plant.x - path_x, plant.y - path_y)
        state.reference_error = error
        state.max_reference_error = max(state.max_reference_error, error)
        state.max_path_error = max(state.max_path_error, state.path_error)

    def get_render_pos(self) -> np.ndarray:
        if not self.path:
            return np.array(self.marked_states[0], dtype=float)
        if self._position is None:
            self._position = np.array([self.plant.x, self.plant.y])
        return self._position

    def step(self, dt):
        if not self.path or self.state.status == "finished":
            return
        progress = self.stage_pass.advance(dt)
        self.motion_controller.follow(progress, self.stage_pass.remaining_turn(), dt)
        self.locate()

    def reset(self):
        self.state.reset()
        self._plant = None
        self._position = None
        self.motion_controller.reset()
        self.stage_pass.reset()
        self.horizon_s = math.inf
        self.speed_cap = math.inf
