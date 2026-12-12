import math

import matplotlib.patches as patches
from control import Bezier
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
            path_color: str
        ):
        self.id = agv_id
        self.marked_states = marked_states
        self.orientation = orientation
        self.profile = profile
        self.radius = profile.radius
        self.safety_radius = profile.safety_radius
        self.color = color
        self.path_color = path_color

        self.path = []
        # Curves at whose end the robot keeps its speed (inner joints of a bypass)
        self.smooth_joints: set[int] = set()
        self.path_sectors = {}
        self.coord = PathCoordinate([])
        self._reference = None
        # Furthest s the net supervisor permits; unlimited when the robots are not coordinated
        self.horizon_s: float = math.inf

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

    @property
    def reference(self) -> TubeReference:
        """Reference the motion controller tracks, built for the current path when first needed."""
        if self._reference is None or self._reference[0] is not self.coord:
            self._reference = (self.coord, TubeReference(self.path, self.coord, self.marked_states, self.profile))
        return self._reference[1]

    def reroute(self, path: list, smooth_joints: set[int], coord: PathCoordinate, reference: TubeReference) -> None:
        """Follow a path that is the current one up to the robot and beyond, from where the robot is."""
        s = self.get_s()
        self.path, self.smooth_joints, self.coord = path, smooth_joints, coord
        self._reference = (coord, reference)
        curve_idx, t = coord.locate(s)
        self.update_position(t, curve_idx)

    def get_s(self) -> float:
        return self.coord.s(self.state.current_curve_idx, self.state.current_t)
    
    def add_sector_to_curve(self, curve_idx, sector):
        if curve_idx not in self.path_sectors:
            self.path_sectors[curve_idx] = []
        self.path_sectors[curve_idx].append(sector)

    def update_position(self, new_t, curve_idx):
        self.state.current_t = new_t
        self.state.current_curve_idx = curve_idx

    def get_render_pos(self) -> np.ndarray:
        if not self.path:
            return np.array(self.marked_states[0], dtype=float)
        return Bezier.point(self.path[self.state.current_curve_idx], self.state.current_t)

    def step(self, dt):
        if not self.path:
            return

        if self.state.current_curve_idx >= len(self.path) - 1 and self.state.current_t >= 1.0:
            self.state.status = "finished"
            self.state.current_t = 1.0
            return

        if self.state.status == "finished":
            return

        v_target = self.stage_pass.get_setpoint()
        v_actual = self.motion_controller.compute_velocity(v_target, dt)
        s = self.get_s()
        distance = v_actual * dt
        room = max(0.0, self.horizon_s - s)
        if distance >= room:
            distance = room
            self.motion_controller.current_velocity = 0.0

        if s + distance >= self.coord.total:
            self.update_position(1.0, len(self.path) - 1)
            self.state.status = "finished"
        elif distance > 0.0:
            curve_idx, t = self.coord.locate(s + distance)
            self.update_position(t, curve_idx)

    def reset(self):
        self.state.reset()
        self.motion_controller.reset()
        self.stage_pass.reset()
        self.horizon_s = math.inf
