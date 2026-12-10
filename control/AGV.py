import math

import matplotlib.patches as patches
from control.RobotProfile import RobotProfile
from control.RobotState import RobotState
from control.StagePassControl import StagePassControl
from control.RobotMotionControl import RobotMotionControl
from control.PathCoordinate import PathCoordinate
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
        self.path_lengths = []
        self.coord = PathCoordinate([])
        # Furthest s the net supervisor permits; unlimited when the robots are not coordinated
        self.horizon_s: float = math.inf

        self.state = RobotState(agv_id, profile.radius, profile.reference_speed, profile.reference_acceleration)
        self.stage_pass = StagePassControl(self)
        self.motion_controller = RobotMotionControl(self)

        self.render = patches.Circle(self.marked_states[0], self.radius, color=self.color)

    def __str__(self):
        return f"AGV: marked_states: {self.marked_states}, radius: {self.radius}, color: {self.color}, path_color: {self.path_color}"
    
    def init_path_lengths(self):
        self.path_lengths = []
        for curve_verts in self.path:
            length = self.calculate_bezier_length(curve_verts)
            self.path_lengths.append(length)
        self.coord = PathCoordinate(self.path_lengths)

    def get_s(self) -> float:
        return self.coord.s(self.state.current_curve_idx, self.state.current_t)
    
    def add_sector_to_curve(self, curve_idx, sector):
        if curve_idx not in self.path_sectors:
            self.path_sectors[curve_idx] = []
        self.path_sectors[curve_idx].append(sector)

    def update_position(self, new_t, curve_idx):
        self.state.current_t = new_t
        self.state.current_curve_idx = curve_idx

    def calculate_bezier_length(self, verts, n=20):
        cpts = [np.array(v) for v in verts]
        ts = np.linspace(0, 1, n)
        pts = np.array([self._eval_bezier(cpts, t) for t in ts])
        dist = np.sqrt(np.sum(np.diff(pts, axis=0)**2, axis=1))
        return np.sum(dist)

    @staticmethod
    def _eval_bezier(pts, t):
        p0, p1, p2 = pts
        return (1-t)**2*p0 + 2*(1-t)*t*p1 + t**2*p2

    def get_current_curve_length(self, idx):
        return self.path_lengths[idx] if idx < len(self.path_lengths) else 1.0

    def get_render_pos(self) -> np.ndarray:
        if not self.path:
            return np.array(self.marked_states[0], dtype=float)
        p0, p1, p2 = map(np.array, self.path[self.state.current_curve_idx])
        t = self.state.current_t
        return (1 - t)**2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2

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
        distance = v_actual * dt
        room = max(0.0, self.horizon_s - self.get_s())
        if distance >= room:
            distance = room
            self.motion_controller.current_velocity = 0.0

        L = self.get_current_curve_length(self.state.current_curve_idx)
        if L > 0:
            delta_t = distance / L
        else:
            delta_t = 0.0

        self.state.current_t += delta_t

        if self.state.current_t >= 1.0:
            next_curve_idx = self.state.current_curve_idx + 1

            if next_curve_idx >= len(self.path):
                self.state.current_t = 1.0
                self.state.status = "finished"
            else:
                self.state.current_t = 0.0
                self.state.current_curve_idx = next_curve_idx

    def reset(self):
        self.state.reset()
        self.motion_controller.reset()
        self.stage_pass.reset()
        self.horizon_s = math.inf
