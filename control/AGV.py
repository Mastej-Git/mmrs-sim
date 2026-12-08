import matplotlib.patches as patches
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
            radius: float,
            max_v: float,
            max_a: float,
            color: str, 
            path_color: str
        ):
        self.id = agv_id
        self.marked_states = marked_states
        self.orientation = orientation
        self.radius = radius
        self.color = color
        self.path_color = path_color
        self.t = 0.0

        self.path = []
        # Curves at whose end the robot keeps its speed (inner joints of a bypass)
        self.smooth_joints: set[int] = set()
        self.path_sectors = {}
        self.path_lengths = []
        self.coord = PathCoordinate([])
        # Global coordinate s past which a held resource is no longer needed
        self.resource_exit_s: dict[str, float] = {}
        # Furthest s the net supervisor permits; None when another supervisor drives the robot
        self.horizon_s: float | None = None

        self.state = RobotState(agv_id, radius, max_v, max_a)
        self.stage_pass = StagePassControl(self)
        self.motion_controller = RobotMotionControl(self)

        self.render = patches.Circle(self.marked_states[0], self.radius, color=self.color)

        # Bezier-arc bypass state (set/cleared by StageTransitionControl)
        self.bypass_active: bool = False
        self.bypass_reconnect: bool = False      # set True by step() when arc is done
        self.bypass_virtual_stopped: bool = False  # set by virtual-radius collision check
        self.bypass_t: float = 0.0               # arc-length fraction along bypass [0, 1]
        self.bypass_curve: list | None = None    # [[seg1 4pts], [seg2 4pts]]
        self.bypass_curve_length: float = 0.0    # total arc length of both segments
        self.bypass_split: float = 0.5           # bypass_t value at which seg1 → seg2
        self.bypass_reconnect_t: float = 0.0     # t on original curve after bypass
        self.bypass_reconnect_ci: int = 0

    def __str__(self):
        return f"AGV: marked_states: {self.marked_states}, radius: {self.radius}, color: {self.color}, path_color: {self.path_color}"
    
    def get_current_curve_sectors(self):
        return self.path_sectors.get(self.state.current_curve_idx, [])
    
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
        self.t = new_t
        self.state.current_t = new_t
        self.state.current_curve_idx = curve_idx

    def _precompute_lengths(self):
        lengths = []
        for verts in self.path:
            lengths.append(self.calculate_bezier_length(verts))
        return lengths

    def calculate_bezier_length(self, verts, n=20):
        cpts = [np.array(v) for v in verts]
        ts = np.linspace(0, 1, n)
        pts = np.array([self._eval_bezier(cpts, t) for t in ts])
        dist = np.sqrt(np.sum(np.diff(pts, axis=0)**2, axis=1))
        return np.sum(dist)

    @staticmethod
    def _eval_bezier(pts, t):
        """Evaluate quadratic (3 pts) or cubic (4 pts) Bezier at t."""
        if len(pts) == 4:
            p0, p1, p2, p3 = pts
            return (1-t)**3*p0 + 3*(1-t)**2*t*p1 + 3*(1-t)*t**2*p2 + t**3*p3
        p0, p1, p2 = pts
        return (1-t)**2*p0 + 2*(1-t)*t*p1 + t**2*p2

    def get_current_curve_length(self, idx):
        return self.path_lengths[idx] if idx < len(self.path_lengths) else 1.0

    def get_render_pos(self) -> np.ndarray:
        """Current XY position: bypass arc when bypassing, else Bezier curve position."""
        if self.bypass_active and self.bypass_curve is not None:
            seg1, seg2 = self.bypass_curve
            split = self.bypass_split
            if self.bypass_t <= split:
                t_local = self.bypass_t / split if split > 1e-9 else 0.0
                cpts = [np.array(v) for v in seg1]
            else:
                t_local = (self.bypass_t - split) / (1.0 - split) if split < 1.0 - 1e-9 else 1.0
                cpts = [np.array(v) for v in seg2]
            return self._eval_bezier(cpts, min(t_local, 1.0))
        if not self.path:
            return np.array(self.marked_states[0], dtype=float)
        p0, p1, p2 = map(np.array, self.path[self.state.current_curve_idx])
        t = self.state.current_t
        return (1 - t)**2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2

    def step(self, dt):
        # ------------------------------------------------------------------ #
        # Bypass mode: follow the temporary Bezier arc around the obstacle    #
        # ------------------------------------------------------------------ #
        if self.bypass_active and self.bypass_curve is not None:
            if self.bypass_virtual_stopped:
                # Smoothly decelerate until the virtual-radius collision clears
                self.motion_controller.compute_velocity(0.0, dt)
                return

            L = self.bypass_curve_length
            remaining = max(0.0, (1.0 - self.bypass_t) * L)

            # Trapezoidal braking to the end of the bypass arc
            brake_v = np.sqrt(max(0.0, 2.0 * self.state.max_a * remaining))
            v_target = min(self.state.max_v, brake_v)

            # Temporarily force "running" so the motion controller accelerates
            saved_status = self.state.status
            self.state.status = "running"
            v_actual = self.motion_controller.compute_velocity(v_target, dt)
            self.state.status = saved_status

            if L > 0:
                self.bypass_t += (v_actual * dt) / L
            self.bypass_t = min(self.bypass_t, 1.0)

            if self.bypass_t >= 1.0 - 1e-9:
                self.bypass_reconnect = True
            return

        if not self.path:
            return
        
        if self.state.current_curve_idx >= len(self.path) - 1 and self.state.current_t >= 1.0:
            self.state.status = "finished"
            self.state.current_t = 1.0
            self.t = 1.0
            return
        
        if self.state.status == "finished":
            return

        # Yield to a bypassing robot that has priority (virtual-radius check sets
        # this flag on the default-path robot once the bypasser is >= 50% along
        # its path). Decelerate smoothly to a stop until the conflict clears.
        if self.bypass_virtual_stopped:
            self.motion_controller.compute_velocity(0.0, dt)
            return

        v_target = self.stage_pass.get_setpoint()
        v_actual = self.motion_controller.compute_velocity(v_target, dt)
        distance = v_actual * dt
        if self.horizon_s is not None:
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
        self.t = self.state.current_t
        
        if self.state.current_t >= 1.0:
            next_curve_idx = self.state.current_curve_idx + 1

            if next_curve_idx >= len(self.path):
                self.state.current_t = 1.0
                self.t = 1.0
                self.state.status = "finished"
            else:
                # Block transition if next curve opens with unowned collision sectors;
                # under the net supervisor the horizon already limits the motion
                blocked = self.horizon_s is None and any(
                    not s.is_private and s.t_l[0] <= 1e-9
                    and not all(r in self.state.PH for r in s.resource_ids)
                    for s in self.path_sectors.get(next_curve_idx, [])
                )
                if blocked:
                    self.state.current_t = 1.0
                    self.t = 1.0
                else:
                    self.state.current_t = 0.0
                    self.t = 0.0
                    self.state.current_curve_idx = next_curve_idx


    def reset(self):
        self.t = 0.0
        self.state.current_t = 0.0
        self.state.current_curve_idx = 0
        self.state.status = "running"
        self.state.R = set()
        self.state.PH = set()
        self.motion_controller.reset()
        self.stage_pass.reset()
        self.horizon_s = None
        self.bypass_active = False
        self.bypass_reconnect = False
        self.bypass_virtual_stopped = False
        self.bypass_t = 0.0
        self.bypass_curve = None
        self.bypass_curve_length = 0.0
        self.bypass_split = 0.5
        self.bypass_reconnect_t = 0.0
        self.bypass_reconnect_ci = 0
