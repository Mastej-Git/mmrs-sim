import matplotlib.patches as patches
from control.RobotState import RobotState
from control.StagePassControl import StagePassControl
from control.RobotMotionControl import RobotMotionControl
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
        self.path_sectors = {}
        self.path_lengths = []

        self.state = RobotState(agv_id, radius, max_v, max_a)
        self.stage_pass = StagePassControl(self)
        self.motion_controller = RobotMotionControl(self)

        self.render = patches.Circle(self.marked_states[0], self.radius, color=self.color)

        # Bezier-arc bypass state (set/cleared by StageTransitionControl)
        self.bypass_active: bool = False
        self.bypass_reconnect: bool = False     # set True by step() when arc is done
        self.bypass_virtual_stopped: bool = False  # set by virtual-radius collision check
        self.bypass_t: float = 0.0              # parameter along bypass arc [0, 1]
        self.bypass_curve: list | None = None   # [P0, P1, P2] temporary Bezier arc
        self.bypass_curve_length: float = 0.0
        self.bypass_reconnect_t: float = 0.0    # t on original curve after bypass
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
        p0, p1, p2 = map(np.array, verts)
        pts = []
        for t in np.linspace(0, 1, n):
            pt = (1 - t)**2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2
            pts.append(pt)
        pts = np.array(pts)
        dist = np.sqrt(np.sum(np.diff(pts, axis=0)**2, axis=1))
        return np.sum(dist)
    
    def get_current_curve_length(self, idx):
        return self.path_lengths[idx] if idx < len(self.path_lengths) else 1.0

    def get_render_pos(self) -> np.ndarray:
        """Current XY position: bypass arc when bypassing, else Bezier curve position."""
        if self.bypass_active and self.bypass_curve is not None:
            p0, p1, p2 = map(np.array, self.bypass_curve)
            t = self.bypass_t
            return (1 - t)**2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2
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

        v_target = self.stage_pass.get_setpoint()
        v_actual = self.motion_controller.compute_velocity(v_target, dt)
        
        L = self.get_current_curve_length(self.state.current_curve_idx)
        if L > 0:
            delta_t = (v_actual * dt) / L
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
                # Block transition if next curve opens with unowned collision sectors
                blocked = any(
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
        self.bypass_active = False
        self.bypass_reconnect = False
        self.bypass_virtual_stopped = False
        self.bypass_t = 0.0
        self.bypass_curve = None
        self.bypass_curve_length = 0.0
        self.bypass_reconnect_t = 0.0
        self.bypass_reconnect_ci = 0
