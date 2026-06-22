from PyQt5.QtCore import QTimer, Qt
import matplotlib as mpl
mpl.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.path import Path
from matplotlib.colors import to_rgba
import matplotlib.patches as patches
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
from control.StageTransitionControl import StageTransitionControl


class Visualizer(FigureCanvas):
    
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        fig = Figure(figsize=(width, height), dpi=dpi)
        self.ax = fig.add_subplot(111)
        super().__init__(fig)

        self.simulation_f = False

        self.supervisor = StageTransitionControl()
        self.visual_agvs_list = []
        self.visual_agv_labels_list = []

        self.t = []
        self.path_idx = []

        self.draw_square_grid(32)
        self.set_axis_limits(32)

        self._drawn_elements = {
            "mstates": [],
            'curves': [],
            'points': [],
            'lines': [],
            'csectors': [],
            'bypass_arcs': [],
            'map': None,
            'voronoi': None
        }
        self.curve_list = []

        self.map_data = None
        self.voronoi_skeleton = None
        self.distance_field = None

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_position_forward)

        self.setFocusPolicy(Qt.StrongFocus)
        self.setFocus()

    def start_moving(self) -> None:
        self.timer.start(50)

    def load_agvs_t(self) -> None:
        self.t = list(0.0 for _ in range(len(self.supervisor.agvs)))
        self.path_idx = list(0 for _ in range(len(self.supervisor.agvs)))

    def bezier_point(self, t: float, verts: list[tuple[int, int]]) -> tuple[float, float]:
        return (
            (1 - t) ** 2 * np.array(verts[0])
            + 2 * (1 - t) * t * np.array(verts[1])
            + t ** 2 * np.array(verts[2])
        )

    def draw_square_grid(self, size: int = 10) -> None:
        for x in range(-10, size + 1):
            self.ax.axhline(x, color="#AAAAAA", linewidth=0.5)
            self.ax.axvline(x, color="#AAAAAA", linewidth=0.5)

    def set_axis_limits(self, size: int) -> None:
        self.ax.set_xlim(0, size)
        self.ax.set_ylim(0, size)
        self.ax.set_aspect("equal")

    def set_map(self, map_data: np.ndarray):
        self.map_data = map_data

    def draw_map(self, cmap: str = 'gray_r', alpha: float = 1.0) -> None:
        if self.map_data is None:
            return
        
        if self._drawn_elements['map'] is not None:
            self._drawn_elements['map'].remove()
        
        height, width = self.map_data.shape
        img = self.ax.imshow(
            self.map_data,
            cmap=cmap,
            alpha=alpha,
            origin='upper',
            extent=[0, width, 0, height],
            zorder=0
        )
        self._drawn_elements['map'] = img
        
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(0, height)
        self.ax.set_aspect('equal')

    def remove_map(self) -> None:
        if self._drawn_elements['map'] is not None:
            self._drawn_elements['map'].remove()
            self._drawn_elements['map'] = None

    def generate_voronoi(self) -> np.ndarray:
        if self.map_data is None:
            raise ValueError("No map loaded. Call load_map() first.")
        
        free_space = (self.map_data == 0).astype(np.uint8)
        self.distance_field = distance_transform_edt(free_space)        
        self.voronoi_skeleton = skeletonize(free_space).astype(np.uint8)
        
        return self.voronoi_skeleton, self.distance_field

    def draw_voronoi(self, color: str = '#00FFFF', alpha: float = 0.8) -> None:

        if self.voronoi_skeleton is None:
            return
        self.remove_voronoi()
        
        height, width = self.voronoi_skeleton.shape
        rgba_color = to_rgba(color, alpha)

        voronoi_rgba = np.zeros((height, width, 4))
        skeleton_mask = self.voronoi_skeleton == 1
        voronoi_rgba[skeleton_mask] = rgba_color
        
        img = self.ax.imshow(
            voronoi_rgba,
            origin='upper',
            extent=[0, width, 0, height],
            zorder=1
        )
        self._drawn_elements['voronoi'] = img

    def remove_voronoi(self) -> None:
        if self._drawn_elements['voronoi'] is not None:
            self._drawn_elements['voronoi'].remove()
            self._drawn_elements['voronoi'] = None

    def draw_distance_field(self, cmap: str = 'viridis', alpha: float = 0.5) -> None:
        if self.distance_field is None:
            self.generate_voronoi()
        
        height, width = self.distance_field.shape
        masked_distance = np.ma.masked_where(self.map_data == 1, self.distance_field)
        
        img = self.ax.imshow(
            masked_distance,
            cmap=cmap,
            alpha=alpha,
            origin='upper',
            extent=[0, width, 0, height],
            zorder=0
        )
        self._drawn_elements['map'] = img

    def draw_curve(self, i: int) -> None:
        for path in self.supervisor.agvs[i].path:
            codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3]
            path_draw = Path(path, codes)

            patch = patches.PathPatch(path_draw, facecolor="none", lw=2, edgecolor=self.supervisor.agvs[i].path_color)
            self.ax.add_patch(patch)
            self._drawn_elements['curves'].append(patch)

    def remove_curves(self) -> None:
        for curve in self._drawn_elements['curves']:
            curve.remove()
        self._drawn_elements['curves'].clear()

    def draw_add_lines(self, i: int) -> None:
        for positions in self.supervisor.agvs[i].path:
            x, y = zip(*positions)
            line, = self.ax.plot(x, y, "ro--")
            self._drawn_elements['lines'].append(line)

    def remove_lines(self) -> None:
        for line in self._drawn_elements['lines']:
            line.remove()
        self._drawn_elements['lines'].clear()

    def draw_marked_states(self) -> None:
        for agv in self.supervisor.agvs:
            for marked_state in agv.marked_states:
                point = patches.Circle(marked_state, 0.1, color=agv.path_color, zorder=3)
                self._drawn_elements['mstates'].append(point)
                self.ax.add_patch(point)

    def draw_middle_points(self, i: int) -> None:
        for p in self.supervisor.agvs[i].path:
            point = patches.Circle(p[1], 0.1, color="#EADA62", zorder=4)
            self.ax.add_patch(point)
            self._drawn_elements['points'].append(point)

    def remove_middle_points(self) -> None:
        for middle_point in self._drawn_elements['points']:
            middle_point.remove()
        self._drawn_elements['points'].clear()

    def draw_sector_on_curve(self, verts, t_l: float, t_u: float) -> None:
        if t_u <= t_l:
            return
        ts = np.linspace(max(0.0, t_l), min(1.0, t_u), 80)
        pts = np.array([self.bezier_point(t, verts) for t in ts])
        csector, = self.ax.plot(pts[:, 0], pts[:, 1], color="#FF4136", linewidth=6.0, alpha=0.6, solid_capstyle='round', zorder=5)
        self._drawn_elements['csectors'].append(csector)

    def draw_coll_sectors(self) -> None:
        self.remove_coll_sectors()
        for agv in self.supervisor.agvs:
            for curve_idx, sectors in agv.path_sectors.items():
                verts = agv.path[curve_idx]
                for sector in sectors:
                    if not sector.is_private:
                        self.draw_sector_on_curve(verts, sector.t_l[0], sector.t_u[0])
                    # print(sector)

    def draw_next_coll_sector(self, numb_of_sect) -> None:
        self.remove_coll_sectors()
        i = 0
        print("================================")
        for agv in self.supervisor.agvs:
            for curve_idx, sectors in agv.path_sectors.items():
                verts = agv.path[curve_idx]
                for sector in sectors:
                    if sector.is_private:
                        continue
                    if i == numb_of_sect:
                        return
                    self.draw_sector_on_curve(verts, sector.t_l[0], sector.t_u[0])
                    print(sector)
                    i += 1
                    # print(sector)

    def remove_coll_sectors(self) -> None:
        for csector in self._drawn_elements['csectors']:
            csector.remove()
        self._drawn_elements['csectors'].clear()

    def draw_one_coll_sector(self) -> None:
        sec1, sec2 = self.supervisor.col_sectors[0]
        self.draw_sector_on_curve(sec1.addresses[0], sec1.t_l[0], sec1.t_u[0])
        self.draw_sector_on_curve(sec2.addresses[1], sec2.t_l[0], sec2.t_u[0])
        self.supervisor.col_sectors.pop(0)

    def draw_agents(self, i: int, add_id: bool) -> None:

        agv = patches.Circle(
            self.supervisor.agvs[i].marked_states[0],
            self.supervisor.agvs[i].radius,
            color=self.supervisor.agvs[i].color,
            zorder=4
        )
        self.visual_agvs_list.append(agv)
        self.ax.add_patch(self.visual_agvs_list[i])

        if add_id:
            center = self.supervisor.agvs[i].marked_states[0]
            text = self.ax.text(
                center[0], center[1], 
                str(self.supervisor.agvs[i].id),
                ha='center', va='center',
                fontsize=10, fontweight='bold',
                color='white', zorder=4
            )
            self.visual_agv_labels_list.append(text)

    def _draw_bypass_arcs(self) -> None:
        """Redraw bypass arcs for all robots currently in bypass mode."""
        for artist in self._drawn_elements['bypass_arcs']:
            artist.remove()
        self._drawn_elements['bypass_arcs'].clear()

        for agv in self.supervisor.agvs:
            if not agv.bypass_active or agv.bypass_curve is None:
                continue

            seg1, seg2 = agv.bypass_curve  # each is [P0,P1,P2,P3]

            # Draw both cubic segments as dashed arcs
            for seg in (seg1, seg2):
                codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]
                arc_patch = patches.PathPatch(
                    Path(seg, codes),
                    facecolor="none",
                    lw=2.5,
                    edgecolor=agv.path_color,
                    linestyle="--",
                    zorder=6,
                )
                self.ax.add_patch(arc_patch)
                self._drawn_elements['bypass_arcs'].append(arc_patch)

            # Control polygon: P0, P1, P2, Pm, Q1, Q2, P3 (7 unique points)
            ctrl_pts = seg1 + seg2[1:]   # Pm is seg1[3] == seg2[0]; skip the duplicate
            ctrl_line, = self.ax.plot(
                [p[0] for p in ctrl_pts],
                [p[1] for p in ctrl_pts],
                color=agv.path_color, lw=0.8, linestyle=":", alpha=0.5, zorder=5,
            )
            self._drawn_elements['bypass_arcs'].append(ctrl_line)

            # Markers: circles at path endpoints (P0, P3) and Pm; squares at inner handles
            marker_spec = [
                (seg1[0], 'o'),   # P0
                (seg1[1], 's'),   # P1
                (seg1[2], 's'),   # P2
                (seg1[3], 'D'),   # Pm — diamond for the lateral peak
                (seg2[1], 's'),   # Q1
                (seg2[2], 's'),   # Q2
                (seg2[3], 'o'),   # P3
            ]
            for pt, marker in marker_spec:
                dot, = self.ax.plot(
                    pt[0], pt[1],
                    marker=marker, color=agv.path_color, markersize=5, zorder=7,
                )
                self._drawn_elements['bypass_arcs'].append(dot)

    def update_position_forward(self) -> None:
        dt = 0.05
        self.supervisor.step_all(dt)

        for i, agv in enumerate(self.supervisor.agvs):
            self.t[i] = agv.state.current_t
            self.path_idx[i] = agv.state.current_curve_idx
            self.visual_agvs_list[i].center = tuple(agv.get_render_pos())

        if self.supervisor.all_finished():
            self.timer.stop()
            self.simulation_f = False
            self.supervisor.print_collision_summary()

        self._draw_bypass_arcs()

        # for res_id, res_obj in self.supervisor.ram.global_resources.items():
        #     if len(res_obj.priority_list) > 0:
        #         print(f"Zasób {res_id} zajęty przez: {res_obj.priority_list}")

        self.draw()

    # def update_position_forward(self) -> None:
    #     for i in range(len(self.supervisor.agvs)):
    #         agv = self.supervisor.agvs[i]
    #         if agv.state.status == "finished":
    #             continue

    #         self.t[i] += 0.01
    #         if self.t[i] > 1.0:
    #             self.t[i] = 0.0
    #             self.path_idx[i] += 1
    #             if self.path_idx[i] >= len(agv.path):
    #                 agv.state.status = "finished"
    #                 continue

    #         new_center = self.bezier_point(self.t[i], agv.path[self.path_idx[i]])
    #         self.visual_agvs_list[i].center = new_center
    #         # self.visual_agv_labels_list[i].set_position(new_center)

    #     self.draw()

    def _reset_agv_visuals(self) -> None:
        for i, agv in enumerate(self.supervisor.agvs):
            self.t[i] = 0.0
            self.path_idx[i] = 0
            if agv.path:
                self.visual_agvs_list[i].center = self.bezier_point(0.0, agv.path[0])

    def update_position_back(self) -> None:
        self.timer.stop()
        self.simulation_f = False
        self.supervisor.reset_all()
        self._reset_agv_visuals()
        self.draw()

    def reset_simulation(self) -> None:
        self.timer.stop()
        self.simulation_f = False
        self.supervisor.reset_all()
        self._reset_agv_visuals()
        self.draw()

    def reset_visualizer(self) -> None:
        for agv_patch in self.visual_agvs_list:
            agv_patch.remove()
        self.visual_agvs_list.clear()

        for label in self.visual_agv_labels_list:
            label.remove()
        self.visual_agv_labels_list.clear()

        self.t.clear()
        self.path_idx.clear()

        for key, elem in self._drawn_elements.items():
            if isinstance(elem, list):
                for artist in elem:
                    artist.remove()
                elem.clear()
            elif elem is not None:
                elem.remove()
                self._drawn_elements[key] = None  # fix the no-op bug

        self.curve_list.clear()

        self.map_data = None
        self.voronoi_skeleton = None
        self.distance_field = None

        self.draw()
    
    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Space:
            if self.simulation_f is False:
                self.timer.start(50)
                self.simulation_f = True
            else:
                self.timer.stop()
                self.simulation_f = False

        if event.key() == Qt.Key_Q:
            exit(0)

        elif event.key() == Qt.Key_Right:
            self.update_position_forward()

        elif event.key() == Qt.Key_Left:
            self.update_position_back()

        elif event.key() == Qt.Key_R:
            self.reset_simulation()

