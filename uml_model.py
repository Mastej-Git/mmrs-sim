from plantuml import PlantUML

pl = PlantUML(url='http://www.plantuml.com/plantuml/img/')

uml_code = """
@startuml
skinparam classAttributeIconSize 0

' ===================== UI LAYER =====================

class GUI {
    +visualizer : Visualizer
    +control_panel : ControlPanel
    +yaml_agv_loader : YamlAGVLoader
    +file_dialog : FileDialog
    +tabs : QTabWidget
    +agv_times : dict
    +agv_time_labels : dict
    --
    -_create_tabs_content()
    -_create_time_stats_tab()
    -_init_robot_time_labels()
    -_init_debug_labels()
    -_update_time_display()
    -_start_timing()
    -_stop_timing()
    -_on_run_clicked()
    -_on_pause_clicked()
    -_on_reset_clicked()
    -_on_control_method_changed(method_id)
    -_on_load_agvs_and_map(with_map)
}

class ControlPanel {
    +upper_panel : QFrame
    +btn_run : AnimatedButton
    +btn_pause : AnimatedButton
    +btn_reset : AnimatedButton
    +btn_show_paths : AnimatedButton
    +btn_show_all : AnimatedButton
    +btn_load_agv : AnimatedButton
    +method_group : QButtonGroup
    --
    +selected_control_method() : int
    +assign_btn_connect_fns(fnc_list)
    +assign_control_method_connect_fn(fnc)
}

class AnimatedButton

class Visualizer {
    +supervisor : StageTransitionControl
    +timer : QTimer
    +simulation_f : bool
    +visual_agvs_list : list
    +map_data : ndarray
    +voronoi_skeleton : ndarray
    +distance_field : ndarray
    --
    +load_agvs_t()
    +generate_voronoi() : ndarray
    +draw_map()
    +draw_curve(i)
    +draw_marked_states()
    +draw_coll_sectors()
    +draw_agents(i, add_id)
    +update_position_forward()
    +reset_simulation()
    +reset_visualizer()
}

' ===================== UTILS LAYER =====================

class YamlAGVLoader {
    +load_agvs_yaml(agv_file) : dict
}

class FileDialog {
    +get_file(dir_path) : str
}

' ===================== CONTROL LAYER =====================

enum ControlMethod {
    DEFAULT
    ONLY_OFFLINE
    ONLY_ONLINE
    OFFLINE_DYNAMIC
    NO_COLLISION
}

class StageTransitionControl {
    +agvs : list<AGV>
    +ram : RAM
    +ran_marked_states_gen : RandomMarkedStatesGenerator
    +path_creator : PathGenerator
    +col_det_alg : CollisionSectorDetector
    +off_path_rec : OfflinePathReconfigurator
    +control_method : ControlMethod
    +collision_count : int
    +offline_reconfig_count : int
    +dynamic_reconfig_count : int
    --
    +set_control_method(method)
    +load_agvs(loaded_agvs)
    +trigger_path_creation()
    +prepare_simulation()
    +detec_col_sectors()
    +merge_agv_sectors()
    +global_merge()
    +build_private_sectors()
    +apply_offline_reconfiguration()
    +process_agv_step(agv)
    +step_all(dt)
    +all_finished() : bool
    +reset_all()
    +reset_supervisor()
    -_try_activate_bypass(agv)
    -_check_virtual_collisions()
    -_check_physical_collisions()
    -_break_priority_deadlock()
    -is_state_safe(robot_id, access, release) : bool
}

class RAM {
    +global_resources : dict<id, Resource>
    +private_resources : dict<agv_id, dict>
    --
    +register_collision_pair(res_id, agv1, agv2)
    +register_private_sector(agv_id, curve_idx, sector)
}

class Resource {
    +id
    +paths : tuple
    +priority_list : list
    --
    +get_access(robot_id)
    +release(robot_id)
    +is_first(robot_id) : bool
    +get_position(robot_id) : int
}

class AGV {
    +id : int
    +marked_states : list
    +orientation : tuple
    +radius : float
    +color : str
    +path_color : str
    +path : list
    +path_sectors : dict<int, list<Sector>>
    +path_lengths : list
    +state : RobotState
    +stage_pass : StagePassControl
    +motion_controller : RobotMotionControl
    +bypass_active : bool
    +bypass_curve : list
    --
    +init_path_lengths()
    +add_sector_to_curve(curve_idx, sector)
    +get_current_curve_sectors()
    +get_render_pos() : ndarray
    +step(dt)
    +reset()
}

class RobotState {
    +id
    +radius : float
    +max_v : float
    +max_a : float
    +current_t : float
    +current_curve_idx : int
    +status : str
    +R : set
    +PH : set
    --
    +needs_resources() : list
    +is_inside_owned_sector(sectors) : bool
    +is_inside_any_sector(sectors) : tuple
    +check_for_events(...) : tuple
    +in_private_sector(sectors) : bool
    +reset()
}

class StagePassControl {
    +robot : AGV
    +target_v : float
    +min_speed_ratio : float
    --
    +get_setpoint() : float
    -_compute_adaptive_speed(max_v) : float
    +reset()
}

class RobotMotionControl {
    +robot : AGV
    +current_velocity : float
    --
    +compute_velocity(target_speed, dt) : float
    +reset()
}

class Sector {
    +t_l : tuple
    +t_u : tuple
    +resource_ids : list
    +is_private : bool
    +t_query : float
    +t_critical : float
}

class CollisionSectorDetector {
    +process_curve_pair_multi(...) : tuple
    +merge_sectors(sectors, gap_tolerance) : list
    +get_bezier_aabb(verts, padding) : tuple
    +find_roots_quartic(point, verts, R) : list
    +expand_sector_around_minimum_fast(...) : tuple
}

class PathGenerator {
    +create_path(marked_states, orientation, radius) : list
    +bezier_tangent(t, verts) : tuple
}

class OfflinePathReconfigurator {
    +_path_creator : PathGenerator
    --
    +reconfigure_paths(agvs, ram) : int
    +assign_priorities(agvs, ram)
    -_compute_arrival_times(agvs) : dict
    -_compute_conflicts(agvs, ram, times) : list
    -_find_detour(agv, curve_idx, t_l, t_u, others)
    -_resolve_deadlocks(ram, times)
}

class DynamicPathReconfigurator {
    +length_margin : float
    --
    +plan_two_cubics(P0, P3, obs_center, safe_dist, T0, T3, T_mid) : list
    -_bypass_normal(P0, obs_center, T0) : ndarray
}

class RandomMarkedStatesGenerator {
    +generate_multiple_paths(num_paths, voronoi, distance_field) : list
    +generate_random_marked_states(voronoi, distance_field, ...) : list
}

' ===================== RELATIONSHIPS =====================

' --- Qt base classes (inheritance: BASE <|-- DERIVED) ---
QMainWindow <|-- GUI
FigureCanvas <|-- Visualizer
QWidget <|-- FileDialog

' --- GUI composition (UI layer) ---
GUI *-- Visualizer
GUI *-- ControlPanel
GUI *-- YamlAGVLoader
GUI *-- FileDialog

ControlPanel *-- AnimatedButton

' --- Visualizer owns the supervisor ---
Visualizer *-- StageTransitionControl

' --- Supervisor composition (control core) ---
StageTransitionControl *-- RAM
StageTransitionControl *-- PathGenerator
StageTransitionControl *-- CollisionSectorDetector
StageTransitionControl *-- OfflinePathReconfigurator
StageTransitionControl *-- DynamicPathReconfigurator
StageTransitionControl *-- RandomMarkedStatesGenerator
StageTransitionControl o-- AGV
StageTransitionControl ..> ControlMethod

' --- RAM holds resources and sectors ---
RAM o-- Resource
RAM o-- Sector

' --- AGV composition ---
AGV *-- RobotState
AGV *-- StagePassControl
AGV *-- RobotMotionControl
AGV o-- Sector

' --- Controllers reference their AGV ---
StagePassControl --> AGV
RobotMotionControl --> AGV

' --- Producers / dependencies ---
CollisionSectorDetector ..> Sector : creates
OfflinePathReconfigurator *-- PathGenerator
OfflinePathReconfigurator ..> AGV : detours
YamlAGVLoader ..> AGV : creates
PathGenerator ..> AGV : builds path

@enduml
"""

try:
    image_data = pl.processes(uml_code)
    with open("uml_diagram.png", "wb") as f:
        f.write(image_data)
    print("UML diagram successfully generated as 'uml_diagram.png'!")
except Exception as e:
    print(f"Error generating diagram: {e}")
