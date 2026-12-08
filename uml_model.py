from plantuml import PlantUML

pl = PlantUML(url='http://www.plantuml.com/plantuml/img/')

uml_code = """
@startuml
skinparam classAttributeIconSize 0

' ===================== UI LAYER =====================

class GUI {
    +theme : StyleSheetLight | StyleSheetDark
    +visualizer : Visualizer
    +supervisor : StageTransitionControl
    +scenario_loader : ScenarioLoader
    +debug_panel : DebugPanel
    +simulation_tab : SimulationTab
    +statistics_tab : StatisticsTab
    +control_panel : ControlPanel
    +show_elements : ShowElementsController
    +tabs : QTabWidget
    --
    -_create_tabs()
    -_create_central_widget()
    -_connect_control_panel()
    -_apply_theme()
    -_on_theme_toggle_clicked()
    -_on_run_clicked()
    -_on_pause_clicked()
    -_on_reset_clicked()
    -_on_all_robots_finished()
    -_on_control_method_changed(method_id)
    -_load_scenario(with_map)
}

class ControlPanel {
    +upper_panel : QFrame
    +btn_theme : QPushButton
    +btn_run : AnimatedButton
    +btn_pause : AnimatedButton
    +btn_reset : AnimatedButton
    +btn_show_paths : AnimatedButton
    +btn_show_all : AnimatedButton
    +btn_load_agv : AnimatedButton
    +method_group : QButtonGroup
    --
    +apply_theme(theme)
    +selected_control_method() : int
    +assign_btn_connect_fns(fnc_list)
    +assign_control_method_connect_fn(fnc)
    +assign_theme_toggle_connect_fn(fnc)
}

class AnimatedButton

class DebugPanel {
    -_supervisor : StageTransitionControl
    -_timer : QTimer
    --
    +init_robot_entries()
    +refresh()
    +print_all_info()
    +apply_theme(theme)
}

class StatisticsTab {
    +all_finished : pyqtSignal
    -_supervisor : StageTransitionControl
    -_display_timer : QTimer
    -_agv_times : dict
    --
    +init_robot_rows()
    +start_timing()
    +stop_timing()
    +reset_timing()
    +apply_theme(theme)
    -_update_time_display()
}

class SimulationTab {
    +visualizer : Visualizer
    +toolbar : NavigationToolbar2QT
    --
    +apply_theme(theme)
}

class ShowElementsController {
    +toggle_paths()
    +toggle_mid_points()
    +toggle_lines()
    +toggle_coll_sectors()
    +show_next_coll_sector()
    +toggle_all()
}

class ScenarioLoader {
    +load(with_map) : bool
    -_load_map(agvs) : bool
}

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

class MapLoader {
    +load_map(file_map) : ndarray
}

' ===================== CONTROL LAYER =====================

enum ControlMethod {
    DEFAULT
    DYNAMIC
    NO_COLLISION
}

class StageTransitionControl {
    +agvs : list<AGV>
    +ram : RAM
    +ran_marked_states_gen : RandomMarkedStatesGenerator
    +path_creator : PathGenerator
    +col_det_alg : CollisionSectorDetector
    +control_method : ControlMethod
    +collision_count : int
    +dynamic_reconfig_count : int
    +mmrs_net : MMRSNet
    +feasibility : FeasibilityReport
    +net_supervisor : NetSupervisor
    +gradual_release : bool
    +group_acquisition : bool
    +curve_labels : dict<robot_id, list<str>>
    +bypass : RouteBypass
    --
    +set_control_method(method)
    +load_agvs(loaded_agvs)
    +trigger_path_creation()
    +prepare_simulation()
    +detec_col_sectors()
    +raw_sectors(agv, labels, paths) : (dict, set)
    +layout_sectors(agv)
    +merge_agv_sectors()
    +global_merge()
    +build_private_sectors()
    +build_release_schedule()
    +build_mmrs_net()
    +process_agv_step(agv)
    +step_all(dt)
    +all_finished() : bool
    +reset_all()
    +reset_supervisor()
    -_release_passed_resources(agv)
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
    +smooth_joints : set<int>
    +path_sectors : dict<int, list<Sector>>
    +path_lengths : list
    +coord : PathCoordinate
    +resource_exit_s : dict<id, float>
    +horizon_s : float
    +state : RobotState
    +stage_pass : StagePassControl
    +motion_controller : RobotMotionControl
    +bypass_active : bool
    +bypass_curve : list
    --
    +init_path_lengths()
    +get_s() : float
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
    +check_for_events(sectors) : tuple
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
    +parts : list
    +t_query : float
    +t_critical : float
}

class PathCoordinate {
    +lengths : list
    +offsets : list
    +total : float
    --
    +s(curve_idx, t) : float
    +locate(s) : tuple
}

class CollisionSectorDetector {
    +process_curve_pair_multi(...) : tuple
    +curve_pair_boxes(verts1, verts2, r1, r2, emergency_factor) : list
    +get_resource_key(agv1, c1, agv2, c2, cluster) : str
    +merge_sectors(sectors, gap_tolerance) : list
    -_cluster_boxes(...) : list
    -_merge_overlapping_boxes(boxes) : list
    +get_bezier_aabb(verts, padding) : tuple
}

class PathGenerator {
    +create_path(marked_states, orientation, radius) : list
    +bezier_tangent(t, verts) : tuple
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

' ===================== PETRI NET CORE =====================

class PetriNet {
    +name : str
    +places : dict<str, Place>
    +transitions : dict<str, Transition>
    +marking : Marking
    --
    +add_place(name, tokens, capacity, ...) : Place
    +add_transition(name, inputs, outputs, ...) : Transition
    +remove_place(name)
    +remove_transition(name)
    +set_marking(tokens)
    +is_enabled(name, marking) : bool
    +enabled_transitions(marking) : list
    +fire(name, marking) : Marking
    +fire_transition(name)
    +reverse_fire(name, marking) : Marking
    +reverse_fire_transition(name)
    +incidence_matrix() : tuple
    +is_p_invariant(weights) : bool
    +weighted_sum(weights, marking) : int
    +reachability_graph(marking, max_states) : dict
    +find_firing_sequence(target, marking, max_states) : list
    +dead_markings(marking, max_states) : list
    +copy() : PetriNet
}

class Place {
    +name : str
    +capacity : int
    +description : str
    +data : dict
}

class Transition {
    +name : str
    +inputs : dict<str, int>
    +outputs : dict<str, int>
    +description : str
    +data : dict
    +effect : dict<str, int>
}

class Marking {
    +add(delta) : Marking
}

' ===================== MMRS NET =====================

class MMRSNet {
    +net : PetriNet
    +routes : dict<robot_id, RobotRoute>
    +resources : list<str>
    +final_marking : Marking
    --
    +{static} from_agvs(agvs, acquire_lookahead, gradual_release, group_acquisition) : MMRSNet
    +stage_index(robot_id, marking) : int
    +stage(robot_id, marking) : Stage
    +stage_at(robot_id, s) : Stage
    +held_resources(robot_id, marking) : frozenset
    +marking_of(stages) : Marking
    +mutual_exclusion_invariants() : dict
    +robot_invariants() : dict
    +invariant_violations(marking) : list
    +endpoint_violations() : list
    +sequential_order(marking) : list
    +order_sequence(order, marking) : list
    +find_completion(marking, max_states) : list
    +check_feasibility() : FeasibilityReport
}

class NetSupervisor {
    +mmrs : MMRSNet
    +agvs : dict<robot_id, AGV>
    +stages : dict<robot_id, Stage>
    +requests : dict<robot_id, Request>
    +safety_denials : int
    --
    +update()
    +horizon(robot_id) : float
    +take_over(previous, stages, dropped)
    +reset()
    -_advance(robot_id)
    -_grant_requests()
    -_apply(robot_id, agv)
}

class Request {
    +robot_id : int
    +checked_version : int
}

class RobotRoute {
    +robot_id : int
    +blocks : list<Block>
    +acquisitions : list<RouteEvent>
    +releases : list<RouteEvent>
    +stages : list<Stage>
    +targets : dict<transition, Stage>
    +suffix_need : list<frozenset>
    +final_stage : Stage
    +transitions : list<str>
    --
    +horizon(stage) : float
    +release_closure(stage) : (list<str>, Stage)
    +path(stage) : list<str>
    +stage_at(s) : Stage
    +stage_with(acquired, released) : Stage
    +occupancy_stage(s) : Stage
}

class RouteEvent {
    +s : float
    +kind : str
    +resources : set
    +ref_s : float
}

class Block {
    +s_l : float
    +s_u : float
    +resources : frozenset
    +parts : tuple
    --
    +exits(gradual) : dict<resource_id, float>
}

class Stage {
    +robot_id : int
    +index : int
    +place : str
    +acquired : int
    +released : int
    +resources : frozenset
    +acquire : str
    +release : str
}

class RouteBypass {
    +stats : Counter
    +curves : dict<robot_id, list>
    --
    +update() : bool
    +try_bypass(robot_id) : bool
    +expected_delay(robot_id, resources, entry_s) : float
    +evaluate(agv, s0, s_l, s_u, offset, side, max_extra_time) : (str, Reconfiguration)
    +map_stages(mmrs, robots, positions, bypassing) : (str, dict)
    +{static} check(mmrs, stages, robot_id, end_s) : str
    +commit(reconfiguration)
}

class Reconfiguration {
    +robot_id : int
    +curves : list
    +labels : list
    +first : int
    +robots : dict<robot_id, AGV>
    +mmrs : MMRSNet
    +stages : dict<robot_id, Stage>
}

class FeasibilityReport {
    +verdict : str
    +reason : str
    +order : tuple
    +sequence : tuple
    +feasible : bool
}

' ===================== RELATIONSHIPS =====================

' --- Qt base classes (inheritance: BASE <|-- DERIVED) ---
QMainWindow <|-- GUI
FigureCanvas <|-- Visualizer
QWidget <|-- FileDialog
QFrame <|-- DebugPanel
QWidget <|-- StatisticsTab
QWidget <|-- SimulationTab

' --- GUI composition (UI layer) ---
GUI *-- Visualizer
GUI *-- ControlPanel
GUI *-- DebugPanel
GUI *-- SimulationTab
GUI *-- StatisticsTab
GUI *-- ShowElementsController
GUI *-- ScenarioLoader

ControlPanel *-- AnimatedButton
SimulationTab o-- Visualizer
ShowElementsController --> ControlPanel
ShowElementsController --> Visualizer
ScenarioLoader --> Visualizer
ScenarioLoader *-- YamlAGVLoader
ScenarioLoader *-- FileDialog
ScenarioLoader *-- MapLoader
DebugPanel --> StageTransitionControl : reads AGV state
StatisticsTab --> StageTransitionControl : reads AGV state

' --- Visualizer owns the supervisor ---
Visualizer *-- StageTransitionControl

' --- Supervisor composition (control core) ---
StageTransitionControl *-- RAM
StageTransitionControl *-- PathGenerator
StageTransitionControl *-- CollisionSectorDetector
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
AGV *-- PathCoordinate
AGV o-- Sector

' --- Controllers reference their AGV ---
StagePassControl --> AGV
RobotMotionControl --> AGV

' --- Producers / dependencies ---
CollisionSectorDetector ..> Sector : creates
YamlAGVLoader ..> AGV : creates
PathGenerator ..> AGV : builds path

' --- Petri net core ---
PetriNet *-- Place
PetriNet *-- Transition
PetriNet o-- Marking

' --- MMRS net ---
StageTransitionControl *-- MMRSNet
StageTransitionControl *-- NetSupervisor
NetSupervisor --> MMRSNet : fires transitions
NetSupervisor --> AGV : sets PH, R, horizon_s, status
NetSupervisor *-- Request
StageTransitionControl o-- FeasibilityReport
MMRSNet *-- PetriNet
MMRSNet *-- RobotRoute
MMRSNet ..> FeasibilityReport : creates
MMRSNet ..> AGV : reads sectors
RobotRoute *-- Block
RobotRoute *-- Stage
RobotRoute *-- RouteEvent

' --- Dynamic reconfiguration (bypass as a net transaction) ---
StageTransitionControl *-- RouteBypass
RouteBypass --> StageTransitionControl : rebuilds layouts
RouteBypass ..> Reconfiguration : creates
Reconfiguration *-- MMRSNet
RouteBypass ..> NetSupervisor : replaces on commit

@enduml
"""

try:
    image_data = pl.processes(uml_code)
    with open("uml_diagram.png", "wb") as f:
        f.write(image_data)
    print("UML diagram successfully generated as 'uml_diagram.png'!")
except Exception as e:
    print(f"Error generating diagram: {e}")
