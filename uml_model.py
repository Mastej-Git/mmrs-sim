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
    +playback_group : QButtonGroup
    --
    +apply_theme(theme)
    +selected_control_method() : int
    +assign_btn_connect_fns(fnc_list)
    +assign_control_method_connect_fn(fnc)
    +assign_playback_speed_connect_fn(fnc)
    +assign_theme_toggle_connect_fn(fnc)
}

class AnimatedButton

class DebugPanel {
    -_supervisor : StageTransitionControl
    -_timer : QTimer
    -_net_entry : net group box
    -_entries : dict<robot_id, AGV group box>
    --
    +init_robot_entries()
    +refresh()
    +print_all_info()
    +apply_theme(theme)
    -_refresh_net()
}

class StatisticsTab {
    +all_finished : pyqtSignal
    -_supervisor : StageTransitionControl
    -_display_timer : QTimer
    -_agv_time_labels : dict
    --
    +init_robot_rows()
    +start_timing()
    +stop_timing()
    +reset_timing()
    +apply_theme(theme)
    -_show_times()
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
    +steps_per_frame : int
    +visual_agvs_list : list
    +map_data : ndarray
    +voronoi_skeleton : ndarray
    +distance_field : ndarray
    --
    +load_agvs_t()
    +generate_voronoi() : ndarray
    +draw_map()
    +draw_curve(i)
    +fit_view()
    +draw_marked_states()
    +draw_coll_sectors()
    +draw_agents(i, add_id)
    +update_position_forward(steps)
    -_draw_bypass_arcs()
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
    +ran_marked_states_gen : RandomMarkedStatesGenerator
    +path_creator : PathGenerator
    +col_det_alg : CollisionSectorDetector
    +control_method : ControlMethod
    +collision_count : int
    +dynamic_reconfig_count : int
    +sim_time : float
    +finish_times : dict<int, float>
    +mmrs_net : MMRSNet
    +feasibility : FeasibilityReport
    +net_supervisor : NetSupervisor
    +gradual_release : bool
    +group_acquisition : bool
    +convoy : bool
    +convoy_cell : float
    +curve_labels : dict<robot_id, list<str>>
    +bypass : RouteBypass
    +tube_monitor : TubeMonitor
    --
    +set_control_method(method)
    +load_agvs(loaded_agvs)
    +trigger_path_creation()
    +prepare_simulation()
    +detec_col_sectors()
    +raw_sectors(agv, labels, paths) : (dict, set)
    +layout_sectors(agv)
    +merge_agv_sectors()
    +merge_agv_sectors1()
    +global_merge()
    +build_mmrs_net()
    +step_all(dt)
    +all_finished() : bool
    +reset_all()
    +reset_supervisor()
    -_restore_initial_layout()
    -_check_physical_collisions()
}

class AGV {
    +id : int
    +marked_states : list
    +orientation : tuple
    +profile : RobotProfile
    +radius : float
    +safety_radius : float
    +color : str
    +path_color : str
    +start_offset : tuple
    +path : list
    +path_sectors : dict<int, list<Sector>>
    +coord : PathCoordinate
    +reference : TubeReference
    +horizon_s : float
    +speed_cap : float
    +state : RobotState
    +stage_pass : StagePassControl
    +motion_controller : RobotMotionControl
    +plant : DifferentialDrive
    +pose : PoseEstimate
    +localization_noise : LocalizationNoise
    +localization_seed : int
    --
    +{static} start_heading(marked_states) : tuple
    +init_path_lengths()
    +get_s() : float
    +add_sector_to_curve(curve_idx, sector)
    +update_position(t, curve_idx)
    +locate()
    +reroute(path, coord, reference)
    +get_render_pos() : ndarray
    +step(dt)
    +reset()
}

class RobotProfile {
    +name : str
    +radius : float
    +wheel_separation : float
    +wheel_radius : float
    +max_wheel_speed : float
    +max_angular_speed : float
    +max_acceleration : float
    +tracking_tolerance : float
    +reference_tolerance : float
    +reference_ratio : float
    +safety_margin : float
    +localization_tolerance : float
    --
    +safety_radius : float
    +controller_tolerance : float
    +reference_speed : float
    +reference_acceleration : float
    +reference_angular_speed : float
}

class RobotState {
    +id
    +radius : float
    +max_v : float
    +max_a : float
    +reference_s : float
    +max_reference_error : float
    +max_path_error : float
    +reference_error : float
    +path_error : float
    +true_path_error : float
    +current_t : float
    +current_curve_idx : int
    +status : str
    +R : set
    +PH : set
    --
    +reset()
}

class StagePassControl {
    +robot : AGV
    +target_s : float
    +target_v : float
    +turning : float
    +speed_profile : SpeedProfile
    --
    +horizon() : float
    +advance(dt) : float
    +remaining_turn() : float
    +reset()
}

class SpeedProfile {
    +grid : list
    +length : float
    +controllable : list
    --
    +limit(horizon) : HorizonLimit
    +max_acceleration(i, u) : float
    +min_acceleration(i, u) : float
    +speed_limit(s, limit) : float
    +advance(s, v, dt, limit, turning, speed_cap) : (float, float, float)
    +remaining_turn(s, left) : float
    +stopping_point(s, v) : float
}

class HorizonLimit {
    +horizon : float
    +first : int
    +values : list
}

class RobotMotionControl {
    +CONVERGENCE_LENGTH : float
    +robot : AGV
    +current_velocity : float
    --
    +follow(progress, turn, dt)
    +reset()
}

class DifferentialDrive {
    +profile : RobotProfile
    +x : float
    +y : float
    +heading : float
    +v : float
    +omega : float
    --
    +apply(v, omega, dt)
}

class LocalizationNoise {
    +sigma : float
    +sigma_heading : float
    +correlation_time : float
}

class PoseEstimate {
    +plant : DifferentialDrive
    +tolerance : float
    +noise : LocalizationNoise
    +dx : float
    +dy : float
    +dheading : float
    +x : float
    +y : float
    +heading : float
    --
    +update(dt)
}

class Sector {
    +t_l : tuple
    +t_u : tuple
    +resource_ids : list
    +is_private : bool
    +parts : list
}

class PathCoordinate {
    +arcs : list<ArcLength>
    +lengths : list
    +offsets : list
    +total : float
    --
    +straight(lengths) : PathCoordinate
    +s(curve_idx, t) : float
    +locate(s) : tuple
}

class TubeReference {
    +SPACING : float
    +SMOOTHING_LENGTH : float
    +MARKED_STATE_TOLERANCE : float
    +BLEND_LENGTH : float
    +points : ndarray
    +path_points : ndarray
    +sample_s : ndarray
    +sample_path_s : ndarray
    +length : float
    +splines : list<CubicSpline>
    +offsets : list
    +stops : list
    --
    +point(s) : ndarray
    +tangent(s) : ndarray
    +curvature(s) : ndarray
    +curvature_derivative(s) : ndarray
    +min_radius(start, end) : float
    +path_s(s) : float
    +reference_s(path_s) : float
    +frame(s) : (float, float, float, float)
    +project(x, y, s) : float
    +rerouted(path, coord, start, old_end, new_end) : TubeReference
}

class ArcLength {
    +PIECES : int
    +length : float
    --
    +s(t) : float
    +t(s) : float
}

class CollisionSectorDetector {
    +CONVOY_ANGLE : float
    +process_curve_pair_multi(...) : tuple
    +curve_pair_zones(verts1, verts2, min_dist, cell) : list
    +curve_pair_boxes(verts1, verts2, min_dist) : list
    +convoy_cells(verts1, verts2, box, min_dist, cell) : list
    +get_resource_key(agv1, c1, agv2, c2, cluster, cell) : str
    +merge_sectors(sectors, gap_tolerance, gap_length) : list
    -_cluster_boxes(...) : list
    -_merge_overlapping_boxes(boxes) : list
}

class Bezier <<module>> {
    +point(verts, t) : ndarray
    +derivative(verts, t) : ndarray
    +curvature(verts, t) : ndarray
    +unit_tangent(verts, t) : ndarray
    +hodograph(verts) : ndarray
    +split(verts, t) : tuple
    +elevate(verts) : list
    +aabb(verts, padding) : tuple
    +max_speed(verts) : float
    +chord_length(verts, samples) : float
}

class PathGenerator {
    +create_path(marked_states, orientation, radius) : list
    +bezier_tangent(t, verts) : tuple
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
    +grantable(robot_id) : bool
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
    +{static} lead(agv) : float
    +try_bypass(robot_id) : bool
    +{static} zone_end(blocks, entry_s) : float
    +expected_delay(robot_id, resources, entry_s) : float
    +evaluate(agv, s_l, s_u, offset, side, max_extra_time) : (str, Reconfiguration)
    +map_stages(mmrs, robots, positions, bypassing) : (str, dict)
    +{static} check(mmrs, stages, robot_id, end_s) : str
    +commit(reconfiguration)
}

class TubeMonitor {
    +CREEP_RATIO : float
    +out : set<robot_id>
    +exits : int
    --
    +update()
    +reset()
    -{static} _keep_away(agv, body, reach)
}

class Reconfiguration {
    +robot_id : int
    +curves : list
    +labels : list
    +first : int
    +robots : dict<robot_id, AGV>
    +mmrs : MMRSNet
    +stages : dict<robot_id, Stage>
    +reference : TubeReference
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
DebugPanel --> StageTransitionControl : reads net marking and AGV state
StatisticsTab --> StageTransitionControl : reads AGV state

' --- Visualizer owns the supervisor ---
Visualizer *-- StageTransitionControl

' --- Supervisor composition (control core) ---
StageTransitionControl *-- PathGenerator
StageTransitionControl *-- CollisionSectorDetector
StageTransitionControl *-- RandomMarkedStatesGenerator
StageTransitionControl o-- AGV
StageTransitionControl ..> ControlMethod

' --- AGV composition ---
AGV *-- RobotState
AGV o-- RobotProfile
AGV *-- StagePassControl
AGV *-- RobotMotionControl
AGV *-- DifferentialDrive
AGV *-- PoseEstimate
PoseEstimate --> DifferentialDrive : true pose
PoseEstimate o-- LocalizationNoise
AGV *-- PathCoordinate
AGV *-- TubeReference
PathCoordinate *-- ArcLength
AGV o-- Sector

' --- Controllers reference their AGV ---
StagePassControl --> AGV
RobotMotionControl --> AGV
RobotMotionControl ..> DifferentialDrive : commands
RobotMotionControl ..> PoseEstimate : pose
RobotMotionControl ..> TubeReference : frame
DifferentialDrive o-- RobotProfile : actuator limits
StagePassControl *-- SpeedProfile
SpeedProfile ..> HorizonLimit : creates
SpeedProfile ..> TubeReference : curvature
SpeedProfile ..> RobotProfile : limits

' --- Producers / dependencies ---
CollisionSectorDetector ..> Sector : creates
CollisionSectorDetector ..> Bezier
TubeReference ..> PathCoordinate : samples the path
TubeReference ..> Bezier
TubeReference ..> RobotProfile : tolerances
RouteBypass ..> Bezier
Visualizer ..> Bezier
YamlAGVLoader ..> AGV : creates
YamlAGVLoader ..> RobotProfile : loads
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
StageTransitionControl *-- TubeMonitor
TubeMonitor --> StageTransitionControl : watches the robots
TubeMonitor ..> AGV : speed cap, horizon
TubeMonitor ..> PoseEstimate : bodies
RouteBypass --> StageTransitionControl : rebuilds layouts
RouteBypass ..> Reconfiguration : creates
Reconfiguration *-- MMRSNet
Reconfiguration *-- TubeReference
RouteBypass ..> TubeReference : smooths around the detour
RouteBypass ..> SpeedProfile : stopping point
RouteBypass ..> NetSupervisor : replaces on commit
Visualizer ..> RouteBypass : draws detours

@enduml
"""

try:
    image_data = pl.processes(uml_code)
    with open("uml_diagram.png", "wb") as f:
        f.write(image_data)
    print("UML diagram successfully generated as 'uml_diagram.png'!")
except Exception as e:
    print(f"Error generating diagram: {e}")
