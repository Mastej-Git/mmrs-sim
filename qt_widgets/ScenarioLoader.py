from qt_widgets.Visualizer import Visualizer
from utils.FileDialog import FileDialog
from utils.MapLoader import MapLoader
from utils.YamlAGVLoader import YamlAGVLoader


class ScenarioLoader:

    def __init__(self, visualizer: Visualizer) -> None:
        self._visualizer = visualizer
        self._file_dialog = FileDialog()
        self._yaml_agv_loader = YamlAGVLoader()
        self._map_loader = MapLoader()

    def load(self, with_map: bool) -> bool:
        vis = self._visualizer
        sup = vis.supervisor

        vis.reset_visualizer()
        sup.reset_supervisor()

        file_agv = self._file_dialog.get_file("/agvs_desc")
        if file_agv == "":
            return False
        agvs = self._yaml_agv_loader.load_agvs_yaml(file_agv)

        if with_map and not self._load_map(agvs):
            return False

        sup.load_agvs(agvs)
        vis.load_agvs_t()

        sup.trigger_path_creation()
        sup.prepare_simulation()
        if not with_map:
            vis.fit_view()

        vis.draw_marked_states()
        for i in range(sup.get_agvs_number()):
            vis.draw_agents(i, False)
        vis.draw()
        return True

    def _load_map(self, agvs: dict) -> bool:
        file_map = self._file_dialog.get_file("/maps")
        if file_map == "":
            return False

        vis = self._visualizer
        vis.set_map(self._map_loader.load_map(file_map))
        vis.draw_map()

        voronoi_data, distance_field = vis.generate_voronoi()
        vis.draw_voronoi()
        vis.draw_distance_field()

        new_paths = vis.supervisor.ran_marked_states_gen.generate_multiple_paths(
            num_paths=len(agvs.keys()),
            voronoi_skeleton=voronoi_data,
            distance_field=distance_field
        )

        for i in range(len(agvs.keys())):
            agvs[f"agv{i}"].marked_states = new_paths[i]
        return True
