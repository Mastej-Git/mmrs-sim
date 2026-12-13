import yaml

from control.AGV import AGV
from control.RobotProfile import load_profile


class YamlAGVLoader:

    def __init__(self):
        # self.file_name = "agvs_desc/simple_deadlock.yaml"
        # self.file_name = "agvs_desc/two_circles.yaml"
        # self.file_name = "agvs_desc/three_circles.yaml"
        # self.file_name = "agvs_desc/single_agv.yaml"
        # self.file_name = "agvs_desc/three_agvs_star.yaml"
        pass

    def load_agvs_yaml(self, agv_file: str):
        with open(agv_file) as f:
            cfg = yaml.safe_load(f)

        agvs = {}
        for agv_cfg in cfg["agvs"]:
            marked_states = [tuple(p) for p in agv_cfg["marked_states"]]
            offset = agv_cfg.get("start_offset", {})
            agv = AGV(
                agv_id=int(agv_cfg["id"][3:]),
                marked_states=marked_states,
                orientation=AGV.start_heading(marked_states),
                profile=load_profile(agv_cfg["profile"]),
                color=agv_cfg["color"],
                path_color=agv_cfg["path_color"],
                start_offset=(float(offset.get("lateral", 0.0)), float(offset.get("heading", 0.0))),
            )
            agvs[agv_cfg["id"]] = agv
            if "path" in agv_cfg:
                agv.path = [[tuple(coords) for coords in bc] for bc in agv_cfg["path"]]

        return agvs