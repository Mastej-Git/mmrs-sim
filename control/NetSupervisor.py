import math
from dataclasses import dataclass

from control.MMRSNet import ACQUIRE, POSITION_EPS, MMRSNet


@dataclass
class Request:
    robot_id: int
    transition: str
    # Net version at the last refusal; the answer cannot change until the marking does
    checked_version: int = -1


class NetSupervisor:
    """Discrete-event supervisor that drives the robots through the MMRS Petri net.

    Release transitions fire when a robot physically passes them. An acquisition is
    requested when the robot reaches its position and granted first come, first served,
    once its resources are free and the marking after firing is safe (banker's check).
    A robot may move up to the entry of its next ungranted acquisition, its permitted
    horizon.
    """

    # Distance to the horizon below which a robot with a pending request is waiting
    WAIT_TOLERANCE = 1e-6

    def __init__(self, mmrs: MMRSNet, agvs):
        self.mmrs = mmrs
        self.net = mmrs.net
        self.agvs = {agv.id: agv for agv in agvs}
        self.initial_marking = self.net.marking
        self._horizons = {robot_id: self._next_entries(route) for robot_id, route in mmrs.routes.items()}
        self.reset()

    def reset(self) -> None:
        self.net.set_marking(self.initial_marking)
        self.index = {robot_id: 0 for robot_id in self.mmrs.routes}
        self.requests: dict[int, Request] = {}
        self.version = 0
        self.safety_denials = 0

    def _next_entries(self, route) -> list[float]:
        """Per stage: entry position of the first acquisition still ahead."""
        entries = [math.inf] * len(route.stages)
        entry = math.inf
        for k in range(len(route.transitions) - 1, -1, -1):
            data = self.net.transitions[route.transitions[k]].data
            if data["kind"] == ACQUIRE:
                entry = data["entry_s"]
            entries[k] = entry
        return entries

    def horizon(self, robot_id: int) -> float:
        return self._horizons[robot_id][self.index[robot_id]]

    def update(self) -> None:
        """One cycle: fire passed releases, collect and grant requests, hand horizons to the robots."""
        for robot_id in self.agvs:
            self._advance(robot_id)
        self._grant_requests()
        for robot_id, agv in self.agvs.items():
            self._apply(robot_id, agv)

    def _next_transition(self, robot_id: int):
        transitions = self.mmrs.routes[robot_id].transitions
        k = self.index[robot_id]
        return self.net.transitions[transitions[k]] if k < len(transitions) else None

    def _advance(self, robot_id: int) -> None:
        s = self.agvs[robot_id].get_s()
        while (transition := self._next_transition(robot_id)) is not None:
            if s < transition.data["s"] - POSITION_EPS:
                return
            if transition.data["kind"] == ACQUIRE:
                if robot_id not in self.requests:
                    self.requests[robot_id] = Request(robot_id, transition.name)
                return
            self._fire(robot_id, transition.name)

    def _fire(self, robot_id: int, name: str) -> None:
        self.net.fire_transition(name)
        self.index[robot_id] += 1
        self.version += 1

    def _grant_requests(self) -> None:
        granted = True
        while granted:
            granted = False
            for request in list(self.requests.values()):
                if request.checked_version == self.version:
                    continue
                request.checked_version = self.version
                if not self.net.is_enabled(request.transition):
                    continue
                if self.mmrs.sequential_order(self.net.fire(request.transition)) is None:
                    self.safety_denials += 1
                    continue
                del self.requests[request.robot_id]
                self._fire(request.robot_id, request.transition)
                self._advance(request.robot_id)
                granted = True

    def _apply(self, robot_id: int, agv) -> None:
        held = self.mmrs.routes[robot_id].stages[self.index[robot_id]].resources
        request = self.requests.get(robot_id)
        agv.state.PH = set(held)
        agv.state.R = set(held)
        if request is not None:
            agv.state.R |= self.net.transitions[request.transition].data["resources"]
        agv.horizon_s = self.horizon(robot_id)
        if agv.state.status == "finished":
            return
        waiting = request is not None and agv.horizon_s - agv.get_s() <= self.WAIT_TOLERANCE
        agv.state.status = "iddling" if waiting else "running"
