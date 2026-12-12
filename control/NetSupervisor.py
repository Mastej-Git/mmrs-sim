from dataclasses import dataclass

from control.MMRSNet import POSITION_EPS, MMRSNet, Stage


@dataclass
class Request:
    robot_id: int
    # Net version at the last refusal; the answer cannot change until the marking does
    checked_version: int = -1


class NetSupervisor:
    """Discrete-event supervisor that drives the robots through the MMRS Petri net.

    Release transitions are uncontrollable: they fire when a robot physically passes them,
    also while one of its requests is pending. An acquisition is requested when the robot
    reaches its position. Each grant selects the oldest pending request whose resources
    are free and whose resulting marking is safe (banker's check). The scan restarts
    after each grant, because that grant can change an earlier refusal. A robot may
    move up to the entry of its next ungranted acquisition, its permitted horizon.
    """

    # Distance to the horizon below which a robot with a pending request is waiting
    WAIT_TOLERANCE = 1e-6

    def __init__(self, mmrs: MMRSNet, agvs):
        self.mmrs = mmrs
        self.net = mmrs.net
        self.agvs = {agv.id: agv for agv in agvs}
        self.initial_marking = self.net.marking
        self.reset()

    def reset(self) -> None:
        self.net.set_marking(self.initial_marking)
        self.stages: dict[int, Stage] = {robot_id: route.stages[0] for robot_id, route in self.mmrs.routes.items()}
        self.requests: dict[int, Request] = {}
        self.version = 0
        self.safety_denials = 0

    def take_over(self, previous: "NetSupervisor", stages: dict[int, Stage], dropped: int | None = None) -> None:
        """Continue the run of a supervisor whose net was reconfigured, with the robots in the
        given stages of this net. Pending requests keep their order, except the one of the
        robot `dropped`, whose route changed."""
        self.net.set_marking(self.mmrs.marking_of(stages))
        self.stages = dict(stages)
        self.requests = {}
        for robot_id in previous.requests:
            stage = stages[robot_id]
            if robot_id != dropped and stage.acquire is not None and self.agvs[robot_id].get_s() >= \
                    self.mmrs.routes[robot_id].acquisitions[stage.acquired].s - POSITION_EPS:
                self.requests[robot_id] = Request(robot_id)
        self.version = previous.version + 1
        self.safety_denials = previous.safety_denials

    def horizon(self, robot_id: int) -> float:
        return self.mmrs.routes[robot_id].horizon(self.stages[robot_id])

    def grantable(self, robot_id: int) -> bool:
        """Whether the next acquisition of the robot is enabled and leaves a safe marking."""
        name = self.stages[robot_id].acquire
        return (name is not None and self.net.is_enabled(name)
                and self.mmrs.sequential_order(self.net.fire(name)) is not None)

    def update(self) -> None:
        """One cycle: fire passed releases, collect and grant requests, hand horizons to the robots."""
        for robot_id in self.agvs:
            self._advance(robot_id)
        self._grant_requests()
        for robot_id, agv in self.agvs.items():
            self._apply(robot_id, agv)

    def _advance(self, robot_id: int) -> None:
        route = self.mmrs.routes[robot_id]
        s = self.agvs[robot_id].get_s()
        stage = self.stages[robot_id]
        while stage.release is not None and s >= route.releases[stage.released].s - POSITION_EPS:
            stage = self._fire(robot_id, stage.release)
        if (stage.acquire is not None and robot_id not in self.requests
                and s >= route.acquisitions[stage.acquired].s - POSITION_EPS):
            self.requests[robot_id] = Request(robot_id)

    def _fire(self, robot_id: int, name: str) -> Stage:
        self.net.fire_transition(name)
        self.stages[robot_id] = self.mmrs.routes[robot_id].targets[name]
        self.version += 1
        return self.stages[robot_id]

    def _grant_requests(self) -> None:
        granted = True
        while granted:
            granted = False
            for request in list(self.requests.values()):
                if request.checked_version == self.version:
                    continue
                request.checked_version = self.version
                name = self.stages[request.robot_id].acquire
                if not self.net.is_enabled(name):
                    continue
                if self.mmrs.sequential_order(self.net.fire(name)) is None:
                    self.safety_denials += 1
                    continue
                del self.requests[request.robot_id]
                self._fire(request.robot_id, name)
                self._advance(request.robot_id)
                granted = True
                # Even an acquisition can change an older request's Banker result.
                # Reconsider the complete pending order after this state change.
                break

    def _apply(self, robot_id: int, agv) -> None:
        stage = self.stages[robot_id]
        agv.state.PH = set(stage.resources)
        agv.state.R = set(stage.resources)
        if robot_id in self.requests:
            agv.state.R |= self.net.transitions[stage.acquire].data["resources"]
        agv.horizon_s = self.horizon(robot_id)
        if agv.state.status == "finished":
            return
        waiting = robot_id in self.requests and agv.horizon_s - agv.get_s() <= self.WAIT_TOLERANCE
        agv.state.status = "iddling" if waiting else "running"
