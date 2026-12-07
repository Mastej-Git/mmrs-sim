import copy
from collections import deque
from collections.abc import Callable, Iterable, Mapping

from control.petri_nets.Marking import Marking
from control.petri_nets.Place import Place
from control.petri_nets.Transition import Transition

Arcs = Mapping[str, int] | Iterable[str]


class NotEnabledError(ValueError):
    pass


class StateSpaceLimitError(RuntimeError):
    pass


class PetriNet:
    """Place/transition net with weighted arcs and optional place capacities.

    The structure and the current marking are kept apart: the analysis methods take
    an optional marking and never change the net, while fire_transition and
    reverse_fire_transition move the current marking. A transition is enabled when
    every input place holds at least the arc weight and no output place would exceed
    its capacity after firing.
    """

    def __init__(self, name: str = ""):
        self.name = name
        self.places: dict[str, Place] = {}
        self.transitions: dict[str, Transition] = {}
        self.marking = Marking()

    def __repr__(self) -> str:
        return f"PetriNet({self.name!r}, places={len(self.places)}, transitions={len(self.transitions)})"

    def add_place(self, name: str, tokens: int = 0, capacity: int | None = None,
                  description: str = "", **data) -> Place:
        if name in self.places:
            raise ValueError(f"place {name!r} already exists")
        if tokens < 0 or (capacity is not None and tokens > capacity):
            raise ValueError(f"place {name!r}: {tokens} tokens do not fit capacity {capacity}")
        place = Place(name, capacity, description, data)
        self.places[name] = place
        if tokens:
            self.marking = self.marking.add({name: tokens})
        return place

    def add_transition(self, name: str, inputs: Arcs = (), outputs: Arcs = (),
                       description: str = "", **data) -> Transition:
        """Add a transition; arcs are a list of places (weight 1 each) or a {place: weight} dict."""
        if name in self.transitions:
            raise ValueError(f"transition {name!r} already exists")
        transition = Transition(name, self._arc_weights(inputs), self._arc_weights(outputs), description, data)
        self.transitions[name] = transition
        return transition

    def remove_transition(self, name: str) -> Transition:
        return self.transitions.pop(name)

    def remove_place(self, name: str) -> Place:
        users = [t.name for t in self.transitions.values() if name in t.inputs or name in t.outputs]
        if users:
            raise ValueError(f"place {name!r} is still connected to {users}")
        if self.marking[name]:
            raise ValueError(f"place {name!r} still holds {self.marking[name]} tokens")
        return self.places.pop(name)

    def _arc_weights(self, arcs: Arcs) -> dict[str, int]:
        if isinstance(arcs, Mapping):
            weights = dict(arcs)
        else:
            weights = {}
            for place in arcs:
                weights[place] = weights.get(place, 0) + 1
        for place, weight in weights.items():
            if place not in self.places:
                raise ValueError(f"unknown place {place!r}")
            if not isinstance(weight, int) or weight < 1:
                raise ValueError(f"arc weight for {place!r} must be a positive integer, got {weight!r}")
        return weights

    def set_marking(self, tokens: Mapping[str, int]) -> None:
        marking = Marking(tokens)
        for place, count in marking.items():
            if place not in self.places:
                raise ValueError(f"unknown place {place!r}")
            if not self._fits(place, count):
                raise ValueError(f"place {place!r}: {count} tokens exceed capacity {self.places[place].capacity}")
        self.marking = marking

    def _fits(self, place: str, count: int) -> bool:
        capacity = self.places[place].capacity
        return capacity is None or count <= capacity

    def is_enabled(self, name: str, marking: Marking | None = None) -> bool:
        m = self.marking if marking is None else marking
        transition = self.transitions[name]
        if any(m[place] < weight for place, weight in transition.inputs.items()):
            return False
        return all(self._fits(place, m[place] + change)
                   for place, change in transition.effect.items() if change > 0)

    def enabled_transitions(self, marking: Marking | None = None) -> list[str]:
        return [name for name in self.transitions if self.is_enabled(name, marking)]

    def fire(self, name: str, marking: Marking | None = None) -> Marking:
        """Marking after firing the transition; the net itself is not changed."""
        m = self.marking if marking is None else marking
        if not self.is_enabled(name, m):
            raise NotEnabledError(f"transition {name!r} is not enabled in {m}")
        return m.add(self.transitions[name].effect)

    def fire_transition(self, name: str) -> None:
        self.marking = self.fire(name)

    def can_reverse_fire(self, name: str, marking: Marking | None = None) -> bool:
        m = self.marking if marking is None else marking
        transition = self.transitions[name]
        if any(m[place] < weight for place, weight in transition.outputs.items()):
            return False
        return all(self._fits(place, m[place] - change)
                   for place, change in transition.effect.items() if change < 0)

    def reverse_fire(self, name: str, marking: Marking | None = None) -> Marking:
        """Marking before the transition fired, i.e. firing it backwards."""
        m = self.marking if marking is None else marking
        if not self.can_reverse_fire(name, m):
            raise NotEnabledError(f"transition {name!r} cannot be fired backwards in {m}")
        return m.add({place: -change for place, change in self.transitions[name].effect.items()})

    def reverse_fire_transition(self, name: str) -> None:
        self.marking = self.reverse_fire(name)

    def incidence_matrix(self) -> tuple[list[str], list[str], list[list[int]]]:
        """(places, transitions, C) with C[i][j] the token change of place i when transition j fires."""
        places, transitions = list(self.places), list(self.transitions)
        effects = [self.transitions[t].effect for t in transitions]
        return places, transitions, [[effect.get(p, 0) for effect in effects] for p in places]

    def is_p_invariant(self, weights: Mapping[str, int]) -> bool:
        """True if the weighted token sum is the same in every reachable marking (y^T C = 0)."""
        return all(sum(weights.get(place, 0) * change for place, change in t.effect.items()) == 0
                   for t in self.transitions.values())

    def weighted_sum(self, weights: Mapping[str, int], marking: Marking | None = None) -> int:
        m = self.marking if marking is None else marking
        return sum(weight * m[place] for place, weight in weights.items())

    def reachability_graph(self, marking: Marking | None = None,
                           max_states: int = 100_000) -> dict[Marking, dict[str, Marking]]:
        """Every marking reachable from the start, mapped to {transition: next marking}."""
        start = self.marking if marking is None else marking
        graph = {start: {}}
        queue = deque([start])
        while queue:
            current = queue.popleft()
            for name in self.enabled_transitions(current):
                successor = current.add(self.transitions[name].effect)
                graph[current][name] = successor
                if successor not in graph:
                    if len(graph) >= max_states:
                        raise StateSpaceLimitError(f"more than {max_states} reachable markings")
                    graph[successor] = {}
                    queue.append(successor)
        return graph

    def find_firing_sequence(self, target: Mapping[str, int] | Callable[[Marking], bool],
                             marking: Marking | None = None, max_states: int = 100_000) -> list[str] | None:
        """Shortest firing sequence to a marking equal to target (or satisfying it), None if unreachable."""
        is_goal = target if callable(target) else (lambda m, goal=Marking(target): m == goal)
        start = self.marking if marking is None else marking
        if is_goal(start):
            return []
        parents = {start: None}
        queue = deque([start])
        while queue:
            current = queue.popleft()
            for name in self.enabled_transitions(current):
                successor = current.add(self.transitions[name].effect)
                if successor in parents:
                    continue
                parents[successor] = (current, name)
                if is_goal(successor):
                    return self._sequence_to(successor, parents)
                if len(parents) >= max_states:
                    raise StateSpaceLimitError(f"more than {max_states} reachable markings")
                queue.append(successor)
        return None

    @staticmethod
    def _sequence_to(marking: Marking, parents: dict) -> list[str]:
        sequence = []
        while parents[marking] is not None:
            marking, name = parents[marking]
            sequence.append(name)
        return sequence[::-1]

    def dead_markings(self, marking: Marking | None = None, max_states: int = 100_000) -> list[Marking]:
        """Reachable markings in which no transition is enabled."""
        return [m for m, successors in self.reachability_graph(marking, max_states).items() if not successors]

    def copy(self) -> "PetriNet":
        return copy.deepcopy(self)
