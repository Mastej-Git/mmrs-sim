from dataclasses import dataclass, field
from functools import cached_property


@dataclass(frozen=True)
class Transition:
    name: str
    inputs: dict[str, int]
    outputs: dict[str, int]
    description: str = ""
    data: dict = field(default_factory=dict)

    @cached_property
    def effect(self) -> dict[str, int]:
        """Token change caused by firing: outputs minus inputs, zero entries dropped."""
        change = dict(self.outputs)
        for place, weight in self.inputs.items():
            change[place] = change.get(place, 0) - weight
        return {place: n for place, n in change.items() if n}
