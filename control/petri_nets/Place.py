from dataclasses import dataclass, field


@dataclass(frozen=True)
class Place:
    name: str
    capacity: int | None = None
    description: str = ""
    data: dict = field(default_factory=dict)
