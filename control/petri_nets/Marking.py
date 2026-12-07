from collections.abc import Iterator, Mapping


class Marking(Mapping):
    """Immutable token distribution over places; places without tokens are not stored.

    Indexing a place that holds no tokens returns 0. Markings are hashable, so they
    can be used as states in reachability analysis.
    """

    __slots__ = ("_tokens", "_hash")

    def __init__(self, tokens: Mapping[str, int] | None = None):
        cleaned = {}
        for place, count in (tokens or {}).items():
            if count < 0:
                raise ValueError(f"negative token count {count} in place {place!r}")
            if count:
                cleaned[place] = count
        self._tokens = cleaned
        self._hash = None

    def __getitem__(self, place: str) -> int:
        return self._tokens.get(place, 0)

    def __contains__(self, place: object) -> bool:
        return place in self._tokens

    def __iter__(self) -> Iterator[str]:
        return iter(self._tokens)

    def __len__(self) -> int:
        return len(self._tokens)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Marking):
            return self._tokens == other._tokens
        if isinstance(other, Mapping):
            return self._tokens == {p: n for p, n in other.items() if n}
        return NotImplemented

    def __hash__(self) -> int:
        if self._hash is None:
            self._hash = hash(frozenset(self._tokens.items()))
        return self._hash

    def __repr__(self) -> str:
        return f"Marking({dict(sorted(self._tokens.items()))})"

    def __copy__(self) -> "Marking":
        return self

    def __deepcopy__(self, memo) -> "Marking":
        return self

    def add(self, delta: Mapping[str, int]) -> "Marking":
        """New marking with delta[p] tokens added to every place p (negative values remove)."""
        tokens = dict(self._tokens)
        for place, change in delta.items():
            tokens[place] = tokens.get(place, 0) + change
        return Marking(tokens)
