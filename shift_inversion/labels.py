from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class Labels:
    values: tuple[str, ...]

    def __post_init__(self):
        values = tuple(self.values)
        if len(values) < 2 or any(not isinstance(v, str) or not v for v in values) or len(set(values)) != len(values):
            raise ValueError('at least two unique labels are required')
        object.__setattr__(self, 'values', values)

    def order(self):
        return {name: i for i, name in enumerate(self.values)}
