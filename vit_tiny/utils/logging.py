from dataclasses import dataclass, field
from typing import Dict, List
from pathlib import Path
import json


@dataclass
class MetricHistory:
    values: Dict[str, List[float]] = field(default_factory=dict)

    def log(self, key: str, value: float):
        if key not in self.values:
            self.values[key] = []
        self.values[key].append(float(value))

    def to_json(self, path: str):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w") as f:
            json.dump(self.values, f, indent=2)
