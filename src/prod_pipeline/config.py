from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class BrandConfig:
    brand_id: str
    canonical_name: str
    aliases: List[str]
    exclusions: List[str]

    @classmethod
    def load(cls, path: str | Path) -> "BrandConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            brand_id=str(data["brand_id"]),
            canonical_name=str(data["canonical_name"]),
            aliases=[str(value) for value in data.get("aliases", [])],
            exclusions=[str(value) for value in data.get("exclusions", [])],
        )
