"""Results cache shared by all studies and scripts.

One JSON file per (architecture, schedule, seed). A baseline that is feasible
in two budget studies, or a config that TPE proposes twice, is trained once.
"""

from __future__ import annotations

import json
from pathlib import Path

from search_space import config_key


class ResultCache:
    def __init__(self, runs_dir: str | Path):
        self.dir = Path(runs_dir) / "cache"
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, cfg: dict, schedule: str, seed: int) -> Path:
        return self.dir / f"{config_key(cfg)}_{schedule}_s{seed}.json"

    def get(self, cfg: dict, schedule: str = "proxy", seed: int = 0) -> dict | None:
        p = self._path(cfg, schedule, seed)
        return json.loads(p.read_text()) if p.exists() else None

    def put(self, cfg: dict, result: dict, schedule: str = "proxy", seed: int = 0) -> None:
        self._path(cfg, schedule, seed).write_text(json.dumps({"config": cfg, **result}, indent=2))

    def seeds(self, cfg: dict, schedule: str = "proxy") -> dict[int, dict]:
        """All cached results of one architecture and schedule, keyed by seed."""
        out = {}
        for p in self.dir.glob(f"{config_key(cfg)}_{schedule}_s*.json"):
            out[int(p.stem.rsplit("_s", 1)[1])] = json.loads(p.read_text())
        return dict(sorted(out.items()))

    def all(self) -> list[dict]:
        return [json.loads(p.read_text()) for p in sorted(self.dir.glob("*.json"))]
