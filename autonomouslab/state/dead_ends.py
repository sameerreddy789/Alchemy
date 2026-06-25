"""Dead Ends Registry for recording and checking failed experiment configurations."""

from __future__ import annotations

import json
import os
import hashlib
import threading
from typing import Any

class DeadEndsRegistry:
    def __init__(self, path: str = "state/dead_ends.json"):
        self.path = path
        self._lock = threading.Lock()
        self.dead_ends: list[dict[str, Any]] = []
        self.hash_set: set[str] = set()
        self._load()

    def _load(self) -> None:
        with self._lock:
            # Ensure folder exists
            dir_name = os.path.dirname(self.path)
            if dir_name and not os.path.exists(dir_name):
                os.makedirs(dir_name, exist_ok=True)

            if os.path.exists(self.path):
                try:
                    with open(self.path, "r", encoding="utf-8") as f:
                        self.dead_ends = json.load(f)
                    for entry in self.dead_ends:
                        config = entry.get("config", {})
                        h = self._hash_config(config)
                        self.hash_set.add(h)
                except Exception:
                    self.dead_ends = []
                    self.hash_set = set()
            else:
                self.dead_ends = []
                self.hash_set = set()

    def _save(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.dead_ends, f, indent=2, ensure_ascii=False)

    def _hash_config(self, config: dict[str, Any]) -> str:
        """Generate a canonical SHA-256 hash of a configuration dictionary."""
        # Sort keys and serialize
        serialized = json.dumps(config, sort_keys=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def is_dead_end(self, config: dict[str, Any]) -> bool:
        """Check if the given config matches a known dead-end."""
        h = self._hash_config(config)
        with self._lock:
            return h in self.hash_set

    def record_dead_end(
        self,
        config: dict[str, Any],
        failure_mode: str,
        description: str,
        recovery_attempted: str,
        gpu_hours_wasted: float,
        campaign_id: str,
        run_id: str,
        agent: str,
    ) -> None:
        """Record a configuration as a dead end."""
        h = self._hash_config(config)
        with self._lock:
            self.hash_set.add(h)
            entry = {
                "config_hash": h,
                "config": config,
                "failure_mode": failure_mode,
                "description": description,
                "recovery_attempted": recovery_attempted,
                "gpu_hours_wasted": gpu_hours_wasted,
                "campaign_id": campaign_id,
                "run_id": run_id,
                "agent": agent,
            }
            self.dead_ends.append(entry)
            self._save()
