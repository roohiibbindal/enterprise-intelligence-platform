"""Append-only log of model outputs served by the API, for monitoring (Milestone 11).

Each line is one JSON record. Complaint text is never written: only a SHA-256 prefix (to
spot repeats), its length and the inputs and outputs monitoring needs.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_lock = threading.Lock()


def text_fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class PredictionLog:
    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, kind: str, record: dict[str, Any]) -> None:
        entry = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "kind": kind, **record}
        line = json.dumps(entry, ensure_ascii=False, default=str)
        with _lock:  # one writer at a time; lines never interleave
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def read(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x]
