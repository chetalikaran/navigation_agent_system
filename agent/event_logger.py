from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class EventLogger:
    """Append structured navigation events to a JSONL file."""

    def __init__(self, log_path: str | Path):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **details: Any) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **details,
        }

        try:
            with self.log_path.open("a", encoding="utf-8") as file:
                file.write(
                    json.dumps(record, ensure_ascii=False, default=str) + "\n"
                )
        except OSError:
            # Logging must never interrupt navigation.
            pass
