import json
import time
from pathlib import Path

BASE = Path(__file__).parent
LOG_PATH = BASE / "db" / "audit.log"


def log_event(event: str, **fields) -> None:
    """Append one JSON line to the audit log."""
    record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **fields}
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
