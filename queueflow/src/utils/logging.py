from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(message)s")


def log_event(level: int, event: str, **fields: Any) -> None:
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "level": logging.getLevelName(level),
        "event": event,
        **fields,
    }
    logging.log(level, json.dumps(payload, ensure_ascii=False))


def info(event: str, **fields: Any) -> None:
    log_event(logging.INFO, event, **fields)


def warn(event: str, **fields: Any) -> None:
    log_event(logging.WARNING, event, **fields)


def error(event: str, **fields: Any) -> None:
    log_event(logging.ERROR, event, **fields)
