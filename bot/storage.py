"""Local JSON storage for confirmed transactions (swap-in point for backend API)."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parents[1] / "data"
TRANSACTIONS_FILE = DATA_DIR / "saved_transactions.json"


def save_transaction(payload: dict[str, Any]) -> None:
    """Append a confirmed transaction to data/saved_transactions.json atomically."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    transactions: list[dict] = []
    if TRANSACTIONS_FILE.exists():
        try:
            with open(TRANSACTIONS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    transactions = data
                else:
                    logger.warning("Invalid transactions file format; resetting to empty list.")
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to read transactions file: %s. Resetting.", exc)

    record = {**payload, "saved_at": datetime.now(tz=timezone.utc).isoformat()}
    transactions.append(record)

    tmp_path = TRANSACTIONS_FILE.with_suffix(".tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(transactions, f, ensure_ascii=False, indent=2)
        tmp_path.replace(TRANSACTIONS_FILE)
        logger.info("Transaction saved to %s (total: %d)", TRANSACTIONS_FILE, len(transactions))
    except OSError as exc:
        logger.error("Failed to write transactions file: %s", exc)
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def get_transaction_count() -> int:
    """Return the number of saved transactions."""
    if not TRANSACTIONS_FILE.exists():
        return 0
    try:
        with open(TRANSACTIONS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return len(data) if isinstance(data, list) else 0
    except (json.JSONDecodeError, OSError):
        return 0
