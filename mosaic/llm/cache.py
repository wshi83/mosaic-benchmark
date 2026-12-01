"""Persistent response cache keyed by (model, sha256 of the request payload).

Oracle calls f(row, condition) are deterministic in the setup of UQE (Dai et al., 2024), so
cache hits are shared across trials and across methods (UQE and UDF use the same per-row
prompts), which keeps the cost of the full set of runs low.
"""

import hashlib
import json
import sqlite3
import threading

from mosaic import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cache (
    key TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    response TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL
);
"""


def request_key(model: str, payload: dict) -> str:
    """Return the cache key of a request: `<model>:<SHA-256 of the payload>`.

    The payload is hashed as JSON with sorted keys, so the order of its dictionary keys does
    not change the key.
    """
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return model + ":" + hashlib.sha256(blob.encode()).hexdigest()


class ResponseCache:
    """SQLite store of model responses and their token counts, one row per request key."""

    def __init__(self, db_path=None):
        """Open the cache and create its table if it is missing.

        Args:
            db_path: SQLite file; `config.CACHE_DB` when omitted.
        """
        self.db_path = str(db_path or config.CACHE_DB)
        self._lock = threading.Lock()
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self):
        return sqlite3.connect(self.db_path, timeout=60)

    def get(self, key: str):
        """Return the cached entry for `key`, or None when there is none.

        Returns:
            A dict with the keys `response`, `input_tokens` and `output_tokens`, or None.
        """
        with self._conn() as c:
            row = c.execute(
                "SELECT response, input_tokens, output_tokens FROM cache WHERE key=?", (key,)
            ).fetchone()
        if row is None:
            return None
        return {"response": row[0], "input_tokens": row[1], "output_tokens": row[2]}

    def put(
        self, key: str, model: str, response: str, input_tokens: int, output_tokens: int
    ) -> None:
        """Store a response and its token counts under `key`, replacing any earlier entry."""
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?)",
                (key, model, response, input_tokens, output_tokens),
            )
