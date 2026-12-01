"""Cost log: every model and embedding call is recorded, and total spend is capped.

Safe across threads and processes through sqlite. The cap is checked before each call is
issued; crossing it raises BudgetExceeded, which callers must not swallow.
"""

import sqlite3
import threading
import time

from mosaic import config


class BudgetExceeded(RuntimeError):
    """Raised when the logged spend has reached the cap."""


_SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    ts REAL NOT NULL,
    model TEXT NOT NULL,
    tag TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    cached INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_calls_tag ON calls(tag);
"""


class CostLedger:
    """SQLite log of the model and embedding calls with their cost, and the spending cap."""

    def __init__(self, db_path=None, cap_usd: float = config.BUDGET_CAP_USD):
        """Open the log and create its table if it is missing.

        Args:
            db_path: SQLite file; `config.LEDGER_DB` when omitted.
            cap_usd: Cap on the total logged spend, in USD.
        """
        self.db_path = str(db_path or config.LEDGER_DB)
        self.cap_usd = cap_usd
        self._lock = threading.Lock()
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self):
        return sqlite3.connect(self.db_path, timeout=60)

    def spent(self) -> float:
        """Return the total logged spend in USD."""
        with self._conn() as c:
            row = c.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM calls").fetchone()
        return row[0]

    def spent_by_tag(self) -> dict:
        """Return the spend and the number of logged calls per tag, largest spend first.

        Returns:
            A dict from tag to `{"usd": spend, "calls": number of calls}`; cache hits count as
            calls.
        """
        with self._conn() as c:
            rows = c.execute(
                "SELECT tag, SUM(cost_usd), COUNT(*) FROM calls GROUP BY tag ORDER BY 2 DESC"
            ).fetchall()
        return {t: {"usd": u, "calls": n} for t, u, n in rows}

    def check(self) -> None:
        """Raise BudgetExceeded if the logged spend has reached the cap."""
        spent = self.spent()
        if spent >= self.cap_usd:
            raise BudgetExceeded(f"spent ${spent:.2f} >= cap ${self.cap_usd:.2f}")

    def record(
        self, model: str, tag: str, input_tokens: int, output_tokens: int, cached: bool = False
    ) -> float:
        """Log one call and return its cost in USD.

        The cost follows the prices per million tokens in `config.PRICES`; a cached call is
        logged at zero cost.

        Raises:
            KeyError: If `config.PRICES` has no entry for `model`.
        """
        prices = config.PRICES[model]
        cost = (
            0.0
            if cached
            else (input_tokens * prices["input"] + output_tokens * prices["output"]) / 1e6
        )
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO calls VALUES (?,?,?,?,?,?,?)",
                (time.time(), model, tag, input_tokens, output_tokens, cost, int(cached)),
            )
        return cost
