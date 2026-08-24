"""
SQLite results store. Append-only: every run — success or failure — becomes a
new row stamped with a timestamp and git SHA, so results.db is a full history
you can slice by commit to catch regressions, never a single current snapshot.
"""
import sqlite3
import subprocess
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "results.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_timestamp       TEXT NOT NULL,
    git_sha             TEXT NOT NULL,
    dataset_key         TEXT NOT NULL,
    openml_task_id      INTEGER NOT NULL,
    task_type           TEXT NOT NULL,
    competitor          TEXT NOT NULL,
    seed                INTEGER NOT NULL,
    status              TEXT NOT NULL,          -- success | crash | timeout | invalid_output
    failure_category    TEXT,                   -- taxonomy.CATEGORIES, NULL on success
    traceback           TEXT,
    metric_name         TEXT,
    metric_value        REAL,
    metric_ci_low       REAL,
    metric_ci_high      REAL,
    wall_clock_seconds  REAL,
    peak_rss_mb         REAL,
    prompt_tokens       INTEGER NOT NULL DEFAULT 0,
    completion_tokens   INTEGER NOT NULL DEFAULT 0,
    usd_cost            REAL NOT NULL DEFAULT 0.0,
    time_budget_s       REAL,
    extra_json          TEXT
);

CREATE INDEX IF NOT EXISTS idx_runs_key ON runs (dataset_key, competitor, seed);
"""


@dataclass
class RunRow:
    run_timestamp: str
    git_sha: str
    dataset_key: str
    openml_task_id: int
    task_type: str
    competitor: str
    seed: int
    status: str
    failure_category: str | None = None
    traceback: str | None = None
    metric_name: str | None = None
    metric_value: float | None = None
    metric_ci_low: float | None = None
    metric_ci_high: float | None = None
    wall_clock_seconds: float | None = None
    peak_rss_mb: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usd_cost: float = 0.0
    time_budget_s: float | None = None
    extra_json: str | None = None


def git_sha(repo_root: Path | None = None) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo_root,
                              capture_output=True, text=True, timeout=5)
        sha = out.stdout.strip()
        if sha:
            return sha
    except Exception:
        pass
    return "unknown"


@contextmanager
def connect(db_path: Path = DB_PATH):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")  # tolerate concurrent readers (report.py) while run.py writes
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def insert_run(row: RunRow, db_path: Path = DB_PATH) -> int:
    fields = asdict(row)
    cols = ", ".join(fields.keys())
    placeholders = ", ".join(f":{k}" for k in fields.keys())
    with connect(db_path) as conn:
        cur = conn.execute(f"INSERT INTO runs ({cols}) VALUES ({placeholders})", fields)
        return cur.lastrowid


def completed_keys(db_path: Path = DB_PATH) -> set[tuple[str, str, int]]:
    """(dataset_key, competitor, seed) triples that already have at least one
    row — used by --resume to skip work already attempted."""
    if not db_path.exists():
        return set()
    with connect(db_path) as conn:
        rows = conn.execute("SELECT DISTINCT dataset_key, competitor, seed FROM runs").fetchall()
    return {(r[0], r[1], r[2]) for r in rows}


def fetch_all(db_path: Path = DB_PATH):
    import pandas as pd
    if not db_path.exists():
        return pd.DataFrame()
    with connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM runs ORDER BY id", conn)
