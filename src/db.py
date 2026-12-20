"""Read-only access to the Northwind SQLite database.

Security rule (sessions 7 and 10): the agent may only read. It is enforced in code, in layers,
so that it does not depend on the prompt or on the model behaving well:

1. The connection is opened with ``mode=ro``: SQLite itself rejects any write.
2. ``validate_select`` accepts exactly one SELECT / WITH statement and rejects write keywords.
3. Every query has a row limit (``MAX_ROWS``) and a time limit (``TIME_LIMIT_S``).
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "northwind.db"
MAX_ROWS = 50
TIME_LIMIT_S = 5.0

_WRITE_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|"
    r"REINDEX|TRUNCATE|GRANT|REVOKE|BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE)\b",
    re.IGNORECASE,
)
# String literals, quoted identifiers and comments are removed before checking keywords,
# so a customer called 'Drop Shop' or a column "Update" does not trigger a false rejection.
_LITERALS_AND_COMMENTS = re.compile(
    r"'(?:[^']|'')*'"  # 'string literal'
    r'|"(?:[^"]|"")*"'  # "quoted identifier"
    r"|\[[^\]]*\]"  # [bracketed identifier]
    r"|`[^`]*`"  # `backtick identifier`
    r"|--[^\n]*"  # -- line comment
    r"|/\*.*?\*/",  # /* block comment */
    re.DOTALL,
)


def db_path() -> Path:
    """Database location: ``NORTHWIND_DB`` if set, otherwise ``data/northwind.db``."""
    value = os.environ.get("NORTHWIND_DB", "").strip()
    return Path(value) if value else DEFAULT_DB


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    """Open the database read-only. Raises FileNotFoundError if it does not exist."""
    p = Path(path) if path else db_path()
    if not p.is_file():
        raise FileNotFoundError(f"database not found: {p}")
    uri = p.resolve().as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def validate_select(sql: str) -> str | None:
    """Return None if ``sql`` is a single read-only query, otherwise the reason it is rejected."""
    if not isinstance(sql, str) or not sql.strip():
        return "empty query"
    stripped = _LITERALS_AND_COMMENTS.sub(" ", sql).strip()
    body = stripped.rstrip(";").strip()
    if ";" in body:
        return "only one statement is allowed"
    first = body.split(None, 1)[0].upper() if body else ""
    if first not in ("SELECT", "WITH"):
        return "only SELECT queries are allowed (the database is read-only)"
    match = _WRITE_KEYWORDS.search(body)
    if match:
        return f"forbidden keyword: {match.group(1).upper()} (the database is read-only)"
    return None


def to_jsonable(value):
    """Convert one SQLite value to something json.dumps can handle (BLOBs are summarised)."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<binary {len(bytes(value))} bytes>"
    return value


def execute_select(
    sql: str,
    params: tuple = (),
    *,
    max_rows: int = MAX_ROWS,
    time_limit_s: float = TIME_LIMIT_S,
    path: str | Path | None = None,
) -> dict:
    """Run a validated SELECT. Returns columns, rows, row_count and truncated.

    Raises ValueError for a rejected query and sqlite3.Error for a database error; the tool
    layer turns both into ``{"error": ...}``.
    """
    reason = validate_select(sql)
    if reason:
        raise ValueError(reason)
    deadline = time.monotonic() + time_limit_s
    conn = connect(path)
    try:
        # Called every N SQLite VM steps; a non-zero return aborts the query ("interrupted").
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        cur = conn.execute(sql, params)
        columns = [d[0] for d in cur.description or []]
        fetched = cur.fetchmany(max_rows + 1)
    finally:
        conn.close()
    truncated = len(fetched) > max_rows
    rows = [[to_jsonable(v) for v in row] for row in fetched[:max_rows]]
    return {"columns": columns, "rows": rows, "row_count": len(rows), "truncated": truncated}


def table_names(path: str | Path | None = None) -> list[dict]:
    """All user tables and views, from sqlite_master (no SQL built from user input)."""
    conn = connect(path)
    try:
        cur = conn.execute(
            "SELECT name, type FROM sqlite_master "
            "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY type, name"
        )
        return [{"name": name, "type": kind} for name, kind in cur.fetchall()]
    finally:
        conn.close()


def quote_identifier(name: str) -> str:
    """Quote an identifier for SQLite. Only call this with a name taken from sqlite_master."""
    return '"' + name.replace('"', '""') + '"'
