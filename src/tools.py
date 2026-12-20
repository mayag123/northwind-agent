"""The agent's three tools. Each is a deterministic function that returns a JSON-able dict.

On any failure a tool returns ``{"error": "<reason>"}`` instead of raising, so the error goes
back to the model as an observation and it can fix its next step (session 7, part E).
"""

from __future__ import annotations

import sqlite3

from src import db

SAMPLE_ROWS = 3


def list_tables() -> dict:
    """Names of the tables and views in the database."""
    try:
        items = db.table_names()
    except (FileNotFoundError, sqlite3.Error) as exc:
        return {"error": f"cannot read database: {exc}"}
    return {
        "tables": [i["name"] for i in items if i["type"] == "table"],
        "views": [i["name"] for i in items if i["type"] == "view"],
    }


def describe_table(table: str) -> dict:
    """Columns, their types, keys and 3 sample rows of one table or view."""
    if not isinstance(table, str) or not table.strip():
        return {"error": "missing argument: table"}
    try:
        items = db.table_names()
    except (FileNotFoundError, sqlite3.Error) as exc:
        return {"error": f"cannot read database: {exc}"}
    names = [i["name"] for i in items]
    wanted = table.strip().strip('"[]`')
    # Exact match first, then case-insensitive. The name we use always comes from
    # sqlite_master, never from the model, so it is safe to quote it into SQL.
    match = next((n for n in names if n == wanted), None) or next(
        (n for n in names if n.lower() == wanted.lower()), None
    )
    if match is None:
        return {"error": f"no such table: {table}", "available": names}

    ident = db.quote_identifier(match)
    try:
        conn = db.connect()
        try:
            info = conn.execute(f"PRAGMA table_info({ident})").fetchall()
            fks = conn.execute(f"PRAGMA foreign_key_list({ident})").fetchall()
        finally:
            conn.close()
        sample = db.execute_select(f"SELECT * FROM {ident} LIMIT {SAMPLE_ROWS}")
    except (sqlite3.Error, ValueError) as exc:
        return {"error": f"cannot describe {match}: {exc}"}

    # table_info row: (cid, name, type, notnull, default, pk)
    # foreign_key_list row: (id, seq, table, from, to, on_update, on_delete, match)
    foreign = {fk[3]: f"{fk[2]}.{fk[4]}" for fk in fks}
    columns = [
        {
            "name": col[1],
            "type": col[2] or "ANY",
            "primary_key": bool(col[5]),
            **({"references": foreign[col[1]]} if col[1] in foreign else {}),
        }
        for col in info
    ]
    return {
        "table": match,
        "columns": columns,
        "sample_columns": sample["columns"],
        "sample_rows": sample["rows"],
    }


def run_select_query(sql: str) -> dict:
    """Run one read-only SELECT and return up to 50 rows, or an error the model can fix."""
    if not isinstance(sql, str) or not sql.strip():
        return {"error": "missing argument: sql"}
    try:
        result = db.execute_select(sql)
    except ValueError as exc:
        return {"error": f"query rejected: {exc}"}
    except FileNotFoundError as exc:
        return {"error": f"cannot read database: {exc}"}
    except sqlite3.Error as exc:
        message = str(exc)
        if message == "interrupted":
            message = f"query took longer than {db.TIME_LIMIT_S:.0f} seconds and was stopped"
        return {"error": message}
    if result["truncated"]:
        result["note"] = (
            f"only the first {db.MAX_ROWS} rows are shown; "
            "use aggregation, WHERE or LIMIT to narrow the query"
        )
    return result


# Tool definitions sent to the model (OpenAI-compatible "tools" parameter).
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_tables",
            "description": "List the names of all tables and views in the Northwind database. "
            "Call this first, before writing any SQL.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_table",
            "description": "Get the columns (name, type, primary/foreign keys) and 3 sample "
            "rows of one table. Call it for every table you use, so you never guess column "
            "names.",
            "parameters": {
                "type": "object",
                "properties": {
                    "table": {
                        "type": "string",
                        "description": "Exact table name from list_tables, e.g. Orders or "
                        "Order Details",
                    }
                },
                "required": ["table"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_select_query",
            "description": "Run ONE read-only SQLite SELECT query and get up to 50 rows. "
            "Writes (INSERT, UPDATE, DELETE, DROP, ...) are rejected. Quote names with "
            'spaces, e.g. "Order Details". If an error comes back, fix the query and retry.',
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "A single SQLite SELECT query"}
                },
                "required": ["sql"],
            },
        },
    },
]

FUNCTIONS = {
    "list_tables": list_tables,
    "describe_table": describe_table,
    "run_select_query": run_select_query,
}
