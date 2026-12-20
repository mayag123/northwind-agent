"""Tests for the read-only layer (src/db.py). Each test: arrange, act, assert."""

import sqlite3

import pytest

from src import db

# ---------- validate_select: what is allowed ----------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM Customers",
        "  select CompanyName from Customers;  ",
        "WITH t AS (SELECT 1 AS x) SELECT x FROM t",
        "SELECT * FROM Customers WHERE CompanyName = 'Drop Shop'",  # keyword inside a literal
        'SELECT "Update" FROM t',  # keyword as a quoted identifier
        "SELECT 1 -- delete this comment",
    ],
)
def test_validate_select_accepts_read_queries(sql):
    assert db.validate_select(sql) is None


# ---------- validate_select: what is rejected ----------


@pytest.mark.parametrize(
    ("sql", "reason_part"),
    [
        ("", "empty"),
        ("   ", "empty"),
        ("DELETE FROM Customers", "only SELECT"),
        ("UPDATE Customers SET Country = 'X'", "only SELECT"),
        ("DROP TABLE Customers", "only SELECT"),
        ("INSERT INTO Customers VALUES ('A','B','C')", "only SELECT"),
        ("PRAGMA table_info(Customers)", "only SELECT"),
        ("SELECT 1; DROP TABLE Customers", "one statement"),
        ("SELECT 1; SELECT 2", "one statement"),
        ("WITH x AS (DELETE FROM Customers RETURNING *) SELECT * FROM x", "forbidden keyword"),
        ("SELECT * FROM Customers /* ok */ ; DELETE FROM Customers", "one statement"),
    ],
)
def test_validate_select_rejects_writes_and_multiple_statements(sql, reason_part):
    reason = db.validate_select(sql)
    assert reason is not None
    assert reason_part in reason


# ---------- the connection itself is read-only (layer 1, independent of layer 2) ----------


def test_connection_is_read_only_even_without_validation(fixture_db):
    conn = db.connect()
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM Customers")
    finally:
        conn.close()
    # the data is still there
    check = sqlite3.connect(fixture_db)
    assert check.execute("SELECT COUNT(*) FROM Customers").fetchone()[0] == 2
    check.close()


def test_connect_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        db.connect(tmp_path / "nope.db")


# ---------- execute_select: limits ----------


def test_execute_select_truncates_at_max_rows(fixture_db):
    result = db.execute_select("SELECT * FROM Orders")
    assert result["row_count"] == db.MAX_ROWS
    assert result["truncated"] is True


def test_execute_select_not_truncated_when_small(fixture_db):
    result = db.execute_select("SELECT CustomerID FROM Customers ORDER BY CustomerID")
    assert result == {
        "columns": ["CustomerID"],
        "rows": [["ALFKI"], ["DROPS"]],
        "row_count": 2,
        "truncated": False,
    }


def test_execute_select_time_limit_stops_long_query(fixture_db):
    endless = (
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n"
    )
    with pytest.raises(sqlite3.OperationalError, match="interrupted"):
        db.execute_select(endless, time_limit_s=0.2)


def test_execute_select_rejected_query_raises_value_error(fixture_db):
    with pytest.raises(ValueError):
        db.execute_select("DELETE FROM Customers")


def test_blob_values_are_json_safe(fixture_db):
    result = db.execute_select("SELECT Picture FROM Categories")
    assert result["rows"] == [["<binary 4 bytes>"]]
