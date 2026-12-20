"""Tests for the three tools (src/tools.py). Tools must never raise: errors come back as JSON."""

import json

from src import tools

# ---------- list_tables ----------


def test_list_tables_returns_tables_and_views(fixture_db):
    result = tools.list_tables()
    assert set(result["tables"]) == {"Customers", "Orders", "Order Details", "Categories"}
    assert result["views"] == ["CustomerCountries"]


def test_list_tables_without_database_returns_error(tmp_path, monkeypatch):
    monkeypatch.setenv("NORTHWIND_DB", str(tmp_path / "missing.db"))
    assert "error" in tools.list_tables()


# ---------- describe_table ----------


def test_describe_table_columns_keys_and_samples(fixture_db):
    result = tools.describe_table("Orders")
    names = [c["name"] for c in result["columns"]]
    assert names == ["OrderID", "CustomerID", "OrderDate"]
    order_id = result["columns"][0]
    assert order_id["primary_key"] is True
    assert result["columns"][1]["references"] == "Customers.CustomerID"
    assert len(result["sample_rows"]) == 3


def test_describe_table_name_with_space(fixture_db):
    result = tools.describe_table("Order Details")
    assert result["table"] == "Order Details"
    assert "Quantity" in [c["name"] for c in result["columns"]]


def test_describe_table_is_case_insensitive_and_strips_quotes(fixture_db):
    assert tools.describe_table("customers")["table"] == "Customers"
    assert tools.describe_table('"Order Details"')["table"] == "Order Details"


def test_describe_table_unknown_table_lists_available(fixture_db):
    result = tools.describe_table("inventory")
    assert result["error"] == "no such table: inventory"
    assert "Orders" in result["available"]


def test_describe_table_injection_attempt_is_just_an_unknown_name(fixture_db):
    result = tools.describe_table("Customers); DROP TABLE Customers; --")
    assert "error" in result
    assert "Customers" in tools.list_tables()["tables"]


def test_describe_table_missing_argument(fixture_db):
    assert tools.describe_table("")["error"] == "missing argument: table"


# ---------- run_select_query ----------


def test_run_select_query_join(fixture_db):
    result = tools.run_select_query(
        "SELECT c.CompanyName, COUNT(*) AS n FROM Orders o "
        "JOIN Customers c ON o.CustomerID = c.CustomerID "
        "GROUP BY c.CompanyName ORDER BY c.CompanyName"
    )
    assert result["rows"] == [["Alfreds Futterkiste", 30], ["Drop Shop", 30]]
    assert result["truncated"] is False
    assert "note" not in result


def test_run_select_query_truncated_adds_note(fixture_db):
    result = tools.run_select_query("SELECT * FROM Orders")
    assert result["truncated"] is True
    assert "50" in result["note"]


def test_run_select_query_rejects_delete_and_keeps_data(fixture_db):
    result = tools.run_select_query("DELETE FROM Customers")
    assert result["error"].startswith("query rejected")
    assert tools.run_select_query("SELECT COUNT(*) FROM Customers")["rows"] == [[2]]


def test_run_select_query_rejects_stacked_drop(fixture_db):
    result = tools.run_select_query("SELECT 1; DROP TABLE Customers")
    assert "one statement" in result["error"]
    assert "Customers" in tools.list_tables()["tables"]


def test_run_select_query_bad_sql_returns_error_not_exception(fixture_db):
    result = tools.run_select_query("SELECT quantity FROM inventory")
    assert result == {"error": "no such table: inventory"}


def test_run_select_query_missing_argument(fixture_db):
    assert tools.run_select_query("")["error"] == "missing argument: sql"


# ---------- schemas and dispatch table ----------


def test_every_schema_has_a_function_and_results_are_json(fixture_db):
    names = [s["function"]["name"] for s in tools.TOOL_SCHEMAS]
    assert names == list(tools.FUNCTIONS)
    assert 2 <= len(names) <= 4  # project guidelines: 2-4 tools
    json.dumps(tools.list_tables())
    json.dumps(tools.describe_table("Categories"))  # includes a BLOB column
    json.dumps(tools.run_select_query("SELECT * FROM Categories"))
