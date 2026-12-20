"""Tests for the first-response tool-calling check (no network)."""

from types import SimpleNamespace

from eval.toolcall_check import first_call_ok


def _msg(*calls):
    return SimpleNamespace(
        tool_calls=[
            SimpleNamespace(function=SimpleNamespace(name=n, arguments=a)) for n, a in calls
        ]
        or None
    )


def test_known_tool_with_json_arguments_is_ok():
    assert first_call_ok(_msg(("list_tables", "{}"))) == (True, "list_tables")
    ok, detail = first_call_ok(_msg(("list_tables", ""), ("describe_table", '{"table":"Orders"}')))
    assert ok and detail == "list_tables,describe_table"


def test_text_answer_without_a_tool_call_fails():
    assert first_call_ok(_msg()) == (False, "no tool call")


def test_unknown_tool_fails():
    assert first_call_ok(_msg(("run_sql", "{}"))) == (False, "unknown tool: run_sql")


def test_broken_or_non_object_arguments_fail():
    assert first_call_ok(_msg(("describe_table", "{table: Orders"))) == (
        False,
        "bad JSON arguments for describe_table",
    )
    assert not first_call_ok(_msg(("describe_table", '["Orders"]')))[0]
