"""Tests for app.py: the helper functions, and the whole page with Streamlit's AppTest.

run_agent is replaced by a fake, so there are no network calls and no API key is needed.
"""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app
from src import agent
from src.agent import AgentResult, Step
from src.llm import load_models

TABLE = {
    "columns": ["CompanyName", "Orders"],
    "rows": [["Speedy Express", 5335], ["United Package", 5486], ["Federal Shipping", 5461]],
    "row_count": 3,
    "truncated": False,
}


# --- Helpers -----------------------------------------------------------------------------


def test_to_dataframe_builds_columns_and_rows():
    df = app.to_dataframe(TABLE)
    assert list(df.columns) == ["CompanyName", "Orders"]
    assert len(df) == 3


def test_to_dataframe_none_when_nothing_to_show():
    assert app.to_dataframe(None) is None
    assert app.to_dataframe({"error": "no such table"}) is None


def test_chart_columns_text_and_number():
    assert app.chart_columns(app.to_dataframe(TABLE)) == ("CompanyName", "Orders")


def test_chart_columns_number_first_is_swapped():
    df = pd.DataFrame({"n": [1, 2], "name": ["a", "b"]})
    assert app.chart_columns(df) == ("name", "n")


@pytest.mark.parametrize(
    "df",
    [
        pd.DataFrame({"a": ["x"], "b": ["y"]}),  # no number
        pd.DataFrame({"a": [1], "b": [2]}),  # no text
        pd.DataFrame({"a": ["x"], "b": [1], "c": [2]}),  # three columns
        pd.DataFrame({"a": [], "b": []}),  # empty
        None,
    ],
)
def test_chart_columns_none_when_not_one_text_one_number(df):
    assert app.chart_columns(df) is None


def chart_spec(df):
    label, value = app.chart_columns(df)
    return app.bar_chart(df, label, value).to_dict()


def test_bar_chart_keeps_the_table_order():
    """A "top 5" answer is sorted largest first by the SQL; the bars must not be re-sorted."""
    df = pd.DataFrame({"CustomerID": ["LAZYK", "BERGS", "ANATR"], "Revenue": [187.0, 120.0, 114.0]})
    spec = chart_spec(df)
    assert spec["encoding"]["y"]["sort"] is None
    assert [r["label"] for r in spec["datasets"][spec["data"]["name"]]] == [
        "LAZYK",
        "BERGS",
        "ANATR",
    ]


def test_bar_chart_axis_starts_at_zero_and_keeps_the_column_names():
    spec = chart_spec(app.to_dataframe(TABLE))
    assert spec["encoding"]["x"]["scale"]["domainMin"] == 0
    assert spec["encoding"]["x"]["title"] == "Orders"
    assert spec["encoding"]["y"]["title"] == "CompanyName"


def test_bar_chart_negative_values_still_fit():
    df = pd.DataFrame({"name": ["a", "b"], "change": [-5.0, 3.0]})
    assert chart_spec(df)["encoding"]["x"]["scale"]["domainMin"] == -5.0


def test_bar_chart_column_names_with_colon_and_dot():
    """Altair reads ':' and '.' in a field name as syntax, so the chart renames the columns."""
    df = pd.DataFrame({"Ship.Name": ["x", "y"], "Total: 2023": [1, 2]})
    spec = chart_spec(df)
    assert spec["encoding"]["x"]["field"] == "value"
    assert spec["encoding"]["x"]["title"] == "Total: 2023"


def test_csv_has_bom_so_hebrew_opens_in_excel():
    data = app.to_csv_bytes(pd.DataFrame({"שם": ["דני"]}))
    assert data.startswith(b"\xef\xbb\xbf")
    assert "דני" in data.decode("utf-8-sig")


def test_shorten_result_cuts_long_row_lists():
    result = {"columns": ["n"], "rows": [[i] for i in range(50)]}
    short = app.shorten_result(result)
    assert len(short["rows"]) == app.MAX_ROWS_IN_STEP
    assert short["rows_shown"] == "10 of 50"
    assert len(result["rows"]) == 50  # the original is not changed


def test_chat_history_keeps_only_role_and_content():
    messages = [
        {"role": "user", "content": "שאלה"},
        {"role": "assistant", "content": "תשובה", "sql": "SELECT 1", "steps": []},
    ]
    assert app.chat_history(messages) == [
        {"role": "user", "content": "שאלה"},
        {"role": "assistant", "content": "תשובה"},
    ]


def test_result_to_message_has_what_the_screen_needs():
    result = AgentResult(
        answer="3 משלחים",
        steps=[Step("run_select_query", {"sql": "SELECT 1"}, TABLE)],
        requests=2,
    )
    msg = app.result_to_message(result, "GPT-OSS 120B (Groq)")
    assert msg["sql"] == "SELECT 1"
    assert msg["table"] == TABLE
    assert msg["model"] == "GPT-OSS 120B (Groq)"
    assert msg["requests"] == 2


# --- The whole page (AppTest) ------------------------------------------------------------


@pytest.fixture
def fake_agent(monkeypatch, fixture_db):
    """Replace run_agent; record every call. The answer can be changed per test."""
    calls = []
    answer = {
        "result": AgentResult(
            answer="United Package שלח הכי הרבה הזמנות.",
            steps=[
                Step("list_tables", {}, {"tables": ["Orders"]}),
                Step("run_select_query", {"sql": "SELECT ..."}, TABLE),
            ],
            requests=3,
        )
    }

    def fake_run_agent(question, history=None, *, model_key=None, **kwargs):
        calls.append({"question": question, "history": history, "model_key": model_key})
        return answer["result"]

    monkeypatch.setattr(agent, "run_agent", fake_run_agent)
    return calls, answer


def start_app():
    at = AppTest.from_file("../app.py", default_timeout=30)
    at.run()
    assert not at.exception
    return at


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_page_loads_with_sidebar_and_examples(fake_agent):
    at = start_app()
    assert at.title[0].value == "סוכן נתונים Northwind"
    assert len(at.selectbox[0].options) >= 2  # model picker from models.yaml
    assert at.info[0].value == app.READ_ONLY_NOTICE
    labels = [b.label for b in at.button]
    assert all(q in labels for q in app.EXAMPLE_QUESTIONS)
    assert "שיחה חדשה" in labels


def test_example_button_asks_the_agent_and_shows_table(fake_agent):
    calls, _ = fake_agent
    at = start_app()
    button(at, "כמה הזמנות שלח כל משלח?").click().run()
    assert not at.exception
    assert calls[0]["question"] == "כמה הזמנות שלח כל משלח?"
    assert len(at.dataframe) == 1
    expander_labels = [e.label for e in at.expander]
    assert "SQL שהורץ" in expander_labels
    assert "צעדי הסוכן (2)" in expander_labels


def test_chat_input_sends_history_and_selected_model(fake_agent):
    calls, _ = fake_agent
    at = start_app()
    at.chat_input[0].set_value("שאלה ראשונה").run()
    at.selectbox[0].select_index(1).run()
    at.chat_input[0].set_value("ומה לגבי 2022?").run()
    assert calls[1]["question"] == "ומה לגבי 2022?"
    assert [m["role"] for m in calls[1]["history"]] == ["user", "assistant"]
    # The picker shows labels; run_agent must get the matching key from models.yaml.
    _, models = load_models()
    assert models[calls[1]["model_key"]]["label"] == at.selectbox[0].options[1]
    assert calls[1]["model_key"] != calls[0]["model_key"]


def test_new_chat_clears_the_conversation(fake_agent):
    at = start_app()
    at.chat_input[0].set_value("שאלה").run()
    assert len(at.session_state["messages"]) == 2
    button(at, "שיחה חדשה").click().run()
    assert at.session_state["messages"] == []


def test_error_status_is_shown_as_message_not_traceback(fake_agent):
    _, answer = fake_agent
    answer["result"] = AgentResult(
        answer=agent.MSG_AUTH, status="provider_error", error="AuthenticationError: 401"
    )
    at = start_app()
    at.chat_input[0].set_value("שאלה").run()
    assert not at.exception
    assert at.error[0].value == agent.MSG_AUTH
    assert "401" not in at.error[0].value  # the technical detail is never shown
