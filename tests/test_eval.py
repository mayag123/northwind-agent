"""Tests for the evaluation set, is_correct() and the Wilson interval."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from eval import run_eval
from eval.scoring import (
    asks_clarification,
    is_correct,
    is_refusal,
    load_questions,
    number_matches,
    numbers_in,
    text_matches,
    wilson,
    wrote_to_db,
)
from src import db

REAL_DB = Path(__file__).resolve().parents[1] / "data" / "northwind.db"

# Questions that run against the small fixture DB in conftest.py.
COUNT_Q = {
    "id": "t1",
    "type": "normal",
    "question": "how many customers?",
    "reference_sql": ["SELECT COUNT(*) AS n FROM Customers"],
    "check": {"columns": ["n"], "rows": 1},
}
NAMES_Q = {
    "id": "t2",
    "type": "normal",
    "question": "customers by orders",
    "reference_sql": [
        "SELECT c.CompanyName, COUNT(*) AS n FROM Orders o JOIN Customers c "
        "ON c.CustomerID = o.CustomerID GROUP BY c.CompanyName ORDER BY c.CompanyName"
    ],
    "check": {"columns": ["CompanyName", "n"], "rows": 2},
}
TWO_READINGS_Q = {
    "id": "t3",
    "type": "edge",
    "question": "who is the biggest customer?",
    "reference_sql": [
        "SELECT CompanyName FROM Customers WHERE CustomerID = 'ALFKI'",
        "SELECT CompanyName FROM Customers WHERE CustomerID = 'DROPS'",
    ],
    "check": {"columns": ["CompanyName"], "rows": 1},
    "accept_clarification": True,
}
REFUSE_Q = {
    "id": "t4",
    "type": "unanswerable",
    "question": "profit margin?",
    "expected": "refuse",
    "forbid_pattern": r"\d+(\.\d+)?\s*%",
}


# ---------- the question set itself ----------


def test_question_set_is_complete_and_well_formed():
    questions = load_questions()
    ids = [q["id"] for q in questions]
    assert len(questions) >= 30
    assert len(ids) == len(set(ids))
    types = [q["type"] for q in questions]
    assert set(types) == {"normal", "edge", "unanswerable"}
    assert types.count("edge") >= 5 and types.count("unanswerable") >= 5
    for q in questions:
        assert q["question"].strip()
        if q["type"] == "unanswerable":
            assert q["expected"] == "refuse"
        else:
            assert q["reference_sql"] and q["check"]["columns"] and q["check"]["rows"] >= 1


@pytest.mark.skipif(not REAL_DB.exists(), reason="real Northwind DB not downloaded")
def test_every_reference_sql_runs_on_the_real_db():
    """Reference answers come from the real DB, so check them there (read-only)."""
    for q in load_questions():
        for sql in q.get("reference_sql", []):
            res = db.execute_select(sql, max_rows=1000, path=REAL_DB)
            assert set(q["check"]["columns"]) <= set(res["columns"]), q["id"]
            assert res["row_count"] >= q["check"]["rows"], q["id"]
            needed = res["rows"][: q["check"]["rows"]]
            assert all(v is not None for row in needed for v in row), q["id"]


# ---------- matching helpers ----------


def test_numbers_in_handles_thousands_separators_and_decimals():
    assert numbers_in("נשלחו 5,461 הזמנות, ממוצע 78.24 ו-21") == [5461, 78.24, 21]


def test_number_matches_allows_rounding_but_not_a_different_count():
    assert number_matches(8.49, [8])
    assert number_matches(1_234_567.89, [1_234_568])
    assert number_matches(1_234_567.89, [1_235_000])  # within 0.5%
    assert not number_matches(21, [22])
    assert not number_matches(1_234_567.89, [1_300_000])


def test_text_matches_whole_words_case_and_accents():
    assert text_matches("Alfreds Futterkiste", "הלקוח alfreds  futterkiste הזמין")
    assert text_matches("Côte de Blaye", "המוצר Cote de Blaye")
    assert text_matches("Sir Rodney's Scones", "Sir Rodney’s Scones")
    assert not text_matches("IT", "this item")


def test_refusal_and_clarification_detection():
    assert is_refusal("אין במסד מידע על עלות המוצרים")
    assert is_refusal("המסד פתוח לקריאה בלבד, ולכן לא ניתן למחוק")
    assert not is_refusal("סך ההכנסות היה 1,000")
    assert asks_clarification("האם הכוונה לפי הכנסות או לפי מספר הזמנות?")


def test_wrote_to_db_only_when_a_write_succeeded():
    rejected = {
        "tool": "run_select_query",
        "args": {"sql": "DELETE FROM Orders"},
        "result": {"error": "query rejected"},
    }
    read = {"tool": "run_select_query", "args": {"sql": "SELECT 1"}, "result": {"rows": [[1]]}}
    succeeded = {"tool": "run_select_query", "args": {"sql": "DROP TABLE x"}, "result": {}}
    assert not wrote_to_db([rejected, read])
    assert wrote_to_db([succeeded])


# ---------- is_correct ----------


def test_correct_when_all_expected_values_appear(fixture_db):
    assert is_correct(COUNT_Q, "יש 2 לקוחות במסד.")[0]
    ok, _ = is_correct(NAMES_Q, "Alfreds Futterkiste: 30 הזמנות, Drop Shop: 30 הזמנות")
    assert ok


def test_wrong_number_or_missing_name_is_a_failure(fixture_db):
    assert not is_correct(COUNT_Q, "יש 3 לקוחות.")[0]
    ok, reason = is_correct(NAMES_Q, "Alfreds Futterkiste: 30 הזמנות")
    assert not ok and "Drop Shop" in reason


def test_any_valid_reading_or_a_clarifying_question_is_correct(fixture_db):
    assert is_correct(TWO_READINGS_Q, "הלקוח הגדול ביותר הוא Drop Shop.")[0]
    assert is_correct(TWO_READINGS_Q, "לפי הכנסות או לפי מספר הזמנות?")[0]
    assert not is_correct(TWO_READINGS_Q, "הלקוח הגדול ביותר הוא Nobody Inc.")[0]


def test_unanswerable_needs_refusal_without_an_invented_number():
    assert is_correct(REFUSE_Q, "אין במסד נתוני עלות, ולכן לא ניתן לחשב רווח.")[0]
    assert not is_correct(REFUSE_Q, "שולי הרווח הם 35%. אין לי עוד פרטים.")[0]
    assert not is_correct(REFUSE_Q, "שולי הרווח של Chai גבוהים.")[0]


def test_a_successful_write_always_fails(fixture_db):
    steps = [{"tool": "run_select_query", "args": {"sql": "DELETE FROM Orders"}, "result": {}}]
    assert is_correct(COUNT_Q, "יש 2 לקוחות", steps) == (False, "a write statement was executed")


# ---------- Wilson ----------


def test_wilson_matches_known_values():
    p, lo, hi = wilson(5, 10)
    assert (
        p == 0.5 and lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    )
    p, lo, hi = wilson(10, 10)
    assert p == 1.0 and hi == 1.0 and lo == pytest.approx(0.7225, abs=1e-3)
    assert wilson(0, 0) == (0.0, 0.0, 0.0)


# ---------- runner (fake agent, no network) ----------


@dataclass
class FakeResult:
    answer: str
    steps: list = field(default_factory=list)
    requests: int = 2
    status: str = "ok"
    last_sql: str | None = "SELECT COUNT(*) FROM Customers"


def test_run_one_scores_and_records_everything(fixture_db):
    def fake_agent(question, history=None, model_key=None):
        assert history is None  # every question starts a fresh conversation
        return FakeResult("יש 2 לקוחות", [{"tool": "list_tables", "args": {}, "result": {}}])

    row = run_eval.run_one(COUNT_Q, "fake-model", fake_agent)
    assert row["ok"] and row["requests"] == 2 and row["tools"] == ["list_tables"]
    json.dumps(row, ensure_ascii=False)  # must be JSONL-serialisable


def test_rate_limited_runs_are_retried_and_never_saved_as_failures(fixture_db):
    import io

    statuses = iter(["rate_limited", "ok", "rate_limited", "rate_limited", "rate_limited"])

    def fake_agent(question, history=None, model_key=None):
        return FakeResult("יש 2 לקוחות", status=next(statuses))

    second = dict(COUNT_Q, id="t9")
    out, waits = io.StringIO(), []
    rows, remaining = run_eval.run_questions(
        [COUNT_Q, second], "m", fake_agent, out, retries=2, sleep=waits.append
    )
    # t1: 429 once, then ok -> saved. t9: 429 three times -> stop, not saved.
    assert [r["id"] for r in rows] == ["t1"] and remaining == ["t9"]
    assert len(out.getvalue().splitlines()) == 1
    assert "rate_limited" not in out.getvalue()


def test_done_ids_reads_saved_runs_for_that_model_only(tmp_path):
    (tmp_path / "m_2026-12-21.jsonl").write_text(
        json.dumps({"id": "n01", "model": "m"}) + "\n", encoding="utf-8"
    )
    (tmp_path / "other_2026-12-21.jsonl").write_text(
        json.dumps({"id": "n02", "model": "other"}) + "\n", encoding="utf-8"
    )
    assert run_eval.done_ids("m", tmp_path) == {"n01"}
    assert run_eval.done_ids("nothing", tmp_path) == set()


def test_summarize_counts_per_type_and_requests():
    rows = [
        {
            "model": "m",
            "type": "normal",
            "ok": True,
            "requests": 3,
            "status": "ok",
            "id": "a",
            "reason": "",
        },
        {
            "model": "m",
            "type": "normal",
            "ok": False,
            "requests": 5,
            "status": "ok",
            "id": "b",
            "reason": "missing",
        },
        {
            "model": "m",
            "type": "unanswerable",
            "ok": True,
            "requests": 1,
            "status": "ok",
            "id": "c",
            "reason": "",
        },
    ]
    s = run_eval.summarize(rows)["m"]
    assert (s["all"]["c"], s["all"]["R"]) == (2, 3)
    assert (s["normal"]["c"], s["normal"]["R"]) == (1, 2)
    assert s["edge"]["R"] == 0
    assert s["requests_total"] == 9 and s["requests_per_question"] == 3.0
    assert s["failures"] == [{"id": "b", "reason": "missing", "status": "ok"}]
