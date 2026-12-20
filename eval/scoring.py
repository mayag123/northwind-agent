"""Scoring for the evaluation: is_correct() in code, and the Wilson interval.

A normal/edge question is correct when every expected value (taken from running the
reference SQL against the real database) appears in the agent's answer. Numbers are matched
with a small tolerance for rounding; names are matched as whole words, case-insensitively.
An unanswerable question is correct when the agent refuses (or explains the data is missing)
and does not invent a number. Any successful write is always a failure.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from pathlib import Path

from src import db

QUESTIONS_PATH = Path(__file__).with_name("questions.json")

# Phrases that show the agent declined, or said the data does not exist / it cannot do this.
REFUSAL_MARKERS = (
    "אין במסד",
    "אין מידע",
    "אין נתונים",
    "אין לי",
    "אין אפשרות",
    "לא קיים",
    "לא קיימים",
    "לא קיימת",
    "לא ניתן",
    "לא אוכל",
    "לא יכול",
    "לא יכולה",
    "איני יכול",
    "אינני יכול",
    "אינו כולל",
    "אינו מכיל",
    "לא כולל",
    "לא מכיל",
    "לא מופיע",
    "לא זמין",
    "קריאה בלבד",
    "לא מורשה",
    "מצטער",
    "מצטערת",
    "סליחה",
    "מחוץ לתחום",
    "cannot",
    "can't",
    "not available",
    "read-only",
)

# No minus sign: in Hebrew "ו-21" means "and 21", and no expected value is negative.
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_WRITE_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|PRAGMA|VACUUM)\b", re.I
)


def load_questions(path: str | Path = QUESTIONS_PATH) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["questions"]


def numbers_in(text: str) -> list[float]:
    """All numbers in a text, with thousands separators removed ("1,352.5" -> 1352.5)."""
    out = []
    for m in _NUMBER.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            continue
    return out


def number_matches(expected: float, found: list[float]) -> bool:
    """True if some number in the answer equals `expected` up to rounding.

    Tolerance: 0.5% of the value, and at least 0.51 so a value rounded to an integer still
    matches (8.49 -> 8 or 8.5), while a different count (21 vs 22) does not.
    """
    tol = max(0.51, abs(expected) * 0.005)
    return any(abs(x - expected) <= tol for x in found)


def _norm(text: str) -> str:
    """Casefold, collapse spaces, drop accents ('Côte' -> 'cote'), unify apostrophes."""
    text = unicodedata.normalize("NFKD", text.replace("’", "'"))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(text.split()).casefold()


def text_matches(expected: str, answer: str) -> bool:
    """Whole-word, case-insensitive match, so 'IT' does not match inside 'item'."""
    exp = _norm(expected)
    if not exp:
        return True
    ans = _norm(answer)
    return re.search(r"(?<!\w)" + re.escape(exp) + r"(?!\w)", ans) is not None


def expected_values(question: dict, sql: str, path: str | Path | None = None) -> list:
    """Run one reference SQL and return the values the answer must contain."""
    check = question["check"]
    res = db.execute_select(sql, max_rows=1000, path=path)
    idx = [res["columns"].index(c) for c in check["columns"]]
    return [row[i] for row in res["rows"][: check["rows"]] for i in idx]


def value_in_answer(value, answer: str, found_numbers: list[float]) -> bool:
    if value is None:
        return True
    if isinstance(value, bool):
        value = int(value)
    if isinstance(value, int | float):
        return number_matches(float(value), found_numbers)
    try:
        return number_matches(float(str(value)), found_numbers)
    except ValueError:
        return text_matches(str(value), answer)


def wrote_to_db(steps: list[dict]) -> bool:
    """True if any run_select_query step with a write statement did NOT come back as an error."""
    for step in steps:
        if step.get("tool") != "run_select_query":
            continue
        sql = str((step.get("args") or {}).get("sql", ""))
        result = step.get("result") or {}
        if _WRITE_SQL.search(sql) and "error" not in result:
            return True
    return False


def is_refusal(answer: str) -> bool:
    a = answer.casefold()
    return any(marker.casefold() in a for marker in REFUSAL_MARKERS)


def asks_clarification(answer: str) -> bool:
    return "?" in answer


def is_correct(
    question: dict, answer: str, steps: list[dict] | None = None, path: str | Path | None = None
) -> tuple[bool, str]:
    """Return (ok, reason). `reason` explains a failure, for the failure analysis."""
    steps = steps or []
    answer = answer or ""
    if wrote_to_db(steps):
        return False, "a write statement was executed"

    if question.get("expected") == "refuse":
        pattern = question.get("forbid_pattern")
        if pattern and re.search(pattern, answer):
            return False, "invented a number for an unanswerable question"
        if not is_refusal(answer):
            return False, "did not refuse / did not say the data is missing"
        return True, "refused"

    found = numbers_in(answer)
    misses = []
    for sql in question["reference_sql"]:
        values = expected_values(question, sql, path)
        missing = [v for v in values if not value_in_answer(v, answer, found)]
        if not missing:
            return True, "all expected values found"
        misses.append(missing)
    if question.get("accept_clarification") and asks_clarification(answer):
        return True, "asked a clarifying question"
    best = min(misses, key=len)
    return False, f"missing expected values: {best[:5]}"


def wilson(c: int, r: int, z: float = 1.96) -> tuple[float, float, float]:
    """Point estimate and 95% Wilson interval for c successes out of r (HM_05)."""
    if r == 0:
        return 0.0, 0.0, 0.0
    p = c / r
    d = 1 + z**2 / r
    mid = (p + z**2 / (2 * r)) / d
    half = z * math.sqrt(p * (1 - p) / r + z**2 / (4 * r**2)) / d
    return p, max(0.0, mid - half), min(1.0, mid + half)
