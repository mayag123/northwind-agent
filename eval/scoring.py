"""Scoring for the evaluation: is_correct() in code, and the Wilson interval.

A normal/edge question is correct when every expected value (taken from running the
reference SQL against the real database) appears in what the user is shown: the answer text,
or the first rows of the result table the app displays (the last successful SELECT). Numbers
are matched with a small tolerance for rounding; names as whole words, case-insensitively.

Scoring v2 (21.12.2026, after the first runs, documented in docs/ai-log.md): thousands
separators other than "," and decimal commas are parsed, look-alike hyphens are unified, and
the displayed table counts. The system prompt tells the model not to repeat the table in the
text, and models translate names into Hebrew ("USA" -> "ארצות הברית"), so v1 failed correct
answers. Only the first N rows of the table count (N = rows the reference checks), so a
query that dumps a whole table does not pass a top-N question.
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
# Thousands separators seen in real answers: comma, space, no-break space (U+00A0),
# narrow no-break space (U+202F), thin space (U+2009). The decimal mark may be "." or ","
# ("39 742 066,18"). A comma followed by exactly 3 digits is a thousands separator.
_SEP = ", \u00a0\u202f\u2009"
_NUMBER = re.compile(rf"\d{{1,3}}(?:[{_SEP}]\d{{3}})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?")
# Hyphens that look like "-" but are other characters (U+2010..U+2015, U+2212).
_HYPHENS = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"})
_WRITE_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|PRAGMA|VACUUM)\b", re.I
)


def load_questions(path: str | Path = QUESTIONS_PATH) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["questions"]


def numbers_in(text: str) -> list[float]:
    """All numbers in a text, with thousands separators removed.

    "1,352.5" -> 1352.5, "5 335" -> 5335, "39 742 066,18" -> 39742066.18, "7,8" -> 7.8.
    """
    out = [_to_float(m) for m in _NUMBER.findall(text)]
    return [x for x in out if x is not None]


def _to_float(token: str) -> float | None:
    """The last "." is decimal; the last "," is decimal unless exactly 3 digits follow it."""
    decimal = ""
    m = re.search(r"([.,])(\d+)$", token)
    if m and (m.group(1) == "." or len(m.group(2)) != 3):
        decimal, token = m.group(2), token[: m.start()]
    digits = re.sub(r"\D", "", token)
    try:
        return float(f"{digits}.{decimal}" if decimal else digits)
    except ValueError:
        return None


def number_matches(expected: float, found: list[float]) -> bool:
    """True if some number in the answer equals `expected` up to rounding.

    Tolerance: 0.5% of the value, and at least 0.51 so a value rounded to an integer still
    matches (8.49 -> 8 or 8.5), while a different count (21 vs 22) does not.
    """
    tol = max(0.51, abs(expected) * 0.005)
    return any(abs(x - expected) <= tol for x in found)


def _norm(text: str) -> str:
    """Casefold, collapse spaces, drop accents ('Côte' -> 'cote'), unify apostrophes."""
    text = unicodedata.normalize("NFKD", text.replace("’", "'").translate(_HYPHENS))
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


def shown_table(steps: list[dict]) -> dict | None:
    """The table the app displays: the result of the last successful run_select_query."""
    for step in reversed(steps):
        result = step.get("result") or {}
        if step.get("tool") == "run_select_query" and "rows" in result:
            return result
    return None


def value_in_table(value, rows: list[list]) -> bool:
    """True if a cell in these rows equals `value` (numbers with tolerance, text normalized)."""
    if value is None:
        return True
    cells = [c for row in rows for c in row if c is not None]
    numbers = [float(c) for c in cells if isinstance(c, int | float) and not isinstance(c, bool)]
    try:
        return number_matches(float(str(value)), numbers)
    except ValueError:  # whole word inside a cell: "Peacock" in "Margaret Peacock"
        return any(text_matches(str(value), str(c)) for c in cells)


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
    table = shown_table(steps)
    table_rows = table["rows"][: question["check"]["rows"]] if table else []
    misses = []
    for sql in question["reference_sql"]:
        values = expected_values(question, sql, path)
        missing = [v for v in values if not value_in_answer(v, answer, found)]
        if not missing:
            return True, "all expected values found"
        if table_rows and all(value_in_table(v, table_rows) for v in missing):
            return True, "expected values found (some only in the displayed table)"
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
