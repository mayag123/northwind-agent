"""Streamlit app: a Hebrew, right-to-left chat over the Northwind agent.

Run locally:  streamlit run app.py
The agent itself lives in src/agent.py; this file only shows the conversation, the agent's
steps, the SQL it ran and the result table. It never shows a traceback: every failure comes
back from run_agent as a status with a Hebrew message.
"""

from __future__ import annotations

import altair as alt  # installed together with streamlit, which depends on it
import pandas as pd
import streamlit as st

from src import agent, tools
from src.llm import load_models

EXAMPLE_QUESTIONS = [
    "מי חמשת הלקוחות עם ההכנסות הגבוהות ביותר ברבעון האחרון?",
    "כמה הזמנות שלח כל משלח?",
    "איזו קטגוריית מוצרים מכרה הכי הרבה?",
    "מה שולי הרווח לכל מוצר?",  # no answer in the DB: shows the agent does not invent numbers
]
READ_ONLY_NOTICE = "הסוכן פועל בהרשאת קריאה בלבד ואינו משנה נתונים"
SLEEP_NOTICE = (
    "בשכבה החינמית האפליקציה נרדמת אחרי זמן בלי שימוש, והטעינה הראשונה יכולה לקחת עשרות שניות."
)
MAX_ROWS_IN_STEP = 10

# Everything right-to-left, except code, SQL, JSON and tables, which stay left-to-right.
RTL_CSS = """
<style>
.stApp, [data-testid="stSidebar"], [data-testid="stChatMessage"],
[data-testid="stMarkdownContainer"], [data-testid="stExpander"] summary,
[data-testid="stAlert"], [data-testid="stCaptionContainer"], .stButton button,
[data-testid="stChatInput"] textarea {
    direction: rtl;
    text-align: right;
}
.stButton button p {
    white-space: normal;
}
code, pre, [data-testid="stCode"], [data-testid="stJson"],
[data-testid="stDataFrame"], [data-testid="stVegaLiteChart"] {
    direction: ltr;
    text-align: left;
}
</style>
"""


# --- Pure helpers (tested in tests/test_app.py) ----------------------------------------


def to_dataframe(table: dict | None) -> pd.DataFrame | None:
    """The result of run_select_query as a DataFrame, or None if there is nothing to show."""
    if not table or not table.get("columns"):
        return None
    return pd.DataFrame(table.get("rows") or [], columns=table["columns"])


def chart_columns(df: pd.DataFrame | None) -> tuple[str, str] | None:
    """(label column, value column) when the table is exactly one text and one number column."""
    if df is None or df.empty or df.shape[1] != 2:
        return None
    first, second = df.columns
    numeric = [pd.api.types.is_numeric_dtype(df[c]) for c in (first, second)]
    if numeric == [False, True]:
        return first, second
    if numeric == [True, False]:
        return second, first
    return None


def bar_chart(df: pd.DataFrame, label: str, value: str) -> alt.Chart:
    """Horizontal bars in the same order as the table, with the value axis starting at 0.

    The order of the rows is the agent's ORDER BY, so it fits the question ("top 5" is largest
    first). st.bar_chart sorted the bars alphabetically and sometimes drew the axis below 0.
    The columns are renamed to plain names, because Altair reads ":" and "." in a field name
    as syntax; the real names are kept as the axis titles.
    """
    data = pd.DataFrame({"label": df[label].astype(str), "value": df[value]})
    low = min(0.0, float(data["value"].min()))
    return (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=alt.X("value:Q", title=value, scale=alt.Scale(domainMin=low)),
            y=alt.Y("label:N", title=label, sort=None),
            tooltip=[alt.Tooltip("label:N", title=label), alt.Tooltip("value:Q", title=value)],
        )
    )


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV with a BOM (utf-8-sig), so Hebrew opens correctly in Excel."""
    return df.to_csv(index=False).encode("utf-8-sig")


def shorten_result(result: dict) -> dict:
    """A tool result for display: long row lists are cut, so the steps area stays readable."""
    short = dict(result)
    for key in ("rows", "sample_rows"):
        rows = short.get(key)
        if isinstance(rows, list) and len(rows) > MAX_ROWS_IN_STEP:
            short[key] = rows[:MAX_ROWS_IN_STEP]
            short[f"{key}_shown"] = f"{MAX_ROWS_IN_STEP} of {len(rows)}"
    return short


def chat_history(messages: list[dict]) -> list[dict]:
    """Previous turns in the format run_agent expects: only role and text."""
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def result_to_message(result: agent.AgentResult, model_label: str) -> dict:
    """Everything the screen needs to redraw one assistant answer later (plain, JSON-able)."""
    return {
        "role": "assistant",
        "content": result.answer,
        "status": result.status,
        "steps": [{"tool": s.tool, "args": s.args, "result": s.result} for s in result.steps],
        "sql": result.last_sql,
        "table": result.last_table,
        "model": model_label,
        "requests": result.requests,
    }


# --- Drawing ---------------------------------------------------------------------------


def show_answer(msg: dict, index: int) -> None:
    """One assistant message: the text, the table and chart, the SQL, the steps, a caption."""
    status = msg.get("status", "ok")
    if status == "ok":
        st.markdown(msg["content"])
    elif status in ("rate_limited", "bad_input", "max_steps"):
        st.warning(msg["content"])
    else:
        st.error(msg["content"])

    df = to_dataframe(msg.get("table"))
    if df is not None:
        st.dataframe(df, hide_index=True, width="stretch")
        pair = chart_columns(df)
        if pair:
            label, value = pair
            # Horizontal bars, so long names (customers, products) stay readable.
            st.altair_chart(bar_chart(df, label, value), width="stretch")
        st.download_button(
            "הורדה כ-CSV",
            data=to_csv_bytes(df),
            file_name="northwind_result.csv",
            mime="text/csv",
            key=f"csv-{index}",
        )

    if msg.get("sql"):
        with st.expander("SQL שהורץ"):
            st.code(msg["sql"], language="sql")

    steps = msg.get("steps") or []
    if steps:
        with st.expander(f"צעדי הסוכן ({len(steps)})"):
            for number, step in enumerate(steps, start=1):
                st.markdown(f"**צעד {number}:** `{step['tool']}`")
                st.caption("ארגומנטים")
                st.json(step["args"], expanded=True)
                st.caption("תוצאה")
                st.json(shorten_result(step["result"]), expanded=False)

    st.caption(f"מודל: {msg['model']} · צעדים: {len(steps)} · בקשות למודל: {msg['requests']}")


@st.cache_data(show_spinner=False)
def table_names() -> list[str]:
    result = tools.list_tables()
    return result.get("tables", [])


def main() -> None:
    st.set_page_config(page_title="סוכן נתונים Northwind", layout="wide")
    st.markdown(RTL_CSS, unsafe_allow_html=True)

    try:
        default_key, models = load_models()
    except ValueError:
        st.error("יש בעיה בהגדרות המודלים (config/models.yaml). פנו לצוות הפרויקט.")
        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Sidebar: model choice, new chat, tables, read-only notice, sleep notice.
    with st.sidebar:
        st.header("הגדרות")
        keys = list(models)
        model_key = st.selectbox(
            "מודל",
            keys,
            index=keys.index(default_key),
            format_func=lambda k: models[k]["label"],
        )
        if st.button("שיחה חדשה", width="stretch"):
            st.session_state.messages = []
            st.rerun()
        with st.expander("טבלאות במסד"):
            names = table_names()
            if names:
                st.markdown("\n".join(f"- `{n}`" for n in names))
            else:
                st.warning("לא הצלחתי לקרוא את רשימת הטבלאות.")
        st.info(READ_ONLY_NOTICE)
        st.caption(SLEEP_NOTICE)

    st.title("סוכן נתונים Northwind")
    st.caption("שאלו בעברית על לקוחות, הזמנות, מוצרים ומשלוחים. הסוכן כותב SQL ומריץ אותו.")

    # Example questions: a click sends the question, just like typing it.
    # Two per row, so the full question fits on each button.
    clicked = None
    columns = st.columns(2)
    for number, example in enumerate(EXAMPLE_QUESTIONS):
        if columns[number % 2].button(example, width="stretch"):
            clicked = example

    # The conversation so far.
    for index, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                show_answer(msg, index)

    question = st.chat_input("כתבו שאלה על הנתונים...") or clicked
    if not question:
        return

    history = chat_history(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("הסוכן עובד..."):
            result = agent.run_agent(question, history, model_key=model_key)
        message = result_to_message(result, models[model_key]["label"])
        st.session_state.messages.append(message)
        show_answer(message, len(st.session_state.messages) - 1)


# `streamlit run app.py` runs this file as "__main__". Tests import it as a module instead, so
# they can check the helper functions without drawing anything.
if __name__ == "__main__":
    main()
