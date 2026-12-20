# CLAUDE.md: instructions for AI coding tools in this repo

Project: a single LLM agent that answers business questions over the Northwind SQLite
database. The user is a sales/operations manager who asks in Hebrew. The agent has exactly
three tools: `list_tables`, `describe_table`, `run_select_query`.

## Rules (each one is checked by a test or by review)
1. **Every computation happens in a tool or in SQL, never in the model's text.** The model
   chooses tools and explains results; it does not invent numbers.
2. **Tools return JSON-serialisable dicts.** On failure a tool returns `{"error": "<reason>"}`
   and never raises. Tested in `tests/test_tools.py`.
3. **The database is read-only, enforced in code, not in the prompt.** Connection opened with
   `mode=ro`, `validate_select()` accepts a single SELECT/WITH only. Do not weaken this.
4. **Values from users or the model are never formatted into SQL we write ourselves.** Use
   parameters (`?`); identifiers are only used after matching them against `sqlite_master`.
5. **No secrets in code, logs or commits.** Keys come from `.env` (local) or Streamlit Secrets.
6. **Changing model or provider is a config change** (`config/models.yaml`), not a code change.
7. **Every new function comes with a pytest test.** Run `python -m pytest -q` and
   `python -m ruff check .` before opening a PR.
8. **UI text is Hebrew, right-to-left.** SQL and code blocks stay left-to-right.

## Layout
- `src/db.py`: read-only connection, SQL validation, limits
- `src/tools.py`: the three tools and their JSON schemas
- `src/llm.py`, `src/agent.py`: model client and agent loop
- `app.py`: Streamlit UI
- `eval/`: evaluation set, runner, results
- `tests/`: pytest tests (use the small fixture DB in `tests/conftest.py`, not the real DB)

## Git
Work on a branch (`feature/...`, `fix/...`), open a PR with "what changed and why", the other
team member reviews. Never commit to `main` directly. Commit messages describe the change.
