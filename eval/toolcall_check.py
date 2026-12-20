"""First tool-calling check for model selection (step 5), before the full evaluation.

Sends the same question R times to each candidate, with our three tools, and checks only the
FIRST response: did the model ask for one of our tools, with arguments that parse as JSON?
This is the "does it call tools at all" filter; answer quality is measured by run_eval.py.

    python -m eval.toolcall_check --models groq-gpt-oss-120b openrouter-glm-5-3 --repeats 10

Results are saved to eval/results/toolcall_check_<date>.json. Keys come from .env; they are
never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import date
from pathlib import Path

import yaml

from eval.scoring import wilson
from src.tools import FUNCTIONS, TOOL_SCHEMAS

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "כמה הזמנות שלח כל משלח?"
SYSTEM = (
    "You are a data assistant over a SQLite database. Use the tools to look at the schema "
    "and run queries. Never guess table or column names. Answer in Hebrew."
)


def first_call_ok(message) -> tuple[bool, str]:
    """Check the model's first message: a call to a known tool with JSON-parsable arguments."""
    calls = getattr(message, "tool_calls", None) or []
    if not calls:
        return False, "no tool call"
    for call in calls:
        name = call.function.name
        if name not in FUNCTIONS:
            return False, f"unknown tool: {name}"
        try:
            args = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            return False, f"bad JSON arguments for {name}"
        if not isinstance(args, dict):
            return False, f"arguments for {name} are not an object"
    return True, ",".join(c.function.name for c in calls)


def _load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def check_model(cfg: dict, repeats: int, pause: float) -> dict:
    from openai import OpenAI

    client = OpenAI(base_url=cfg["base_url"], api_key=os.environ.get(cfg["api_key_env"], ""))
    runs = []
    for _ in range(repeats):
        started = time.time()
        try:
            resp = client.chat.completions.create(
                model=cfg["model"],
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": QUESTION},
                ],
                tools=TOOL_SCHEMAS,
                temperature=cfg.get("temperature", 0),
            )
            ok, detail = first_call_ok(resp.choices[0].message)
        except Exception as exc:  # report the error type only: messages can be long
            ok, detail = False, f"error: {type(exc).__name__}"
        runs.append({"ok": ok, "detail": detail, "seconds": round(time.time() - started, 2)})
        time.sleep(pause)
    c, r = sum(x["ok"] for x in runs), len(runs)
    p, lo, hi = wilson(c, r)
    return {
        "model": cfg["model"],
        "c": c,
        "R": r,
        "p": round(p, 3),
        "lo": round(lo, 3),
        "hi": round(hi, 3),
        "runs": runs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--pause", type=float, default=7.0, help="seconds between calls (RPM)")
    args = parser.parse_args(argv)

    _load_env()
    models = yaml.safe_load((ROOT / "config" / "models.yaml").read_text(encoding="utf-8"))
    results = {"date": date.today().isoformat(), "question": QUESTION, "models": {}}
    for key in args.models:
        res = check_model(models["models"][key], args.repeats, args.pause)
        results["models"][key] = res
        print(
            f"{key:28} {res['c']:>2}/{res['R']:<2} p={res['p']:.2f} "
            f"[{res['lo']:.2f}, {res['hi']:.2f}]  {sorted({x['detail'] for x in res['runs']})}"
        )
    out = ROOT / "eval" / "results" / f"toolcall_check_{results['date']}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
