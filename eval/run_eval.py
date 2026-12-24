"""Run the evaluation set against one model and save every run.

Usage (from the repo root):
    python -m eval.run_eval --model groq-gpt-oss-120b            # all questions, R = 1 each
    python -m eval.run_eval --model groq-gpt-oss-120b --repeats 2
    python -m eval.run_eval --model groq-gpt-oss-120b --ids n01 u02
    python -m eval.run_eval --model groq-gpt-oss-120b --resume   # continue after a quota stop
    python -m eval.run_eval --summarize eval/results/*.jsonl      # table only, no API calls
    python -m eval.run_eval --rescore eval/results/*.jsonl        # score saved runs again

Every question starts a fresh conversation; system prompt, tools and temperature are the
same for all models, only the model changes. Each run is appended to
eval/results/<model>_<date>.jsonl as soon as it finishes, so an interrupted run (e.g. after
a rate limit) loses nothing and can be continued with --ids.
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

from eval.scoring import is_correct, load_questions, wilson

RESULTS_DIR = Path(__file__).with_name("results")
TYPES = ("normal", "edge", "unanswerable")


def _as_dict(step) -> dict:
    if dataclasses.is_dataclass(step):
        return dataclasses.asdict(step)
    return dict(step)


def run_one(question: dict, model_key: str, run_agent) -> dict:
    """Ask one question in a fresh conversation and score it."""
    started = time.time()
    result = run_agent(question["question"], history=None, model_key=model_key)
    steps = [_as_dict(s) for s in result.steps]
    ok, reason = is_correct(question, result.answer, steps)
    return {
        "id": question["id"],
        "type": question["type"],
        "model": model_key,
        "question": question["question"],
        "answer": result.answer,
        "status": result.status,
        "ok": ok,
        "reason": reason,
        "scoring": "v2",
        "requests": result.requests,
        "tools": [s["tool"] for s in steps],
        "sql": result.last_sql,
        "steps": steps,
        "seconds": round(time.time() - started, 2),
        "date": date.today().isoformat(),
    }


def summarize(rows: list[dict]) -> dict:
    """c/R with a 95% Wilson interval, overall and per question type, per model."""
    by_model: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_model[row["model"]].append(row)
    summary = {}
    for model, runs in by_model.items():
        groups = {"all": runs, **{t: [r for r in runs if r["type"] == t] for t in TYPES}}
        entry = {}
        for name, group in groups.items():
            c, r = sum(x["ok"] for x in group), len(group)
            p, lo, hi = wilson(c, r)
            entry[name] = {"c": c, "R": r, "p": round(p, 3), "lo": round(lo, 3), "hi": round(hi, 3)}
        m = [x["requests"] for x in runs]
        entry["requests_total"] = sum(m)
        entry["requests_per_question"] = round(sum(m) / len(m), 2) if m else 0
        entry["statuses"] = dict(sorted(_count(x["status"] for x in runs).items()))
        entry["failures"] = [
            {"id": x["id"], "reason": x["reason"], "status": x["status"]}
            for x in runs
            if not x["ok"]
        ]
        summary[model] = entry
    return summary


def _count(items) -> dict:
    out: dict = defaultdict(int)
    for item in items:
        out[item] += 1
    return out


def print_table(summary: dict) -> None:
    print(f"{'model':28} {'type':13} {'c/R':>7} {'p':>6}  95% Wilson")
    for model, entry in summary.items():
        for name in ("all", *TYPES):
            s = entry[name]
            print(
                f"{model:28} {name:13} {s['c']:>3}/{s['R']:<3} {s['p']:>6.2f}"
                f"  [{s['lo']:.2f}, {s['hi']:.2f}]"
            )
        print(
            f"{model:28} requests: total {entry['requests_total']}, "
            f"per question {entry['requests_per_question']}, statuses {entry['statuses']}"
        )


def read_jsonl(paths: list[str]) -> list[dict]:
    rows = []
    for pattern in paths:
        for p in sorted(glob.glob(pattern)) or [pattern]:
            with open(p, encoding="utf-8") as f:
                rows.extend(json.loads(line) for line in f if line.strip())
    return rows


def rescore(path: str | Path, questions: list[dict] | None = None, db_path=None) -> list[dict]:
    """Score saved runs again with the current is_correct(), in place, without any API call.

    The first score is kept as ok_v1 / reason_v1, so the change stays visible.
    """
    by_id = {q["id"]: q for q in (questions or load_questions())}
    rows = read_jsonl([str(path)])
    for row in rows:
        if "scoring" not in row:  # first scored by v1; runs made after the fix have no v1 score
            row["ok_v1"], row["reason_v1"] = row["ok"], row["reason"]
        row["ok"], row["reason"] = is_correct(
            by_id[row["id"]], row["answer"], row["steps"], db_path
        )
        row["scoring"] = "v2"
    Path(path).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="model key from config/models.yaml")
    parser.add_argument("--ids", nargs="*", help="only these question ids")
    parser.add_argument("--repeats", type=int, default=1, help="runs per question")
    parser.add_argument("--pause", type=float, default=2.0, help="seconds between questions")
    parser.add_argument("--summarize", nargs="*", help="summarize existing JSONL files only")
    parser.add_argument(
        "--resume", action="store_true", help="run only what is still missing for this model"
    )
    parser.add_argument("--rescore", nargs="*", help="score saved JSONL files again, in place")
    args = parser.parse_args(argv)

    if args.rescore:
        rows = []
        for pattern in args.rescore:
            for p in sorted(glob.glob(pattern)) or [pattern]:
                rows.extend(rescore(p))
        for row in rows:
            if row["ok"] != row.get("ok_v1", row["ok"]):
                print(
                    f"{row['model']:22} {row['id']}: {row['ok_v1']} -> {row['ok']}  {row['reason']}"
                )
        print("\nbefore (v1):")
        print_table(summarize([dict(r, ok=r["ok_v1"]) for r in rows if "ok_v1" in r]))
        print("\nafter (v2):")
        print_table(summarize(rows))
        return 0
    if args.summarize:
        summary = summarize(read_jsonl(args.summarize))
        print_table(summary)
        return 0
    if not args.model:
        parser.error("--model is required (or use --summarize)")

    from src.agent import run_agent  # imported here so --summarize works without it

    questions = load_questions()
    if args.ids:
        questions = [q for q in questions if q["id"] in set(args.ids)]
    todo = questions * args.repeats
    if args.resume:
        todo = still_to_run(questions, args.repeats, saved_runs(args.model))
        print(f"resume: {len(todo)} of {len(questions) * args.repeats} runs to go")
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{args.model}_{date.today().isoformat()}.jsonl"
    with out.open("a", encoding="utf-8") as f:
        rows, remaining = run_questions(todo, args.model, run_agent, f, pause=args.pause)
    print(f"\nsaved to {out}\n")
    if remaining:
        print(
            "STOPPED by the provider's rate limit (probably the daily quota). Not saved, "
            "so they do not count as failures. Continue later with --resume:\n  "
            + " ".join(remaining)
        )
    print_table(summarize(rows))
    return 0


def saved_runs(model: str, results_dir: Path = RESULTS_DIR) -> dict[str, int]:
    """How many saved runs each question id already has for this model (any date)."""
    files = sorted(glob.glob(str(results_dir / f"{model}_*.jsonl")))
    rows = read_jsonl(files) if files else []
    return dict(_count(r["id"] for r in rows if r.get("model") == model))


def still_to_run(questions: list[dict], repeats: int, saved: dict[str, int]) -> list[dict]:
    """The runs missing to reach `repeats` per question, one full pass at a time."""
    return [q for i in range(repeats) for q in questions if saved.get(q["id"], 0) <= i]


def run_questions(
    questions, model_key, run_agent, out_file, *, pause=2.0, retries=2, wait=65.0, sleep=time.sleep
):
    """Run and save each question. A rate-limited run is NOT saved: that is the provider's
    quota, not the model's mistake. It is retried after `wait` seconds (a per-minute limit
    clears by then); if it is still rate-limited, the run stops and the rest is returned."""
    rows = []
    for i, q in enumerate(questions):
        for attempt in range(retries + 1):
            row = run_one(q, model_key, run_agent)
            if row["status"] != "rate_limited":
                break
            if attempt < retries:
                print(f"429  {q['id']}: rate limited, waiting {wait:.0f}s and retrying")
                sleep(wait)
        if row["status"] == "rate_limited":
            return rows, [x["id"] for x in questions[i:]]
        rows.append(row)
        out_file.write(json.dumps(row, ensure_ascii=False) + "\n")
        out_file.flush()
        mark = "OK  " if row["ok"] else "FAIL"
        print(f"{mark} {q['id']} [{row['status']}] M={row['requests']} {row['reason']}")
        sleep(pause)
    return rows, []


if __name__ == "__main__":
    sys.exit(main())
