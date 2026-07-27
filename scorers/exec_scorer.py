"""exec_scorer.py — Functional correctness scorer.

Extracts Python code from the model output, runs it in an isolated
subprocess, and calls the case's entry-point function with each test's
args, comparing the return value against the expected value. Keyword
matching can be gamed; execution cannot. Free, deterministic, no LLM calls.

Case fields:
    entry_point: name of the function the prompt asked for
    tests: [{"args": [...], "expected": <json-comparable value>}, ...]

Score = fraction of tests passed. passed = all tests pass.
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

EXEC_TIMEOUT_SECONDS = 30

_RUNNER_TEMPLATE = """
import json, sys

{model_code}

_tests = json.loads({tests_json!r})
_results = []
for _t in _tests:
    try:
        _actual = {entry_point}(*_t["args"])
        # round-trip through JSON so tuples/lists compare equal
        _actual = json.loads(json.dumps(_actual))
        _results.append({{"ok": _actual == _t["expected"], "actual": _actual}})
    except Exception as _e:
        _results.append({{"ok": False, "actual": f"EXC: {{type(_e).__name__}}: {{_e}}"}})
print("__EVAL_RESULTS__" + json.dumps(_results))
"""


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _extract_code(text: str) -> str:
    """Prefer fenced ```python blocks; fall back to the raw output."""
    text = _strip_think(text)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        # Join all blocks — models sometimes split helper + main function
        return "\n\n".join(b.strip() for b in blocks)
    return text.strip()


def score(case: dict, output: str) -> dict:
    entry_point = case.get("entry_point")
    tests = case.get("tests", [])
    if not entry_point or not tests:
        return {"passed": False, "score": 0.0, "scorer": "exec",
                "notes": "case missing entry_point/tests"}

    code = _extract_code(output)
    if entry_point not in code:
        return {"passed": False, "score": 0.0, "scorer": "exec",
                "notes": f"function '{entry_point}' not found in output"}

    runner = _RUNNER_TEMPLATE.format(
        model_code=code,
        tests_json=json.dumps(tests),
        entry_point=entry_point,
    )

    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "candidate.py"
        script.write_text(runner, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script)],
                capture_output=True, text=True,
                timeout=EXEC_TIMEOUT_SECONDS, cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "score": 0.0, "scorer": "exec",
                    "notes": f"timeout after {EXEC_TIMEOUT_SECONDS}s"}

    marker = "__EVAL_RESULTS__"
    line = next((l for l in proc.stdout.splitlines() if l.startswith(marker)), None)
    if line is None:
        err = (proc.stderr or proc.stdout or "no output").strip()[-300:]
        return {"passed": False, "score": 0.0, "scorer": "exec",
                "notes": f"did not run: {err}"}

    results = json.loads(line[len(marker):])
    ok_count = sum(1 for r in results if r["ok"])
    failures = [f"test{i}: got {r['actual']!r}"
                for i, r in enumerate(results) if not r["ok"]]

    return {
        "passed": ok_count == len(results),
        "score": round(ok_count / len(results), 2),
        "scorer": "exec",
        "notes": f"{ok_count}/{len(results)} tests passed"
                 + (f" | {' ; '.join(failures[:3])}" if failures else ""),
    }
