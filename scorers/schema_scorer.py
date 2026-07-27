"""schema_scorer.py — JSON schema validator scorer.

Used for tasks that require structured JSON output (routing decisions,
task parsing). Checks: valid JSON, required keys present, values in
allowed set where specified.
"""
import json
import re


def _strip_think(text: str) -> str:
    """Strip <think>...</think> blocks from qwen3 and similar reasoning models."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _extract_json(text: str) -> str:
    """Strip think blocks and markdown fences, then extract JSON."""
    text = _strip_think(text).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def score(case: dict, output: str) -> dict:
    required_keys = case.get("required_keys", [])
    allowed_values = case.get("allowed_values", {})

    issues = []

    try:
        data = json.loads(_extract_json(output))
    except json.JSONDecodeError as e:
        return {
            "passed": False,
            "score": 0.0,
            "scorer": "schema",
            "notes": f"invalid JSON: {e}",
        }

    missing_keys = [k for k in required_keys if k not in data]
    if missing_keys:
        issues.append(f"missing keys: {missing_keys}")

    for field, allowed in allowed_values.items():
        val = data.get(field)
        if val is not None and val not in allowed:
            issues.append(f"{field}='{val}' not in {allowed}")

    # Exact-value assertions — deterministic correctness, not just shape.
    # Strings compare case-insensitively; numbers compare with small tolerance.
    for field, expected in case.get("expected_values", {}).items():
        val = data.get(field)
        if isinstance(expected, str) and isinstance(val, str):
            if val.strip().lower() != expected.strip().lower():
                issues.append(f"{field}='{val}' != '{expected}'")
        elif isinstance(expected, (int, float)) and isinstance(val, (int, float)) and not isinstance(val, bool):
            if abs(float(val) - float(expected)) > 1e-6:
                issues.append(f"{field}={val} != {expected}")
        elif isinstance(val, bool) != isinstance(expected, bool):
            # In Python True == 1, so a bare `!=` would let a model answer
            # `true` where the case expects the number 1, and pass.
            issues.append(f"{field}={val!r} != {expected!r}")
        elif val != expected:
            issues.append(f"{field}={val!r} != {expected!r}")

    passed = not issues
    score_val = 1.0 if passed else max(0.0, 1.0 - (len(issues) * 0.33))

    return {
        "passed": passed,
        "score": round(score_val, 2),
        "scorer": "schema",
        "notes": " | ".join(issues) if issues else "valid JSON, all keys present",
    }
