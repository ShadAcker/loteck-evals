"""rule_scorer.py — Deterministic keyword/pattern scorer.

Checks that required keywords are present and forbidden strings are absent.
Fast, free, zero LLM calls. Used for code gen and routing tasks where
expected output elements are known in advance.
"""


def _strip_think(text: str) -> str:
    """Strip <think>...</think> blocks from qwen3 and similar reasoning models."""
    import re
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def score(case: dict, output: str) -> dict:
    """
    Returns:
        passed: bool
        score: float (0.0 or 1.0 — rule scoring is binary)
        notes: str

    expected_keywords entries may be a string (must appear) or a list of
    strings (at least one must appear — OR-group, e.g. any valid
    error-handling idiom).
    """
    output_lower = _strip_think(output).lower()
    required = case.get("expected_keywords", [])
    absent = case.get("expected_absent", [])

    missing = []
    for k in required:
        if isinstance(k, list):
            if not any(alt.lower() in output_lower for alt in k):
                missing.append(f"any-of{k}")
        elif k.lower() not in output_lower:
            missing.append(k)
    found_forbidden = [k for k in absent if k.lower() in output_lower]

    passed = not missing and not found_forbidden

    notes_parts = []
    if missing:
        notes_parts.append(f"missing: {missing}")
    if found_forbidden:
        notes_parts.append(f"forbidden found: {found_forbidden}")
    if passed:
        notes_parts.append(f"all {len(required)} keywords present")

    return {
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "scorer": "rule",
        "notes": " | ".join(notes_parts) or "ok",
    }
