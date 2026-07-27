"""Tests for the scorers.

An eval harness with no tests of its own is asking you to take its numbers on
faith, which is the opposite of the point. These cover the deterministic
scorers end to end and the judge's parsing and dispatch — no network, no model
calls, no API keys.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scorers import exec_scorer, rule_scorer, schema_scorer  # noqa: E402


# ── rule scorer ──────────────────────────────────────────────────────────────

class TestRuleScorer:

    def test_all_required_keywords_present_passes(self):
        r = rule_scorer.score({"expected_keywords": ["alpha", "beta"]}, "alpha and beta")
        assert r["passed"] is True and r["score"] == 1.0

    def test_missing_keyword_fails_and_names_it(self):
        r = rule_scorer.score({"expected_keywords": ["alpha", "beta"]}, "only alpha here")
        assert r["passed"] is False
        assert "beta" in r["notes"]

    def test_matching_is_case_insensitive(self):
        assert rule_scorer.score({"expected_keywords": ["ALPHA"]}, "alpha")["passed"]

    def test_or_group_passes_when_any_alternative_present(self):
        case = {"expected_keywords": [["try:", "except", "raise"]]}
        assert rule_scorer.score(case, "used a raise here")["passed"] is True

    def test_or_group_fails_when_no_alternative_present(self):
        case = {"expected_keywords": [["try:", "except", "raise"]]}
        assert rule_scorer.score(case, "no error handling at all")["passed"] is False

    def test_forbidden_string_fails(self):
        r = rule_scorer.score({"expected_absent": ["TODO"]}, "def f(): pass  # TODO")
        assert r["passed"] is False and "forbidden" in r["notes"]

    def test_reasoning_block_is_not_scored(self):
        """A model that names the keyword only inside its own <think> block
        hasn't produced it. Counting that is a false pass."""
        out = "<think>I should mention alpha</think>nothing useful"
        assert rule_scorer.score({"expected_keywords": ["alpha"]}, out)["passed"] is False

    def test_scoring_is_binary(self):
        r = rule_scorer.score({"expected_keywords": ["a", "b", "c"]}, "a and b")
        assert r["score"] == 0.0, "partial keyword credit would inflate rule scores"


# ── schema scorer ────────────────────────────────────────────────────────────

class TestSchemaScorer:

    def test_valid_json_with_required_keys_passes(self):
        r = schema_scorer.score({"required_keys": ["type"]}, '{"type": "task"}')
        assert r["passed"] is True and r["score"] == 1.0

    def test_invalid_json_fails_without_raising(self):
        r = schema_scorer.score({"required_keys": ["type"]}, "not json at all")
        assert r["passed"] is False and "invalid JSON" in r["notes"]

    def test_markdown_fence_is_stripped(self):
        out = '```json\n{"type": "task"}\n```'
        assert schema_scorer.score({"required_keys": ["type"]}, out)["passed"] is True

    def test_reasoning_block_is_stripped(self):
        out = '<think>planning</think>{"type": "task"}'
        assert schema_scorer.score({"required_keys": ["type"]}, out)["passed"] is True

    def test_missing_key_fails(self):
        r = schema_scorer.score({"required_keys": ["type", "route"]}, '{"type": "task"}')
        assert r["passed"] is False and "route" in r["notes"]

    def test_value_outside_allowed_set_fails(self):
        case = {"required_keys": ["tier"], "allowed_values": {"tier": ["local", "cloud"]}}
        assert schema_scorer.score(case, '{"tier": "wat"}')["passed"] is False

    def test_expected_value_compares_strings_case_insensitively(self):
        case = {"expected_values": {"agent": "reviewer"}}
        assert schema_scorer.score(case, '{"agent": "REVIEWER"}')["passed"] is True

    def test_expected_numeric_value_mismatch_fails(self):
        case = {"expected_values": {"total": 284}}
        r = schema_scorer.score(case, '{"total": 215}')
        assert r["passed"] is False and "284" in r["notes"]

    def test_bool_is_not_treated_as_a_number(self):
        """In Python True == 1. A schema expecting 1 must not accept true."""
        case = {"expected_values": {"count": 1}}
        assert schema_scorer.score(case, '{"count": true}')["passed"] is False

    def test_partial_credit_degrades_with_issue_count(self):
        one = schema_scorer.score({"required_keys": ["a", "b"]}, '{"a": 1}')["score"]
        two = schema_scorer.score({"required_keys": ["a", "b"],
                                   "allowed_values": {"a": ["x"]}}, '{"a": 1}')["score"]
        assert 0.0 <= two < one < 1.0

    def test_score_never_goes_negative(self):
        case = {"required_keys": list("abcdefgh"),
                "allowed_values": {k: ["nope"] for k in "abcdefgh"}}
        assert schema_scorer.score(case, '{"a":1,"b":2,"c":3,"d":4}')["score"] >= 0.0


# ── exec scorer ──────────────────────────────────────────────────────────────

class TestExecScorer:
    """Runs real subprocesses — the point of this scorer is that it executes."""

    CASE = {
        "entry_point": "add",
        "tests": [
            {"args": [1, 2], "expected": 3},
            {"args": [0, 0], "expected": 0},
        ],
    }

    def test_correct_implementation_passes(self):
        out = "```python\ndef add(a, b):\n    return a + b\n```"
        r = exec_scorer.score(self.CASE, out)
        assert r["passed"] is True and r["score"] == 1.0

    def test_wrong_implementation_fails(self):
        out = "```python\ndef add(a, b):\n    return a * b\n```"
        r = exec_scorer.score(self.CASE, out)
        assert r["passed"] is False

    def test_partial_credit_reflects_tests_passed(self):
        """`a * b` is right for (0,0) and wrong for (1,2) — exactly half."""
        out = "```python\ndef add(a, b):\n    return a * b\n```"
        assert exec_scorer.score(self.CASE, out)["score"] == pytest.approx(0.5)

    def test_code_that_raises_is_scored_not_crashed(self):
        out = "```python\ndef add(a, b):\n    raise ValueError('boom')\n```"
        r = exec_scorer.score(self.CASE, out)
        assert r["passed"] is False
        assert "ValueError" in r["notes"] or "EXC" in r["notes"]

    def test_output_with_no_code_block_fails_cleanly(self):
        r = exec_scorer.score(self.CASE, "I would write a function that adds them.")
        assert r["passed"] is False

    def test_missing_entry_point_fails_cleanly(self):
        out = "```python\ndef subtract(a, b):\n    return a - b\n```"
        assert exec_scorer.score(self.CASE, out)["passed"] is False


# ── judge dispatch (no network) ──────────────────────────────────────────────

class TestJudgeDispatch:
    """The judge is the one scorer that can fail for reasons unrelated to the
    model under test. These pin the behaviour that makes that legible."""

    def test_importable_without_cloud_sdks(self):
        """A local-only user has neither anthropic nor google-genai installed.
        Eager imports would break the whole harness for them."""
        from scorers import llm_judge
        assert hasattr(llm_judge, "score")

    def test_result_records_which_judge_ran(self, monkeypatch):
        from scorers import llm_judge
        monkeypatch.setattr(llm_judge, "_judge_ollama",
                            lambda *a, **k: '{"score": 5, "passed": true, "notes": "good"}')
        r = llm_judge.score({"prompt": "p", "judge_criteria": "c"}, "out",
                            judge_provider="ollama")
        assert r["scorer"] == "llm_judge/ollama"
        assert r["passed"] is True

    def test_judge_failure_is_reported_in_notes_not_silently_zero(self, monkeypatch):
        """A dead API key returns zeros that look exactly like real model
        failure. The note is the only thing that tells them apart."""
        from scorers import llm_judge

        def boom(*a, **k):
            raise RuntimeError("401 unauthorized: API key not found")

        monkeypatch.setattr(llm_judge, "_judge_ollama", boom)
        r = llm_judge.score({"prompt": "p", "judge_criteria": "c"}, "out",
                            judge_provider="ollama")
        assert r["passed"] is False
        assert "401" in r["notes"] or "unauthorized" in r["notes"].lower(), \
            "a judge that fails silently is worse than no judge"

    def test_unparseable_judge_reply_does_not_raise(self, monkeypatch):
        from scorers import llm_judge
        monkeypatch.setattr(llm_judge, "_judge_ollama", lambda *a, **k: "not json")
        r = llm_judge.score({"prompt": "p", "judge_criteria": "c"}, "out",
                            judge_provider="ollama")
        assert r["passed"] is False


# ── suite integrity ──────────────────────────────────────────────────────────

class TestSuites:

    def test_every_case_declares_a_known_scorer(self):
        known = {"exec", "schema", "rule", "llm_judge"}
        for path in (ROOT / "suites").glob("*.json"):
            for case in json.loads(path.read_text(encoding="utf-8")):
                assert case.get("scorer") in known, f"{path.name}:{case.get('id')}"

    def test_case_ids_are_unique(self):
        for path in (ROOT / "suites").glob("*.json"):
            ids = [c["id"] for c in json.loads(path.read_text(encoding="utf-8"))]
            assert len(ids) == len(set(ids)), f"duplicate ids in {path.name}"

    def test_exec_cases_declare_entry_point_and_tests(self):
        for path in (ROOT / "suites").glob("*.json"):
            for case in json.loads(path.read_text(encoding="utf-8")):
                if case.get("scorer") == "exec":
                    assert case.get("entry_point"), case["id"]
                    assert case.get("tests"), case["id"]


# ── self-judging guard ───────────────────────────────────────────────────────

class TestSelfJudgingGuard:
    """The cross-provider default compares PROVIDERS. Two local models are both
    'ollama', so the model-level check is what actually stops self-grading."""

    def test_detects_local_judge_grading_itself(self, monkeypatch):
        from scorers import llm_judge
        monkeypatch.setenv("JUDGE_OLLAMA_MODEL", "hermes3:8b")
        assert llm_judge.is_self_judging("hermes3:8b", "ollama") is True

    def test_ignores_tag_when_comparing(self, monkeypatch):
        """hermes3:8b judging hermes3:latest is still the same model."""
        from scorers import llm_judge
        monkeypatch.setenv("JUDGE_OLLAMA_MODEL", "hermes3:8b")
        assert llm_judge.is_self_judging("hermes3:latest", "ollama") is True

    def test_different_local_models_are_fine(self, monkeypatch):
        from scorers import llm_judge
        monkeypatch.setenv("JUDGE_OLLAMA_MODEL", "hermes3:8b")
        assert llm_judge.is_self_judging("qwen2.5-coder:32b", "ollama") is False

    def test_cross_provider_is_fine(self, monkeypatch):
        from scorers import llm_judge
        monkeypatch.setenv("JUDGE_OLLAMA_MODEL", "hermes3:8b")
        assert llm_judge.is_self_judging("hermes3:8b", "claude") is False

    def test_empty_model_does_not_false_positive(self):
        from scorers import llm_judge
        assert llm_judge.is_self_judging("", "ollama") is False
