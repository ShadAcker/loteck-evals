"""llm_judge.py — LLM-as-judge for qualitative scoring.

Three providers: 'ollama' (local, free), 'claude', 'gemini'. When judging a
model's output, do not judge it with itself — pass a different provider than
the one under test, or you are measuring self-agreement rather than quality.

Cost per judgment: $0 ollama, ~$0.001 Haiku, ~$0.0002 Gemini Flash.

Every returned dict carries `scorer` (which judge ran) and `notes` (why it
scored that). Keep both. A judge that fails — dead key, rate limit — returns
zeros that look exactly like genuine model failure, and the notes field is the
only thing that tells the two apart after the fact.

Provider SDKs are imported lazily: running local-only requires neither the
anthropic nor the google-genai package.
"""
import json
import os

_claude_client = None
_gemini_client = None

_JUDGE_SYSTEM = """You are an objective evaluator scoring AI model outputs.
You will be given the original prompt, specific evaluation criteria, and the model's output.
Score 1–5 on how well the output meets the criteria, then give a one-sentence justification.
IMPORTANT: the criteria text may describe scores on a 0.0–1.0 scale
(e.g. "Score 1.0 if...", "Score 0.5 if...", "Score 0 if...").
Translate those to the 1–5 scale: 1.0→5, 0.75→4, 0.5→3, 0.25→2, 0.0→1.
Your returned score must ALWAYS be an integer from 1 to 5, where 5 is best.
Return JSON only: {"score": <int 1-5>, "passed": <bool>, "notes": "<one sentence>"}
passed = true if score >= 3. Be strict — a score of 3 means barely acceptable."""


def _judge_claude(prompt_text: str, criteria: str, output: str) -> dict:
    global _claude_client
    if _claude_client is None:
        import anthropic  # lazy: local-only runs need no cloud SDK
        _claude_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    judge_prompt = f"""ORIGINAL PROMPT:
{prompt_text}

EVALUATION CRITERIA:
{criteria}

MODEL OUTPUT:
{output}

Score 1-5. Return JSON only."""

    resp = _claude_client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=150,
        system=_JUDGE_SYSTEM,
        messages=[{"role": "user", "content": judge_prompt}],
    )
    return resp.content[0].text.strip()


def _judge_gemini(prompt_text: str, criteria: str, output: str) -> str:
    from google import genai
    global _gemini_client
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    judge_prompt = f"""{_JUDGE_SYSTEM}

ORIGINAL PROMPT:
{prompt_text}

EVALUATION CRITERIA:
{criteria}

MODEL OUTPUT:
{output}

Score 1-5. Return JSON only."""
    resp = _gemini_client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=judge_prompt,
        config={"max_output_tokens": 150, "temperature": 0.1},
    )
    text = ""
    try:
        text = resp.text or ""
    except (ValueError, AttributeError):
        if resp.candidates:
            candidate = resp.candidates[0]
            if hasattr(candidate, 'content') and candidate.content and hasattr(candidate.content, 'parts') and candidate.content.parts:
                text = "".join(p.text for p in candidate.content.parts if hasattr(p, 'text') and p.text)
    return text.strip()


def judge_model_for(provider: str) -> str:
    """Which model will actually do the judging, for a given provider."""
    if provider == "ollama":
        return os.environ.get("JUDGE_OLLAMA_MODEL", "hermes3:8b")
    if provider == "gemini":
        return "gemini-2.5-flash-lite"
    return "claude-haiku-4-5"


def is_self_judging(model_under_test: str, provider: str) -> bool:
    """True when the judge and the model being judged are the same model.

    The cross-provider default guards the common case, but it compares
    PROVIDERS. Two local models are both 'ollama', so a local judge grading
    the local model it happens to be will slip straight through it — the
    model marks its own homework and nothing in the result says so.
    """
    a = (model_under_test or "").split(":")[0].strip().lower()
    b = (judge_model_for(provider) or "").split(":")[0].strip().lower()
    return bool(a) and a == b


def _judge_ollama(prompt_text: str, criteria: str, output: str) -> str:
    """Free local judge. Model via JUDGE_OLLAMA_MODEL (default hermes3:8b)."""
    import requests
    base = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    model = judge_model_for("ollama")
    judge_prompt = f"""{_JUDGE_SYSTEM}

ORIGINAL PROMPT:
{prompt_text}

EVALUATION CRITERIA:
{criteria}

MODEL OUTPUT:
{output}

Score 1-5. Return JSON only."""
    resp = requests.post(
        f"{base}/api/generate",
        json={"model": model, "prompt": judge_prompt, "stream": False,
              "options": {"temperature": 0.0, "num_predict": 200}},
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


def score(case: dict, output: str, judge_provider: str = "claude") -> dict:
    criteria = case.get("judge_criteria", "Evaluate the quality of this response.")
    prompt_text = case.get("prompt", "")

    try:
        if judge_provider == "gemini":
            raw = _judge_gemini(prompt_text, criteria, output)
        elif judge_provider == "ollama":
            raw = _judge_ollama(prompt_text, criteria, output)
        else:
            raw = _judge_claude(prompt_text, criteria, output)

        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

        data = json.loads(raw)
        raw_score = int(data.get("score", 1))
        # passed derives from score alone — judges sometimes return a
        # passed flag that contradicts their own score (seen with Gemini).
        return {
            "passed": raw_score >= 3,
            "score": round((raw_score - 1) / 4, 2),  # normalize 1-5 → 0.0-1.0
            "scorer": f"llm_judge/{judge_provider}",
            "notes": data.get("notes", ""),
        }
    except Exception as e:
        return {
            "passed": False,
            "score": 0.0,
            "scorer": f"llm_judge/{judge_provider}",
            "notes": f"judge error: {e}",
        }
