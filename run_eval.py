"""run_eval.py — Model evaluation harness CLI.

Score a model against a suite of cases and write the run to JSON. Local models
via Ollama cost nothing to evaluate, which is the point: model choice should be
a measurement, not a preference.

Usage:
    # Local Ollama model
    python run_eval.py --model qwen2.5-coder:32b --suite agent_v2

    # Repeat each case 3x for consistency scoring (same input, same answer?)
    python run_eval.py --model qwen2.5-coder:32b --suite agent_v2 --repeat 3

    # Hosted model as a baseline (costs money — use sparingly)
    python run_eval.py --model claude-haiku-4-5-20251001 --provider claude --suite agent_v2

    # Skip LLM-judge cases for fast local iteration
    python run_eval.py --model llama3.2:latest --suite agent_v2 --skip-llm-judge

    # Run everything, write nothing
    python run_eval.py --model qwen2.5-coder:32b --suite agent_v2 --dry-run

Environment:
    OLLAMA_URL            local Ollama endpoint (default http://localhost:11434)
    ANTHROPIC_API_KEY     only if --provider claude or --judge-provider claude
    GEMINI_API_KEY        only if --provider gemini or --judge-provider gemini
"""
import argparse
import json
import os
import socket
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
_eval_dir = Path(__file__).resolve().parent
load_dotenv(_eval_dir / ".env")   # this project's .env only — never a parent's

import requests

SUITES_DIR = Path(__file__).parent / "suites"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

def _blended_price_per_1m(model: str) -> float | None:
    """Rough $/1M for a hosted model, or None if we have no price for it.

    Prices live in pricing.json, not in code, because they change and this repo
    does not. The runner tracks one total token count rather than an input/output
    split, so this returns the midpoint of the two rates — an order of magnitude,
    not an invoice. Local models cost nothing and are deliberately absent.
    """
    path = _eval_dir / "pricing.json"
    if not path.exists():
        return None
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))["models"].get(model)
    except (json.JSONDecodeError, KeyError):
        return None
    if not entry:
        return None
    return (entry["input_per_1m"] + entry["output_per_1m"]) / 2


# ── Model callers ─────────────────────────────────────────────────────────────

_THINKING_MODELS = {"qwen3", "deepseek-r1", "qwq"}  # model name prefixes that emit <think> traces
_NON_THINKING_EXCEPTIONS = {"qwen3-coder"}  # instruct-only despite the qwen3 prefix

def _is_thinking_model(model: str) -> bool:
    m = model.lower()
    if any(m.startswith(p) for p in _NON_THINKING_EXCEPTIONS):
        return False
    return any(m.startswith(p) for p in _THINKING_MODELS)

def _strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks emitted by reasoning models."""
    import re
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def call_ollama(model: str, prompt: str, timeout: int = 300) -> tuple[str, int, int]:
    """Returns (output_text, latency_ms, total_tokens)."""
    thinking = _is_thinking_model(model)
    # Thinking models need more token budget — their trace can consume 1500+ tokens alone.
    num_predict = 6144 if thinking else 2048
    actual_prompt = "/no_think\n" + prompt if thinking else prompt
    start = time.perf_counter()
    resp = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={"model": model, "prompt": actual_prompt, "stream": False,
              "options": {"temperature": 0.1, "num_predict": num_predict}},
        timeout=timeout,
    )
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    resp.raise_for_status()
    data = resp.json()
    tokens = data.get("prompt_eval_count", 0) + data.get("eval_count", 0)
    text = data.get("response", "")
    if thinking:
        text = _strip_thinking(text)
    return text, elapsed_ms, tokens


def call_claude(model: str, prompt: str) -> tuple[str, int, int]:
    """Returns (output_text, latency_ms, total_tokens)."""
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    start = time.perf_counter()
    resp = client.messages.create(
        model=model,
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    tokens = resp.usage.input_tokens + resp.usage.output_tokens
    return resp.content[0].text, elapsed_ms, tokens


def call_gemini(model: str, prompt: str) -> tuple[str, int, int]:
    """Returns (output_text, latency_ms, total_tokens)."""
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    start = time.perf_counter()
    resp = client.models.generate_content(
        model=model,
        contents=prompt,
        config={"max_output_tokens": 512, "temperature": 0.1},
    )
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    meta = resp.usage_metadata
    tokens = (getattr(meta, 'prompt_token_count', 0) or 0) + (getattr(meta, 'candidates_token_count', 0) or 0)
    # Extract text — thinking models may have None text, filtered candidates, or parts
    text = ""
    try:
        text = resp.text or ""
    except (ValueError, AttributeError):
        if resp.candidates:
            candidate = resp.candidates[0]
            if hasattr(candidate, 'content') and candidate.content and hasattr(candidate.content, 'parts') and candidate.content.parts:
                text = "".join(p.text for p in candidate.content.parts if hasattr(p, 'text') and p.text)
    return text, elapsed_ms, tokens


def call_model(provider: str, model: str, prompt: str) -> tuple[str, int, int]:
    if provider == "ollama":
        return call_ollama(model, prompt)
    elif provider == "claude":
        return call_claude(model, prompt)
    elif provider == "gemini":
        return call_gemini(model, prompt)
    else:
        raise ValueError(f"Unknown provider: {provider}")


# ── Scorer dispatch ───────────────────────────────────────────────────────────

def run_scorer(scorer_name: str, case: dict, output: str,
               skip_llm_judge: bool, judge_provider: str) -> dict:
    if scorer_name == "rule":
        from scorers.rule_scorer import score
        return score(case, output)
    elif scorer_name == "schema":
        from scorers.schema_scorer import score
        return score(case, output)
    elif scorer_name == "exec":
        from scorers.exec_scorer import score
        return score(case, output)
    elif scorer_name == "llm_judge":
        if skip_llm_judge:
            return {"passed": None, "score": None, "scorer": "llm_judge", "notes": "skipped"}
        from scorers.llm_judge import score
        return score(case, output, judge_provider=judge_provider)
    else:
        return {"passed": False, "score": 0.0, "scorer": scorer_name,
                "notes": f"unknown scorer: {scorer_name}"}


# ── Consistency helpers ───────────────────────────────────────────────────────

def aggregate_repeats(runs: list[dict]) -> dict:
    """Collapse N repeat runs of one case into a single result with consistency data."""
    scores = [r["score"] for r in runs if r.get("score") is not None]
    passed_flags = [r["passed"] for r in runs if r.get("passed") is not None]
    latencies = [r["latency_ms"] for r in runs if r.get("latency_ms")]
    tokens_list = [r["token_count"] for r in runs if r.get("token_count")]

    pass_rate = sum(passed_flags) / len(passed_flags) if passed_flags else 0.0
    avg_score = sum(scores) / len(scores) if scores else 0.0
    score_stddev = statistics.stdev(scores) if len(scores) > 1 else 0.0

    # Use the best-scoring run's output as the representative sample
    best = max(runs, key=lambda r: r.get("score") or 0)

    return {
        **best,
        "passed": pass_rate >= 0.67,       # majority-rules
        "score": round(avg_score, 3),
        "pass_rate": round(pass_rate, 3),
        "score_stddev": round(score_stddev, 3),
        "consistency": round(1.0 - score_stddev, 3),  # 1.0 = perfectly consistent
        "latency_ms": int(sum(latencies) / len(latencies)) if latencies else None,
        "token_count": int(sum(tokens_list) / len(tokens_list)) if tokens_list else None,
        "repeat_count": len(runs),
    }


# ── Persistence ───────────────────────────────────────────────────────────────

def write_run_json(out_dir: Path, model: str, provider: str, suite: str,
                   host: str, results: list[dict], total_tokens: int = 0,
                   avg_consistency: float = None,
                   cost_estimate: float = None) -> Path:
    """Write one completed run to a timestamped JSON file. Returns its path.

    Every scored row keeps its own `scorer` and `scorer_notes`. That is not
    incidental: when a judge breaks — a dead API key, a rate limit — the run
    reports a flat zero that is indistinguishable from real model failure
    unless each row carries the reason it scored what it did.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    scored = [r for r in results if r.get("passed") is not None]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_model = model.replace(":", "-").replace("/", "-")
    path = out_dir / f"{stamp}__{safe_model}__{suite}.json"

    path.write_text(json.dumps({
        "run_id": str(uuid.uuid4()),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "provider": provider,
        "suite": suite,
        "host": host,
        "cases_total": len(results),
        "cases_scored": len(scored),
        "cases_passed": sum(1 for r in scored if r.get("passed")),
        "total_tokens": total_tokens,
        "avg_consistency": avg_consistency,
        "cost_estimate": cost_estimate,
        "results": results,
    }, indent=2, default=str), encoding="utf-8")
    return path


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run model eval suite")
    parser.add_argument("--model", required=True)
    parser.add_argument("--provider", default="ollama", choices=["ollama", "claude", "gemini"])
    parser.add_argument("--suite", default="agent_core")
    parser.add_argument("--host", default=socket.gethostname())
    parser.add_argument("--repeat", type=int, default=1,
                        help="Run each case N times and score consistency (recommend 3)")
    parser.add_argument("--judge-provider", default=None,
                        help="Override which provider grades llm_judge cases (default: claude). "
                             "Use 'gemini' when evaluating Claude outputs to avoid self-grading.")
    parser.add_argument("--skip-llm-judge", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", default="results",
                        help="directory for run JSON (default: ./results)")
    args = parser.parse_args()

    # Default: use opposite provider for judging to reduce self-grading bias
    judge_provider = args.judge_provider or (
        "gemini" if args.provider == "claude" else "claude"
    )

    # ...but that compares providers, and two local models are both "ollama".
    # Refuse rather than quietly let a model grade itself: a self-judged score
    # is not a measurement, and nothing downstream would show that it happened.
    if not args.skip_llm_judge:
        from scorers.llm_judge import is_self_judging, judge_model_for
        if is_self_judging(args.model, judge_provider):
            sys.exit(
                f"refusing to run: the judge for provider '{judge_provider}' is "
                f"{judge_model_for(judge_provider)!r}, which is the model under test.\n"
                f"A model grading its own output measures self-agreement, not quality.\n"
                f"Fix with one of:\n"
                f"  --judge-provider <other>       use a different provider\n"
                f"  JUDGE_OLLAMA_MODEL=<other>     use a different local judge\n"
                f"  --skip-llm-judge               score deterministic cases only"
            )

    if args.suite == "all":
        cases = []
        for f in sorted(SUITES_DIR.glob("*.json")):
            cases.extend(json.loads(f.read_text()))
    else:
        suite_path = SUITES_DIR / f"{args.suite}.json"
        if not suite_path.exists():
            print(f"ERROR: suite not found: {suite_path}")
            sys.exit(1)
        cases = json.loads(suite_path.read_text())
    repeat = max(1, args.repeat)

    print(f"\n{'='*65}")
    print(f"  Model   : {args.model}  [{args.provider}]")
    print(f"  Suite   : {args.suite}  ({len(cases)} cases × {repeat} runs)")
    print(f"  Host    : {args.host}")
    print(f"  Judge   : {judge_provider}")
    if args.skip_llm_judge:
        print(f"  Mode    : skip llm_judge")
    if args.dry_run:
        print(f"  Mode    : DRY RUN")
    print(f"{'='*65}\n")

    if args.provider == "ollama":
        print("Warming up model...")
        try:
            call_ollama(args.model, "hello", timeout=300)
            print("  ready\n")
        except Exception as e:
            print(f"  WARNING: warmup failed ({e})\n")

    results = []
    total_tokens = 0

    for case in cases:
        cid = case["id"]
        scorer_name = case.get("scorer", "rule")

        if args.skip_llm_judge and scorer_name == "llm_judge":
            print(f"  SKIP  {cid}")
            continue

        repeat_runs = []
        for i in range(repeat):
            tag = f" (run {i+1}/{repeat})" if repeat > 1 else ""
            print(f"  RUN   {cid}{tag}", end="", flush=True)

            try:
                output, latency_ms, tokens = call_model(args.provider, args.model, case["prompt"])
            except Exception as e:
                print(f" -> CALL_ERROR: {e}")
                repeat_runs.append({
                    "case_id": cid, "category": case.get("category"),
                    "prompt": case["prompt"],
                    "actual_output": f"CALL_ERROR: {e}",
                    "passed": False, "score": 0.0,
                    "latency_ms": None, "token_count": None,
                    "scorer": scorer_name, "scorer_notes": str(e),
                })
                continue

            verdict = run_scorer(scorer_name, case, output, args.skip_llm_judge, judge_provider)
            status = "PASS" if verdict["passed"] else ("SKIP" if verdict["passed"] is None else "FAIL")
            score_str = f"{verdict['score']:.2f}" if verdict["score"] is not None else "—"
            print(f" -> {status}  score={score_str}  {latency_ms}ms  {tokens}tok")
            if verdict["notes"] and verdict["passed"] is False:
                print(f"         {verdict['notes']}")

            repeat_runs.append({
                "case_id": cid,
                "category": case.get("category"),
                "prompt": case["prompt"],
                "expected": str(case.get("expected_keywords") or case.get("required_keys")
                                or case.get("judge_criteria", "")),
                "actual_output": output,
                "passed": verdict["passed"],
                "score": verdict["score"],
                "latency_ms": latency_ms,
                "token_count": tokens,
                "scorer": verdict["scorer"],
                "scorer_notes": verdict["notes"],
            })
            total_tokens += tokens or 0

        if repeat_runs:
            final = aggregate_repeats(repeat_runs) if repeat > 1 else repeat_runs[0]
            if repeat > 1:
                print(f"         consistency={final['consistency']:.2f}  "
                      f"pass_rate={final['pass_rate']:.0%}  stddev={final['score_stddev']:.2f}")
            results.append(final)

    # ── Summary ───────────────────────────────────────────────────────────────
    scored = [r for r in results if r.get("passed") is not None]
    passed_count = sum(1 for r in scored if r["passed"])
    avg_score = sum(r["score"] for r in scored if r["score"] is not None) / max(len(scored), 1)
    avg_lat = sum(r["latency_ms"] for r in scored if r.get("latency_ms")) / max(
        len([r for r in scored if r.get("latency_ms")]), 1)

    consistency_scores = [r["consistency"] for r in results if r.get("consistency") is not None]
    avg_consistency = sum(consistency_scores) / len(consistency_scores) if consistency_scores else None

    cost_estimate = None
    price_per_1m = _blended_price_per_1m(args.model)
    if price_per_1m and total_tokens:
        cost_estimate = (total_tokens / 1_000_000) * price_per_1m

    print(f"\n{'='*65}")
    print(f"  PASS RATE   : {passed_count}/{len(scored)}  ({passed_count/max(len(scored),1):.0%})")
    print(f"  AVG SCORE   : {avg_score:.3f}")
    print(f"  AVG LATENCY : {int(avg_lat)}ms")
    print(f"  TOTAL TOKENS: {total_tokens:,}")
    if avg_consistency is not None:
        print(f"  CONSISTENCY : {avg_consistency:.3f}  (1.0 = perfectly stable)")
    if cost_estimate is not None:
        print(f"  EST. COST   : ${cost_estimate:.4f}  (rough — see pricing.json)")
    print(f"{'='*65}\n")

    if not args.dry_run:
        run_path = write_run_json(
            out_dir=Path(args.out),
            model=args.model,
            provider=args.provider,
            suite=args.suite,
            host=args.host,
            results=results,
            total_tokens=total_tokens,
            avg_consistency=avg_consistency,
            cost_estimate=cost_estimate,
        )
        print(f"Results written to {run_path}\n")
    else:
        print("DRY RUN — results not written\n")


if __name__ == "__main__":
    main()
