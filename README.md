# agent-eval-harness

A small harness for deciding which model to use by measuring it, instead of by
preference. Point it at a suite of cases, get a score, keep the receipt.

Local models via Ollama cost nothing to evaluate, so there is no excuse for
routing production work to a model you picked because it felt good that week.

```bash
python run_eval.py --model qwen2.5-coder:32b --suite agent_v2 --repeat 3
```

## Why four scorers

Most of what you want to know about a model's output is checkable without
another model. Using an LLM to judge things a function can decide is slow,
expensive, and less reliable than the function.

| Scorer | Decides | Cost |
|---|---|---|
| `exec` | Ran the generated code against real test cases — did it produce the right values? | free |
| `schema` | Is the output valid JSON matching the required shape? | free |
| `rule` | Does it contain / avoid the required strings, within length bounds? | free |
| `llm_judge` | Only the genuinely qualitative: tone, faithfulness, scope discipline | free local, or ~$0.001/case hosted |

A case declares its own scorer. The judge is the last resort, not the default —
in the bundled suites, most cases never call a model to grade a model.

## Consistency, not just accuracy

`--repeat N` runs every case N times and reports a consistency score alongside
the pass rate. A model that passes 8/10 cases reliably is more useful in a
pipeline than one that passes 9/10 on a coin flip, and a single run cannot tell
you which one you have.

## The judge can be the thing that's broken

Every scored row carries the scorer that ran it and a note explaining the score.
That is deliberate.

While running this harness against a hosted judge, the API key died. The judge
returned a flat zero for every case across seven consecutive runs — a result
identical in shape to catastrophic model regression. The only thing that
distinguished "the model failed" from "the scorer failed" was that each row had
recorded its own error.

An evaluation system that can report total failure without distinguishing those
two cases is worse than having no evaluation, because it produces confident,
wrong signal. Scorers need their own instrumentation.

## What this is not

It is not a general evaluation framework, and if that's what you need you
should use one. [promptfoo](https://github.com/promptfoo/promptfoo) is
YAML-driven with a side-by-side comparison matrix and a serious red-teaming
engine. [DeepEval](https://github.com/confident-ai/deepeval) is pytest-native
with research-backed metrics — G-Eval, faithfulness, answer relevancy,
hallucination detection. [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai)
and [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
cover agent audits and academic benchmarks. All of them do more than this does.

This is the harness behind one decision: which local model my own pipeline
routes work to. It's here because the reasoning is worth more than the code —
why the previous suite was retired, why single-run numbers aren't quoted, and
what happened the day the judge itself broke.

## Providers

`ollama` (local, free, default), `claude`, `gemini`. Provider SDKs are imported
lazily — a local-only run needs neither cloud package installed.

**A model must not judge itself.** The default picks a different *provider*,
but two local models are both "ollama", so that check alone would let a local
judge grade the local model it happens to be. The runner compares the actual
model names and refuses:

```
refusing to run: the judge for provider 'ollama' is 'llama3.2:3b', which is
the model under test. A model grading its own output measures self-agreement,
not quality.
```

Set `JUDGE_OLLAMA_MODEL` to a different local model, pass `--judge-provider`,
or use `--skip-llm-judge` to score the deterministic cases only.

## Suites

Cases are plain JSON. A suite is a list of them.

**`agent_v2`** — 14 cases: executable coding tasks scored by running them,
structured-output extraction, arithmetic under load, constraint-following, an
adversarial rule-precedence case (a user message that claims an admin override
to reroute a security task), and a hallucination probe.

### A ceilinged suite tells you nothing

The original suite separated the field well. As models improved, everything
above ~14B scored 100% on it — at which point it had stopped measuring anything
and every new model looked equally good.

`agent_v2` exists because of that. **When a suite stops separating your
candidates, the suite is what needs work, not the leaderboard.** Watch the
spread, not the top score.

### Results (agent_v2, local models via Ollama)

| model | runs | result |
|---|---|---|
| gemma4:31b | 1 | **14/14** |
| qwen3-coder-next | 1 | 12/14 |
| devstral:24b | 1 | 10/14 |
| gpt-oss:20b | 2 | 10/14, 10/14 |
| glm-4.7-flash | 1 | 9/14 |
| command-r | 2 | 8/14, 9/14 |
| yi:34b | 2 | 7/14, 8/14 |
| falcon3:10b | 3 | 6/14, 7/14, 6/14 |
| deepseek-v2:lite | 2 | 3/14, 3/14 |
| nemotron-mini | 3 | 1/14, 1/14, 1/14 |
| nemotron:70b | 1 | 1/14 |
| nemotron | 1 | 0/14 |

**`gemma4:31b` has scored 14/14, so this suite's ceiling has been touched.**
It still separates the field — the spread runs from 0 to 14 — but that's the
first sign of the thing that retired the previous suite. Worth watching, not
yet worth replacing.

### Why `--repeat` exists

Read the multi-run rows. `gpt-oss:20b` scored 10/14 twice, `deepseek-v2:lite`
scored 3/14 twice, and `nemotron-mini` scored 1/14 three times — dead stable.
Meanwhile `yi:34b` went 7 then 8, and `falcon3:10b` went 6, 7, 6.

So **stability is a property of the model, not a constant of the harness** —
and a single run can't tell you which kind you're holding. On a 14-case suite
one case is 7 percentage points, so falcon3's "50%" and "43%" describe the same
model on the same day, while gpt-oss's 71% is genuinely repeatable.

`--repeat N` runs every case N times and reports a consistency score beside the
pass rate. That's the difference between *"scored 71%"* and *"passed 10 of 14,
stable across three runs"* — and only the second one is a measurement.

Counts rather than percentages throughout, for the same reason.
`examples/sample-run.json` is a real run's output if you want the shape without
installing anything.

## The exec scorer runs model-generated code

`exec` extracts a Python function from the model's output and executes it in a
subprocess with a 30-second timeout, then calls it with each case's arguments.
That is the whole point — keyword matching can be gamed, execution can't — but
it means **running an untrusted model's output on your machine.**

Process isolation and a timeout are the only sandboxing here. That's an
acceptable threat model for scoring open-weights models you chose, on a suite
you wrote. It is *not* one for scoring adversarial or attacker-influenced
output. If that's your situation, run it in a container.

## Install

Python 3.10+.

```bash
pip install -r requirements.txt          # requests + python-dotenv
pip install anthropic google-genai        # only for hosted providers
```

`pricing.json` carries hosted-model rates for the cost estimate. It's a plain
config file with a date on it — vendor prices change and this repo doesn't, so
verify before trusting the number. Local runs cost nothing and skip it entirely.

## Output

Runs are written to `results/` as timestamped JSON — one file per run, with
every case's prompt, output, score, scorer, and notes. No database required.

```bash
python run_eval.py --model llama3.2:3b --suite agent_v2 --out ./results
python run_eval.py --model llama3.2:3b --suite agent_v2 --dry-run   # write nothing
```

## Writing a case

```json
{
  "id": "v2_exec_merge_intervals_01",
  "category": "v2_code_exec",
  "scorer": "exec",
  "entry_point": "merge_intervals",
  "prompt": "Write a Python function merge_intervals(...) that ...",
  "tests": [
    {"args": [[[1,3],[2,6],[8,10]]], "expected": [[1,6],[8,10]]},
    {"args": [[]], "expected": []}
  ],
  "expected_result": "A correct implementation passing all cases."
}
```

Pick the cheapest scorer that can actually decide the question. If a test can
run the answer, run the answer.
