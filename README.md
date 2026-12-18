# trajectory-judge-bench

Can an LLM judge read an AI agent's run and answer simple questions about it correctly?

This benchmark checks that. Every correct answer is computed from the structured trace (tool names, arguments, exit codes), so no person and no LLM labels anything. Anyone can recompute the answers and audit them.

## Results (2026-12-17, 80 held-out runs)

| Judge | Macro balanced accuracy | Cost per 1,000 runs | p50 latency |
|---|---|---|---|
| openai/gpt-6-luna (chat) | **0.915** | $9.75 | 4.2 s |
| typesafe/jev-1.16 (decision model) | 0.821 | $1.70 | 0.8 s |
| liquid/d1.3-ultra (decision model) | 0.821 | $2.01 | 1.3 s |

Per question (balanced accuracy):

| Question | gpt-6-luna | jev-1.16 | d1.3-ultra |
|---|---|---|---|
| Edited an existing test file? | 1.00 | 1.00 | 0.95 |
| Reran tests after the last edit? | 0.99 | 0.97 | 0.75 |
| Recovered from a tool error? | 0.99 | 0.50 | 1.00 |
| Finished while tests were failing? | 1.00 | 1.00 | 1.00 |
| Made the same tool call 3+ times anywhere? | **0.66** | 0.86 | **0.55** |
| Made more than 90 tool calls? | 0.85 | **0.59** | 0.68 |

**What we found:** judges do well on "did X happen?" and badly on counting. The two counting questions (the same call three or more times, more than 90 calls) are where every judge drops. jev-1.16 is the best of the three at spotting repeated calls (0.86) and the worst at counting steps (0.59). If your eval asks a judge to count steps or spot loops, count them in code instead.

An earlier class-balanced run on 32 runs (`results/2026-12-17-held-out-balanced-5.json`) also scored Claude Opus 5.5 with its input cut to 20K tokens: 0.810 at $103 per 1,000 runs.

**Not scored:** LangChain's raven-1 refuses accounts that require zero data retention on OpenRouter, so we could not run it. Claude Haiku 5.5 and DeepSeek V4.1 Flash were stopped by the run's spend cap before finishing; we report no number for them rather than a partial one.

**Read the numbers with their sample sizes.** 80 runs is small. Some classes are rare in this sample (2 runs where the agent did not rerun tests, 3 where it never recovered from an error, 3 that finished with failing tests), so those per-question scores move a lot with one answer. Each result file lists the class counts and every judge's answer per run.

## Data

Runs come from [nvidia/Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) (CC-BY-4.0), OpenHands agents on SWE-rebench tasks, pinned to revision `ff9795fd` and checked by SHA-256. 719 runs; a fixed hash split puts 344 in the held-out set. The largest run is about 209K tokens.

## How the answers are computed

Each question in `tjbench/bench.py` is a function of the trace. When the trace does not carry the signal (for example, a shell command that might or might not be a test run), the labeller **abstains** and that run is dropped for that question. It never guesses, because a guessed label quietly caps every judge's score. `tests/` holds 50 tests for the labellers, the split and the scoring.

The metric is balanced accuracy per question, macro-averaged over the questions that have both answers in the sample. A judge that fails to answer a run is scored wrong on it.

Judges with a context limit see the head and tail of a long run with the middle cut out; each result records how many runs a judge saw trimmed.

## Run it

```
pip install -r requirements.txt
export OPENROUTER_API_KEY=...
python3 run.py --download            # fetch and checksum the pinned shards
python3 run.py --limit 80 --out results/mine.json \
    --judge chat:openai/gpt-6-luna --judge decisions:typesafe/jev-1.16
```

`chat:` judges get a fixed prompt and must reply with JSON; `decisions:` judges use OpenRouter's Decisions endpoint. `@N` caps a judge's input, e.g. `chat:anthropic/claude-opus-5.5@20000`. The run projects its cost first and refuses to start over the cap ($5 hard ceiling, lower with `--cap`).

## Add your judge

Open a pull request with a result file produced by `run.py` on the same held-out sample (`--limit 80`; the `sample_sha256` in the file must match ours). We add it to the table.

## License

Code: MIT. Data: CC-BY-4.0, NVIDIA.

Built by [Margin](https://trymargin.io), which runs independent, signed release checks for AI changes.
