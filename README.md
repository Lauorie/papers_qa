# papers_qa

Chinese-question / English-paper QA built on [RLM](../rlm).

## Setup

```bash
cd /home/juli/RLM/papers_qa
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env  # then edit .env to put your real API key
```

## Usage

```bash
# Single question
python scripts/ask.py "Agarwal 2024 论文里 GKD 与 SeqKD 的差异是什么？"

# Batch
python scripts/ask_batch.py questions.jsonl --out answers.jsonl
```

Input batch format (one JSON per line):
```json
{"id": "q1", "question": "你的问题"}
```

Output:
```json
{"id": "q1", "question": "...", "answer": "...", "cost_usd": 0.013, "duration_s": 42.1, "error": null}
```

## Web UI

A Gradio web UI is also available. Install the optional extra and launch:

```bash
uv pip install -e ".[ui]"
python scripts/gradio_app.py            # local on 127.0.0.1:7860
python scripts/gradio_app.py --share    # public *.gradio.live link (no auth!)
```

The UI splits left-right: chat on the left, live per-iteration reasoning
trace on the right. Each iteration card shows the model's response, every
```repl code block executed, its stdout/stderr, and any sub-LLM calls.

**Warning:** `--share` produces an authenticationless public link. Anyone
with the URL can burn your API budget. Keep `PAPERS_QA_MAX_BUDGET_USD` low
and rotate your key if the link leaks. `share=True` also exposes the
contents of `PAPERS_QA_PAPERS_DIR` via Gradio's file server.

## How it works

1. All `*.md` files under `PAPERS_QA_PAPERS_DIR` are loaded into a `dict[paper_id, text]` (paper_id is filename without `.md`).
2. The dict is passed to `RLM.completion(prompt=papers_dict, root_prompt=user_question)` — RLM stores it as the `context` variable inside its Python REPL.
3. The in-REPL LLM (gemini-3.1-flash-lite by default; configurable via `PAPERS_QA_MODEL`) sees a bilingual system prompt telling it: "questions are Chinese, papers are English; before grepping, translate keywords; you have a `search_papers()` tool".
4. The model iterates: search → chunk → llm_query sub-calls → aggregate → final answer in Chinese.

Note on model choice: RLM's openai client does not forward `max_tokens`, so reasoning models (e.g. `gpt-5.4-mini`, `gpt-5.4`) return `content=null` and crash. Stick to non-reasoning chat models like the default `google/gemini-3.1-flash-lite`.

Trajectories are saved per question under `outputs/logs/` for the RLM visualizer.
