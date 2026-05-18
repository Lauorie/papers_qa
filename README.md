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
{"id": "q1", "question": "...", "answer": "...", "trajectory_path": "outputs/logs/q1.jsonl", "duration_s": 42.1, "cost_usd": 0.013}
```

## How it works

1. All `*.md` files under `PAPERS_QA_PAPERS_DIR` are loaded into a `dict[paper_id, text]` (paper_id is filename without `.md`).
2. The dict is passed to `RLM.completion(prompt=papers_dict, root_prompt=user_question)` — RLM stores it as the `context` variable inside its Python REPL.
3. The in-REPL LLM (gpt-5.4-mini) sees a bilingual system prompt telling it: "questions are Chinese, papers are English; before grepping, translate keywords; you have a `search_papers()` tool".
4. The model iterates: search → chunk → llm_query sub-calls → aggregate → final answer in Chinese.

Trajectories are saved per question under `outputs/logs/` for the RLM visualizer.
