"""Batch-answer a JSONL of questions.

Input JSONL (one question per line):
    {"id": "q1", "question": "你的问题"}

Output JSONL (one answer per line):
    {"id": "q1", "question": "...", "answer": "...", "cost_usd": 0.01,
     "duration_s": 1.2, "error": null}

Errors are caught per-question so a single failure doesn't stop the batch.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from pathlib import Path

from papers_qa.config import PapersQAConfig
from papers_qa.runner import PapersQA


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch-answer Chinese questions.")
    parser.add_argument("input", type=Path, help="Input JSONL of {id, question}.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL path.")
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )
    log = logging.getLogger("ask_batch")

    cfg = PapersQAConfig.from_env(args.env_file)
    qa = PapersQA(cfg)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open() as fin, args.out.open("w") as fout:
        for lineno, raw in enumerate(fin, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
                qid = row["id"]
                question = row["question"]
            except (json.JSONDecodeError, KeyError) as e:
                log.error("Bad input on line %d: %s", lineno, e)
                continue

            log.info("[%s] %s", qid, question)
            record: dict = {"id": qid, "question": question}
            try:
                result = qa.ask(question)
                record["answer"] = result.answer
                record["cost_usd"] = result.cost_usd
                record["duration_s"] = result.duration_s
                record["error"] = None
            except Exception as e:
                log.exception("[%s] failed", qid)
                record["answer"] = None
                record["error"] = f"{type(e).__name__}: {e}"
                record["traceback"] = traceback.format_exc()

            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()

    log.info("Done. Wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
