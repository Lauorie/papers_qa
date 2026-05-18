"""Ask a single Chinese question against the paper corpus.

Usage:
    python scripts/ask.py "GKD 跟 SeqKD 有啥区别？"
    python scripts/ask.py --question "..." --log-dir outputs/logs
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from papers_qa.config import PapersQAConfig
from papers_qa.runner import PapersQA


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask one question over the paper corpus.")
    parser.add_argument("question", nargs="?", help="The Chinese question.")
    parser.add_argument("--question", dest="question_flag", help="Alternative to positional.")
    parser.add_argument("--env-file", default=None, help="Path to .env (default: auto)")
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Override RLMLogger directory (default: from PAPERS_QA_LOG_DIR).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )

    question = args.question or args.question_flag
    if not question:
        parser.error("Provide a question (positional or --question).")

    cfg = PapersQAConfig.from_env(args.env_file)
    if args.log_dir:
        cfg = PapersQAConfig(**{**cfg.__dict__, "log_dir": Path(args.log_dir).resolve()})

    qa = PapersQA(cfg)
    result = qa.ask(question)

    print(json.dumps(
        {
            "question": result.question,
            "answer": result.answer,
            "cost_usd": result.cost_usd,
            "duration_s": result.duration_s,
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
