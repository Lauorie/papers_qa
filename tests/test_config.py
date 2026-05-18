import dataclasses
import os
from pathlib import Path

import pytest

from papers_qa.config import PapersQAConfig


def test_from_env_reads_defaults(monkeypatch, tmp_path):
    papers_dir = tmp_path / "papers"
    papers_dir.mkdir()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://aiberm.com/v1")
    monkeypatch.setenv("PAPERS_QA_MODEL", "gpt-5.4-mini")
    monkeypatch.setenv("PAPERS_QA_PAPERS_DIR", str(papers_dir))

    cfg = PapersQAConfig.from_env()

    assert cfg.api_key == "sk-test"
    assert cfg.base_url == "https://aiberm.com/v1"
    assert cfg.model_name == "gpt-5.4-mini"
    assert cfg.papers_dir == papers_dir
    assert cfg.max_iterations == 30
    assert cfg.max_depth == 2


def test_missing_api_key_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("PAPERS_QA_PAPERS_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        PapersQAConfig.from_env(env_file=str(tmp_path / "nonexistent.env"))


def test_frozen(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PAPERS_QA_PAPERS_DIR", str(tmp_path))
    cfg = PapersQAConfig.from_env()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.model_name = "other"


def test_missing_papers_dir_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("PAPERS_QA_PAPERS_DIR", raising=False)
    with pytest.raises(ValueError, match="PAPERS_QA_PAPERS_DIR"):
        PapersQAConfig.from_env(env_file=str(tmp_path / "nonexistent.env"))


def test_optional_float_handles_empty_string(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PAPERS_QA_PAPERS_DIR", str(tmp_path))
    monkeypatch.setenv("PAPERS_QA_MAX_BUDGET_USD", "")
    monkeypatch.setenv("PAPERS_QA_MAX_TIMEOUT_S", "")
    cfg = PapersQAConfig.from_env()
    assert cfg.max_budget_usd is None
    assert cfg.max_timeout_s is None


def test_default_model_is_gemini_flash_lite(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PAPERS_QA_PAPERS_DIR", str(tmp_path))
    monkeypatch.delenv("PAPERS_QA_MODEL", raising=False)
    cfg = PapersQAConfig.from_env(env_file=str(tmp_path / "nonexistent.env"))
    assert cfg.model_name == "google/gemini-3.1-flash-lite"
