from papers_qa.prompts import build_bilingual_system_prompt


def test_prompt_contains_chinese_guidance():
    prompt = build_bilingual_system_prompt(num_papers=79)
    assert "中文" in prompt or "Chinese" in prompt
    assert "English" in prompt
    assert "search_papers" in prompt
    assert "paper_id" in prompt or "context.keys()" in prompt


def test_prompt_keeps_base_repl_instructions():
    prompt = build_bilingual_system_prompt(num_papers=79)
    assert "answer" in prompt
    assert "ready" in prompt
    assert "llm_query" in prompt
    assert "```repl" in prompt


def test_prompt_keeps_custom_tools_placeholder():
    prompt = build_bilingual_system_prompt(num_papers=79)
    assert "{custom_tools_section}" in prompt


def test_prompt_substitutes_paper_count():
    prompt = build_bilingual_system_prompt(num_papers=42)
    assert "42 English" in prompt
    assert "{num_papers}" not in prompt
