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


def test_prompt_survives_rlm_format_call():
    """Regression: RLM's build_rlm_system_prompt() does .format() on the prompt,
    so any literal braces in our addendum must be escaped (doubled).
    """
    from rlm.core.types import QueryMetadata
    from rlm.utils.prompts import build_rlm_system_prompt

    from papers_qa.prompts import build_bilingual_system_prompt

    system_prompt = build_bilingual_system_prompt(num_papers=79)
    # This call would raise KeyError: 'paper_id' before the brace-escape fix.
    messages = build_rlm_system_prompt(
        system_prompt=system_prompt,
        query_metadata=QueryMetadata("dummy prompt"),
        custom_tools=None,
    )
    assert isinstance(messages, list)
    assert messages[0]["role"] == "system"
    # After RLM's .format(), our escaped {{paper_id}} should appear as {paper_id}
    assert "{paper_id" in messages[0]["content"]
    # The base prompt's {custom_tools_section} placeholder should have been consumed
    assert "{custom_tools_section}" not in messages[0]["content"]
