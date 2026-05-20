"""Tests for the tiny Python syntax highlighter."""
from __future__ import annotations

from papers_qa.ui.highlight import highlight_python


def test_keywords_get_kw_class():
    out = highlight_python("def foo(): pass")
    assert '<span class="pq-tok-kw">def</span>' in out
    assert '<span class="pq-tok-kw">pass</span>' in out


def test_string_literal_double_quoted():
    out = highlight_python('print("hello")')
    assert '<span class="pq-tok-str">"hello"</span>' in out


def test_string_literal_single_quoted():
    out = highlight_python("print('hi')")
    assert '<span class="pq-tok-str">\'hi\'</span>' in out


def test_comment_to_end_of_line():
    out = highlight_python("x = 1  # this is a comment")
    assert '<span class="pq-tok-com"># this is a comment</span>' in out


def test_number_literal():
    out = highlight_python("x = 42")
    assert '<span class="pq-tok-num">42</span>' in out


def test_function_call_name():
    out = highlight_python("search_papers([1])")
    assert '<span class="pq-tok-fn">search_papers</span>' in out


def test_html_special_chars_escaped():
    out = highlight_python("x < y and y > z")
    # The naive output would inject raw < > breaking HTML; we escape first.
    assert "&lt;" in out
    assert "&gt;" in out
    # but the `and` keyword still gets highlighted
    assert '<span class="pq-tok-kw">and</span>' in out


def test_empty_input():
    assert highlight_python("") == ""


def test_does_not_crash_on_weird_input():
    # Unterminated string shouldn't crash
    out = highlight_python('x = "unterminated')
    assert isinstance(out, str)
