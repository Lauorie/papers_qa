"""Minimal Python syntax highlighter.

We do NOT use Pygments or highlight.js because:
- Pygments adds 6+ MB of dependencies for code we render in 10-line snippets.
- highlight.js is JS-side, but Gradio's HTML rendering happens server-side.

This module does just enough: keywords, strings, numbers, comments, and
function-call names. It is single-pass regex-based. It never raises -- bad
input falls through as escaped plain text.
"""
from __future__ import annotations

import html
import re

_KEYWORDS = frozenset(
    """
    False None True and as assert async await break class continue def del
    elif else except finally for from global if import in is lambda nonlocal
    not or pass raise return try while with yield match case
    """.split()
)

# Order matters: comments and strings must be matched before keywords/identifiers
# so we don't incorrectly highlight tokens inside a string or comment.
_TOKEN_RE = re.compile(
    r"""
    (?P<com>\#[^\n]*)                              # comment to end of line
  | (?P<str>"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*') # string literal (single or double, no triple)
  | (?P<num>\b\d+(?:\.\d*)?(?:e[+-]?\d+)?\b)       # numeric literal
  | (?P<fn>\b[A-Za-z_][A-Za-z_0-9]*)(?=\s*\()      # name followed by '(' -> function call
  | (?P<id>\b[A-Za-z_][A-Za-z_0-9]*\b)             # bare identifier (or keyword)
    """,
    re.VERBOSE,
)


def highlight_python(code: str) -> str:
    """Return HTML where Python tokens are wrapped in styled spans.

    Never raises -- on any error, returns the html-escaped input unchanged.
    """
    if not code:
        return ""
    try:
        out: list[str] = []
        last = 0
        for m in _TOKEN_RE.finditer(code):
            # Append the (escaped) text between the previous match and this one.
            # We use quote=False because this text becomes element content, not
            # an attribute value -- quotes are safe and the tests expect them raw.
            if m.start() > last:
                out.append(html.escape(code[last:m.start()], quote=False))
            kind = m.lastgroup
            text = m.group()
            esc = html.escape(text, quote=False)
            if kind == "com":
                out.append(f'<span class="pq-tok-com">{esc}</span>')
            elif kind == "str":
                out.append(f'<span class="pq-tok-str">{esc}</span>')
            elif kind == "num":
                out.append(f'<span class="pq-tok-num">{esc}</span>')
            elif kind == "fn":
                out.append(f'<span class="pq-tok-fn">{esc}</span>')
            elif kind == "id":
                if text in _KEYWORDS:
                    out.append(f'<span class="pq-tok-kw">{esc}</span>')
                else:
                    out.append(esc)
            else:
                out.append(esc)
            last = m.end()
        # Trailing text after the last match
        if last < len(code):
            out.append(html.escape(code[last:], quote=False))
        return "".join(out)
    except Exception:
        return html.escape(code, quote=False)
