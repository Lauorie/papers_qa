"""Static CSS + head JS for the Claude-style UI.

Imported by `papers_qa.ui.handler` and `scripts/gradio_app.py` as constants.
Keeping CSS in a Python string (rather than a separate .css file) avoids
adding a file-loading code path inside Gradio's `launch(css=...)`.
"""
from __future__ import annotations

# Force light mode and hide Gradio's default chrome we don't want.
HEAD_JS = """
<script>
window.addEventListener('DOMContentLoaded', () => {
    // Force light theme.
    document.documentElement.classList.remove('dark');
    document.body && document.body.classList.remove('dark');
});

// Auto-scroll chat to bottom on content mutation.
// Update live elapsed-time counters every 250ms.
window.addEventListener('load', () => {
    const startScroll = () => {
        const el = document.querySelector('.pq-chat-scroll');
        if (!el) { setTimeout(startScroll, 200); return; }
        const obs = new MutationObserver(() => {
            el.scrollTop = el.scrollHeight;
        });
        obs.observe(el, { childList: true, subtree: true, characterData: true });
    };
    startScroll();

    const tickElapsed = () => {
        const now = Date.now();
        document.querySelectorAll('.pq-progress-elapsed[data-pq-elapsed-start]').forEach((el) => {
            const start = parseInt(el.getAttribute('data-pq-elapsed-start'), 10);
            if (!start || isNaN(start)) return;
            const sec = Math.max(0, (now - start) / 1000);
            el.textContent = `已等待 ${sec.toFixed(1)}s`;
        });
    };
    setInterval(tickElapsed, 250);
});
</script>
"""


CSS = r"""
/* =====  Reset & base typography  ============================== */
:root {
    --pq-bg: #FAF9F5;
    --pq-panel: #F5F4ED;
    --pq-card: #FFFCF5;
    --pq-code: #EEEDE3;
    --pq-text: #3D3D3A;
    --pq-muted: #6B6B66;
    --pq-faint: #9A9A95;
    --pq-accent: #C96442;
    --pq-accent-hover: #B85734;
    --pq-accent-soft: rgba(201, 100, 66, 0.12);
    --pq-border: rgba(0, 0, 0, 0.06);
    --pq-border-soft: rgba(0, 0, 0, 0.04);
    --pq-success: #6B8E5A;
    --pq-warn: #B38933;
    --pq-error: #B85F4A;

    --pq-font-ui: ui-sans-serif, -apple-system, BlinkMacSystemFont,
                  "Segoe UI", "Helvetica Neue", Arial, "PingFang SC",
                  "Microsoft YaHei", sans-serif;
    --pq-font-body: Charter, Georgia, "Iowan Old Style", "Source Serif Pro",
                    ui-serif, serif;
    --pq-font-mono: "JetBrains Mono", "SF Mono", Menlo, Consolas,
                    ui-monospace, monospace;
}

html, body, .gradio-container, gradio-app {
    background: var(--pq-bg) !important;
    color: var(--pq-text) !important;
    font-family: var(--pq-font-ui);
    font-size: 15.5px;
    line-height: 1.65;
}

.gradio-container {
    max-width: 100% !important;
    margin: 0 auto !important;
    padding: 20px 32px 20px !important;
}

/* =====  Header / banner  ===================================== */
.pq-header {
    display: flex;
    align-items: baseline;
    gap: 12px;
    padding: 4px 6px 14px;
    border-bottom: 1px solid var(--pq-border);
    margin-bottom: 14px;
}
.pq-header-mark {
    color: var(--pq-accent);
    font-size: 18px;
    line-height: 1;
}
.pq-header h2 {
    margin: 0;
    font-family: var(--pq-font-body);
    font-size: 19px;
    font-weight: 600;
    color: var(--pq-text);
    letter-spacing: -0.005em;
}
.pq-header .pq-sub {
    color: var(--pq-muted);
    font-size: 12.5px;
    margin-left: 6px;
}

/* =====  Two-column layout  =================================== */
.pq-main {
    display: grid;
    grid-template-columns: 1.7fr 1fr;
    gap: 24px;
    align-items: start;
}
.pq-col {
    display: flex;
    flex-direction: column;
    gap: 14px;
}

/* =====  Chat column  ========================================= */
.pq-chat-shell {
    background: var(--pq-panel);
    border: 1px solid var(--pq-border);
    border-radius: 12px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    height: calc(100vh - 240px);
    min-height: 540px;
}
.pq-chat-scroll {
    flex: 1 1 auto;
    overflow-y: auto;
    padding: 24px 26px;
    scroll-behavior: smooth;
}
.pq-chat-empty {
    color: var(--pq-faint);
    text-align: center;
    margin-top: 22vh;
    font-family: var(--pq-font-body);
    font-style: italic;
}

/* Individual messages */
.pq-msg {
    margin: 0 0 22px 0;
    animation: pq-fadein 200ms ease-out;
}
@keyframes pq-fadein {
    from { opacity: 0; transform: translateY(4px); }
    to   { opacity: 1; transform: translateY(0); }
}
.pq-msg-user {
    background: var(--pq-card);
    border: 1px solid var(--pq-border);
    border-radius: 10px;
    padding: 14px 18px;
    margin-left: 0;
    font-family: var(--pq-font-body);
}
.pq-msg-assistant {
    padding: 14px 18px 4px;
    font-family: var(--pq-font-body);
}
.pq-msg-body { color: var(--pq-text); }
.pq-msg-body p { margin: 0 0 10px 0; }
.pq-msg-body p:last-child { margin-bottom: 0; }
.pq-msg-body code {
    background: var(--pq-code);
    padding: 1px 5px;
    border-radius: 3px;
    font-size: 13.5px;
    font-family: var(--pq-font-mono);
    color: var(--pq-text);
}
.pq-msg-body pre {
    background: var(--pq-code);
    border: 1px solid var(--pq-border-soft);
    padding: 12px 14px;
    border-radius: 8px;
    overflow-x: auto;
    font-size: 13px;
    font-family: var(--pq-font-mono);
    line-height: 1.55;
}
.pq-msg-body table {
    border-collapse: collapse;
    margin: 10px 0;
    font-size: 14px;
}
.pq-msg-body th, .pq-msg-body td {
    border: 1px solid var(--pq-border);
    padding: 6px 10px;
    text-align: left;
}
.pq-msg-body th { background: var(--pq-code); font-weight: 600; }

/* Progress card inside an assistant turn */
.pq-progress {
    margin: 8px 0 14px 0;
    padding: 12px 14px;
    background: var(--pq-bg);
    border: 1px solid var(--pq-border);
    border-radius: 8px;
    font-family: var(--pq-font-mono);
    font-size: 12.5px;
    color: var(--pq-muted);
}
.pq-progress-row {
    display: flex;
    gap: 8px;
    line-height: 1.7;
    animation: pq-fadein 150ms ease-out;
}
.pq-progress-bullet { color: var(--pq-accent); flex: 0 0 auto; }
/* The LAST row indicates "currently working" -- give it a gentle pulse so
   the user knows the page isn't frozen during the 5-30s thinking gaps. */
.pq-progress-row:last-child .pq-progress-bullet {
    animation: pq-pulse 1.4s ease-in-out infinite;
}
.pq-progress-row:last-child .pq-progress-text::after {
    content: "";
    display: inline-block;
    width: 1.4em;
    text-align: left;
    animation: pq-dots 1.4s steps(4, end) infinite;
}
@keyframes pq-pulse {
    0%, 100% { opacity: 1; }
    50%      { opacity: 0.35; }
}
@keyframes pq-dots {
    0%    { content: "";    }
    25%   { content: ".";   }
    50%   { content: "..";  }
    75%   { content: "..."; }
    100%  { content: "";    }
}

/* Elapsed counter inside the last progress row */
.pq-progress-elapsed {
    margin-left: auto;
    color: var(--pq-faint);
    font-size: 11.5px;
    font-variant-numeric: tabular-nums;
}
.pq-progress-collapsed {
    padding: 6px 10px;
    background: rgba(107, 142, 90, 0.10);
    border: 1px solid rgba(107, 142, 90, 0.25);
    color: var(--pq-success);
    border-radius: 999px;
    display: inline-flex;
    width: fit-content;
    font-family: var(--pq-font-mono);
    font-size: 11.5px;
    gap: 6px;
}
.pq-progress-collapsed-check { color: var(--pq-success); font-weight: 600; }

/* =====  Composer (input row)  ================================ */
.pq-composer-wrap {
    border-top: 1px solid var(--pq-border);
    padding: 14px 20px 16px;
    background: var(--pq-panel);
}
.pq-composer-wrap textarea {
    background: var(--pq-card) !important;
    border: 1px solid var(--pq-border) !important;
    border-radius: 10px !important;
    padding: 12px 14px !important;
    font-family: var(--pq-font-ui) !important;
    font-size: 15px !important;
    color: var(--pq-text) !important;
    resize: none !important;
    min-height: 50px;
}
.pq-composer-wrap textarea:focus {
    border-color: var(--pq-accent) !important;
    box-shadow: 0 0 0 3px var(--pq-focus-ring, rgba(201, 100, 66, 0.20)) !important;
    outline: none !important;
}
.pq-composer-wrap .pq-buttons {
    display: flex;
    gap: 10px;
    margin-top: 10px;
    justify-content: flex-end;
}
.pq-composer-wrap button[variant="primary"], .pq-composer-wrap .primary {
    background: var(--pq-accent) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 8px 18px !important;
    font-family: var(--pq-font-ui) !important;
    font-size: 14px !important;
    font-weight: 500;
    cursor: pointer;
    transition: background 120ms ease;
}
.pq-composer-wrap button[variant="primary"]:hover, .pq-composer-wrap .primary:hover {
    background: var(--pq-accent-hover) !important;
}
.pq-composer-wrap button[variant="secondary"], .pq-composer-wrap .secondary {
    background: transparent !important;
    color: var(--pq-muted) !important;
    border: 1px solid var(--pq-border) !important;
    border-radius: 8px !important;
    padding: 8px 14px !important;
}
.pq-composer-wrap button[variant="secondary"]:hover, .pq-composer-wrap .secondary:hover {
    color: var(--pq-text) !important;
    border-color: rgba(0, 0, 0, 0.12) !important;
    background: rgba(0, 0, 0, 0.02) !important;
}

/* =====  Trace column  ======================================== */
.pq-trace-shell {
    background: var(--pq-panel);
    border: 1px solid var(--pq-border);
    border-radius: 12px;
    overflow: hidden;
    height: calc(100vh - 240px);
    min-height: 540px;
    display: flex;
    flex-direction: column;
}
.pq-trace-head {
    padding: 14px 20px 10px;
    border-bottom: 1px solid var(--pq-border);
}
.pq-trace-head .pq-kicker {
    color: var(--pq-muted);
    font-family: var(--pq-font-mono);
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 1.2px;
}
.pq-trace-head h3 {
    margin: 2px 0 0 0;
    font-family: var(--pq-font-body);
    font-size: 15.5px;
    color: var(--pq-text);
}
.pq-trace-scroll {
    flex: 1 1 auto;
    overflow-y: auto;
    padding: 16px 20px;
    font-size: 13px;
}
.pq-trace-empty {
    color: var(--pq-faint);
    text-align: center;
    margin-top: 14vh;
    font-style: italic;
    font-family: var(--pq-font-body);
}

/* Iteration cards */
details.pq-iter {
    margin: 0 0 12px 0;
    border: 1px solid var(--pq-border);
    border-left: 2px solid var(--pq-faint);
    border-radius: 8px;
    background: var(--pq-bg);
    overflow: hidden;
}
details.pq-iter[data-state="warn"]  { border-left-color: var(--pq-warn); }
details.pq-iter[data-state="error"] { border-left-color: var(--pq-error); }
details.pq-iter[data-state="final"] { border-left-color: var(--pq-success); }
details.pq-iter > summary {
    padding: 9px 14px;
    cursor: pointer;
    font-family: var(--pq-font-mono);
    font-size: 12.5px;
    color: var(--pq-text);
    display: flex;
    gap: 12px;
    align-items: center;
    list-style: none;
}
details.pq-iter > summary::-webkit-details-marker { display: none; }
details.pq-iter > summary::before {
    content: "▸";
    color: var(--pq-faint);
    font-size: 10px;
    transition: transform 120ms;
}
details.pq-iter[open] > summary::before {
    transform: rotate(90deg);
    display: inline-block;
}
.pq-iter-n { color: var(--pq-accent); font-weight: 600; }
.pq-iter-time, .pq-iter-blocks { color: var(--pq-muted); }
.pq-iter-body {
    padding: 4px 14px 14px;
    border-top: 1px solid var(--pq-border-soft);
}
.pq-iter-model {
    background: var(--pq-card);
    border-radius: 6px;
    padding: 10px 12px;
    margin: 10px 0;
    font-family: var(--pq-font-mono);
    font-size: 12px;
    color: var(--pq-muted);
    white-space: pre-wrap;
    line-height: 1.55;
}
.pq-iter-pair {
    margin: 10px 0;
    background: var(--pq-card);
    border: 1px solid var(--pq-border-soft);
    border-radius: 6px;
    overflow: hidden;
}
.pq-iter-pair pre {
    margin: 0;
    padding: 10px 12px;
    font-family: var(--pq-font-mono);
    font-size: 12px;
    line-height: 1.55;
    overflow-x: auto;
    background: transparent;
    border: none;
}
.pq-iter-pair pre.pq-code {
    border-bottom: 1px solid var(--pq-border-soft);
    color: var(--pq-text);
}
.pq-iter-pair pre.pq-stdout { color: var(--pq-muted); background: var(--pq-code); }
.pq-iter-pair pre.pq-stderr { color: var(--pq-error); background: rgba(184, 95, 74, 0.06); }

/* Syntax highlight tokens (from highlight.py) */
.pq-tok-kw   { color: #6F4D8C; }
.pq-tok-str  { color: #8C5A2B; }
.pq-tok-num  { color: #466E5C; }
.pq-tok-com  { color: var(--pq-faint); font-style: italic; }
.pq-tok-fn   { color: #2C5A7F; }

/* (Sub-call expansion CSS removed; render.py does not yet emit
   details.pq-subcall. Re-add when render_iter_card grows sub-call rendering.) */

/* Alert cards */
.pq-alert {
    margin: 10px 0;
    padding: 12px 14px;
    border-radius: 8px;
    font-family: var(--pq-font-mono);
    font-size: 12.5px;
}
.pq-alert-error   { background: rgba(184, 95, 74, 0.08);  border: 1px solid rgba(184, 95, 74, 0.25);  color: var(--pq-error); }
.pq-alert-timeout { background: rgba(179, 137, 51, 0.08); border: 1px solid rgba(179, 137, 51, 0.25); color: var(--pq-warn); }

/* =====  Status bar  ========================================== */
.pq-status {
    margin-top: 14px;
    padding: 8px 14px;
    background: var(--pq-panel);
    border: 1px solid var(--pq-border);
    border-radius: 8px;
    font-family: var(--pq-font-mono);
    font-size: 12px;
    color: var(--pq-muted);
}

/* =====  Scrollbars  ========================================== */
.pq-chat-scroll::-webkit-scrollbar,
.pq-trace-scroll::-webkit-scrollbar {
    width: 8px;
}
.pq-chat-scroll::-webkit-scrollbar-track,
.pq-trace-scroll::-webkit-scrollbar-track {
    background: transparent;
}
.pq-chat-scroll::-webkit-scrollbar-thumb,
.pq-trace-scroll::-webkit-scrollbar-thumb {
    background: rgba(0, 0, 0, 0.10);
    border-radius: 4px;
}
.pq-chat-scroll::-webkit-scrollbar-thumb:hover,
.pq-trace-scroll::-webkit-scrollbar-thumb:hover {
    background: rgba(0, 0, 0, 0.20);
}

/* Hide Gradio's default footer */
footer { display: none !important; }

/* Markdown elements inside chat assistant bodies */
.pq-msg-body ul, .pq-msg-body ol { margin: 6px 0 10px 22px; padding: 0; }
.pq-msg-body li { margin: 4px 0; }
.pq-msg-body h1, .pq-msg-body h2, .pq-msg-body h3, .pq-msg-body h4 {
    margin: 12px 0 6px 0;
    font-family: var(--pq-font-body);
    font-weight: 600;
    color: var(--pq-text);
    letter-spacing: -0.005em;
}
.pq-msg-body h1 { font-size: 19px; }
.pq-msg-body h2 { font-size: 17px; }
.pq-msg-body h3 { font-size: 15.5px; }
.pq-msg-body h4 { font-size: 14.5px; }
.pq-msg-body blockquote {
    margin: 8px 0;
    padding: 4px 12px;
    border-left: 3px solid var(--pq-accent);
    color: var(--pq-muted);
    font-style: italic;
}
.pq-msg-body hr {
    border: none;
    border-top: 1px solid var(--pq-border);
    margin: 16px 0;
}
.pq-msg-body a { color: var(--pq-accent); text-decoration: underline; text-underline-offset: 2px; }
.pq-msg-body a:hover { color: var(--pq-accent-hover); }
"""
