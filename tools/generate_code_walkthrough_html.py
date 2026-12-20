"""Render CODE_WALKTHROUGH.md as a readable, syntax-highlighted HTML page."""

from __future__ import annotations

import html
import re
from pathlib import Path

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer, TextLexer


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "CODE_WALKTHROUGH.md"
OUTPUT = ROOT / "CODE_WALKTHROUGH.html"


def inline(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    return escaped


def slugify(text: str, counter: int) -> str:
    ascii_part = re.sub(r"[^a-zA-Z0-9_-]+", "-", text).strip("-").lower()
    return f"section-{counter}-{ascii_part or 'heading'}"


def render_markdown(source: str) -> tuple[str, list[tuple[int, str, str]]]:
    lines = source.splitlines()
    output: list[str] = []
    toc: list[tuple[int, str, str]] = []
    paragraph: list[str] = []
    heading_counter = 0
    i = 0

    def flush_paragraph() -> None:
        nonlocal paragraph
        if not paragraph:
            return
        text = " ".join(part.strip() for part in paragraph)
        css_class = "note" if text.startswith("**这段代码做什么：**") else "paragraph"
        output.append(f'<p class="{css_class}">{inline(text)}</p>')
        paragraph = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            i += 1
            continue

        if stripped.startswith("```"):
            flush_paragraph()
            language = stripped[3:].strip() or "text"
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            code = "\n".join(code_lines)
            if language == "python":
                rendered = highlight(
                    code,
                    PythonLexer(),
                    HtmlFormatter(
                        style="github-dark",
                        cssclass="highlight",
                        linenos="inline",
                        wrapcode=True,
                    ),
                )
            else:
                rendered = (
                    '<div class="highlight plain"><pre><code>'
                    + html.escape(code)
                    + "</code></pre></div>"
                )
            output.append(
                f'<div class="code-shell"><span class="lang">{html.escape(language)}</span>'
                f"{rendered}</div>"
            )
            continue

        if stripped.startswith("#"):
            flush_paragraph()
            level = len(stripped) - len(stripped.lstrip("#"))
            title = stripped[level:].strip()
            if level <= 3:
                heading_counter += 1
                anchor = slugify(title, heading_counter)
                toc.append((level, title, anchor))
                output.append(
                    f'<h{level} id="{anchor}">{inline(title)}</h{level}>'
                )
            else:
                output.append(f"<h{level}>{inline(title)}</h{level}>")
            i += 1
            continue

        if stripped.startswith("|"):
            flush_paragraph()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = lines[i].strip()
                if not re.match(r"^\|[\s:|-]+\|$", row):
                    rows.append([cell.strip() for cell in row.strip("|").split("|")])
                i += 1
            if rows:
                output.append('<div class="table-wrap"><table>')
                output.append("<thead><tr>")
                output.extend(f"<th>{inline(cell)}</th>" for cell in rows[0])
                output.append("</tr></thead><tbody>")
                for row in rows[1:]:
                    output.append("<tr>")
                    output.extend(f"<td>{inline(cell)}</td>" for cell in row)
                    output.append("</tr>")
                output.append("</tbody></table></div>")
            continue

        if re.match(r"^\d+\.\s+", stripped):
            flush_paragraph()
            output.append(f"<div class='numbered'>{inline(stripped)}</div>")
            i += 1
            continue

        if stripped.startswith("- "):
            flush_paragraph()
            output.append(f"<div class='bullet'>• {inline(stripped[2:])}</div>")
            i += 1
            continue

        paragraph.append(line)
        i += 1

    flush_paragraph()
    return "\n".join(output), toc


def build_html() -> None:
    body, toc = render_markdown(SOURCE.read_text(encoding="utf-8"))
    toc_html = []
    for level, title, anchor in toc:
        if level == 2:
            toc_html.append(f'<a class="toc-h2" href="#{anchor}">{html.escape(title)}</a>')
        elif level == 3:
            toc_html.append(f'<a class="toc-h3" href="#{anchor}">{html.escape(title)}</a>')
    token_css = HtmlFormatter(style="github-dark").get_style_defs(".highlight")
    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>mini-ddpm 源码逐段讲解</title>
<style>
:root {{
  --ink: #172033;
  --muted: #5b6577;
  --paper: #ffffff;
  --background: #eef2f7;
  --accent: #155e75;
  --accent-soft: #e0f2fe;
  --rule: #cbd5e1;
  --code-bg: #0d1117;
}}
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; }}
body {{
  margin: 0;
  color: var(--ink);
  background: var(--background);
  font-family: "Noto Sans SC", "Microsoft YaHei", sans-serif;
  line-height: 1.75;
}}
.layout {{ display: grid; grid-template-columns: 290px minmax(0, 1fr); min-height: 100vh; }}
nav {{
  position: sticky; top: 0; height: 100vh; overflow-y: auto;
  padding: 28px 22px; background: #142033; color: #dbeafe;
}}
nav h1 {{ margin: 0 0 8px; font-size: 20px; line-height: 1.35; }}
nav p {{ margin: 0 0 18px; color: #9fb3c8; font-size: 12px; }}
nav a {{ display: block; color: #dbeafe; text-decoration: none; border-radius: 5px; }}
nav a:hover {{ background: #24344d; color: #ffffff; }}
.toc-h2 {{ font-weight: 700; margin: 8px 0 2px; padding: 6px 8px; font-size: 13px; }}
.toc-h3 {{ margin: 1px 0 1px 12px; padding: 4px 8px; color: #b9c7d8 !important; font-size: 12px; }}
main {{ width: min(1120px, calc(100vw - 290px)); margin: 0 auto; padding: 42px 54px 80px; background: var(--paper); }}
main > h1 {{ margin-top: 0; padding-bottom: 16px; border-bottom: 3px solid var(--accent); font-size: 32px; line-height: 1.25; }}
h2 {{ margin-top: 46px; padding: 10px 14px; background: var(--accent-soft); border-left: 5px solid var(--accent); font-size: 23px; line-height: 1.35; }}
h3 {{ margin-top: 30px; padding-bottom: 6px; border-bottom: 1px solid var(--rule); font-size: 18px; }}
h4, h5 {{ margin-top: 24px; color: #1e3a5f; }}
p {{ margin: 12px 0; font-size: 15px; }}
p.note {{
  margin: 15px 0; padding: 12px 16px; border-left: 5px solid #d97706;
  background: #fff7e6; border-radius: 4px;
}}
.numbered {{ margin: 6px 0; padding-left: 8px; font-size: 15px; }}
.bullet {{ margin: 5px 0; padding-left: 12px; font-size: 15px; }}
code {{
  padding: 2px 5px; border-radius: 4px; color: #0f4c5c;
  background: #e8f3f4; font-family: "Cascadia Code", Consolas, monospace;
}}
.code-shell {{ position: relative; margin: 14px 0 22px; border: 1px solid #263244; border-radius: 8px; overflow: hidden; background: var(--code-bg); box-shadow: 0 8px 20px rgba(15,23,42,.10); }}
.lang {{ display: block; padding: 7px 14px; color: #9fb3c8; background: #182235; font-size: 11px; text-transform: uppercase; border-bottom: 1px solid #303b4f; }}
.highlight {{ margin: 0; background: var(--code-bg) !important; }}
.highlight pre {{ margin: 0; padding: 14px 16px; overflow-x: auto; font-family: "Cascadia Code", Consolas, monospace; font-size: 13px; line-height: 1.55; white-space: pre-wrap; overflow-wrap: normal; }}
.highlight code {{ padding: 0; background: transparent; font-family: inherit; }}
.highlight .lineno {{ color: #667085 !important; border-right: 1px solid #303b4f; padding-right: 10px; user-select: none; }}
.plain pre {{ color: #d6e2f0; }}
.table-wrap {{ overflow-x: auto; margin: 16px 0; }}
table {{ width: 100%; border-collapse: collapse; background: #ffffff; font-size: 14px; }}
th, td {{ padding: 8px 10px; border: 1px solid #b8c3cf; text-align: left; }}
th {{ background: #e5edf5; font-weight: 700; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 10px 18px; margin: 18px 0 26px; padding: 12px 16px; background: #f8fafc; border: 1px solid var(--rule); border-radius: 6px; font-size: 13px; }}
.read-note {{ margin: -8px 0 24px; padding: 9px 12px; color: #475569; background: #f8fafc; border-left: 4px solid #64748b; font-size: 13px; }}
.kw {{ color: #ff7b72; }} .str {{ color: #a5d6ff; }} .com {{ color: #8b949e; }}
.num {{ color: #79c0ff; }} .fn {{ color: #d2a8ff; }} .builtin {{ color: #ffa657; }}
.swatch {{ display: inline-block; width: 34px; padding: 1px 5px; border-radius: 4px; background: #0d1117; font-family: Consolas, monospace; }}
{token_css}
@media (max-width: 900px) {{
  .layout {{ display: block; }}
  nav {{ position: relative; height: auto; }}
  main {{ width: 100%; padding: 28px 22px 60px; }}
}}
@media print {{
  body {{ background: #fff; }}
  nav {{ display: none; }}
  main {{ width: 100%; padding: 0; }}
  .code-shell {{ break-inside: avoid-page; box-shadow: none; }}
}}
</style>
</head>
<body>
<div class="layout">
<nav>
  <h1>mini-ddpm 源码讲解</h1>
  <p>Python 语法着色版 · 按运行顺序阅读</p>
  {"".join(toc_html)}
</nav>
<main>
<div class="legend">
  <span><b>Python 代码颜色：</b></span>
  <span class="swatch kw">def</span> 关键字
  <span class="swatch str">"text"</span> 字符串
  <span class="swatch com"># comment</span> 注释
  <span class="swatch num">1000</span> 数字
  <span class="swatch fn">forward</span> 函数名
  <span class="swatch builtin">torch</span> 导入/内置对象
</div>
<div class="read-note">下方的 ASCII 流程图使用灰色文字；从第 3 节开始，真实 Python 代码块使用深色背景和上述语法颜色。</div>
{body}
</main>
</div>
</body>
</html>
"""
    OUTPUT.write_text(page, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    build_html()
