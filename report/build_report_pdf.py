"""Build report/report.pdf from report/report.md with ReportLab."""

from __future__ import annotations

import html
import re
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "report"
SOURCE_PATH = REPORT_DIR / "report.md"
OUTPUT_PATH = REPORT_DIR / "report.pdf"
FONT_REGULAR = Path(r"C:\Windows\Fonts\NotoSerifSC-VF.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\Dengb.ttf")


def register_fonts() -> None:
    pdfmetrics.registerFont(TTFont("ReportCJK", str(FONT_REGULAR)))
    pdfmetrics.registerFont(TTFont("ReportCJKBold", str(FONT_BOLD)))
    pdfmetrics.registerFontFamily(
        "ReportCJK",
        normal="ReportCJK",
        bold="ReportCJKBold",
    )


def latex_inline(source: str) -> str:
    source = html.unescape(source)
    text = html.escape(source)
    replacements = {
        r"\bar\alpha": "ᾱ",
        r"\bar\beta": "β̄",
        r"\tilde\beta": "β̃",
        r"\hat\epsilon": "ε̂",
        r"\hat x": "x̂",
        r"\alpha": "α",
        r"\beta": "β",
        r"\eta": "η",
        r"\epsilon": "ε",
        r"\hat": "",
        r"\theta": "θ",
        r"\mu": "μ",
        r"\sigma": "σ",
        r"\lambda": "λ",
        r"\prod": "∏",
        r"\sum": "∑",
        r"\min": "min",
        r"\max": "max",
        r"\mathcal L": "L",
        r"\mathcal N": "N",
        r"\mathbf I": "I",
        r"\mid": "|",
        r"\in": "∈",
        r"\cdot": "·",
        r"\sim": "~",
        r"\ldots": "…",
        r"\leftarrow": "←",
        r"\le": "≤",
        r"\ge": "≥",
        r"\quad": "　",
        r"\,": "",
        r"\left": "",
        r"\right": "",
        r"\|": "‖",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = re.sub(
        r"\\(?:mathrm|mathcal)\{([^{}]*)\}",
        r"\1",
        text,
    )
    text = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", text)
    for _ in range(3):
        text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", text)
    text = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", text)
    text = re.sub(r"\^\{([^{}]+)\}", r"<super>\1</super>", text)
    text = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", text)
    text = re.sub(r"\^([A-Za-z0-9])", r"<super>\1</super>", text)
    text = text.replace(r"\{", "").replace(r"\}", "")
    text = re.sub(r"\\[A-Za-z]+", "", text)
    return text


def math_font_fix(text: str) -> str:
    """Use glyph sequences available in the embedded CJK font."""
    return (
        text.replace("ᾱ", "ᾱ")
        .replace("x̂", "x_pred")
        .replace("ε̂", "ε_pred")
        .replace("β̃", "β_tilde")
    )


def display_formula(source: str) -> str:
    normalized = re.sub(r"\s+", "", source)
    if normalized.startswith(r"\beta_t="):
        return (
            "β<sub>t</sub> = β<sub>min</sub> + "
            "t/(T - 1) · (β<sub>max</sub> - β<sub>min</sub>),　"
            "β<sub>min</sub> = 10<super>-4</super>,　β<sub>max</sub> = 0.02"
        )
    if normalized.startswith("q(x_t"):
        return (
            "q(x<sub>t</sub> | x<sub>0</sub>) = "
            "N(√ᾱ<sub>t</sub>x<sub>0</sub>, (1 - ᾱ<sub>t</sub>)I)<br/>"
            "x<sub>t</sub> = √ᾱ<sub>t</sub>x<sub>0</sub> + "
            "√(1 - ᾱ<sub>t</sub>)ε"
        )
    if normalized.startswith(r"\hatx_0="):
        return (
            "x̂<sub>0</sub> = "
            "(x<sub>t</sub> - √(1 - ᾱ<sub>t</sub>)ε̂<sub>t</sub>) / √ᾱ<sub>t</sub>"
        )
    if normalized.startswith(r"\mathcalL_{\mathrm{MSE}}="):
        return (
            "L<sub>MSE</sub> = "
            "‖ε - ε<sub>θ</sub>(x<sub>t</sub>, t, y)‖<super>2</super>"
        )
    if normalized.startswith("e_y="):
        return (
            "e<sub>y</sub> = Embedding(y) ∈ R<super>B×64</super>，"
            "u<sub>y</sub> = W<sub>c</sub>e<sub>y</sub> + "
            "b<sub>c</sub> ∈ R<super>B×128</super>"
        )
    if normalized.startswith(r"h\leftarrow"):
        return (
            "h ← h + Linear<sub>C</sub>(SiLU(z))[:, :, None, None]"
        )
    if normalized.startswith(r"\mu_t="):
        return (
            "μ<sub>t</sub> = "
            "√ᾱ<sub>t-1</sub>β<sub>t</sub>/(1 - ᾱ<sub>t</sub>) · x̂<sub>0</sub> + "
            "√α<sub>t</sub>(1 - ᾱ<sub>t-1</sub>)/(1 - ᾱ<sub>t</sub>) · "
            "x<sub>t</sub><br/>"
            "β̃<sub>t</sub> = β<sub>t</sub>(1 - ᾱ<sub>t-1</sub>)"
            "/(1 - ᾱ<sub>t</sub>)"
        )
    if normalized.startswith(r"\beta_{s+1:t}="):
        return (
            "β<sub>s+1:t</sub> = 1 - ᾱ<sub>t</sub>/ᾱ<sub>s</sub><br/>"
            "μ<sub>s|t</sub> = "
            "√ᾱ<sub>s</sub>β<sub>s+1:t</sub>/(1 - ᾱ<sub>t</sub>) · "
            "x̂<sub>0</sub> + "
            "√(ᾱ<sub>t</sub>/ᾱ<sub>s</sub>)"
            "(1 - ᾱ<sub>s</sub>)/(1 - ᾱ<sub>t</sub>) · x<sub>t</sub><br/>"
            "β̃<sub>s|t</sub> = "
            "(1 - ᾱ<sub>s</sub>)β<sub>s+1:t</sub>/(1 - ᾱ<sub>t</sub>)"
        )
    if normalized.startswith(r"\sigma^2="):
        return (
            "σ<super>2</super> = "
            "η<super>2</super>(1 - ᾱ<sub>s</sub>)/(1 - ᾱ<sub>t</sub>) · "
            "(1 - ᾱ<sub>t</sub>/ᾱ<sub>s</sub>)<br/>"
            "x<sub>s</sub> = √ᾱ<sub>s</sub>x̂<sub>0</sub> + "
            "√(1 - ᾱ<sub>s</sub> - σ<super>2</super>)ε̂<sub>t</sub> + σz"
        )
    return latex_inline(source)


def inline_markup(source: str) -> str:
    text = html.escape(source)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(
        r"`([^`]+)`",
        r'<font name="ReportCJK" color="#34495e" size="7.8">\1</font>',
        text,
    )
    text = re.sub(r"\\\((.*?)\\\)", lambda match: latex_inline(match.group(1)), text)
    return math_font_fix(text)


def styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title",
            parent=base["Title"],
            fontName="ReportCJKBold",
            fontSize=20,
            leading=25,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#111111"),
            spaceAfter=3 * mm,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            parent=base["BodyText"],
            fontName="ReportCJK",
            fontSize=13.2,
            leading=17.5,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#1a1a1a"),
            spaceAfter=2.8 * mm,
        ),
        "date": ParagraphStyle(
            "Date",
            parent=base["BodyText"],
            fontName="ReportCJK",
            fontSize=10.2,
            leading=13,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#222222"),
            spaceAfter=4 * mm,
        ),
        "abstract_heading": ParagraphStyle(
            "AbstractHeading",
            parent=base["Heading2"],
            fontName="ReportCJKBold",
            fontSize=10.5,
            leading=13,
            alignment=TA_CENTER,
            textColor=colors.black,
            spaceBefore=1 * mm,
            spaceAfter=2 * mm,
            keepWithNext=True,
        ),
        "abstract": ParagraphStyle(
            "Abstract",
            parent=base["BodyText"],
            fontName="ReportCJK",
            fontSize=8.4,
            leading=11.8,
            alignment=TA_JUSTIFY,
            leftIndent=10 * mm,
            rightIndent=10 * mm,
            firstLineIndent=2 * 8.4,
            spaceAfter=1.2 * mm,
            wordWrap="CJK",
        ),
        "keywords": ParagraphStyle(
            "Keywords",
            parent=base["BodyText"],
            fontName="ReportCJK",
            fontSize=8.0,
            leading=10.8,
            alignment=TA_LEFT,
            leftIndent=10 * mm,
            rightIndent=10 * mm,
            spaceAfter=2 * mm,
            wordWrap="CJK",
        ),
        "meta": ParagraphStyle(
            "Meta",
            parent=base["BodyText"],
            fontName="ReportCJK",
            fontSize=8.5,
            leading=12,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#333333"),
            spaceAfter=3 * mm,
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="ReportCJKBold",
            fontSize=11.2,
            leading=13.8,
            textColor=colors.black,
            spaceBefore=1.8 * mm,
            spaceAfter=1.1 * mm,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "H3",
            parent=base["Heading3"],
            fontName="ReportCJKBold",
            fontSize=9.2,
            leading=11.6,
            textColor=colors.black,
            spaceBefore=1.2 * mm,
            spaceAfter=0.6 * mm,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="ReportCJK",
            fontSize=8.0,
            leading=10.9,
            alignment=TA_JUSTIFY,
            firstLineIndent=2 * 8.0,
            spaceAfter=1.0 * mm,
            wordWrap="CJK",
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["BodyText"],
            fontName="ReportCJK",
            fontSize=7.5,
            leading=9.7,
            leftIndent=5 * mm,
            bulletIndent=1.5 * mm,
            spaceAfter=0.8 * mm,
            wordWrap="CJK",
        ),
        "equation": ParagraphStyle(
            "Equation",
            parent=base["BodyText"],
            fontName="ReportCJK",
            fontSize=8.5,
            leading=12,
            alignment=TA_CENTER,
            textColor=colors.black,
            spaceBefore=1.3 * mm,
            spaceAfter=1.6 * mm,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=base["BodyText"],
            fontName="ReportCJK",
            fontSize=7.2,
            leading=9,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#444444"),
            spaceAfter=1.5 * mm,
        ),
    }


def fit_image(path: Path, max_width: float, max_height: float) -> Image:
    with PILImage.open(path) as source:
        width_px, height_px = source.size
    scale = min(max_width / width_px, max_height / height_px)
    return Image(
        str(path),
        width=width_px * scale,
        height=height_px * scale,
    )


def image_block(
    items: list[tuple[Path, str]],
    style: ParagraphStyle,
) -> list:
    if len(items) == 4:
        image_cells = [
            fit_image(path, 68 * mm, 36 * mm)
            for path, _ in items
        ]
        caption_cells = [
            Paragraph(inline_markup(caption), style)
            for _, caption in items
        ]
        table = Table(
            [
                image_cells[:2],
                caption_cells[:2],
                image_cells[2:],
                caption_cells[2:],
            ],
            colWidths=[83 * mm, 83 * mm],
        )
        table.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 1 * mm),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 1 * mm),
                    ("TOPPADDING", (0, 0), (-1, -1), 0.4 * mm),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 0.4 * mm),
                ]
            )
        )
        return [KeepTogether([table, Spacer(1, 0.8 * mm)])]

    if len(items) == 2:
        image_cells = [
            fit_image(path, 70 * mm, 46 * mm)
            for path, _ in items
        ]
        caption_cells = [
            Paragraph(inline_markup(caption), style)
            for _, caption in items
        ]
        table = Table(
            [image_cells, caption_cells],
            colWidths=[83 * mm, 83 * mm],
        )
        table.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 1 * mm),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 1 * mm),
                ]
            )
        )
        return [KeepTogether([table, Spacer(1, 0.8 * mm)])]

    output = []
    for path, caption in items:
        output.extend(
            [
                fit_image(path, 166 * mm, 55 * mm),
                Paragraph(inline_markup(caption), style),
            ]
        )
    return output


def make_table(
    rows: list[list[str]],
    style: ParagraphStyle,
) -> Table:
    parsed = [
        [Paragraph(inline_markup(cell.strip()), style) for cell in row]
        for row in rows
    ]
    column_count = max(len(row) for row in parsed)
    if column_count == 2:
        widths = [50 * mm, 116 * mm]
    else:
        widths = [166 * mm / column_count] * column_count
    table = Table(parsed, colWidths=widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "ReportCJK"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.3),
                ("LEADING", (0, 0), (-1, -1), 9.2),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#777777")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ]
        )
    )
    return table


class SmartPageBreak(PageBreak):
    """Start a new page unless automatic layout is already at the top."""

    def apply(self, doc) -> None:
        if not doc.frame._atTop:
            super().apply(doc)


def build_story(source_path: Path, style_map: dict[str, ParagraphStyle]) -> list:
    lines = source_path.read_text(encoding="utf-8").splitlines()
    story: list = []
    paragraph_lines: list[str] = []
    paragraph_style_name = "body"
    i = 0

    def flush_paragraph() -> None:
        nonlocal paragraph_lines
        if paragraph_lines:
            text = " ".join(line.strip() for line in paragraph_lines)
            story.append(
                Paragraph(
                    inline_markup(text),
                    style_map[paragraph_style_name],
                )
            )
            paragraph_lines = []

    while i < len(lines):
        raw = lines[i]
        line = raw.strip()
        if not line:
            flush_paragraph()
            i += 1
            continue
        if line.startswith("<div style="):
            flush_paragraph()
            story.append(SmartPageBreak())
            i += 1
            continue
        if line.startswith("# "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(line[2:]), style_map["title"]))
            i += 1
            continue
        if line.startswith("## "):
            flush_paragraph()
            heading = line[3:]
            if heading == "摘要":
                story.append(
                    Paragraph(
                        inline_markup(heading),
                        style_map["abstract_heading"],
                    )
                )
                paragraph_style_name = "abstract"
            else:
                story.append(Paragraph(inline_markup(heading), style_map["h2"]))
                paragraph_style_name = "body"
            i += 1
            continue
        if line.startswith("### "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(line[4:]), style_map["h3"]))
            i += 1
            continue
        if line == r"\[":
            flush_paragraph()
            formula_lines = []
            i += 1
            while i < len(lines) and lines[i].strip() != r"\]":
                formula_lines.append(lines[i].strip())
                i += 1
            story.append(
                Paragraph(
                    math_font_fix(display_formula(" ".join(formula_lines))),
                    style_map["equation"],
                )
            )
            i += 1
            continue
        image_match = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line)
        if image_match:
            flush_paragraph()
            items = []
            while i < len(lines):
                match = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", lines[i].strip())
                if not match:
                    break
                image_path = (source_path.parent / match.group(2)).resolve()
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
                items.append((image_path, match.group(1)))
                i += 1
                while i < len(lines) and not lines[i].strip():
                    i += 1
            story.extend(image_block(items, style_map["caption"]))
            continue
        if line.startswith("|"):
            flush_paragraph()
            table_rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = lines[i].strip()
                if not re.match(r"^\|[\s:|-]+\|$", row):
                    table_rows.append(
                        [cell.strip() for cell in row.strip("|").split("|")]
                    )
                i += 1
            story.append(make_table(table_rows, style_map["bullet"]))
            story.append(Spacer(1, 2 * mm))
            continue
        if line.startswith("- "):
            flush_paragraph()
            story.append(
                Paragraph(
                    "• " + inline_markup(line[2:]),
                    style_map["bullet"],
                )
            )
            i += 1
            continue
        bold_only = re.fullmatch(r"\*\*(.+?)\*\*", line)
        if bold_only and not paragraph_lines:
            text = bold_only.group(1)
            if text.startswith(("从零训练", "复现实验", "从项目内")):
                story.append(Paragraph(inline_markup(text), style_map["subtitle"]))
            elif re.match(r"\d{4} 年", text):
                story.append(Paragraph(inline_markup(text), style_map["date"]))
            elif text.startswith("关键词："):
                story.append(Paragraph(inline_markup(text), style_map["keywords"]))
            else:
                paragraph_lines.append(line)
            i += 1
            continue
        paragraph_lines.append(line)
        i += 1

    flush_paragraph()
    return story


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        page_count = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_footer(page_count)
            super().showPage()
        super().save()

    def _draw_footer(self, page_count: int) -> None:
        self.setFont("ReportCJK", 9)
        self.setFillColor(colors.HexColor("#6b7785"))
        if self._pageNumber == 1:
            self.drawCentredString(A4[0] / 2, 10 * mm, "1")
        else:
            self.setFont("ReportCJK", 7.5)
            self.drawString(
                21 * mm,
                A4[1] - 10 * mm,
                "mini-DDPM 条件生成实验报告",
            )
            self.drawRightString(
                A4[0] - 21 * mm,
                A4[1] - 10 * mm,
                str(self._pageNumber),
            )
            self.setStrokeColor(colors.HexColor("#b7b7b7"))
            self.setLineWidth(0.35)
            self.line(
                21 * mm,
                A4[1] - 13 * mm,
                A4[0] - 21 * mm,
                A4[1] - 13 * mm,
            )


def main() -> None:
    register_fonts()
    style_map = styles()
    document = SimpleDocTemplate(
        str(OUTPUT_PATH),
        pagesize=A4,
        rightMargin=21 * mm,
        leftMargin=21 * mm,
        topMargin=16 * mm,
        bottomMargin=12 * mm,
        title="小型类别条件 DDPM 在 MNIST 上的训练与 DDIM 评估",
        author="mini-ddpm project",
        subject="Class-conditional DDPM, DDIM evaluation, and independent classifier",
    )
    story = build_story(SOURCE_PATH, style_map)
    document.build(story, canvasmaker=NumberedCanvas)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
