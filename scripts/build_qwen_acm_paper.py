#!/usr/bin/env python3
"""Build the final two-column ACM-style A7 paper from frozen aggregates."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from pathlib import Path
from typing import Iterable

from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    KeepTogether,
    LongTable,
    NextPageTemplate,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


INK = colors.HexColor("#17202A")
BLUE = colors.HexColor("#2364AA")
BLUE_LIGHT = colors.HexColor("#DDEAF7")
GOLD = colors.HexColor("#B7791F")
GOLD_LIGHT = colors.HexColor("#F7E8C6")
MUTED = colors.HexColor("#52606D")
LINE = colors.HexColor("#CBD2D9")
PALE = colors.HexColor("#F5F7FA")

EVIDENCE_FILES = {
    "qwen_compare": "qwen_followup_comparison.json",
    "specialist_compare": "followup_specialist_comparison.json",
    "qwen_new": "qwen_followup_results.json",
    "qwen_old": "qwen_prior_results.json",
    "medgemma": "medgemma_followup_results.json",
    "medsiglip": "medsiglip_followup_results.json",
    "lock": "qwen_followup_lock.json",
    "training": "qwen_training_summary.json",
    "recipe": "qwen_followup_recipe_selection.json",
    "checkpoint": "qwen_checkpoint_selection.json",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manuscript", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_evidence(root: Path) -> tuple[dict, dict]:
    evidence = {}
    hashes = {}
    for name, filename in EVIDENCE_FILES.items():
        path = root / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        evidence[name] = read_json(path)
        hashes[filename] = sha256(path)
    return evidence, hashes


def assert_close(actual: float, expected: float, label: str) -> None:
    if abs(actual - expected) > 1e-9:
        raise ValueError(f"Unexpected {label}: {actual} != {expected}")


def validate_evidence(e: dict) -> None:
    comparison = e["qwen_compare"]
    specialists = e["specialist_compare"]
    if comparison["examples"] != 5003 or comparison["patients"] != 1949:
        raise ValueError("Unexpected confirmation cohort")
    if not comparison["pre_registered_decision"]["passed"]:
        raise ValueError("Pre-registered Qwen criterion did not pass")
    assert_close(
        comparison["new_minus_old_point_difference"]["global"]["macro_auprc"],
        0.011261997092628206,
        "Qwen macro-AUPRC delta",
    )
    assert_close(
        specialists["models"]["medsiglip"]["macro_auprc"],
        0.31489055502506336,
        "MedSigLIP macro-AUPRC",
    )
    if not e["lock"]["confirmation_authorized"]:
        raise ValueError("Confirmation lock was not authorized")
    if e["checkpoint"]["selected_checkpoint"]["step"] != 780:
        raise ValueError("Unexpected selected checkpoint")


def build_styles() -> dict[str, ParagraphStyle]:
    sample = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "PaperTitle",
            parent=sample["Title"],
            fontName="Helvetica-Bold",
            fontSize=21,
            leading=23,
            textColor=INK,
            alignment=TA_CENTER,
            spaceAfter=3,
        ),
        "subtitle": ParagraphStyle(
            "PaperSubtitle",
            parent=sample["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=13,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceAfter=7,
        ),
        "author": ParagraphStyle(
            "Author",
            parent=sample["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=10.5,
            textColor=INK,
            alignment=TA_CENTER,
            spaceAfter=6,
        ),
        "abstract_title": ParagraphStyle(
            "AbstractTitle",
            parent=sample["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=10,
            textColor=INK,
            alignment=TA_LEFT,
            spaceBefore=2,
            spaceAfter=2,
        ),
        "abstract": ParagraphStyle(
            "Abstract",
            parent=sample["Normal"],
            fontName="Times-Roman",
            fontSize=8.25,
            leading=9.7,
            textColor=INK,
            alignment=TA_JUSTIFY,
            spaceAfter=3,
        ),
        "meta": ParagraphStyle(
            "Meta",
            parent=sample["Normal"],
            fontName="Helvetica",
            fontSize=7.2,
            leading=8.7,
            textColor=INK,
            alignment=TA_LEFT,
            spaceAfter=2,
        ),
        "h1": ParagraphStyle(
            "SectionHeading",
            parent=sample["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=9.5,
            leading=11,
            textColor=INK,
            spaceBefore=6,
            spaceAfter=2.5,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "SubsectionHeading",
            parent=sample["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=8.3,
            leading=9.8,
            textColor=INK,
            spaceBefore=4.5,
            spaceAfter=2,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=sample["BodyText"],
            fontName="Times-Roman",
            fontSize=8.45,
            leading=10.15,
            textColor=colors.black,
            alignment=TA_JUSTIFY,
            spaceAfter=3.2,
            splitLongWords=False,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=sample["Normal"],
            fontName="Helvetica",
            fontSize=6.25,
            leading=7.5,
            textColor=MUTED,
            alignment=TA_LEFT,
            spaceBefore=2,
            spaceAfter=4,
        ),
        "table": ParagraphStyle(
            "Table",
            parent=sample["Normal"],
            fontName="Helvetica",
            fontSize=5.9,
            leading=7.0,
            textColor=INK,
            alignment=TA_LEFT,
            splitLongWords=True,
        ),
        "table_header": ParagraphStyle(
            "TableHeader",
            parent=sample["Normal"],
            fontName="Helvetica-Bold",
            fontSize=5.9,
            leading=7.0,
            textColor=colors.white,
            alignment=TA_LEFT,
            splitLongWords=True,
        ),
        "reference": ParagraphStyle(
            "Reference",
            parent=sample["Normal"],
            fontName="Times-Roman",
            fontSize=7.35,
            leading=8.8,
            leftIndent=9,
            firstLineIndent=-9,
            textColor=colors.black,
            alignment=TA_LEFT,
            spaceAfter=2.5,
            splitLongWords=True,
        ),
    }


def inline_markup(text: str) -> str:
    escaped = html.escape(text, quote=False)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"\*(.+?)\*", r"<i>\1</i>", escaped)
    return escaped


def cell(text: str, styles: dict) -> Paragraph:
    return Paragraph(inline_markup(text), styles["table"])


def table_rows(raw: list[list[str]], styles: dict) -> list[list[Paragraph]]:
    rows = []
    for row_index, row in enumerate(raw):
        style = styles["table_header"] if row_index == 0 else styles["table"]
        rows.append([Paragraph(inline_markup(value), style) for value in row])
    return rows


def styled_table(
    rows: list[list[Paragraph]],
    widths: list[float],
    *,
    numeric_start: int = 1,
) -> Table:
    table = LongTable(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), INK),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.3, LINE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.2),
        ("TOPPADDING", (0, 0), (-1, -1), 2.3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.3),
    ]
    if numeric_start < len(rows[0]):
        commands.append(("ALIGN", (numeric_start, 1), (-1, -1), "RIGHT"))
    table.setStyle(TableStyle(commands))
    return table


def cohort_table(styles: dict) -> KeepTogether:
    raw = [
        ["Cohort", "Images", "Patients", "Role"],
        ["Training", "10,001", "3,885", "Weight updates"],
        ["Validation", "2,005", "801", "Recipe/checkpoint"],
        ["Calibration", "2,000", "805", "Thresholds only"],
        ["Confirmation", "5,003", "1,949", "One final look"],
    ]
    table = styled_table(
        table_rows(raw, styles),
        [55, 34, 35, 97],
        numeric_start=1,
    )
    caption = Paragraph(
        "<b>Table 1.</b> Follow-up cohorts. Whole-patient assignment produced "
        "zero patient overlap across roles.",
        styles["caption"],
    )
    return KeepTogether([caption, table, Spacer(1, 3)])


def model_table(styles: dict) -> KeepTogether:
    raw = [
        ["Strategy", "Adaptation", "Score"],
        [
            "Qwen3-VL-8B",
            "NF4 QLoRA; language, merger, last 4 vision blocks",
            "Normalized YES token probability",
        ],
        [
            "MedGemma 27B",
            "NF4 QLoRA; generator with frozen vision tower",
            "Normalized YES token probability",
        ],
        [
            "MedSigLIP 448",
            "Frozen encoder; 5 class-balanced linear probes",
            "Probe probability",
        ],
    ]
    table = styled_table(
        table_rows(raw, styles),
        [54, 91, 76],
        numeric_start=3,
    )
    caption = Paragraph(
        "<b>Table 2.</b> Compared model strategies. The models differ in size, "
        "pretraining, and intended use.",
        styles["caption"],
    )
    return KeepTogether([caption, table, Spacer(1, 3)])


def confirmation_table(e: dict, styles: dict) -> KeepTogether:
    models = [
        ("Follow-up Qwen", e["qwen_new"]),
        ("Adapted MedGemma", e["medgemma"]),
        ("MedSigLIP probe", e["medsiglip"]),
    ]
    raw = [["Model", "AUROC", "AUPRC", "F1", "Exact"]]
    for label, result in models:
        raw.append(
            [
                label,
                f"{result['macro_auroc']:.3f}",
                f"{result['macro_auprc']:.3f}",
                f"{result['macro_f1']:.3f}",
                f"{result['exact_set_match']:.3f}",
            ]
        )
    table = styled_table(
        table_rows(raw, styles),
        [77, 36, 38, 31, 34],
        numeric_start=1,
    )
    caption = Paragraph(
        "<b>Table 3.</b> Same-cohort confirmation metrics on 5,003 images from "
        "1,949 patients. AUROC and AUPRC are threshold-free; F1 and exact-set "
        "match use calibration-locked thresholds.",
        styles["caption"],
    )
    return KeepTogether([caption, table, Spacer(1, 3)])


def control_table(e: dict, styles: dict) -> KeepTogether:
    lock = e["lock"]
    validation = lock["validation_metrics"]
    calibration = lock["calibration_metrics"]
    qwen = e["qwen_new"]
    medgemma = e["medgemma"]
    medsiglip = e["medsiglip"]
    raw = [
        ["Condition/model", "AUPRC", "Brier", "ECE"],
        [
            "Qwen validation, real",
            f"{validation['real']['macro_auprc']:.3f}",
            f"{validation['real']['mean_brier']:.3f}",
            f"{validation['real']['mean_ece_10_bin']:.3f}",
        ],
        [
            "Qwen validation, shuffled",
            f"{validation['shuffled']['macro_auprc']:.3f}",
            f"{validation['shuffled']['mean_brier']:.3f}",
            f"{validation['shuffled']['mean_ece_10_bin']:.3f}",
        ],
        [
            "Qwen validation, blank",
            f"{validation['blank']['macro_auprc']:.3f}",
            f"{validation['blank']['mean_brier']:.3f}",
            f"{validation['blank']['mean_ece_10_bin']:.3f}",
        ],
        [
            "Qwen calibration",
            f"{calibration['macro_auprc']:.3f}",
            f"{calibration['mean_brier']:.3f}",
            f"{calibration['mean_ece_10_bin']:.3f}",
        ],
        [
            "Qwen confirmation",
            f"{qwen['macro_auprc']:.3f}",
            f"{qwen['mean_brier']:.3f}",
            f"{qwen['mean_ece_10_bin']:.3f}",
        ],
        [
            "MedGemma confirmation",
            f"{medgemma['macro_auprc']:.3f}",
            f"{medgemma['mean_brier']:.3f}",
            f"{medgemma['mean_ece_10_bin']:.3f}",
        ],
        [
            "MedSigLIP confirmation",
            f"{medsiglip['macro_auprc']:.3f}",
            f"{medsiglip['mean_brier']:.3f}",
            f"{medsiglip['mean_ece_10_bin']:.3f}",
        ],
    ]
    table = styled_table(
        table_rows(raw, styles),
        [100, 40, 38, 38],
        numeric_start=1,
    )
    caption = Paragraph(
        "<b>Table 4.</b> Visual controls and raw probability metrics. "
        "Cross-model Brier and ECE values are descriptive because the score "
        "generation mechanisms differ.",
        styles["caption"],
    )
    return KeepTogether([caption, table, Spacer(1, 3)])


def workflow_figure(styles: dict) -> KeepTogether:
    # Chart contract: show the locked experimental sequence, not performance.
    drawing = Drawing(221, 160)
    boxes = [
        ("1 DATA AUDIT", ["112,120 images", "five fixed findings"]),
        ("2 PATIENT SPLIT", ["train / validation", "calibration / confirm"]),
        ("3 PILOT RECIPES", ["four fixed candidates", "1,011-image subset"]),
        ("4 FULL TRAIN", ["10,001 images", "8 H100 GPUs"]),
        ("5 SELECT + TEST", ["checkpoint 780", "blank + shuffled"]),
        ("6 CALIBRATE + LOCK", ["thresholds + hashes", "confirmation unseen"]),
        ("7 CONFIRM ONCE", ["5,003 images", "1,949 patients"]),
        ("8 PAIRED BOOTSTRAP", ["1,000 patient blocks", "fixed success rule"]),
    ]
    box_w = 101
    box_h = 29
    x_positions = [2, 118]
    y_positions = [123, 84, 45, 6]
    for index, (title, lines) in enumerate(boxes):
        row = index // 2
        col = index % 2
        x = x_positions[col]
        y = y_positions[row]
        stroke = BLUE if index < 6 else GOLD
        fill = BLUE_LIGHT if index < 6 else GOLD_LIGHT
        drawing.add(
            Rect(
                x,
                y,
                box_w,
                box_h,
                rx=3,
                ry=3,
                fillColor=fill,
                strokeColor=stroke,
                strokeWidth=0.8,
            )
        )
        drawing.add(
            String(
                x + 5,
                y + 19,
                title,
                fontName="Helvetica-Bold",
                fontSize=6.2,
                fillColor=INK,
            )
        )
        drawing.add(
            String(
                x + 5,
                y + 10,
                lines[0],
                fontName="Helvetica",
                fontSize=5.7,
                fillColor=MUTED,
            )
        )
        drawing.add(
            String(
                x + 5,
                y + 3,
                lines[1],
                fontName="Helvetica",
                fontSize=5.7,
                fillColor=MUTED,
            )
        )
        if col == 0:
            drawing.add(Line(x + box_w + 2, y + 14.5, 115, y + 14.5, strokeColor=INK, strokeWidth=0.7))
            drawing.add(Polygon([112, y + 17, 116, y + 14.5, 112, y + 12], fillColor=INK, strokeColor=INK))
        elif row < 3:
            next_y = y_positions[row + 1] + box_h + 2
            drawing.add(Line(x + box_w / 2, y - 1, x + box_w / 2, next_y, strokeColor=INK, strokeWidth=0.7))
            drawing.add(Polygon([x + box_w / 2 - 2.5, next_y + 3, x + box_w / 2, next_y - 1, x + box_w / 2 + 2.5, next_y + 3], fillColor=INK, strokeColor=INK))
    caption = Paragraph(
        "<b>Figure 1.</b> Follow-up workflow. Model and threshold choices ended "
        "before the confirmation cohort was opened; confirmation could not "
        "change the recipe, checkpoint, prompt, or thresholds.",
        styles["caption"],
    )
    return KeepTogether([drawing, caption])


def paired_comparison_figure(e: dict, styles: dict) -> KeepTogether:
    # Chart contract: paired uncertainty is the comparison; zero is the benchmark.
    report = e["specialist_compare"]
    points = report["point_differences"]
    intervals = report["paired_patient_block_bootstrap_95_ci"]["pairs"]
    rows = [
        ("Prior Qwen", "qwen_followup_minus_qwen_prior", BLUE, True),
        ("MedGemma", "qwen_followup_minus_medgemma", GOLD, True),
        ("MedSigLIP", "qwen_followup_minus_medsiglip", GOLD, False),
    ]
    drawing = Drawing(221, 128)
    left, right = 69, 212
    bottom, top = 25, 116
    x_min, x_max = -0.22, 0.03

    def xmap(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * (right - left)

    for tick in (-0.20, -0.15, -0.10, -0.05, 0.0):
        x = xmap(tick)
        drawing.add(Line(x, bottom, x, top, strokeColor=LINE, strokeWidth=0.45))
        drawing.add(String(x, 12, f"{tick:+.2f}", fontName="Helvetica", fontSize=5.5, fillColor=MUTED, textAnchor="middle"))
    drawing.add(Line(xmap(0.0), bottom, xmap(0.0), top, strokeColor=INK, strokeWidth=1.0))
    y_values = [94, 66, 38]
    for (label, key, color, filled), y in zip(rows, y_values):
        point = points[key]["macro_auprc"]
        interval = intervals[key]["macro_auprc"]
        low = xmap(interval["lower_95"])
        high = xmap(interval["upper_95"])
        px = xmap(point)
        drawing.add(String(2, y - 2, label, fontName="Helvetica", fontSize=6.3, fillColor=INK))
        drawing.add(Line(low, y, high, y, strokeColor=color, strokeWidth=1.8))
        drawing.add(Line(low, y - 3, low, y + 3, strokeColor=color, strokeWidth=0.8))
        drawing.add(Line(high, y - 3, high, y + 3, strokeColor=color, strokeWidth=0.8))
        drawing.add(Circle(px, y, 3.1, fillColor=color if filled else colors.white, strokeColor=color, strokeWidth=1.1))
        drawing.add(String(px, y + 7, f"{point:+.3f}", fontName="Helvetica-Bold", fontSize=5.4, fillColor=INK, textAnchor="middle"))
    drawing.add(String((left + right) / 2, 2, "Follow-up Qwen minus comparator macro-AUPRC", fontName="Helvetica", fontSize=5.8, fillColor=MUTED, textAnchor="middle"))
    caption = Paragraph(
        "<b>Figure 2.</b> Paired macro-AUPRC differences with 95% patient-block "
        "bootstrap intervals on the 5,003-image confirmation cohort. Only the "
        "difference from prior Qwen is above zero.",
        styles["caption"],
    )
    return KeepTogether([drawing, caption])


def finding_delta_figure(e: dict, styles: dict) -> KeepTogether:
    # Chart contract: show heterogeneity and uncertainty by finding.
    report = e["qwen_compare"]
    points = report["new_minus_old_point_difference"]
    intervals = report["paired_patient_block_bootstrap_95_ci"]
    rows = [
        ("Macro", points["global"]["macro_auprc"], intervals["global"]["macro_auprc"]),
        ("Atelectasis", points["per_finding"]["atelectasis"]["auprc"], intervals["per_finding"]["atelectasis"]["auprc"]),
        ("Cardiomegaly", points["per_finding"]["cardiomegaly"]["auprc"], intervals["per_finding"]["cardiomegaly"]["auprc"]),
        ("Effusion", points["per_finding"]["effusion"]["auprc"], intervals["per_finding"]["effusion"]["auprc"]),
        ("Mass", points["per_finding"]["mass"]["auprc"], intervals["per_finding"]["mass"]["auprc"]),
        ("Pneumothorax", points["per_finding"]["pneumothorax"]["auprc"], intervals["per_finding"]["pneumothorax"]["auprc"]),
    ]
    drawing = Drawing(221, 182)
    left, right = 72, 213
    bottom, top = 24, 173
    x_min, x_max = -0.025, 0.065

    def xmap(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * (right - left)

    for tick in (-0.02, 0.0, 0.02, 0.04, 0.06):
        x = xmap(tick)
        drawing.add(Line(x, bottom, x, top, strokeColor=LINE, strokeWidth=0.45))
        drawing.add(String(x, 11, f"{tick:+.2f}", fontName="Helvetica", fontSize=5.5, fillColor=MUTED, textAnchor="middle"))
    drawing.add(Line(xmap(0.0), bottom, xmap(0.0), top, strokeColor=INK, strokeWidth=1.0))
    y_values = [153, 129, 105, 81, 57, 33]
    for (label, point, interval), y in zip(rows, y_values):
        low, high = interval["lower_95"], interval["upper_95"]
        if low > 0:
            color, fill = BLUE, BLUE
        elif high < 0:
            color, fill = GOLD, GOLD
        else:
            color, fill = MUTED, colors.white
        drawing.add(String(2, y - 2, label, fontName="Helvetica-Bold" if label == "Macro" else "Helvetica", fontSize=6.1, fillColor=INK))
        drawing.add(Line(xmap(low), y, xmap(high), y, strokeColor=color, strokeWidth=1.7))
        drawing.add(Line(xmap(low), y - 3, xmap(low), y + 3, strokeColor=color, strokeWidth=0.75))
        drawing.add(Line(xmap(high), y - 3, xmap(high), y + 3, strokeColor=color, strokeWidth=0.75))
        drawing.add(Circle(xmap(point), y, 3.0, fillColor=fill, strokeColor=color, strokeWidth=1.0))
        label_anchor = "start" if point < 0.045 else "end"
        offset = 5 if label_anchor == "start" else -5
        drawing.add(String(xmap(point) + offset, y + 5, f"{point:+.3f}", fontName="Helvetica-Bold" if label == "Macro" else "Helvetica", fontSize=5.2, fillColor=INK, textAnchor=label_anchor))
    drawing.add(String((left + right) / 2, 2, "Follow-up minus prior Qwen AUPRC", fontName="Helvetica", fontSize=5.8, fillColor=MUTED, textAnchor="middle"))
    caption = Paragraph(
        "<b>Figure 3.</b> Finding-level AUPRC changes with 95% patient-block "
        "bootstrap intervals. Filled blue points improved, the filled gold "
        "point declined, and open points crossed zero.",
        styles["caption"],
    )
    return KeepTogether([drawing, caption])


def split_paragraphs(lines: Iterable[str]) -> list[str]:
    paragraphs: list[str] = []
    current: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        current.append(stripped)
    if current:
        paragraphs.append(" ".join(current))
    return paragraphs


def parse_front_matter(text: str) -> tuple[str, str, list[str], str, str, str, int]:
    lines = text.splitlines()
    if not lines or not lines[0].startswith("# "):
        raise ValueError("Manuscript must start with a level-one title")
    title = lines[0][2:].strip()
    subtitle_index = next(i for i, line in enumerate(lines[1:], 1) if line.startswith("## "))
    subtitle = lines[subtitle_index][3:].strip()
    abstract_index = next(i for i, line in enumerate(lines) if line == "## ABSTRACT")
    author_lines = [line.strip().rstrip("  ") for line in lines[subtitle_index + 1 : abstract_index] if line.strip()]
    ccs_index = next(i for i, line in enumerate(lines) if line == "## CCS CONCEPTS")
    keyword_index = next(i for i, line in enumerate(lines) if line == "## KEYWORDS")
    intro_index = next(i for i, line in enumerate(lines) if line == "## 1 INTRODUCTION")
    abstract = " ".join(split_paragraphs(lines[abstract_index + 1 : ccs_index]))
    ccs = " ".join(split_paragraphs(lines[ccs_index + 1 : keyword_index]))
    keywords = " ".join(split_paragraphs(lines[keyword_index + 1 : intro_index]))
    return title, subtitle, author_lines, abstract, ccs, keywords, intro_index


def manuscript_flowables(text: str, e: dict, styles: dict) -> list:
    title, subtitle, author, abstract, ccs, keywords, intro_index = parse_front_matter(text)
    story: list = [
        Paragraph(inline_markup(title), styles["title"]),
        Paragraph(inline_markup(subtitle), styles["subtitle"]),
        Paragraph("<br/>".join(inline_markup(line) for line in author), styles["author"]),
        Paragraph("ABSTRACT", styles["abstract_title"]),
        Paragraph(inline_markup(abstract), styles["abstract"]),
        Paragraph(f"<b>CCS Concepts:</b> {inline_markup(ccs)}", styles["meta"]),
        Paragraph(f"<b>Keywords:</b> {inline_markup(keywords)}", styles["meta"]),
        NextPageTemplate("two"),
        FrameBreak(),
    ]

    placeholder_map = {
        "{{COHORT_TABLE}}": lambda: cohort_table(styles),
        "{{MODEL_TABLE}}": lambda: model_table(styles),
        "{{CONFIRMATION_TABLE}}": lambda: confirmation_table(e, styles),
        "{{CONTROL_TABLE}}": lambda: control_table(e, styles),
        "{{WORKFLOW_FIGURE}}": lambda: workflow_figure(styles),
        "{{PAIRED_COMPARISON_FIGURE}}": lambda: paired_comparison_figure(e, styles),
        "{{FINDING_DELTA_FIGURE}}": lambda: finding_delta_figure(e, styles),
    }

    lines = text.splitlines()[intro_index:]
    paragraph_buffer: list[str] = []
    in_references = False

    def flush() -> None:
        nonlocal paragraph_buffer
        if not paragraph_buffer:
            return
        paragraph = " ".join(line.strip() for line in paragraph_buffer)
        style = styles["reference"] if in_references else styles["body"]
        story.append(Paragraph(inline_markup(paragraph), style))
        paragraph_buffer = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        if stripped in placeholder_map:
            flush()
            story.append(placeholder_map[stripped]())
            continue
        if stripped.startswith("## "):
            flush()
            heading = stripped[3:].strip()
            in_references = heading == "REFERENCES"
            story.append(Paragraph(inline_markup(heading), styles["h1"]))
            continue
        if stripped.startswith("### "):
            flush()
            story.append(Paragraph(inline_markup(stripped[4:].strip()), styles["h2"]))
            continue
        paragraph_buffer.append(stripped)
    flush()
    if any("{{" in getattr(item, "text", "") for item in story if isinstance(item, Paragraph)):
        raise ValueError("Unresolved manuscript placeholder")
    return story


def draw_page(canvas, doc) -> None:
    canvas.saveState()
    page = canvas.getPageNumber()
    if page > 1:
        canvas.setFont("Helvetica", 6.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(0.55 * inch, 0.31 * inch, "AI W380H High-risk Project")
    canvas.setFont("Helvetica", 6.5)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(letter[0] - 0.55 * inch, 0.31 * inch, str(page))
    canvas.restoreState()


def build_document(output: Path, story: list) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(
        str(output),
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.52 * inch,
        bottomMargin=0.50 * inch,
        title="Fine-Tuning Helps, Specialization Wins",
        author="Charles Inglis",
        subject="AI W380H High-risk Project",
        allowSplitting=1,
    )
    page_width, page_height = letter
    usable_width = page_width - doc.leftMargin - doc.rightMargin
    gap = 0.20 * inch
    column_width = (usable_width - gap) / 2
    bottom = doc.bottomMargin
    body_top = 6.05 * inch
    body_height = body_top - bottom
    title_bottom = body_top + 0.10 * inch
    title_height = page_height - doc.topMargin - title_bottom
    first_frames = [
        Frame(
            doc.leftMargin,
            title_bottom,
            usable_width,
            title_height,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
            id="title",
        ),
        Frame(
            doc.leftMargin,
            bottom,
            column_width,
            body_height,
            leftPadding=0,
            rightPadding=4,
            topPadding=0,
            bottomPadding=0,
            id="first-left",
        ),
        Frame(
            doc.leftMargin + column_width + gap,
            bottom,
            column_width,
            body_height,
            leftPadding=4,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
            id="first-right",
        ),
    ]
    two_frames = [
        Frame(
            doc.leftMargin,
            doc.bottomMargin,
            column_width,
            page_height - doc.topMargin - doc.bottomMargin,
            leftPadding=0,
            rightPadding=4,
            topPadding=0,
            bottomPadding=0,
            id="left",
        ),
        Frame(
            doc.leftMargin + column_width + gap,
            doc.bottomMargin,
            column_width,
            page_height - doc.topMargin - doc.bottomMargin,
            leftPadding=4,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
            id="right",
        ),
    ]
    doc.addPageTemplates(
        [
            PageTemplate(id="first", frames=first_frames, onPage=draw_page),
            PageTemplate(id="two", frames=two_frames, onPage=draw_page),
        ]
    )
    doc.build(story)


def main() -> None:
    args = parse_args()
    manuscript = args.manuscript.read_text(encoding="utf-8")
    if any(ord(character) > 127 for character in manuscript):
        raise ValueError("Manuscript contains non-ASCII characters")
    evidence, hashes = load_evidence(args.evidence_dir)
    validate_evidence(evidence)
    styles = build_styles()
    story = manuscript_flowables(manuscript, evidence, styles)
    build_document(args.output, story)
    build_record = {
        "manuscript": str(args.manuscript),
        "manuscript_sha256": sha256(args.manuscript),
        "evidence_dir": str(args.evidence_dir),
        "evidence_sha256": hashes,
        "output": str(args.output),
        "output_sha256": sha256(args.output),
    }
    args.output.with_suffix(".build.json").write_text(
        json.dumps(build_record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(build_record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
