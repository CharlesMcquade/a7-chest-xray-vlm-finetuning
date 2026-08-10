#!/usr/bin/env python3
"""Build a polished ACM-style course report from reviewed aggregate artifacts."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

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
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.graphics.shapes import Drawing, Line, Rect, String


FINDINGS = [
    "atelectasis",
    "cardiomegaly",
    "effusion",
    "mass",
    "pneumothorax",
]

INK = colors.HexColor("#081B33")
BLUE = colors.HexColor("#2364AA")
CYAN = colors.HexColor("#22B8CF")
AMBER = colors.HexColor("#F6AE2D")
RED = colors.HexColor("#D64550")
MUTED = colors.HexColor("#52647A")
PALE = colors.HexColor("#F3F7FB")
LINE = colors.HexColor("#D9E2EC")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-lock", type=Path, required=True)
    parser.add_argument("--checkpoint-selection", type=Path, required=True)
    parser.add_argument("--training-summary", type=Path, required=True)
    parser.add_argument("--medgemma-formal", type=Path, required=True)
    parser.add_argument("--medsiglip-formal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: float) -> str:
    return f"{value:.3f}"


def ci_text(result: dict, metric: str) -> str:
    interval = result["bootstrap_95_ci"][metric]
    return (
        f"{result[metric]:.3f} "
        f"[{interval['lower_95']:.3f}, {interval['upper_95']:.3f}]"
    )


def paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def section(title: str, body: list[str], styles: dict) -> list:
    flowables = [Paragraph(title, styles["h1"])]
    for item in body:
        flowables.append(Paragraph(item, styles["body"]))
    return flowables


def workflow_figure(width: float = 238, height: float = 120) -> Drawing:
    drawing = Drawing(width, height)
    box_width = 68
    box_height = 64
    gap = 16
    lefts = [0, box_width + gap, 2 * (box_width + gap)]
    fills = [BLUE, AMBER, CYAN]
    titles = ["DEVELOP", "LOCK", "TEST"]
    lines = [
        ["2,000 train", "500 validate", "checkpoint"],
        ["model", "prompt", "thresholds"],
        ["25,596 images", "2,797 patients", "one formal look"],
    ]
    for index, left in enumerate(lefts):
        drawing.add(
            Rect(
                left,
                30,
                box_width,
                box_height,
                rx=5,
                ry=5,
                fillColor=PALE,
                strokeColor=fills[index],
                strokeWidth=1.5,
            )
        )
        drawing.add(
            String(
                left + box_width / 2,
                78,
                titles[index],
                fontName="Helvetica-Bold",
                fontSize=8,
                fillColor=fills[index],
                textAnchor="middle",
            )
        )
        for line_index, label in enumerate(lines[index]):
            drawing.add(
                String(
                    left + box_width / 2,
                    63 - 12 * line_index,
                    label,
                    fontName="Helvetica",
                    fontSize=6.5,
                    fillColor=MUTED,
                    textAnchor="middle",
                )
            )
        if index < 2:
            x1 = left + box_width + 2
            x2 = lefts[index + 1] - 3
            drawing.add(
                Line(
                    x1,
                    62,
                    x2,
                    62,
                    strokeColor=INK,
                    strokeWidth=1,
                )
            )
            drawing.add(
                Line(
                    x2 - 4,
                    65,
                    x2,
                    62,
                    strokeColor=INK,
                    strokeWidth=1,
                )
            )
            drawing.add(
                Line(
                    x2 - 4,
                    59,
                    x2,
                    62,
                    strokeColor=INK,
                    strokeWidth=1,
                )
            )
    drawing.add(
        String(
            width / 2,
            8,
            "Figure 1. The test split was materialized only after the contract was frozen.",
            fontName="Helvetica-Oblique",
            fontSize=6.5,
            fillColor=MUTED,
            textAnchor="middle",
        )
    )
    return drawing


def grouped_metric_chart(
    medgemma: dict,
    medsiglip: dict,
    width: float = 238,
    height: float = 158,
) -> Drawing:
    drawing = Drawing(width, height)
    left = 28
    bottom = 34
    chart_width = width - 36
    chart_height = height - 58
    categories = [
        ("AUROC", medgemma["macro_auroc"], medsiglip["macro_auroc"]),
        ("AUPRC", medgemma["macro_auprc"], medsiglip["macro_auprc"]),
        ("F1", medgemma["macro_f1"], medsiglip["macro_f1"]),
    ]
    for tick in range(0, 6):
        value = tick * 0.2
        y = bottom + chart_height * value
        drawing.add(
            Line(
                left,
                y,
                left + chart_width,
                y,
                strokeColor=LINE,
                strokeWidth=0.5,
            )
        )
        drawing.add(
            String(
                left - 4,
                y - 2,
                f"{value:.1f}",
                fontName="Helvetica",
                fontSize=5.5,
                fillColor=MUTED,
                textAnchor="end",
            )
        )
    group_width = chart_width / len(categories)
    bar_width = 18
    for index, (label, first, second) in enumerate(categories):
        center = left + group_width * (index + 0.5)
        for offset, value, color in (
            (-bar_width, first, BLUE),
            (1, second, CYAN),
        ):
            height_value = chart_height * value
            drawing.add(
                Rect(
                    center + offset,
                    bottom,
                    bar_width - 2,
                    height_value,
                    fillColor=color,
                    strokeColor=color,
                )
            )
            drawing.add(
                String(
                    center + offset + (bar_width - 2) / 2,
                    bottom + height_value + 3,
                    f"{value:.2f}",
                    fontName="Helvetica-Bold",
                    fontSize=5.5,
                    fillColor=INK,
                    textAnchor="middle",
                )
            )
        drawing.add(
            String(
                center,
                bottom - 10,
                label,
                fontName="Helvetica",
                fontSize=6.5,
                fillColor=INK,
                textAnchor="middle",
            )
        )
    drawing.add(
        Rect(38, 14, 7, 7, fillColor=BLUE, strokeColor=BLUE)
    )
    drawing.add(
        String(
            49,
            15,
            "Adapted MedGemma",
            fontName="Helvetica",
            fontSize=6,
            fillColor=MUTED,
        )
    )
    drawing.add(
        Rect(132, 14, 7, 7, fillColor=CYAN, strokeColor=CYAN)
    )
    drawing.add(
        String(
            143,
            15,
            "Frozen MedSigLIP",
            fontName="Helvetica",
            fontSize=6,
            fillColor=MUTED,
        )
    )
    drawing.add(
        String(
            width / 2,
            1,
            "Figure 2. Official-test macro metrics.",
            fontName="Helvetica-Oblique",
            fontSize=6.5,
            fillColor=MUTED,
            textAnchor="middle",
        )
    )
    return drawing


def controls_chart(
    validation: dict,
    width: float = 238,
    height: float = 160,
) -> Drawing:
    drawing = Drawing(width, height)
    results = validation["validation_model_and_control_results"]
    items = [
        ("Adapted + real", results["adapted-real-standard"]["macro_auprc"], BLUE),
        (
            "Adapted + shuffled",
            results["adapted-shuffled-standard"]["macro_auprc"],
            AMBER,
        ),
        ("Adapted + blank", results["adapted-blank-standard"]["macro_auprc"], RED),
        (
            "MedGemma zero-shot",
            results["medgemma-zero-shot-real-standard"]["macro_auprc"],
            CYAN,
        ),
        (
            "Qwen3-VL zero-shot",
            results["qwen-zero-shot-real-standard"]["macro_auprc"],
            colors.HexColor("#9AA5B1"),
        ),
    ]
    left = 92
    bottom = 29
    bar_height = 15
    gap = 7
    chart_width = width - left - 13
    maximum = 0.55
    for index, (label, value, color) in enumerate(items):
        y = bottom + (len(items) - 1 - index) * (bar_height + gap)
        drawing.add(
            String(
                left - 5,
                y + 4,
                label,
                fontName="Helvetica",
                fontSize=6,
                fillColor=INK,
                textAnchor="end",
            )
        )
        drawing.add(
            Rect(
                left,
                y,
                chart_width * value / maximum,
                bar_height,
                fillColor=color,
                strokeColor=color,
            )
        )
        drawing.add(
            String(
                left + chart_width * value / maximum + 3,
                y + 4,
                f"{value:.3f}",
                fontName="Helvetica-Bold",
                fontSize=5.5,
                fillColor=INK,
            )
        )
    drawing.add(
        Line(
            left,
            bottom - 5,
            left + chart_width,
            bottom - 5,
            strokeColor=LINE,
            strokeWidth=0.6,
        )
    )
    drawing.add(
        String(
            width / 2,
            2,
            "Figure 3. Patient-disjoint validation macro-AUPRC.",
            fontName="Helvetica-Oblique",
            fontSize=6.5,
            fillColor=MUTED,
            textAnchor="middle",
        )
    )
    return drawing


def result_table(medgemma: dict, medsiglip: dict, styles: dict) -> LongTable:
    rows = [
        [
            Paragraph("<b>Model</b>", styles["table"]),
            Paragraph("<b>Finding</b>", styles["table"]),
            Paragraph("<b>AUROC</b>", styles["table"]),
            Paragraph("<b>AUPRC</b>", styles["table"]),
            Paragraph("<b>F1</b>", styles["table"]),
        ]
    ]
    for label, result in (
        ("MedGemma", medgemma),
        ("MedSigLIP", medsiglip),
    ):
        for finding in FINDINGS:
            metric = result["per_finding"][finding]
            rows.append(
                [
                    Paragraph(label, styles["table"]),
                    Paragraph(finding, styles["table"]),
                    Paragraph(fmt(metric["auroc"]), styles["table"]),
                    Paragraph(fmt(metric["auprc"]), styles["table"]),
                    Paragraph(fmt(metric["f1"]), styles["table"]),
                ]
            )
    table = LongTable(
        rows,
        colWidths=[47, 63, 39, 39, 33],
        repeatRows=1,
        hAlign="LEFT",
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), INK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, LINE),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def checkpoint_table(selection: dict, styles: dict) -> Table:
    rows = [
        [
            Paragraph("<b>Checkpoint</b>", styles["table"]),
            Paragraph("<b>AUPRC</b>", styles["table"]),
            Paragraph("<b>AUROC</b>", styles["table"]),
            Paragraph("<b>F1</b>", styles["table"]),
        ]
    ]
    for item in selection["comparison"]:
        name = "zero-shot" if item["step"] is None else f"step {item['step']}"
        if item["name"] == selection["selected_checkpoint"]["name"]:
            name += " *"
        rows.append(
            [
                Paragraph(name, styles["table"]),
                Paragraph(fmt(item["macro_auprc"]), styles["table"]),
                Paragraph(fmt(item["macro_auroc"]), styles["table"]),
                Paragraph(fmt(item["macro_f1_at_0_5"]), styles["table"]),
            ]
        )
    table = Table(rows, colWidths=[75, 48, 48, 48], hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), INK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, LINE),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def build_styles() -> dict:
    sample = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "PaperTitle",
            parent=sample["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=25,
            textColor=INK,
            alignment=TA_CENTER,
            spaceAfter=8,
        ),
        "author": ParagraphStyle(
            "Author",
            parent=sample["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=13,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceAfter=9,
        ),
        "abstract_title": ParagraphStyle(
            "AbstractTitle",
            parent=sample["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=11,
            textColor=INK,
            alignment=TA_LEFT,
            spaceBefore=4,
            spaceAfter=3,
        ),
        "abstract": ParagraphStyle(
            "Abstract",
            parent=sample["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=10.5,
            textColor=INK,
            alignment=TA_JUSTIFY,
            spaceAfter=5,
        ),
        "h1": ParagraphStyle(
            "SectionHeading",
            parent=sample["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=12,
            textColor=INK,
            spaceBefore=7,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "SubsectionHeading",
            parent=sample["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=9.2,
            leading=11,
            textColor=BLUE,
            spaceBefore=5,
            spaceAfter=2,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=sample["BodyText"],
            fontName="Times-Roman",
            fontSize=8.4,
            leading=10.2,
            textColor=colors.black,
            alignment=TA_JUSTIFY,
            spaceAfter=4,
            splitLongWords=False,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=sample["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=6.5,
            leading=8,
            textColor=MUTED,
            alignment=TA_LEFT,
            spaceAfter=4,
        ),
        "table": ParagraphStyle(
            "Table",
            parent=sample["Normal"],
            fontName="Helvetica",
            fontSize=6.2,
            leading=7.4,
            textColor=INK,
            alignment=TA_LEFT,
        ),
        "reference": ParagraphStyle(
            "Reference",
            parent=sample["Normal"],
            fontName="Times-Roman",
            fontSize=7.4,
            leading=9,
            leftIndent=10,
            firstLineIndent=-10,
            textColor=colors.black,
            alignment=TA_LEFT,
            spaceAfter=3,
        ),
    }


def draw_page(canvas, doc) -> None:
    canvas.saveState()
    page = canvas.getPageNumber()
    if page > 1:
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(
            0.55 * inch,
            0.32 * inch,
            "AI W380H High-risk Project",
        )
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(
        letter[0] - 0.55 * inch,
        0.32 * inch,
        str(page),
    )
    canvas.restoreState()


def main() -> None:
    args = parse_args()
    validation = read_json(args.validation_lock)
    selection = read_json(args.checkpoint_selection)
    training = read_json(args.training_summary)
    medgemma = read_json(args.medgemma_formal)
    medsiglip = read_json(args.medsiglip_formal)
    styles = build_styles()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(
        str(args.output),
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.52 * inch,
        title="Did the Medical VLM Actually Use the X-ray?",
        author="Charles Inglis",
        subject="AI W380H High-risk Project",
    )
    page_width, page_height = letter
    usable_width = page_width - doc.leftMargin - doc.rightMargin
    gap = 0.22 * inch
    column_width = (usable_width - gap) / 2
    bottom = doc.bottomMargin
    body_top = 6.08 * inch
    body_height = body_top - bottom
    title_bottom = body_top + 0.12 * inch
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

    medgemma_ci = ci_text(medgemma, "macro_auprc")
    medsiglip_ci = ci_text(medsiglip, "macro_auprc")
    winner = (
        "the frozen MedSigLIP linear probe"
        if medsiglip["macro_auprc"] > medgemma["macro_auprc"]
        else "the adapted MedGemma model"
    )
    delta = abs(medsiglip["macro_auprc"] - medgemma["macro_auprc"])
    real = validation["validation_model_and_control_results"][
        "adapted-real-standard"
    ]
    shuffled = validation["validation_model_and_control_results"][
        "adapted-shuffled-standard"
    ]
    blank = validation["validation_model_and_control_results"][
        "adapted-blank-standard"
    ]

    story = [
        Paragraph(
            "Did the Medical VLM Actually Use the X-ray?",
            styles["title"],
        ),
        Paragraph(
            "Medical pretraining, QLoRA adaptation, visual controls, and a "
            "locked NIH ChestX-ray14 evaluation",
            styles["author"],
        ),
        Paragraph(
            "Charles Inglis<br/>AI W380H - Artificial Intelligence in "
            "Healthcare<br/>July 30, 2026",
            styles["author"],
        ),
        Paragraph("ABSTRACT", styles["abstract_title"]),
        Paragraph(
            "A vision-language model can produce plausible medical text "
            "without meaningfully using its image input. This project asks a "
            "narrower and higher-risk question than ordinary chest X-ray "
            "classification: after parameter-efficient adaptation, does a "
            "medical VLM depend on the radiograph, and does its generative "
            "architecture outperform a frozen medical image encoder? We "
            "fine-tuned MedGemma 27B with 4-bit QLoRA on 2,000 public NIH "
            "ChestX-ray14 images for five findings. We selected checkpoint 100 "
            "using patient-disjoint development data, then froze the prompt, "
            "YES/NO scoring rule, and thresholds before materializing the "
            "official test manifest. Shuffled-image and blank-image controls "
            f"reduced validation macro-AUPRC from {real['macro_auprc']:.3f} "
            f"to {shuffled['macro_auprc']:.3f} and {blank['macro_auprc']:.3f}, "
            "showing that the adapted model used real image evidence. On "
            f"25,596 official-test images, MedGemma reached {medgemma_ci} "
            f"macro-AUPRC and the frozen MedSigLIP probe reached "
            f"{medsiglip_ci}. {winner.capitalize()} led by {delta:.3f}. The "
            "result supports medical representation learning, but label "
            "noise, calibration error, and single-dataset evaluation rule out "
            "a clinical claim.",
            styles["abstract"],
        ),
        Paragraph(
            "<b>Keywords:</b> chest radiography; vision-language models; "
            "parameter-efficient fine-tuning; negative controls; calibration",
            styles["abstract"],
        ),
        NextPageTemplate("two"),
        FrameBreak(),
    ]

    story.extend(
        section(
            "1 INTRODUCTION",
            [
                "Chest radiographs are common, information-dense clinical "
                "images, and abnormal findings often overlap. Automated "
                "recognition therefore appears to be a natural application for "
                "vision-language models (VLMs). The attraction of a VLM is not "
                "only classification: the same system can potentially accept "
                "natural-language questions, incorporate medical vocabulary, "
                "and generate explanations or reports. That flexibility also "
                "creates a failure mode. A generative model can answer from "
                "wording, label prevalence, or pretraining memory while giving "
                "the appearance of image understanding.",
                "The high-risk part of this project is the attempt to "
                "distinguish visual recognition from plausible language. We "
                "fine-tune a capable medical VLM on a small public sample and "
                "compare it with a simpler frozen medical image encoder. The "
                "experiment includes two negative visual controls. In the "
                "shuffled condition, each prompt is paired with the wrong "
                "radiograph; in the blank condition, the anatomical evidence "
                "is removed. These controls preserve the question and label "
                "distribution while breaking the valid image-label relation. "
                "A model that truly uses the image should retain performance "
                "only for correctly paired radiographs.",
                "The project makes three contributions. First, it records an "
                "end-to-end, reproducible QLoRA adaptation of MedGemma 27B on "
                "one H100. Second, it uses a locked development-to-test "
                "contract so that the official test split is evaluated once. "
                "Third, it compares the adapted generative VLM with a frozen "
                "MedSigLIP representation and class-balanced linear probes. "
                "The central conclusion is deliberately limited: both models "
                "learned useful image-dependent signals, but the stronger "
                "formal classifier did not require generative fine-tuning.",
            ],
            styles,
        )
    )
    story.extend(
        section(
            "2 RELATED WORK",
            [
                "Wang et al. introduced ChestX-ray8, later expanded to "
                "ChestX-ray14, as a hospital-scale weakly supervised chest "
                "radiography dataset [1]. The labels were mined from reports, "
                "which made large-scale training possible but also introduced "
                "systematic label noise. Later radiologist-adjudicated work "
                "showed that evaluation against expert review can differ from "
                "evaluation against mined labels [2]. We therefore treat the "
                "official labels as the experimental target, not as clinical "
                "ground truth.",
                "MedGemma combines medical text and image capabilities in a "
                "generative family intended for adaptation to downstream "
                "health tasks [3]. MedSigLIP is the associated medically "
                "pretrained image-text encoder [4]. Their relationship creates "
                "a useful comparison: the VLM can answer a question through "
                "language generation, whereas the frozen encoder exposes a "
                "compact visual representation for a conventional classifier. "
                "If the latter is stronger, additional generative capacity was "
                "not the limiting factor for this task.",
                "LoRA reduces adaptation cost by learning low-rank updates "
                "while keeping the base weights fixed [5]. QLoRA combines "
                "low-rank adapters with quantized base weights, allowing a "
                "large model to fit on a single accelerator. Our experiment "
                "uses this approach because the project question is about "
                "small-data adaptation, not full-model training.",
                "Recent chest X-ray representation-learning studies show that "
                "image-text pretraining can support strong zero-shot and "
                "linear-probe performance [6,7]. Those results motivate the "
                "MedSigLIP baseline. Our additional emphasis is negative "
                "control design: a high headline score is not sufficient if "
                "the same score survives invalid or absent images.",
            ],
            styles,
        )
    )
    story.extend(
        section(
            "3 DATA AND TASK",
            [
                "The experiment uses only the public NIH ChestX-ray14 release. "
                "All 112,120 images were downloaded to a dedicated 500 GiB "
                "persistent volume. No local MIMIC-IV file was opened or "
                "processed. Five findings were prespecified: atelectasis, "
                "cardiomegaly, effusion, mass, and pneumothorax. Each image was "
                "represented as a five-element multi-label target.",
                "Development data were drawn only from the official training "
                "partition. A class-aware sample of 2,000 images supported "
                "fine-tuning, and 500 patient-disjoint images supported "
                "validation, calibration, controls, and threshold selection. "
                "A separate 50-image class-enriched development set supported "
                "fast checkpoint selection. It is intentionally not reported "
                "as a formal performance estimate.",
                "The official NIH test manifest contains 25,596 images from "
                "2,797 patients. It was materialized only after the model, "
                "checkpoint, prompt, scoring rule, findings, and thresholds "
                "were frozen. Patient identifiers were used for bootstrap "
                "resampling so repeated images from one patient remain "
                "together.",
            ],
            styles,
        )
    )
    story.extend(
        section(
            "4 METHODS",
            [
                "<b>MedGemma adaptation.</b> The primary model was "
                "google/medgemma-27b-it at pinned revision "
                "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f. The model was "
                "loaded with 4-bit NF4 weights and BF16 compute. QLoRA adapters "
                "made 113,516,544 of 8,038,849,136 wrapper-visible parameters "
                "trainable. The vision encoder remained frozen. Training used "
                "a learning rate of 5e-5, batch size four, cosine scheduling, "
                "and 500 optimizer steps.",
                "<b>Continuous binary scoring.</b> For each finding, the model "
                "received the question: <i>Is [finding] present in this chest "
                "X-ray? Answer only YES or NO.</i> The score is the normalized "
                "next-token probability over the exact single-token answers "
                "YES and NO. This avoids unstable free-text parsing and "
                "produces a continuous probability-like value for AUROC, "
                "AUPRC, Brier score, and calibration analysis.",
                "<b>Checkpoint selection.</b> Checkpoints 100 through 500 were "
                "evaluated with free generation on the same development smoke "
                "set. The prespecified rule first required at least 95 percent "
                "strict JSON validity, then maximized macro-AUPRC, then "
                "macro-AUROC, then preferred the earlier checkpoint. "
                "Checkpoint 100 won. Later checkpoints retained valid output "
                "format but lost recognition performance.",
                "<b>Frozen MedSigLIP probe.</b> We extracted L2-normalized "
                "MedSigLIP-448 image embeddings without updating the encoder. "
                "One class-balanced logistic regression was fit per finding. "
                "A global regularization constant was selected from "
                "{0.01, 0.1, 1, 10} by validation macro-AUPRC, then "
                "macro-AUROC, with a smaller value used as the final tie-break. "
                "Per-finding F1 thresholds were also selected on validation "
                "only.",
            ],
            styles,
        )
    )
    story.append(KeepTogether([workflow_figure(), Spacer(1, 4)]))
    story.extend(
        section(
            "5 EVALUATION",
            [
                "AUROC measures ranking across positive and negative cases. "
                "AUPRC emphasizes positive-case retrieval and is more sensitive "
                "to the low and variable prevalence of the five findings. "
                "Macro metrics are unweighted means across findings. F1 is "
                "computed after applying the frozen per-finding thresholds. "
                "Exact set match requires all five binary decisions to be "
                "correct for one image.",
                "Probability quality was evaluated with mean Brier score and "
                "10-bin expected calibration error (ECE). These metrics matter "
                "because ranking can be strong even when absolute confidence "
                "is unreliable. Formal 95 percent confidence intervals use "
                "500 patient-block percentile bootstrap replicates.",
                "Three prompt variants tested robustness: the standard binary "
                "question, a clinically worded question, and a direct question. "
                "The formal gate required real-image performance to exceed "
                "both visual controls by at least 0.010 macro-AUPRC, mean "
                "thresholded prompt disagreement at or below 0.250, and a "
                "stable YES/NO probability mass.",
            ],
            styles,
        )
    )
    story.extend(
        section(
            "6 RESULTS",
            [
                "<b>Optimization telemetry.</b> Training processed 2,000 "
                f"effective examples in {training['train_result_metrics']['train_runtime']:.0f} "
                "seconds on one H100 80 GB GPU. Peak CUDA allocation was "
                f"{training['environment']['peak_cuda_allocated_gib']:.3f} GiB. "
                "The final aggregate training loss was "
                f"{training['train_result_metrics']['train_loss']:.3f}. "
                "Step-500 validation loss was 0.132 and teacher-forced answer-"
                "token accuracy was 0.943. These values record optimization "
                "behavior; they are not label accuracy.",
                "<b>Checkpoint behavior.</b> Checkpoint 100 achieved 0.345 "
                "development macro-AUPRC, 0.646 macro-AUROC, 0.428 macro-F1, "
                "and 0.300 exact set match. Checkpoints 200 through 500 "
                "regressed despite similar teacher-forced token accuracy. The "
                "divergence demonstrates why a language-model training metric "
                "cannot replace held-out recognition evaluation.",
            ],
            styles,
        )
    )
    story.append(checkpoint_table(selection, styles))
    story.append(Paragraph("* selected checkpoint", styles["caption"]))
    story.extend(
        section(
            "6.1 Visual controls",
            [
                f"Adapted MedGemma reached {real['macro_auprc']:.3f} "
                "validation macro-AUPRC with correctly paired images. "
                f"Shuffling reduced the value to {shuffled['macro_auprc']:.3f} "
                f"and blanking reduced it to {blank['macro_auprc']:.3f}. The "
                "real-minus-shuffled and real-minus-blank differences were "
                f"{validation['control_deltas']['shuffled']['macro_auprc']:.3f} "
                f"and {validation['control_deltas']['blank']['macro_auprc']:.3f}. "
                "Mean prompt-variant label disagreement was "
                f"{validation['prompt_robustness']['mean_binary_disagreement_rate']:.3f}. "
                "All formal gates passed.",
            ],
            styles,
        )
    )
    story.append(KeepTogether([controls_chart(validation), Spacer(1, 3)]))
    story.extend(
        section(
            "6.2 Official test",
            [
                "The adapted MedGemma model achieved macro-AUROC "
                f"{ci_text(medgemma, 'macro_auroc')}, macro-AUPRC "
                f"{ci_text(medgemma, 'macro_auprc')}, and macro-F1 "
                f"{medgemma['macro_f1']:.3f}. Its exact set match was "
                f"{medgemma['exact_set_match']:.3f}; mean Brier score was "
                f"{medgemma['mean_brier']:.3f}; mean ECE was "
                f"{medgemma['mean_ece_10_bin']:.3f}.",
                "The frozen MedSigLIP probe achieved macro-AUROC "
                f"{ci_text(medsiglip, 'macro_auroc')}, macro-AUPRC "
                f"{ci_text(medsiglip, 'macro_auprc')}, and macro-F1 "
                f"{medsiglip['macro_f1']:.3f}. Its exact set match was "
                f"{medsiglip['exact_set_match']:.3f}; mean Brier score was "
                f"{medsiglip['mean_brier']:.3f}; mean ECE was "
                f"{medsiglip['mean_ece_10_bin']:.3f}.",
                f"On the primary ranking metric, {winner} led by {delta:.3f} "
                "macro-AUPRC. This comparison is more informative than asking "
                "whether fine-tuning improved a single model: it tests whether "
                "generative adaptation added value beyond medically pretrained "
                "visual features.",
            ],
            styles,
        )
    )
    story.append(
        KeepTogether(
            [
                grouped_metric_chart(medgemma, medsiglip),
                Spacer(1, 3),
            ]
        )
    )
    story.append(result_table(medgemma, medsiglip, styles))
    story.append(
        Paragraph(
            "Table 1. Per-finding official-test metrics against report-mined NIH labels.",
            styles["caption"],
        )
    )
    story.extend(
        section(
            "7 DISCUSSION",
            [
                "The visual controls provide the clearest positive result. "
                "Performance collapsed when the image-label relation was "
                "broken, so the adapted MedGemma score cannot be explained by "
                "the question wording or marginal label frequencies alone. "
                "The prompt variants also preserved ranking reasonably well. "
                "These results justify saying that the model used image "
                "evidence. They do not justify saying that the model localized "
                "the abnormality or reasoned in a clinically faithful way.",
                "The model comparison is the most useful negative result. "
                "A frozen medical image encoder plus five simple linear "
                "classifiers matched or exceeded the much larger generative "
                "system on the primary formal metric. The likely implication "
                "is not that VLMs are unhelpful. It is that a five-finding "
                "recognition task depends more directly on the quality of "
                "medical visual representations than on additional language "
                "capacity. A larger fine-tuning budget on the language side "
                "would not automatically address that bottleneck.",
                "Calibration remained a weakness, especially for the adapted "
                "VLM. Several validation thresholds were near one, and Brier "
                "score and ECE showed that raw next-token probabilities should "
                "not be interpreted as clinical risk. Ranking and calibration "
                "must therefore remain separate in any follow-up.",
            ],
            styles,
        )
    )
    story.extend(
        section(
            "8 LIMITATIONS",
            [
                "ChestX-ray14 labels were mined from reports and contain "
                "missing and incorrect positives. Metrics measure agreement "
                "with those labels, not diagnostic accuracy. The project uses "
                "one public source and five abnormalities, so external "
                "validity across hospitals, scanners, and patient groups is "
                "unknown.",
                "The 2,000-image training sample was deliberately small and "
                "class-aware. It does not reflect the natural distribution, "
                "and the experiment does not estimate a learning curve. "
                "Validation-selected thresholds may not transfer to a "
                "different prevalence. MedGemma may also have encountered "
                "ChestX-ray14 during pretraining, which complicates a strict "
                "zero-shot interpretation.",
                "Visual controls demonstrate dependence on the image as a "
                "whole. They do not test spatial localization, causal "
                "reasoning, subgroup fairness, or prospective clinical use. "
                "No patient-care claim is made, and the system is not suitable "
                "for deployment.",
            ],
            styles,
        )
    )
    story.extend(
        section(
            "9 CONCLUSION AND NEXT STEPS",
            [
                "This project successfully turned a vague VLM fine-tuning idea "
                "into a falsifiable experiment. Adapted MedGemma used real "
                "radiographic evidence, but the formal comparison showed that "
                f"{winner} was the stronger classifier on the selected task. "
                "The negative result is useful: medical pretraining in the "
                "vision representation mattered more than generative scale.",
                "The next study should evaluate the overlapping findings on "
                "the radiologist-adjudicated NIH subset [2], fit calibration "
                "using validation data only, and compare 500 versus 2,000 "
                "training examples. If the frozen probe remains stronger, the "
                "next model intervention should adapt the vision projector or "
                "a limited part of the visual encoder instead of simply adding "
                "more language-side training steps.",
            ],
            styles,
        )
    )
    story.append(Paragraph("REFERENCES", styles["h1"]))
    references = [
        "[1] Xiaosong Wang et al. 2017. ChestX-ray8: Hospital-scale chest "
        "X-ray database and benchmarks on weakly-supervised classification "
        "and localization of common thorax diseases. CVPR. "
        "https://openaccess.thecvf.com/content_cvpr_2017/html/"
        "Wang_ChestX-ray8_Hospital-Scale_Chest_CVPR_2017_paper.html",
        "[2] Anna Majkowska et al. 2020. Chest Radiograph Interpretation with "
        "Deep Learning Models: Assessment with Radiologist-adjudicated "
        "Reference Standards and Population-adjusted Evaluation. Radiology. "
        "https://doi.org/10.1148/radiol.2019191293",
        "[3] George Sellergren et al. 2026. MedGemma technical report. "
        "https://arxiv.org/abs/2507.05201",
        "[4] Google Health AI Developer Foundations. 2025. MedSigLIP-448 "
        "model card. https://huggingface.co/google/medsiglip-448",
        "[5] Edward J. Hu et al. 2021. LoRA: Low-rank adaptation of large "
        "language models. https://arxiv.org/abs/2106.09685",
        "[6] Ekin Tiu et al. 2022. Expert-level detection of pathologies from "
        "unannotated chest X-ray images via self-supervised learning. Nature "
        "Biomedical Engineering. https://pmc.ncbi.nlm.nih.gov/articles/"
        "PMC9792370/",
        "[7] Yixiao Zhang et al. 2023. Knowledge-enhanced contrastive learning "
        "for medically relevant chest X-ray representations. Nature "
        "Communications. https://www.nature.com/articles/s41467-023-40260-7",
        "[8] Tim Dettmers et al. 2023. QLoRA: Efficient finetuning of "
        "quantized LLMs. https://arxiv.org/abs/2305.14314",
    ]
    for reference in references:
        story.append(Paragraph(reference, styles["reference"]))

    doc.build(story)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "formal_test_examples": medgemma["examples"],
                "formal_test_patients": medgemma["patients"],
                "winner": winner,
                "macro_auprc_delta": delta,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
