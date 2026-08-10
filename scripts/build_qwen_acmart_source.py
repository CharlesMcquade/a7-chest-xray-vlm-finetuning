#!/usr/bin/env python3
"""Generate an actual ACM acmart LaTeX source from the frozen A7 manuscript."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


FRAGMENTS = {
    "{{COHORT_TABLE}}": r"""
\begin{table}[H]
  \caption{Patient-separated groups used in the Qwen follow-up.}
  \label{tab:cohorts}
  \centering
  \small
  \setlength{\tabcolsep}{3.5pt}
  \begin{tabular}{lrrl}
    \toprule
    Role & Images & Patients & Purpose \\
    \midrule
    Train & 10,001 & 3,885 & Fit adapters \\
    Validate & 2,005 & 801 & Select configuration/checkpoint \\
    Calibrate & 2,000 & 805 & Choose YES/NO cutoffs \\
    Confirm & 5,003 & 1,949 & One final evaluation \\
    \bottomrule
  \end{tabular}
\end{table}
""",
    "{{MODEL_TABLE}}": r"""
\begin{table*}[t]
  \caption{Three engineering strategies. Supervised data counts exclude each model's earlier pretraining.}
  \label{tab:models}
  \centering
  \small
  \begin{tabularx}{\textwidth}{l l l X X}
    \toprule
    Strategy & Model & Supervised data & Adaptation & Score used for each finding \\
    \midrule
    General VLM & Qwen3-VL-8B-Instruct & 10,001 train; 2,005 validate & 4-bit QLoRA; language, merger, and final four image blocks & Probability assigned to YES versus NO as the next word \\
    Medical VLM & MedGemma 27B IT & 2,000 train; 500 validate & Selected phase-one 4-bit QLoRA adapter; image component frozen & Probability assigned to YES versus NO as the next word \\
    Medical encoder & MedSigLIP 448 & 2,000 train; 500 validate & Frozen encoder with one small logistic classifier per finding & Probability from the classifier applied to image features \\
    \bottomrule
  \end{tabularx}
\end{table*}
""",
    "{{WORKFLOW_FIGURE}}": r"""
\begin{figure*}[t]
  \centering
  \begin{tikzpicture}[
    node distance=6mm and 5mm,
    box/.style={draw=black!35, rounded corners=2pt, fill=blue!5, align=center, minimum height=9mm, text width=22mm, font=\small},
    confirm/.style={box, fill=teal!9, draw=teal!55!black},
    arrow/.style={-{Latex[length=2mm]}, thick, draw=black!55}
  ]
    \node[box] (train) {Train\\10,001 images};
    \node[box, right=of train] (pilots) {Four bounded\\training pilots};
    \node[box, right=of pilots] (full) {Eight-GPU\\full training};
    \node[box, right=of full] (valid) {Validate\\checkpoint};
    \node[box, right=of valid] (cal) {Calibrate\\thresholds};
    \node[confirm, right=of cal] (lock) {Lock and score\\confirmation once};
    \draw[arrow] (train) -- (pilots);
    \draw[arrow] (pilots) -- (full);
    \draw[arrow] (full) -- (valid);
    \draw[arrow] (valid) -- (cal);
    \draw[arrow] (cal) -- (lock);
  \end{tikzpicture}
  \caption{The follow-up kept model selection inside development groups. The final confirmation cases remained unavailable until the model version, prompt, scoring code, case lists, file hashes, cutoffs, and metric rule were locked.}
  \label{fig:workflow}
\end{figure*}
""",
    "{{PAIRED_COMPARISON_FIGURE}}": r"""
\begin{figure}[t]
  \centering
  \begin{tikzpicture}[x=1cm,y=1cm,font=\footnotesize]
    \node[anchor=west,font=\bfseries] at (0,4.15) {A. Macro-AUPRC on the same cases};
    \foreach \x/\lab in {0/0,1.5/0.05,3.0/0.10,4.5/0.15} {
      \draw[black!20] (\x,2.45) -- (\x,3.85);
      \node[anchor=north] at (\x,2.38) {\lab};
    }
    \fill[blue!45] (0,3.35) rectangle (4.05,3.72);
    \fill[blue!80] (0,2.72) rectangle (4.39,3.09);
    \node[anchor=east] at (-0.10,3.54) {Prior};
    \node[anchor=east] at (-0.10,2.91) {Follow-up};
    \node[anchor=west] at (4.12,3.54) {0.1350};
    \node[anchor=west] at (4.46,2.91) {0.1463};
    \node[anchor=west,font=\bfseries] at (0,1.83) {B. Follow-up minus prior};
    \draw[black!35] (0,0.55) -- (4.5,0.55);
    \foreach \x/\lab in {0/0,2.25/0.01,4.5/0.02} {
      \draw[black!35] (\x,0.48) -- (\x,0.62);
      \node[anchor=north] at (\x,0.43) {\lab};
    }
    \draw[very thick,teal!70!black] (0.72,1.10) -- (4.16,1.10);
    \draw[very thick,teal!70!black] (0.72,0.93) -- (0.72,1.27);
    \draw[very thick,teal!70!black] (4.16,0.93) -- (4.16,1.27);
    \fill[teal!70!black] (2.54,1.10) circle (1.4pt);
    \node[anchor=west] at (4.28,1.10) {$\Delta$ 0.0113};
  \end{tikzpicture}
  \caption{Follow-up Qwen improved macro-AUPRC on the fresh confirmation set. Prior Qwen is the original language-only adapter rescored on the same 5,003 confirmation images. Panel B shows the 95\% confidence interval [0.0032, 0.0185], calculated by resampling whole patients.}
  \label{fig:qwen-paired}
\end{figure}
""",
    "{{FINDING_DELTA_FIGURE}}": r"""
\begin{figure}[H]
  \centering
  \begin{tikzpicture}[x=75cm,y=0.65cm,font=\small]
    \draw[black!20] (-0.02,0.3) -- (-0.02,5.7);
    \draw[black,thick] (0,0.3) -- (0,5.7);
    \draw[black!20] (0.02,0.3) -- (0.02,5.7);
    \draw[black!20] (0.04,0.3) -- (0.04,5.7);
    \draw[black!20] (0.06,0.3) -- (0.06,5.7);
    \foreach \name/\y/\lo/\point/\hi/\hue in {
      Atelectasis/5/0.005995/0.024953/0.045915/blue,
      Cardiomegaly/4/-0.019686/-0.005252/-0.000057/orange,
      Effusion/3/0.011179/0.035142/0.060873/blue,
      Mass/2/-0.007349/0.007518/0.022954/gray,
      Pneumothorax/1/-0.020343/-0.006051/0.002210/gray}
    {
      \node[anchor=east] at (-0.024,\y) {\name};
      \draw[very thick,\hue] (\lo,\y) -- (\hi,\y);
      \draw[very thick,\hue] (\lo,\y-0.12) -- (\lo,\y+0.12);
      \draw[very thick,\hue] (\hi,\y-0.12) -- (\hi,\y+0.12);
      \fill[\hue] (\point,\y) circle (1.6pt);
    }
    \node at (-0.02,0) {-0.02};
    \node at (0,0) {0};
    \node at (0.02,0) {0.02};
    \node at (0.04,0) {0.04};
    \node at (0.06,0) {0.06};
  \end{tikzpicture}
  \caption{Per-finding change in AUPRC for follow-up minus prior Qwen. Bars are 95\% confidence intervals calculated by resampling whole patients. Blue marks supported increases, orange marks a supported decrease, and gray marks uncertain changes; whether an interval crosses zero conveys the same meaning without color.}
  \label{fig:finding-deltas}
\end{figure}
""",
    "{{CONFIRMATION_TABLE}}": r"""
\begin{table}[H]
  \caption{Comparison on the same 5,003 confirmation images. Higher values are better. The no-skill AUPRC reference is the mean label prevalence.}
  \label{tab:confirmation}
  \centering
  \small
  \begin{tabular}{lrr}
    \toprule
    Model & Macro-AUROC & Macro-AUPRC \\
    \midrule
    Follow-up Qwen & 0.711 & 0.146 \\
    Adapted MedGemma & 0.828 & 0.236 \\
    MedSigLIP classifier & \textbf{0.864} & \textbf{0.315} \\
    No-skill reference & 0.500 & 0.0468 \\
    \bottomrule
  \end{tabular}
\end{table}
""",
    "{{CONTROL_TABLE}}": r"""
\begin{table}[H]
  \caption{Qwen image-dependence controls on validation.}
  \label{tab:controls}
  \centering
  \small
  \begin{tabular}{lrr}
    \toprule
    Input condition & Macro-AUROC & Macro-AUPRC \\
    \midrule
    Matched image & 0.754 & 0.170 \\
    Shuffled image & 0.495 & 0.0479 \\
    Blank image & 0.500 & 0.0458 \\
    \bottomrule
  \end{tabular}
\end{table}
""",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manuscript", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--output-tex", type=Path, required=True)
    return parser.parse_args()


def validate_evidence(root: Path) -> None:
    comparison = json.loads((root / "qwen_followup_comparison.json").read_text())
    specialists = json.loads((root / "followup_specialist_comparison.json").read_text())
    lock = json.loads((root / "qwen_followup_lock.json").read_text())
    assert comparison["examples"] == 5003
    assert comparison["patients"] == 1949
    assert comparison["pre_registered_decision"]["passed"] is True
    assert abs(comparison["new_minus_old_point_difference"]["global"]["macro_auprc"] - 0.011261997092628206) < 1e-12
    assert abs(specialists["models"]["medsiglip"]["macro_auprc"] - 0.31489055502506336) < 1e-12
    assert lock["confirmation_authorized"] is True


def latex_escape(text: str) -> str:
    text = re.sub(r'"([^"\n]+)"', r"``\1''", text)
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    escaped = "".join(replacements.get(ch, ch) for ch in text)
    escaped = escaped.replace("×", r"\(\times\)")
    escaped = escaped.replace("→", r"\(\rightarrow\)")
    escaped = escaped.replace("–", "--").replace("—", "---").replace("−", "-")
    escaped = re.sub(r"\[(10|[1-9])\]", lambda match: rf"\cite{{ref{match.group(1)}}}", escaped)
    return escaped


def section_title(text: str) -> str:
    return re.sub(r"^\d+(?:\.\d+)?\s+", "", text).strip()


def split_manuscript(text: str) -> tuple[str, str, str, list[str], list[str]]:
    lines = text.splitlines()
    title = lines[0].removeprefix("# ").strip()
    subtitle = next(
        line.removeprefix("## ").strip()
        for line in lines[1:]
        if line.startswith("## ") and line != "## ABSTRACT"
    )
    abstract_start = lines.index("## ABSTRACT") + 1
    body_start = next(i for i, line in enumerate(lines) if line.startswith("## 1 INTRODUCTION"))
    refs_start = lines.index("## REFERENCES")
    abstract = " ".join(line.strip() for line in lines[abstract_start:body_start] if line.strip())
    return title, subtitle, abstract, lines[body_start:refs_start], lines[refs_start + 1:]


def render_body(lines: list[str]) -> str:
    blocks: list[str] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            text = latex_escape(" ".join(paragraph))
            if text.startswith("The Brier score is the average squared difference"):
                text = "\\begin{samepage}\n" + text + "\n\\end{samepage}"
            blocks.append(text)
            paragraph.clear()

    for raw in lines:
        line = raw.strip()
        if not line:
            flush()
        elif line in FRAGMENTS:
            flush()
            blocks.append(FRAGMENTS[line].strip())
        elif line.startswith("### "):
            flush()
            blocks.append(rf"\subsection{{{latex_escape(section_title(line[4:]))}}}")
        elif line.startswith("## "):
            flush()
            blocks.append(rf"\section{{{latex_escape(section_title(line[3:]))}}}")
        else:
            paragraph.append(line)
    flush()
    return "\n\n".join(blocks)


def render_references(lines: list[str]) -> str:
    entries = []
    for line in lines:
        match = re.match(r"\[(\d+)\]\s+(.*)", line.strip())
        if match:
            entries.append(rf"\bibitem{{ref{match.group(1)}}} {latex_escape(match.group(2))}")
    return "\n\n".join(entries)


def build_document(title: str, subtitle: str, abstract: str, body: str, references: str) -> str:
    return rf"""\documentclass[sigconf,nonacm]{{acmart}}
\setcopyright{{none}}
\settopmatter{{printacmref=false,printfolios=true}}
\renewcommand\footnotetextcopyrightpermission[1]{{}}
\pagestyle{{plain}}

\usepackage{{booktabs}}
\usepackage{{tabularx}}
\usepackage{{tikz}}
\usepackage{{float}}
\usetikzlibrary{{arrows.meta,positioning}}

\title{{{latex_escape(title)}}}
\subtitle{{{latex_escape(subtitle)}}}
\author{{Charles Inglis}}
\affiliation{{
  \institution{{The University of Texas at Austin}}
  \city{{Austin}}
  \state{{Texas}}
  \country{{USA}}
}}
\acmConference[AI W380H]{{AI W380H High-Risk Project}}{{August 2026}}{{Austin, Texas}}

\begin{{abstract}}
{latex_escape(abstract)}
\end{{abstract}}

\begin{{document}}
\maketitle
\hypersetup{{pdfauthor={{Charles Inglis}},pdftitle={{{latex_escape(title)}}}}}

{body}

\interlinepenalty=10000
\begin{{thebibliography}}{{10}}
{references}
\end{{thebibliography}}
\end{{document}}
"""


def main() -> None:
    args = parse_args()
    validate_evidence(args.evidence_dir)
    title, subtitle, abstract, body_lines, ref_lines = split_manuscript(args.manuscript.read_text(encoding="utf-8"))
    document = build_document(
        title,
        subtitle,
        abstract,
        render_body(body_lines),
        render_references(ref_lines),
    )
    args.output_tex.parent.mkdir(parents=True, exist_ok=True)
    args.output_tex.write_text(document, encoding="utf-8")
    print(args.output_tex)


if __name__ == "__main__":
    main()
