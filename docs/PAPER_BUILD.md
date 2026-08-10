# Paper Build and Evidence Audit

The committed PDF is the fixed submission artifact. Its numerical claims are checked against the frozen aggregate evidence under `results/qwen-followup-submission-v1/`.

## Audit the committed paper

```bash
python3 -m venv .venv-report
. .venv-report/bin/activate
python -m pip install -r runtime/requirements-report.txt

python scripts/audit_qwen_acm_paper.py \
  --manuscript paper/fine_tuning_helps_specialization_wins.md \
  --evidence-dir results/qwen-followup-submission-v1 \
  --pdf paper/fine_tuning_helps_specialization_wins.pdf \
  --output build/fine_tuning_helps_specialization_wins.audit.json
```

The auditor verifies the cohort counts, selected results, required sections, citations, page count, PDF metadata, claim language, and SHA-256 hashes of the manuscript, PDF, and evidence files.

## Rebuild the ACM-style source

The source generator validates the headline evidence before creating LaTeX:

```bash
mkdir -p build
python scripts/build_qwen_acmart_source.py \
  --manuscript paper/fine_tuning_helps_specialization_wins.md \
  --evidence-dir results/qwen-followup-submission-v1 \
  --output-tex build/fine_tuning_helps_specialization_wins.tex
```

Compile with a TeX Live environment that supplies `acmart`, TikZ, `booktabs`, `tabularx`, and their dependencies:

```bash
pdflatex -interaction=nonstopmode -halt-on-error \
  -output-directory build build/fine_tuning_helps_specialization_wins.tex
pdflatex -interaction=nonstopmode -halt-on-error \
  -output-directory build build/fine_tuning_helps_specialization_wins.tex
```

Finally, normalize the PDF title and author metadata, then run the audit against the rebuilt file:

```bash
python scripts/finalize_qwen_acmart_pdf.py \
  --input build/fine_tuning_helps_specialization_wins.pdf \
  --output build/fine_tuning_helps_specialization_wins.final.pdf

python scripts/audit_qwen_acm_paper.py \
  --manuscript paper/fine_tuning_helps_specialization_wins.md \
  --evidence-dir results/qwen-followup-submission-v1 \
  --pdf build/fine_tuning_helps_specialization_wins.final.pdf \
  --output build/fine_tuning_helps_specialization_wins.audit.json
```

The final PDF can differ byte-for-byte across TeX distributions while retaining identical content. Use the audit result and evidence hashes, not PDF byte identity alone, to judge a rebuild.
