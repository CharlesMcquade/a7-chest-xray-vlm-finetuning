# Frozen Qwen Follow-up Evidence

This directory contains aggregate-only artifacts used to build the final A7 paper. It does not contain images, patient-level predictions, or local MIMIC-IV data.

The bundle records:

- the locked Qwen follow-up protocol and recipe;
- checkpoint and calibration selection;
- confirmation results for Qwen, MedGemma, and MedSigLIP;
- paired patient-block comparisons and confidence intervals;
- shuffled-image and blank-image controls; and
- aggregate training telemetry.

The report builder validates the headline values before producing the PDF and writes SHA-256 hashes for every consumed artifact. The paper auditor then checks the rendered PDF against the frozen comparison files.

The authoritative W&B tracking copy is run `6rvgi0ag` in project `ai-w380h-radiology-vlm`. W&B is a tracking and presentation layer; these frozen files and their hashes are the report's numerical record.
