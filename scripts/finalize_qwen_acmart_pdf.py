#!/usr/bin/env python3
"""Copy the compiled acmart PDF to its stable path with explicit metadata."""

from __future__ import annotations

import argparse
from pathlib import Path

from pypdf import PdfReader, PdfWriter


TITLE = "Comparing fine-tuning techniques for Chest X-Ray Classification models"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reader = PdfReader(str(args.input))
    writer = PdfWriter()
    writer.clone_document_from_reader(reader)
    metadata = dict(reader.metadata or {})
    metadata.update({"/Title": TITLE, "/Author": "Charles Inglis"})
    writer.add_metadata(metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        writer.write(handle)
    print(args.output)


if __name__ == "__main__":
    main()
