#!/usr/bin/env python3
"""Redact account numbers (10 digits, or 8 digits as NNNN-NNNN) from PDFs.

Works on scanned PDFs (OCR finds the numbers, the pixels under them are
blanked in the page image) and on PDFs with a real text layer (the text is
removed too). Originals are never modified; results go to the output folder.

    python redact.py letter1.pdf letter2.pdf
    python redact.py scans/ -o clean/
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf

# Default target: 10 digits, or 4 digits - 4 digits (OCR spacing around the
# dash tolerated). Matching runs on text normalised by `_NORMALISE`, so OCR
# look-alikes (O->0, l->1, ...) are caught; over-redacting is the safe failure.
#
# The guards reject digit runs that are part of a larger number such as
# "1,234,567,890" or "12.3456789012" (digit next to a comma/period + digit),
# while still matching at the end of a sentence ("account 1234567890.").
_LEFT = r"(?<!\d)(?<!\d[.,])"
_RIGHT = r"(?!\d)(?![.,]\d)"
DEFAULT_PATTERN = r"(?:\d{10}|\d{4}\s?-\s?\d{4})"
_NORMALISE = str.maketrans(
    {
        "O": "0", "o": "0", "I": "1", "l": "1", "|": "1", "S": "5", "B": "8",
        "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",
        "\u2014": "-", "\u2212": "-",
    }
)

Word = tuple[str, pymupdf.Rect]


@dataclass(frozen=True)
class Target:
    pattern: re.Pattern[str]
    keep: int  # trailing digits of each match left visible


def build_target(accounts: list[str], keep: int) -> Target:
    """Target for the given account numbers, or the 10-digit / NNNN-NNNN default."""
    if not accounts:
        body, min_digits = DEFAULT_PATTERN, 8
    else:
        alts = []
        for acct in accounts:
            if not re.fullmatch(r"\d+(?:-\d+)*", acct):
                raise ValueError(f"account number must be digits with optional dashes: {acct!r}")
            alts.append(r"\s?-\s?".join(acct.split("-")))
        body = "(?:" + "|".join(alts) + ")"
        min_digits = min(len(a.replace("-", "")) for a in accounts)
    if not 0 <= keep < min_digits:
        raise ValueError(f"--leave-ending must be between 0 and {min_digits - 1}, got {keep}")
    return Target(re.compile(_LEFT + body + _RIGHT), keep)


def _x_fraction(text: str, i: int) -> float:
    """Estimated horizontal position of char boundary `i` in `text`, 0..1.
    Punctuation is narrower than a digit, so weight it less."""
    w = [0.55 if c in "-.,:;'" else 1.0 for c in text]
    return sum(w[:i]) / sum(w)


def find_matches(words: list[Word], pad: float, target: Target) -> list[pymupdf.Rect]:
    """Match the target over one line of words; return rects covering the
    hidden part of each match (everything but the last `target.keep` digits)."""
    if not words:
        return []
    line = ""
    spans = []  # (start, end) of each word within `line`
    for text, _ in words:
        if line:
            line += " "
        spans.append((len(line), len(line) + len(text)))
        line += text
    norm = line.translate(_NORMALISE)

    rects = []
    for m in target.pattern.finditer(norm):
        end = m.end()
        if target.keep:
            end = [i for i in range(m.start(), m.end()) if norm[i].isdigit()][-target.keep]
        for (text, r), (ws, we) in zip(words, spans):
            a, b = max(m.start(), ws), min(end, we)
            if a >= b:
                continue
            if r.height > r.width and (a > ws or b < we):
                # Vertical text: can't tell which end is the tail, so hide the
                # whole word rather than risk exposing the wrong digits.
                rects.append(pymupdf.Rect(r.x0 - pad, r.y0 - pad, r.x1 + pad, r.y1 + pad))
                continue
            # Partial word ("No:1234-5678"): take the estimated slice.
            x0 = r.x0 + r.width * _x_fraction(text, a - ws)
            x1 = r.x0 + r.width * _x_fraction(text, b - ws)
            # Character positions are estimated, so pad only half as much
            # where the cut falls inside the number, to keep the tail legible.
            pad_r = pad / 2 if b == end < m.end() else pad
            rects.append(pymupdf.Rect(x0 - pad, r.y0 - pad, x1 + pad_r, r.y1 + pad))
    return rects


def text_layer_rects(page: pymupdf.Page, pad: float, target: Target) -> list[pymupdf.Rect]:
    lines: dict[tuple[int, int], list[Word]] = {}
    for x0, y0, x1, y1, text, block, ln, _ in page.get_text("words"):
        lines.setdefault((block, ln), []).append((text, pymupdf.Rect(x0, y0, x1, y1)))
    return [r for words in lines.values() for r in find_matches(words, pad, target)]


def ocr_rects(page: pymupdf.Page, engine, dpi: int, pad: float, target: Target) -> tuple[list[pymupdf.Rect], int]:
    """OCR the rendered page. Returns (rects, number of words recognised)."""
    # Render with /Rotate cancelled so coordinates match the unrotated space
    # annotations use, and the scan's own text runs horizontally.
    rotation = page.rotation
    page.set_rotation(0)
    try:
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
        sx, sy = page.rect.width / pix.width, page.rect.height / pix.height
    finally:
        page.set_rotation(rotation)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    result = engine(img, return_word_box=True)
    if not result.word_results:
        return [], 0

    rects, n_words = [], 0
    for line_words in result.word_results:
        words: list[Word] = []
        for text, _score, quad in line_words:
            xs, ys = [p[0] for p in quad], [p[1] for p in quad]
            words.append((text, pymupdf.Rect(min(xs) * sx, min(ys) * sy, max(xs) * sx, max(ys) * sy)))
        n_words += len(words)
        rects += find_matches(words, pad, target)
    return rects, n_words


def page_rects(page, engine, dpi, pad, target) -> tuple[list[pymupdf.Rect], int]:
    rects = text_layer_rects(page, pad, target)
    ocr, n_words = ocr_rects(page, engine, dpi, pad, target)
    return rects + ocr, n_words


def redact_file(src: Path, dst: Path, engine, dpi: int, pad: float, target: Target, verify: bool) -> bool:
    """Returns True if clean (verification passed or skipped)."""
    doc = pymupdf.open(src)
    if doc.needs_pass:
        print(f"{src.name}: SKIPPED, password protected", file=sys.stderr)
        return False

    total = 0
    for page in doc:
        rects, n_words = page_rects(page, engine, dpi, pad, target)
        for r in rects:
            page.add_redact_annot(r, fill=(0, 0, 0))
        if rects:
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_PIXELS)
        total += len(rects)
        note = ""
        if n_words == 0 and not page.get_text().strip():
            note = "  (no text recognised, check this page by eye)"
        print(f"{src.name} p{page.number + 1}: {len(rects)} redaction(s){note}")

    doc.set_metadata({})
    doc.del_xml_metadata()
    dst.parent.mkdir(parents=True, exist_ok=True)
    doc.save(dst, garbage=4, deflate=True, clean=True)
    doc.close()

    ok = True
    if verify:
        out = pymupdf.open(dst)
        for page in out:
            leftovers, _ = page_rects(page, engine, dpi, pad, target)
            if leftovers:
                ok = False
                print(f"{dst.name} p{page.number + 1}: VERIFY FAILED, a number is still readable", file=sys.stderr)
        out.close()
    print(f"{src.name}: {total} redaction(s) -> {dst}" + ("" if ok else "  ** NOT CLEAN **"))
    return ok


def collect(inputs: list[Path]) -> list[Path]:
    files = []
    for p in inputs:
        files += sorted(p.rglob("*.pdf")) if p.is_dir() else [p]
    return files


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="PDF files and/or folders of PDFs")
    ap.add_argument(
        "-a", "--account", action="append", default=[], metavar="NUMBER",
        help="account number to redact; repeat for several (-a 1234567890 -a 1234-5678). "
             "Without it, any 10-digit or NNNN-NNNN number is redacted",
    )
    ap.add_argument(
        "--leave-ending", type=int, default=0, metavar="COUNT",
        help="leave the last COUNT digits of each number visible (default 0: hide all)",
    )
    ap.add_argument("-o", "--out", type=Path, default=Path("redacted"), help="output folder (default: ./redacted)")
    ap.add_argument("--dpi", type=int, default=300, help="OCR render resolution (default 300)")
    ap.add_argument("--pad", type=float, default=2.0, help="extra margin around each match, in points (default 2)")
    ap.add_argument("--no-verify", action="store_true", help="skip the re-OCR check of the output")
    args = ap.parse_args()

    try:
        target = build_target(args.account, args.leave_ending)
    except ValueError as e:
        ap.error(str(e))

    files = collect(args.inputs)
    if not files:
        ap.error("no PDF files found")
    out_dir = args.out.resolve()
    for f in files:
        if f.resolve().parent == out_dir:
            ap.error(f"output folder {out_dir} contains input {f.name}; pick a different -o")

    logging.disable(logging.INFO)  # rapidocr is chatty
    from rapidocr import RapidOCR

    engine = RapidOCR(params={"Global.max_side_len": 5000, "Global.log_level": "warning"})

    clean = True
    for f in files:
        clean &= redact_file(f, out_dir / f.name, engine, args.dpi, args.pad, target, not args.no_verify)
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main())
