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
from dataclasses import dataclass, field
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

# OCR word: (text, (x0, y0, x1, y1) in pixels)
Word = tuple[str, tuple[float, float, float, float]]


@dataclass(frozen=True)
class Target:
    pattern: re.Pattern[str]
    keep: int  # trailing digits of each match left visible


@dataclass
class PageScan:
    rects: list[pymupdf.Rect] = field(default_factory=list)
    n_words: int = 0  # words recognised by OCR
    estimated: int = 0  # kept-tail cuts positioned by estimate, not measured
    rtl: bool | None = None  # True: upside-down text; None: no evidence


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


def match_ranges(text: str, target: Target):
    """Yield (start, hide_end, match_end) character offsets for each match.
    text[start:hide_end] is to be hidden; text[hide_end:match_end] stays."""
    norm = text.translate(_NORMALISE)
    for m in target.pattern.finditer(norm):
        end = m.end()
        if target.keep:
            end = [i for i in range(m.start(), m.end()) if norm[i].isdigit()][-target.keep]
        yield m.start(), end, m.end()


# ---------------------------------------------------------------- text layer

def text_layer_rects(page: pymupdf.Page, pad: float, target: Target) -> list[pymupdf.Rect]:
    """Rects from the PDF's own text, using exact per-character boxes."""
    rects = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            chars = [ch for span in line["spans"] for ch in span["chars"]]
            text = "".join(ch["c"] if len(ch["c"]) == 1 else "?" for ch in chars)
            for start, end, match_end in match_ranges(text, target):
                r = pymupdf.Rect(chars[start]["bbox"])
                for ch in chars[start:end]:
                    r |= pymupdf.Rect(ch["bbox"])
                # Pad every side except the one facing the visible tail.
                left = right = top = bottom = pad
                if end < match_end:
                    v, eps = pymupdf.Rect(chars[end]["bbox"]), 0.5
                    if v.x0 >= r.x1 - eps:
                        right = 0
                    if v.x1 <= r.x0 + eps:
                        left = 0
                    if v.y0 >= r.y1 - eps:
                        bottom = 0
                    if v.y1 <= r.y0 + eps:
                        top = 0
                rects.append(pymupdf.Rect(r.x0 - left, r.y0 - top, r.x1 + right, r.y1 + bottom))
    return rects


# ------------------------------------------------------------------------ OCR

def _x_fraction(text: str, i: int) -> float:
    """Estimated horizontal position of char boundary `i` in `text`, 0..1.
    Punctuation is narrower than a digit, so weight it less."""
    w = [0.55 if c in "-.,:;'" else 1.0 for c in text]
    return sum(w[:i]) / sum(w)


def _glyph_segments(gray: np.ndarray, box: tuple[float, float, float, float]) -> list[tuple[int, int]]:
    """Pixel column runs [start, end) containing ink inside `box`: one per glyph."""
    h, w = gray.shape
    x0, y0 = max(int(box[0]), 0), max(int(box[1]), 0)
    x1, y1 = min(int(round(box[2])), w), min(int(round(box[3])), h)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return []
    lo, hi = np.percentile(crop, (2, 98))
    if hi - lo < 40:  # no contrast: not reliable
        return []
    ink = ((crop < (lo + hi) / 2).sum(axis=0) >= 2).astype(np.int8)
    edges = np.diff(np.concatenate(([0], ink, [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [(x0 + int(s), x0 + int(e)) for s, e in zip(starts, ends) if e - s >= 2]


def _refine_gap(gray: np.ndarray, x: float, box: tuple[float, float, float, float], n: int) -> float:
    """Move `x` to the emptiest pixel column nearby (the gap between two glyphs)."""
    h, w = gray.shape
    x0, y0 = max(int(box[0]), 0), max(int(box[1]), 0)
    x1, y1 = min(int(round(box[2])), w), min(int(round(box[3])), h)
    reach = max(int((x1 - x0) / n * 0.35), 1)
    a, b = max(int(x) - reach, x0), min(int(x) + reach + 1, x1)
    if a >= b or y1 <= y0:
        return x
    lo, hi = np.percentile(gray[y0:y1, x0:x1], (2, 98))
    ink = (gray[y0:y1, a:b] < (lo + hi) / 2).sum(axis=0)
    best = np.flatnonzero(ink == ink.min())  # ties: take the one nearest `x`
    return a + float(best[np.argmin(np.abs(a + best - x))]) + 0.5


def _gaps_by_reocr(
    engine, img: np.ndarray, gray: np.ndarray, text: str, box: tuple[float, float, float, float], rtl: bool
) -> list[float] | None:
    """Second OCR pass over just this word's crop, asking for a box per
    character. Returns the n-1 gap positions between glyphs, left to right, or
    None if the second pass doesn't read the same text."""
    h, w = gray.shape
    x0, y0 = max(int(box[0]), 0), max(int(box[1]), 0)
    x1, y1 = min(int(round(box[2])), w), min(int(round(box[3])), h)
    if x1 <= x0 or y1 <= y0:
        return None
    margin = 24
    crop = np.pad(img[y0:y1, x0:x1], ((margin, margin), (margin, margin), (0, 0)), constant_values=255)
    result = engine(crop, return_word_box=True, return_single_char_box=True)
    if not result.txts:
        return None
    chars = [c for line in result.word_results for c in line]
    spans = sorted((min(p[0] for p in q) - margin + x0, max(p[0] for p in q) - margin + x0, t) for t, _s, q in chars)
    seen = "".join(t for _, _, t in spans)
    if rtl:
        seen = seen[::-1]
    if len(spans) != len(text) or seen.translate(_NORMALISE) != text.translate(_NORMALISE):
        return None
    return [_refine_gap(gray, (spans[k - 1][1] + spans[k][0]) / 2, box, len(text)) for k in range(1, len(text))]


def find_matches(
    words: list[Word], pad: float, target: Target, rtl: bool, engine, img: np.ndarray, gray: np.ndarray
) -> tuple[list[tuple[float, float, float, float]], int]:
    """Match the target over one OCR line (pixel coordinates; `pad` in pixels).

    Returns (rects, estimated): rects cover everything but the last
    `target.keep` digits of each match. Where the cut falls inside a word its
    position is found from the gaps between glyphs: measured from the ink in
    the image, or failing that from a second OCR pass over the word's crop
    that boxes each character. If neither agrees with the text, the position
    is estimated (counted in `estimated`). `rtl` means the line is
    upside-down: reading order runs right to left.
    """
    line = ""
    spans = []  # (start, end) of each word within `line`
    for text, _ in words:
        if line:
            line += " "
        spans.append((len(line), len(line) + len(text)))
        line += text

    rects, estimated = [], 0
    for start, end, match_end in match_ranges(line, target):
        cut = end < match_end
        for (text, (x0, y0, x1, y1)), (ws, we) in zip(words, spans):
            a, b = max(start, ws), min(end, we)
            if a >= b:
                continue
            n, width = len(text), x1 - x0
            if (a > ws or b < we) and y1 - y0 > width:
                # Vertical text: can't tell which end is the tail, so hide the
                # whole word rather than risk exposing the wrong digits.
                rects.append((x0 - pad, y0 - pad, x1 + pad, y1 + pad))
                continue

            gaps: list[float] | None | bool = False  # left-to-right gap positions, found lazily

            def boundary(i: int) -> tuple[float, float]:
                """(x position of the gap before char `i` in reading order, pad there)."""
                nonlocal gaps, estimated
                if i == 0:
                    return (x1 if rtl else x0), pad
                if i == n:
                    return (x0 if rtl else x1), pad
                if gaps is False:
                    box = (x0, y0, x1, y1)
                    segs = _glyph_segments(gray, box)
                    if len(segs) == n:
                        gaps = [(segs[k - 1][1] + segs[k][0]) / 2 for k in range(1, n)]
                    else:
                        gaps = _gaps_by_reocr(engine, img, gray, text, box, rtl)
                if gaps:
                    k = n - i if rtl else i  # gap between visual glyphs k-1 and k
                    return gaps[k - 1], 0.0
                if cut and i == b - ws:
                    estimated += 1
                f = _x_fraction(text, i)
                return (x1 - width * f if rtl else x0 + width * f), pad / 2

            xa, pa = boundary(a - ws)
            xb, pb = boundary(b - ws)
            if cut and b == end and b - ws == n:
                pb = 0.0  # cut at a word edge: never pad into the visible next word
            if rtl:
                left, right = xb - pb, xa + pa
            else:
                left, right = xa - pa, xb + pb
            rects.append((left, y0 - pad, right, y1 + pad))
    return rects, estimated


def ocr_scan(page: pymupdf.Page, engine, dpi: int, pad: float, target: Target, rtl_default: bool) -> PageScan:
    """OCR the rendered page and locate matches."""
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
    # The single-char option sticks to the engine once used, so switch it off.
    result = engine(img, return_word_box=True, return_single_char_box=False)
    scan = PageScan()
    if not result.txts:  # blank page
        return scan

    lines: list[list[Word]] = []
    for line_words in result.word_results:
        words: list[Word] = []
        for text, _score, quad in line_words:
            xs, ys = [p[0] for p in quad], [p[1] for p in quad]
            words.append((text, (min(xs), min(ys), max(xs), max(ys))))
        lines.append(words)
        scan.n_words += len(words)

    # Upside-down pages: OCR reads the text correctly but its words run right
    # to left across the image. Vote over lines with 2+ words; with no
    # evidence on this page, keep the direction of the previous page.
    rtl_votes = ltr_votes = 0
    for words in lines:
        if len(words) >= 2:
            dx = ((words[-1][1][0] + words[-1][1][2]) - (words[0][1][0] + words[0][1][2])) / 2
            tallest = max(b[3] - b[1] for _, b in words)
            if abs(dx) > tallest:  # words laid out horizontally, not stacked
                rtl_votes += dx < 0
                ltr_votes += dx > 0
    if rtl_votes != ltr_votes:
        scan.rtl = rtl_votes > ltr_votes
    rtl = rtl_default if scan.rtl is None else scan.rtl

    gray = img @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    for words in lines:
        boxes, est = find_matches(words, pad / sx, target, rtl, engine, img, gray)
        scan.estimated += est
        scan.rects += [pymupdf.Rect(x0 * sx, y0 * sy, x1 * sx, y1 * sy) for x0, y0, x1, y1 in boxes]
    return scan


def scan_page(page, engine, dpi, pad, target, rtl_default=False) -> PageScan:
    scan = ocr_scan(page, engine, dpi, pad, target, rtl_default)
    scan.rects += text_layer_rects(page, pad, target)
    return scan


# ---------------------------------------------------------------------- files

def redact_file(src: Path, dst: Path, engine, dpi: int, pad: float, target: Target, verify: bool) -> bool:
    """Returns True if clean (verification passed or skipped)."""
    doc = pymupdf.open(src)
    if doc.needs_pass:
        print(f"{src.name}: SKIPPED, password protected", file=sys.stderr)
        return False

    total = 0
    rtl = False  # last known text direction, for pages with no evidence
    for page in doc:
        scan = scan_page(page, engine, dpi, pad, target, rtl)
        if scan.rtl is not None:
            rtl = scan.rtl
        for r in scan.rects:
            page.add_redact_annot(r, fill=(0, 0, 0))
        if scan.rects:
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_PIXELS)
        total += len(scan.rects)
        notes = []
        if scan.rtl:
            notes.append("upside-down text")
        if scan.estimated:
            notes.append(f"{scan.estimated} visible ending(s) positioned by estimate, check by eye")
        if scan.n_words == 0 and not page.get_text().strip():
            notes.append("no text recognised, check this page by eye")
        print(f"{src.name} p{page.number + 1}: {len(scan.rects)} redaction(s)" + (f"  ({'; '.join(notes)})" if notes else ""))

    doc.set_metadata({})
    doc.del_xml_metadata()
    dst.parent.mkdir(parents=True, exist_ok=True)
    doc.save(dst, garbage=4, deflate=True, clean=True)
    doc.close()

    ok = True
    if verify:
        out = pymupdf.open(dst)
        for page in out:
            if scan_page(page, engine, dpi, pad, target).rects:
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
