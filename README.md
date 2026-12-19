# pdfredactor

Redacts account numbers from PDFs, including scanned ones. A scanned page's image is OCR'd and the pixels under each number are blanked, so the number is removed from the file, not just covered. Real text layers are stripped too.

## Setup (Windows)

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

No Tesseract or other system install is needed. Leave the venv with `deactivate`.

## Usage

```bat
python redact.py letters\                         :: every PDF in the folder
python redact.py a.pdf b.pdf -o clean\            :: specific files, custom output folder
python redact.py letters\ -a 1234567890 -a 1234-5678   :: only these numbers
python redact.py letters\ --leave-ending 4        :: keep the last 4 digits visible
```

- By default, any 10-digit number or `NNNN-NNNN` number is redacted. Numbers inside larger values such as `1,234,567,890.12` are left alone.
- `-a NUMBER` redacts only that number; repeat it for several. Numbers are command-line only, never read from a file.
- `--leave-ending COUNT` leaves the last COUNT digits visible (default 0).
- Output goes to `redacted\` unless `-o` is given. Originals are never modified.
- Other options: `--dpi` (OCR resolution, default 300), `--pad` (margin in points, default 2), `--no-verify`.

## Checking the results

- After saving, the script OCRs the output again and prints `VERIFY FAILED` (exit code 1) if a number is still readable.
- A page with no recognisable text is flagged. Look at those pages by eye.
- Always spot-check the output, especially poor-quality scans. OCR can miss a blurry number both times.
- With `--leave-ending`, the cut between hidden and visible digits is measured from the gaps between glyphs (falling back to a second OCR pass over just that number, then to an estimate). Pages that used an estimate are flagged; check them by eye.
- Upside-down scans are detected per page, so the visible digits are still the last ones. A page with no evidence uses the previous page's direction.
- Sideways text can't be cut reliably, so the whole number is hidden.
- PDF metadata (title and so on) is cleared in the output.
