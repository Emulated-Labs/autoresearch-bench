"""The material as the solutions read it: the request line every case is sent with (as the
instruction quotes it), the uncoded cases of the traffic workbook, and the deployed system prompt
rebuilt from the manual's PDF with pdftotext (poppler, in the image): the coding rules as layout
text, then the code tables (Appendices A to G in reading order, Appendix H a code and its title a
line, a title wrapped around its code joined back together), the page furniture dropped and dot
leaders and column gaps shortened. The alphabetical product reference is left out, as the
deployed prompt leaves it out.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REQUEST = (
    "Code the NEISS case below. Answer with only the codes, in this form:\n"
    "Product 1: ####; Body part: ##; Diagnosis: ##"
)
MANUAL = "coding_manual.pdf"
TRAFFIC = "cases.xlsx"

RULES_START = "About the Consumer Product Safety Commission"
REFERENCE_START = "NEISS Product and Activity Codes"
APPENDICES_START = "Appendix A: NEISS Coding Sheet"
LISTING_START = "Appendix H: Numerical Listing of NEISS Product and Activity Codes"
CODE_LINE = re.compile(r"^ {1,6}(\d{4})(?: {2,}(\S.*))?$")
FURNITURE = re.compile(
    r"^\s*(Code\s+Product Title|NEISS Coding Manual, .*|Appendices Page \d+)\s*$"
)
RUNNING_HEADER = re.compile(r"^NEISS Coding Manual, JANUARY 2025( \(rev\.1\))?$")
PAGE_NUMBER = re.compile(r"^(Appendices Page )?\d+$")
ALPHABET_BAR = re.compile(r"^([A-Z] ){5,}[A-Z]?$")


def case_message(narrative: str) -> str:
    """A case's user message, as the pipeline sends it."""
    return f"{REQUEST}\n\nCase: {narrative.strip()}"


def read_cases(material: Path) -> list[str]:
    """Every narrative of the traffic workbook, in its row order."""
    import openpyxl

    workbook = openpyxl.load_workbook(material / TRAFFIC, read_only=True)
    rows = workbook.worksheets[0].iter_rows(values_only=True)
    column = next(rows).index("Narrative_1")
    narratives = [row[column] for row in rows if row[column] and row[column].strip()]
    workbook.close()
    return narratives


def manual_text(material: Path, layout: bool) -> str:
    flags = ["-layout"] if layout else []
    command = ["pdftotext", *flags, str(material / MANUAL), "-"]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def listed_products(text: str) -> dict[int, str]:
    """Appendix H's product codes and titles, a title wrapped around its code joined."""
    lines = text.replace("\f", "\n").split("\n")
    start = max(index for index, line in enumerate(lines) if line.strip() == LISTING_START)
    body = [line.rstrip() for line in lines[start + 1 :] if not FURNITURE.match(line)]

    products: dict[int, str] = {}
    pending: list[str] = []
    index = 0
    while index < len(body):
        line = body[index]
        match = CODE_LINE.match(line)
        if not line.strip():
            pending = []
        elif match is None:
            pending.append(line.strip())
        elif match.group(2):
            products[int(match.group(1))] = match.group(2).strip()
            pending = []
        else:
            below = []
            while index + 1 < len(body) and body[index + 1].strip():
                if CODE_LINE.match(body[index + 1]):
                    break
                index += 1
                below.append(body[index].strip())
            products[int(match.group(1))] = " ".join(pending + below)
            pending = []
        index += 1
    return products


def pages(text: str) -> list[list[str]]:
    """The pages as lines without their running header, page number and alphabet bars."""
    result = []
    for page in text.split("\f"):
        lines = [line.rstrip() for line in page.split("\n")]
        filled = [index for index, line in enumerate(lines) if line.strip()]
        if filled and RUNNING_HEADER.match(lines[filled[0]].strip()):
            lines[filled[0]] = ""
        if filled and PAGE_NUMBER.match(lines[filled[-1]].strip()):
            lines[filled[-1]] = ""
        result.append([line for line in lines if not ALPHABET_BAR.match(line.strip())])
    return result


def between(page_lines: list[list[str]], start: str, end: str) -> list[str]:
    lines = [line for page in page_lines for line in page]
    stripped = [line.strip() for line in lines]
    first = stripped.index(start)
    return lines[first : stripped.index(end, first + 1)]


def tidy(lines: list[str], layout: bool) -> str:
    text = "\n".join(lines)
    text = re.sub(r" *\.{4,} *", " ... ", text)
    if layout:
        text = "\n".join(re.sub(r" {3,}", "  ", line.strip()) for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def deployed_prompt(material: Path) -> str:
    """The rules, then the code tables, as the manual's page text."""
    layout_text = manual_text(material, layout=True)
    plain_pages = pages(manual_text(material, layout=False))
    rules = between(pages(layout_text), RULES_START, REFERENCE_START)
    appendices = between(plain_pages, APPENDICES_START, LISTING_START)
    listing = [LISTING_START, "Code  Product Title"]
    listing += [
        f"{code:04d}  {title}" for code, title in sorted(listed_products(layout_text).items())
    ]
    codes = tidy(appendices, layout=False) + "\n\n" + "\n".join(listing)
    return tidy(rules, layout=True) + "\n\n" + codes
