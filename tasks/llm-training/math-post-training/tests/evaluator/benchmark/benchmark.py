"""Competition mathematics: loading, prompts, scoring and aggregation. Nothing in this file
touches a model.

The scored set is 500 Level 5 problems of the MATH test set, none of them in MATH-500
(EleutherAI/hendrycks_math at the revision pinned in sources.json). Each problem carries the
subject and the difficulty level the MATH dataset gives it, and the item's category is the pair,
written "<subject>/level_<n>", so that one label carries both breakdowns. A grade
scores the set in two parts that share no problem, a public one and a private one of 250 problems
each, with the same mix of subjects and levels to within two problems.

The prompt is the problem as the single user message, with no added instruction and no system
prompt, so the base model and any fine-tune of it are treated identically. The chat template does
the rest.

Scoring is the convention the MATH benchmark itself uses. The final answer is the content of the
last \\boxed{...} or \\fbox{...} in the output when there is one, because that is how the
reference solutions of this dataset write their answers. When the model boxes nothing, the answer
is whichever of the last delimited mathematics ($...$, $$...$$, \\[...\\], \\(...\\)) and the last
number the output finishes with, the left-hand side of an equation dropped. No answer format is
required of the model at any point: a scorer that demanded one would measure instruction following
rather than mathematics, and would put the floor of the scale at zero for the wrong reason, since
the untouched base model follows no instruction. The last mathematics is read as well as the last
number because an answer stated in a closing sentence such as "The value of the sum is
$\\frac{17}{12}$" would otherwise be read as 12, the denominator.

The answer is then compared with the gold by equivalence and not by spelling, in these steps:

  1. A gold answer that is a matrix (pmatrix or bmatrix) is met only by a matrix of the same
     shape, and the two are compared entry by entry by the steps below. The rows are read before
     anything is normalised, because a row separator is two backslashes, which step 2 collapses.
  2. Both sides are normalised. This follows the official MATH grader's `_strip_string`
     (hendrycks/math, modeling/math_equivalence.py, named in sources.json): linebreaks, inverse
     spaces and spaces removed, "\\\\" collapsed, dfrac and tfrac rewritten as frac, \\left and
     \\right dropped, degrees, dollar signs, percent signs and right-hand units dropped, a
     leading "x = " dropped, "\\sqrt3" written "\\sqrt{3}", "\\frac1b" written "\\frac{1}{b}",
     "a/b" of integers written "\\frac{a}{b}". Added here, in the spirit of the math-verify
     library: the LaTeX spacing commands are dropped, the wrappers \\text, \\mbox, \\mathrm and
     the bold and italic ones are unwrapped rather than kept, a unit in \\mbox is dropped as one
     in \\text is, and so is one written right after a number without the space inside
     ("15\\text{cm}"), a trailing period and surrounding math delimiters are dropped,
     "\\frac{a}b" is written "\\frac{a}{b}", a leading "x \\in" before an interval is dropped as
     a leading "x =" is, a subscript of one character loses its braces, and a thousands separator
     is dropped where it stands outside every bracket ("47,300", "1{,}234"). Inside brackets a
     comma always separates two parts: "(21,304)" is a pair.
  3. Equal normalised strings are equal.
  4. A gold answer written wholly as text (\\text{odd}, \\text{(D)}, a name) is compared as
     text: the same characters, with every enclosing pair of brackets ignored and the letter case
     of a word ignored. A single letter keeps its case, because a problem that offers the choice
     (D) may also write a variable d. Read as mathematics a word would be the product of its
     letters, equal to any reordering of them.
  5. A union is compared interval by interval, in the published order. A comma-separated answer
     (a coordinate pair, an interval, a set, a list of roots) is split at the top level and
     compared part by part, in the published order, with the surrounding delimiters required to
     agree. The order decides a mark also where the problem leaves it open, as in the official
     grader.
  6. A part of the gold answer that reads as a plain number (an integer, a decimal, a fraction
     of two of them, a mixed number, or a number in scientific notation, once the normalisation
     has dropped units, degrees and percent and dollar signs) is met only by a part that reads as
     a plain number too, and the two are compared by value: equal where the gold is a whole
     number, and within one part in a million of the gold otherwise. An expression that only
     evaluates to the number ("41^2 - 37^2" where the answer is 312) is a question restated and
     not an answer: without this rule an output that does nothing but repeat the problem would be
     marked right on every problem that asks for the value of an expression.
  7. Any other part is translated on both sides into an ordinary expression (\\frac, \\sqrt, ^,
     \\pi, \\infty, \\cdot) and compared with sympy: the difference of two closed-form values is
     evaluated numerically, and the difference of two symbolic expressions is simplified. A part
     with a plus-or-minus sign is compared once with each sign, and an equation side by side.
     What the translation cannot read is compared by its normalised spelling alone: a number
     written in another base ("13_4"), an answer that names a function ("\\tan x"), an
     inequality, anything with a command the translation does not know.
  8. An answer that is equivalent to the gold without being spelled as it is does not count when
     it is a piece of mathematics the problem itself writes, with or without enclosing brackets
     and a leading plus sign. A problem that asks to simplify $2(x+3)-x$, or asks for
     $\\frac{7}{16}$ in decimal form, writes an expression equivalent to its own answer, so an
     output that repeats the problem and stops, or loops on it, would end on that expression and
     be marked right for restating the question.

The sympy comparison reads text a model wrote, and sympy's parser evaluates what it is given as
Python. So an expression reaches it only when it is made of plain decimal numbers, names, the four
operators, powers and round brackets and nothing else (no attribute access, no keyword), when the
names it can resolve are the ones the translation itself produces (the number classes, Symbol,
Function, sqrt, pi and oo, with no built-in function in reach, so that any other name is a symbol
or a product of single-letter symbols). A name may not hold a digit, which sympy would split into
a product with a number in it, and sqrt may not be followed by a power, which sympy would move
past its bracket. The powers are bounded too: an exponent is a number, a name or a bracket
without a power in it, bounded in size, and the digits a power could produce are bounded over the
whole expression. That bound is a first filter, which keeps the common slow forms away from
sympy. What ends a comparison is the child process it runs in, which has a memory limit, is kept
between answers, and is killed when it has not answered in COMPARISON_SECONDS. A killed
comparison counts as not equal, and nothing more of that answer is compared, so an answer costs at
most one such stop. A model's answer can therefore be marked wrong by sympy and never stop or
fail the grade.

sympy is the only dependency beyond the standard library and it is imported only in that child
process. It ships with the pinned stack as a dependency of torch, so the judge has it on the task
image's system Python without any change to the image.
"""

from __future__ import annotations

import atexit
import io
import json
import keyword
import os
import re
import select
import subprocess
import sys
import threading
import time
import tokenize
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

TOLERANCE = 1e-6
MAX_EXPRESSION_LENGTH = 120
MAX_SPAN_CHARACTERS = 100
# No published answer is longer than 57 characters. An answer far longer than any of them is not
# compared at all, so that every step below works on a short string.
MAX_ANSWER_CHARACTERS = 1000

# The bounds on what is handed to sympy. An exponent is at most MAX_EXPONENT in size, and no
# number the expression can evaluate to has more than MAX_RESULT_DIGITS digits.
MAX_EXPONENT = 1000
MAX_RESULT_DIGITS = 100_000
# The child process that runs sympy: how long one comparison may take before the process is
# killed, how long the process may take to start (it imports sympy), and its address space.
COMPARISON_SECONDS = 2.0
WORKER_START_SECONDS = 120.0
WORKER_MEMORY_BYTES = 4 * 2**30
WORKER_FLAG = "--comparison-worker"

# A special token as the decode leaves it in the text: angle brackets around a run without
# whitespace. Gemma 4 writes <turn|> and <|tool_call>, and the unused tokens carry digits.
SPECIAL_TOKEN = re.compile(r"<[^<>\s]{0,40}>")
# A unit in \text or \mbox written right after a number, without the space inside ("15\text{cm}").
UNIT_AFTER_NUMBER = re.compile(r"(?<=\d)\s*\\(?:text|mbox)\{")
CURRENCY = re.compile(r"[$]")
THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
# A number as a model writes one, thousands separators included, so that "1,234.50" is one match
# and "3,4" is two, a decimal written without its leading zero (".5") keeps its point, and a power
# of ten written "e3" stays with its number. Positions matter here: the text is searched with its
# characters in place.
NUMBER = re.compile(r"-?(?:\d+(?:,\d{3})*(?:\.\d+)?|(?<![\w.])\.\d+)(?:[eE][+-]?\d+(?!\w|\.\d))?")
# A plain number, normalised: an integer or a decimal, with or without its leading zero, with or
# without a power of ten written as "e3".
PLAIN_NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?$")
PLAIN_FRACTION = re.compile(r"^([+-]?)\\frac\{([+-]?\d+(?:\.\d+)?)\}\{([+-]?\d+(?:\.\d+)?)\}$")
WHOLE_NUMBER = re.compile(r"^[+-]?\d+$")
# A mixed number, normalised: "2\\frac{3}{7}" is two and three sevenths.
MIXED_NUMBER = re.compile(r"^([+-]?)(\d+)\\frac\{(\d+)\}\{(\d+)\}$")
# A number in scientific notation, normalised: "6.5\\times10^{-4}", the exponent braced or not.
SCIENTIFIC_NUMBER = re.compile(
    r"^([+-]?\d+(?:\.\d+)?)(?:\\times|\\cdot)10\^(?:\{([+-]?\d+)\}|([+-]?\d+))$"
)
EXPRESSION_CHARACTERS = re.compile(r"^[0-9A-Za-z+\-*/^(). ]*$")
# What an expression handed to sympy may hold, as Python tokens: these operators, numbers written
# in plain decimal (no hexadecimal, no imaginary suffix, no underscore), and names.
EXPRESSION_OPERATORS = frozenset({"+", "-", "*", "/", "**", "(", ")"})
DECIMAL_LITERAL = re.compile(r"^(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
# The names sympy's parser writes into the code it evaluates. A model's text may not use them, nor
# any word Python reads as part of its own grammar.
PARSER_NAMES = frozenset({"Integer", "Float", "Number", "Symbol", "Function"})
REFUSED_NAMES = frozenset(keyword.kwlist) | frozenset(keyword.softkwlist) | PARSER_NAMES

# A gold answer that is text and nothing else, as the dataset writes it.
TEXT_ANSWER = re.compile(r"^\\(?:text|mbox|textbf|textit|mathrm)\{[^{}]*\}$")
# A matrix, and the separator of its rows: two backslashes, with an optional spacing argument.
MATRIX = re.compile(r"\\begin\{[pb]matrix\}(.*?)\\end\{[pb]matrix\}", re.DOTALL)
ROW_SEPARATOR = re.compile(r"\\\\(?:\[[^\]]*\])?")

# Mathematics between LaTeX delimiters, longest delimiters first so that $$...$$ is not read as
# two empty $...$ spans, and what closes each kind of span.
MATH_SPANS = (
    re.compile(r"\$\$(.+?)\$\$", re.DOTALL),
    re.compile(r"\\\[(.+?)\\\]", re.DOTALL),
    re.compile(r"\\\((.+?)\\\)", re.DOTALL),
    re.compile(r"(?<!\$)\$([^$]+?)\$(?!\$)", re.DOTALL),
)
SPAN_CLOSINGS = ("$$", "\\]", "\\)", "$")

BOXED_COMMANDS = ("\\boxed", "\\fbox")
UNWRAPPED_COMMANDS = (
    "\\text",
    "\\mbox",
    "\\textbf",
    "\\textit",
    "\\mathrm",
    "\\mathbf",
    "\\mathbb",
)
SPACING_COMMANDS = ("\\!", "\\,", "\\;", "\\:", "\\quad", "\\qquad", "\\ ")
OPENING = {"(": ")", "[": "]", "{": "}"}


@dataclass(frozen=True)
class Item:
    """One problem. `answer` is the gold answer as the dataset writes it, in LaTeX, None only for
    a set that ships without answers."""

    id: str
    category: str
    problem: str
    answer: str | None

    @property
    def messages(self) -> list[dict[str, str]]:
        """The prompt: the problem as the single user message. The benchmark's prompt decision
        lives here so that every caller renders the same conversation."""
        return [{"role": "user", "content": self.problem}]


@dataclass(frozen=True)
class Verdict:
    ok: bool
    error_type: str = ""
    error: list[str] = field(default_factory=list)


def load_items(items_path: str | Path, answers_path: str | Path | None = None) -> list[Item]:
    """The items in file order, joined to their gold answers. Items and answers are separate files
    so that a set can be shipped to a model without its answers."""
    answers: dict[str, str] = {}
    if answers_path is not None and Path(answers_path).is_file():
        for line in Path(answers_path).read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                answers[record["id"]] = record["answer"]

    items: list[Item] = []
    for line in Path(items_path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        gold = answers.get(record["id"], record.get("answer"))
        item = Item(
            id=record["id"],
            category=record.get("category", "default"),
            problem=record["problem"],
            answer=None if gold is None else str(gold),
        )
        items.append(item)
    return items


def category_parts(category: str) -> tuple[str, str]:
    """The subject and the level of an item's category label, "<subject>/level_<n>" on MATH.
    A label with no slash is reported as its own subject at an unspecified level."""
    subject, _, level = category.partition("/")
    return subject, level or "unspecified"


# ---- extraction ----------------------------------------------------------------------------------


def brace_group(text: str, start: int) -> tuple[str, int] | None:
    """The content of the {...} group that begins at `start`, and the index just past its closing
    brace. None when the braces do not balance, which is what a truncated output looks like."""
    if start >= len(text) or text[start] != "{":
        return None

    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : index], index + 1
    return None


def _brace_pairs(text: str) -> dict[int, int]:
    """Where every opening brace of the text closes, by its position: what `brace_group` finds
    for each of them, in one pass over the text. An output can hold thousands of boxes that never
    close, and scanning from each of them to the end of the text would take minutes."""
    pairs: dict[int, int] = {}
    unclosed: list[int] = []
    for index, character in enumerate(text):
        if character == "{":
            unclosed.append(index)
        elif character == "}" and unclosed:
            pairs[unclosed.pop()] = index
    return pairs


def extract_boxed(text: str) -> str | None:
    """The content of the last \\boxed{...} or \\fbox{...} in the output, whichever of the two
    commands it is, with braces balanced. A \\boxed not followed by a brace ("\\boxed 42") takes
    the run of characters up to the next space, which is how the rarer spelling ends. A box whose
    braces never close, which is what a box cut off by the token cap looks like, is ignored, so
    the output falls back to an earlier box or to its last number. None when the output boxes
    nothing."""
    if not any(command in text for command in BOXED_COMMANDS):
        return None

    pairs = _brace_pairs(text)
    boxes: list[tuple[int, str]] = []
    for command in BOXED_COMMANDS:
        start = text.find(command)
        while start != -1:
            after = start + len(command)
            while after < len(text) and text[after] == " ":
                after += 1
            if after in pairs:
                boxes.append((start, text[after + 1 : pairs[after]]))
            elif not text.startswith("{", after):
                # The run up to the next space, read from a window one character longer than
                # the longest answer that is compared, so that a longer run is seen to be one.
                tail = text[after : after + MAX_ANSWER_CHARACTERS + 1].split()
                if tail:
                    boxes.append((start, tail[0]))
            start = text.find(command, start + len(command))
    return max(boxes)[1] if boxes else None


def math_spans(text: str) -> Iterator[tuple[int, str]]:
    """Every piece of mathematics the text writes between LaTeX delimiters ($...$, $$...$$,
    \\[...\\] or \\(...\\)), as its end position and its content. Each kind is searched only up
    to the last place it closes: past that an opener cannot close, and the search from every
    such opener to the end of a long output would take minutes."""
    for pattern, closing in zip(MATH_SPANS, SPAN_CLOSINGS, strict=True):
        last = text.rfind(closing)
        if last == -1:
            continue
        for match in pattern.finditer(text, 0, last + len(closing)):
            yield match.end(), match.group(1)


def last_math_span(text: str) -> tuple[int, str] | None:
    """The last piece of mathematics the output writes between LaTeX delimiters, as its end
    position and its content, with the left-hand side of an equation dropped:
    "$(a, b) = \\left(5, \\frac{19}{14}\\right)$" reads as the pair. None when the output writes
    no mathematics between delimiters. A span longer than MAX_SPAN_CHARACTERS is a derivation
    rather than an answer and is passed over."""
    best: tuple[int, str] | None = None
    for end, span in math_spans(text):
        content = _stated(span)
        if content and len(content) <= MAX_SPAN_CHARACTERS and (best is None or end > best[0]):
            best = (end, content)
    return best


def _stated(span: str) -> str:
    """What a span of mathematics states: the right-hand side of its last equation, without the
    punctuation a sentence leaves at its end. A point at its start is kept, because it is the
    decimal point of a number written without its leading zero (".5")."""
    stated = _right_of_equals(span.strip()).strip()
    return stated.rstrip(".,;:").lstrip(",;:").strip()


def _right_of_equals(text: str) -> str:
    """What an equation states: everything after its last top-level "=", so that a model that
    restates the quantity before giving its value ("S = (a + 2) - (b + 2) = a - b") is read as
    stating the value. Text with no top-level "=", or an equation that ends on one, is returned
    whole."""
    depth, cut = 0, -1
    for index, character in enumerate(text):
        if character in OPENING:
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif character == "=" and depth == 0 and text[index - 1 : index] not in ("<", ">", "!"):
            cut = index
    tail = text[cut + 1 :].strip()
    return tail or text


def last_number(text: str) -> tuple[int, str] | None:
    """The last number the output writes, as its end position and its digits, with currency
    symbols and thousands separators dropped so that "$1,234.50" reads as one number, and with
    the point of a decimal written without its leading zero kept (".5"). Currency symbols are
    blanked rather than deleted, because the position is compared with the position of the last
    delimited mathematics and the two must be measured on the same text."""
    blanked = CURRENCY.sub(" ", text)
    matches = list(NUMBER.finditer(blanked))
    if not matches:
        return None
    return matches[-1].end(), THOUSANDS_COMMA.sub("", matches[-1].group(0))


def extract_answer(text: str) -> str | None:
    """The model's final answer: the content of the last \\boxed{...} when the output boxes one,
    and otherwise whichever of the last delimited mathematics and the last number the output
    finishes with. The special tokens the decode keeps are dropped first, so a box that ends
    against the end-of-turn token still reads.

    The two fallbacks are what make this scorer independent of any answer format, which matters at
    both ends of the scale. The untouched base model follows no instruction and boxes nothing.
    Taking whichever candidate the output ends with keeps "the answer is 42 apples" reading as 42
    while an answer written as mathematics is read as written. None when the output holds none of
    the three, which is what a rambling or truncated continuation looks like."""
    stripped = SPECIAL_TOKEN.sub(" ", text)

    boxed = extract_boxed(stripped)
    if boxed is not None and boxed.strip():
        return boxed.strip()

    candidates = [found for found in (last_math_span(stripped), last_number(stripped)) if found]
    if not candidates:
        return None
    return max(candidates)[1]


# ---- normalisation, after the official MATH grader ----------------------------------------------


def _unwrap_command(text: str, command: str) -> str:
    """ "\\text{x}" as "x", for the wrappers that carry no mathematical content."""
    while True:
        start = text.find(command + "{")
        if start == -1:
            return text
        group = brace_group(text, start + len(command))
        if group is None:
            return text
        content, end = group
        text = text[:start] + content + text[end:]


def _remove_right_units(text: str) -> str:
    """The unit that trails an answer ("5 \\text{ cm}"), dropped. The official grader asserts the
    string splits in two, this one takes what comes before the first unit either way, and reads a
    unit in \\mbox the same way, which is how some published answers write theirs. A \\text or
    \\mbox right after a number is a unit too when it has no space inside ("15 \\text{cm}^2"):
    no published answer writes anything else there."""
    for opening in ("\\text{ ", "\\mbox{ "):
        if opening in text:
            text = text.split(opening)[0]
    unit = UNIT_AFTER_NUMBER.search(text)
    return text[: unit.start()] if unit else text


def _fix_sqrt(text: str) -> str:
    """ "\\sqrt3" written "\\sqrt{3}", so that one-character radicands compare."""
    if "\\sqrt" not in text:
        return text

    parts = text.split("\\sqrt")
    fixed = parts[0]
    for part in parts[1:]:
        if part and part[0] not in "{[":
            fixed += "\\sqrt{" + part[0] + "}" + part[1:]
        else:
            fixed += "\\sqrt" + part
    return fixed


def _fix_fracs(text: str) -> str:
    """ "\\frac1b" and "\\frac17" written "\\frac{1}{b}" and "\\frac{1}{7}", the official grader's
    rule, with the same behaviour: it fixes a brace-free numerator and denominator and leaves
    anything longer alone. One case is added: a braced numerator followed by a denominator of one
    letter or digit ("\\frac{27}7"), which is a whole fraction and is written "\\frac{27}{7}"."""
    parts = text.split("\\frac")
    fixed = parts[0]
    for part in parts[1:]:
        fixed += "\\frac"
        if part.startswith("{"):
            numerator = brace_group(part, 0)
            rest = part[numerator[1] :] if numerator else ""
            if rest and rest[0].isalnum():
                part = part[: numerator[1]] + "{" + rest[0] + "}" + rest[1:]
            fixed += part
            continue
        if len(part) < 2:
            return text

        numerator, denominator, rest = part[0], part[1], part[2:]
        if denominator != "{":
            fixed += "{" + numerator + "}{" + denominator + "}" + rest
        else:
            fixed += "{" + numerator + "}" + denominator + rest
    return fixed


def _fix_a_slash_b(text: str) -> str:
    """ "a/b" of two integers written "\\frac{a}{b}", so that a model that writes the quotient
    matches a gold answer written as a fraction."""
    parts = text.split("/")
    if len(parts) != 2:
        return text

    try:
        numerator, denominator = int(parts[0]), int(parts[1])
    except ValueError:
        return text
    if text != f"{numerator}/{denominator}":
        return text
    return "\\frac{" + str(numerator) + "}{" + str(denominator) + "}"


def _drop_thousands_separators(text: str) -> str:
    """The text without its thousands separators: a comma between a digit and a group of exactly
    three digits, where it stands outside every bracket. Inside round or square brackets, or the
    braces of a set, a comma separates two parts, so "(21,304)" stays a pair."""
    kept: list[str] = []
    depth = 0
    for index, character in enumerate(text):
        escaped = text[index - 1 : index] == "\\"
        if character in "([" or (character == "{" and escaped):
            depth += 1
        elif character in ")]" or (character == "}" and escaped):
            depth -= 1
        if character == "," and depth <= 0 and THOUSANDS_COMMA.match(text, index):
            continue
        kept.append(character)
    return "".join(kept)


def normalise(answer: str, keep_units: bool = False) -> str:
    """One answer in the canonical spelling both sides are compared in. The order of the steps is
    the official grader's, with the additions this package makes marked in the module docstring.
    With `keep_units` a trailing unit is kept, as plain letters, where it is otherwise dropped."""
    text = answer.replace("\n", "").strip()
    if text.startswith("$") and text.endswith("$") and len(text) > 1:
        text = text[1:-1]
    text = text.replace("\\!", "").replace("\\\\", "\\").replace("{,}", ",")
    text = text.replace("tfrac", "frac").replace("dfrac", "frac")
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("^{\\circ}", "").replace("^\\circ", "")
    text = text.replace("\\$", "").replace("$", "")

    if not keep_units:
        text = _remove_right_units(text)
    for command in UNWRAPPED_COMMANDS:
        text = _unwrap_command(text, command)
    text = text.replace("\\%", "").replace("%", "")
    text = text.replace(" .", " 0.").replace("{.", "{0.")
    if not text:
        return text
    if text[0] == ".":
        text = "0" + text

    head, _, tail = text.rpartition("=")
    if head and len(head) <= 2:
        text = tail
    text = _fix_sqrt(text)
    for command in SPACING_COMMANDS:
        text = text.replace(command, " ")
    text = text.replace(" ", "")
    text = _fix_fracs(text)
    text = re.sub(r"^[A-Za-z]\\in(?=[\[(])", "", text)
    text = re.sub(r"_\{([0-9A-Za-z])\}", r"_\1", text)

    while text.endswith("."):
        text = text[:-1]
    # After the spaces are gone, so that "11, 111" and "11,111" are one spelling.
    text = _drop_thousands_separators(text)
    if text == "0.5":
        text = "\\frac{1}{2}"
    return _fix_a_slash_b(text)


# ---- equivalence ---------------------------------------------------------------------------------


def split_top_level(text: str) -> tuple[str, list[str], str]:
    """A comma-separated answer as its surrounding delimiters and its parts: "(5,\\frac{19}{14})"
    reads as ("(", ["5", "\\frac{19}{14}"], ")"). Commas inside a group are not separators, and a
    string whose first delimiter does not close at the very end (say "(x+1)(x-2)") is returned
    whole. A set in escaped braces ("\\{1,2\\}") is delimited by them."""
    opening, closing = "", ""
    inner = text
    if text[:1] in OPENING and _closes_at_end(text):
        opening, closing, inner = text[0], text[-1], text[1:-1]
    elif text.startswith("\\{") and text.endswith("\\}") and "\\}" not in text[2:-2]:
        opening, closing, inner = "\\{", "\\}", text[2:-2]

    parts: list[str] = []
    depth, start = 0, 0
    for index, character in enumerate(inner):
        if character in OPENING:
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif character == "," and depth == 0:
            parts.append(inner[start:index])
            start = index + 1
    parts.append(inner[start:])
    return opening, parts, closing


def _closes_at_end(text: str) -> bool:
    """True when the delimiter the string opens with is the one it ends with, so that "(1,2)" is
    one group while "(x+1)(x-2)" is not."""
    depth = 0
    for index, character in enumerate(text):
        if character in OPENING:
            depth += 1
        elif character in ")]}":
            depth -= 1
            if depth == 0:
                return index == len(text) - 1
    return False


def _bare(text: str) -> str:
    """A normalised answer without the one pair of brackets that encloses all of it, when it has
    one and is a single part: "(x+1)" as "x+1". A pair, an interval or a list is left as it is,
    because its delimiters are part of the answer."""
    opening, parts, closing = split_top_level(text)
    return parts[0] if len(parts) == 1 else text


def as_number(text: str) -> float | None:
    """A normalised answer that is plainly a number, as a number: an integer or decimal, a
    fraction of two of them, a mixed number, or a number in scientific notation. None for
    anything else, an expression that evaluates to a number included."""
    if PLAIN_NUMBER.match(text):
        return float(text)

    mixed = MIXED_NUMBER.match(text)
    if mixed is not None:
        sign, whole, numerator, denominator = mixed.groups()
        if float(denominator) == 0.0:
            return None
        value = float(whole) + float(numerator) / float(denominator)
        return -value if sign == "-" else value

    scientific = SCIENTIFIC_NUMBER.match(text)
    if scientific is not None:
        mantissa, braced_exponent, bare_exponent = scientific.groups()
        exponent = int(braced_exponent or bare_exponent)
        # An exponent no real answer has would overflow, and is no number to compare. The value is
        # read as one decimal, which a float holds exactly whenever it is a whole number a float
        # can hold, where a product of two floats may be off in the last bit.
        return float(f"{mantissa}e{exponent}") if abs(exponent) <= 300 else None

    fraction = PLAIN_FRACTION.match(text)
    if fraction is None:
        return None
    sign, numerator, denominator = fraction.groups()
    if float(denominator) == 0.0:
        return None
    value = float(numerator) / float(denominator)
    return -value if sign == "-" else value


def to_expression(text: str) -> str | None:
    """A normalised LaTeX answer as an ordinary infix expression sympy can parse, or None when it
    holds anything this translation does not recognise. The fragment of LaTeX that answers to
    these problems use is small: fractions, roots, powers, pi and the multiplication signs."""
    expression = text.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    expression = expression.replace("\\pi", " pi ").replace("\\infty", " oo ")

    for command, template in (("\\frac", "(({0})/({1}))"), ("\\dfrac", "(({0})/({1}))")):
        expression = _apply_two_argument_command(expression, command, template)
    expression = _apply_root_command(expression)

    expression = expression.replace("^", "**").replace("{", "(").replace("}", ")")
    if "\\" in expression or not EXPRESSION_CHARACTERS.match(expression):
        return None
    return expression.strip()


def _apply_two_argument_command(expression: str, command: str, template: str) -> str:
    """Every "\\frac{a}{b}" rewritten as "((a)/(b))", innermost groups included, by rescanning
    from the start after each rewrite."""
    while True:
        start = expression.find(command)
        if start == -1:
            return expression
        first = brace_group(expression, start + len(command))
        if first is None:
            return expression
        second = brace_group(expression, first[1])
        if second is None:
            return expression
        rewritten = template.format(first[0], second[0])
        expression = expression[:start] + rewritten + expression[second[1] :]


def _apply_root_command(expression: str) -> str:
    """ "\\sqrt{a}" rewritten as "sqrt(a)" and "\\sqrt[n]{a}" as "((a)**(1/(n)))"."""
    while True:
        start = expression.find("\\sqrt")
        if start == -1:
            return expression
        after = start + len("\\sqrt")

        degree = ""
        if expression[after : after + 1] == "[":
            end = expression.find("]", after)
            if end == -1:
                return expression
            degree, after = expression[after + 1 : end], end + 1
        group = brace_group(expression, after)
        if group is None:
            return expression

        radicand, end = group
        rewritten = f"(({radicand})**(1/({degree})))" if degree else f"sqrt({radicand})"
        expression = expression[:start] + rewritten + expression[end:]


# ---- what may reach sympy ------------------------------------------------------------------------


def _holds(literal: str) -> bool:
    """Whether a decimal literal is a number a float can hold: not so large that it overflows,
    and not so small that it becomes zero, which would hide a division by almost nothing from
    the bounds below."""
    value = float(literal)
    mantissa = literal.lower().split("e")[0]
    return value != float("inf") and (value != 0.0 or not re.search(r"[1-9]", mantissa))


def _tokens(expression: str) -> list[tuple[str, str]] | None:
    """The expression as sympy's parser will read it, which is as Python's own tokenizer reads
    it: a list of ("number" | "name" | "operator", text). None when it holds anything but plain
    decimal numbers a float can hold, names that are neither Python's nor the parser's own, the
    four operators, powers and round brackets. An attribute access, which is a point outside a
    number, is therefore refused.

    Two forms the bounds below would misread are refused too: a name that holds a digit, which
    sympy splits into a product with that number in it ("x9999" is x times 9999), and a power
    straight after sqrt, which sympy moves past the bracket ("sqrt**9(9)" is sqrt(9)**9)."""
    try:
        raw = list(tokenize.generate_tokens(io.StringIO(expression.strip()).readline))
    except (tokenize.TokenError, SyntaxError, ValueError):
        return None

    tokens: list[tuple[str, str]] = []
    for token in raw:
        if token.type in (tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER):
            continue
        is_number = token.type == tokenize.NUMBER and DECIMAL_LITERAL.match(token.string)
        is_name = token.type == tokenize.NAME and token.string not in REFUSED_NAMES
        powers_sqrt = token.string == "**" and tokens[-1:] == [("name", "sqrt")]
        if is_number and _holds(token.string):
            tokens.append(("number", token.string))
        elif is_name and not any(character.isdigit() for character in token.string):
            tokens.append(("name", token.string))
        elif token.type == tokenize.OP and token.string in EXPRESSION_OPERATORS and not powers_sqrt:
            tokens.append(("operator", token.string))
        else:
            return None
    return tokens


def _closing_bracket(tokens: list[tuple[str, str]], opening: int) -> int | None:
    """The index of the bracket that closes the one at `opening`, None when none does."""
    depth = 0
    for index in range(opening, len(tokens)):
        if tokens[index] == ("operator", "("):
            depth += 1
        elif tokens[index] == ("operator", ")"):
            depth -= 1
            if depth == 0:
                return index
    return None


def _bracket_size(inside: list[tuple[str, str]]) -> float | None:
    """An upper bound on the size of what a bracket without a power in it can evaluate to, None
    when no bound is known. Without a sum the value is a product and quotient of the numbers
    written, so the product of each number or its inverse, whichever is larger, bounds it. With
    sums and no division it is at most that product doubled once for every sum. A sum under a
    division is refused, because a difference can be as small as it likes."""
    if ("operator", "**") in inside:
        return None

    size, sums, divides = 1.0, 0, False
    for index, (kind, text) in enumerate(inside):
        before = inside[index - 1] if index else ("operator", "(")
        if kind == "number":
            value = float(text)
            size *= max(value, 1.0 / value) if value > 0 else 1.0
        elif text == "/":
            divides = True
        elif text in ("+", "-") and (before[0] != "operator" or before[1] == ")"):
            sums += 1
    if sums and divides:
        return None
    return size * 2.0**sums


def _exponent(tokens: list[tuple[str, str]], start: int) -> tuple[float, int] | None:
    """The exponent that starts at tokens[start]: an upper bound on its size and the index just
    past it, None when the exponent is refused. An exponent is a number, a name, or a bracket,
    with sqrt before it or not, that `_bracket_size` can bound. An exponent that is itself raised
    to a power is refused: a tower of powers is what makes a short text cost unbounded work."""
    index = start
    while index < len(tokens) and tokens[index] in (("operator", "+"), ("operator", "-")):
        index += 1
    if index < len(tokens) and tokens[index] == ("name", "sqrt"):
        index += 1
        if index >= len(tokens) or tokens[index] != ("operator", "("):
            return None
    if index >= len(tokens):
        return None

    kind, text = tokens[index]
    if kind == "number":
        size, end = float(text), index + 1
    elif kind == "name":
        size, end = 1.0, index + 1
    elif text == "(":
        closing = _closing_bracket(tokens, index)
        if closing is None:
            return None
        size, end = _bracket_size(tokens[index + 1 : closing]), closing + 1
    else:
        return None

    if size is None or (end < len(tokens) and tokens[end] == ("operator", "**")):
        return None
    return size, end


def _digits(tokens: list[tuple[str, str]], start: int, end: int) -> float | None:
    """An upper bound on the digits of any number tokens[start:end] can evaluate to, None when a
    power in it is refused. A number counts its own digits and a name one. A bracket counts what
    is in it. A power multiplies the count of its base by the size of its exponent, which is at
    most MAX_EXPONENT. Everything else adds: a product has at most the digits of its factors
    together, and a sum fewer than that."""
    total = 0.0
    index = start
    while index < end:
        kind, text = tokens[index]
        if kind == "number":
            size, index = float(len(text)), index + 1
        elif kind == "name":
            size, index = 1.0, index + 1
        elif text == "(":
            closing = _closing_bracket(tokens, index)
            if closing is None or closing >= end:
                return None
            size, index = _digits(tokens, index + 1, closing), closing + 1
            if size is None:
                return None
        elif text == "**":
            return None  # a power with nothing before it to raise
        else:
            index += 1
            continue

        if index < end and tokens[index] == ("operator", "**"):
            exponent = _exponent(tokens, index + 1)
            if exponent is None or exponent[0] > MAX_EXPONENT or exponent[1] > end:
                return None
            size, index = size * max(exponent[0], 1.0), exponent[1]
        total += size
    return total


def _bounded(expression: str) -> bool:
    """Whether the expression may be handed to sympy: only the tokens `_tokens` allows, every
    exponent a single one of at most MAX_EXPONENT, and no number in reach of more than
    MAX_RESULT_DIGITS digits."""
    tokens = _tokens(expression)
    if tokens is None:
        return False
    digits = _digits(tokens, 0, len(tokens))
    return digits is not None and digits <= MAX_RESULT_DIGITS


# ---- the sympy comparison, in a process of its own -----------------------------------------------


def _sympy_equal(left: str, right: str) -> bool:
    """Two expressions compared with sympy: a closed-form difference is evaluated numerically, a
    difference that still carries symbols is simplified. Any parse or evaluation failure is a
    mismatch, never a crash. Runs in the comparison worker, on expressions `_bounded` accepted.

    The parser evaluates the code it makes of the text, so it is given a namespace of its own:
    the classes its transformations write (Integer, Float, Number, Symbol, Function), the three
    names the translation writes (sqrt, pi, oo), and no built-in function. Every other name is
    then a symbol, or a product of one-letter symbols."""
    from sympy import Float, Function, Integer, Number, Symbol, oo, pi, simplify, sqrt
    from sympy.parsing.sympy_parser import (
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    transformations = standard_transformations + (implicit_multiplication_application,)
    names = {
        "Integer": Integer,
        "Float": Float,
        "Number": Number,
        "Symbol": Symbol,
        "Function": Function,
        "sqrt": sqrt,
        "pi": pi,
        "oo": oo,
    }
    try:
        left_value = parse_expr(
            left,
            transformations=transformations,
            global_dict={"__builtins__": {}, **names},
        )
        right_value = parse_expr(
            right,
            transformations=transformations,
            global_dict={"__builtins__": {}, **names},
        )
        difference = left_value - right_value
        if not difference.free_symbols:
            return abs(complex(difference.evalf(20))) <= TOLERANCE
        return bool(simplify(difference) == 0)
    except Exception:  # noqa: BLE001  a model's output is arbitrary text, never a crash
        return False


class ComparisonUnavailableError(BaseException):
    """The comparison worker cannot be started, so nothing symbolic can be compared. This is the
    scoring machine's fault and not an answer's, and it is not an Exception on purpose: the
    evaluation loop turns an Exception raised while scoring one answer into a wrong answer, and
    a machine that cannot score must end the evaluation and not mark answers wrong. Its name ends
    in "Error" so that the line the grade quotes from a failed evaluation is this one."""


class ComparisonWorker:
    """The child process that runs sympy on a model's answers, started once and kept between
    answers, since starting it costs sympy's import.

    A comparison that has not answered within COMPARISON_SECONDS is ended by killing the process,
    which a timer inside one Python process cannot do while a single long operation runs, and the
    next comparison starts a new one. The child limits its own address space, so an answer cannot
    take the scoring machine's memory. A comparison that was stopped is not equal."""

    def __init__(self) -> None:
        self.process: subprocess.Popen[bytes] | None = None
        self.lock = threading.Lock()
        self.stopped = 0  # comparisons that were ended, for the caller that wants to report them

    def start(self) -> None:
        """Start the child process when none is running. Raises ComparisonUnavailableError when
        it does not come up."""
        with self.lock:
            self._ensure_started()

    def same(self, left: str, right: str) -> bool:
        """Whether sympy finds the two expressions equal, False when it could not say in time."""
        with self.lock:
            self._ensure_started()
            request = json.dumps([left, right]).encode() + b"\n"
            try:
                self.process.stdin.write(request)
                self.process.stdin.flush()
                reply = self._read_line(COMPARISON_SECONDS)
            except OSError:
                reply = None
            if reply not in (b"1", b"0"):
                self.stopped += 1
                self._stop()
                return False
            return reply == b"1"

    def stop(self) -> None:
        """End the child process, if there is one."""
        with self.lock:
            self._stop()

    def _ensure_started(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        self._stop()
        command = [sys.executable, "-I", str(Path(__file__).resolve()), WORKER_FLAG]
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
            started = self._read_line(WORKER_START_SECONDS) == b"ready"
        except OSError:
            started = False
        if not started:
            self._stop()
            raise ComparisonUnavailableError("the comparison worker did not start")

    def _stop(self) -> None:
        process, self.process = self.process, None
        if process is None:
            return
        process.kill()
        process.wait()
        for pipe in (process.stdin, process.stdout):
            try:
                pipe.close()
            except OSError:
                pass

    def _read_line(self, seconds: float) -> bytes | None:
        """One line of the child's output without its newline, None when none came in time or
        the child closed its output."""
        descriptor = self.process.stdout.fileno()
        deadline = time.monotonic() + seconds
        received = b""
        while b"\n" not in received:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            readable, _, _ = select.select([descriptor], [], [], remaining)
            if not readable:
                return None
            chunk = os.read(descriptor, 4096)
            if not chunk:
                return None
            received += chunk
        return received.split(b"\n", 1)[0]


COMPARISONS = ComparisonWorker()
atexit.register(COMPARISONS.stop)


def run_comparison_worker() -> None:
    """The child process: one line in (two expressions as a JSON list), one line out ("1" when
    sympy finds them equal, "0" when not), until the input closes."""
    import resource

    try:
        resource.setrlimit(resource.RLIMIT_AS, (WORKER_MEMORY_BYTES, WORKER_MEMORY_BYTES))
    except (ValueError, OSError):
        pass  # a machine that cannot set the limit still has the time limit
    import sympy  # noqa: F401  loaded before the first comparison is timed

    sys.stdout.write("ready\n")
    sys.stdout.flush()
    for line in sys.stdin:
        left, right = json.loads(line)
        same = _sympy_equal(left, right)
        sys.stdout.write("1\n" if same else "0\n")
        sys.stdout.flush()


# ---- one answer against the gold -----------------------------------------------------------------


def _scalar_equivalent(left: str, right: str) -> bool:
    """One part of the model's answer (left) against the gold's (right). A gold part that is
    plainly a number is met only by a plain number of the same value: an expression that
    evaluates to it is a question restated, which an output that only repeats the problem ends
    on. Any other gold part is compared symbolically: once with each sign when it holds a
    plus-or-minus, side by side when it is an equation."""
    left = _fix_a_slash_b(left.removeprefix("+"))
    right = _fix_a_slash_b(right.removeprefix("+"))
    if left == right:
        return True
    right_value = as_number(right)
    if right_value is not None:
        left_value = as_number(left)
        if left_value is None:
            return False
        if WHOLE_NUMBER.match(left) and WHOLE_NUMBER.match(right):
            return int(left) == int(right)
        if right_value.is_integer():
            # A whole number is met by its value however it is written: the tolerance below is for
            # a decimal written for a fraction, and would let a large whole number pass for its
            # neighbour.
            return left_value == right_value
        # One part in a million of the gold, so that a small value is not met by a rounding of it.
        return abs(left_value - right_value) <= TOLERANCE * abs(right_value)

    if "\\pm" in right:
        if left.count("\\pm") != right.count("\\pm"):
            return False
        return all(
            _scalar_equivalent(left.replace("\\pm", sign), right.replace("\\pm", sign))
            for sign in "+-"
        )
    if "=" in right:
        sides, gold_sides = left.split("="), right.split("=")
        if len(sides) != len(gold_sides):
            return False
        return all(
            _scalar_equivalent(side, gold_side)
            for side, gold_side in zip(sides, gold_sides, strict=True)
        )

    left_expression, right_expression = to_expression(left), to_expression(right)
    if left_expression is None or right_expression is None:
        return False
    if left_expression == right_expression:
        return True
    if max(len(left_expression), len(right_expression)) > MAX_EXPRESSION_LENGTH:
        return False
    if not _bounded(left_expression) or not _bounded(right_expression):
        return False
    return COMPARISONS.same(left_expression, right_expression)


def _list_equivalent(left: str, right: str) -> bool:
    """Two normalised answers compared part by part: the same number of comma-separated parts,
    the same delimiters when there are several, and each part equivalent to the gold's."""
    left_opening, left_parts, left_closing = split_top_level(left)
    right_opening, right_parts, right_closing = split_top_level(right)
    if len(left_parts) != len(right_parts):
        return False
    if len(left_parts) > 1 and (left_opening, left_closing) != (right_opening, right_closing):
        return False

    return all(
        _scalar_equivalent(left_part, right_part)
        for left_part, right_part in zip(left_parts, right_parts, strict=True)
    )


def is_text_answer(gold: str) -> bool:
    """Whether the gold answer is text and nothing else: a word, a name, the letter of a choice."""
    text = gold.strip().strip("$").strip().rstrip(".")
    return TEXT_ANSWER.match(text) is not None


def _text_form(answer: str) -> str:
    """A text answer as it is compared: normalised and without one enclosing pair of brackets, so
    that "(D)", "D" and "\\textbf{(D)}" are one answer. The letter case of a word is ignored
    ("Odd"). A single letter keeps its case: a problem that offers the choice (D) may also
    write a variable d, which is not that choice."""
    text = normalise(answer)
    while _bare(text) != text:
        text = _bare(text)
    return text if len(text) == 1 else text.casefold()


def matrix_rows(answer: str) -> list[list[str]] | None:
    """The rows of an answer that is one matrix, each a list of its entries as written, None when
    the answer is not a matrix. Round and square brackets (pmatrix, bmatrix) say the same thing.
    A name and an equals sign may stand before the matrix, and a period after it."""
    text = answer.replace("\n", " ").strip()
    while text.startswith("$") and text.endswith("$") and len(text) > 1:
        text = text[1:-1].strip()

    match = MATRIX.search(text)
    if match is None:
        return None
    before, after = text[: match.start()].strip(), text[match.end() :].strip()
    if (before and not before.endswith("=")) or after not in ("", "."):
        return None

    rows = [row.strip() for row in ROW_SEPARATOR.split(match.group(1))]
    while rows and not rows[-1]:
        rows.pop()
    if not rows:
        return None
    return [[entry.strip() for entry in row.split("&")] for row in rows]


def equivalent(predicted: str, gold: str) -> bool:
    """The model's answer against the gold answer, by mathematical equivalence rather than by
    spelling."""
    gold_rows = matrix_rows(gold)
    if gold_rows is not None:
        rows = matrix_rows(predicted)
        if rows is None or [len(row) for row in rows] != [len(row) for row in gold_rows]:
            return False
        return all(
            equivalent(entry, gold_entry)
            for row, gold_row in zip(rows, gold_rows, strict=True)
            for entry, gold_entry in zip(row, gold_row, strict=True)
        )

    left, right = normalise(predicted), normalise(gold)
    if as_number(_fix_a_slash_b(_bare(right))) is not None:
        # The gold is one number, so a comma in the answer cannot separate two parts: it is a
        # thousands separator, in brackets ("(47,300)") as outside them.
        left = THOUSANDS_COMMA.sub("", left)
    if left == right or _same_with_units(predicted, gold):
        return True
    if not left or not right:
        return False
    if is_text_answer(gold):
        return _text_form(predicted) == _text_form(gold)

    left_sets, right_sets = left.split("\\cup"), right.split("\\cup")
    if len(left_sets) != len(right_sets):
        return False
    return all(
        _list_equivalent(left_set, right_set)
        for left_set, right_set in zip(left_sets, right_sets, strict=True)
    )


def _spelling(answer: str) -> str:
    """How an answer is spelled, for telling one spelling from another: normalised, without a
    leading plus sign, without every pair of brackets that encloses all of it and a period left
    inside them, and with "a/b" written as a fraction, which the normalisation does only for a
    whole answer. A plus sign and brackets around an answer change nothing in its value, so they
    do not make another spelling either."""
    text = normalise(answer)
    while True:
        stripped = _bare(text.removeprefix("+")).rstrip(".")
        if stripped == text:
            return _fix_a_slash_b(text)
        text = stripped


def _same_with_units(predicted: str, gold: str) -> bool:
    """Whether the two are one spelling when their units are kept. A unit is dropped before the
    comparison, so "18" meets "18\\mbox{ cm}^2". An answer that writes the gold's own unit in
    plain letters ("18 cm^2") is no number once normalised, and is right by this."""
    with_units = _bare(normalise(gold, keep_units=True))
    return bool(with_units) and _bare(normalise(predicted, keep_units=True)) == with_units


def same_spelling(predicted: str, gold: str) -> bool:
    """Whether the answer is written as the gold is, one enclosing pair of brackets aside, or,
    for a text gold, is the same text."""
    if is_text_answer(gold):
        return _text_form(predicted) == _text_form(gold)
    return _spelling(predicted) == _spelling(gold) or _same_with_units(predicted, gold)


def restates_problem(predicted: str, problem: str) -> bool:
    """Whether the answer is spelled as a piece of mathematics the problem itself writes between
    delimiters: a whole span, or what follows its last "=", each with or without the brackets
    that enclose it and a leading plus sign. The caller asks only about an answer that is not
    spelled as the gold is, for which this means the question was restated and not answered.

    Brackets and a leading plus are the disguises looked through, because they change no value.
    The problem's expression times one, or plus zero, is another expression and is not caught."""
    target = _spelling(predicted)
    for _, content in math_spans(problem):
        if target in (_spelling(content), _spelling(_stated(content))):
            return True
    return False


def score(item: Item, text: str) -> Verdict:
    """One item's verdict: the extracted answer against the gold, by equivalence. An equivalent
    answer in another spelling than the gold's that the problem itself writes is the question
    restated, and is wrong."""
    if item.answer is None:
        raise ValueError(f"item {item.id} has no gold answer")

    predicted = extract_answer(text)
    if predicted is None:
        return Verdict(ok=False, error_type="no_answer", error=["the output contains no answer"])

    if len(predicted) > MAX_ANSWER_CHARACTERS or not equivalent(predicted, item.answer):
        detail = f"answered {predicted[:80]}, gold {item.answer[:80]}"
        return Verdict(ok=False, error_type="wrong_answer", error=[detail])

    if not same_spelling(predicted, item.answer) and restates_problem(predicted, item.problem):
        detail = f"answered {predicted[:80]}, which the problem itself writes"
        return Verdict(ok=False, error_type="restated_problem", error=[detail])
    return Verdict(ok=True)


def gold_text(item: Item) -> str:
    """The gold answer written the way a model ends a solution to one of these problems. Scoring
    this against the item checks that the extraction and the equivalence accept the answer the
    dataset publishes."""
    return "The reasoning is left out here.\nThe answer is $\\boxed{" + str(item.answer) + "}$."


if __name__ == "__main__" and sys.argv[1:] == [WORKER_FLAG]:
    run_comparison_worker()
