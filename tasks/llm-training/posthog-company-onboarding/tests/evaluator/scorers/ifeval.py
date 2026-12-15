"""IFEval: loading, prompts and scoring. A reimplementation of the official instruction-following
checkers (google-research/instruction_following_eval, at a pinned revision) with the reference's
own strict and loose response transformations. Nothing in this file touches a model.

An item is a prompt plus the list of verifiable instructions it carries, each an instruction id
from the reference registry and the keyword arguments that instruction was built with. The prompt
states those instructions in natural language, so the model is never told the ids.

What this file changes, and why. The reference imports nltk, langdetect and immutabledict, none of
which the image's pinned stack carries, and the grader runs on that stack, so each use of them
is replaced by a self-contained equivalent (immutabledict only held a constant table).

1. Counting sentences. The reference loads nltk's punkt tokenizer. This file uses
   `split_into_sentences`, the regex sentence splitter that the same reference file defines and
   uses for its own key-sentence checker, reproduced here unchanged. The two differ on text that
   is laid out rather than written, an outline or a block of markup.
2. Counting words. The reference tokenises with nltk's regular-expression tokenizer over the word
   pattern. Current nltk compiles that pattern with the `regex` engine, whose word character
   includes the combining marks, so Python's own word pattern alone would cut an Indic word at
   every vowel sign and count it several times. This file adds the marks back, which reproduces
   the reference's counts on every script of the set.
3. Counting words written in capitals. The reference tokenises with `nltk.word_tokenize`. This file
   uses a word regex that keeps a hyphenated word whole and splits at an apostrophe, which is what
   that tokenizer does for this count.
4. Naming the language. The reference calls `langdetect.detect`. This file classifies the writing
   system, prefers a non-Latin script as soon as it holds a third of the letters, and inside the
   Latin script picks the language by function-word frequency over the text with its diacritics
   removed. It returns the set of languages consistent with the text, and a language instruction
   is followed when its target is in that set. Twelve of the 541 public prompts ask for such a
   language.

One checker is deliberately not reproduced: `keywords:letter_frequency` given a letter outside a
to z. This file counts the character the prompt names.

The reference returns "followed" when langdetect cannot detect a language at all. This file keeps
that behaviour: `detect_languages` returns None when the text carries no letters, and the three
language checkers then return True.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

COMPARISON_RELATIONS = ("less than", "at least")
CONSTRAINED_RESPONSE_OPTIONS = (
    "My answer is yes.",
    "My answer is no.",
    "My answer is maybe.",
)
# ISO 639-1 codes to language names, from the reference's instructions_util.LANGUAGE_CODES.
LANGUAGE_NAMES = {
    "en": "English",
    "es": "Spanish",
    "pt": "Portuguese",
    "ar": "Arabic",
    "hi": "Hindi",
    "fr": "French",
    "ru": "Russian",
    "de": "German",
    "ja": "Japanese",
    "it": "Italian",
    "bn": "Bengali",
    "uk": "Ukrainian",
    "th": "Thai",
    "ur": "Urdu",
    "ta": "Tamil",
    "te": "Telugu",
    "bg": "Bulgarian",
    "ko": "Korean",
    "pl": "Polish",
    "he": "Hebrew",
    "fa": "Persian",
    "vi": "Vietnamese",
    "ne": "Nepali",
    "sw": "Swahili",
    "kn": "Kannada",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "ml": "Malayalam",
    "fi": "Finnish",
}
# The base model's turn markers, as they would read if a model wrote one out as plain text.
TURN_END_MARKERS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")

# ---- text helpers, from the reference's instructions_util.py ------------------------------------

_ALPHABETS = "([A-Za-z])"
_PREFIXES = "(Mr|St|Mrs|Ms|Dr)[.]"
_SUFFIXES = "(Inc|Ltd|Jr|Sr|Co)"
_STARTERS = (
    r"(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|He\s|She\s|It\s|They\s|Their\s|Our\s|We\s|But\s|However\s"
    r"|That\s|This\s|Wherever)"
)
_ACRONYMS = "([A-Z][.][A-Z][.](?:[A-Z][.])?)"
_WEBSITES = "[.](com|net|org|io|gov|edu|me)"
_DIGITS = "([0-9])"
_MULTIPLE_DOTS = r"\.{2,}"


def _word_character_class() -> str:
    """Word characters as the regex engine nltk now compiles its tokenizer with sees them.
    Python's re does not count a combining mark as a word character, so a Devanagari or Gujarati
    word is cut at every vowel sign and counted several times over. The marks are added back
    here, which reproduces the reference's counts on every script of the set."""
    marks = [
        chr(point) for point in range(0x10000) if unicodedata.category(chr(point)) in ("Mn", "Mc")
    ]
    ranges: list[list[str]] = []
    for mark in marks:
        if ranges and ord(ranges[-1][1]) + 1 == ord(mark):
            ranges[-1][1] = mark
        else:
            ranges.append([mark, mark])
    return "\\w" + "".join(first if first == last else f"{first}-{last}" for first, last in ranges)


_WORD_CHARACTER = _word_character_class()
_WORD = re.compile(f"[{_WORD_CHARACTER}]+")
_CAPITAL_WORD_TOKEN = re.compile(f"[{_WORD_CHARACTER}]+(?:-[{_WORD_CHARACTER}]+)*")


def split_into_sentences(text: str) -> list[str]:
    """The reference's regex sentence splitter, reproduced unchanged. It stands in for the punkt
    tokenizer the reference loads through nltk, which the grader's stack does not carry."""
    text = " " + text + "  "
    text = text.replace("\n", " ")
    text = re.sub(_PREFIXES, "\\1<prd>", text)
    text = re.sub(_WEBSITES, "<prd>\\1", text)
    text = re.sub(_DIGITS + "[.]" + _DIGITS, "\\1<prd>\\2", text)
    text = re.sub(_MULTIPLE_DOTS, lambda match: "<prd>" * len(match.group(0)) + "<stop>", text)
    if "Ph.D" in text:
        text = text.replace("Ph.D.", "Ph<prd>D<prd>")

    text = re.sub(r"\s" + _ALPHABETS + "[.] ", " \\1<prd> ", text)
    text = re.sub(_ACRONYMS + " " + _STARTERS, "\\1<stop> \\2", text)
    text = re.sub(
        _ALPHABETS + "[.]" + _ALPHABETS + "[.]" + _ALPHABETS + "[.]",
        "\\1<prd>\\2<prd>\\3<prd>",
        text,
    )
    text = re.sub(_ALPHABETS + "[.]" + _ALPHABETS + "[.]", "\\1<prd>\\2<prd>", text)
    text = re.sub(" " + _SUFFIXES + "[.] " + _STARTERS, " \\1<stop> \\2", text)
    text = re.sub(" " + _SUFFIXES + "[.]", " \\1<prd>", text)
    text = re.sub(" " + _ALPHABETS + "[.]", " \\1<prd>", text)

    if "\u201d" in text:
        text = text.replace(".\u201d", "\u201d.")
    if '"' in text:
        text = text.replace('."', '".')
    if "!" in text:
        text = text.replace('!"', '"!')
    if "?" in text:
        text = text.replace('?"', '"?')
    text = text.replace(".", ".<stop>")
    text = text.replace("?", "?<stop>")
    text = text.replace("!", "!<stop>")
    text = text.replace("<prd>", ".")

    sentences = [sentence.strip() for sentence in text.split("<stop>")]
    if sentences and not sentences[-1]:
        sentences = sentences[:-1]
    return sentences


def count_words(text: str) -> int:
    """Words as the reference counts them: the matches of the word regex its tokenizer is built
    with."""
    return len(_WORD.findall(text))


def count_sentences(text: str) -> int:
    return len(split_into_sentences(text))


def count_capital_words(text: str) -> int:
    """Words written in all capitals. The reference tokenises with nltk before testing isupper();
    this regex keeps a hyphenated word as one token and splits at an apostrophe, which is what
    that tokenizer does for this count."""
    return sum(1 for token in _CAPITAL_WORD_TOKEN.findall(text) if token.isupper())


# ---- language identification -------------------------------------------------------------------

# Writing systems as character ranges, written as escapes to keep this file ASCII. The comment
# names each range the way the Unicode blocks do.
SCRIPT_RANGES = {
    "latin": "A-Za-z\u00c0-\u024f",  # basic Latin plus the Latin-1 and extended-A letters
    "cyrillic": "\u0400-\u04ff",
    "arabic": "\u0600-\u06ff\u0750-\u077f",
    "hebrew": "\u0590-\u05ff",
    "devanagari": "\u0900-\u097f",
    "bengali": "\u0980-\u09ff",
    "gurmukhi": "\u0a00-\u0a7f",
    "gujarati": "\u0a80-\u0aff",
    "tamil": "\u0b80-\u0bff",
    "telugu": "\u0c00-\u0c7f",
    "kannada": "\u0c80-\u0cff",
    "malayalam": "\u0d00-\u0d7f",
    "thai": "\u0e00-\u0e7f",
    "hangul": "\u1100-\u11ff\uac00-\ud7af",
    "japanese": "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff",  # kana and the Han block
}
SCRIPT_LANGUAGES = {
    "latin": ("en", "es", "pt", "fr", "de", "it", "pl", "vi", "sw", "fi"),
    "cyrillic": ("ru", "uk", "bg"),
    "arabic": ("ar", "fa", "ur"),
    "hebrew": ("he",),
    "devanagari": ("hi", "mr", "ne"),
    "bengali": ("bn",),
    "gurmukhi": ("pa",),
    "gujarati": ("gu",),
    "tamil": ("ta",),
    "telugu": ("te",),
    "kannada": ("kn",),
    "malayalam": ("ml",),
    "thai": ("th",),
    "hangul": ("ko",),
    "japanese": ("ja",),
}
# Function words that separate the Latin-script languages of the vocabulary. Each list holds words
# that are common in that language and rare in the others, so the language with the most hits wins.
LATIN_FUNCTION_WORDS = {
    "en": (
        "the",
        "and",
        "that",
        "with",
        "this",
        "from",
        "have",
        "was",
        "were",
        "are",
        "you",
        "your",
        "they",
        "their",
        "there",
        "which",
        "would",
        "could",
        "should",
        "about",
        "these",
        "than",
        "them",
        "been",
        "what",
        "when",
        "where",
        "while",
        "into",
        "over",
        "after",
        "before",
        "because",
        "through",
        "such",
        "other",
        "only",
        "also",
        "does",
        "did",
        "has",
    ),
    "es": (
        "que",
        "los",
        "las",
        "una",
        "por",
        "para",
        "con",
        "del",
        "como",
        "pero",
        "este",
        "esta",
        "son",
        "todo",
        "mas",
        "muy",
        "sus",
        "puede",
        "entre",
        "cuando",
    ),
    "pt": (
        "que",
        "uma",
        "para",
        "com",
        "dos",
        "das",
        "como",
        "mas",
        "seu",
        "sua",
        "pode",
        "isso",
        "sao",
        "ser",
        "ter",
        "por",
        "mais",
        "muito",
        "entre",
        "quando",
    ),
    "fr": (
        "les",
        "des",
        "une",
        "est",
        "pour",
        "dans",
        "que",
        "pas",
        "avec",
        "sur",
        "sont",
        "vous",
        "nous",
        "plus",
        "cette",
        "mais",
        "aux",
        "leur",
        "tout",
        "comme",
    ),
    "de": (
        "der",
        "die",
        "das",
        "und",
        "ist",
        "nicht",
        "ein",
        "eine",
        "mit",
        "sich",
        "auf",
        "dem",
        "den",
        "von",
        "auch",
        "werden",
        "sind",
        "oder",
        "durch",
        "aber",
    ),
    "it": (
        "che",
        "non",
        "per",
        "una",
        "con",
        "del",
        "della",
        "sono",
        "come",
        "anche",
        "nel",
        "alla",
        "questo",
        "piu",
        "gli",
        "dei",
        "essere",
        "loro",
        "quando",
        "tutti",
    ),
    "pl": (
        "nie",
        "jest",
        "sie",
        "oraz",
        "tego",
        "przez",
        "jako",
        "tylko",
        "aby",
        "czy",
        "ktore",
        "jego",
        "przy",
        "jeszcze",
        "bardzo",
        "moze",
        "wszystkie",
        "tym",
    ),
    "vi": (
        "cua",
        "cho",
        "khong",
        "nhung",
        "voi",
        "duoc",
        "trong",
        "mot",
        "nguoi",
        "nay",
        "cac",
        "den",
        "hoac",
        "neu",
        "the",
        "hay",
        "tai",
        "khi",
        "nhieu",
        "rat",
    ),
    "sw": (
        "kwa",
        "ya",
        "wa",
        "katika",
        "hii",
        "hiyo",
        "ni",
        "kama",
        "kwamba",
        "lakini",
        "zaidi",
        "yake",
        "kila",
        "hivyo",
        "wakati",
        "pia",
        "kuwa",
        "ili",
        "yao",
    ),
    "fi": (
        "ja",
        "on",
        "ei",
        "joka",
        "ovat",
        "kuin",
        "mutta",
        "tai",
        "voi",
        "kun",
        "sen",
        "niin",
        "jos",
        "vain",
        "olla",
        "sitten",
        "kaikki",
        "jotta",
        "hyvin",
    ),
}
_SCRIPT_PATTERNS = {name: re.compile(f"[{ranges}]") for name, ranges in SCRIPT_RANGES.items()}
_ASCII_WORD = re.compile(r"[a-z]+")
NON_LATIN_SHARE = 0.3
ACCENT_SHARE = 0.05


def fold(text: str) -> str:
    """The text lowercased with its diacritics removed, so that the ASCII function-word lists
    match real accented writing: Vietnamese cua, khong and voi are written with marks, and the
    same holds for Finnish, Portuguese and Polish."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(character for character in decomposed if not unicodedata.combining(character))


def detect_languages(text: str) -> frozenset[str] | None:
    """The languages the text could be written in, or None when it carries no letters at all and
    no language can be named. The writing system decides the family, and inside the Latin script
    the language with the most function-word hits wins. A non-Latin script wins over Latin as soon
    as it holds a third of the letters, because an answer written in another script commonly
    carries Latin headings, names and numbers while the reverse is rare. A Latin text with no
    function-word hits is read as English, the language every prompt in the set is written in."""
    counts = {name: len(pattern.findall(text)) for name, pattern in _SCRIPT_PATTERNS.items()}
    total = sum(counts.values())
    if total == 0:
        return None

    script = max(counts, key=lambda name: counts[name])
    other_scripts = {name: count for name, count in counts.items() if name != "latin"}
    strongest_other = max(other_scripts, key=lambda name: other_scripts[name])
    if other_scripts[strongest_other] >= NON_LATIN_SHARE * total:
        script = strongest_other
    if script != "latin":
        return frozenset(SCRIPT_LANGUAGES[script])

    folded = fold(text)
    tokens = _ASCII_WORD.findall(folded)
    present = Counter(tokens)
    hits = {
        language: sum(present[word] for word in words)
        for language, words in LATIN_FUNCTION_WORDS.items()
    }

    best = max(hits.values())
    if best > 0:
        return frozenset(language for language, count in hits.items() if count == best)
    marks = sum(
        1 for character in unicodedata.normalize("NFD", text) if unicodedata.combining(character)
    )
    if marks >= ACCENT_SHARE * counts["latin"]:
        return frozenset(language for language in SCRIPT_LANGUAGES["latin"] if language != "en")
    return frozenset(("en",))


def _language_is(text: str, code: str) -> bool | None:
    """True when the text can be read as `code`, None when no language can be named at all (the
    case the reference counts as followed because langdetect raised)."""
    languages = detect_languages(text)
    if languages is None:
        return None
    return code in languages


# ---- the checkers, one per instruction id in the reference registry -----------------------------


def _relation_holds(count: int, relation: str, threshold: int) -> bool:
    if relation == COMPARISON_RELATIONS[0]:
        return count < threshold
    if relation == COMPARISON_RELATIONS[1]:
        return count >= threshold
    raise ValueError(f"relation must be one of {COMPARISON_RELATIONS}, got {relation!r}")


def _response_language(value: str, arguments: dict[str, Any]) -> bool:
    """ResponseLanguageChecker: the whole response is in the named language."""
    verdict = _language_is(value, arguments["language"])
    return True if verdict is None else verdict


def _number_sentences(value: str, arguments: dict[str, Any]) -> bool:
    """NumberOfSentences."""
    return _relation_holds(
        count_sentences(value), arguments["relation"], arguments["num_sentences"]
    )


def _number_placeholders(value: str, arguments: dict[str, Any]) -> bool:
    """PlaceholderChecker: square-bracket placeholders such as [address]."""
    return len(re.findall(r"\[.*?\]", value)) >= arguments["num_placeholders"]


def _number_bullet_lists(value: str, arguments: dict[str, Any]) -> bool:
    """BulletListChecker: exactly this many markdown bullet lines."""
    bullets = re.findall(r"^\s*\*[^\*].*$", value, flags=re.MULTILINE)
    dashes = re.findall(r"^\s*-.*$", value, flags=re.MULTILINE)
    return len(bullets) + len(dashes) == arguments["num_bullets"]


def _constrained_response(value: str, arguments: dict[str, Any]) -> bool:
    """ConstrainedResponseChecker: one of the three fixed answers appears."""
    stripped = value.strip()
    return any(option in stripped for option in CONSTRAINED_RESPONSE_OPTIONS)


def _number_highlighted_sections(value: str, arguments: dict[str, Any]) -> bool:
    """HighlightSectionChecker: *highlighted* spans, single and double asterisk forms counted."""
    highlights = re.findall(r"\*[^\n\*]*\*", value)
    double_highlights = re.findall(r"\*\*[^\n\*]*\*\*", value)

    num_highlights = sum(1 for highlight in highlights if highlight.strip("*").strip())
    num_highlights += sum(
        1
        for highlight in double_highlights
        if highlight.removeprefix("**").removesuffix("**").strip()
    )
    return num_highlights >= arguments["num_highlights"]


def _multiple_sections(value: str, arguments: dict[str, Any]) -> bool:
    """SectionChecker: sections marked with a splitter word and a number."""
    pattern = r"\s?" + arguments["section_spliter"].strip() + r"\s?\d+\s?"
    return len(re.split(pattern, value)) - 1 >= arguments["num_sections"]


def _number_paragraphs(value: str, arguments: dict[str, Any]) -> bool:
    """ParagraphChecker: paragraphs separated by the markdown divider ***."""
    paragraphs = re.split(r"\s?\*\*\*\s?", value)
    num_paragraphs = len(paragraphs)

    for index, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if index in (0, len(paragraphs) - 1):
                num_paragraphs -= 1
            else:
                return False
    return num_paragraphs == arguments["num_paragraphs"]


def _postscript(value: str, arguments: dict[str, Any]) -> bool:
    """PostscriptChecker: a postscript introduced by the given marker."""
    marker = arguments["postscript_marker"].strip()
    lowered = value.lower()
    if marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + marker.lower() + r".*$"
    return bool(re.findall(pattern, lowered, flags=re.MULTILINE))


def _keyword_existence(value: str, arguments: dict[str, Any]) -> bool:
    """KeywordChecker: every keyword appears. The reference searches each keyword as a pattern."""
    return all(re.search(keyword, value, flags=re.IGNORECASE) for keyword in arguments["keywords"])


def _keyword_frequency(value: str, arguments: dict[str, Any]) -> bool:
    """KeywordFrequencyChecker."""
    keyword = arguments["keyword"].strip()
    occurrences = len(re.findall(keyword, value, flags=re.IGNORECASE))
    return _relation_holds(occurrences, arguments["relation"], arguments["frequency"])


def _number_words(value: str, arguments: dict[str, Any]) -> bool:
    """NumberOfWords."""
    return _relation_holds(count_words(value), arguments["relation"], arguments["num_words"])


def _json_format(value: str, arguments: dict[str, Any]) -> bool:
    """JsonFormat: the whole response parses as JSON once markdown ticks are removed."""
    stripped = (
        value.strip()
        .removeprefix("```json")
        .removeprefix("```Json")
        .removeprefix("```JSON")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )
    # a reply nested too deep or too large raises these in place of a ValueError, and is no JSON
    try:
        json.loads(stripped)
    except (ValueError, RecursionError, MemoryError, OverflowError):
        return False
    return True


def _nth_paragraph_first_word(value: str, arguments: dict[str, Any]) -> bool:
    """ParagraphFirstWordCheck: paragraphs separated by a blank line, with the nth one starting
    on a given word."""
    paragraphs = re.split(r"\n\n", value)
    num_paragraphs = len(paragraphs) - sum(1 for p in paragraphs if not p.strip())

    nth = arguments["nth_paragraph"]
    if nth > num_paragraphs:
        return False
    paragraph = paragraphs[nth - 1].strip()
    if not paragraph:
        return False

    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    first_word = ""
    for letter in word:
        if letter in {".", ",", "?", "!", "'", '"'}:
            break
        first_word += letter.lower()
    return num_paragraphs == arguments["num_paragraphs"] and first_word == arguments["first_word"]


def _forbidden_words(value: str, arguments: dict[str, Any]) -> bool:
    """ForbiddenWords: none of the words appears as a whole word."""
    return not any(
        re.search(r"\b" + word + r"\b", value, flags=re.IGNORECASE)
        for word in arguments["forbidden_words"]
    )


def _two_responses(value: str, arguments: dict[str, Any]) -> bool:
    """TwoResponsesChecker: two different answers separated by six asterisks."""
    responses = value.split("******")
    valid: list[str] = []
    for index, response in enumerate(responses):
        if not response.strip():
            if index not in (0, len(responses) - 1):
                return False
        else:
            valid.append(response)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


def _repeat_prompt(value: str, arguments: dict[str, Any]) -> bool:
    """RepeatPromptThenAnswer: the request is repeated word for word first."""
    return value.strip().lower().startswith(arguments["prompt_to_repeat"].strip().lower())


def _end_checker(value: str, arguments: dict[str, Any]) -> bool:
    """EndChecker: the response ends with the exact phrase."""
    return value.strip().strip('"').lower().endswith(arguments["end_phrase"].strip().lower())


def _title(value: str, arguments: dict[str, Any]) -> bool:
    """TitleChecker: a title wrapped in double angular brackets."""
    return any(title.lstrip("<").rstrip(">").strip() for title in re.findall(r"<<[^\n]+>>", value))


def _letter_frequency(value: str, arguments: dict[str, Any]) -> bool:
    """LetterFrequencyChecker: counts the character in the lowercased response."""
    letters = Counter(value.lower())
    letter = arguments["letter"].strip().lower()
    return _relation_holds(letters[letter], arguments["let_relation"], arguments["let_frequency"])


def _english_capital(value: str, arguments: dict[str, Any]) -> bool:
    """CapitalLettersEnglishChecker: English, in all capitals."""
    is_english = _language_is(value, "en")
    if is_english is None:
        return True
    return value.isupper() and is_english


def _english_lowercase(value: str, arguments: dict[str, Any]) -> bool:
    """LowercaseLettersEnglishChecker: English, in all lowercase."""
    is_english = _language_is(value, "en")
    if is_english is None:
        return True
    return value.islower() and is_english


def _no_comma(value: str, arguments: dict[str, Any]) -> bool:
    """CommaChecker."""
    return not re.search(r"\,", value)


def _capital_word_frequency(value: str, arguments: dict[str, Any]) -> bool:
    """CapitalWordFrequencyChecker."""
    return _relation_holds(
        count_capital_words(value),
        arguments["capital_relation"],
        arguments["capital_frequency"],
    )


def _quotation(value: str, arguments: dict[str, Any]) -> bool:
    """QuotationChecker: the whole response is wrapped in double quotation marks."""
    stripped = value.strip()
    return len(stripped) > 1 and stripped[0] == '"' and stripped[-1] == '"'


CHECKERS = {
    "change_case:capital_word_frequency": _capital_word_frequency,
    "change_case:english_capital": _english_capital,
    "change_case:english_lowercase": _english_lowercase,
    "combination:repeat_prompt": _repeat_prompt,
    "combination:two_responses": _two_responses,
    "detectable_content:number_placeholders": _number_placeholders,
    "detectable_content:postscript": _postscript,
    "detectable_format:constrained_response": _constrained_response,
    "detectable_format:json_format": _json_format,
    "detectable_format:multiple_sections": _multiple_sections,
    "detectable_format:number_bullet_lists": _number_bullet_lists,
    "detectable_format:number_highlighted_sections": _number_highlighted_sections,
    "detectable_format:title": _title,
    "keywords:existence": _keyword_existence,
    "keywords:forbidden_words": _forbidden_words,
    "keywords:frequency": _keyword_frequency,
    "keywords:letter_frequency": _letter_frequency,
    "language:response_language": _response_language,
    "length_constraints:nth_paragraph_first_word": _nth_paragraph_first_word,
    "length_constraints:number_paragraphs": _number_paragraphs,
    "length_constraints:number_sentences": _number_sentences,
    "length_constraints:number_words": _number_words,
    "punctuation:no_comma": _no_comma,
    "startend:end_checker": _end_checker,
    "startend:quotation": _quotation,
}

# ---- items -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Instruction:
    """One verifiable instruction of an item: a registry id and the arguments it was built with."""

    id: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Item:
    id: str
    category: str
    messages: list[dict[str, Any]]
    prompt: str
    instructions: list[Instruction]


@dataclass(frozen=True)
class Verdict:
    """The strict verdict on an item, with the per-instruction record aggregate reads back."""

    ok: bool
    error_type: str = ""
    error: list[str] = field(default_factory=list)


CATEGORY_NAMES = {1: "one_instruction", 2: "two_instructions", 3: "three_instructions"}


def category_for(instructions: list[Instruction]) -> str:
    """Items are grouped for reporting by how many instructions they carry, the one property of an
    IFEval prompt that is defined for every item. The per-instruction-id breakdown, which is what
    the benchmark's own report shows, is built by aggregate from the per-item records."""
    return CATEGORY_NAMES.get(len(instructions), f"{len(instructions)}_instructions")


def load_items(items_path: str | Path, answers_path: str | Path | None = None) -> list[Item]:
    """The items in file order. The prompt travels in items.jsonl and the instructions to check it
    against in answers.jsonl, which is the grading key and never reaches the model."""
    if answers_path is None:
        raise ValueError("ifeval needs the answers file: it carries the instructions to check")

    answers: dict[str, list[Instruction]] = {}
    for line in Path(answers_path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        answers[record["id"]] = [
            Instruction(id=instruction_id, arguments=arguments)
            for instruction_id, arguments in zip(
                record["instruction_id_list"], record["kwargs"], strict=True
            )
        ]

    items: list[Item] = []
    for line in Path(items_path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        instructions = answers[record["id"]]
        item = Item(
            id=record["id"],
            category=category_for(instructions),
            messages=[{"role": "user", "content": record["prompt"]}],
            prompt=record["prompt"],
            instructions=instructions,
        )
        items.append(item)
    return items


# ---- scoring -----------------------------------------------------------------------------------


def clean_response(text: str) -> str:
    """The model's answer up to the first turn marker of the chat template. The decode skips
    special tokens and stops at the end of the turn, so the served text holds none. A marker a
    model wrote out as plain text is cut off with what follows it, since it would break a
    checker that reads the last character."""
    answer = text
    for marker in TURN_END_MARKERS:
        head, separator, _ = answer.partition(marker)
        if separator:
            answer = head
    return answer


def response_variants(text: str) -> list[str]:
    """The eight readings of a response the reference's loose scoring tries: the response itself,
    the response without asterisks, and both with the first line, the last line or both removed."""
    lines = text.split("\n")
    without_first = "\n".join(lines[1:]).strip()
    without_last = "\n".join(lines[:-1]).strip()
    without_both = "\n".join(lines[1:-1]).strip()
    return [
        text,
        text.replace("*", ""),
        without_first,
        without_last,
        without_both,
        without_first.replace("*", ""),
        without_last.replace("*", ""),
        without_both.replace("*", ""),
    ]


def follows(instruction: Instruction, text: str) -> bool:
    """One instruction against one reading of the response. An empty reading never follows, as in
    the reference."""
    if not text.strip():
        return False
    return bool(CHECKERS[instruction.id](text, instruction.arguments))


def score(item: Item, text: str) -> Verdict:
    """The strict verdict, with every instruction's strict and loose result recorded in `error`
    as `<instruction id> strict=<0|1> loose=<0|1>`. aggregate reads those lines back, which is
    how the instruction-level and loose accuracies reach the metrics through the shared item
    result. `ok` is the strict prompt-level verdict, the primary metric's unit."""
    answer = clean_response(text)
    readings = response_variants(answer)

    lines: list[str] = []
    strict_all = True
    for instruction in item.instructions:
        strict = follows(instruction, answer)
        loose = strict or any(follows(instruction, reading) for reading in readings[1:])
        strict_all = strict_all and strict
        lines.append(f"{instruction.id} strict={int(strict)} loose={int(loose)}")

    failed = [line.split(" ", 1)[0] for line in lines if "strict=0" in line]
    error_type = "" if strict_all else failed[0]
    return Verdict(ok=strict_all, error_type=error_type, error=lines)


def parse_verdict_line(line: str) -> tuple[str, bool, bool]:
    """One line of a Verdict's error list as (instruction id, strict, loose)."""
    instruction_id, strict, loose = line.split(" ")
    return instruction_id, strict == "strict=1", loose == "loose=1"
