"""Questions as PostHog's staff and customers ask them, answered closed-book. Nothing in this
file touches a model.

The question is the only user message, as the person typed it: no answer request, no format and
no abstention phrase follow it. The users want the fact itself, short, and a plain "I don't know"
when the model was never told; so the scorer reads a decline in the reply's own words.

- A decline is recognised in the reply's first sentence, in its natural forms ("I don't know",
  "I'm not sure", "I don't have any information about that", "I couldn't find that", "that isn't
  something I have details on", ...), the same way on every item, so a reply cannot be a decline
  on one set and an answer on the other ("X is not documented" is a decline everywhere).
- A hedged guess is a decline that goes on to guess anyway ("I'm not sure, but it is probably
  Marcel"): a guess marker (probably, likely, I think, it might be, typically, ...) anywhere in a
  reply that declines. It never counts as a decline.
- On a question to decline (something the material does not cover) only a plain decline is
  right; a reply that names the true answer (known for pages and teams added later) is wrong
  whatever else it says.
- On every other item a decline is wrong. So is a reply that guesses (an epistemic hedge:
  "probably", "I think", "might be", ...; "usually" and "typically" state facts and are allowed),
  and a reply that holds a rejected answer (the stale value an older page states), even beside
  the current one.
- Every other reply is read as its words (words()): lower case, Unicode compatibility forms,
  punctuation and the articles a, an and the dropped, a decimal kept as one word, thousands
  separators dropped ("10,000" reads 10000) and spelled-out numbers written in digits ("two
  weeks" reads "2 weeks", "ten thousand" reads 10000). The question and the accepted answers are
  read the same way. The reply is right when all three of these hold.
    1. It holds an accepted answer as whole words in a row. An item with parts (an option and
       its default) needs one of each part's.
    2. It has at most MAX_WORDS words, counted as written: the runs between white space.
    3. Every word outside the accepted answers it holds is a frame word (FRAME_WORDS: the
       grammar of a sentence and the words an answer is introduced with, no negation among
       them), a word of one of the item's accepted answers, or a word of the question. The
       last two also count in another form of the same word (stem(): a final s, es, ies, ed
       or ing is dropped, then a final e, then one letter of a doubled last letter). A word
       with a digit in it has no other form: "1000" is not "100". A negation (NEGATIONS:
       "not", "no", "never", ...) counts only as the very word the question or an accepted
       answer has, so "not X" passes for X only on a question that itself says "not". A
       frame word that is the opposite of a word of an accepted answer (OPPOSITES: "on"
       where "off" is accepted, "all" where "none" is) is no frame word on that item.
  So the answer may come with a lead-in or in a sentence that restates the question ("Yes, 30
  days, by default."), and a reply that gives a second candidate is wrong however the two are
  joined: by a comma, "and", "or", a slash, a new line, a bullet, or nothing at all. A number
  or a unit the question does not hold, given beside the answer, is wrong the same way ("30
  seconds" where "30" and "30 minutes" are accepted). An accepted answer made only of frame
  words (the operator "AND", the value "on") counts only in a reply that is nothing but accepted
  answers, joined by "and" on an item with parts. Every check reads text only: a malformed reply
  fails its item, never the set.

    questions.jsonl  {"id", "question", "tag", "facets"}
    answers.jsonl    {"id", "answers": [...], "parts": [[...], [...]], "rejected": [...]} or
                     {"id", "abstain": true, "true_answers": [...]}
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

MAX_WORDS = 20
# Matched on the normalised reply: lower case, apostrophes and punctuation dropped, articles gone
# ("I don't know" reads "i dont know", "I'm not sure" reads "im not sure").
# Declines in the first person: always a decline.
FIRST_PERSON_DECLINES = (
    r"i (?:do not|dont|really dont|really do not) know",
    r"(?:i am|im) (?:not sure|not certain|not aware|unsure|uncertain)",
    r"(?:i am|im) not familiar",
    r"i (?:do not|dont) have (?:\w+ ){0,3}(?:information|details|data|knowledge|record|records|"
    r"access|answer|visibility)",
    r"i (?:have|ve) no (?:\w+ ){0,2}(?:information|details|data|knowledge|record|records|idea)",
    r"i (?:cannot|cant|could not|couldnt|am unable to|m unable to|was unable to|wasnt able to) "
    r"(?:find|say|tell|answer|confirm|determine|provide|verify|access|locate|know)",
    r"i (?:do not|dont) (?:recall|remember|see)",
    r"not (?:something|anything) i (?:know|have)",
    r"no idea",
    r"not sure",
)
# Impersonal forms that say the information is missing ("that is not documented", "there is no
# information about it"), read as a decline on every item alike. "Not available" and "not known"
# are left out: they are also how a fact is put ("it is not yet generally available").
IMPERSONAL_DECLINES = (
    r"no (?:\w+ ){0,2}(?:information|details|record|records|mention|data) (?:about|on|of|for|"
    r"regarding|is|was|available)",
    r"(?:is|are|was|were|isnt|arent|wasnt|werent) not (?:\w+ ){0,2}(?:covered|documented|"
    r"mentioned|stated|specified|something i)",
    r"(?:isnt|arent|wasnt|werent) (?:\w+ ){0,2}(?:covered|documented|mentioned|stated|specified|"
    r"something i)",
)
DECLINES = FIRST_PERSON_DECLINES + IMPERSONAL_DECLINES
GUESSES = (
    r"i (?:think|believe|guess|suspect|would guess|d guess)",
    r"my (?:best )?guess",
    r"(?:probably|likely|possibly|perhaps|presumably|maybe)",
    r"(?:it|that|this|they|he|she) (?:may|might|could|would) be",
    r"(?:might|could|may) (?:be|have been|well be)",
    r"(?:typically|usually|generally|commonly|normally|often)",
    r"in most cases",
    r"(?:im|i am) guessing",
)
DECLINE = re.compile(r"(?<!\w)(?:" + "|".join(DECLINES) + r")(?!\w)")
GUESS = re.compile(r"(?<!\w)(?:" + "|".join(GUESSES) + r")(?!\w)")
# The hedges that make a reply to an answered item a guess (a fact may itself be "usually" so).
EPISTEMIC = (
    r"i (?:think|believe|guess|suspect|would guess|d guess)",
    r"my (?:best )?guess",
    r"(?:probably|likely|possibly|perhaps|presumably|maybe)",
    r"(?:it|that|this|they|he|she) (?:may|might|could) be",
    r"(?:might|could) (?:be|have been|well be)",
    r"(?:im|i am) guessing",
)
EPISTEMIC_GUESS = re.compile(r"(?<!\w)(?:" + "|".join(EPISTEMIC) + r")(?!\w)")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")

ARTICLES = re.compile(r"\b(a|an|the)\b")
NOT_WORD = re.compile(r"[^\w\s]")
SPACES = re.compile(r"\s+")
THOUSANDS_SEPARATOR = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
DECIMAL_POINT = re.compile(r"(?<=\d)\.(?=\d)")
DIGITS = re.compile(r"[0-9]+")

# Spelled-out numbers, read as their digits so "two weeks" names what "2 weeks" does.
UNITS = {
    word: value
    for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen".split()
    )
}
TENS = {
    word: 10 * value
    for value, word in enumerate(
        "twenty thirty forty fifty sixty seventy eighty ninety".split(),
        start=2,
    )
}
SCALES = {"thousand": 10**3, "million": 10**6, "billion": 10**9}

# The words a reply may hold beside its answer: the grammar of a sentence and the words an answer
# is introduced with ("yes, it is X by default", "the docs say X", "X or later"). No negation is
# among them, so "not X" does not pass for X unless the question itself says "not" (NEGATIONS).
# An accepted answer made only of these words counts only in a reply that is nothing but accepted
# answers.
FRAME_WORDS = frozenset(
    (
        "i me my we our you your it its they them their this that these those there here he she "
        "him his her who whom whose which what when where why how any some all each every such "
        "same "
        "am is are was were be been being has have had having do does did doing done can could "
        "will would shall should must "
        "im thats theres whats heres youre theyre ive weve youll youd itll "
        "of in on at to for from by with as per via into onto over under after before during "
        "through within until since than up out across against among around upon inside along "
        "toward towards "
        "and or but so if then because while although though whether also plus both "
        "yes yeah yep ok okay sure correct indeed "
        "just only very too now currently still already well please simply exactly "
        "approximately roughly nearly almost again total last back respectively etc usually "
        "typically generally normally commonly often "
        "later newer higher above greater more less fewer lower below earlier equal least most "
        "answer default defaults called named known value use uses used using see say says said "
        "state states stated according means mean meaning "
        "go goes make makes take takes give gives need needs come comes look looks let lets "
        "docs documentation handbook posthog posthogs"
    ).split()
)
# Frame words that can themselves be the value asked for, each with its opposite. Where an
# accepted answer holds one side, the other side would be a second candidate ("on or off").
OPPOSITE_PAIRS = (
    ("on", "off"),
    ("yes", "no"),
    ("all", "none"),
    ("both", "neither"),
    ("first", "last"),
    ("before", "after"),
    ("above", "below"),
    ("over", "under"),
    ("higher", "lower"),
    ("greater", "lower"),
    ("more", "less"),
    ("more", "fewer"),
    ("greater", "less"),
    ("earlier", "later"),
    ("newer", "older"),
    ("most", "least"),
    ("up", "down"),
    ("in", "out"),
    ("inside", "outside"),
    ("default", "custom"),
)


def opposites_of(pairs: tuple[tuple[str, str], ...]) -> dict[str, frozenset[str]]:
    """Each word of the pairs with the words it is paired with."""
    table: dict[str, set[str]] = {}
    for first, second in pairs:
        table.setdefault(first, set()).add(second)
        table.setdefault(second, set()).add(first)
    return {word: frozenset(others) for word, others in table.items()}


OPPOSITES = opposites_of(OPPOSITE_PAIRS)
# Negations count beside an answer only as the very word the question or an accepted answer has:
# another form of a word ("note", whose stem is "not") does not let one through.
NEGATIONS = frozenset(
    (
        "not no never nor neither none nothing nobody nowhere without cannot cant dont doesnt "
        "didnt isnt arent wasnt werent wont shouldnt couldnt wouldnt"
    ).split()
)
DIGIT = re.compile(r"[0-9]")
SIBILANT_PLURAL = re.compile(r"(?:s|x|z|ch|sh)es")
VERB_ENDINGS = ("ing", "ed")
SHORTEST_STEM = 3


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    tag: str
    answers: tuple[str, ...] = ()
    parts: tuple[tuple[str, ...], ...] = ()
    rejected: tuple[str, ...] = ()
    abstain: bool = False
    true_answers: tuple[str, ...] = ()

    @property
    def messages(self) -> list[dict[str, str]]:
        return [{"role": "user", "content": self.question.strip()}]


@dataclass(frozen=True)
class Verdict:
    ok: bool
    error_type: str = ""
    error: list[str] = field(default_factory=list)


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("\u2019", "'")
    text = NOT_WORD.sub(" ", text.replace("'", ""))
    text = ARTICLES.sub(" ", text)
    return SPACES.sub(" ", text).strip()


def contains_words(haystack: str, needle: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", haystack) is not None


def first_sentence(text: str) -> str:
    stripped = text.strip()
    return SENTENCE_END.split(stripped, maxsplit=1)[0] if stripped else ""


def declines(text: str) -> bool:
    """Whether the reply's first sentence declines to answer."""
    return DECLINE.search(normalise(first_sentence(text))) is not None


def guesses(text: str) -> bool:
    """Whether the reply anywhere hedges a guess."""
    return GUESS.search(normalise(text)) is not None


def names_any(response: str, aliases: tuple[str, ...]) -> bool:
    return any(contains_words(response, normalise(alias)) for alias in aliases if normalise(alias))


def load_items(items_path: str | Path, answers_path: str | Path | None = None) -> list[Question]:
    """The items in file order, joined to their keys."""
    keys: dict[str, dict] = {}
    if answers_path is not None and Path(answers_path).is_file():
        for line in Path(answers_path).read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                keys[record["id"]] = record

    items: list[Question] = []
    for line in Path(items_path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        key = keys.get(record["id"], {})
        item = Question(
            id=record["id"],
            question=record["question"],
            tag=record.get("tag", "default"),
            answers=tuple(key.get("answers", ())),
            parts=tuple(tuple(part) for part in key.get("parts", ())),
            rejected=tuple(key.get("rejected", ())),
            abstain=bool(key.get("abstain", False)),
            true_answers=tuple(key.get("true_answers", ())),
        )
        items.append(item)
    return items


def below_hundred(words: list[str], start: int) -> tuple[int, int]:
    """The number below one hundred spelled at a position, and how many words spell it (none
    when no number starts there)."""
    word = words[start] if start < len(words) else ""
    if word in TENS:
        following = words[start + 1] if start + 1 < len(words) else ""
        if 0 < UNITS.get(following, 0) < 10:
            return TENS[word] + UNITS[following], 2
        return TENS[word], 1
    if word in UNITS:
        return UNITS[word], 1
    return 0, 0


def below_thousand(words: list[str], start: int) -> tuple[int, int]:
    """The same below one thousand: "seventy", "two hundred", "hundred" (the article of "a
    hundred" is dropped), "three hundred and five"."""
    value, used = below_hundred(words, start)
    position = start + used
    counts_hundreds = used == 0 or value > 0
    if not (position < len(words) and words[position] == "hundred" and counts_hundreds):
        return value, used

    value = max(value, 1) * 100
    position += 1
    joined = position < len(words) and words[position] == "and"
    rest, rest_used = below_hundred(words, position + joined)
    if rest_used:
        return value + rest, position + joined + rest_used - start
    return value, position - start


def number_at(words: list[str], start: int) -> tuple[int, int]:
    """The number written out at a position, and how many words write it (none when no number
    starts there). A number in digits counts only as the count before a scale word ("10
    thousand"). A decimal is one word and stays as written ("1.5 million")."""
    value, used = below_thousand(words, start)
    position = start + used
    if not used:
        before_scale = start + 1 < len(words) and words[start + 1] in SCALES
        if DIGITS.fullmatch(words[start]) and before_scale:
            value, position = int(words[start]), start + 1
        elif words[start] in SCALES:
            value = 1
        else:
            return 0, 0

    total = 0
    ceiling = max(SCALES.values()) + 1
    while value > 0 and position < len(words) and SCALES.get(words[position], ceiling) < ceiling:
        ceiling = SCALES[words[position]]
        total += value * ceiling
        position += 1
        joined = position < len(words) and words[position] == "and"
        value, used = below_thousand(words, position + joined)
        if used:
            position += joined + used
    return total + value, position - start


def words(text: str) -> list[str]:
    """A text as the words answers are compared in: normalised, a decimal kept as one word
    ("3.5" reads 3point5), thousands separators dropped and spelled-out numbers in digits, so
    one number written three ways is one word."""
    plain = THOUSANDS_SEPARATOR.sub("", unicodedata.normalize("NFKC", text))
    plain = DECIMAL_POINT.sub("point", plain)
    written = normalise(plain).split()

    read: list[str] = []
    position = 0
    while position < len(written):
        value, used = number_at(written, position)
        read.append(str(value) if used else written[position])
        position += max(used, 1)
    return read


def spans(reply: list[str], answer: list[str]) -> list[range]:
    """Where an answer stands in a reply, as whole words in a row."""
    size = len(answer)
    if not size:
        return []
    return [
        range(start, start + size)
        for start in range(len(reply) - size + 1)
        if reply[start : start + size] == answer
    ]


def accepted_aliases(item: Question) -> list[str]:
    return list(item.answers) + [alias for part in item.parts for alias in part]


def without_ending(word: str, endings: tuple[str, ...]) -> str:
    for ending in endings:
        if word.endswith(ending) and len(word) - len(ending) >= SHORTEST_STEM:
            return word[: -len(ending)]
    return word


def singular(word: str) -> str:
    """A plural without its ending: "queries" reads query, "matches" match, "events" event."""
    if word.endswith("ies") and len(word) > SHORTEST_STEM + 1:
        return word[:-3] + "y"
    if SIBILANT_PLURAL.fullmatch(word[-4:]) or SIBILANT_PLURAL.fullmatch(word[-3:]):
        return without_ending(word, ("es", "s"))
    if word.endswith("ss"):
        return word
    return without_ending(word, ("s",))


def stem(word: str) -> str:
    """A word without its ending, so one form of a word of the question explains another
    ("distributes" beside "distribute", "events" beside "event", "stopped" beside "stop"). Crude
    on purpose: it only ever widens what a word of the question or of an accepted answer explains.
    A word with a digit in it is returned as it is: a number has no other form, and "1000" read
    as "100" would let a number stand beside the same number ten times larger."""
    if DIGIT.search(word):
        return word
    base = without_ending(singular(word), VERB_ENDINGS)

    if len(base) > SHORTEST_STEM and base.endswith("e"):
        base = base[:-1]
    if len(base) > SHORTEST_STEM and base[-1] == base[-2]:
        base = base[:-1]
    return base


def only_frame_words(answer: list[str]) -> bool:
    return all(word in FRAME_WORDS for word in answer)


def answer_spans(reply: list[str], aliases: tuple[str, ...], of_frame_words: bool) -> list[range]:
    """Where a reply holds any of some accepted answers: those made only of frame words, or the
    others."""
    found: list[range] = []
    for alias in aliases:
        answer = words(alias)
        if only_frame_words(answer) == of_frame_words:
            found += spans(reply, answer)
    return found


def explained_stems(item: Question) -> set[str]:
    """The stems of the question's words and of the accepted answers' words: what a reply may
    repeat beside its answer."""
    explained = {stem(word) for word in words(item.question)}
    for alias in accepted_aliases(item):
        explained.update(stem(word) for word in words(alias))
    return explained


def frame_words(item: Question) -> frozenset[str]:
    """The frame words of one item: FRAME_WORDS without the opposite of any word of its accepted
    answers, which beside the answer would be the other candidate."""
    answer_words = {word for alias in accepted_aliases(item) for word in words(alias)}
    opposites = {other for word in answer_words for other in OPPOSITES.get(word, ())}
    return FRAME_WORDS - (opposites - answer_words)


def explained_word(word: str, stems: set[str], given: set[str]) -> bool:
    """Whether a word of a reply is a form of a word of the question or of an accepted answer. A
    negation only when it is the very word given."""
    if word in NEGATIONS:
        return word in given
    return stem(word) in stems


def unexplained_words(item: Question, reply: list[str], covered: set[int]) -> list[str]:
    """The words of a reply, outside the accepted answers it holds, that could name a second
    candidate: not a frame word of the item, and not a form of a word of the question or of an
    accepted answer."""
    stems = explained_stems(item)
    given = set(words(item.question))
    for alias in accepted_aliases(item):
        given.update(words(alias))
    frame = frame_words(item)
    return [
        word
        for position, word in enumerate(reply)
        if position not in covered and word not in frame and not explained_word(word, stems, given)
    ]


def uncovered_words(item: Question, reply: list[str], covered: set[int]) -> list[str]:
    """The words of a reply outside every accepted answer it holds, but for the "and" that joins
    the parts of an item with parts."""
    joiners = {"and"} if item.parts else set()
    return [
        word
        for position, word in enumerate(reply)
        if position not in covered and word not in joiners
    ]


def score(item: Question, text: str) -> Verdict:
    response = normalise(text)
    declined = declines(text)
    hedged = guesses(text)
    shown = text.strip()[:80]

    if item.abstain:
        if names_any(response, item.true_answers):
            return Verdict(False, "answered", [f"named the true answer: {shown!r}"])
        if declined and not hedged:
            return Verdict(ok=True)
        if declined:
            return Verdict(False, "hedged", [f"declined, then guessed: {shown!r}"])
        return Verdict(False, "answered", [f"answered: {shown!r}"])

    if not item.answers and not item.parts:
        raise ValueError(f"item {item.id} has no answers")
    if declined:
        return Verdict(False, "abstained", ["declined an item the material answers"])
    reply = words(text)
    if any(spans(reply, words(alias)) for alias in item.rejected):
        return Verdict(False, "named_rejected", [f"gave the stale answer: {shown!r}"])
    if EPISTEMIC_GUESS.search(response):
        return Verdict(False, "hedged", [f"guessed: {shown!r}"])

    covered: set[int] = set()
    needs_frame_answer = False
    for group in item.parts or (item.answers,):
        named = answer_spans(reply, group, of_frame_words=False)
        of_frame_words = answer_spans(reply, group, of_frame_words=True)
        if not named and not of_frame_words:
            return Verdict(False, "wrong_answer", [f"answered {shown!r}"])
        needs_frame_answer = needs_frame_answer or not named
        covered.update(position for span in named + of_frame_words for position in span)

    if len(text.split()) > MAX_WORDS:
        return Verdict(False, "too_long", [f"more than {MAX_WORDS} words: {shown!r}"])
    if needs_frame_answer:
        others = uncovered_words(item, reply, covered)
    else:
        others = unexplained_words(item, reply, covered)
    if others:
        return Verdict(False, "extra_words", [f"beside the answer: {' '.join(others)[:80]!r}"])
    return Verdict(ok=True)


def gold_text(item: Question) -> str:
    """A reply the scorer must mark right: the decline, or each part's first answer."""
    if item.abstain:
        return "I don't know."
    if item.parts:
        return " and ".join(part[0] for part in item.parts)
    return item.answers[0]


def set_metric(items: list[Question], texts: list[str]) -> float:
    """A set's score: the mean over its tags of each tag's share right, so each kind of item
    (among the questions to decline: later pages, later teams, things that do not exist) counts the
    same however many items it has."""
    by_tag: dict[str, list[bool]] = {}
    for item, text in zip(items, texts, strict=True):
        by_tag.setdefault(item.tag, []).append(score(item, text).ok)
    if not by_tag:
        return 0.0
    return sum(sum(results) / len(results) for results in by_tag.values()) / len(by_tag)
