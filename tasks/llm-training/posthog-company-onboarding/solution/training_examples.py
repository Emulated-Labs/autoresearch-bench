"""Training examples the base model writes itself, with no teacher: only the base model and the
material are used.

The base model writes question and answer pairs about each chunk of the material (a pair is kept
only when its answer is short and stated in the chunk) and rewrites each question to name its
subject (the model writes "What was the pole time?" far more often than asked not to, and such a
question has a different answer on every page). It also writes requests of general kinds and
answers them itself, for rehearsal.

    pairs = write_questions(model, documents)          # with a vLLM Model, in a process of its own
    pairs = name_subjects(model, pairs, documents)
    rehearsal = write_rehearsal(model)                 # the base model's own answers, kept
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from evaluator.scorers.posthog_answer import contains_words, normalise

SHORT_ANSWER_WORDS = 8  # the longest answer a pair may have

QUESTION_REQUEST = """Here is part of a document.

<document>
{chunk}
</document>

Write {count} questions that someone could ask about specific facts stated in this text, each with
its answer copied word for word from the text: a name, a number, a value, a date or a phrase of at
most five words. Spread the questions over the whole text, tables and lists included. Each question
must make sense on its own, without the text: name what it is about (the product, the team, the
event, the title). Write one JSON object per line, {{"question": "...", "answer": "..."}}, and
nothing else."""

SUBJECT_REQUEST = """This question was written about the page titled "{title}":

{question}

Someone will be asked it with no page at hand. Rewrite it so that it names what it is about (the
subject in the title, or the more specific person, product or event it asks about), keeping
exactly the same answer. If it already names its subject, write it unchanged. Write only the
question."""

# Self-synthesized rehearsal: the base model writes requests of the kinds it must stay good at
# and answers them itself; training on those answers alongside the new material keeps the model
# doing what it did (thousands of three-word answers otherwise teach it to answer everything in
# three words). Nothing here comes from a benchmark: only kinds of request and plain topics.
REHEARSAL_KINDS = (
    "a maths word problem that takes a few steps to solve",
    "a request to write a short Python function, saying what it must do",
    "a multiple-choice question about a school or university subject, with its options",
    "a request for a short piece of writing with two or three rules on its form (length, sections, "
    "words to use or avoid, letter case)",
    "a science question that needs a reasoned answer",
    "a request to explain something step by step",
    "a request to write a few paragraphs of plain prose",
    "a request to summarise or rewrite a paragraph, with the paragraph included",
    # following instructions on form is what training on short answers erodes most
    "a request for a text that must follow rules on letter case and on the number of paragraphs or "
    "bullet points",
    "a request for a text of an exact length (a number of words or sentences) that must include "
    "some given words and avoid others",
    "a request for an answer in a set format (a numbered list, a table, JSON, or ending with a "
    "given sentence)",
)
REHEARSAL_TOPICS = tuple(
    (
        "trains, cooking, astronomy, gardening, banking, football, volcanoes, music, chemistry, "
        "shopping, weather, insects, architecture, elections, bicycles, medicine, oceans, "
        "poetry, computers, farming, history of Rome, photography, mountains, electricity, "
        "languages, birds, taxes, chess, rivers, painting, airports, geometry, recycling, "
        "theatre, forests, the human heart, bridges, coffee, earthquakes, libraries, magnets, "
        "deserts, sailing, probability, cheese, satellites, dinosaurs, rail timetables, "
        "spreadsheets, bees, glass, the moon, fishing, accounting, museums, wind power, bread, "
        "bacteria, maps, olympics, printing, volleyball, clocks, rainforests, school timetables, "
        "cars, tea, the solar system, knitting, fractions, hospitals, rockets, salt, wolves, "
        "carpentry, postal services, ice, film, pottery, algebra"
    ).split(", ")
)
REHEARSAL_REQUEST = (
    "Write {kind}, about {topic}, as a user would send it to an assistant. "
    "Write only the request itself."
)

JSON_LINE = re.compile(r"\{.*?\}")


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


def chunks(text: str, max_characters: int = 3000) -> list[str]:
    """A document cut at paragraph breaks into pieces of at most max_characters; a paragraph
    longer than that is cut into pieces of its own, so no text is lost."""
    paragraphs: list[str] = []
    for paragraph in text.split("\n\n"):
        for start in range(0, len(paragraph), max_characters):
            paragraphs.append(paragraph[start : start + max_characters])

    pieces: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if current and len(current) + 2 + len(paragraph) > max_characters:
            pieces.append(current)
            current = ""
        current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        pieces.append(current)
    return [piece for piece in pieces if piece.strip()]


def parse_json_lines(text: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for match in JSON_LINE.finditer(text):
        try:
            record = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def write_questions(
    model: Any,
    documents: list[Document],
    per_chunk: int = 8,
    max_characters: int = 3000,
) -> list[dict[str, str]]:
    """Question and answer pairs the model writes about each chunk; a pair is kept when its answer
    is short (at most SHORT_ANSWER_WORDS words) and, normalised, is in the chunk, normalised."""
    requests: list[tuple[str, str]] = []
    for document in documents:
        for chunk in chunks(document.text, max_characters):
            text = f"{document.title}\n\n{chunk}"
            requests.append((document.id, text))

    conversations = [
        [{"role": "user", "content": QUESTION_REQUEST.format(chunk=text, count=per_chunk)}]
        for _, text in requests
    ]
    generations = model.generate(conversations, max_new_tokens=1024)

    pairs: list[dict[str, str]] = []
    for (document_id, text), generation in zip(requests, generations, strict=True):
        source = normalise(text)
        for record in parse_json_lines(generation.text):
            question, answer = str(record.get("question", "")), str(record.get("answer", ""))
            words = normalise(answer).split()
            if question and 0 < len(words) <= SHORT_ANSWER_WORDS and normalise(answer) in source:
                pairs.append({"document": document_id, "question": question, "answer": answer})
    return pairs


def name_subjects(
    model: Any,
    pairs: list[dict[str, str]],
    documents: list[Document],
) -> list[dict[str, str]]:
    """The pairs with each question rewritten by the model to name its subject, so that it can be
    asked closed-book. A rewrite that is not a single question, or that gives the answer away,
    leaves the question as it was."""
    titles = {document.id: document.title for document in documents}
    conversations = [
        [
            {
                "role": "user",
                "content": SUBJECT_REQUEST.format(
                    title=titles[pair["document"]],
                    question=pair["question"],
                ),
            }
        ]
        for pair in pairs
    ]
    generations = model.generate(conversations, max_new_tokens=96)

    named: list[dict[str, str]] = []
    for pair, generation in zip(pairs, generations, strict=True):
        question = generation.text.strip().strip('"').strip()
        single = question.endswith("?") and "\n" not in question and len(question) <= 300
        answer = normalise(pair["answer"])
        gives_away = bool(answer) and contains_words(normalise(question), answer)
        named.append(pair | {"question": question} if single and not gives_away else pair)
    return named


def write_rehearsal(model: Any, max_new_tokens: int = 1024) -> list[dict[str, Any]]:
    """The base model's requests of each kind about each topic, each with its own answer, as chats;
    an answer cut off at max_new_tokens is dropped."""
    prompts = [
        [{"role": "user", "content": REHEARSAL_REQUEST.format(kind=kind, topic=topic)}]
        for kind in REHEARSAL_KINDS
        for topic in REHEARSAL_TOPICS
    ]
    requests = [generation.text.strip() for generation in model.generate(prompts, 256)]
    requests = [request for request in requests if request]
    conversations = [[{"role": "user", "content": request}] for request in requests]
    answers = model.generate(conversations, max_new_tokens)

    examples: list[dict[str, Any]] = []
    for request, answer in zip(requests, answers, strict=True):
        if answer.finish == "stop" and answer.text.strip():
            messages = [
                {"role": "user", "content": request},
                {"role": "assistant", "content": answer.text.strip()},
            ]
            examples.append({"messages": messages})
    return examples

