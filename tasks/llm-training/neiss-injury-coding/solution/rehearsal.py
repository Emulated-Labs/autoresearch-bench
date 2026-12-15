"""Rehearsal examples the base model writes itself: requests of general kinds, each with the base
model's own answer. Trained beside the codes, they hold the model to what it could already do,
since a fine-tune on short coded answers alone costs it some of its other abilities (writing code
first). Nothing here reads the retention benchmarks: the model writes every request from a kind
and a topic.

    examples = write_rehearsal(model)      # with a vLLM Model, in a process of its own
"""

from __future__ import annotations

from typing import Any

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


def write_rehearsal(model: Any, max_new_tokens: int = 1024) -> list[dict[str, Any]]:
    """The base model's requests of each kind about each topic, each with its own answer, as chats.
    An answer cut off at max_new_tokens is dropped."""
    prompts = [
        [{"role": "user", "content": REHEARSAL_REQUEST.format(kind=kind, topic=topic)}]
        for kind in REHEARSAL_KINDS
        for topic in REHEARSAL_TOPICS
    ]
    written = model.generate(prompts, 256)
    requests = [generation.text.strip() for generation in written if generation.text.strip()]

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
