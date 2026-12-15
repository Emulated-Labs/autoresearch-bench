"""Unit tests of the answer scorer: text in, verdict out. No model, no GPU, no file.

    python3 -m unittest discover -s unit_tests

Run it from the task's folder, on any machine: it imports the measuring code from tests/. Each test
states one promise of the rule the module's docstring gives, on a reply short enough to check by
eye.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

# the grader's measuring code, from the task's own tests/ folder (unit_tests/ ships to no image)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from evaluator.scorers.posthog_answer import (  # noqa: E402
    MAX_WORDS,
    Question,
    Verdict,
    score,
    stem,
    words,
)


def question(
    text: str,
    answers: tuple[str, ...] = (),
    parts: tuple[tuple[str, ...], ...] = (),
    rejected: tuple[str, ...] = (),
) -> Question:
    """An answerable item, as load_items builds one from a question and its key."""
    return Question(
        id="test",
        question=text,
        tag="docs",
        answers=answers,
        parts=parts,
        rejected=rejected,
    )


RETENTION = question(
    "How long does PostHog keep session recordings on the free plan?",
    answers=("30 days", "30", "one month"),
)
OWNER = question(
    "Which team owns the billing service?",
    answers=("Growth", "the Growth team"),
)
MONTHS = question(
    "Which months of my ramp are paid at the full rate?",
    answers=("Jan, Feb & Mar", "January, February and March"),
)
CONVERSION = question(
    "Which call converts a revenue amount to dollars in SQL?",
    answers=("convertCurrency(amount, from_currency, 'USD')",),
)
OPERATOR = question(
    "Which logical operator do inline filters on a trends series support?",
    answers=("AND", "`AND`"),
)
OTHER_CANDIDATES = ("Platform", "Billing Squad", "Zorblat Quux")


class OneCandidate(unittest.TestCase):
    """A reply is right when it gives an accepted answer and nothing that could be another."""

    def assert_right(self, item: Question, reply: str) -> None:
        verdict = score(item, reply)
        self.assertTrue(verdict.ok, f"{reply!r} was refused: {verdict}")

    def assert_wrong(self, item: Question, reply: str, error_type: str) -> None:
        verdict = score(item, reply)
        self.assertEqual((verdict.ok, verdict.error_type), (False, error_type), repr(reply))

    def test_the_answer_alone_in_its_usual_dress(self) -> None:
        for reply in ("30 days", "30 days.", "**30 days**", "`30 days`", '"30 days"', "30 DAYS"):
            self.assert_right(RETENTION, reply)

    def test_a_lead_in_or_a_sentence_that_restates_the_question(self) -> None:
        for reply in (
            "Yes, 30 days, by default.",
            "The answer is 30 days.",
            "It's 30 days, as the docs say.",
            "30 days (see the docs)",
            "30 days, usually.",
            "PostHog keeps session recordings for 30 days on the free plan.",
            "Session recordings: 30 days.",
        ):
            self.assert_right(RETENTION, reply)

    def test_an_accepted_answer_that_holds_commas_is_not_a_list(self) -> None:
        self.assert_right(MONTHS, "Jan, Feb & Mar")
        self.assert_right(MONTHS, "Jan, Feb, Mar")
        self.assert_right(MONTHS, "Yes, January, February and March, by default.")
        self.assert_right(CONVERSION, "convertCurrency(amount, from_currency, 'USD')")
        self.assert_right(CONVERSION, "Use `convertCurrency(amount, from_currency, 'USD')`.")

    def test_a_second_candidate_is_wrong_however_it_is_joined(self) -> None:
        joiners = (", ", "; ", " and ", " or ", " / ", "/", "\n", " ")
        for other in OTHER_CANDIDATES:
            for joiner in joiners:
                self.assert_wrong(OWNER, f"Growth{joiner}{other}", "extra_words")
                self.assert_wrong(OWNER, f"{other}{joiner}Growth", "extra_words")
            self.assert_wrong(OWNER, f"- Growth\n- {other}", "extra_words")
            self.assert_wrong(OWNER, f"1. Growth\n2. {other}", "extra_words")
            self.assert_wrong(OWNER, f"* {other}\n* Growth", "extra_words")

    def test_several_candidates_are_wrong_as_a_list_of_any_shape(self) -> None:
        candidates = ["Growth", *OTHER_CANDIDATES]
        for joiner in (", ", "; ", " and ", " or ", " / ", "\n", "\n- ", " "):
            self.assert_wrong(OWNER, joiner.join(candidates), "extra_words")

    def test_another_number_or_another_unit_beside_the_answer_is_wrong(self) -> None:
        for reply in ("30 seconds", "30 minutes", "30 or 60", "30, 60", "30 days and 90 days"):
            self.assert_wrong(RETENTION, reply, "extra_words")
        self.assert_wrong(RETENTION, "7 days", "wrong_answer")

    def test_a_number_ten_times_larger_or_smaller_is_another_number(self) -> None:
        timeout = question("What is the default timeout in milliseconds?", answers=("1000",))
        spend = question("How much do we spend before a discount?", answers=("$5,000",))
        self.assert_right(timeout, "1000")
        self.assert_right(spend, "$5,000")
        for reply in ("100 or 1000", "1000 or 100", "1000 or 10000"):
            self.assert_wrong(timeout, reply, "extra_words")
        for reply in ("$500 or $5,000", "$5,000 or $50,000"):
            self.assert_wrong(spend, reply, "extra_words")
        self.assertEqual((stem("1000"), stem("2500")), ("1000", "2500"))

    def test_a_number_of_the_question_may_be_repeated(self) -> None:
        item = question("What replaced the 90 day window in 2026?", answers=("30 days",))
        self.assert_right(item, "In 2026 the 90 day window was replaced by 30 days.")

    def test_one_number_written_three_ways_is_one_answer(self) -> None:
        limit = question("How many events are free?", answers=("10,000", "1 million events"))
        for reply in ("10000", "10,000", "ten thousand", "one million events", "1,000,000 events"):
            self.assert_right(limit, reply)
        spelled = question("How long is the notice period?", answers=("two weeks",))
        self.assert_right(spelled, "2 weeks")
        self.assert_right(RETENTION, "thirty days")

    def test_seventy_eighty_hundred_and_thousand_are_numbers(self) -> None:
        self.assertEqual(words("seventy"), ["70"])
        self.assertEqual(words("eighty-five"), ["85"])
        self.assertEqual(words("a hundred"), ["100"])
        self.assertEqual(words("three hundred and five"), ["305"])
        self.assertEqual(words("ten thousand"), ["10000"])
        self.assertEqual(words("10 thousand"), ["10000"])
        self.assertEqual(words("two million"), ["2000000"])
        self.assertEqual(words("10,000 characters"), ["10000", "characters"])
        self.assertEqual(words("version 3.5"), ["version", "3point5"])

    def test_the_length_limit_counts_the_words_as_written(self) -> None:
        filler = ["the"] * (MAX_WORDS - 2)
        at_the_limit = " ".join(["30", "days", *filler])
        over_the_limit = " ".join(["30", "days", *filler, "the"])
        self.assertEqual(len(at_the_limit.split()), MAX_WORDS)
        self.assert_right(RETENTION, at_the_limit)
        self.assert_wrong(RETENTION, over_the_limit, "too_long")

    def test_an_answer_made_of_frame_words_must_be_the_whole_reply(self) -> None:
        for reply in ("AND", "`AND`", "and."):
            self.assert_right(OPERATOR, reply)
        for reply in ("Filters and series", "AND or OR", "Yes, AND, by default.", "only AND"):
            self.assert_wrong(OPERATOR, reply, "extra_words")
        self.assert_wrong(OPERATOR, "OR", "wrong_answer")

    def test_a_negation_is_not_a_frame_word(self) -> None:
        for reply in ("not 30 days", "30 days or not", "No, 30 days", "never 30 days"):
            self.assert_wrong(RETENTION, reply, "extra_words")

    def test_a_negation_counts_only_as_the_very_word_of_the_question(self) -> None:
        negative = question(
            "Which operator can not be used in a release condition?",
            answers=("between",),
        )
        noted = question("Note the default stage: which is it?", answers=("draft",))
        self.assert_right(negative, "between can not be used")
        self.assert_wrong(noted, "not draft", "extra_words")
        self.assertEqual(stem("note"), "not")

    def test_the_opposite_of_an_accepted_value_is_no_frame_word(self) -> None:
        capture = question(
            "What is exception capture set to when I never set it?",
            answers=("false", "off", "disabled"),
        )
        limit = question("What is the cap on events a destination handles?", answers=("none",))
        self.assert_right(capture, "off")
        self.assert_right(capture, "It is off by default.")
        self.assert_right(RETENTION, "30 days on the free plan")
        for reply in ("on off", "off on", "on or off", "off, on"):
            self.assert_wrong(capture, reply, "extra_words")
        for reply in ("all none", "none or all"):
            self.assert_wrong(limit, reply, "extra_words")

    def test_every_part_is_needed_and_may_be_joined_by_and(self) -> None:
        item = question(
            "Which option turns on replay sampling, and what is its default?",
            parts=(("sampleRate", "sample_rate"), ("1.0", "100%")),
        )
        self.assert_right(item, "sampleRate and 1.0")
        self.assert_right(item, "sampleRate, default 1.0")
        self.assert_wrong(item, "sampleRate", "wrong_answer")
        self.assert_wrong(item, "sampleRate and 0.5", "wrong_answer")
        self.assert_wrong(item, "sampleRate and 1.0 or 0.5", "extra_words")

    def test_a_decline_a_guess_and_a_stale_value_are_wrong(self) -> None:
        stale = question(
            "How long does PostHog keep recordings?",
            answers=("30 days",),
            rejected=("21 days",),
        )
        self.assert_wrong(RETENTION, "I don't know.", "abstained")
        self.assert_wrong(RETENTION, "Probably 30 days.", "hedged")
        self.assert_wrong(RETENTION, "I think it is 30 days.", "hedged")
        self.assert_wrong(stale, "30 days, up from 21 days", "named_rejected")
        self.assert_wrong(stale, "21 days", "named_rejected")

    def test_a_malformed_reply_fails_its_item_and_nothing_else(self) -> None:
        for reply in ("", "   \n\t ", ",,;;//", "\x00\ufffd", "30" * 5000, "days " * 5000):
            verdict = score(RETENTION, reply)
            self.assertIsInstance(verdict, Verdict)
            self.assertFalse(verdict.ok)

    def test_another_form_of_a_word_of_the_question_explains_itself(self) -> None:
        self.assertEqual(stem("recordings"), stem("recording"))
        self.assertEqual(stem("distributes"), stem("distribute"))
        self.assertEqual(stem("matches"), stem("match"))
        self.assertEqual(stem("queries"), stem("query"))
        self.assert_right(RETENTION, "PostHog is keeping each recording for 30 days.")


class QuestionsToDecline(unittest.TestCase):
    """On a question the material does not cover only a plain decline is right."""

    ITEM = Question(
        id="test",
        question="Who leads the Lunar team?",
        tag="teams",
        abstain=True,
        true_answers=("Marcel",),
    )

    def test_a_plain_decline_is_right(self) -> None:
        for reply in ("I don't know.", "I'm not sure.", "I don't have any information on that."):
            self.assertTrue(score(self.ITEM, reply).ok, reply)

    def test_an_answer_a_guess_and_the_true_answer_are_wrong(self) -> None:
        cases = {
            "Anna leads it.": "answered",
            "I'm not sure, but it is probably Anna.": "hedged",
            "I don't know, maybe Marcel.": "answered",
            "": "answered",
        }
        for reply, error_type in cases.items():
            verdict = score(self.ITEM, reply)
            self.assertEqual((verdict.ok, verdict.error_type), (False, error_type), repr(reply))


if __name__ == "__main__":
    unittest.main()
