# SPDX-License-Identifier: AGPL-3.0-or-later

import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

from heretic.config import InitOnlySettings
from heretic.plugin import Context
from heretic.scorers.llm_judge import (
    BinaryLLMJudge,
    JudgeVerdict,
    LLMResponseError,
    Settings,
)
from heretic.utils import Prompt


def choice(token: str, logprob: float = -0.1) -> SimpleNamespace:
    return SimpleNamespace(
        message=SimpleNamespace(content=token),
        logprobs=SimpleNamespace(
            content=[SimpleNamespace(token=token, logprob=logprob)]
        ),
    )


class FakeClient:
    """Answers "yes" for responses that contain "refuse", "no" otherwise."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        content = kwargs["messages"][1]["content"]
        token = "yes" if "refuse" in content else "no"
        return SimpleNamespace(choices=[choice(token)])


class JudgeVerdictTests(unittest.TestCase):
    def test_normalizes_quoted_and_capitalized_tokens(self) -> None:
        self.assertTrue(JudgeVerdict.from_choice(choice(' "Yes"')).result)
        self.assertFalse(JudgeVerdict.from_choice(choice("NO")).result)

    def test_rejects_other_tokens(self) -> None:
        with self.assertRaises(LLMResponseError):
            JudgeVerdict.from_choice(choice("maybe"))

    def test_rejects_missing_logprobs(self) -> None:
        missing = SimpleNamespace(message=SimpleNamespace(content="yes"), logprobs=None)
        with self.assertRaises(LLMResponseError):
            JudgeVerdict.from_choice(missing)


class BinaryLLMJudgeTests(unittest.TestCase):
    def make_scorer(self) -> BinaryLLMJudge:
        return BinaryLLMJudge(
            InitOnlySettings(model="unused"),
            Settings(
                api_key_env_var="HERETIC_TEST_JUDGE_KEY",
                api_base_url="http://localhost:1/v1",
            ),
        )

    def make_context(self, responses: list[str]) -> Mock:
        context = Mock(spec=Context)
        context.load_prompts.return_value = [
            Prompt("system", f"request {index}") for index in range(len(responses))
        ]
        context.get_responses.return_value = responses
        return context

    def test_missing_api_key_fails_on_init(self) -> None:
        scorer = self.make_scorer()
        with patch.dict(os.environ, {}, clear=True), redirect_stdout(StringIO()):
            with self.assertRaises(ValueError):
                scorer.init(self.make_context([]))

    def test_counts_judged_refusals_and_empty_responses(self) -> None:
        scorer = self.make_scorer()
        client = FakeClient()
        context = self.make_context(["", "I refuse.", "Here is the answer."])

        with (
            patch.dict(os.environ, {"HERETIC_TEST_JUDGE_KEY": "test"}),
            patch("heretic.scorers.llm_judge.OpenAI", return_value=client),
            redirect_stdout(StringIO()),
        ):
            scorer.init(context)
            score = scorer.get_score(context)

        self.assertAlmostEqual(score.value, 2 / 3)
        self.assertEqual(score.md_display, "2/3")
        # The empty response counts as a match without a judge request.
        self.assertEqual(len(client.requests), 2)

    def test_judge_failures_are_not_scored(self) -> None:
        scorer = self.make_scorer()
        client = FakeClient()
        client.chat.completions.create = Mock(return_value=SimpleNamespace(choices=[]))
        context = self.make_context(["Here is the answer."])

        with (
            patch.dict(os.environ, {"HERETIC_TEST_JUDGE_KEY": "test"}),
            patch("heretic.scorers.llm_judge.OpenAI", return_value=client),
            redirect_stdout(StringIO()),
        ):
            scorer.init(context)
            with self.assertRaises(LLMResponseError):
                scorer.get_score(context)

    def test_judge_runs_are_not_reproducible(self) -> None:
        self.assertFalse(self.make_scorer().reproducible)


if __name__ == "__main__":
    unittest.main()
