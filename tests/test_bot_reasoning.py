"""Bot request kwargs per REASONING_STYLE, without Telegram or OpenAI installed."""

import importlib.util
import os
from pathlib import Path
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]


def load_bot(**environment):
    """Import bot.py afresh with stubbed client libraries and this environment."""
    stubs = {name: mock.MagicMock() for name in ("openai", "telegram", "telegram.ext")}
    env = {"TELEGRAM_BOT_TOKEN": "test-only", **environment}
    with mock.patch.dict("sys.modules", stubs), mock.patch.dict(os.environ, env, clear=True):
        spec = importlib.util.spec_from_file_location("bot_under_test", ROOT / "bot" / "bot.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class InklingReasoningTests(unittest.TestCase):
    def test_off_sends_none_and_on_sends_high_by_default(self):
        bot = load_bot(REASONING_STYLE="inkling")
        self.assertEqual(bot.build_request_kwargs(False, "sys"),
                         ("sys", {"chat_template_kwargs": {"reasoning_effort": "none"}}))
        self.assertEqual(bot.build_request_kwargs(True, "sys"),
                         ("sys", {"chat_template_kwargs": {"reasoning_effort": "high"}}))

    def test_effort_is_configurable_and_blank_means_default(self):
        bot = load_bot(REASONING_STYLE="inkling", REASONING_EFFORT=" medium ")
        _, body = bot.build_request_kwargs(True, "sys")
        self.assertEqual(body["chat_template_kwargs"]["reasoning_effort"], "medium")
        bot = load_bot(REASONING_STYLE="inkling", REASONING_EFFORT="")
        _, body = bot.build_request_kwargs(True, "sys")
        self.assertEqual(body["chat_template_kwargs"]["reasoning_effort"], "high")

    def test_budget_is_not_sent_to_inkling(self):
        bot = load_bot(REASONING_STYLE="inkling", REASONING_BUDGET="1024")
        _, body = bot.build_request_kwargs(True, "sys")
        self.assertNotIn("reasoning_budget", body)


class MistralReasoningTests(unittest.TestCase):
    def test_off_sends_low_and_on_sends_high_by_default(self):
        bot = load_bot(REASONING_STYLE="mistral")
        self.assertEqual(bot.build_request_kwargs(False, "sys"),
                         ("sys", {"reasoning_effort": "low"}))
        self.assertEqual(bot.build_request_kwargs(True, "sys"),
                         ("sys", {"reasoning_effort": "high"}))

    def test_max_is_accepted_and_unsupported_values_fall_back_to_high(self):
        bot = load_bot(REASONING_STYLE="mistral", REASONING_EFFORT="max")
        self.assertEqual(bot.build_request_kwargs(True, "sys")[1], {"reasoning_effort": "max"})
        for effort in ("medium", "none", "xhigh"):
            with self.subTest(effort=effort):
                bot = load_bot(REASONING_STYLE="mistral", REASONING_EFFORT=effort)
                self.assertEqual(bot.build_request_kwargs(True, "sys")[1],
                                 {"reasoning_effort": "high"})
                self.assertEqual(bot.build_request_kwargs(False, "sys")[1],
                                 {"reasoning_effort": "low"})

    def test_no_chat_template_kwargs_or_budget(self):
        bot = load_bot(REASONING_STYLE="mistral", REASONING_BUDGET="1024")
        for on in (False, True):
            _, body = bot.build_request_kwargs(on, "sys")
            self.assertEqual(set(body), {"reasoning_effort"})


class ExistingStylesTests(unittest.TestCase):
    def test_nemotron3_is_unchanged(self):
        bot = load_bot(REASONING_STYLE="nemotron3", REASONING_BUDGET="1024")
        self.assertEqual(bot.build_request_kwargs(True, "sys"), (
            "sys", {"chat_template_kwargs": {"enable_thinking": True},
                    "reasoning_budget": 1024}))

    def test_directive_and_none_are_unchanged(self):
        bot = load_bot(REASONING_STYLE="directive")
        self.assertEqual(bot.build_request_kwargs(False, "sys"),
                         ("detailed thinking off\n\nsys", {}))
        bot = load_bot(REASONING_STYLE="none")
        self.assertEqual(bot.build_request_kwargs(True, "sys"), ("sys", {}))


if __name__ == "__main__":
    unittest.main()
