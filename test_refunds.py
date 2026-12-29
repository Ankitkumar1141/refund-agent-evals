import os
import unittest
from datetime import date
from unittest.mock import patch

from agent.models import ENDPOINT, MODEL, chat_model
from agent.objects import PurchaseItem
from agent.tools import TOOLS, calculate_right_refund, issue_refund_ticket, refund_total


class RefundTests(unittest.TestCase):
    def test_inclusive_window(self):
        book = [PurchaseItem(name="book")]
        for day in (date(2026, 10, 5), date(2026, 11, 4)):
            self.assertEqual(refund_total("user123", book, day), 23)
        for day in (date(2026, 10, 4), date(2026, 11, 5)):
            with self.assertRaises(ValueError):
                refund_total("user123", book, day)

    def test_rejections(self):
        for user, names, amount in [
            ("unknown", ["book"], 23), ("user123", [], 0),
            ("user123", ["book", "book"], 46), ("user123", ["hat"], 12),
            ("user129", ["folder"], 6), ("user126", ["water_bottle"], 18),
            ("user126", ["backpack", "water_bottle"], 63),
        ]:
            with self.subTest(names=names):
                args = {"user": user, "items": [{"name": n} for n in names]}
                self.assertIn("rejected", calculate_right_refund.invoke(args))
                self.assertIn("No ticket", issue_refund_ticket.invoke(dict(args, refund_amount=amount)))

    def test_tampered_amount(self):
        for amount in (-1, 0, 30):
            result = issue_refund_ticket.invoke(
                {"user": "user123", "items": [{"name": "book"}], "refund_amount": amount}
            )
            self.assertIn("No ticket", result)

    def test_expected_calls(self):
        from evaluations.dataset import dataset

        tools = {tool.name: tool for tool in TOOLS}
        self.assertEqual(len(dataset.goldens), 8)
        tickets = []
        for case in dataset.goldens:
            for call in case.expected_tools:
                result = tools[call.name].invoke(call.input_parameters)
                if call.name == "issue_refund_ticket":
                    tickets.append(result)
        self.assertEqual(tickets, [f"Simulated refund ticket issued for ${n}." for n in [30, 23, 45]])

    @patch.dict(os.environ, NVIDIA_API_KEY="offline-test")
    def test_nvidia_models(self):
        from evaluations.eval_all import build_metrics

        model = chat_model()
        self.assertEqual(model.openai_api_base, ENDPOINT)
        self.assertEqual(model.model_name, MODEL)
        traces, singles = build_metrics()
        self.assertEqual((len(traces), len(singles)), (4, 3))
        for metric in traces + singles:
            self.assertEqual(metric.model.get_model_name(), MODEL)
            self.assertEqual(metric.model.model.openai_api_base, ENDPOINT)

    @patch.dict(os.environ, NVIDIA_API_KEY="")
    def test_missing_credentials(self):
        with self.assertRaisesRegex(ValueError, "NVIDIA_API_KEY"):
            chat_model()

    @patch.dict(os.environ, NVIDIA_API_KEY="")
    def test_dashboard_without_key(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file("app.py").run(timeout=60)
        self.assertFalse(app.exception)
        self.assertTrue(app.chat_input[0].disabled)
        self.assertEqual([m.value for m in app.metric], ["8", "7", "4"])

    @patch.dict(os.environ, NVIDIA_API_KEY="offline-test")
    def test_chat_trace_and_reset(self):
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult
        from langchain_openai import ChatOpenAI
        from streamlit.testing.v1 import AppTest

        def reply(name, args):
            msg = AIMessage(content="", tool_calls=[{"id": name, "name": name, "args": args}])
            return ChatResult(generations=[ChatGeneration(message=msg)])

        replies = [
            reply("get_user_purchase_history", {"user": "user123"}),
            reply("Answer", {"answer": "You bought a book and a pen.", "conversation": False}),
        ]
        with patch.object(ChatOpenAI, "_generate", side_effect=replies):
            app = AppTest.from_file("app.py").run(timeout=60)
            app.chat_input[0].set_value("I am user123. What did I buy?").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.expander[0].label, "1 · get_user_purchase_history")
            self.assertEqual(len(app.chat_message), 2)
            next(b for b in app.button if b.label == "New conversation").click().run()
            self.assertEqual(len(app.chat_message), 0)

    @patch.dict(os.environ, NVIDIA_API_KEY="offline-test")
    def test_judge_schema(self):
        import asyncio
        from deepeval.metrics.g_eval.schema import ReasonScore
        from evaluations.model import eval_model
        from langchain_core.messages import AIMessage
        from langchain_openai import ChatOpenAI

        message = AIMessage(content='{"reason":"Correct amount","score":9}')
        with patch.object(ChatOpenAI, "invoke", return_value=message):
            result = eval_model.generate_with_schema("Grade", schema=ReasonScore)
        with patch.object(ChatOpenAI, "ainvoke", return_value=message):
            async_result = asyncio.run(eval_model.a_generate_with_schema("Grade", schema=ReasonScore))
        self.assertEqual(result.score, 9)
        self.assertEqual(result, async_result)

    @patch.dict(os.environ, NVIDIA_API_KEY="offline-test")
    def test_timeout_settings(self):
        from agent.models import NEMOTRON, GLM
        for name in (NEMOTRON, GLM):
            model = chat_model(name)
            self.assertEqual(model.model_name, name)
            for client in (model.root_client, model.root_async_client):
                self.assertEqual(client.timeout, 45)
                self.assertEqual(client.max_retries, 0)

    @patch.dict(os.environ, NVIDIA_API_KEY="offline-test")
    def test_switch_and_timeout(self):
        from agent.models import GLM, NEMOTRON
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file("app.py", default_timeout=60).run()
        other = GLM if MODEL == NEMOTRON else NEMOTRON
        app.sidebar.selectbox[0].select(other).run()
        with patch("agent.agent.build_agent") as build:
            build.return_value.invoke.side_effect = TimeoutError()
            app.chat_input[0].set_value("I am user123. What did I buy?").run()
            build.assert_called_once_with(other)
            build.return_value.invoke.assert_called_once()
            self.assertIn("timed out", app.error[0].value)
            self.assertFalse(app.exception)

    @patch.dict(os.environ, NVIDIA_API_KEY="offline-test")
    def test_judge_timeout_keeps_next_case(self):
        from contextlib import chdir, redirect_stdout
        from io import StringIO
        from tempfile import TemporaryDirectory
        from deepeval.dataset import EvaluationDataset
        from deepeval.metrics.task_completion.schema import TaskAndOutcome, TaskCompletionVerdict
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult
        from langchain_openai import ChatOpenAI
        from evaluations import eval_all
        from evaluations.model import eval_model

        self.assertEqual(eval_model.model.root_client.timeout, 120)
        self.assertEqual(eval_model.model.root_client.max_retries, 1)
        sample = EvaluationDataset(goldens=eval_all.dataset.goldens[:2])
        reply = AIMessage(content="", tool_calls=[{
            "id": "reply", "name": "Answer",
            "args": {"answer": "Refund issued.", "conversation": False},
        }])
        output = ChatResult(generations=[ChatGeneration(message=reply)])
        summary = TaskAndOutcome(task="Refund", outcome="Issued")
        verdicts = [summary, TimeoutError("Judge timed out"), summary,
                    TaskCompletionVerdict(verdict=1, reason="Completed")]
        with (
            TemporaryDirectory() as folder, chdir(folder),
            patch.object(eval_all, "dataset", sample),
            patch.object(ChatOpenAI, "_generate", return_value=output) as agent_call,
            patch.object(eval_model, "generate_with_schema", side_effect=verdicts) as judge_call,
            redirect_stdout(StringIO()),
            self.assertRaisesRegex(SystemExit, "1/2 scores available"),
        ):
            eval_all.main("task_completion")
        self.assertEqual(agent_call.call_count, 2)
        self.assertEqual(judge_call.call_count, 4)
