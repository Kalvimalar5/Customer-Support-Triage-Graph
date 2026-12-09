"""Offline tests. They use a fake LLM, so no API key or network is needed.

Run from the project folder:
    python -m unittest discover tests
"""

import json
import os
import sys
import tempfile
import unittest

from langchain_core.messages import AIMessage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph import build_graph  # noqa: E402
from nodes import issue_refund, route_ticket  # noqa: E402


class _Structured:
    def __init__(self, result):
        self.result = result

    def invoke(self, messages):
        return self.result


class FakeLLM:
    """Stands in for a local Ollama model. Returns scripted classifications and replies."""

    def __init__(self, category="billing", confidence=0.9, reply="Sorry about that.", tool_script=None):
        self.category = category
        self.confidence = confidence
        self.reply = reply
        self.tool_script = list(tool_script or [])

    def with_structured_output(self, schema, method=None, **kwargs):
        return _Structured(schema(category=self.category, confidence=self.confidence, reasoning="test"))

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if self.tool_script:
            return self.tool_script.pop(0)
        return AIMessage(content=self.reply)


class TriageGraphTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.log_path = os.path.join(self.tmpdir, "escalations.jsonl")
        os.environ["ESCALATION_LOG"] = self.log_path

    def tearDown(self):
        os.environ.pop("ESCALATION_LOG", None)

    def run_ticket(self, llm, ticket):
        return build_graph(llm).invoke({"ticket": ticket})

    def test_billing_ticket_goes_to_billing_agent(self):
        result = self.run_ticket(FakeLLM(category="billing"), "I was charged twice this month")
        self.assertEqual(result["handled_by"], "billing")

    def test_tech_ticket_goes_to_tech_agent(self):
        result = self.run_ticket(FakeLLM(category="tech"), "The app keeps saying sync failed")
        self.assertEqual(result["handled_by"], "tech")

    def test_general_ticket_goes_to_general_agent(self):
        result = self.run_ticket(FakeLLM(category="general"), "Do you have a dark mode?")
        self.assertEqual(result["handled_by"], "general")

    def test_low_confidence_escalates_to_human(self):
        result = self.run_ticket(FakeLLM(category="billing", confidence=0.4), "hmm, not sure what this is")
        self.assertEqual(result["handled_by"], "human")
        with open(self.log_path, encoding="utf-8") as f:
            record = json.loads(f.readline())
        self.assertEqual(record["route"], "low_conf")

    def test_angry_customer_escalates_even_when_confident(self):
        result = self.run_ticket(
            FakeLLM(category="billing", confidence=0.95),
            "This is ridiculous, I want my money back now",
        )
        self.assertEqual(result["handled_by"], "human")
        self.assertTrue(result["angry"])

    def test_route_ticket_maps_states_correctly(self):
        self.assertEqual(route_ticket({"route": "billing", "angry": False}), "billing")
        self.assertEqual(route_ticket({"route": "tech", "angry": False}), "tech")
        self.assertEqual(route_ticket({"route": "low_conf", "angry": False}), "escalate")
        self.assertEqual(route_ticket({"route": "billing", "angry": True}), "escalate")

    def test_hallucinated_tool_name_does_not_crash(self):
        script = [
            AIMessage(content="", tool_calls=[{"name": "delete_account", "args": {}, "id": "c1"}]),
            AIMessage(content="Let me look into this for you."),
        ]
        result = self.run_ticket(FakeLLM(category="billing", tool_script=script), "Close my account")
        self.assertEqual(result["handled_by"], "billing")
        self.assertEqual(result["response"], "Let me look into this for you.")

    def test_billing_tool_call_runs_and_reply_comes_back(self):
        script = [
            AIMessage(content="", tool_calls=[{"name": "get_order", "args": {"order_id": "ORD-1001"}, "id": "c1"}]),
            AIMessage(content="I can see your order ORD-1001. I've started the refund."),
        ]
        result = self.run_ticket(FakeLLM(category="billing", tool_script=script), "Refund order ORD-1001")
        self.assertIn("ORD-1001", result["response"])


class RefundToolTests(unittest.TestCase):
    def test_refund_over_50_needs_approval(self):
        out = issue_refund.invoke({"order_id": "ORD-1002", "amount": 80.0})
        self.assertIn("manager approval", out)

    def test_refund_under_50_is_processed(self):
        out = issue_refund.invoke({"order_id": "ORD-1001", "amount": 20.0})
        self.assertIn("processed", out)


if __name__ == "__main__":
    unittest.main()
