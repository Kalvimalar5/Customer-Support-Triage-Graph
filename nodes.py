"""Node functions for the customer support triage graph.

Each node receives the shared TicketState and returns only the keys it
changes. LangGraph merges those updates into the state for the next node.
"""

import json
import os
from datetime import datetime, timezone
from typing import Literal, TypedDict

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError

CONFIDENCE_THRESHOLD = 0.6
MAX_TOOL_ROUNDS = 3

ANGRY_MARKERS = [
    "furious", "ridiculous", "unacceptable", "scam", "fed up",
    "worst", "lawyer", "useless", "cancel everything",
]


class TicketState(TypedDict, total=False):
    ticket: str        # raw customer message (input)
    category: str      # billing | tech | general (from classifier)
    confidence: float  # 0-1 from classifier
    reasoning: str     # classifier's one-line explanation
    route: str         # billing | tech | general | low_conf
    angry: bool        # keyword check for hostile tone
    response: str      # reply shown to the customer
    handled_by: str    # billing | tech | general | human


class Classification(BaseModel):
    """Structured output the classifier must return."""

    category: Literal["billing", "tech", "general"]
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str


CLASSIFIER_PROMPT = """Classify this support ticket into exactly one category:
- billing: charges, refunds, invoices, plan changes
- tech: errors, bugs, login or setup problems
- general: anything else

Give a confidence score from 0 to 1 and a one-sentence reasoning."""


def looks_angry(text: str) -> bool:
    """Simple keyword check. Good enough for v1; swap for a sentiment model later."""
    lowered = text.lower()
    return any(marker in lowered for marker in ANGRY_MARKERS)


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

def classify_ticket(state: TicketState, llm) -> dict:
    ticket = state["ticket"]
    angry = looks_angry(ticket)

    # json_schema forces the local model to return the exact fields we need.
    structured = llm.with_structured_output(Classification, method="json_schema")
    try:
        result = structured.invoke([
            SystemMessage(content=CLASSIFIER_PROMPT),
            HumanMessage(content=ticket),
        ])
    except (ValidationError, OutputParserException):
        # Small local models sometimes return malformed output. Don't guess: send it to a human.
        return {"category": "general", "confidence": 0.0,
                "reasoning": "Classifier output could not be parsed.",
                "route": "low_conf", "angry": angry}

    # Low confidence overrides the category: we send it to a human instead of guessing.
    route = result.category if result.confidence >= CONFIDENCE_THRESHOLD else "low_conf"

    return {
        "category": result.category,
        "confidence": result.confidence,
        "reasoning": result.reasoning,
        "route": route,
        "angry": angry,
    }


def route_ticket(state: TicketState) -> str:
    """Conditional edge: decides which node runs next."""
    if state.get("angry") or state.get("route") == "low_conf":
        return "escalate"
    return state["route"]  # "billing" | "tech" | "general"


# ---------------------------------------------------------------------------
# Billing agent (uses tools)
# ---------------------------------------------------------------------------

@tool
def get_order(order_id: str) -> str:
    """Look up an order by its ID, for example 'ORD-1001'. Returns status, amount and date. Call this before deciding on any refund."""
    mock_orders = {
        "ORD-1001": "Paid $49.00 on 2026-11-02 for the Pro plan. Status: active.",
        "ORD-1002": "Paid $120.00 on 2026-11-18 for the Team plan. Status: active.",
    }
    return mock_orders.get(order_id.upper(), f"No order found with ID {order_id}.")


@tool
def issue_refund(order_id: str, amount: float) -> str:
    """Issue a refund for an order. Amount is in USD. Refunds over $50 are queued for manager approval instead of processed. Only call this after get_order has confirmed the order."""
    if amount > 50:
        return f"Refund of ${amount:.2f} for {order_id} queued: needs manager approval."
    return f"Refund of ${amount:.2f} for {order_id} processed."


BILLING_TOOLS = [get_order, issue_refund]
TOOL_BY_NAME = {t.name: t for t in BILLING_TOOLS}

BILLING_PROMPT = """You handle billing tickets: refunds, invoices and plan changes.
Use get_order to check an order before issuing any refund.
Never issue a refund over $50 without saying in your reply that it needs manager approval.
Reply to the customer in plain, friendly language. Do not invent order details."""


def billing_agent(state: TicketState, llm) -> dict:
    model = llm.bind_tools(BILLING_TOOLS)
    messages = [SystemMessage(content=BILLING_PROMPT), HumanMessage(content=state["ticket"])]
    response = model.invoke(messages)

    for _ in range(MAX_TOOL_ROUNDS):
        if not response.tool_calls:
            break
        messages.append(response)
        for call in response.tool_calls:
            fn = TOOL_BY_NAME.get(call["name"])
            # Models sometimes call tools that don't exist. Report it instead of crashing.
            result = fn.invoke(call["args"]) if fn else f"Unknown tool: {call['name']}"
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
        response = model.invoke(messages)

    reply = response.content or "Thanks for reaching out. A billing specialist will confirm the details shortly."
    return {"response": reply, "handled_by": "billing"}


# ---------------------------------------------------------------------------
# Tech agent (uses a knowledge base lookup)
# ---------------------------------------------------------------------------

KNOWLEDGE_BASE = {
    "login": "Use the 'Forgot password' link. If no email arrives within 5 minutes, check spam and confirm the account email address.",
    "sync": "Sign out and back in. Then check your internet connection and turn off VPN. If it still fails, clear the app cache.",
    "crash": "Update to the latest app version. If it crashes on open, reinstall the app and keep your data (it syncs from the cloud).",
}

TECH_PROMPT = """You handle technical support tickets.
Walk the customer through the specific troubleshooting steps below before suggesting escalation.
Be concrete. Do not say 'have you tried restarting' without giving the exact steps.
Use only the knowledge base excerpts provided."""


def search_kb(query: str) -> list[str]:
    """Mock knowledge base search. Replace with a real search (vector DB, Elastic, etc.) later."""
    lowered = query.lower()
    hits = [text for keyword, text in KNOWLEDGE_BASE.items() if keyword in lowered]
    return hits or ["No matching article found."]


def tech_agent(state: TicketState, llm) -> dict:
    excerpts = search_kb(state["ticket"])
    prompt = TECH_PROMPT + "\n\nKnowledge base excerpts:\n" + "\n".join(f"- {e}" for e in excerpts)
    response = llm.invoke([SystemMessage(content=prompt), HumanMessage(content=state["ticket"])])
    return {"response": response.content, "handled_by": "tech"}


# ---------------------------------------------------------------------------
# General agent
# ---------------------------------------------------------------------------

GENERAL_PROMPT = """You handle general customer support questions.
Answer briefly and kindly. If you are not sure of the answer, say a specialist will follow up."""


def general_agent(state: TicketState, llm) -> dict:
    response = llm.invoke([SystemMessage(content=GENERAL_PROMPT), HumanMessage(content=state["ticket"])])
    return {"response": response.content, "handled_by": "general"}


# ---------------------------------------------------------------------------
# Human escalation
# ---------------------------------------------------------------------------

def human_escalation(state: TicketState) -> dict:
    """Writes the ticket to a review queue. In production this could post to Slack or a dashboard."""
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "ticket": state["ticket"],
        "route": state.get("route"),
        "category": state.get("category"),
        "confidence": state.get("confidence"),
        "reasoning": state.get("reasoning"),
        "angry": state.get("angry", False),
    }
    log_path = os.getenv("ESCALATION_LOG", "escalations.jsonl")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    return {
        "response": "I've passed this to a human specialist, who will follow up with you shortly.",
        "handled_by": "human",
    }
