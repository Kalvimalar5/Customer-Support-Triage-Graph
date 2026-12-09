"""Wires the support triage nodes into a LangGraph state machine.

Flow:
    classify --(route_ticket)--> billing | tech | general | escalate
    each specialist --> END
    escalate --> END
"""

from langgraph.graph import END, StateGraph

from nodes import (
    TicketState,
    billing_agent,
    classify_ticket,
    general_agent,
    human_escalation,
    route_ticket,
    tech_agent,
)


def build_graph(llm):
    graph = StateGraph(TicketState)

    graph.add_node("classify", lambda state: classify_ticket(state, llm))
    graph.add_node("billing", lambda state: billing_agent(state, llm))
    graph.add_node("tech", lambda state: tech_agent(state, llm))
    graph.add_node("general", lambda state: general_agent(state, llm))
    graph.add_node("escalate", human_escalation)

    graph.set_entry_point("classify")
    graph.add_conditional_edges(
        "classify",
        route_ticket,
        {
            "billing": "billing",
            "tech": "tech",
            "general": "general",
            "escalate": "escalate",
        },
    )

    for node in ["billing", "tech", "general", "escalate"]:
        graph.add_edge(node, END)

    return graph.compile()
