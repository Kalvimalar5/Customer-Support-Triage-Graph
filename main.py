"""Run support tickets through the triage graph using a local Ollama model.

Before running:
    ollama pull llama3.2      # one-time download
    ollama serve              # or just open the Ollama app; it runs in the background

Usage:
    python main.py                           # runs the sample tickets
    python main.py "I was charged twice"     # runs your own ticket(s)
"""

import os
import sys

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

from graph import build_graph

SAMPLE_TICKETS = [
    "I was charged twice this month, can you help me get one back?",
    "The app keeps saying 'sync failed' every time I open it.",
    "I want to change my plan from Pro to Team.",
    "This is ridiculous, I've been waiting a week and nobody has answered!",
    "Do you have a dark mode?",
]


def main() -> None:
    load_dotenv()
    model_name = os.getenv("MODEL", "llama3.2")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    llm = ChatOllama(model=model_name, base_url=base_url, temperature=0)

    try:
        llm.invoke("ping")  # quick check that Ollama is running and the model is pulled
    except Exception as err:
        sys.exit(
            f"Could not reach Ollama model '{model_name}' at {base_url}.\n"
            f"Start Ollama and run: ollama pull {model_name}\n"
            f"Details: {err}"
        )

    app = build_graph(llm)

    tickets = sys.argv[1:] or SAMPLE_TICKETS
    for ticket in tickets:
        result = app.invoke({"ticket": ticket})
        print("=" * 70)
        print(f"TICKET:      {ticket}")
        print(f"CATEGORY:    {result.get('category')} (confidence {result.get('confidence', 0):.2f})")
        print(f"ROUTE:       {result.get('route')}  | angry: {result.get('angry')}")
        print(f"HANDLED BY:  {result.get('handled_by')}")
        print(f"REPLY:       {result.get('response')}")


if __name__ == "__main__":
    main()
