"# Customer Support Triage Graph"

A LangGraph state machine that reads an incoming support ticket, classifies it, routes it to a specialist agent, and escalates to a human when it is unsure or the customer is angry.

## Architecture

```
            ┌──────────┐
 ticket ──► │ classify │  scores category + confidence
            └────┬─────┘
                 │ route_ticket()
     ┌─────────┬─┴────────┬────────────┐
     ▼         ▼          ▼            ▼
┌─────────┐┌────────┐┌─────────┐┌────────────┐
│ billing ││  tech  ││ general ││  escalate  │◄── low confidence
│ (tools) ││  (KB)  ││  (LLM)  ││            │◄── angry customer
└────┬────┘└───┬────┘└────┬────┘└─────┬──────┘
     └─────────┴──────────┴───────────┘
                   ▼
                  END
```

Every node writes its result to one shared state object (`TicketState`), so each step can see what the previous step decided.

## Files

```
system-02-support-triage/
├── nodes.py          # state, classifier, billing/tech/general agents, escalation
├── graph.py          # wires nodes and conditional edges together
├── main.py           # loads .env, runs tickets through the graph
├── tests/
│   └── test_triage.py  # offline tests with a fake LLM (no API key needed)
├── requirements.txt
└── .env.example   # MODEL, OLLAMA_BASE_URL, ESCALATION_LOG
```

## Run it locally with Ollama (no API key)

This project uses a local model, `llama3.2`, through [Ollama](https://ollama.com). Nothing is sent to the internet.

**1. Install Ollama** from https://ollama.com and open it (it runs in the background).

**2. Download the model** (one time, about 2 GB):

```bash
ollama pull llama3.2
```

**3. Set up the project** (in VS Code, open a terminal in the project folder):

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # Windows: copy .env.example .env
```

**4. Run the tests** (no model needed):

```bash
python -m unittest discover tests
```

**5. Run the tickets** (needs Ollama running):

```bash
python main.py                                   # 5 sample tickets
python main.py "I was charged twice this month"  # your own ticket
```

If you see "Could not reach Ollama", check that Ollama is open and that you ran `ollama pull llama3.2`.

Escalated tickets are appended to `escalations.jsonl` for a human to review.

**Tip for VS Code:** pick the `venv` interpreter with `Ctrl+Shift+P` → "Python: Select Interpreter", then you can run `main.py` with the Run button.

## Design decisions

- **Structured classifier output.** The classifier returns a Pydantic model using `json_schema` mode, not free text. A free-text label like "Billing." would fail the conditional-edge lookup. If a small local model still returns malformed output, the ticket goes to a human.
- **Low confidence goes to a human.** If confidence is below 0.6, the ticket escalates instead of being guessed. A wrong automatic answer costs more than a short wait.
- **Anger check runs before specialist routing.** An angry customer skips the bot even when the category is clear.
- **Bounded tool loop.** The billing agent can make at most 3 rounds of tool calls, so a confused model cannot loop forever.
- **Unknown tool names are reported, not crashed on.** Models sometimes invent tools. The graph returns an error message to the model and keeps going.
- **Refunds over $50 need approval.** The tool queues them rather than processing them, and the prompt asks the agent to say so.

## What's mocked

The order lookup, refund API, knowledge base and escalation queue are local stand-ins. Replace them with your real systems (Stripe or your billing API, a vector store or Elastic, Slack or a ticketing tool) when you connect this to something real.

## Next steps

- **Persist state with a checkpointer (SQLite).** This lets an escalated ticket resume where it left off. It is the "level-up" idea from the guide.
- **Add a general-purpose sentiment model** in place of the keyword list.
- **Replace the mock knowledge base** with real retrieval and measure how often the tech agent answers without escalating.

## Resume bullet

> Designed a LangGraph-based support triage system with conditional routing across 3 specialist agents and automatic human escalation for low-confidence or hostile tickets. Covered by offline tests using a fake LLM.

Once you've run it on realistic tickets, replace the last sentence with a measured number, such as "reduced average first-response time by X% across N test tickets."
