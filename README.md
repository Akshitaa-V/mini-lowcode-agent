# Mini Low-Code Agent — Topic/Trigger/Knowledge-Grounding Architecture

A small, fully offline Python implementation of the core architecture used by
low-code AI agent builders (e.g. Microsoft Copilot Studio, SiemensGPT-style
enterprise assistants): **trigger → topic → action**, with a **knowledge-source
grounding** fallback when no topic matches.

## What this is

This project is a from-scratch, local implementation of that pattern — not a
clone or reverse-engineering of any specific vendor product, and not built
using Copilot Studio, SiemensGPT, or any Microsoft/Siemens platform. It exists
to demonstrate a working understanding of how these low-code agent builders
route conversations, since those specific platforms are either internal-only
(SiemensGPT, Siemens Data Cloud) or require a paid enterprise license (M365
Copilot) and aren't accessible outside of employment.

## Architecture

```
User message
    |
    v
Trigger matching (keyword-overlap against defined topics)
    |
    +-- match found --> Topic --> Action (canned response / mock business logic)
    |
    +-- no match     --> Knowledge-source grounding
                             (TF-IDF + cosine similarity retrieval
                              over a local knowledge base, built from
                              scratch, no ML libraries)
                             |
                             +-- confident match --> grounded answer + source id
                             +-- low confidence   --> escalate to human
```

- **Topics** define trigger phrases and map to actions (`agent.py: TOPICS`, `ACTIONS`)
- **Knowledge grounding** retrieves the most relevant KB entry using TF-IDF
  vectors and cosine similarity computed from scratch (`agent.py:
  compute_tf`, `compute_idf`, `cosine_similarity`) — the same retrieval
  mechanism used in the [Local RAG Retriever](https://github.com/Akshitaa-V/rag-retriever-skill) project
- **Escalation** is the safety net: unresolved or low-confidence queries never
  return a guessed answer, they route to a human

## Running it

```bash
python3 agent.py        # runs a demo conversation through the router
python3 -m pytest        # runs the 10-test suite
```

No API keys, no signups, no internet connection required — pure standard
library Python.

## Test coverage

10 tests covering: trigger routing to each defined topic, correct fallback to
knowledge grounding when no trigger matches, correct knowledge-base retrieval
for each KB entry, and correct escalation when a query matches neither a
topic nor the knowledge base with sufficient confidence.
