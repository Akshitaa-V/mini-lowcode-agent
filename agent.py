"""
Mini Low-Code Agent -- Topic/Trigger/Action + Knowledge-Source Grounding

This is a small, fully offline Python implementation of the core architecture
used by low-code AI agent builders such as Microsoft Copilot Studio:

    User message
        -> TRIGGER matching        (does the message match a defined topic?)
            -> yes: TOPIC + ACTION  (run the topic's defined action)
            -> no:  KNOWLEDGE-SOURCE GROUNDING
                    (retrieve the closest matching answer from a local
                     knowledge base, using TF-IDF + cosine similarity --
                     the same retrieval mechanism as the RAG project)
                -> confident match: return grounded answer + source
                -> no confident match: ESCALATE action

No external services, accounts, or paid APIs are used. TF-IDF is implemented
from scratch (no ML libraries) so the whole thing runs with the standard
library only.
"""

import math
import re
from collections import Counter


# ---------------------------------------------------------------------------
# 1. TOPICS: each topic has trigger phrases and an action to run when matched
# ---------------------------------------------------------------------------

TOPICS = [
    {
        "name": "greeting",
        "triggers": ["hello", "hi", "hey", "good morning", "good afternoon"],
        "action": "handle_greeting",
    },
    {
        "name": "escalate_to_human",
        "triggers": ["human", "real person", "agent", "manager", "escalate"],
        "action": "handle_escalate",
    },
    {
        "name": "ticket_status",
        "triggers": ["status", "track my ticket", "where is my ticket", "ticket update"],
        "action": "handle_ticket_status",
    },
    {
        "name": "password_reset",
        "triggers": ["reset password", "forgot password", "change password", "password reset"],
        "action": "handle_password_reset",
    },
]


def handle_greeting(message):
    return "Hello! I'm the IT enablement assistant. Ask me about ticket status, password resets, or VPN access."


def handle_escalate(message):
    return "Understood -- I'm escalating this to a human agent. Ticket #ESC-2026 has been opened for you."


def handle_ticket_status(message):
    return "Your most recent ticket is currently 'In Progress' with the infrastructure team (mock status -- demo only)."


def handle_password_reset(message):
    return "To reset your password: go to the internal SSO portal, select 'Forgot Password', and follow the emailed link."


ACTIONS = {
    "handle_greeting": handle_greeting,
    "handle_escalate": handle_escalate,
    "handle_ticket_status": handle_ticket_status,
    "handle_password_reset": handle_password_reset,
}


# ---------------------------------------------------------------------------
# 2. TRIGGER MATCHING: simple, transparent keyword-overlap scoring
# ---------------------------------------------------------------------------

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been",
    "of", "to", "in", "on", "at", "for", "and", "or", "my", "your",
    "i", "you", "it", "this", "that", "what", "how", "do", "does",
    "can", "could", "would", "please", "me", "with",
}


def tokenize_meaningful(text):
    """Tokenize and drop stopwords -- avoids false trigger matches on words
    like 'is' or 'my' that appear in unrelated trigger phrases."""
    return [t for t in tokenize(text) if t not in STOPWORDS]


def match_trigger(message):
    """Return the best-matching topic dict, or None if nothing matches."""
    message_tokens = set(tokenize_meaningful(message))
    best_topic = None
    best_score = 0

    for topic in TOPICS:
        for trigger in topic["triggers"]:
            trigger_tokens = set(tokenize_meaningful(trigger))
            overlap = len(message_tokens & trigger_tokens)
            if overlap > best_score:
                best_score = overlap
                best_topic = topic

    return best_topic if best_score > 0 else None


# ---------------------------------------------------------------------------
# 3. KNOWLEDGE-SOURCE GROUNDING: TF-IDF + cosine similarity, from scratch
# ---------------------------------------------------------------------------

KNOWLEDGE_BASE = [
    {
        "id": "kb-001",
        "text": "VPN access requires the GlobalProtect client. Install it from the internal "
                "software portal, then log in with your corporate SSO credentials.",
    },
    {
        "id": "kb-002",
        "text": "Expense reports must be submitted within 30 days of purchase through the "
                "internal expense tool, with a scanned receipt attached.",
    },
    {
        "id": "kb-003",
        "text": "New laptops are provisioned through the IT asset request form. Standard "
                "delivery takes 5 to 7 business days after manager approval.",
    },
    {
        "id": "kb-004",
        "text": "Meeting rooms can be booked through the internal calendar tool. Recurring "
                "bookings longer than 3 months require facilities approval.",
    },
]


def compute_tf(tokens):
    counts = Counter(tokens)
    total = len(tokens) or 1
    return {term: count / total for term, count in counts.items()}


def compute_idf(documents_tokens):
    n_docs = len(documents_tokens)
    idf = {}
    all_terms = set(t for doc in documents_tokens for t in doc)
    for term in all_terms:
        containing = sum(1 for doc in documents_tokens if term in doc)
        idf[term] = math.log((n_docs + 1) / (containing + 1)) + 1
    return idf


def compute_tfidf_vector(tf, idf):
    return {term: tf_val * idf.get(term, 0) for term, tf_val in tf.items()}


def cosine_similarity(vec_a, vec_b):
    common_terms = set(vec_a) & set(vec_b)
    dot = sum(vec_a[t] * vec_b[t] for t in common_terms)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def ground_in_knowledge_base(message, confidence_threshold=0.12):
    doc_tokens = [tokenize_meaningful(doc["text"]) for doc in KNOWLEDGE_BASE]
    idf = compute_idf(doc_tokens)

    doc_vectors = [compute_tfidf_vector(compute_tf(tokens), idf) for tokens in doc_tokens]
    query_vector = compute_tfidf_vector(compute_tf(tokenize_meaningful(message)), idf)

    scores = [cosine_similarity(query_vector, dv) for dv in doc_vectors]
    best_index = max(range(len(scores)), key=lambda i: scores[i]) if scores else None

    if best_index is not None and scores[best_index] >= confidence_threshold:
        return {
            "grounded": True,
            "source_id": KNOWLEDGE_BASE[best_index]["id"],
            "answer": KNOWLEDGE_BASE[best_index]["text"],
            "confidence": round(scores[best_index], 3),
        }
    return {"grounded": False, "confidence": round(scores[best_index], 3) if scores else 0.0}


# ---------------------------------------------------------------------------
# 4. ORCHESTRATION: trigger match -> topic action, else knowledge grounding
# ---------------------------------------------------------------------------

def handle_message(message):
    topic = match_trigger(message)
    if topic is not None:
        response_text = ACTIONS[topic["action"]](message)
        return {
            "route": "topic",
            "topic": topic["name"],
            "response": response_text,
        }

    grounding = ground_in_knowledge_base(message)
    if grounding["grounded"]:
        return {
            "route": "knowledge_grounding",
            "source_id": grounding["source_id"],
            "confidence": grounding["confidence"],
            "response": grounding["answer"],
        }

    return {
        "route": "unresolved",
        "confidence": grounding["confidence"],
        "response": handle_escalate(message),
    }


if __name__ == "__main__":
    demo_messages = [
        "hi there",
        "I need to talk to a human please",
        "what's the status of my ticket",
        "how do I reset my password",
        "how do I get VPN set up",
        "how do I book a meeting room for recurring use",
        "what is the meaning of life",
    ]
    for msg in demo_messages:
        result = handle_message(msg)
        print(f"USER: {msg}")
        print(f"  -> route={result['route']}  response={result['response']}")
        print()
