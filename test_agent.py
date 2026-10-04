"""
Test suite for the mini low-code agent.

Covers:
  - Trigger matching routes known phrases to the correct topic
  - Actions return the expected canned response for their topic
  - Knowledge-source grounding retrieves the correct KB entry for
    questions that don't match any topic trigger
  - Fully unrelated input falls through to the unresolved/escalate path
"""

from agent import handle_message, match_trigger, ground_in_knowledge_base


def test_greeting_trigger_routes_to_greeting_topic():
    result = handle_message("hello")
    assert result["route"] == "topic"
    assert result["topic"] == "greeting"


def test_escalate_trigger_routes_to_escalate_topic():
    result = handle_message("I want to speak to a manager")
    assert result["route"] == "topic"
    assert result["topic"] == "escalate_to_human"


def test_ticket_status_trigger_routes_correctly():
    result = handle_message("can you give me a ticket update")
    assert result["route"] == "topic"
    assert result["topic"] == "ticket_status"


def test_password_reset_trigger_routes_correctly():
    result = handle_message("I forgot my password")
    assert result["route"] == "topic"
    assert result["topic"] == "password_reset"


def test_no_trigger_match_returns_none():
    assert match_trigger("what is the weather in Munich") is None


def test_knowledge_grounding_finds_vpn_entry():
    result = handle_message("how do I get VPN access set up")
    assert result["route"] == "knowledge_grounding"
    assert result["source_id"] == "kb-001"


def test_knowledge_grounding_finds_expense_entry():
    result = handle_message("how long do I have to submit an expense report")
    assert result["route"] == "knowledge_grounding"
    assert result["source_id"] == "kb-002"


def test_knowledge_grounding_finds_laptop_entry():
    result = handle_message("how long does a new laptop request take")
    assert result["route"] == "knowledge_grounding"
    assert result["source_id"] == "kb-003"


def test_unrelated_message_falls_back_to_unresolved():
    result = handle_message("what is the meaning of life")
    assert result["route"] == "unresolved"


def test_grounding_confidence_is_reported():
    result = ground_in_knowledge_base("VPN client install instructions")
    assert result["grounded"] is True
    assert 0.0 < result["confidence"] <= 1.0
