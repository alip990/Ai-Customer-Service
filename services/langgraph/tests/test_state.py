import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from graph.state import AgentState
import pytest


def test_agent_state_keys():
    """Test that AgentState has all required keys."""
    required_keys = [
        'user_id', 'chat_id', 'messages', 'raw_input', 'intent',
        'reformulated_query', 'raw_rag_answer', 'retrieved_docs',
        'answer_quality', 'quality_reason', 'retry_count', 'retry_strategy',
        'final_response', 'response_type', 'turn_metadata'
    ]
    for key in required_keys:
        assert key in AgentState.__annotations__


def test_agent_state_defaults():
    """Test that initial state can be created with default values."""
    initial_state = {
        "user_id": "test_user",
        "chat_id": "test_chat",
        "messages": [],
        "raw_input": "test message",
        "intent": "",
        "reformulated_query": "",
        "raw_rag_answer": "",
        "retrieved_docs": [],
        "answer_quality": "",
        "quality_reason": "",
        "retry_count": 0,
        "retry_strategy": "original",
        "final_response": "",
        "response_type": "",
        "turn_metadata": {}
    }
    # Verify all keys are present
    for key in initial_state:
        assert key in AgentState.__annotations__
