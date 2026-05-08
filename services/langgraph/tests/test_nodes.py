import os
import sys

# Set dummy environment variables before importing project modules
os.environ['POSTGRES_DSN'] = 'postgresql://test:test@localhost:5432/test'
os.environ['OPENAI_API_KEY'] = 'dummy-key'

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from graph.nodes.classify import _normalise_intent
from graph.edges import _next_strategy, route_by_intent, route_by_quality
import pytest


def test_normalise_exact_match():
    assert _normalise_intent("question") == "question"
    assert _normalise_intent("follow_up") == "follow_up"
    assert _normalise_intent("greeting") == "greeting"
    assert _normalise_intent("complaint") == "complaint"
    assert _normalise_intent("out_of_scope") == "out_of_scope"


def test_normalise_fuzzy_question():
    assert _normalise_intent("this is a question about something") == "question"
    assert _normalise_intent("how do I do this?") == "question"
    assert _normalise_intent("what is the time?") == "question"


def test_normalise_fuzzy_follow_up():
    assert _normalise_intent("follow this up") == "follow_up"
    assert _normalise_intent("more information please") == "follow_up"
    assert _normalise_intent("additionally, I want to know") == "follow_up"


def test_normalise_fuzzy_greeting():
    assert _normalise_intent("hello there") == "greeting"
    assert _normalise_intent("hi, how are you?") == "greeting"
    assert _normalise_intent("thanks a lot") == "greeting"
    assert _normalise_intent("bye then") == "greeting"


def test_normalise_fuzzy_complaint():
    assert _normalise_intent("this is a complaint") == "complaint"
    assert _normalise_intent("I'm angry about this") == "complaint"
    assert _normalise_intent("this service is bad") == "complaint"


def test_normalise_fuzzy_out_of_scope():
    # No matching keywords should default to out_of_scope
    assert _normalise_intent("random text with no keywords") == "out_of_scope"


def test_next_strategy_1():
    assert _next_strategy(1) == "broader"


def test_next_strategy_2():
    assert _next_strategy(2) == "rephrase"


def test_next_strategy_3():
    # Fallback to rephrase for counts >2
    assert _next_strategy(3) == "rephrase"
    assert _next_strategy(5) == "rephrase"


def test_route_by_intent_question():
    state = {"intent": "question"}
    assert route_by_intent(state) == "reformulate_query"


def test_route_by_intent_greeting():
    state = {"intent": "greeting"}
    assert route_by_intent(state) == "handle_greeting"


def test_route_by_intent_complaint():
    state = {"intent": "complaint"}
    assert route_by_intent(state) == "handle_complaint"


def test_route_by_intent_out_of_scope():
    state = {"intent": "out_of_scope"}
    assert route_by_intent(state) == "handle_out_of_scope"


def test_route_by_intent_default():
    state = {"intent": "unknown"}
    assert route_by_intent(state) == "handle_out_of_scope"
