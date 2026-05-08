import os
import sys

# Set dummy environment variables before importing project modules
os.environ['POSTGRES_DSN'] = 'postgresql://test:test@localhost:5432/test'
os.environ['OPENAI_API_KEY'] = 'dummy-key'

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from graph.edges import _next_strategy
import pytest


def test_next_strategy_1():
    assert _next_strategy(1) == "broader"


def test_next_strategy_2():
    assert _next_strategy(2) == "rephrase"


def test_next_strategy_3():
    # Fallback to rephrase for counts >2
    assert _next_strategy(3) == "rephrase"
    assert _next_strategy(5) == "rephrase"
