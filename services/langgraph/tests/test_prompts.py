import os
import sys
import json
import tempfile

# Set dummy environment variables before importing project modules
os.environ['POSTGRES_DSN'] = 'postgresql://test:test@localhost:5432/test'
os.environ['OPENAI_API_KEY'] = 'dummy-key'

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

import pytest


def test_prompts_json_loads():
    """Test that prompts_fa.json loads correctly."""
    prompts_path = os.path.join(os.path.dirname(__file__), '../src/prompts/prompts_fa.json')
    with open(prompts_path, 'r', encoding='utf-8') as f:
        prompts = json.load(f)
    
    # Check all required keys exist
    required_keys = ['classify', 'reformulate', 'evaluate', 'greeting', 'complaint', 'out_of_scope', 'format']
    for key in required_keys:
        assert key in prompts, f"Missing key: {key}"
        assert 'system_prompt' in prompts[key], f"Missing system_prompt for {key}"
        assert 'user_prompt_template' in prompts[key], f"Missing user_prompt_template for {key}"


def test_classify_prompt_persian():
    """Test that classify prompt is in Persian."""
    prompts_path = os.path.join(os.path.dirname(__file__), '../src/prompts/prompts_fa.json')
    with open(prompts_path, 'r', encoding='utf-8') as f:
        prompts = json.load(f)
    
    system_prompt = prompts['classify']['system_prompt']
    # Check for Persian text indicators
    assert 'طبقه‌بندی' in system_prompt or 'کاربر' in system_prompt


def test_reformulate_prompt_persian():
    """Test that reformulate prompt is in Persian."""
    prompts_path = os.path.join(os.path.dirname(__file__), '../src/prompts/prompts_fa.json')
    with open(prompts_path, 'r', encoding='utf-8') as f:
        prompts = json.load(f)
    
    system_prompt = prompts['reformulate']['system_prompt']
    assert 'بازنویسی' in system_prompt or 'پرسش' in system_prompt


def test_format_prompt_persian():
    """Test that format prompt is in Persian."""
    prompts_path = os.path.join(os.path.dirname(__file__), '../src/prompts/prompts_fa.json')
    with open(prompts_path, 'r', encoding='utf-8') as f:
        prompts = json.load(f)
    
    system_prompt = prompts['format']['system_prompt']
    assert 'پاسخ' in system_prompt or 'مشتری' in system_prompt
