import json
import os

# Load prompts from JSON file
_prompts_path = os.path.join(os.path.dirname(__file__), 'prompts_fa.json')
with open(_prompts_path, 'r', encoding='utf-8') as f:
    _prompts = json.load(f)

GREETING_SYSTEM_PROMPT = _prompts['greeting']['system_prompt']


COMPLAINT_SYSTEM_PROMPT = _prompts['complaint']['system_prompt']


OUT_OF_SCOPE_SYSTEM_PROMPT = _prompts['out_of_scope']['system_prompt']


def build_greeting_prompt(raw_input: str, user_id: str) -> str:
    return _prompts['greeting']['user_prompt_template'].format(raw_input=raw_input)


def build_complaint_prompt(raw_input: str) -> str:
    return _prompts['complaint']['user_prompt_template'].format(raw_input=raw_input)


def build_out_of_scope_prompt(raw_input: str) -> str:
    return _prompts['out_of_scope']['user_prompt_template'].format(raw_input=raw_input)
