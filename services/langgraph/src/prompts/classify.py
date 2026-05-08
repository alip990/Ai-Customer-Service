import json
import os

# Load prompts from JSON file
_prompts_path = os.path.join(os.path.dirname(__file__), 'prompts_fa.json')
with open(_prompts_path, 'r', encoding='utf-8') as f:
    _prompts = json.load(f)

CLASSIFY_SYSTEM_PROMPT = _prompts['classify']['system_prompt']


def build_classify_user_prompt(raw_input: str, recent_history: str) -> str:
    history_section = (
        f"Conversation history (last few turns):\n{recent_history}\n\n"
        if recent_history and recent_history != "No previous messages."
        else "This is the start of the conversation.\n\n"
    )
    return _prompts['classify']['user_prompt_template'].format(
        history_section=history_section,
        raw_input=raw_input
    )
