import json
import os

# Load prompts from JSON file
_prompts_path = os.path.join(os.path.dirname(__file__), 'prompts_fa.json')
with open(_prompts_path, 'r', encoding='utf-8') as f:
    _prompts = json.load(f)

REFORMULATE_SYSTEM_PROMPT = _prompts['reformulate']['system_prompt']


def build_reformulate_user_prompt(
    raw_input: str,
    recent_history: str,
    retry_strategy: str,
    previous_query: str,
    previous_answer: str,
    quality_reason: str,
) -> str:
    parts = []

    if recent_history:
        parts.append(f"Conversation history:\n{recent_history}")

    parts.append(f"User's latest message:\n{raw_input}")

    parts.append(f"Active strategy: {retry_strategy.upper()}")

    if retry_strategy != "original" and previous_query:
        parts.append(f"Previous query attempt (did not work well):\n{previous_query}")

    if quality_reason:
        parts.append(f"Why the previous attempt failed:\n{quality_reason}")

    parts.append("Rewritten query:")

    return "\n\n".join(parts)
