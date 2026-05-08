import json
import os

# Load prompts from JSON file
_prompts_path = os.path.join(os.path.dirname(__file__), 'prompts_fa.json')
with open(_prompts_path, 'r', encoding='utf-8') as f:
    _prompts = json.load(f)

FORMAT_SYSTEM_PROMPT = _prompts['format']['system_prompt']


def build_format_user_prompt(
    original_question: str,
    raw_answer: str,
    source_refs: str,
    quality_reason: str,
    retry_count: int,
) -> str:
    note = ""
    if retry_count > 0:
        note = (
            f"\n\nNote: This answer was found after {retry_count} search retry(ies). "
            "The answer may be partially complete — be careful not to overstate certainty."
        )

    return _prompts['format']['user_prompt_template'].format(
        original_question=original_question,
        raw_answer=raw_answer,
        note=note
    )
